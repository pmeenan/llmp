// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "base/media.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <format>
#include <fstream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/json.h"

namespace llmp::base {
namespace {

std::unexpected<std::string> Refused(std::string why) { return std::unexpected(std::move(why)); }

constexpr bool IsAsciiWhitespace(char c) noexcept {
  return c == ' ' || c == '\n' || c == '\r' || c == '\t';
}

std::uint32_t Crc32(std::span<const std::uint8_t> a,
                    std::span<const std::uint8_t> b = {}) noexcept {
  static constexpr auto kTable = [] {
    std::array<std::uint32_t, 256> t{};
    for (std::uint32_t i = 0; i < 256; ++i) {
      std::uint32_t c = i;
      for (int k = 0; k < 8; ++k) {
        c = (c & 1U) != 0U ? (0xEDB88320U ^ (c >> 1U)) : (c >> 1U);
      }
      t[i] = c;
    }
    return t;
  }();
  std::uint32_t crc = 0xFFFFFFFFU;
  for (std::uint8_t byte : a) {
    crc = kTable[(crc ^ byte) & 0xFFU] ^ (crc >> 8U);
  }
  for (std::uint8_t byte : b) {
    crc = kTable[(crc ^ byte) & 0xFFU] ^ (crc >> 8U);
  }
  return ~crc;
}

std::uint32_t ReadUint32Be(const std::uint8_t* p) noexcept {
  return (static_cast<std::uint32_t>(p[0]) << 24U) | (static_cast<std::uint32_t>(p[1]) << 16U) |
         (static_cast<std::uint32_t>(p[2]) << 8U) | static_cast<std::uint32_t>(p[3]);
}

void WriteUint32Be(std::vector<std::uint8_t>& buf, std::uint32_t val) {
  buf.push_back(static_cast<std::uint8_t>((val >> 24U) & 0xFFU));
  buf.push_back(static_cast<std::uint8_t>((val >> 16U) & 0xFFU));
  buf.push_back(static_cast<std::uint8_t>((val >> 8U) & 0xFFU));
  buf.push_back(static_cast<std::uint8_t>(val & 0xFFU));
}

void WriteUint32Le(std::vector<std::uint8_t>& buf, std::uint32_t val) {
  buf.push_back(static_cast<std::uint8_t>(val & 0xFFU));
  buf.push_back(static_cast<std::uint8_t>((val >> 8U) & 0xFFU));
  buf.push_back(static_cast<std::uint8_t>((val >> 16U) & 0xFFU));
  buf.push_back(static_cast<std::uint8_t>((val >> 24U) & 0xFFU));
}

void WriteUint16Le(std::vector<std::uint8_t>& buf, std::uint16_t val) {
  buf.push_back(static_cast<std::uint8_t>(val & 0xFFU));
  buf.push_back(static_cast<std::uint8_t>((val >> 8U) & 0xFFU));
}

void WritePngChunk(std::vector<std::uint8_t>& out, std::string_view type,
                   std::span<const std::uint8_t> data) {
  WriteUint32Be(out, static_cast<std::uint32_t>(data.size()));
  const auto type_span = std::span<const std::uint8_t>(
      reinterpret_cast<const std::uint8_t*>(type.data()), type.size());
  out.insert(out.end(), type_span.begin(), type_span.end());
  out.insert(out.end(), data.begin(), data.end());
  const std::uint32_t crc = Crc32(type_span, data);
  WriteUint32Be(out, crc);
}

std::uint32_t ComputeAdler32(std::span<const std::uint8_t> data) noexcept {
  std::uint32_t s1 = 1;
  std::uint32_t s2 = 0;
  std::size_t i = 0;
  while (i < data.size()) {
    const std::size_t batch = std::min<std::size_t>(data.size() - i, 5552);
    for (std::size_t end = i + batch; i < end; ++i) {
      s1 += data[i];
      s2 += s1;
    }
    s1 %= 65521U;
    s2 %= 65521U;
  }
  return (s2 << 16U) | s1;
}

std::uint8_t PaethPredictor(std::uint8_t a, std::uint8_t b, std::uint8_t c) noexcept {
  const int p = static_cast<int>(a) + static_cast<int>(b) - static_cast<int>(c);
  const int pa = std::abs(p - static_cast<int>(a));
  const int pb = std::abs(p - static_cast<int>(b));
  const int pc = std::abs(p - static_cast<int>(c));
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}

}  // namespace

// ---------------------------------------------------------------------- base64

std::uint64_t Base64DecodedByteBound(std::string_view input) noexcept {
  std::uint64_t valid_len = 0;
  std::uint64_t padding = 0;
  for (char c : input) {
    if (IsAsciiWhitespace(c)) continue;
    if (c == '=') {
      ++padding;
    }
    ++valid_len;
  }
  if (valid_len == 0) return 0;
  const std::uint64_t full_quads = valid_len / 4;
  const std::uint64_t rem = valid_len % 4;
  std::uint64_t bound = (full_quads * 3) + (rem > 1 ? (rem - 1) : 0);
  if (padding <= bound && padding <= 2) {
    bound -= padding;
  }
  return bound;
}

std::expected<std::vector<std::uint8_t>, std::string> Base64Decode(std::string_view input,
                                                                   std::uint64_t max_bytes) {
  std::size_t valid_len = 0;
  std::size_t padding = 0;
  bool seen_pad = false;
  for (char c : input) {
    if (IsAsciiWhitespace(c)) continue;
    if (c == '=') {
      seen_pad = true;
      ++padding;
    } else if (seen_pad) {
      return Refused("invalid base64 padding (non-'=' character after '=')");
    }
    ++valid_len;
  }
  if (valid_len == 0) {
    return Refused("empty base64 payload");
  }
  if (valid_len % 4 != 0) {
    return Refused("invalid base64 payload length (not a multiple of 4)");
  }
  if (padding > 2 || padding >= valid_len) {
    return Refused("invalid base64 padding (more than 2 '=' characters)");
  }

  const std::size_t decoded_len = ((valid_len / 4) * 3) - padding;
  if (max_bytes > 0 && decoded_len > max_bytes) {
    return Refused(std::format("decoded media payload size {} bytes exceeds max_bytes bound {}",
                               decoded_len, max_bytes));
  }

  static constexpr auto kTable = [] {
    std::array<std::int8_t, 256> t{};
    t.fill(-1);
    for (std::size_t i = 0; i < 26; ++i) {
      t[static_cast<std::size_t>('A') + i] = static_cast<std::int8_t>(i);
      t[static_cast<std::size_t>('a') + i] = static_cast<std::int8_t>(26 + i);
    }
    for (std::size_t i = 0; i < 10; ++i) {
      t[static_cast<std::size_t>('0') + i] = static_cast<std::int8_t>(52 + i);
    }
    t[static_cast<std::size_t>('+')] = 62;
    t[static_cast<std::size_t>('-')] = 62;
    t[static_cast<std::size_t>('/')] = 63;
    t[static_cast<std::size_t>('_')] = 63;
    return t;
  }();

  std::vector<std::uint8_t> out;
  out.reserve(decoded_len);

  std::uint32_t buf = 0;
  int bits = 0;
  for (char c : input) {
    if (IsAsciiWhitespace(c)) continue;
    if (c == '=') break;
    const auto val = kTable[static_cast<std::uint8_t>(c)];
    if (val < 0) {
      return Refused("invalid character in base64 payload");
    }
    buf = (buf << 6U) | static_cast<std::uint32_t>(val);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(static_cast<std::uint8_t>((buf >> static_cast<unsigned>(bits)) & 0xFFU));
    }
  }

  return out;
}

std::string Base64Encode(std::span<const std::uint8_t> data) {
  static constexpr std::string_view kAlphabet =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((data.size() + 2) / 3) * 4);
  std::size_t i = 0;
  while (i + 3 <= data.size()) {
    const std::uint32_t v = (static_cast<std::uint32_t>(data[i]) << 16U) |
                            (static_cast<std::uint32_t>(data[i + 1]) << 8U) |
                            static_cast<std::uint32_t>(data[i + 2]);
    out.push_back(kAlphabet[(v >> 18U) & 0x3FU]);
    out.push_back(kAlphabet[(v >> 12U) & 0x3FU]);
    out.push_back(kAlphabet[(v >> 6U) & 0x3FU]);
    out.push_back(kAlphabet[v & 0x3FU]);
    i += 3;
  }
  const std::size_t rem = data.size() - i;
  if (rem == 1) {
    const std::uint32_t v = static_cast<std::uint32_t>(data[i]) << 16U;
    out.push_back(kAlphabet[(v >> 18U) & 0x3FU]);
    out.push_back(kAlphabet[(v >> 12U) & 0x3FU]);
    out.push_back('=');
    out.push_back('=');
  } else if (rem == 2) {
    const std::uint32_t v = (static_cast<std::uint32_t>(data[i]) << 16U) |
                            (static_cast<std::uint32_t>(data[i + 1]) << 8U);
    out.push_back(kAlphabet[(v >> 18U) & 0x3FU]);
    out.push_back(kAlphabet[(v >> 12U) & 0x3FU]);
    out.push_back(kAlphabet[(v >> 6U) & 0x3FU]);
    out.push_back('=');
  }
  return out;
}

// ----------------------------------------------------------------------- image

std::expected<ImageHeaderInfo, std::string> InspectImageHeader(std::span<const std::uint8_t> bytes,
                                                               std::uint64_t max_bytes,
                                                               std::uint64_t max_pixels) {
  if (max_bytes > 0 && bytes.size() > max_bytes) {
    return Refused(
        std::format("image size {} bytes exceeds max_bytes bound {}", bytes.size(), max_bytes));
  }
  if (bytes.size() < 12) {
    return Refused("image data too short for header inspection");
  }

  std::string_view format;
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  std::uint32_t channels = 0;

  // 1. PNG
  static constexpr std::array<std::uint8_t, 8> kPngSig = {0x89, 0x50, 0x4E, 0x47,
                                                          0x0D, 0x0A, 0x1A, 0x0A};
  if (bytes.size() >= 8 && std::equal(kPngSig.begin(), kPngSig.end(), bytes.begin())) {
    format = "png";
    if (bytes.size() < 29) {
      return Refused("truncated PNG image: missing or incomplete IHDR chunk");
    }
    const std::uint32_t ihdr_len = ReadUint32Be(&bytes[8]);
    if (ihdr_len != 13 || bytes[12] != 'I' || bytes[13] != 'H' || bytes[14] != 'D' ||
        bytes[15] != 'R') {
      return Refused("invalid PNG: first chunk is not a 13-byte IHDR");
    }
    width = ReadUint32Be(&bytes[16]);
    height = ReadUint32Be(&bytes[20]);
    const std::uint8_t color_type = bytes[25];
    switch (color_type) {
      case 0:
        channels = 1;
        break;
      case 2:
      case 3:
        channels = 3;
        break;
      case 4:
        channels = 2;
        break;
      case 6:
        channels = 4;
        break;
      default:
        return Refused(std::format("unsupported PNG color type {}", color_type));
    }
  } else if (bytes[0] == 0xFF && bytes[1] == 0xD8) {
    // 2. JPEG
    format = "jpeg";
    std::size_t offset = 2;
    bool found_sof = false;
    while (offset < bytes.size()) {
      // Bytes before a marker are discarded, as libjpeg's next_marker and
      // Pillow's JpegImagePlugin discard them ("extraneous bytes before
      // marker", a warning both decode past), and so is an 0xFF 0x00.
      if (bytes[offset] != 0xFF) {
        ++offset;
        continue;
      }
      while (offset < bytes.size() && bytes[offset] == 0xFF) {
        ++offset;
      }
      if (offset >= bytes.size()) {
        return Refused("truncated JPEG: marker prefix without marker code");
      }
      const std::uint8_t marker = bytes[offset++];
      if (marker == 0x00) continue;
      if (marker == 0xD8) continue;
      if (marker == 0xD9) break;
      if (marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) continue;
      if (offset + 2 > bytes.size()) {
        return Refused("truncated JPEG: missing segment length");
      }
      const std::uint32_t seg_len =
          (static_cast<std::uint32_t>(bytes[offset]) << 8U) | bytes[offset + 1];
      if (seg_len < 2) {
        return Refused("invalid JPEG: segment length less than 2");
      }
      if (offset + seg_len > bytes.size()) {
        return Refused("truncated JPEG: segment exceeds available data");
      }
      const bool is_sof = (marker >= 0xC0 && marker <= 0xC3) ||
                          (marker >= 0xC5 && marker <= 0xC7) ||
                          (marker >= 0xC9 && marker <= 0xCB) || (marker >= 0xCD && marker <= 0xCF);
      if (is_sof) {
        if (seg_len < 8) {
          return Refused("invalid JPEG SOF segment length");
        }
        height = (static_cast<std::uint32_t>(bytes[offset + 3]) << 8U) | bytes[offset + 4];
        width = (static_cast<std::uint32_t>(bytes[offset + 5]) << 8U) | bytes[offset + 6];
        channels = bytes[offset + 7];
        found_sof = true;
        break;
      }
      if (marker == 0xDA) {
        break;
      }
      offset += seg_len;
    }
    if (!found_sof) {
      return Refused("JPEG image missing SOF marker before scan/EOI");
    }
  } else if (bytes.size() >= 12 && bytes[0] == 'R' && bytes[1] == 'I' && bytes[2] == 'F' &&
             bytes[3] == 'F' && bytes[8] == 'W' && bytes[9] == 'E' && bytes[10] == 'B' &&
             bytes[11] == 'P') {
    // 3. WebP
    format = "webp";
    std::size_t offset = 12;
    bool found_image_chunk = false;
    while (offset + 8 <= bytes.size()) {
      const std::string_view fourcc(reinterpret_cast<const char*>(&bytes[offset]), 4);
      const std::uint32_t chunk_len = static_cast<std::uint32_t>(bytes[offset + 4]) |
                                      (static_cast<std::uint32_t>(bytes[offset + 5]) << 8U) |
                                      (static_cast<std::uint32_t>(bytes[offset + 6]) << 16U) |
                                      (static_cast<std::uint32_t>(bytes[offset + 7]) << 24U);
      const std::size_t payload = offset + 8;
      if (std::size_t{chunk_len} > bytes.size() - payload) {
        return Refused("truncated WebP chunk data");
      }
      if (fourcc == "VP8X") {
        if (chunk_len < 10) return Refused("truncated WebP VP8X chunk");
        const std::uint8_t flags = bytes[payload];
        width = 1 + (static_cast<std::uint32_t>(bytes[payload + 4]) |
                     (static_cast<std::uint32_t>(bytes[payload + 5]) << 8U) |
                     (static_cast<std::uint32_t>(bytes[payload + 6]) << 16U));
        height = 1 + (static_cast<std::uint32_t>(bytes[payload + 7]) |
                      (static_cast<std::uint32_t>(bytes[payload + 8]) << 8U) |
                      (static_cast<std::uint32_t>(bytes[payload + 9]) << 16U));
        channels = (flags & 0x10U) != 0U ? 4U : 3U;
        found_image_chunk = true;
        break;
      }
      if (fourcc == "VP8 ") {
        if (chunk_len < 10) return Refused("truncated WebP VP8 chunk");
        if (bytes[payload + 3] != 0x9D || bytes[payload + 4] != 0x01 ||
            bytes[payload + 5] != 0x2A) {
          return Refused("invalid WebP VP8 start code");
        }
        width = (static_cast<std::uint32_t>(bytes[payload + 6]) |
                 (static_cast<std::uint32_t>(bytes[payload + 7]) << 8U)) &
                0x3FFFU;
        height = (static_cast<std::uint32_t>(bytes[payload + 8]) |
                  (static_cast<std::uint32_t>(bytes[payload + 9]) << 8U)) &
                 0x3FFFU;
        channels = 3;
        found_image_chunk = true;
        break;
      }
      if (fourcc == "VP8L") {
        if (chunk_len < 5) return Refused("truncated WebP VP8L chunk");
        if (bytes[payload] != 0x2F) return Refused("invalid WebP VP8L signature");
        const std::uint32_t val = static_cast<std::uint32_t>(bytes[payload + 1]) |
                                  (static_cast<std::uint32_t>(bytes[payload + 2]) << 8U) |
                                  (static_cast<std::uint32_t>(bytes[payload + 3]) << 16U) |
                                  (static_cast<std::uint32_t>(bytes[payload + 4]) << 24U);
        width = (val & 0x3FFFU) + 1U;
        height = ((val >> 14U) & 0x3FFFU) + 1U;
        channels = ((val >> 28U) & 1U) != 0U ? 4U : 3U;
        found_image_chunk = true;
        break;
      }
      const std::size_t padded = std::size_t{chunk_len} + (std::size_t{chunk_len} & 1U);
      if (padded > bytes.size() - payload) break;
      offset = payload + padded;
    }
    if (!found_image_chunk) {
      return Refused("WebP missing valid VP8/VP8L/VP8X chunk");
    }
  } else {
    return Refused("unrecognized image format");
  }

  if (width == 0 || height == 0) {
    return Refused(std::format("{} image has zero dimensions: {}x{}", format, width, height));
  }

  const ImageHeaderInfo info{
      .format = format, .width = width, .height = height, .channels = channels};
  if (max_pixels > 0 && info.pixels() > max_pixels) {
    return Refused(std::format("image dimensions {}x{} ({} pixels) exceed max_pixels bound {}",
                               info.width, info.height, info.pixels(), max_pixels));
  }
  return info;
}

std::expected<std::vector<std::uint8_t>, std::string> EncodePng(
    std::span<const std::uint8_t> pixels, std::uint32_t channels, std::uint32_t height,
    std::uint32_t width) {
  if (channels != 3 && channels != 4) {
    return Refused(
        std::format("EncodePng: channels must be 3 (RGB) or 4 (RGBA), got {}", channels));
  }
  if (height == 0 || width == 0) {
    return Refused("EncodePng: dimensions must be positive");
  }
  const std::uint64_t expected_pixels = std::uint64_t{height} * width;
  const std::uint64_t expected_bytes = expected_pixels * channels;
  if (pixels.size() != expected_bytes) {
    return Refused(
        std::format("EncodePng: pixel buffer size {} does not match dimensions {}x{} and channels "
                    "{} (expected {})",
                    pixels.size(), width, height, channels, expected_bytes));
  }

  std::vector<std::uint8_t> out = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};

  std::vector<std::uint8_t> ihdr;
  ihdr.reserve(13);
  WriteUint32Be(ihdr, width);
  WriteUint32Be(ihdr, height);
  ihdr.push_back(8);
  ihdr.push_back(channels == 3 ? 2 : 6);
  ihdr.push_back(0);
  ihdr.push_back(0);
  ihdr.push_back(0);
  WritePngChunk(out, "IHDR", ihdr);

  const std::size_t row_bytes = std::size_t{width} * channels;
  std::vector<std::uint8_t> raw;
  raw.reserve(std::size_t{height} * (1 + row_bytes));
  for (std::uint32_t y = 0; y < height; ++y) {
    raw.push_back(0);
    const auto row = pixels.subspan(y * row_bytes, row_bytes);
    raw.insert(raw.end(), row.begin(), row.end());
  }

  const std::uint32_t adler = ComputeAdler32(raw);

  std::vector<std::uint8_t> idat;
  idat.push_back(0x78);
  idat.push_back(0x01);

  constexpr std::size_t kMaxBlock = 65535;
  std::size_t offset = 0;
  do {
    const std::size_t block_len = std::min(raw.size() - offset, kMaxBlock);
    const bool is_final = (offset + block_len == raw.size());
    idat.push_back(is_final ? 0x01 : 0x00);
    const auto len = static_cast<std::uint16_t>(block_len);
    const auto nlen = static_cast<std::uint16_t>(~len);
    idat.push_back(static_cast<std::uint8_t>(len & 0xFFU));
    idat.push_back(static_cast<std::uint8_t>((len >> 8U) & 0xFFU));
    idat.push_back(static_cast<std::uint8_t>(nlen & 0xFFU));
    idat.push_back(static_cast<std::uint8_t>((nlen >> 8U) & 0xFFU));
    if (block_len > 0) {
      const auto block_span = std::span(raw).subspan(offset, block_len);
      idat.insert(idat.end(), block_span.begin(), block_span.end());
    }
    offset += block_len;
  } while (offset < raw.size());

  WriteUint32Be(idat, adler);
  WritePngChunk(out, "IDAT", idat);
  WritePngChunk(out, "IEND", {});

  return out;
}

std::expected<DecodedPngImage, std::string> DecodePngRgb8(std::span<const std::uint8_t> bytes,
                                                          std::uint64_t max_bytes,
                                                          std::uint64_t max_pixels) {
  auto hdr = InspectImageHeader(bytes, max_bytes, max_pixels);
  if (!hdr.has_value()) {
    return Refused(std::move(hdr.error()));
  }
  if (hdr->format != "png") {
    return Refused(std::format("DecodePngRgb8: expected PNG format, got '{}'", hdr->format));
  }
  if (bytes.size() < 33) {
    return Refused("DecodePngRgb8: truncated PNG stream");
  }
  const std::uint8_t bit_depth = bytes[24];
  const std::uint8_t color_type = bytes[25];
  const std::uint8_t compression = bytes[26];
  const std::uint8_t filter_method = bytes[27];
  const std::uint8_t interlace = bytes[28];
  if (bit_depth != 8) {
    return Refused(std::format("DecodePngRgb8: unsupported PNG bit depth {}", bit_depth));
  }
  if (color_type != 0 && color_type != 2 && color_type != 4 && color_type != 6) {
    return Refused(std::format("DecodePngRgb8: unsupported PNG color type {}", color_type));
  }
  if (compression != 0 || filter_method != 0 || interlace != 0) {
    return Refused("DecodePngRgb8: unsupported PNG compression, filter, or interlace method");
  }

  std::vector<std::uint8_t> zlib_stream;
  bool seen_iend = false;
  std::size_t offset = 8;
  while (offset + 12 <= bytes.size()) {
    const std::uint32_t chunk_len = ReadUint32Be(&bytes[offset]);
    const std::string_view chunk_type(reinterpret_cast<const char*>(&bytes[offset + 4]), 4);
    if (std::size_t{chunk_len} > bytes.size() - (offset + 12)) {
      return Refused(std::format("DecodePngRgb8: truncated PNG chunk '{}'", chunk_type));
    }
    const auto type_span = bytes.subspan(offset + 4, 4);
    const auto data_span = bytes.subspan(offset + 8, chunk_len);
    const std::uint32_t expected_crc = ReadUint32Be(&bytes[offset + 8 + chunk_len]);
    if (Crc32(type_span, data_span) != expected_crc) {
      return Refused(std::format("DecodePngRgb8: CRC mismatch in PNG chunk '{}'", chunk_type));
    }
    if (chunk_type == "IDAT") {
      zlib_stream.insert(zlib_stream.end(), data_span.begin(), data_span.end());
    } else if (chunk_type == "IEND") {
      seen_iend = true;
      break;
    }
    offset += 12 + std::size_t{chunk_len};
  }
  if (!seen_iend || zlib_stream.size() < 6) {
    return Refused("DecodePngRgb8: missing IEND or empty IDAT stream");
  }

  const std::uint8_t cmf = zlib_stream[0];
  const std::uint8_t flg = zlib_stream[1];
  if ((cmf & 0x0FU) != 8U || (((static_cast<std::uint32_t>(cmf) << 8U) | flg) % 31U) != 0U ||
      (flg & 0x20U) != 0U) {
    return Refused("DecodePngRgb8: invalid zlib header in IDAT stream");
  }

  const std::size_t src_channels = hdr->channels;
  const std::size_t stride = std::size_t{hdr->width} * src_channels;
  const std::size_t expected_raw_size = std::size_t{hdr->height} * (1 + stride);
  std::vector<std::uint8_t> raw;
  raw.reserve(expected_raw_size);

  std::size_t zpos = 2;
  bool final_block = false;
  while (!final_block) {
    if (zpos + 5 > zlib_stream.size() - 4) {
      return Refused("DecodePngRgb8: truncated deflate block header in IDAT");
    }
    const std::uint8_t bhdr = zlib_stream[zpos];
    final_block = (bhdr & 0x01U) != 0U;
    const std::uint8_t btype = (bhdr >> 1U) & 0x03U;
    if (btype != 0U) {
      return Refused("DecodePngRgb8: only uncompressed stored deflate blocks are supported");
    }
    const auto len =
        static_cast<std::uint16_t>(static_cast<std::uint32_t>(zlib_stream[zpos + 1]) |
                                   (static_cast<std::uint32_t>(zlib_stream[zpos + 2]) << 8U));
    const auto nlen =
        static_cast<std::uint16_t>(static_cast<std::uint32_t>(zlib_stream[zpos + 3]) |
                                   (static_cast<std::uint32_t>(zlib_stream[zpos + 4]) << 8U));
    if (len != static_cast<std::uint16_t>(~nlen)) {
      return Refused("DecodePngRgb8: corrupted deflate stored block length complement");
    }
    zpos += 5;
    if (std::size_t{len} > (zlib_stream.size() - 4) - zpos ||
        raw.size() + std::size_t{len} > expected_raw_size) {
      return Refused("DecodePngRgb8: deflate block exceeds expected scanline buffer");
    }
    raw.insert(raw.end(), zlib_stream.begin() + static_cast<std::ptrdiff_t>(zpos),
               zlib_stream.begin() + static_cast<std::ptrdiff_t>(zpos + len));
    zpos += len;
  }

  if (zpos + 4 != zlib_stream.size()) {
    return Refused("DecodePngRgb8: trailing bytes after final deflate block");
  }
  const std::uint32_t expected_adler = ReadUint32Be(&zlib_stream[zpos]);
  if (ComputeAdler32(raw) != expected_adler) {
    return Refused("DecodePngRgb8: Adler-32 checksum mismatch");
  }
  if (raw.size() != expected_raw_size) {
    return Refused("DecodePngRgb8: decompressed scanline byte count mismatch");
  }

  std::vector<std::uint8_t> unfiltered(std::size_t{hdr->height} * stride, 0);
  for (std::uint32_t y = 0; y < hdr->height; ++y) {
    const std::uint8_t filter_type = raw[std::size_t{y} * (1 + stride)];
    const std::uint8_t* scan = &raw[(std::size_t{y} * (1 + stride)) + 1];
    std::uint8_t* dst = &unfiltered[std::size_t{y} * stride];
    const std::uint8_t* prev = (y > 0) ? &unfiltered[std::size_t{y - 1} * stride] : nullptr;

    for (std::size_t x = 0; x < stride; ++x) {
      const std::uint8_t a = (x >= src_channels) ? dst[x - src_channels] : 0;
      const std::uint8_t b = (prev != nullptr) ? prev[x] : 0;
      const std::uint8_t c = (prev != nullptr && x >= src_channels) ? prev[x - src_channels] : 0;
      switch (filter_type) {
        case 0:
          dst[x] = scan[x];
          break;
        case 1:
          dst[x] = static_cast<std::uint8_t>(scan[x] + a);
          break;
        case 2:
          dst[x] = static_cast<std::uint8_t>(scan[x] + b);
          break;
        case 3:
          dst[x] = static_cast<std::uint8_t>(
              scan[x] + static_cast<std::uint8_t>((static_cast<unsigned>(a) + b) >> 1U));
          break;
        case 4:
          dst[x] = static_cast<std::uint8_t>(scan[x] + PaethPredictor(a, b, c));
          break;
        default:
          return Refused(std::format("DecodePngRgb8: invalid PNG scanline filter {}", filter_type));
      }
    }
  }

  DecodedPngImage result;
  result.width = hdr->width;
  result.height = hdr->height;
  result.channels = 3;
  const std::size_t num_pixels = std::size_t{hdr->width} * hdr->height;
  result.pixels.resize(num_pixels * 3);
  for (std::size_t i = 0; i < num_pixels; ++i) {
    const std::uint8_t* p = &unfiltered[i * src_channels];
    const std::size_t dst_idx = i * 3;
    if (src_channels == 3 || src_channels == 4) {
      result.pixels[dst_idx + 0] = p[0];
      result.pixels[dst_idx + 1] = p[1];
      result.pixels[dst_idx + 2] = p[2];
    } else {
      result.pixels[dst_idx + 0] = p[0];
      result.pixels[dst_idx + 1] = p[0];
      result.pixels[dst_idx + 2] = p[0];
    }
  }
  return result;
}

std::optional<std::uint64_t> EstimatePngDecodePeakBytes(const PngHeaderInfo& info) noexcept {
  if (info.width == 0 || info.height == 0) {
    return std::nullopt;
  }
  const std::uint64_t channels = (info.channels >= 1 && info.channels <= 4) ? info.channels : 4;
  const std::uint64_t bpp = channels;
  std::uint64_t row_bytes = 0;
  if (__builtin_mul_overflow(static_cast<std::uint64_t>(info.width), bpp, &row_bytes) ||
      __builtin_add_overflow(row_bytes, std::uint64_t{1}, &row_bytes)) {
    return std::nullopt;
  }
  std::uint64_t raw_bytes = 0;
  if (__builtin_mul_overflow(row_bytes, static_cast<std::uint64_t>(info.height), &raw_bytes)) {
    return std::nullopt;
  }
  std::uint64_t pixels = 0;
  if (__builtin_mul_overflow(static_cast<std::uint64_t>(info.width),
                             static_cast<std::uint64_t>(info.height), &pixels)) {
    return std::nullopt;
  }
  std::uint64_t float_rgb_bytes = 0;
  if (__builtin_mul_overflow(pixels, std::uint64_t{3} * sizeof(float), &float_rgb_bytes)) {
    return std::nullopt;
  }
  std::uint64_t total = 0;
  if (__builtin_add_overflow(raw_bytes, float_rgb_bytes, &total)) {
    return std::nullopt;
  }
  return total;
}

// ----------------------------------------------------------------------- audio

std::optional<std::uint64_t> EstimateWavDecodePeakBytes(const WavHeaderInfo& info) noexcept {
  if (info.channels == 0 || info.bits_per_sample == 0) {
    return std::nullopt;
  }
  const std::uint64_t bytes_per_sample = std::max<std::uint64_t>(1, info.bits_per_sample / 8);
  std::uint64_t bytes_per_frame = 0;
  if (__builtin_mul_overflow(static_cast<std::uint64_t>(info.channels), bytes_per_sample,
                             &bytes_per_frame) ||
      bytes_per_frame == 0) {
    return std::nullopt;
  }
  const std::uint64_t frames =
      (info.num_frames > 0) ? info.num_frames : (info.data_bytes / bytes_per_frame);
  std::uint64_t raw_pcm_bytes = 0;
  if (__builtin_mul_overflow(frames, bytes_per_frame, &raw_pcm_bytes)) {
    return std::nullopt;
  }
  std::uint64_t mono_f32_bytes = 0;
  if (__builtin_mul_overflow(frames, static_cast<std::uint64_t>(sizeof(float)), &mono_f32_bytes)) {
    return std::nullopt;
  }
  std::uint64_t total = 0;
  if (__builtin_add_overflow(raw_pcm_bytes, mono_f32_bytes, &total)) {
    return std::nullopt;
  }
  return total;
}

std::expected<WavHeaderInfo, std::string> InspectWavHeader(std::span<const std::uint8_t> bytes,
                                                           std::uint64_t max_bytes,
                                                           double max_duration_seconds) {
  if (max_bytes > 0 && bytes.size() > max_bytes) {
    return Refused(
        std::format("audio size {} bytes exceeds max_bytes bound {}", bytes.size(), max_bytes));
  }
  if (bytes.size() < 12) {
    return Refused("audio data too short for WAV header (less than 12 bytes)");
  }
  if (bytes[0] != 'R' || bytes[1] != 'I' || bytes[2] != 'F' || bytes[3] != 'F' || bytes[8] != 'W' ||
      bytes[9] != 'A' || bytes[10] != 'V' || bytes[11] != 'E') {
    return Refused("unrecognized audio format: missing RIFF/WAVE header");
  }

  bool found_fmt = false;
  bool found_data = false;
  WavHeaderInfo info;
  info.format = "wav";

  std::size_t offset = 12;
  while (offset + 8 <= bytes.size()) {
    const std::string_view chunk_id(reinterpret_cast<const char*>(&bytes[offset]), 4);
    const std::uint32_t chunk_len = static_cast<std::uint32_t>(bytes[offset + 4]) |
                                    (static_cast<std::uint32_t>(bytes[offset + 5]) << 8U) |
                                    (static_cast<std::uint32_t>(bytes[offset + 6]) << 16U) |
                                    (static_cast<std::uint32_t>(bytes[offset + 7]) << 24U);
    const std::size_t payload = offset + 8;
    std::size_t effective_chunk_len = chunk_len;
    if (chunk_id == "data" && chunk_len == 0xFFFFFFFFU) {
      effective_chunk_len = bytes.size() - payload;
    } else if (std::size_t{chunk_len} > bytes.size() - payload) {
      return Refused("truncated WAV chunk payload");
    }

    if (chunk_id == "fmt ") {
      if (chunk_len < 16) {
        return Refused("truncated WAV fmt chunk");
      }
      info.audio_format = static_cast<std::uint16_t>(
          bytes[payload] | (static_cast<std::uint16_t>(bytes[payload + 1]) << 8U));
      info.channels = static_cast<std::uint32_t>(
          bytes[payload + 2] | (static_cast<std::uint32_t>(bytes[payload + 3]) << 8U));
      info.sample_rate = static_cast<std::uint32_t>(bytes[payload + 4]) |
                         (static_cast<std::uint32_t>(bytes[payload + 5]) << 8U) |
                         (static_cast<std::uint32_t>(bytes[payload + 6]) << 16U) |
                         (static_cast<std::uint32_t>(bytes[payload + 7]) << 24U);
      const auto block_align = static_cast<std::uint16_t>(
          bytes[payload + 12] | (static_cast<std::uint16_t>(bytes[payload + 13]) << 8U));
      info.bits_per_sample = static_cast<std::uint32_t>(
          bytes[payload + 14] | (static_cast<std::uint32_t>(bytes[payload + 15]) << 8U));

      if (info.audio_format == 0xFFFEU) {
        if (chunk_len < 40) {
          return Refused("truncated WAVE_FORMAT_EXTENSIBLE fmt chunk");
        }
        static constexpr std::array<std::uint8_t, 14> kKsDataFormatSubtypeTail = {
            0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71};
        for (std::size_t g = 0; g < kKsDataFormatSubtypeTail.size(); ++g) {
          if (bytes[payload + 26 + g] != kKsDataFormatSubtypeTail[g]) {
            return Refused("unsupported WAVE_FORMAT_EXTENSIBLE SubFormat GUID");
          }
        }
        const auto sub_format = static_cast<std::uint16_t>(
            bytes[payload + 24] | (static_cast<std::uint16_t>(bytes[payload + 25]) << 8U));
        info.audio_format = sub_format;
      }

      if (info.audio_format != 1 && info.audio_format != 3) {
        return Refused(
            std::format("unsupported or non-PCM WAV audio format {}", info.audio_format));
      }
      if (info.audio_format == 1) {
        if (info.bits_per_sample != 8 && info.bits_per_sample != 16 && info.bits_per_sample != 24 &&
            info.bits_per_sample != 32) {
          return Refused(std::format("unsupported PCM bit depth {} (expected 8, 16, 24, or 32)",
                                     info.bits_per_sample));
        }
      } else if (info.audio_format == 3) {
        if (info.bits_per_sample != 32) {
          return Refused(std::format("unsupported IEEE float bit depth {} (expected 32)",
                                     info.bits_per_sample));
        }
      }
      if (info.channels == 0 || info.channels > 64) {
        return Refused(std::format("invalid WAV channel count {}", info.channels));
      }
      const std::uint32_t expected_align = info.channels * ((info.bits_per_sample + 7U) / 8U);
      if (block_align != expected_align) {
        return Refused(
            std::format("invalid WAV block_align {} (expected {})", block_align, expected_align));
      }
      found_fmt = true;
    } else if (chunk_id == "data") {
      info.data_offset = payload;
      info.data_bytes = effective_chunk_len;
      found_data = true;
      if (found_fmt) {
        break;
      }
    }

    const std::size_t padded_len = effective_chunk_len + (effective_chunk_len & 1U);
    if (padded_len > bytes.size() - payload) {
      offset = bytes.size();
    } else {
      offset = payload + padded_len;
    }
  }

  if (!found_fmt) {
    return Refused("WAV missing fmt chunk");
  }
  if (!found_data) {
    return Refused("WAV missing data chunk");
  }
  if (info.sample_rate == 0 || info.channels == 0) {
    return Refused("WAV has zero sample rate or channels");
  }

  const std::size_t bytes_per_sample = info.bits_per_sample / 8;
  const std::size_t bytes_per_frame = std::size_t{info.channels} * bytes_per_sample;
  if (bytes_per_frame == 0) {
    return Refused("invalid WAV frame size 0");
  }
  info.num_frames = info.data_bytes / bytes_per_frame;

  const double duration = info.duration_seconds();
  if (max_duration_seconds > 0.0 && duration > max_duration_seconds) {
    return Refused(std::format("audio duration {:.2f}s exceeds max_duration_seconds bound {:.2f}s",
                               duration, max_duration_seconds));
  }

  return info;
}

std::expected<WavHeaderInfo, std::string> InspectAudioHeader(std::span<const std::uint8_t> bytes,
                                                             std::uint64_t max_bytes,
                                                             double max_duration_seconds) {
  if (max_bytes > 0 && bytes.size() > max_bytes) {
    return Refused(
        std::format("audio size {} bytes exceeds max_bytes bound {}", bytes.size(), max_bytes));
  }
  if (bytes.size() < 4) {
    return Refused("audio data too short (less than 4 bytes)");
  }
  // 1. RIFF/WAVE
  if (bytes.size() >= 12 && bytes[0] == 'R' && bytes[1] == 'I' && bytes[2] == 'F' &&
      bytes[3] == 'F' && bytes[8] == 'W' && bytes[9] == 'A' && bytes[10] == 'V' &&
      bytes[11] == 'E') {
    return InspectWavHeader(bytes, max_bytes, max_duration_seconds);
  }
  // 2. FLAC ("fLaC" + STREAMINFO metadata block)
  if (bytes[0] == 'f' && bytes[1] == 'L' && bytes[2] == 'a' && bytes[3] == 'C') {
    if (bytes.size() < 42) {
      return Refused("FLAC header truncated (less than 42 bytes)");
    }
    const std::uint8_t block_type = bytes[4] & 0x7FU;
    const std::uint32_t block_len = (static_cast<std::uint32_t>(bytes[5]) << 16U) |
                                    (static_cast<std::uint32_t>(bytes[6]) << 8U) |
                                    static_cast<std::uint32_t>(bytes[7]);
    if (block_type != 0 || block_len < 34) {
      return Refused("FLAC missing valid STREAMINFO metadata block");
    }
    const std::uint32_t sample_rate = (static_cast<std::uint32_t>(bytes[18]) << 12U) |
                                      (static_cast<std::uint32_t>(bytes[19]) << 4U) |
                                      (static_cast<std::uint32_t>(bytes[20]) >> 4U);
    const std::uint32_t channels = ((static_cast<std::uint32_t>(bytes[20]) >> 1U) & 0x07U) + 1U;
    const std::uint32_t bps = (((static_cast<std::uint32_t>(bytes[20]) & 0x01U) << 4U) |
                               (static_cast<std::uint32_t>(bytes[21]) >> 4U)) +
                              1U;
    const std::uint64_t total_samples = (static_cast<std::uint64_t>(bytes[21] & 0x0FU) << 32U) |
                                        (static_cast<std::uint64_t>(bytes[22]) << 24U) |
                                        (static_cast<std::uint64_t>(bytes[23]) << 16U) |
                                        (static_cast<std::uint64_t>(bytes[24]) << 8U) |
                                        static_cast<std::uint64_t>(bytes[25]);
    if (sample_rate == 0 || channels == 0) {
      return Refused("FLAC STREAMINFO has zero sample rate or channels");
    }
    WavHeaderInfo info{
        .format = "flac",
        .sample_rate = sample_rate,
        .channels = channels,
        .bits_per_sample = bps,
        .audio_format = 1,
        .num_frames = total_samples,
        .data_offset = 42,
        .data_bytes = bytes.size() - 42,
    };
    const double duration = info.duration_seconds();
    if (max_duration_seconds > 0.0 && duration > max_duration_seconds) {
      return Refused(
          std::format("audio duration {:.2f}s exceeds max_duration_seconds bound {:.2f}s", duration,
                      max_duration_seconds));
    }
    return info;
  }
  // 3. OGG ("OggS" page with Vorbis or Opus identification header)
  if (bytes[0] == 'O' && bytes[1] == 'g' && bytes[2] == 'g' && bytes[3] == 'S') {
    if (bytes.size() < 28) {
      return Refused("OGG header truncated (less than 28 bytes)");
    }
    const std::uint8_t num_segments = bytes[26];
    const std::size_t pkt_offset = 27 + std::size_t{num_segments};
    if (pkt_offset > bytes.size()) {
      return Refused("OGG segment table truncated");
    }
    std::size_t first_pkt_len = 0;
    for (std::uint8_t s = 0; s < num_segments; ++s) {
      first_pkt_len += bytes[27 + s];
    }
    if (pkt_offset + first_pkt_len > bytes.size()) {
      return Refused("OGG identification packet truncated");
    }
    const auto pkt = bytes.subspan(pkt_offset, first_pkt_len);
    std::uint32_t sample_rate = 0;
    std::uint32_t channels = 0;
    if (pkt.size() >= 16 && std::string_view(reinterpret_cast<const char*>(pkt.data()), 7) ==
                                std::string_view("\x01vorbis", 7)) {
      channels = pkt[11];
      sample_rate = static_cast<std::uint32_t>(pkt[12]) |
                    (static_cast<std::uint32_t>(pkt[13]) << 8U) |
                    (static_cast<std::uint32_t>(pkt[14]) << 16U) |
                    (static_cast<std::uint32_t>(pkt[15]) << 24U);
    } else if (pkt.size() >= 12 &&
               std::string_view(reinterpret_cast<const char*>(pkt.data()), 8) == "OpusHead") {
      channels = pkt[9];
      sample_rate = 48000;
    } else {
      return Refused("OGG stream missing Vorbis or Opus identification header");
    }
    if (sample_rate == 0 || channels == 0) {
      return Refused("OGG stream has zero sample rate or channels");
    }
    // Scan Ogg pages for highest granule position
    std::uint64_t max_granule = 0;
    std::size_t page_off = 0;
    while (page_off + 27 <= bytes.size() && bytes[page_off] == 'O' && bytes[page_off + 1] == 'g' &&
           bytes[page_off + 2] == 'g' && bytes[page_off + 3] == 'S') {
      std::uint64_t granule = 0;
      for (int b = 7; b >= 0; --b) {
        granule = (granule << 8U) | bytes[page_off + 6 + static_cast<std::size_t>(b)];
      }
      if (granule != 0xFFFFFFFFFFFFFFFFULL && granule > max_granule) {
        max_granule = granule;
      }
      const std::uint8_t segs = bytes[page_off + 26];
      if (page_off + 27 + segs > bytes.size()) break;
      std::size_t body_len = 0;
      for (std::uint8_t s = 0; s < segs; ++s) {
        body_len += bytes[page_off + 27 + s];
      }
      if (body_len > bytes.size() - (page_off + 27 + segs)) break;
      page_off += 27 + segs + body_len;
    }
    WavHeaderInfo info{
        .format = "ogg",
        .sample_rate = sample_rate,
        .channels = channels,
        .bits_per_sample = 16,
        .audio_format = 1,
        .num_frames = max_granule,
        .data_offset = pkt_offset,
        .data_bytes = bytes.size() - pkt_offset,
    };
    const double duration = info.duration_seconds();
    if (max_duration_seconds > 0.0 && duration > max_duration_seconds) {
      return Refused(
          std::format("audio duration {:.2f}s exceeds max_duration_seconds bound {:.2f}s", duration,
                      max_duration_seconds));
    }
    return info;
  }
  // 4. MP3 (optional ID3v2 header followed by MPEG frame sync)
  std::size_t mp3_off = 0;
  if (bytes.size() >= 10 && bytes[0] == 'I' && bytes[1] == 'D' && bytes[2] == '3') {
    const std::uint32_t id3_size = ((static_cast<std::uint32_t>(bytes[6] & 0x7FU) << 21U) |
                                    (static_cast<std::uint32_t>(bytes[7] & 0x7FU) << 14U) |
                                    (static_cast<std::uint32_t>(bytes[8] & 0x7FU) << 7U) |
                                    static_cast<std::uint32_t>(bytes[9] & 0x7FU));
    mp3_off = 10 + std::size_t{id3_size};
    if (mp3_off + 4 > bytes.size()) {
      return Refused("MP3 ID3v2 tag exceeds audio buffer");
    }
  }
  if (mp3_off + 4 <= bytes.size() && bytes[mp3_off] == 0xFFU &&
      (bytes[mp3_off + 1] & 0xE0U) == 0xE0U) {
    const std::uint8_t b1 = bytes[mp3_off + 1];
    const std::uint8_t b2 = bytes[mp3_off + 2];
    const std::uint8_t b3 = bytes[mp3_off + 3];
    const unsigned version_id = (b1 >> 3U) & 0x03U;
    const unsigned layer_id = (b1 >> 1U) & 0x03U;
    const unsigned bitrate_idx = (b2 >> 4U) & 0x0FU;
    const unsigned sr_idx = (b2 >> 2U) & 0x03U;
    const unsigned chan_mode = (b3 >> 6U) & 0x03U;
    if (version_id == 1 || layer_id == 0 || bitrate_idx == 0 || bitrate_idx == 15 || sr_idx == 3) {
      return Refused("invalid MP3 frame header fields");
    }
    static constexpr std::array<std::uint32_t, 3> kMpeg1Sr = {44100, 48000, 32000};
    std::uint32_t sample_rate = kMpeg1Sr[sr_idx];
    if (version_id == 2) {
      sample_rate /= 2;
    } else if (version_id == 0) {
      sample_rate /= 4;
    }
    static constexpr std::array<std::uint32_t, 16> kMpeg1L3BitrateKbps = {
        0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0};
    static constexpr std::array<std::uint32_t, 16> kMpeg2L3BitrateKbps = {
        0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0};
    const std::uint32_t bitrate_kbps =
        (version_id == 3) ? kMpeg1L3BitrateKbps[bitrate_idx] : kMpeg2L3BitrateKbps[bitrate_idx];
    if (bitrate_kbps == 0) {
      return Refused("unsupported MP3 bitrate");
    }
    const std::size_t payload_bytes = bytes.size() - mp3_off;
    const double duration =
        (static_cast<double>(payload_bytes) * 8.0) / (static_cast<double>(bitrate_kbps) * 1000.0);
    const auto num_frames =
        static_cast<std::uint64_t>(std::llround(duration * static_cast<double>(sample_rate)));
    WavHeaderInfo info{
        .format = "mp3",
        .sample_rate = sample_rate,
        .channels = (chan_mode == 3) ? 1U : 2U,
        .bits_per_sample = 16,
        .audio_format = 1,
        .num_frames = num_frames,
        .data_offset = mp3_off,
        .data_bytes = payload_bytes,
    };
    if (max_duration_seconds > 0.0 && info.duration_seconds() > max_duration_seconds) {
      return Refused(
          std::format("audio duration {:.2f}s exceeds max_duration_seconds bound {:.2f}s",
                      info.duration_seconds(), max_duration_seconds));
    }
    return info;
  }

  return Refused("unrecognized audio format: expected WAV, FLAC, OGG, or MP3 header");
}

std::expected<std::vector<float>, std::string> DecodeWavMonoF32(std::span<const std::uint8_t> bytes,
                                                                std::uint64_t max_bytes,
                                                                double max_duration_seconds,
                                                                WavHeaderInfo* out_header) {
  auto header_res = InspectWavHeader(bytes, max_bytes, max_duration_seconds);
  if (!header_res.has_value()) {
    return Refused(std::move(header_res.error()));
  }
  const auto& info = *header_res;
  if (info.num_frames == 0) {
    return Refused("WAV has zero audio frames");
  }
  if (out_header != nullptr) {
    *out_header = info;
  }

  const std::size_t bytes_per_sample = info.bits_per_sample / 8;
  const std::size_t bytes_per_frame = std::size_t{info.channels} * bytes_per_sample;
  const auto data_span = bytes.subspan(info.data_offset, info.data_bytes);

  std::vector<float> mono(static_cast<std::size_t>(info.num_frames));
  for (std::size_t f = 0; f < mono.size(); ++f) {
    double sum = 0.0;
    const std::size_t frame_offset = f * bytes_per_frame;
    for (std::uint32_t c = 0; c < info.channels; ++c) {
      const std::size_t sample_offset = frame_offset + (c * bytes_per_sample);
      float val = 0.0f;
      if (info.audio_format == 1) {
        if (info.bits_per_sample == 8) {
          val = (static_cast<float>(data_span[sample_offset]) - 128.0f) / 128.0f;
        } else if (info.bits_per_sample == 16) {
          const auto raw = static_cast<std::int16_t>(
              static_cast<std::uint16_t>(data_span[sample_offset]) |
              (static_cast<std::uint16_t>(data_span[sample_offset + 1]) << 8U));
          val = static_cast<float>(raw) / 32768.0f;
        } else if (info.bits_per_sample == 24) {
          const auto u = static_cast<std::uint32_t>(data_span[sample_offset]) |
                         (static_cast<std::uint32_t>(data_span[sample_offset + 1]) << 8U) |
                         (static_cast<std::uint32_t>(data_span[sample_offset + 2]) << 16U);
          const auto raw = static_cast<std::int32_t>((u & 0x800000U) != 0U ? (u | 0xFF000000U) : u);
          val = static_cast<float>(raw) / 8388608.0f;
        } else if (info.bits_per_sample == 32) {
          const auto u = static_cast<std::uint32_t>(data_span[sample_offset]) |
                         (static_cast<std::uint32_t>(data_span[sample_offset + 1]) << 8U) |
                         (static_cast<std::uint32_t>(data_span[sample_offset + 2]) << 16U) |
                         (static_cast<std::uint32_t>(data_span[sample_offset + 3]) << 24U);
          const auto raw = static_cast<std::int32_t>(u);
          val = static_cast<float>(raw) / 2147483648.0f;
        }
      } else if (info.audio_format == 3) {
        const auto u = static_cast<std::uint32_t>(data_span[sample_offset]) |
                       (static_cast<std::uint32_t>(data_span[sample_offset + 1]) << 8U) |
                       (static_cast<std::uint32_t>(data_span[sample_offset + 2]) << 16U) |
                       (static_cast<std::uint32_t>(data_span[sample_offset + 3]) << 24U);
        val = std::bit_cast<float>(u);
      }
      sum += static_cast<double>(std::clamp(val, -1.0f, 1.0f));
    }
    mono[f] = static_cast<float>(sum / static_cast<double>(info.channels));
  }
  return mono;
}

std::expected<std::vector<std::uint8_t>, std::string> EncodeWavPcm16(std::span<const float> samples,
                                                                     std::uint32_t sample_rate,
                                                                     std::uint32_t channels) {
  if (sample_rate == 0 || channels == 0) {
    return Refused("sample_rate and channels must be positive");
  }
  if (samples.size() % channels != 0) {
    return Refused("sample buffer size not divisible by channel count");
  }

  const std::size_t num_samples = samples.size();
  if (num_samples > (std::size_t{0xFFFFFFFFU - 36U} / 2U)) {
    return Refused("sample buffer exceeds 32-bit RIFF WAV byte limit");
  }
  const auto data_bytes = static_cast<std::uint32_t>(num_samples * 2);
  const std::uint32_t riff_bytes = 36 + data_bytes;
  const std::uint32_t byte_rate = sample_rate * channels * 2;
  const auto block_align = static_cast<std::uint16_t>(channels * 2);

  std::vector<std::uint8_t> out;
  out.reserve(44 + std::size_t{data_bytes});

  out.push_back('R');
  out.push_back('I');
  out.push_back('F');
  out.push_back('F');
  WriteUint32Le(out, riff_bytes);
  out.push_back('W');
  out.push_back('A');
  out.push_back('V');
  out.push_back('E');

  out.push_back('f');
  out.push_back('m');
  out.push_back('t');
  out.push_back(' ');
  WriteUint32Le(out, 16);
  WriteUint16Le(out, 1);
  WriteUint16Le(out, static_cast<std::uint16_t>(channels));
  WriteUint32Le(out, sample_rate);
  WriteUint32Le(out, byte_rate);
  WriteUint16Le(out, block_align);
  WriteUint16Le(out, 16);

  out.push_back('d');
  out.push_back('a');
  out.push_back('t');
  out.push_back('a');
  WriteUint32Le(out, data_bytes);

  for (const float s : samples) {
    const float clamped = std::clamp(s, -1.0f, 1.0f);
    const auto pcm =
        static_cast<std::int16_t>(std::clamp(std::lrint(clamped * 32767.0f), -32768L, 32767L));
    WriteUint16Le(out, static_cast<std::uint16_t>(pcm));
  }

  return out;
}

// ----------------------------------------------------------------------- video

std::expected<Mp4HeaderInfo, std::string> InspectMp4Header(std::span<const std::uint8_t> bytes,
                                                           std::uint64_t max_bytes) {
  if (max_bytes > 0 && bytes.size() > max_bytes) {
    return Refused(
        std::format("video size {} bytes exceeds max_bytes bound {}", bytes.size(), max_bytes));
  }
  if (bytes.size() < 8) {
    return Refused("video data truncated (less than 8 bytes)");
  }

  constexpr int kMaxMp4BoxDepth = 16;
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  double duration_seconds = 0.0;
  bool found_mvhd = false;

  auto scan_boxes = [&](auto& self, std::span<const std::uint8_t> box_span,
                        int depth) -> std::expected<void, std::string> {
    if (depth > kMaxMp4BoxDepth) {
      return Refused(
          std::format("MP4 box nesting depth {} exceeds maximum {}", depth, kMaxMp4BoxDepth));
    }
    std::size_t offset = 0;
    std::optional<std::uint64_t> stts_samples;
    std::optional<std::uint64_t> stsz_samples;
    while (offset + 8 <= box_span.size()) {
      std::uint64_t box_size = ReadUint32Be(&box_span[offset]);
      const std::string_view type(reinterpret_cast<const char*>(&box_span[offset + 4]), 4);
      std::size_t header_size = 8;
      if (box_size == 1) {
        if (offset + 16 > box_span.size()) {
          return Refused("MP4 64-bit box header truncated");
        }
        box_size = 0;
        for (std::size_t b = 0; b < 8; ++b) {
          box_size = (box_size << 8U) | box_span[offset + 8 + b];
        }
        header_size = 16;
      } else if (box_size == 0) {
        box_size = box_span.size() - offset;
      }
      if (box_size < header_size || box_size > box_span.size() - offset) {
        return Refused("MP4 box size out of bounds");
      }
      const auto payload = box_span.subspan(offset + header_size, box_size - header_size);

      if (type == "moov" || type == "trak" || type == "mdia" || type == "minf" || type == "stbl" ||
          type == "edts" || type == "dinf" || type == "udta") {
        if (auto sub = self(self, payload, depth + 1); !sub.has_value()) {
          return sub;
        }
      } else if (type == "mvhd" && !found_mvhd) {
        if (payload.size() >= 20) {
          const std::uint8_t version = payload[0];
          std::uint32_t timescale = 0;
          std::uint64_t duration = 0;
          if (version == 0 && payload.size() >= 20) {
            timescale = ReadUint32Be(&payload[12]);
            duration = ReadUint32Be(&payload[16]);
          } else if (version == 1 && payload.size() >= 28) {
            timescale = ReadUint32Be(&payload[20]);
            for (std::size_t b = 0; b < 8; ++b) {
              duration = (duration << 8U) | payload[24 + b];
            }
          }
          if (timescale > 0) {
            duration_seconds = static_cast<double>(duration) / static_cast<double>(timescale);
            found_mvhd = true;
          }
        }
      } else if (type == "tkhd") {
        if (payload.size() >= 80) {
          const std::uint8_t version = payload[0];
          const std::size_t dim_offset = (version == 0) ? 76 : 88;
          if (payload.size() >= dim_offset + 8) {
            const auto w =
                (static_cast<std::uint32_t>(payload[dim_offset]) << 8U) | payload[dim_offset + 1];
            const auto h = (static_cast<std::uint32_t>(payload[dim_offset + 4]) << 8U) |
                           payload[dim_offset + 5];
            if (w > 0 && h > 0) {
              width = w;
              height = h;
            }
          }
        }
      } else if (type == "stts") {
        if (payload.size() < 8) {
          return Refused("MP4 stts box truncated (less than 8 bytes)");
        }
        const std::uint32_t entry_count = ReadUint32Be(&payload[4]);
        std::uint64_t table_bytes = 0;
        if (__builtin_mul_overflow(static_cast<std::uint64_t>(entry_count), std::uint64_t{8},
                                   &table_bytes) ||
            table_bytes > payload.size() - 8) {
          return Refused("MP4 stts entry table exceeds box payload");
        }
        std::uint64_t total_samples = 0;
        std::uint64_t total_ticks = 0;
        for (std::uint32_t i = 0; i < entry_count; ++i) {
          const std::size_t entry_off = 8 + (static_cast<std::size_t>(i) * 8);
          const std::uint32_t sample_count = ReadUint32Be(&payload[entry_off]);
          const std::uint32_t sample_delta = ReadUint32Be(&payload[entry_off + 4]);
          if ((sample_delta & 0x80000000U) != 0U) {
            return Refused("MP4 stts has negative or non-monotone sample_delta");
          }
          if (__builtin_add_overflow(total_samples, static_cast<std::uint64_t>(sample_count),
                                     &total_samples)) {
            return Refused("MP4 stts total sample count overflow");
          }
          std::uint64_t entry_ticks = 0;
          if (__builtin_mul_overflow(static_cast<std::uint64_t>(sample_count),
                                     static_cast<std::uint64_t>(sample_delta), &entry_ticks) ||
              __builtin_add_overflow(total_ticks, entry_ticks, &total_ticks)) {
            return Refused("MP4 stts cumulative duration overflow");
          }
        }
        stts_samples = total_samples;
      } else if (type == "stsz") {
        if (payload.size() < 12) {
          return Refused("MP4 stsz box truncated (less than 12 bytes)");
        }
        const std::uint32_t sample_size = ReadUint32Be(&payload[4]);
        const std::uint32_t sample_count = ReadUint32Be(&payload[8]);
        if (sample_size == 0) {
          std::uint64_t table_bytes = 0;
          if (__builtin_mul_overflow(static_cast<std::uint64_t>(sample_count), std::uint64_t{4},
                                     &table_bytes) ||
              table_bytes > payload.size() - 12) {
            return Refused("MP4 stsz entry table exceeds box payload");
          }
          std::uint64_t total_size = 0;
          for (std::uint32_t i = 0; i < sample_count; ++i) {
            const std::uint32_t sz = ReadUint32Be(&payload[12 + (static_cast<std::size_t>(i) * 4)]);
            if (__builtin_add_overflow(total_size, static_cast<std::uint64_t>(sz), &total_size)) {
              return Refused("MP4 stsz cumulative sample size overflow");
            }
          }
        } else {
          std::uint64_t total_size = 0;
          if (__builtin_mul_overflow(static_cast<std::uint64_t>(sample_size),
                                     static_cast<std::uint64_t>(sample_count), &total_size)) {
            return Refused("MP4 stsz total sample size overflow");
          }
        }
        stsz_samples = sample_count;
      }
      offset += box_size;
    }
    if (stts_samples.has_value() && stsz_samples.has_value() && *stts_samples != *stsz_samples) {
      return Refused(std::format("MP4 stts sample count {} does not match stsz sample count {}",
                                 *stts_samples, *stsz_samples));
    }
    return {};
  };

  if (auto res = scan_boxes(scan_boxes, bytes, 0); !res.has_value()) {
    return Refused(std::move(res.error()));
  }

  if (!found_mvhd) {
    return Refused("MP4 missing or truncated mvhd header box");
  }
  if (width == 0) width = 1280;
  if (height == 0) height = 720;

  return Mp4HeaderInfo{
      .width = width,
      .height = height,
      .duration_seconds = duration_seconds,
  };
}

// ----------------------------------------------------------------- safetensors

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

}  // namespace llmp::base
