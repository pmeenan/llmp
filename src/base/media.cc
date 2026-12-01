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
#include <cstring>
#include <expected>
#include <format>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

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

namespace {

std::uint32_t Le16(std::span<const std::uint8_t> b, std::size_t at) noexcept {
  return static_cast<std::uint32_t>(b[at]) | (static_cast<std::uint32_t>(b[at + 1]) << 8U);
}

std::uint32_t Le32(std::span<const std::uint8_t> b, std::size_t at) noexcept {
  return Le16(b, at) | (Le16(b, at + 2) << 16U);
}

std::uint32_t Be32(std::span<const std::uint8_t> b, std::size_t at) noexcept {
  return ReadUint32Be(&b[at]);
}

std::uint64_t Be64(std::span<const std::uint8_t> b, std::size_t at) noexcept {
  return (std::uint64_t{Be32(b, at)} << 32U) | Be32(b, at + 4);
}

constexpr std::uint32_t FourCc(std::string_view s) noexcept {
  return (static_cast<std::uint32_t>(static_cast<std::uint8_t>(s[0])) << 24U) |
         (static_cast<std::uint32_t>(static_cast<std::uint8_t>(s[1])) << 16U) |
         (static_cast<std::uint32_t>(static_cast<std::uint8_t>(s[2])) << 8U) |
         static_cast<std::uint32_t>(static_cast<std::uint8_t>(s[3]));
}

std::string FourCcText(std::uint32_t v) {
  std::string out;
  for (unsigned shift = 24;; shift -= 8) {
    const char c = static_cast<char>((v >> shift) & 0xFFU);
    out.push_back(c >= 0x20 && c < 0x7F ? c : '?');
    if (shift == 0) break;
  }
  return out;
}

// --------------------------------------------------------------- GIF

// GIF87a/GIF89a as Pillow 12.3.0's GifImagePlugin opens it: the logical
// screen (offset 6), grown to the first image descriptor's extent
// (left + width, top + height) when that is larger, which Pillow's _seek(0)
// does; extensions' sub-blocks are skipped and so is any other byte, and a
// file without an image descriptor before its trailer or end is refused
// ("no more images in GIF file").
std::expected<ImageHeaderInfo, std::string> InspectGif(std::span<const std::uint8_t> b) {
  if (b.size() < 13) return Refused("truncated GIF: missing logical screen descriptor");
  std::uint32_t width = Le16(b, 6);
  std::uint32_t height = Le16(b, 8);
  const std::uint8_t flags = b[10];
  std::size_t at = 13;
  if ((flags & 0x80U) != 0U) at += std::size_t{3} << ((flags & 7U) + 1U);
  while (true) {
    if (at >= b.size() || b[at] == 0x3B) return Refused("GIF has no image descriptor");
    const std::uint8_t kind = b[at++];
    if (kind == 0x21) {  // extension: label, then sub-blocks to a zero length
      if (at >= b.size()) return Refused("truncated GIF extension");
      ++at;
      while (true) {
        if (at >= b.size()) return Refused("truncated GIF extension sub-block");
        const std::size_t n = b[at++];
        if (n == 0) break;
        if (n > b.size() - at) return Refused("truncated GIF extension sub-block");
        at += n;
      }
    } else if (kind == 0x2C) {
      if (b.size() - at < 9) return Refused("truncated GIF image descriptor");
      width = std::max(width, Le16(b, at) + Le16(b, at + 4));
      height = std::max(height, Le16(b, at + 2) + Le16(b, at + 6));
      break;
    }
  }
  return ImageHeaderInfo{.format = "gif", .width = width, .height = height, .channels = 3};
}

// --------------------------------------------------------------- BMP

// A Windows/OS2 bitmap as Pillow 12.3.0's BmpImagePlugin opens one: "BM",
// the 14-byte file header, then a BITMAPCOREHEADER (12 bytes: 16-bit
// width and height) or an info header of 40, 52, 56, 64, 108 or 124 bytes
// (32-bit width and height read unsigned, as Pillow reads them; a height
// whose top byte is 0xFF is top-down rows, its size 2^32 minus the field).
// Pillow's limit: a depth in its BIT2MODE (1, 4, 8, 16, 24 or 32 bits); the
// size itself is bounded by max_pixels.
std::expected<ImageHeaderInfo, std::string> InspectBmp(std::span<const std::uint8_t> b) {
  if (b.size() < 18) return Refused("truncated BMP: missing info header size");
  const std::uint32_t header = Le32(b, 14);
  if (header != 12 && header != 40 && header != 52 && header != 56 && header != 64 &&
      header != 108 && header != 124)
    return Refused(std::format("unsupported BMP info header size {}", header));
  if (b.size() - 14 < header) return Refused("truncated BMP info header");
  std::uint64_t width = 0;
  std::uint64_t height = 0;
  std::uint32_t bits = 0;
  if (header == 12) {
    width = Le16(b, 18);
    height = Le16(b, 20);
    bits = Le16(b, 24);
  } else {
    width = Le32(b, 18);
    height = Le32(b, 22);
    if (b[25] == 0xFF) height = (std::uint64_t{1} << 32U) - height;  // top-down rows
    bits = Le16(b, 28);
  }
  if (bits != 1 && bits != 4 && bits != 8 && bits != 16 && bits != 24 && bits != 32)
    return Refused(std::format("unsupported BMP pixel depth {}", bits));
  return ImageHeaderInfo{.format = "bmp",
                         .width = static_cast<std::uint32_t>(width),
                         .height = static_cast<std::uint32_t>(height),
                         .channels = bits == 32 ? 4U : 3U};
}

// -------------------------------------------------------------- TIFF

// The bytes each TIFF field type's values take (TiffImagePlugin's
// _load_dispatch, Pillow 12.3.0); 0 for a type it does not know, which it
// skips.
std::uint64_t TiffUnit(std::uint32_t type) {
  switch (type) {
    case 1:
    case 2:
    case 6:
    case 7:
      return 1;  // BYTE, ASCII, SBYTE, UNDEFINED
    case 3:
    case 8:
      return 2;  // SHORT, SSHORT
    case 4:
    case 9:
    case 11:
    case 13:
      return 4;  // LONG, SLONG, FLOAT, IFD
    case 5:
    case 10:
    case 12:
    case 16:
      return 8;  // RATIONALs, DOUBLE, LONG8
    default:
      return 0;  // SLONG8 and IFD8 (17, 18) among them: Pillow 12.3.0 skips them
  }
}

// Pillow's TiffImagePlugin PREFIXES for classic TIFF: II or MM, then 42 in
// either byte order.
bool ClassicTiffHeader(std::span<const std::uint8_t> b) noexcept {
  if (b.size() < 4) return false;
  const bool order = (b[0] == 'I' && b[1] == 'I') || (b[0] == 'M' && b[1] == 'M');
  return order && ((b[2] == 0x2A && b[3] == 0) || (b[2] == 0 && b[3] == 0x2A));
}

bool BigTiffHeader(std::span<const std::uint8_t> b) noexcept {
  if (b.size() < 4) return false;
  return (b[0] == 'I' && b[1] == 'I' && b[2] == 0x2B && b[3] == 0) ||
         (b[0] == 'M' && b[1] == 'M' && b[2] == 0 && b[3] == 0x2B);
}

// A classic TIFF's IFD0 entries, every offset checked against the buffer.
struct TiffReader {
  std::span<const std::uint8_t> b;
  bool little = true;
  std::uint64_t Read(std::uint64_t at, std::size_t n) const noexcept {
    std::uint64_t v = 0;
    for (std::size_t i = 0; i < n; ++i)
      v = (v << 8U) | b[static_cast<std::size_t>(at + (little ? n - 1 - i : i))];
    return v;
  }
};

struct TiffEntry {
  std::uint32_t tag = 0;
  std::uint32_t type = 0;
  std::uint64_t count = 0;
  std::uint64_t value_at = 0;  // where the values start (inline or at the offset)
  bool values_inside = false;  // the values lie within the buffer
};

// IFD0's entries in order. Refuses an IFD offset or entry table outside the
// buffer (Pillow's _ensure_read fails the open there); an entry whose
// out-of-line values lie past the end ends the list there (Pillow's
// _safe_read raises and the load keeps only the entries before it).
std::expected<std::vector<TiffEntry>, std::string> TiffIfd0(const TiffReader& r) {
  const std::uint64_t ifd = r.Read(4, 4);
  if (ifd > r.b.size() || r.b.size() - ifd < 2) return Refused("TIFF IFD0 offset is out of bounds");
  const std::uint64_t count = r.Read(ifd, 2);
  if (count * 12 > r.b.size() - ifd - 2) return Refused("truncated TIFF IFD0 entries");
  std::vector<TiffEntry> out;
  out.reserve(static_cast<std::size_t>(count));
  for (std::uint64_t i = 0; i < count; ++i) {
    const std::uint64_t entry = ifd + 2 + (12 * i);
    TiffEntry e{.tag = static_cast<std::uint32_t>(r.Read(entry, 2)),
                .type = static_cast<std::uint32_t>(r.Read(entry + 2, 2)),
                .count = r.Read(entry + 4, 4),
                .value_at = entry + 8};
    const std::uint64_t size = e.count * TiffUnit(e.type);  // count < 2^32, unit <= 8
    if (size > 4) e.value_at = r.Read(entry + 8, 4);
    e.values_inside = e.value_at <= r.b.size() && size <= r.b.size() - e.value_at;
    if (!e.values_inside) break;
    out.push_back(e);
  }
  return out;
}

std::expected<ImageHeaderInfo, std::string> InspectTiff(std::span<const std::uint8_t> b) {
  if (BigTiffHeader(b)) return Refused("BigTIFF images are not supported (classic TIFF is)");
  if (b.size() < 8) return Refused("truncated TIFF header");
  const TiffReader r{.b = b, .little = b[0] == 'I'};
  auto entries = TiffIfd0(r);
  if (!entries) return Refused(entries.error());
  std::optional<std::uint64_t> width;
  std::optional<std::uint64_t> height;
  std::uint64_t samples = 1;
  for (const TiffEntry& e : *entries) {
    if (e.tag != 256 && e.tag != 257 && e.tag != 277) continue;
    if (e.type != 3 && e.type != 4)
      return Refused(std::format("TIFF tag {} has type {}, not SHORT or LONG", e.tag, e.type));
    if (e.count == 0 || !e.values_inside) continue;
    const std::uint64_t v = r.Read(e.value_at, e.type == 3 ? 2 : 4);
    if (e.tag == 256) width = v;
    if (e.tag == 257) height = v;
    if (e.tag == 277) samples = v;
  }
  if (!width || !height) return Refused("TIFF IFD0 lacks ImageWidth or ImageLength");
  return ImageHeaderInfo{.format = "tiff",
                         .width = static_cast<std::uint32_t>(*width),
                         .height = static_cast<std::uint32_t>(*height),
                         .channels = static_cast<std::uint32_t>(samples)};
}

// ---------------------------------------------------------- ISO-BMFF

struct Box {
  std::uint32_t type = 0;
  std::size_t body = 0;  // first byte past the header
  std::size_t end = 0;   // one past the box
};

// The box at `at`, which must lie within [at, limit): a 32-bit size, a
// 64-bit largesize (size 1) or the rest of the parent (size 0), a 'uuid'
// box's 16-byte extended type skipped.
std::expected<Box, std::string> ReadBox(std::span<const std::uint8_t> b, std::size_t at,
                                        std::size_t limit) {
  if (limit - at < 8) return Refused("truncated ISO-BMFF box header");
  std::uint64_t size = Be32(b, at);
  Box box{.type = Be32(b, at + 4), .body = at + 8};
  if (size == 1) {
    if (limit - at < 16) return Refused("truncated ISO-BMFF box largesize");
    size = Be64(b, at + 8);
    box.body = at + 16;
  } else if (size == 0) {
    size = limit - at;
  }
  if (box.type == FourCc("uuid")) box.body += 16;
  if (size < box.body - at || size > limit - at)
    return Refused(
        std::format("ISO-BMFF '{}' box size {} is out of bounds", FourCcText(box.type), size));
  box.end = at + static_cast<std::size_t>(size);
  return box;
}

// The child boxes of [begin, end), in order.
std::expected<std::vector<Box>, std::string> Children(std::span<const std::uint8_t> b,
                                                      std::size_t begin, std::size_t end) {
  std::vector<Box> out;
  for (std::size_t at = begin; at < end;) {
    auto box = ReadBox(b, at, end);
    if (!box) return Refused(box.error());
    out.push_back(*box);
    at = box->end;
  }
  return out;
}

// A FullBox's version; its children or fields start at body + 4.
std::expected<std::uint8_t, std::string> FullBoxVersion(std::span<const std::uint8_t> b,
                                                        const Box& box) {
  if (box.end - box.body < 4)
    return Refused(std::format("truncated ISO-BMFF '{}' full box", FourCcText(box.type)));
  return b[box.body];
}

// A bounds-checked reader over one box's fields.
struct Fields {
  std::span<const std::uint8_t> b;
  std::size_t at = 0;
  std::size_t end = 0;
  bool ok = true;
  std::uint64_t Take(std::size_t n) {
    if (!ok || end - at < n) {
      ok = false;
      return 0;
    }
    std::uint64_t v = 0;
    for (std::size_t i = 0; i < n; ++i) v = (v << 8U) | b[at + i];
    at += n;
    return v;
  }
};

enum class Transform : std::uint8_t { kRotate, kMirror };

struct HeifFacts {
  ImageHeaderInfo info;  // the size after the crop, before rotation or mirroring
  // The primary item's transformative properties in 'ipma' order: a
  // rotation's anticlockwise quarter turns, a mirror's axis.
  std::vector<std::pair<Transform, std::uint32_t>> transforms;
  std::optional<ImageCrop> crop;  // within the coded 'ispe' image (HEIF only)
};

// libheif 1.23's Fraction (libheif/box.cc, MAX_FRACTION_VALUE 0x10000 in
// security_limits.h), reproduced operation for operation so the clean
// aperture rounds as libheif rounds it.
struct Fraction {
  std::int32_t n = 0;
  std::int32_t d = 1;
};

constexpr std::int64_t kMaxFractionValue = 0x10000;

// Fraction(int32_t, int32_t): precision reduced until the denominator, and
// then (with a denominator above 1) the numerator, is within 0x10000.
Fraction Fraction32(std::int32_t num, std::int32_t den) {
  while (den > kMaxFractionValue || den < -kMaxFractionValue) {
    num /= 2;
    den /= 2;
  }
  while (den > 1 && (num > kMaxFractionValue || num < -kMaxFractionValue)) {
    num /= 2;
    den /= 2;
  }
  return {num, den};
}

// Fraction(int64_t, int64_t): halved, rounding away from zero, until both fit int32.
Fraction Fraction64(std::int64_t num, std::int64_t den) {
  constexpr std::int64_t lo = INT32_MIN;
  constexpr std::int64_t hi = INT32_MAX;
  while (num < lo || num > hi || den < lo || den > hi) {
    num = (num + (num >= 0 ? 1 : -1)) / 2;
    den = (den + (den >= 0 ? 1 : -1)) / 2;
  }
  return {static_cast<std::int32_t>(num), static_cast<std::int32_t>(den)};
}

// Fraction::from_signed: refused outside int32 or with a zero denominator.
std::optional<Fraction> FractionChecked(std::int64_t num, std::int64_t den) {
  constexpr std::int64_t lo = INT32_MIN;
  constexpr std::int64_t hi = INT32_MAX;
  if (num < lo || num > hi || den < lo || den > hi) return std::nullopt;
  const Fraction f = Fraction32(static_cast<std::int32_t>(num), static_cast<std::int32_t>(den));
  if (f.d == 0) return std::nullopt;
  return f;
}

Fraction Plus(Fraction a, Fraction b) {
  if (a.d == b.d) return Fraction64(std::int64_t{a.n} + b.n, a.d);
  return Fraction64((std::int64_t{a.n} * b.d) + (std::int64_t{b.n} * a.d), std::int64_t{a.d} * b.d);
}

Fraction Minus(Fraction a, Fraction b) {
  if (a.d == b.d) return Fraction64(std::int64_t{a.n} - b.n, a.d);
  return Fraction64((std::int64_t{a.n} * b.d) - (std::int64_t{b.n} * a.d), std::int64_t{a.d} * b.d);
}

Fraction PlusInt(Fraction a, std::int64_t v) { return Fraction64(a.n + (v * a.d), a.d); }
Fraction DividedBy(Fraction a, std::int64_t v) { return Fraction64(a.n, std::int64_t{a.d} * v); }

// round_down (truncation) and round ((n + d / 2) / d, truncating); nullopt
// for a zero denominator, which libheif would divide by.
std::optional<std::int64_t> RoundDown(Fraction a) {
  if (a.d == 0) return std::nullopt;
  return static_cast<std::int32_t>(std::int64_t{a.n} / a.d);
}
std::optional<std::int64_t> RoundNearest(Fraction a) {
  if (a.d == 0) return std::nullopt;
  return static_cast<std::int32_t>((std::int64_t{a.n} + (std::int64_t{a.d} / 2)) / a.d);
}

// The crop libheif 1.23 applies for a 'clap' on a width x height image:
// Box_clap::parse's checked fractions, Box_clap::get_crop (pcX = horizOff +
// (width - 1)/2; left = round_down(pcX - (clapWidth - 1)/2); top =
// round(pcY - (clapHeight - 1)/2) likewise; right = round(clapWidth - 1 +
// left); bottom = round(clapHeight - 1 + top)), then
// ImageItem::decode_image's clamp (left and top at least 0; a right or
// bottom at or past the edge, compared unsigned, set to the last column or
// row) and its refusal of an empty rectangle.
std::expected<ImageCrop, std::string> CleanAperture(const std::array<std::uint32_t, 8>& c,
                                                    std::uint32_t width, std::uint32_t height) {
  const auto cw = FractionChecked(c[0], c[1]);
  const auto ch = FractionChecked(c[2], c[3]);
  const auto ho = FractionChecked(static_cast<std::int32_t>(c[4]), c[5]);
  const auto vo = FractionChecked(static_cast<std::int32_t>(c[6]), c[7]);
  if (!cw || !ch || !ho || !vo)
    return Refused("HEIF 'clap' has a fraction outside int32 or a zero denominator");
  if (width == 0 || height == 0) return Refused("HEIF 'clap' on an image with zero size");
  const auto half_w = FractionChecked(std::int64_t{width} - 1, 2);
  const auto half_h = FractionChecked(std::int64_t{height} - 1, 2);
  if (!half_w || !half_h) return Refused("HEIF 'clap' on an image wider than 2^31");
  const Fraction left_f = Minus(Plus(*ho, *half_w), DividedBy(PlusInt(*cw, -1), 2));
  const Fraction top_f = Minus(Plus(*vo, *half_h), DividedBy(PlusInt(*ch, -1), 2));
  const auto left0 = RoundDown(left_f);
  const auto top0 = RoundNearest(top_f);
  if (!left0 || !top0) return Refused("HEIF 'clap' rounds through a zero denominator");
  const auto right0 = RoundNearest(PlusInt(PlusInt(*cw, -1), *left0));
  const auto bottom0 = RoundNearest(PlusInt(PlusInt(*ch, -1), *top0));
  if (!right0 || !bottom0) return Refused("HEIF 'clap' rounds through a zero denominator");
  std::int64_t left = std::max<std::int64_t>(*left0, 0);
  std::int64_t top = std::max<std::int64_t>(*top0, 0);
  std::int64_t right = *right0;
  std::int64_t bottom = *bottom0;
  // The truncating cast is the test: a negative edge wraps high and clamps (cmp_ would not).
  // NOLINTBEGIN(modernize-use-integer-sign-comparison)
  if (static_cast<std::uint32_t>(right) >= width) right = std::int64_t{width} - 1;
  if (static_cast<std::uint32_t>(bottom) >= height) bottom = std::int64_t{height} - 1;
  // NOLINTEND(modernize-use-integer-sign-comparison)
  if (left > right || top > bottom) return Refused("HEIF 'clap' crops to an empty rectangle");
  return ImageCrop{.left = static_cast<std::uint32_t>(left),
                   .top = static_cast<std::uint32_t>(top),
                   .width = static_cast<std::uint32_t>(right - left + 1),
                   .height = static_cast<std::uint32_t>(bottom - top + 1)};
}

bool HeifBrand(std::uint32_t brand) noexcept {
  return brand == FourCc("heic") || brand == FourCc("heix") || brand == FourCc("heim") ||
         brand == FourCc("heis") || brand == FourCc("hevc") || brand == FourCc("hevx") ||
         brand == FourCc("mif1") || brand == FourCc("msf1");
}

bool AvifBrand(std::uint32_t brand) noexcept {
  return brand == FourCc("avif") || brand == FourCc("avis");
}

// Whether the file starts with an 'ftyp' box naming a HEIF or AVIF brand.
bool IsHeifFamily(std::span<const std::uint8_t> b) {
  if (b.size() < 16 || Be32(b, 4) != FourCc("ftyp")) return false;
  auto ftyp = ReadBox(b, 0, b.size());
  if (!ftyp || ftyp->end - ftyp->body < 8) return false;
  const auto brand = [&](std::uint32_t v) { return HeifBrand(v) || AvifBrand(v); };
  if (brand(Be32(b, ftyp->body))) return true;
  for (std::size_t at = ftyp->body + 8; ftyp->end - at >= 4; at += 4)
    if (brand(Be32(b, at))) return true;
  return false;
}

// HEIF (ISO/IEC 23008-12) and AVIF (AV1 image file format) still images:
// the top-level 'meta' FullBox with a 'pict' handler, its primary item
// ('pitm'), that item's type ('iinf'/'infe' version 2 or 3; a 'grid' takes
// its tiles' coded type through 'iref' 'dimg'), and its properties
// ('iprp': 'ipco' in order, 'ipma' associations by 1-based index). The
// primary item's first 'ispe' is the coded size. HEIF's 'clap' crops it as
// libheif does (CleanAperture), and must come before any 'irot'/'imir' in
// 'ipma' order (MIAF's order; libheif would crop the rotated image
// otherwise); AVIF's is ignored, as Pillow 12's AVIF plugin decodes without
// it (libavif does not crop). Two irot, imir or clap on the item are
// refused, as libheif refuses them. The structure is a fixed set of levels,
// walked without recursion.
std::expected<HeifFacts, std::string> ParseHeif(std::span<const std::uint8_t> b) {
  auto top = Children(b, 0, b.size());
  if (!top) return Refused(top.error());
  const Box* meta = nullptr;
  for (const Box& box : *top) {
    if (box.type == FourCc("meta")) {
      meta = &box;
      break;
    }
  }
  if (meta == nullptr) return Refused("HEIF file has no 'meta' box");
  if (auto v = FullBoxVersion(b, *meta); !v) return Refused(v.error());
  auto meta_children = Children(b, meta->body + 4, meta->end);
  if (!meta_children) return Refused(meta_children.error());

  std::optional<std::uint32_t> primary;
  bool pict = false;
  struct Item {
    std::uint32_t id = 0;
    std::uint32_t type = 0;
  };
  std::vector<Item> items;
  std::vector<Box> properties;  // ipco's children, index i + 1
  std::vector<Box> ipmas;
  std::vector<std::uint32_t> tiles;
  const Box* iref = nullptr;
  for (const Box& box : *meta_children) {
    const std::uint32_t t = box.type;
    if (t == FourCc("hdlr")) {
      if (auto v = FullBoxVersion(b, box); !v) return Refused(v.error());
      Fields f{.b = b, .at = box.body + 4, .end = box.end};
      f.Take(4);  // pre_defined
      const auto handler = static_cast<std::uint32_t>(f.Take(4));
      if (!f.ok) return Refused("truncated HEIF 'hdlr' box");
      pict = handler == FourCc("pict");
    } else if (t == FourCc("pitm")) {
      auto v = FullBoxVersion(b, box);
      if (!v) return Refused(v.error());
      Fields f{.b = b, .at = box.body + 4, .end = box.end};
      primary = static_cast<std::uint32_t>(f.Take(*v == 0 ? 2 : 4));
      if (!f.ok) return Refused("truncated HEIF 'pitm' box");
      // FFmpeg's demuxer reads pitm's item as 16 bits whatever its version
      // (mov.c, mov_read_pitm): a wider one would name another item there.
      if (primary > 0xFFFF) return Refused("HEIF primary item IDs above 65535 are not decoded");
    } else if (t == FourCc("iinf")) {
      auto v = FullBoxVersion(b, box);
      if (!v) return Refused(v.error());
      Fields f{.b = b, .at = box.body + 4, .end = box.end};
      f.Take(*v == 0 ? 2 : 4);  // entry_count; the child boxes are read instead
      if (!f.ok) return Refused("truncated HEIF 'iinf' box");
      auto entries = Children(b, f.at, box.end);
      if (!entries) return Refused(entries.error());
      for (const Box& infe : *entries) {
        if (infe.type != FourCc("infe")) continue;
        auto iv = FullBoxVersion(b, infe);
        if (!iv) return Refused(iv.error());
        if (*iv < 2) continue;  // no item_type: not an image item
        Fields g{.b = b, .at = infe.body + 4, .end = infe.end};
        const auto id = static_cast<std::uint32_t>(g.Take(*iv == 2 ? 2 : 4));
        const auto protection = g.Take(2);
        const auto type = static_cast<std::uint32_t>(g.Take(4));
        if (!g.ok) return Refused("truncated HEIF 'infe' box");
        items.push_back({.id = id, .type = protection != 0 ? 0U : type});
      }
    } else if (t == FourCc("iprp")) {
      auto parts = Children(b, box.body, box.end);
      if (!parts) return Refused(parts.error());
      for (const Box& part : *parts) {
        if (part.type == FourCc("ipco")) {
          if (!properties.empty()) return Refused("HEIF file has two 'ipco' boxes");
          auto props = Children(b, part.body, part.end);
          if (!props) return Refused(props.error());
          properties = std::move(*props);
        } else if (part.type == FourCc("ipma")) {
          ipmas.push_back(part);
        }
      }
    } else if (t == FourCc("iref")) {
      iref = &box;
    }
  }
  if (!pict) return Refused("HEIF 'meta' box has no 'pict' handler");
  if (!primary) return Refused("HEIF file has no primary item ('pitm')");

  // Items sorted by id, so lookups and the duplicate check stay n log n.
  std::ranges::sort(items, {}, &Item::id);
  for (std::size_t i = 1; i < items.size(); ++i)
    if (items[i].id == items[i - 1].id)
      return Refused(std::format("HEIF item {} is described twice", items[i].id));
  const auto type_of = [&](std::uint32_t id) -> std::optional<std::uint32_t> {
    const auto it = std::ranges::lower_bound(items, id, {}, &Item::id);
    if (it == items.end() || it->id != id) return std::nullopt;
    return it->type;
  };
  const auto primary_type = type_of(*primary);
  if (!primary_type) return Refused(std::format("HEIF primary item {} has no 'infe'", *primary));
  std::uint32_t coded = *primary_type;
  if (coded == FourCc("grid")) {
    // The grid's tiles: its 'dimg' references, which must share one coded type.
    if (iref != nullptr) {
      auto v = FullBoxVersion(b, *iref);
      if (!v) return Refused(v.error());
      const std::size_t id_bytes = *v == 0 ? 2 : 4;
      auto refs = Children(b, iref->body + 4, iref->end);
      if (!refs) return Refused(refs.error());
      for (const Box& ref : *refs) {
        Fields f{.b = b, .at = ref.body, .end = ref.end};
        const auto from = f.Take(id_bytes);
        const auto n = f.Take(2);
        if (!f.ok) return Refused("truncated HEIF 'iref' entry");
        for (std::uint64_t i = 0; i < n; ++i) {
          const auto to = static_cast<std::uint32_t>(f.Take(id_bytes));
          if (!f.ok) return Refused("truncated HEIF 'iref' entry");
          if (ref.type == FourCc("dimg") && from == *primary) tiles.push_back(to);
        }
      }
    }
    if (tiles.empty()) return Refused("HEIF grid item has no tiles ('dimg')");
    std::optional<std::uint32_t> tile_type;
    for (std::uint32_t tile : tiles) {
      const auto tt = type_of(tile);
      if (!tt) return Refused(std::format("HEIF grid tile {} has no 'infe'", tile));
      if (tile_type && *tile_type != *tt) return Refused("HEIF grid tiles mix coded types");
      tile_type = *tt;  // NOLINT(bugprone-optional-value-conversion): !tt returned above
    }
    coded = *tile_type;
  }
  if (coded != FourCc("hvc1") && coded != FourCc("av01"))
    return Refused(std::format("HEIF primary item type '{}' is not supported (hvc1, av01, grid)",
                               *primary_type == 0 ? std::string("protected") : FourCcText(coded)));

  // The primary item's properties, in association order.
  HeifFacts facts;
  facts.info.format = coded == FourCc("av01") ? "avif" : "heif";
  facts.info.channels = 3;
  bool have_ispe = false;
  const bool avif = coded == FourCc("av01");
  std::optional<std::array<std::uint32_t, 8>> clap;
  bool have_rotation = false;
  bool have_mirror = false;
  for (const Box& ipma : ipmas) {
    auto v = FullBoxVersion(b, ipma);
    if (!v) return Refused(v.error());
    const bool wide = (b[ipma.body + 3] & 1U) != 0U;  // flags & 1: 15-bit indices
    Fields f{.b = b, .at = ipma.body + 4, .end = ipma.end};
    const std::uint64_t entries = f.Take(4);
    for (std::uint64_t e = 0; e < entries && f.ok; ++e) {
      const auto id = static_cast<std::uint32_t>(f.Take(*v < 1 ? 2 : 4));
      const std::uint64_t n = f.Take(1);
      for (std::uint64_t a = 0; a < n && f.ok; ++a) {
        const std::uint64_t raw = f.Take(wide ? 2 : 1);
        const std::uint64_t index = raw & (wide ? 0x7FFFU : 0x7FU);
        if (!f.ok) break;
        if (index == 0) continue;
        if (index > properties.size())
          return Refused(std::format("HEIF 'ipma' property index {} is past 'ipco''s {}", index,
                                     properties.size()));
        if (id != *primary) continue;
        const Box& prop = properties[index - 1];
        if (prop.type == FourCc("ispe") && !have_ispe) {
          if (auto pv = FullBoxVersion(b, prop); !pv) return Refused(pv.error());
          Fields g{.b = b, .at = prop.body + 4, .end = prop.end};
          facts.info.width = static_cast<std::uint32_t>(g.Take(4));
          facts.info.height = static_cast<std::uint32_t>(g.Take(4));
          if (!g.ok) return Refused("truncated HEIF 'ispe' property");
          have_ispe = true;
        } else if (prop.type == FourCc("irot")) {
          if (prop.end - prop.body < 1) return Refused("truncated HEIF 'irot' property");
          if (have_rotation) return Refused("HEIF primary item has two 'irot' properties");
          have_rotation = true;
          facts.transforms.emplace_back(Transform::kRotate, b[prop.body] & 3U);
        } else if (prop.type == FourCc("imir")) {
          if (prop.end - prop.body < 1) return Refused("truncated HEIF 'imir' property");
          if (have_mirror) return Refused("HEIF primary item has two 'imir' properties");
          have_mirror = true;
          facts.transforms.emplace_back(Transform::kMirror, b[prop.body] & 1U);
        } else if (prop.type == FourCc("clap") && !avif) {
          // widthN/D, heightN/D, horizOffN/D, vertOffN/D.
          Fields g{.b = b, .at = prop.body, .end = prop.end};
          std::array<std::uint32_t, 8> c{};
          for (auto& x : c) x = static_cast<std::uint32_t>(g.Take(4));
          if (!g.ok) return Refused("truncated HEIF 'clap' property");
          if (clap) return Refused("HEIF primary item has two 'clap' properties");
          if (!facts.transforms.empty())
            return Refused(
                "HEIF 'clap' after 'irot'/'imir' is not supported (MIAF orders it first)");
          clap = c;
        }
      }
    }
    if (!f.ok) return Refused("truncated HEIF 'ipma' box");
  }
  if (!have_ispe) return Refused("HEIF primary item has no 'ispe' property");
  if (clap) {
    auto crop = CleanAperture(*clap, facts.info.width, facts.info.height);
    if (!crop) return Refused(crop.error());
    facts.crop = *crop;
    facts.crop->coded_width = facts.info.width;
    facts.crop->coded_height = facts.info.height;
    facts.info.width = crop->width;
    facts.info.height = crop->height;
  }
  return facts;
}

// ------------------------------------------------------- orientation

// A tiny 3x2 test pattern for composing the dihedral transforms, so the
// mapping from HEIF's transforms to EXIF's orientations is computed, not
// tabulated.
struct Pattern {
  int w = 3;
  int h = 2;
  std::array<int, 6> v{0, 1, 2, 3, 4, 5};
  int At(int x, int y) const {
    return v[(static_cast<std::size_t>(y) * static_cast<std::size_t>(w)) +
             static_cast<std::size_t>(x)];
  }
  bool operator==(const Pattern&) const = default;
};

enum class Op : std::uint8_t { kFlipLr, kFlipTb, kRotCcw, kTranspose };

Pattern Apply(const Pattern& p, Op op) {
  Pattern out = p;
  if (op == Op::kRotCcw || op == Op::kTranspose) std::swap(out.w, out.h);
  for (int y = 0; y < out.h; ++y) {
    for (int x = 0; x < out.w; ++x) {
      int v = 0;
      switch (op) {
        case Op::kFlipLr:
          v = p.At(p.w - 1 - x, y);
          break;
        case Op::kFlipTb:
          v = p.At(x, p.h - 1 - y);
          break;
        case Op::kRotCcw:
          v = p.At(p.w - 1 - y, x);
          break;
        case Op::kTranspose:
          v = p.At(y, x);
          break;
      }
      out.v[(static_cast<std::size_t>(y) * static_cast<std::size_t>(out.w)) +
            static_cast<std::size_t>(x)] = v;
    }
  }
  return out;
}

Pattern RotateCcw(Pattern p, std::uint32_t quarters) {
  for (std::uint32_t i = 0; i < (quarters & 3U); ++i) p = Apply(p, Op::kRotCcw);
  return p;
}

// What ImageOps.exif_transpose does for an orientation (Pillow 12.3.0):
// 2 FLIP_LEFT_RIGHT, 3 ROTATE_180, 4 FLIP_TOP_BOTTOM, 5 TRANSPOSE,
// 6 ROTATE_270, 7 TRANSVERSE, 8 ROTATE_90 (Pillow's rotations are
// anticlockwise).
Pattern ExifTransposed(Pattern p, std::uint32_t orientation) {
  switch (orientation) {
    case 2:
      return Apply(p, Op::kFlipLr);
    case 3:
      return RotateCcw(p, 2);
    case 4:
      return Apply(p, Op::kFlipTb);
    case 5:
      return Apply(p, Op::kTranspose);
    case 6:
      return RotateCcw(p, 3);
    case 7:
      return RotateCcw(Apply(p, Op::kTranspose), 2);
    case 8:
      return RotateCcw(p, 1);
    default:
      return p;
  }
}

// The orientation whose exif_transpose shows what the transforms show:
// 'irot' turns angle * 90 degrees anticlockwise; 'imir' axis 0 exchanges
// top and bottom and axis 1 left and right (ISO/IEC 23008-12:2022 6.5.12;
// FFmpeg's mov_read_imir sets vflip for axis 0, libavif likewise).
std::uint32_t TransformsOrientation(
    const std::vector<std::pair<Transform, std::uint32_t>>& transforms) {
  Pattern shown;
  for (const auto& [kind, value] : transforms) {
    shown = kind == Transform::kRotate ? RotateCcw(shown, value)
                                       : Apply(shown, value == 0 ? Op::kFlipTb : Op::kFlipLr);
  }
  for (std::uint32_t o = 1; o <= 8; ++o)
    if (ExifTransposed(Pattern{}, o) == shown) return o;
  return 1;  // unreachable: the eight cover the group
}

std::uint32_t HeifOrientation(std::span<const std::uint8_t> b, bool avif) {
  auto facts = ParseHeif(b);
  if (!facts) return 1;
  if (!avif) return TransformsOrientation(facts->transforms);
  // libavif keeps one rotation and one mirror and applies the rotation
  // first (Pillow's AVIF plugin maps them to EXIF that way); ParseHeif
  // refuses a second of either.
  std::optional<std::uint32_t> rot;
  std::optional<std::uint32_t> mir;
  for (const auto& [kind, value] : facts->transforms)
    (kind == Transform::kRotate ? rot : mir) = value;
  std::vector<std::pair<Transform, std::uint32_t>> ordered;
  if (rot) ordered.emplace_back(Transform::kRotate, *rot);
  if (mir) ordered.emplace_back(Transform::kMirror, *mir);
  return TransformsOrientation(ordered);
}

std::uint32_t WebpOrientation(std::span<const std::uint8_t> b) {
  // libwebp's demuxer keeps EXIF and XMP chunks only in a VP8X file whose
  // flags name them (EXIF_FLAG 0x08, XMP_FLAG 0x04); Pillow reads the first.
  if (b.size() < 30 || Be32(b, 12) != FourCc("VP8X")) return 1;
  const std::uint8_t flags = b[20];
  std::span<const std::uint8_t> exif;
  std::span<const std::uint8_t> xmp;
  bool have_exif = false;
  bool have_xmp = false;
  // libwebp's demuxer reads no further than the RIFF size.
  const std::size_t riff_end =
      static_cast<std::size_t>(std::min<std::uint64_t>(b.size(), std::uint64_t{Le32(b, 4)} + 8));
  b = b.first(riff_end);
  for (std::size_t at = 12; b.size() >= at + 8;) {
    const std::uint32_t fourcc = Be32(b, at);
    const std::size_t len = Le32(b, at + 4);
    const std::size_t payload = at + 8;
    if (len > b.size() - payload) break;
    if (fourcc == FourCc("EXIF") && (flags & 0x08U) != 0U && !have_exif) {
      exif = b.subspan(payload, len);
      have_exif = true;
    } else if (fourcc == FourCc("XMP ") && (flags & 0x04U) != 0U && !have_xmp) {
      xmp = b.subspan(payload, len);
      have_xmp = true;
    }
    const std::size_t padded = len + (len & 1U);
    if (padded > b.size() - payload) break;
    at = payload + padded;
  }
  if (auto o = ExifOrientation(exif)) return *o;
  return XmpOrientation(xmp).value_or(1);
}

std::uint32_t TiffFileOrientation(std::span<const std::uint8_t> b) {
  if (auto o = ExifOrientation(b)) return *o;
  if (!ClassicTiffHeader(b) || b.size() < 8) return 1;
  const TiffReader r{.b = b, .little = b[0] == 'I'};
  auto entries = TiffIfd0(r);
  if (!entries) return 1;
  for (const TiffEntry& e : *entries) {
    if (e.tag != 700 || !e.values_inside) continue;
    if (e.type != 1 && e.type != 2 && e.type != 7) continue;
    return XmpOrientation(
               b.subspan(static_cast<std::size_t>(e.value_at), static_cast<std::size_t>(e.count)))
        .value_or(1);
  }
  return 1;
}

}  // namespace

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
  } else if (bytes.size() >= 6 && (std::memcmp(bytes.data(), "GIF87a", 6) == 0 ||
                                   std::memcmp(bytes.data(), "GIF89a", 6) == 0)) {
    // 4. GIF
    auto gif = InspectGif(bytes);
    if (!gif) return Refused(gif.error());
    format = gif->format;
    width = gif->width;
    height = gif->height;
    channels = gif->channels;
  } else if (bytes[0] == 'B' && bytes[1] == 'M') {
    // 5. BMP
    auto bmp = InspectBmp(bytes);
    if (!bmp) return Refused(bmp.error());
    format = bmp->format;
    width = bmp->width;
    height = bmp->height;
    channels = bmp->channels;
  } else if (ClassicTiffHeader(bytes) || BigTiffHeader(bytes)) {
    // 6. TIFF
    auto tiff = InspectTiff(bytes);
    if (!tiff) return Refused(tiff.error());
    format = tiff->format;
    width = tiff->width;
    height = tiff->height;
    channels = tiff->channels;
  } else if (IsHeifFamily(bytes)) {
    // 7. HEIF / AVIF
    auto heif = ParseHeif(bytes);
    if (!heif) return Refused(heif.error());
    format = heif->info.format;
    // The decode holds the coded image a clean aperture crops: bounded
    // by its pixels, not only the shown ones.
    if (heif->crop && max_pixels > 0 &&
        std::uint64_t{heif->crop->coded_width} * heif->crop->coded_height > max_pixels)
      return Refused(std::format("the HEIF image's coded {}x{} exceeds max_pixels bound {}",
                                 heif->crop->coded_width, heif->crop->coded_height, max_pixels));
    width = heif->info.width;
    height = heif->info.height;
    channels = heif->info.channels;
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

std::uint32_t ImageOrientation(std::span<const std::uint8_t> bytes, std::string_view format) {
  if (format == "webp") return WebpOrientation(bytes);
  if (format == "tiff") return TiffFileOrientation(bytes);
  if (format == "heif") return HeifOrientation(bytes, /*avif=*/false);
  if (format == "avif") return HeifOrientation(bytes, /*avif=*/true);
  return 1;
}

std::optional<ImageCrop> HeifCrop(std::span<const std::uint8_t> bytes) {
  if (!IsHeifFamily(bytes)) return std::nullopt;
  auto facts = ParseHeif(bytes);
  if (!facts) return std::nullopt;
  return facts->crop;
}

std::optional<std::uint32_t> ExifOrientation(std::span<const std::uint8_t> exif) {
  while (exif.size() >= 6 && std::memcmp(exif.data(), "Exif\0\0", 6) == 0) exif = exif.subspan(6);
  if (exif.size() < 8) return std::nullopt;
  if (!ClassicTiffHeader(exif)) return std::nullopt;
  const TiffReader r{.b = exif, .little = exif[0] == 'I'};
  const auto read = [&](std::uint64_t at, std::size_t n) { return r.Read(at, n); };
  const std::uint64_t ifd = read(4, 4);
  if (ifd + 2 > exif.size()) return std::nullopt;
  const std::uint64_t count = read(ifd, 2);
  std::optional<std::uint32_t> found;
  for (std::uint64_t i = 0; i < count; ++i) {
    const std::uint64_t entry = ifd + 2 + (12 * i);
    if (entry + 12 > exif.size()) break;
    const auto tag = static_cast<std::uint32_t>(read(entry, 2));
    const auto type = static_cast<std::uint32_t>(read(entry + 2, 2));
    const std::uint64_t n = read(entry + 4, 4);
    const std::uint64_t unit = TiffUnit(type);
    if (unit == 0) continue;
    const std::uint64_t size = n * unit;
    std::uint64_t at = entry + 8;
    if (size > 4) {
      at = read(entry + 8, 4);
      if (at > exif.size() || size > exif.size() - at) break;
    }
    if (tag != 0x0112) continue;
    if (n == 0) continue;  // no value: Pillow skips the entry (then XMP's applies)
    found = 1;
    // BYTE, ASCII and UNDEFINED values are bytes or text to Pillow, none of
    // exif_transpose's orientations.
    if (type == 1 || type == 2 || type == 7) continue;
    // Its first value as a number, kept when it is a whole one.
    std::optional<std::int64_t> whole;
    if (type == 3 || type == 4 || type == 13 || type == 16) {
      whole = static_cast<std::int64_t>(read(at, static_cast<std::size_t>(unit)));
    } else if (type == 6 || type == 8 || type == 9) {
      const std::uint64_t raw = read(at, static_cast<std::size_t>(unit));
      const unsigned bits = static_cast<unsigned>(unit) * 8U;
      whole = bits == 64 ? static_cast<std::int64_t>(raw)
                         : static_cast<std::int64_t>(raw << (64U - bits)) >> (64U - bits);
    } else if (type == 5 || type == 10) {
      auto num = static_cast<std::int64_t>(read(at, 4));
      auto den = static_cast<std::int64_t>(read(at + 4, 4));
      if (type == 10) {
        num = static_cast<std::int32_t>(static_cast<std::uint32_t>(num));
        den = static_cast<std::int32_t>(static_cast<std::uint32_t>(den));
      }
      if (den != 0 && num % den == 0) whole = num / den;
    } else if (type == 11 || type == 12) {
      double v = 0.0;
      if (type == 11) {
        const auto bits = static_cast<std::uint32_t>(read(at, 4));
        float f = 0.0F;
        std::memcpy(&f, &bits, sizeof f);
        v = f;
      } else {
        const std::uint64_t bits = read(at, 8);
        std::memcpy(&v, &bits, sizeof v);
      }
      if (v >= 1.0 && v <= 8.0 && v == std::floor(v)) whole = static_cast<std::int64_t>(v);
    }
    if (whole && *whole >= 1 && *whole <= 8) found = static_cast<std::uint32_t>(*whole);
  }
  return found;
}

std::optional<std::uint32_t> XmpOrientation(std::span<const std::uint8_t> xmp) {
  constexpr std::string_view key = "tiff:Orientation";
  const std::string_view text(reinterpret_cast<const char*>(xmp.data()), xmp.size());
  for (std::size_t at = text.find(key); at != std::string_view::npos; at = text.find(key, at + 1)) {
    std::size_t v = at + key.size();
    if (v < text.size() && text[v] == '>') {
      v += 1;
    } else if (v + 1 < text.size() && text[v] == '=' && text[v + 1] == '"') {
      v += 2;
    } else {
      continue;
    }
    if (v < text.size() && text[v] >= '0' && text[v] <= '9')
      return static_cast<std::uint32_t>(text[v] - '0');
  }
  return std::nullopt;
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
    if (!std::isfinite(s)) {
      return Refused("WAV audio contains non-finite sample");
    }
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

}  // namespace llmp::base
