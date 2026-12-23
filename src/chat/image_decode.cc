// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "chat/image_decode.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <csetjmp>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/media.h"
#include "chat/media_decode.h"

// libjpeg-turbo's libjpeg API (its own extern "C"), which decodes JPEGs:
// its error, warning and progress hooks are what TurboJPEG's API hides.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Weverything"
#include <jpeglib.h>
// jpeglib.h first: jerror.h names its message codes (JWRN_JPEG_EOF).
#include <jerror.h>
#pragma clang diagnostic pop

// The one translation unit with stb_image's implementation (the lock's
// license scope names these options), which decodes PNGs (a JPEG is
// libjpeg-turbo's, below): PNG and JPEG compiled, no stdio, no HDR or
// linear conversion, the scalar paths (as the reference's aarch64 build
// takes, which defines no STBI_NEON), and no dimension past stb's own bound.
#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_STATIC
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_NO_STDIO
#define STBI_NO_LINEAR
#define STBI_NO_HDR
#define STBI_NO_SIMD
#define STBI_MAX_DIMENSIONS (1U << 24U)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Weverything"
#include "stb_image.h"
#pragma clang diagnostic pop

namespace llmp::chat {
namespace {

std::unexpected<std::string> Refused(std::string why) { return std::unexpected(std::move(why)); }

std::uint32_t Be32(const std::uint8_t* p) {
  return (std::uint32_t{p[0]} << 24U) | (std::uint32_t{p[1]} << 16U) | (std::uint32_t{p[2]} << 8U) |
         std::uint32_t{p[3]};
}

// Deflate's largest ratio (a 258-byte match coded in two bits, RFC 1951):
// a PNG's pixel bytes are at most this many times its IDAT bytes (with one
// unit of slack for the zlib wrapper).
constexpr std::uint64_t kDeflateRatio = 1032;

struct PngFacts {
  std::uint32_t width = 0, height = 0;
  std::uint32_t channels = 0, depth = 0;  // samples a pixel as coded (a palette's: 1)
  bool interlaced = false;
  std::uint64_t idat = 0;
  std::span<const std::uint8_t> exif;  // its last eXIf chunk's data (Pillow's)
};

// The exact bytes a PNG's zlib stream inflates to: each row's filter byte
// and samples, over the seven Adam7 passes when interlaced (PNG 1.2 s. 8.2).
std::uint64_t RawBytes(const PngFacts& f) {
  const auto rows = [&](std::uint64_t w, std::uint64_t h) -> std::uint64_t {
    if (w == 0 || h == 0) return 0;
    return h * (1 + (((w * f.channels * f.depth) + 7) / 8));
  };
  if (!f.interlaced) return rows(f.width, f.height);
  constexpr std::array<std::uint32_t, 7> x0{0, 4, 0, 2, 0, 1, 0};
  constexpr std::array<std::uint32_t, 7> y0{0, 0, 4, 0, 2, 0, 1};
  constexpr std::array<std::uint32_t, 7> dx{8, 8, 4, 4, 2, 2, 1};
  constexpr std::array<std::uint32_t, 7> dy{8, 8, 8, 4, 4, 2, 2};
  std::uint64_t total = 0;
  for (std::size_t p = 0; p < 7; ++p) {
    const std::uint64_t w = f.width > x0[p] ? (f.width - x0[p] + dx[p] - 1) / dx[p] : 0;
    const std::uint64_t h = f.height > y0[p] ? (f.height - y0[p] + dy[p] - 1) / dy[p] : 0;
    total += rows(w, h);
  }
  return total;
}

// Walks a PNG's chunks (lengths bounded by the payload) for IHDR's facts
// and the IDAT bytes; refused when malformed.
std::expected<PngFacts, std::string> PngChunks(std::span<const std::uint8_t> b,
                                               std::vector<std::uint8_t>* joined = nullptr) {
  PngFacts f;
  std::size_t at = 8;
  bool header = false;
  while (at + 12 <= b.size()) {
    const std::uint64_t length = Be32(&b[at]);
    const std::string_view type(reinterpret_cast<const char*>(&b[at + 4]), 4);
    if (length > b.size() - at - 12) return Refused("a PNG chunk is longer than the payload");
    const std::uint8_t* data = &b[at + 8];
    if (!header) {
      if (type != "IHDR" || length != 13) return Refused("a PNG's first chunk is not its IHDR");
      f.width = Be32(data);
      f.height = Be32(data + 4);
      f.depth = data[8];
      f.interlaced = data[12] != 0;
      const std::uint8_t color = data[9];
      switch (color) {  // grayscale, RGB, palette, gray+alpha, else RGBA
        case 0:
        case 3:
          f.channels = 1;
          break;
        case 2:
          f.channels = 3;
          break;
        case 4:
          f.channels = 2;
          break;
        default:
          f.channels = 4;
          break;
      }
      if ((color != 0 && color != 2 && color != 3 && color != 4 && color != 6) ||
          (f.depth != 1 && f.depth != 2 && f.depth != 4 && f.depth != 8 && f.depth != 16))
        return Refused("a PNG's color type or bit depth is invalid");
      header = true;
    } else if (type == "IDAT") {
      f.idat += length;
      if (joined != nullptr) joined->insert(joined->end(), data, data + length);
    } else if (type == "eXIf") {
      f.exif = std::span(data, static_cast<std::size_t>(length));
    } else if (type == "IEND") {
      return f;
    }
    at += 12 + static_cast<std::size_t>(length);
  }
  return Refused("a PNG ends before its IEND chunk");
}

struct JpegFacts {
  bool progressive = false;
  std::uint32_t components = 0;
  std::uint32_t precision = 8;  // bits a sample
  std::uint32_t width = 0, height = 0;
  // Each component's sampling, and the frame's largest.
  std::vector<std::pair<std::uint8_t, std::uint8_t>> sampling;
  std::uint32_t hmax = 1, vmax = 1;
  // libjpeg buffers the whole image's coefficients (jdinput.c's
  // has_multiple_scans): a progressive frame, or a first scan that does not
  // code every component.
  bool buffered = false;
};

// The JPEG's next marker from `at`, as libjpeg's next_marker finds it (and
// Pillow's JpegImagePlugin): bytes before an 0xFF are discarded (libjpeg's
// JWRN_EXTRANEOUS_DATA, "extraneous bytes before marker"), fill 0xFFs are
// skipped, and an 0xFF 0x00 (a stuffed byte outside a scan) is discarded
// too. The marker's code and the offset after it; nullopt past the end.
std::optional<std::pair<std::uint8_t, std::size_t>> NextMarker(std::span<const std::uint8_t> b,
                                                               std::size_t at) {
  while (at < b.size()) {
    if (b[at] != 0xFF) {
      ++at;
      continue;
    }
    while (at < b.size() && b[at] == 0xFF) ++at;
    if (at >= b.size()) return std::nullopt;
    const std::uint8_t marker = b[at++];
    if (marker != 0x00) return std::pair{marker, at};
  }
  return std::nullopt;
}

// Whether a marker stands alone (no length follows it): SOI, EOI, TEM and
// the restarts.
bool Parameterless(std::uint8_t marker) {
  return marker == 0xD8 || marker == 0xD9 || marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7);
}

// The JPEG's frame and first scan, walked as libjpeg's jpeg_read_header
// reads them (NextMarker): what its decode allocates depends on no later
// segment. libjpeg itself refuses the frames and scans it cannot decode and
// recovers, with a warning, from what it can (an APP segment inside a scan,
// a progressive scan repeated, missing or garbled entropy data), as Pillow
// does; its work is bounded by the frame and the stream's scans, and
// cancellable between rows of blocks (RunJpeg's progress monitor, D-102).
// Refused here: a second frame or a scan before the frame, a coding process
// libjpeg is not built for here (arithmetic, lossless, hierarchical), and a
// malformed frame or first scan header.
std::expected<JpegFacts, std::string> JpegScans(std::span<const std::uint8_t> b) {
  JpegFacts facts;
  std::vector<std::uint8_t> ids;
  std::uint32_t hmax = 1;
  std::uint32_t vmax = 1;
  bool have_frame = false;
  for (auto next = NextMarker(b, 2); next; next = NextMarker(b, next->second)) {
    const auto [marker, after] = *next;
    if (marker == 0xD9) break;
    if (Parameterless(marker)) continue;
    if (after + 2 > b.size()) break;
    const std::size_t length = (std::size_t{b[after]} << 8U) | b[after + 1];
    if (length < 2 || after + length > b.size()) return Refused("a JPEG segment is malformed");
    const std::uint8_t* seg = &b[after + 2];
    if (marker >= 0xC0 && marker <= 0xCF && marker != 0xC4 && marker != 0xC8 && marker != 0xCC) {
      if (have_frame) return Refused("a JPEG holds a second frame");
      if (length < 8) return Refused("a JPEG frame header is malformed");
      if (marker != 0xC0 && marker != 0xC1 && marker != 0xC2)
        return Refused(
            "a JPEG's coding process is not baseline, sequential or progressive Huffman");
      facts.progressive = marker == 0xC2;
      facts.precision = seg[0];
      facts.height = (std::uint32_t{seg[1]} << 8U) | seg[2];
      facts.width = (std::uint32_t{seg[3]} << 8U) | seg[4];
      facts.components = seg[5];
      if (length != 8 + (3 * std::size_t{facts.components}) || facts.components == 0)
        return Refused("a JPEG frame header is malformed");
      for (std::size_t i = 0; i < facts.components; ++i) {
        const auto h = static_cast<std::uint8_t>(seg[7 + (3 * i)] >> 4U);
        const auto v = static_cast<std::uint8_t>(seg[7 + (3 * i)] & 15U);
        if (h == 0 || v == 0) return Refused("a JPEG component's sampling is zero");
        hmax = std::max<std::uint32_t>(hmax, h);
        vmax = std::max<std::uint32_t>(vmax, v);
        ids.push_back(seg[6 + (3 * i)]);
        facts.sampling.emplace_back(h, v);
      }
      have_frame = true;
    } else if (marker == 0xDA) {
      if (!have_frame) return Refused("a JPEG has no frame header before its scan");
      const std::size_t ns = length >= 3 ? seg[0] : 0;
      if (ns == 0 || length != 6 + (2 * ns)) return Refused("a JPEG scan header is malformed");
      for (std::size_t i = 0; i < ns; ++i)
        if (std::ranges::find(ids, seg[1 + (2 * i)]) == ids.end())
          return Refused("a JPEG scan names no frame component");
      // libjpeg buffers the whole image's coefficients when its first scan
      // does not code every component, or the frame is progressive.
      facts.buffered = facts.progressive || ns < facts.components;
      break;
    }
    next->second = after + length;
  }
  if (!have_frame) return Refused("a JPEG has no frame header before its scan");
  facts.hmax = hmax;
  facts.vmax = vmax;
  return facts;
}

// A PNG decode's peak bytes (stb_image's buffers and the copy returned),
// an upper estimate; nullopt on overflow. The plan's joined IDAT and its
// exact-size inflate (freed before the decode), stb_image's joined IDAT
// (grown by doubling) and inflated rows (at most twice its own guess,
// which is at least half the exact raw size: the stream inflates to no
// more, PlanImageDecode), the unfiltered image at its own channels and
// depth, the three-channel conversion and the returned copy, and the
// upright copy when its orientation turns it.
std::optional<std::uint64_t> PngPeakBytes(std::uint64_t width, std::uint64_t height,
                                          std::uint64_t channels, std::uint64_t encoded,
                                          std::uint64_t raw, bool turned) {
  const std::uint64_t pixels = width * height;
  if (width != 0 && pixels / width != height) return std::nullopt;
  if (pixels > (UINT64_MAX / 64) || encoded > (UINT64_MAX / 8) || raw > (UINT64_MAX / 8))
    return std::nullopt;
  return std::max(encoded + raw, (2 * encoded) + (2 * raw)) + (pixels * channels * 2) +
         ((turned ? 3 : 2) * pixels * 3);
}

// A JPEG decode's peak bytes (libjpeg's buffers and the output), an upper
// estimate that bounds libjpeg's own allocations (max_memory_to_use):
//   - the whole image's coefficients when libjpeg buffers them (a
//     progressive frame, or a first scan that does not code every
//     component: jdinput.c), exactly as jdcoefct.c requests them: each
//     component's blocks (jdinput.c's width_in_blocks and height_in_blocks,
//     at full scale whatever the output's) rounded up to its sampling
//     factors, 64 two-byte coefficients a block;
//   - its MCU rows of samples (each component's at most 32 rows of the
//     MCU-rounded width, twice for the upsampler's context);
//   - the output at its decoded scale (four channels for CMYK, then the
//     three-channel conversion), and its upright copy when its orientation
//     turns it;
//   - its fixed allocations (1 MiB, an upper bound on its tables, Huffman
//     and pool headers and the coefficient rows' pointers).
std::uint64_t JpegPeakBytes(const JpegFacts& facts, std::uint64_t output_pixels,
                            std::uint64_t output_channels, bool turned) {
  const std::uint64_t width = facts.width;
  const std::uint64_t height = facts.height;
  const std::uint64_t channels = std::max<std::uint64_t>(facts.components, 1);
  std::uint64_t coefficients = 0;
  if (facts.buffered) {
    for (const auto& [h, v] : facts.sampling) {
      const std::uint64_t wide = ((width * h) + (8ULL * facts.hmax) - 1) / (8ULL * facts.hmax);
      const std::uint64_t tall = ((height * v) + (8ULL * facts.vmax) - 1) / (8ULL * facts.vmax);
      coefficients += ((wide + h - 1) / h * h) * ((tall + v - 1) / v * v) * 128;
    }
  }
  const std::uint64_t mcu_width = (width + 31) / 32 * 32;
  return coefficients + (mcu_width * 32 * channels * 2) + (output_pixels * output_channels) +
         (turned ? output_pixels * 3 : 0) + (std::uint64_t{1} << 20U);
}

// libjpeg's own share of a JPEG decode's peak (JpegPeakBytes less the
// output, its CMYK samples and its upright copy, which are ours): its
// max_memory_to_use, so libjpeg's allocations are held to the estimate.
std::uint64_t JpegOwnBytes(std::uint64_t peak, std::uint64_t output_pixels,
                           std::uint64_t output_channels, bool turned) {
  const std::uint64_t ours = (output_pixels * output_channels) + (turned ? output_pixels * 3 : 0);
  return peak > ours ? peak - ours : 0;
}

// libjpeg-turbo's DCT scales, smallest first (a JPEG decodes at one of them).
constexpr std::array<std::uint32_t, 4> kJpegScaleDenominators{8, 4, 2, 1};

std::uint32_t Scaled(std::uint32_t side, std::uint32_t denom) { return (side + denom - 1) / denom; }

// The scale Pillow's JpegImageFile.draft takes for the options' least
// size (1: full scale when none is asked for): the largest of libjpeg's
// 1/8, 1/4 and 1/2 at most min(width // least_width, height //
// least_height), so its sides still hold the least size. Pillow's own rule,
// so a reduced decode then resized is Pillow's draft then resize.
std::uint32_t JpegScaleFor(std::uint32_t width, std::uint32_t height,
                           const ImageDecodeOptions& options) {
  if (options.least_width == 0 || options.least_height == 0) return 1;
  const std::uint32_t most = std::min(width / options.least_width, height / options.least_height);
  for (const std::uint32_t denom : kJpegScaleDenominators)
    if (denom <= most) return denom;
  return 1;
}

// Pillow's CMYK to RGB (libImaging/Convert.c cmyk2rgb) of samples stored
// inverted (Pillow reads a CMYK JPEG's samples as "CMYK;I", Adobe's
// convention): each channel nk - nk * c / 255 with nk = 255 - k, after
// both are inverted back, MULDIV255's rounding.
void CmykToRgb(std::span<const std::uint8_t> cmyk, std::span<std::uint8_t> rgb) {
  const auto muldiv255 = [](std::uint32_t a, std::uint32_t b) {
    const std::uint32_t t = (a * b) + 128;
    return ((t >> 8U) + t) >> 8U;
  };
  for (std::size_t i = 0, o = 0; i + 3 < cmyk.size() && o + 2 < rgb.size(); i += 4, o += 3) {
    const std::uint32_t nk = cmyk[i + 3];  // 255 - (255 - k)
    for (std::size_t c = 0; c < 3; ++c) {
      const std::uint32_t inverted = 255U - cmyk[i + c];
      const auto v =
          static_cast<std::int32_t>(nk) - static_cast<std::int32_t>(muldiv255(inverted, nk));
      rgb[o + c] = static_cast<std::uint8_t>(std::clamp(v, 0, 255));
    }
  }
}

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

// An EXIF block's Orientation (TIFF tag 0x0112 of IFD0) as Pillow 12.3.0's
// Image.Exif.load and ImageFileDirectory_v2 read it: any leading
// "Exif\0\0" headers dropped, then a classic TIFF header (II or MM; a
// BigTIFF one Pillow cannot read here), IFD0's entries in order, an unknown
// field type skipped, and the read stopped at the first entry or value
// past the block's end (Pillow keeps what it read before). An entry with
// no value is skipped, as Pillow skips it. The last 0x0112 entry read wins.
// Its first value, when that is a number equal to an integer (Pillow
// compares it with the keys 2 to 8 by hash; a BYTE value is bytes to it,
// none of them), is the orientation; any other value is no orientation
// (1). Nullopt: no Orientation entry (then Pillow reads XMP's). Every offset is checked
// against the block (D-109): nothing is read outside it.
std::optional<std::uint32_t> TiffOrientation(std::span<const std::uint8_t> exif) {
  while (exif.size() >= 6 && std::memcmp(exif.data(), "Exif\0\0", 6) == 0) exif = exif.subspan(6);
  if (exif.size() < 8) return std::nullopt;
  const bool little = exif[0] == 'I';
  const bool tiff = (exif[0] == 'I' && exif[1] == 'I' &&
                     ((exif[2] == 0x2A && exif[3] == 0) || (exif[2] == 0 && exif[3] == 0x2A))) ||
                    (exif[0] == 'M' && exif[1] == 'M' &&
                     ((exif[2] == 0 && exif[3] == 0x2A) || (exif[2] == 0x2A && exif[3] == 0)));
  if (!tiff) return std::nullopt;
  const auto read = [&](std::uint64_t at, std::size_t n) -> std::uint64_t {
    std::uint64_t v = 0;
    for (std::size_t i = 0; i < n; ++i) {
      const std::uint64_t byte = exif[static_cast<std::size_t>(at + (little ? n - 1 - i : i))];
      v = (v << 8U) | byte;
    }
    return v;
  };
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

// XMP's orientation, as Pillow's getexif falls back to it: the first
// `tiff:Orientation="d` or `tiff:Orientation>d` (one digit).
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

// A JPEG's orientation from its segments before the first scan, as
// Pillow's JpegImagePlugin collects them (bytes between segments skipped,
// NextMarker): every APP1 Exif segment joined (the first whole, each later
// one past its "Exif\0\0"), and the last APP1 XMP segment past its first
// NUL. A malformed segment ends the walk (the decode refuses the file).
std::uint32_t JpegOrientation(std::span<const std::uint8_t> b) {
  constexpr std::string_view kExif{"Exif\0\0", 6};
  constexpr std::string_view kXmp{"http://ns.adobe.com/xap/1.0/\0", 29};
  std::vector<std::uint8_t> exif;
  std::span<const std::uint8_t> xmp;
  for (auto next = NextMarker(b, 2); next; next = NextMarker(b, next->second)) {
    const auto [marker, at] = *next;
    if (marker == 0xDA || marker == 0xD9) break;
    if (Parameterless(marker)) continue;
    if (at + 2 > b.size()) break;
    const std::size_t length = (std::size_t{b[at]} << 8U) | b[at + 1];
    if (length < 2 || at + length > b.size()) break;
    const auto seg = b.subspan(at + 2, length - 2);
    const std::string_view text(reinterpret_cast<const char*>(seg.data()), seg.size());
    if (marker == 0xE1 && text.starts_with(kExif)) {
      exif.insert(exif.end(), seg.begin() + (exif.empty() ? 0 : 6), seg.end());
    } else if (marker == 0xE1 && text.starts_with(kXmp)) {
      xmp = seg.subspan(text.find('\0') + 1);
    }
    next->second = at + length;
  }
  if (auto o = TiffOrientation(exif)) return *o;
  return XmpOrientation(xmp).value_or(1);
}

// An orientation's upright image (Pillow's Image.transpose for
// exif_transpose's methods): 2 mirrors, 3 turns half way, 4 flips, 5
// transposes, 6 turns a quarter clockwise, 7 transverses and 8 turns a
// quarter counter-clockwise; anything else is upright already.
RgbImage Upright(RgbImage image, std::uint32_t orientation) {
  if (orientation < 2 || orientation > 8) return image;
  const std::size_t w = image.width;
  const std::size_t h = image.height;
  const bool swaps = orientation >= 5;
  RgbImage out{.width = static_cast<std::uint32_t>(swaps ? h : w),
               .height = static_cast<std::uint32_t>(swaps ? w : h)};
  out.rgb.resize(image.rgb.size());
  const std::size_t ow = out.width;
  const std::size_t oh = out.height;
  for (std::size_t y = 0; y < oh; ++y) {
    for (std::size_t x = 0; x < ow; ++x) {
      std::size_t sx = x;
      std::size_t sy = y;
      switch (orientation) {
        case 2:
          sx = w - 1 - x;
          break;
        case 3:
          sx = w - 1 - x;
          sy = h - 1 - y;
          break;
        case 4:
          sy = h - 1 - y;
          break;
        case 5:
          sx = y;
          sy = x;
          break;
        case 6:
          sx = y;
          sy = h - 1 - x;
          break;
        case 7:
          sx = w - 1 - y;
          sy = h - 1 - x;
          break;
        default:
          sx = w - 1 - y;
          sy = x;
          break;  // 8
      }
      std::memcpy(&out.rgb[((y * ow) + x) * 3], &image.rgb[((sy * w) + sx) * 3], 3);
    }
  }
  return out;
}

// libjpeg's error manager: an error formats its message and jumps back to
// RunJpeg; a warning is counted and decoding goes on (Pillow decodes those
// images too), except a premature end of the stream (JWRN_JPEG_EOF, its
// source's fake EOI), which Pillow refuses as truncated: that one stops the
// decode. Nothing is printed.
struct JpegErrors {
  jpeg_error_mgr pub{};  // first: libjpeg's view of it
  std::jmp_buf jump{};
  std::array<char, JMSG_LENGTH_MAX> why{};
  bool truncated = false;
};

// The progress monitor: the caller's cancellation, polled between rows of
// blocks in every scan (jpeg_start_decompress's input passes) and every
// output row (jpeg_read_scanlines).
struct JpegProgress {
  jpeg_progress_mgr pub{};  // first: libjpeg's view of it
  const std::function<bool()>* cancelled = nullptr;
  bool stopped = false;
};

// Everything a decode keeps across libjpeg's calls (whose errors longjmp
// back to RunJpeg): only trivially destructible state, held by the caller.
struct JpegRun {
  jpeg_decompress_struct info{};
  JpegErrors errors{};
  JpegProgress progress{};
  std::span<const std::uint8_t> bytes;
  bool header_only = false;
  std::uint64_t max_memory = 0;  // libjpeg's own limit, bytes
  std::uint32_t denominator = 1;
  bool cmyk = false;            // four channels out (a CMYK or YCCK frame)
  std::uint8_t* out = nullptr;  // the output's rows
  std::size_t pitch = 0;
  std::uint32_t width = 0, height = 0;  // the output's, as planned
};

[[noreturn]] void JpegError(j_common_ptr info) {
  auto* errors = reinterpret_cast<JpegErrors*>(info->err);
  (*info->err->format_message)(info, errors->why.data());
  // NOLINTNEXTLINE(modernize-avoid-setjmp-longjmp): libjpeg's error protocol
  std::longjmp(errors->jump, 1);
}

void JpegMessage(j_common_ptr info, int level) {
  if (level >= 0) return;  // trace messages
  auto* errors = reinterpret_cast<JpegErrors*>(info->err);
  ++info->err->num_warnings;
  if (info->err->msg_code == JWRN_JPEG_EOF) {
    errors->truncated = true;
    (*info->err->format_message)(info, errors->why.data());
    // NOLINTNEXTLINE(modernize-avoid-setjmp-longjmp): libjpeg's error protocol
    std::longjmp(errors->jump, 1);
  }
}

void JpegSilent(j_common_ptr /*info*/) {}

void JpegPoll(j_common_ptr info) {
  auto* progress = reinterpret_cast<JpegProgress*>(info->progress);
  if (progress->cancelled == nullptr || !(*progress->cancelled)()) return;
  progress->stopped = true;
  auto* errors = reinterpret_cast<JpegErrors*>(info->err);
  (void)std::snprintf(errors->why.data(), errors->why.size(), "the decode was cancelled");
  // NOLINTNEXTLINE(modernize-avoid-setjmp-longjmp): libjpeg's error protocol
  std::longjmp(errors->jump, 1);
}

// The JPEG's header (header_only), or its decode into run.out as Pillow
// decodes it (its default libjpeg settings: the accurate integer IDCT,
// fancy upsampling; RGB out, grayscale replicated; CMYK and YCCK out as
// CMYK) at the run's scale. False on an error, a truncated stream or a
// cancellation, with libjpeg's message in run.errors.why.
bool RunJpeg(JpegRun& run) {
  run.info.err = jpeg_std_error(&run.errors.pub);
  run.errors.pub.error_exit = JpegError;
  run.errors.pub.emit_message = JpegMessage;
  run.errors.pub.output_message = JpegSilent;
  // NOLINTNEXTLINE(modernize-avoid-setjmp-longjmp): libjpeg's error protocol
  if (setjmp(run.errors.jump) != 0) {
    jpeg_destroy_decompress(&run.info);
    return false;
  }
  jpeg_create_decompress(&run.info);
  run.info.mem->max_memory_to_use = static_cast<long>(run.max_memory);
  run.progress.pub.progress_monitor = JpegPoll;
  run.info.progress = &run.progress.pub;
  jpeg_mem_src(&run.info, run.bytes.data(), static_cast<unsigned long>(run.bytes.size()));
  jpeg_read_header(&run.info, TRUE);
  if (run.header_only) {
    jpeg_destroy_decompress(&run.info);
    return true;
  }
  run.info.out_color_space = run.cmyk ? JCS_CMYK : JCS_EXT_RGB;
  run.info.dct_method = JDCT_ISLOW;
  run.info.do_fancy_upsampling = TRUE;
  run.info.scale_num = 1;
  run.info.scale_denom = run.denominator;
  jpeg_start_decompress(&run.info);
  if (run.info.output_width != run.width || run.info.output_height != run.height ||
      run.info.output_components != (run.cmyk ? 4 : 3)) {
    (void)std::snprintf(run.errors.why.data(), run.errors.why.size(),
                        "it decodes to %u x %u, not the planned %u x %u", run.info.output_width,
                        run.info.output_height, run.width, run.height);
    jpeg_destroy_decompress(&run.info);
    return false;
  }
  while (run.info.output_scanline < run.info.output_height) {
    JSAMPROW row = run.out + (std::size_t{run.info.output_scanline} * run.pitch);
    jpeg_read_scanlines(&run.info, &row, 1);
  }
  jpeg_finish_decompress(&run.info);
  jpeg_destroy_decompress(&run.info);
  return true;
}

}  // namespace

std::expected<ImageShape, std::string> InspectImage(std::span<const std::uint8_t> bytes,
                                                    std::uint64_t max_bytes,
                                                    std::uint64_t max_pixels) {
  auto header = base::InspectImageHeader(bytes, max_bytes, max_pixels);
  if (!header) return std::unexpected(header.error());
  ImageShape shape{.format = header->format, .width = header->width, .height = header->height};
  if (header->format == "jpeg") {
    shape.orientation = JpegOrientation(bytes);
  } else if (header->format == "png") {
    if (auto facts = PngChunks(bytes)) shape.orientation = TiffOrientation(facts->exif).value_or(1);
  } else {
    shape.orientation = base::ImageOrientation(bytes, header->format);
  }
  if (shape.orientation >= 5 && shape.orientation <= 8) std::swap(shape.width, shape.height);
  return shape;
}

std::expected<ImageDecodePlan, std::string> PlanImageDecode(std::span<const std::uint8_t> bytes,
                                                            const ImageDecodeBounds& bounds,
                                                            const ImageDecodeOptions& options) {
  if (bounds.max_bytes == 0 || bounds.max_pixels == 0 || bounds.max_decode_bytes == 0)
    return Refused("an image decode needs its byte, pixel and memory bounds");
  if (bytes.size() > bounds.max_bytes)
    return Refused(std::format("the image is {} bytes, more than its bound of {}", bytes.size(),
                               bounds.max_bytes));
  if (bytes.size() > static_cast<std::size_t>(INT32_MAX))
    return Refused("the image is larger than the decoder takes");
  auto header = base::InspectImageHeader(bytes, bounds.max_bytes, bounds.max_pixels);
  if (!header) return Refused(header.error());
  if (header->format != "png" && header->format != "jpeg") {
    // MediaIn: FFmpeg's decoders, in the media module's builds only.
    if (!media::DecodesStill(header->format))
      return Refused(std::format("{} images are not decoded", header->format));
    if (!media::Available())
      return Refused(media::DecodeStill({}, {.format = header->format}).error());
    const std::uint32_t turn = base::ImageOrientation(bytes, header->format);
    const bool swapped = turn >= 5 && turn <= 8;
    // The transposition's copy (Upright) beside the decode's peak.
    std::uint64_t copy = 0;
    if (turn >= 2 && turn <= 8) {
      std::uint64_t copy_pixels = 0;
      if (__builtin_mul_overflow(std::uint64_t{header->width}, std::uint64_t{header->height},
                                 &copy_pixels) ||
          __builtin_mul_overflow(copy_pixels, std::uint64_t{3}, &copy)) {
        return Refused("the image's dimensions overflow the decode memory calculation");
      }
    }
    // A HEIF clean aperture's decode holds the coded image it crops.
    const auto crop = base::HeifCrop(bytes);
    const std::uint64_t peak = media::StillPeakBytes(crop ? crop->coded_width : header->width,
                                                     crop ? crop->coded_height : header->height);
    std::uint64_t need = 0;
    if (peak == std::numeric_limits<std::uint64_t>::max() ||
        __builtin_add_overflow(peak, copy, &need)) {
      return Refused("the image's dimensions overflow the decode memory calculation");
    }
    if (need > bounds.max_decode_bytes)
      return Refused(std::format("decoding the image needs {} bytes, more than its bound of {}",
                                 need, bounds.max_decode_bytes));
    const std::uint32_t w = swapped ? header->height : header->width;
    const std::uint32_t h = swapped ? header->width : header->height;
    return ImageDecodePlan{.format = header->format,
                           .width = w,
                           .height = h,
                           .peak_bytes = need,
                           .orientation = turn,
                           .decoded_width = w,
                           .decoded_height = h};
  }
  std::uint32_t orientation = 1;
  std::optional<std::uint64_t> peak;
  std::uint64_t raw = 0;
  std::optional<PngFacts> png;
  std::uint32_t denom = 1;
  std::uint32_t width = header->width;
  std::uint32_t height = header->height;  // decoded, as stored
  if (header->format == "png") {
    // stb_image's own header parse, which decides what it would allocate,
    // must agree with the format's.
    int w = 0;
    int h = 0;
    int n = 0;
    if (stbi_info_from_memory(bytes.data(), static_cast<int>(bytes.size()), &w, &h, &n) == 0 ||
        w <= 0 || h <= 0 || std::cmp_not_equal(w, header->width) ||
        std::cmp_not_equal(h, header->height))
      return Refused("the image's header does not parse as one image of its stated size");
    auto facts = PngChunks(bytes);
    if (!facts) return Refused(facts.error());
    png = *facts;
    if (png->width != header->width || png->height != header->height)
      return Refused("the PNG's header disagrees with itself");
    raw = RawBytes(*png);
    if (raw / kDeflateRatio > png->idat + 1)
      return Refused(std::format(
          "the PNG states {} raw bytes, more than deflate can expand its {} IDAT bytes to", raw,
          png->idat));
    if (raw > static_cast<std::uint64_t>(INT32_MAX))
      return Refused("the PNG's rows are larger than the decoder takes");
    orientation = TiffOrientation(png->exif).value_or(1);
    const std::uint64_t min_channels = options.white_alpha_bg ? 4ULL : 3ULL;
    const std::uint64_t channels =
        std::max<std::uint64_t>(png->channels, min_channels) * (png->depth == 16 ? 2 : 1);
    peak = PngPeakBytes(header->width, header->height, channels, bytes.size(), raw,
                        orientation >= 2 && orientation <= 8);
  } else {
    auto jpeg = JpegScans(bytes);
    if (!jpeg) return Refused(jpeg.error());
    if (jpeg->precision != 8)
      return Refused(
          std::format("a {}-bit JPEG is not decoded (8-bit samples are)", jpeg->precision));
    // libjpeg's own header parse must agree with the walker's frame.
    auto run = std::make_unique<JpegRun>();
    run->bytes = bytes;
    run->header_only = true;
    if (!RunJpeg(*run))
      return Refused(std::format("the JPEG's header does not parse: {}", run->errors.why.data()));
    if (run->info.image_width != header->width || run->info.image_height != header->height ||
        jpeg->width != header->width || jpeg->height != header->height ||
        std::cmp_not_equal(run->info.data_precision, jpeg->precision) ||
        (run->info.progressive_mode != 0) != jpeg->progressive ||
        std::cmp_not_equal(run->info.num_components, jpeg->components))
      return Refused("the JPEG's header does not parse as the frame its scans code");
    orientation = JpegOrientation(bytes);
    // The options' least size is upright; the scale applies to the stored
    // sides.
    ImageDecodeOptions stored = options;
    if (orientation >= 5 && orientation <= 8) std::swap(stored.least_width, stored.least_height);
    denom = JpegScaleFor(header->width, header->height, stored);
    width = Scaled(header->width, denom);
    height = Scaled(header->height, denom);
    // A CMYK JPEG decodes to four channels, then converts.
    peak = JpegPeakBytes(*jpeg, std::uint64_t{width} * height, jpeg->components == 4 ? 7 : 3,
                         orientation >= 2 && orientation <= 8);
  }
  if (!peak) return Refused("the image's decode size overflows");
  if (*peak > bounds.max_decode_bytes)
    return Refused(std::format("decoding the image needs {} bytes, more than its bound of {}",
                               *peak, bounds.max_decode_bytes));
  if (png) {
    // The stream inflated into exactly its rows' bytes (no growth): one that
    // inflates past them is refused (stb_image would grow its buffer up to
    // 2 GiB and drop the rest).
    std::vector<std::uint8_t> joined;
    joined.reserve(static_cast<std::size_t>(png->idat));
    if (!PngChunks(bytes, &joined)) return Refused("the PNG's chunks changed");
    std::vector<std::uint8_t> rows(static_cast<std::size_t>(raw));
    const int inflated = stbi_zlib_decode_buffer(
        reinterpret_cast<char*>(rows.data()), static_cast<int>(rows.size()),
        reinterpret_cast<const char*>(joined.data()), static_cast<int>(joined.size()));
    if (inflated < 0 || std::cmp_not_equal(inflated, raw))
      return Refused(std::format("the PNG's data does not inflate to its {} raw bytes", raw));
  }
  const bool swaps = orientation >= 5 && orientation <= 8;
  return ImageDecodePlan{.format = header->format,
                         .width = swaps ? header->height : header->width,
                         .height = swaps ? header->width : header->height,
                         .peak_bytes = *peak,
                         .orientation = orientation,
                         .decoded_width = swaps ? height : width,
                         .decoded_height = swaps ? width : height,
                         .scale_denominator = denom};
}

namespace {

// The JPEG decoded by libjpeg (RunJpeg) within the plan's peak (libjpeg's
// own allocations capped at its share of it, JpegOwnBytes: libjpeg holds no
// backing store, so a virtual array past it is its error, not a temporary
// file), at the plan's scale, as stored.
std::expected<RgbImage, std::string> DecodeJpeg(std::span<const std::uint8_t> bytes,
                                                const ImageDecodePlan& plan,
                                                const ImageDecodeOptions& options) {
  const bool swaps = plan.orientation >= 5 && plan.orientation <= 8;
  auto run = std::make_unique<JpegRun>();
  run->bytes = bytes;
  run->denominator = plan.scale_denominator;
  run->width = swaps ? plan.decoded_height : plan.decoded_width;
  run->height = swaps ? plan.decoded_width : plan.decoded_height;
  run->progress.cancelled = options.cancelled;
  // Its components from the header (a CMYK or YCCK frame has four).
  {
    auto header = std::make_unique<JpegRun>();
    header->bytes = bytes;
    header->header_only = true;
    if (!RunJpeg(*header))
      return Refused(
          std::format("the JPEG's header does not parse: {}", header->errors.why.data()));
    run->cmyk = header->info.num_components == 4;
  }
  run->max_memory = JpegOwnBytes(plan.peak_bytes, std::uint64_t{run->width} * run->height,
                                 run->cmyk ? 7 : 3, plan.orientation >= 2 && plan.orientation <= 8);
  RgbImage out{.width = run->width, .height = run->height};
  const std::size_t pixels = std::size_t{out.width} * out.height;
  std::vector<std::uint8_t> four;
  if (run->cmyk) four.resize(pixels * 4);
  out.rgb.resize(pixels * 3);
  run->out = run->cmyk ? four.data() : out.rgb.data();
  run->pitch = std::size_t{out.width} * (run->cmyk ? 4U : 3U);
  if (!RunJpeg(*run)) {
    if (run->progress.stopped) return Refused("the jpeg image's decode was cancelled");
    if (run->errors.truncated)
      return Refused(std::format("the jpeg image is truncated: {}", run->errors.why.data()));
    return Refused(std::format("the jpeg image does not decode: {}", run->errors.why.data()));
  }
  if (run->cmyk) CmykToRgb(four, out.rgb);
  return out;
}

}  // namespace

std::expected<RgbImage, std::string> DecodeImage(std::span<const std::uint8_t> bytes,
                                                 const ImageDecodeBounds& bounds,
                                                 const ImageDecodeOptions& options) {
  auto plan = PlanImageDecode(bytes, bounds, options);
  if (!plan) return std::unexpected(plan.error());
  if (plan->format != "png" && plan->format != "jpeg") {
    const bool swaps = plan->orientation >= 5 && plan->orientation <= 8;
    auto decoded = media::DecodeStill(bytes, {.format = plan->format,
                                              .width = swaps ? plan->height : plan->width,
                                              .height = swaps ? plan->width : plan->height,
                                              .max_pixels = bounds.max_pixels,
                                              .max_decode_bytes = bounds.max_decode_bytes,
                                              .cancelled = options.cancelled});
    if (!decoded) return decoded;
    return Upright(std::move(*decoded), plan->orientation);
  }
  if (plan->format == "jpeg") {
    auto decoded = DecodeJpeg(bytes, *plan, options);
    if (!decoded) return decoded;
    return Upright(std::move(*decoded), plan->orientation);
  }
  const bool composite_white = options.white_alpha_bg;
  const int want_channels = composite_white ? 4 : 3;
  int w = 0;
  int h = 0;
  int n = 0;
  std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels(
      stbi_load_from_memory(bytes.data(), static_cast<int>(bytes.size()), &w, &h, &n,
                            want_channels),
      &stbi_image_free);
  if (!pixels) {
    // stb_image's own refusal of what the plan admitted (a corrupt entropy
    // or filter stream, an unsupported variant), in its words.
    const char* reason = stbi_failure_reason();
    return Refused(std::format("the {} image does not decode: {}", plan->format,
                               reason != nullptr ? reason : "no reason given"));
  }
  const bool swaps = plan->orientation >= 5 && plan->orientation <= 8;
  const std::uint32_t stored_w = swaps ? plan->height : plan->width;
  const std::uint32_t stored_h = swaps ? plan->width : plan->height;
  if (std::cmp_not_equal(w, stored_w) || std::cmp_not_equal(h, stored_h))
    return Refused("the decoded image's size is not its header's");
  RgbImage out{.width = stored_w, .height = stored_h};
  const std::size_t npix = std::size_t{out.width} * out.height;
  if (composite_white) {
    out.rgb.resize(npix * 3);
    const std::uint8_t* rgba = pixels.get();
    for (std::size_t i = 0; i < npix; ++i) {
      const std::uint32_t a = rgba[(i * 4) + 3];
      for (std::size_t c = 0; c < 3; ++c) {
        out.rgb[(i * 3) + c] = static_cast<std::uint8_t>(
            ((std::uint32_t{rgba[(i * 4) + c]} * a) + (255U * (255U - a)) + 127U) / 255U);
      }
    }
  } else {
    out.rgb.assign(pixels.get(), pixels.get() + (npix * 3));
  }
  pixels.reset();
  return Upright(std::move(out), plan->orientation);
}

}  // namespace llmp::chat
