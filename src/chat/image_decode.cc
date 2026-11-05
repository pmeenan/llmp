// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "chat/image_decode.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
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

// The one translation unit with stb_image's implementation (the lock's
// license scope names these options): PNG and JPEG only, no stdio, no HDR or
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
};

// The exact bytes a PNG's zlib stream inflates to: each row's filter byte
// and samples, over the seven Adam7 passes when interlaced (PNG 1.2 s. 8.2).
std::uint64_t RawBytes(const PngFacts& f) {
  const auto rows = [&](std::uint64_t w, std::uint64_t h) -> std::uint64_t {
    if (w == 0 || h == 0) return 0;
    return h * (1 + ((w * f.channels * f.depth) + 7) / 8);
  };
  if (!f.interlaced) return rows(f.width, f.height);
  constexpr std::array<std::uint32_t, 7> x0{0, 4, 0, 2, 0, 1, 0}, y0{0, 0, 4, 0, 2, 0, 1},
      dx{8, 8, 4, 4, 2, 2, 1}, dy{8, 8, 8, 4, 4, 2, 2};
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
      f.channels = color == 0 ? 1 : color == 2 ? 3 : color == 3 ? 1 : color == 4 ? 2 : 4;
      if ((color != 0 && color != 2 && color != 3 && color != 4 && color != 6) ||
          (f.depth != 1 && f.depth != 2 && f.depth != 4 && f.depth != 8 && f.depth != 16))
        return Refused("a PNG's color type or bit depth is invalid");
      header = true;
    } else if (type == "IDAT") {
      f.idat += length;
      if (joined != nullptr) joined->insert(joined->end(), data, data + length);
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
};

// The whole JPEG walked (frame header, then every scan and the bytes its
// entropy-coded segment holds), refusing what is inconsistent with the
// frame (ITU T.81): a scan that codes no byte; in a sequential frame a
// component coded by two scans, or a scan with fewer bits than its blocks'
// DC and end-of-block codes need (a bit each); in a progressive frame a
// coefficient's bits not coded first from the top (Ah 0) and then one
// successive bit at a time (Ah the last Al, Al = Ah - 1), or a first DC
// scan with fewer bits than its blocks. stb_image codes a missing or
// truncated scan as zeros and decodes every block again for each scan, so
// these bound its work by the frame's own content: each sequential
// component once, each progressive coefficient's bits once.
std::expected<JpegFacts, std::string> JpegScans(std::span<const std::uint8_t> b) {
  struct Component {
    std::uint8_t id = 0, h = 1, v = 1;
    bool coded = false;  // sequential: a scan coded it
    std::array<std::int8_t, 64>
        low{};  // progressive: each coefficient's lowest coded bit (-1: none)
  };
  JpegFacts facts;
  std::vector<Component> frame;
  std::uint32_t width = 0, height = 0, hmax = 1, vmax = 1;
  bool have_frame = false;
  const auto blocks = [&](const Component& c) -> std::uint64_t {
    const std::uint64_t cw = (std::uint64_t{width} * c.h + hmax - 1) / hmax;
    const std::uint64_t ch = (std::uint64_t{height} * c.v + vmax - 1) / vmax;
    return ((cw + 7) / 8) * ((ch + 7) / 8);
  };
  std::size_t at = 2;
  while (at + 4 <= b.size()) {
    if (b[at] != 0xFF) return Refused("a JPEG marker is malformed");
    while (at < b.size() && b[at] == 0xFF) ++at;
    if (at + 3 > b.size()) break;
    const std::uint8_t marker = b[at++];
    if (marker == 0xD9) break;
    if (marker == 0xD8 || marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) continue;
    const std::size_t length = (std::size_t{b[at]} << 8U) | b[at + 1];
    if (length < 2 || at + length > b.size()) return Refused("a JPEG segment is malformed");
    const std::uint8_t* seg = &b[at + 2];
    if (marker >= 0xC0 && marker <= 0xCF && marker != 0xC4 && marker != 0xC8 && marker != 0xCC) {
      if (have_frame) return Refused("a JPEG holds a second frame");
      if (length < 8) return Refused("a JPEG frame header is malformed");
      if (marker != 0xC0 && marker != 0xC1 && marker != 0xC2)
        return Refused(
            "a JPEG's coding process is not baseline, sequential or progressive Huffman");
      facts.progressive = marker == 0xC2;
      height = (std::uint32_t{seg[1]} << 8U) | seg[2];
      width = (std::uint32_t{seg[3]} << 8U) | seg[4];
      facts.components = seg[5];
      if (length != 8 + (3 * std::size_t{facts.components}) || facts.components == 0)
        return Refused("a JPEG frame header is malformed");
      for (std::size_t i = 0; i < facts.components; ++i) {
        Component c{.id = seg[6 + (3 * i)],
                    .h = static_cast<std::uint8_t>(seg[7 + (3 * i)] >> 4U),
                    .v = static_cast<std::uint8_t>(seg[7 + (3 * i)] & 15U)};
        if (c.h == 0 || c.v == 0) return Refused("a JPEG component's sampling is zero");
        c.low.fill(-1);
        hmax = std::max<std::uint32_t>(hmax, c.h);
        vmax = std::max<std::uint32_t>(vmax, c.v);
        frame.push_back(c);
      }
      have_frame = true;
    } else if (marker == 0xDA) {
      if (!have_frame) return Refused("a JPEG has no frame header before its scan");
      const std::size_t ns = length >= 3 ? seg[0] : 0;
      if (ns == 0 || length != 6 + (2 * ns)) return Refused("a JPEG scan header is malformed");
      const std::uint8_t ss = seg[1 + (2 * ns)], se = seg[2 + (2 * ns)];
      const std::uint8_t ah = seg[3 + (2 * ns)] >> 4U, al = seg[3 + (2 * ns)] & 15U;
      std::vector<Component*> scan;
      std::uint64_t scan_blocks = 0;
      for (std::size_t i = 0; i < ns; ++i) {
        auto it = std::ranges::find(frame, seg[1 + (2 * i)], &Component::id);
        if (it == frame.end()) return Refused("a JPEG scan names no frame component");
        scan.push_back(&*it);
        scan_blocks += blocks(*it);
      }
      // The entropy-coded segment: up to the next marker other than a
      // stuffed byte or a restart.
      std::size_t end = at + length;
      while (end + 1 < b.size() &&
             !(b[end] == 0xFF && b[end + 1] != 0x00 && (b[end + 1] < 0xD0 || b[end + 1] > 0xD7)))
        ++end;
      if (end + 1 >= b.size()) end = b.size();
      const std::uint64_t coded_bits = std::uint64_t{end - (at + length)} * 8;
      if (coded_bits == 0) return Refused("a JPEG scan codes nothing");
      if (!facts.progressive) {
        for (Component* c : scan) {
          if (c->coded) return Refused("a sequential JPEG codes a component in two scans");
          c->coded = true;
        }
        if (coded_bits < 2 * scan_blocks)
          return Refused("a JPEG scan holds fewer bits than its blocks need");
      } else {
        if (se > 63 || ss > se || (ss == 0 && se != 0) || (ss != 0 && ns != 1) || al > 13 ||
            (ah != 0 && al + 1 != ah))
          return Refused("a progressive JPEG scan's band or bits are malformed");
        for (Component* c : scan)
          for (std::size_t k = ss; k <= se; ++k) {
            auto& low = c->low[k];
            if (ah == 0 ? low != -1 : low != ah)
              return Refused("a progressive JPEG codes a coefficient's bits twice or out of order");
            low = static_cast<std::int8_t>(al);
          }
        if (ss == 0 && ah == 0 && coded_bits < scan_blocks)
          return Refused("a JPEG scan holds fewer bits than its blocks need");
      }
      at = end;
      continue;
    }
    at += length;
  }
  if (!have_frame) return Refused("a JPEG has no frame header before its scan");
  return facts;
}

// A decode's peak bytes (stb_image's buffers and the copy returned), an
// upper estimate; nullopt on overflow.
std::optional<std::uint64_t> PeakBytes(std::string_view format, std::uint64_t width,
                                       std::uint64_t height, std::uint64_t channels,
                                       std::uint64_t encoded, std::uint64_t raw = 0) {
  const std::uint64_t pixels = width * height;
  if (width != 0 && pixels / width != height) return std::nullopt;
  if (pixels > (UINT64_MAX / 64) || encoded > (UINT64_MAX / 8)) return std::nullopt;
  if (format == "png") {
    // The plan's joined IDAT and its exact-size inflate (freed before the
    // decode), stb_image's joined IDAT (grown by doubling) and inflated rows
    // (at most twice its own guess, which is at least half the exact raw
    // size: the stream inflates to no more, PlanImageDecode), the
    // unfiltered image at its own channels and depth, the three-channel
    // conversion and the returned copy.
    return std::max(encoded + raw, 2 * encoded + 2 * raw) + pixels * channels * 2 + 2 * pixels * 3;
  }
  // Each component's coefficients (progressive) and samples at MCU-rounded
  // geometry, the color conversion's output and the returned copy.
  // stb pads to 8 hmax by 8 vmax: at most 32 (sampling factors up to 4).
  const std::uint64_t mcu = ((width + 31) / 32 * 32) * ((height + 31) / 32 * 32);
  return mcu * channels * 3 + 2 * pixels * 3;
}

}  // namespace

std::expected<ImageDecodePlan, std::string> PlanImageDecode(std::span<const std::uint8_t> bytes,
                                                            const ImageDecodeBounds& bounds) {
  if (bounds.max_bytes == 0 || bounds.max_pixels == 0 || bounds.max_decode_bytes == 0)
    return Refused("an image decode needs its byte, pixel and memory bounds");
  if (bytes.size() > bounds.max_bytes)
    return Refused(std::format("the image is {} bytes, more than its bound of {}", bytes.size(),
                               bounds.max_bytes));
  if (bytes.size() > static_cast<std::size_t>(INT32_MAX))
    return Refused("the image is larger than the decoder takes");
  auto header = base::InspectImageHeader(bytes, bounds.max_bytes, bounds.max_pixels);
  if (!header) return Refused(header.error());
  if (header->format != "png" && header->format != "jpeg")
    return Refused(std::format("{} images are not decoded (PNG and JPEG are)", header->format));
  // stb_image's own header parse, which decides what it would allocate,
  // must agree with the format's.
  int w = 0, h = 0, n = 0;
  if (stbi_info_from_memory(bytes.data(), static_cast<int>(bytes.size()), &w, &h, &n) == 0 ||
      w <= 0 || h <= 0 || static_cast<std::uint32_t>(w) != header->width ||
      static_cast<std::uint32_t>(h) != header->height)
    return Refused("the image's header does not parse as one image of its stated size");
  std::uint64_t channels = header->channels;
  std::uint64_t raw = 0;
  std::optional<PngFacts> png;
  if (header->format == "png") {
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
    channels = std::max<std::uint64_t>(png->channels, 3) * (png->depth == 16 ? 2 : 1);
  } else {
    auto jpeg = JpegScans(bytes);
    if (!jpeg) return Refused(jpeg.error());
    channels = std::max<std::uint64_t>(jpeg->components, 1);
  }
  const auto peak =
      PeakBytes(header->format, header->width, header->height, channels, bytes.size(), raw);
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
    if (inflated < 0 || static_cast<std::uint64_t>(inflated) != raw)
      return Refused(std::format("the PNG's data does not inflate to its {} raw bytes", raw));
  }
  return ImageDecodePlan{.format = header->format,
                         .width = header->width,
                         .height = header->height,
                         .peak_bytes = *peak};
}

std::expected<RgbImage, std::string> DecodeImage(std::span<const std::uint8_t> bytes,
                                                 const ImageDecodeBounds& bounds) {
  auto plan = PlanImageDecode(bytes, bounds);
  if (!plan) return std::unexpected(plan.error());
  int w = 0, h = 0, n = 0;
  std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels(
      stbi_load_from_memory(bytes.data(), static_cast<int>(bytes.size()), &w, &h, &n, 3),
      &stbi_image_free);
  if (!pixels) {
    // stb_image's own refusal of what the plan admitted (a corrupt entropy
    // or filter stream, an unsupported variant), in its words.
    const char* reason = stbi_failure_reason();
    return Refused(std::format("the {} image does not decode: {}", plan->format,
                               reason != nullptr ? reason : "no reason given"));
  }
  if (static_cast<std::uint32_t>(w) != plan->width || static_cast<std::uint32_t>(h) != plan->height)
    return Refused("the decoded image's size is not its header's");
  RgbImage out{.width = plan->width, .height = plan->height};
  const std::size_t size = std::size_t{out.width} * out.height * 3;
  out.rgb.assign(pixels.get(), pixels.get() + size);
  return out;
}

}  // namespace llmp::chat
