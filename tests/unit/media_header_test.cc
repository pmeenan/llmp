// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Pre-decode header inspection and display orientation of the images FFmpeg
// decodes (base/media.h): GIF, BMP, TIFF, WebP's EXIF, and ISO-BMFF
// HEIF/AVIF, on synthetic byte buffers built here.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/media.h"

namespace {

using llmp::base::ExifOrientation;
using llmp::base::HeifCrop;
using llmp::base::ImageCrop;
using llmp::base::ImageOrientation;
using llmp::base::InspectImageHeader;
using Bytes = std::vector<std::uint8_t>;

void Put(Bytes& b, std::string_view s) { b.insert(b.end(), s.begin(), s.end()); }
void Le16(Bytes& b, std::uint32_t v) {
  b.push_back(static_cast<std::uint8_t>(v & 0xFFU));
  b.push_back(static_cast<std::uint8_t>((v >> 8U) & 0xFFU));
}
void Le32(Bytes& b, std::uint32_t v) {
  Le16(b, v & 0xFFFFU);
  Le16(b, v >> 16U);
}
void Be16(Bytes& b, std::uint32_t v) {
  b.push_back(static_cast<std::uint8_t>((v >> 8U) & 0xFFU));
  b.push_back(static_cast<std::uint8_t>(v & 0xFFU));
}
void Be32(Bytes& b, std::uint32_t v) {
  Be16(b, v >> 16U);
  Be16(b, v & 0xFFFFU);
}
void Cat(Bytes& b, const Bytes& more) { b.insert(b.end(), more.begin(), more.end()); }

std::string Error(const auto& result) { return result.has_value() ? "" : result.error(); }

// ------------------------------------------------------------------ GIF

Bytes Gif(std::uint32_t sw, std::uint32_t sh, std::uint32_t x, std::uint32_t y, std::uint32_t w,
          std::uint32_t h, bool with_image = true) {
  Bytes b;
  Put(b, "GIF89a");
  Le16(b, sw);
  Le16(b, sh);
  b.push_back(0x81);  // a global table of 4 colors
  b.push_back(0);
  b.push_back(0);
  b.insert(b.end(), 12, 0);
  // A graphic control extension and a comment of two sub-blocks.
  Cat(b, {0x21, 0xF9, 4, 0, 0, 0, 0, 0});
  Cat(b, {0x21, 0xFE, 2, 'h', 'i', 1, '!', 0});
  if (with_image) {
    b.push_back(0x2C);
    Le16(b, x);
    Le16(b, y);
    Le16(b, w);
    Le16(b, h);
    b.push_back(0);
    Cat(b, {2, 2, 0x4C, 0x01, 0});
  }
  b.push_back(0x3B);
  return b;
}

TEST(GifHeader, LogicalScreenSize) {
  const auto info = InspectImageHeader(Gif(40, 30, 0, 0, 10, 10));
  ASSERT_TRUE(info.has_value()) << Error(info);
  EXPECT_EQ(info->format, "gif");
  EXPECT_EQ(info->width, 40U);
  EXPECT_EQ(info->height, 30U);
  EXPECT_EQ(ImageOrientation(Gif(40, 30, 0, 0, 10, 10), "gif"), 1U);
}

TEST(GifHeader, FirstImageExtentGrowsTheScreenAsPillowDoes) {
  const auto info = InspectImageHeader(Gif(40, 30, 35, 5, 10, 40));
  ASSERT_TRUE(info.has_value()) << Error(info);
  EXPECT_EQ(info->width, 45U);
  EXPECT_EQ(info->height, 45U);
}

TEST(GifHeader, Refusals) {
  EXPECT_FALSE(InspectImageHeader(Gif(40, 30, 0, 0, 0, 0, /*with_image=*/false)).has_value());
  EXPECT_FALSE(InspectImageHeader(Gif(0, 0, 0, 0, 0, 0)).has_value());  // zero size
  Bytes truncated = Gif(40, 30, 0, 0, 10, 10);
  truncated.resize(13 + 12 + 4);  // inside the graphic control extension
  EXPECT_FALSE(InspectImageHeader(truncated).has_value());
  EXPECT_FALSE(InspectImageHeader(Gif(4000, 4000, 0, 0, 1, 1), 0, 1000).has_value());
  EXPECT_FALSE(InspectImageHeader(Gif(40, 30, 0, 0, 1, 1), 10).has_value());  // max_bytes
}

// ------------------------------------------------------------------ BMP

Bytes Bmp(std::uint32_t header, std::int32_t w, std::int32_t h, std::uint32_t bits) {
  Bytes b;
  Put(b, "BM");
  Le32(b, 0);
  Le32(b, 0);
  Le32(b, 14 + header);
  Le32(b, header);
  if (header == 12) {
    Le16(b, static_cast<std::uint32_t>(w));
    Le16(b, static_cast<std::uint32_t>(h));
    Le16(b, 1);
    Le16(b, bits);
  } else {
    Le32(b, static_cast<std::uint32_t>(w));
    Le32(b, static_cast<std::uint32_t>(h));
    Le16(b, 1);
    Le16(b, bits);
    b.resize(14 + header, 0);
  }
  b.resize(b.size() + 16, 0);  // some pixels
  return b;
}

TEST(BmpHeader, InfoHeadersAndTopDown) {
  for (std::uint32_t header : {40U, 52U, 56U, 64U, 108U, 124U}) {
    const auto info = InspectImageHeader(Bmp(header, 7, -5, 24));
    ASSERT_TRUE(info.has_value()) << header << ": " << Error(info);
    EXPECT_EQ(info->format, "bmp");
    EXPECT_EQ(info->width, 7U);
    EXPECT_EQ(info->height, 5U);
    EXPECT_EQ(info->channels, 3U);
  }
  const auto core = InspectImageHeader(Bmp(12, 9, 4, 8));
  ASSERT_TRUE(core.has_value()) << Error(core);
  EXPECT_EQ(core->width, 9U);
  EXPECT_EQ(core->height, 4U);
  const auto alpha = InspectImageHeader(Bmp(124, 2, 2, 32));
  ASSERT_TRUE(alpha.has_value());
  EXPECT_EQ(alpha->channels, 4U);
  EXPECT_EQ(ImageOrientation(Bmp(40, 7, -5, 24), "bmp"), 1U);
}

TEST(BmpHeader, Refusals) {
  EXPECT_FALSE(InspectImageHeader(Bmp(40, 0, 5, 24)).has_value());
  EXPECT_FALSE(InspectImageHeader(Bmp(40, 5, 0, 24)).has_value());
  // Pillow reads the fields unsigned: a "negative" width is 2^32 - 5 wide,
  // and a height flips only when its top byte is 0xFF (INT32_MIN is 2^31
  // rows, bottom-up); max_pixels bounds them.
  constexpr std::uint64_t kPixels = 1 << 24;
  EXPECT_FALSE(InspectImageHeader(Bmp(40, -5, 5, 24), 0, kPixels).has_value());
  EXPECT_FALSE(InspectImageHeader(Bmp(40, 70000, 70000, 24), 0, kPixels).has_value());
  EXPECT_FALSE(InspectImageHeader(Bmp(40, 5, INT32_MIN, 24), 0, kPixels).has_value());
  const auto wide = InspectImageHeader(Bmp(40, -5, 1, 24));
  ASSERT_TRUE(wide.has_value()) << Error(wide);
  EXPECT_EQ(wide->width, 0xFFFFFFFBU);
  EXPECT_FALSE(InspectImageHeader(Bmp(40, 5, 5, 3)).has_value());   // depth
  EXPECT_FALSE(InspectImageHeader(Bmp(40, 5, 5, 2)).has_value());   // not in Pillow's BIT2MODE
  EXPECT_FALSE(InspectImageHeader(Bmp(20, 5, 5, 24)).has_value());  // header size
  Bytes truncated = Bmp(124, 5, 5, 24);
  truncated.resize(14 + 60);
  EXPECT_FALSE(InspectImageHeader(truncated).has_value());
}

// ----------------------------------------------------------------- TIFF

struct TiffTag {
  std::uint32_t tag;
  std::uint32_t type;
  std::uint32_t count;
  std::uint32_t value;  // inline value or offset
};

// A classic TIFF: header, IFD0 at 8 with `tags`, then `next` and `tail`.
Bytes Tiff(bool little, const std::vector<TiffTag>& tags, std::uint32_t next = 0,
           const Bytes& tail = {}) {
  Bytes b;
  const auto u16 = [&](std::uint32_t v) { little ? Le16(b, v) : Be16(b, v); };
  const auto u32 = [&](std::uint32_t v) { little ? Le32(b, v) : Be32(b, v); };
  Put(b, little ? "II" : "MM");
  u16(42);
  u32(8);
  u16(static_cast<std::uint32_t>(tags.size()));
  for (const TiffTag& t : tags) {
    u16(t.tag);
    u16(t.type);
    u32(t.count);
    if (t.type == 3 && t.count == 1) {
      u16(t.value);
      u16(0);
    } else {
      u32(t.value);
    }
  }
  u32(next);
  Cat(b, tail);
  return b;
}

TEST(TiffHeader, DimensionsInBothByteOrders) {
  for (bool little : {true, false}) {
    const Bytes b = Tiff(little, {{256, 3, 1, 300}, {257, 4, 1, 70000}, {277, 3, 1, 4}});
    const auto info = InspectImageHeader(b);
    ASSERT_TRUE(info.has_value()) << Error(info);
    EXPECT_EQ(info->format, "tiff");
    EXPECT_EQ(info->width, 300U);
    EXPECT_EQ(info->height, 70000U);
    EXPECT_EQ(info->channels, 4U);
    EXPECT_EQ(ImageOrientation(b, "tiff"), 1U);
  }
}

TEST(TiffHeader, Orientation) {
  for (bool little : {true, false}) {
    const Bytes b = Tiff(little, {{256, 3, 1, 3}, {257, 3, 1, 2}, {274, 3, 1, 6}});
    EXPECT_EQ(ImageOrientation(b, "tiff"), 6U);
  }
  // XMP's (tag 700) when IFD0 has none: values at offset 8 + 2 + 3 * 12 + 4 = 50.
  const std::string xmp = "<x tiff:Orientation=\"8\"/>";
  const Bytes with_xmp = Tiff(
      true, {{256, 3, 1, 3}, {257, 3, 1, 2}, {700, 1, static_cast<std::uint32_t>(xmp.size()), 50}},
      0, Bytes(xmp.begin(), xmp.end()));
  ASSERT_TRUE(InspectImageHeader(with_xmp).has_value());
  EXPECT_EQ(ImageOrientation(with_xmp, "tiff"), 8U);
}

TEST(TiffHeader, Refusals) {
  // BigTIFF.
  Bytes big = {'I', 'I', 0x2B, 0, 8, 0, 0, 0, 16, 0, 0, 0, 0, 0, 0, 0};
  EXPECT_NE(Error(InspectImageHeader(big)).find("BigTIFF"), std::string::npos);
  // IFD0 offset out of bounds.
  Bytes far = Tiff(true, {{256, 3, 1, 3}, {257, 3, 1, 2}});
  far[4] = 0xF0;
  far[5] = 0xFF;
  EXPECT_FALSE(InspectImageHeader(far).has_value());
  // Entry count past the end.
  Bytes many = Tiff(true, {{256, 3, 1, 3}, {257, 3, 1, 2}});
  many[8] = 40;
  EXPECT_FALSE(InspectImageHeader(many).has_value());
  // No ImageLength; zero width; wrong type.
  EXPECT_FALSE(InspectImageHeader(Tiff(true, {{256, 3, 1, 3}, {258, 3, 1, 8}})).has_value());
  EXPECT_FALSE(InspectImageHeader(Tiff(true, {{256, 3, 1, 0}, {257, 3, 1, 2}})).has_value());
  EXPECT_FALSE(InspectImageHeader(Tiff(true, {{256, 5, 1, 3}, {257, 3, 1, 2}})).has_value());
  // Oversize.
  EXPECT_FALSE(
      InspectImageHeader(Tiff(true, {{256, 4, 1, 100000}, {257, 4, 1, 100000}}), 0, 1 << 20)
          .has_value());
}

TEST(TiffHeader, EntriesEndAtOneWhoseValuesArePastTheEnd) {
  // Pillow's IFD load stops at the first entry whose values it cannot read:
  // the valid ImageWidth/ImageLength after it are lost.
  EXPECT_FALSE(InspectImageHeader(Tiff(true, {{256, 4, 4, 5000}, {256, 3, 1, 3}, {257, 3, 1, 2}}))
                   .has_value());
}

TEST(TiffHeader, NextIfdLoopsAreNotFollowed) {
  // IFD0's next pointer points back at IFD0 (8): inspection reads IFD0 only
  // (Pillow opens frame 0), so this neither hangs nor refuses.
  const Bytes loop = Tiff(true, {{256, 3, 1, 3}, {257, 3, 1, 2}}, 8);
  const auto info = InspectImageHeader(loop);
  ASSERT_TRUE(info.has_value()) << Error(info);
  EXPECT_EQ(info->width, 3U);
  EXPECT_EQ(ImageOrientation(loop, "tiff"), 1U);
}

TEST(ExifOrientationTest, ReadsTheTiffBlock) {
  Bytes exif;
  Put(exif, std::string_view("Exif\0\0", 6));
  Cat(exif, Tiff(false, {{274, 3, 1, 3}}));
  EXPECT_EQ(ExifOrientation(exif), 3U);
  EXPECT_EQ(ExifOrientation(Tiff(true, {{256, 3, 1, 3}})), std::nullopt);
  EXPECT_EQ(ExifOrientation({}), std::nullopt);
}

// ----------------------------------------------------------------- WebP

Bytes WebpChunk(std::string_view fourcc, const Bytes& payload) {
  Bytes b;
  Put(b, fourcc);
  Le32(b, static_cast<std::uint32_t>(payload.size()));
  Cat(b, payload);
  if (payload.size() % 2 != 0) b.push_back(0);
  return b;
}

Bytes Webp(std::uint8_t flags, const std::vector<Bytes>& chunks) {
  Bytes vp8x = {flags, 0, 0, 0};
  Cat(vp8x, {9, 0, 0, 4, 0, 0});  // 10 x 5
  Bytes body;
  Put(body, "WEBP");
  Cat(body, WebpChunk("VP8X", vp8x));
  for (const Bytes& c : chunks) Cat(body, c);
  Bytes b;
  Put(b, "RIFF");
  Le32(b, static_cast<std::uint32_t>(body.size()));
  Cat(b, body);
  return b;
}

TEST(WebpOrientation, ExifChunkWhenFlagged) {
  Bytes exif;
  Put(exif, std::string_view("Exif\0\0", 6));
  Cat(exif, Tiff(true, {{274, 3, 1, 6}}));
  const Bytes image = WebpChunk("VP8L", {0x2F, 0, 0, 0, 0});
  const Bytes flagged = Webp(0x08, {image, WebpChunk("EXIF", exif)});
  const auto info = InspectImageHeader(flagged);
  ASSERT_TRUE(info.has_value()) << Error(info);
  EXPECT_EQ(info->width, 10U);
  EXPECT_EQ(info->height, 5U);
  EXPECT_EQ(ImageOrientation(flagged, "webp"), 6U);
  // Without the EXIF flag libwebp's demuxer drops the chunk.
  EXPECT_EQ(ImageOrientation(Webp(0x00, {image, WebpChunk("EXIF", exif)}), "webp"), 1U);
  // XMP's when flagged and EXIF has no orientation.
  const std::string xmp = "<tiff:Orientation>3</tiff:Orientation>";
  EXPECT_EQ(ImageOrientation(Webp(0x04, {image, WebpChunk("XMP ", Bytes(xmp.begin(), xmp.end()))}),
                             "webp"),
            3U);
  // A chunk past the RIFF size is not read (libwebp clamps to it).
  Bytes past = Webp(0x08, {image});
  Cat(past, WebpChunk("EXIF", exif));
  EXPECT_EQ(ImageOrientation(past, "webp"), 1U);
  // A truncated chunk reads as upright.
  Bytes cut = flagged;
  cut.resize(cut.size() - 8);
  EXPECT_EQ(ImageOrientation(cut, "webp"), 1U);
}

// ------------------------------------------------------------ HEIF/AVIF

Bytes Box(std::string_view type, const Bytes& payload) {
  Bytes b;
  Be32(b, static_cast<std::uint32_t>(8 + payload.size()));
  Put(b, type);
  Cat(b, payload);
  return b;
}

Bytes FullBox(std::string_view type, std::uint8_t version, std::uint32_t flags,
              const Bytes& payload) {
  Bytes p = {version, static_cast<std::uint8_t>(flags >> 16U),
             static_cast<std::uint8_t>(flags >> 8U), static_cast<std::uint8_t>(flags)};
  Cat(p, payload);
  return Box(type, p);
}

Bytes Ftyp(std::string_view major, const std::vector<std::string_view>& compatible) {
  Bytes p;
  Put(p, major);
  Be32(p, 0);
  for (auto c : compatible) Put(p, c);
  return Box("ftyp", p);
}

Bytes Infe(std::uint32_t id, std::string_view type) {
  Bytes p;
  Be16(p, id);
  Be16(p, 0);
  Put(p, type);
  p.push_back(0);  // empty name
  return FullBox("infe", 2, 0, p);
}

Bytes Ispe(std::uint32_t w, std::uint32_t h) {
  Bytes p;
  Be32(p, w);
  Be32(p, h);
  return FullBox("ispe", 0, 0, p);
}

struct Heif {
  std::string_view major = "heic";
  std::vector<std::string_view> compatible = {"mif1", "heic"};
  std::uint32_t primary = 1;
  std::vector<std::pair<std::uint32_t, std::string_view>> items = {{1, "hvc1"}};
  std::vector<Bytes> properties = {Ispe(640, 480)};
  // (item, 1-based property indices) in order.
  std::vector<std::pair<std::uint32_t, std::vector<std::uint32_t>>> associations = {{1, {1}}};
  bool wide_indices = false;
  bool with_iinf = true;
  std::optional<Bytes> iref;

  Bytes Build() const {
    Bytes hdlr;
    Be32(hdlr, 0);
    Put(hdlr, "pict");
    hdlr.insert(hdlr.end(), 13, 0);
    Bytes pitm;
    Be16(pitm, primary);
    Bytes iinf;
    Be16(iinf, static_cast<std::uint32_t>(items.size()));
    for (const auto& [id, type] : items) Cat(iinf, Infe(id, type));
    Bytes ipco;
    for (const Bytes& p : properties) Cat(ipco, p);
    Bytes ipma;
    Be32(ipma, static_cast<std::uint32_t>(associations.size()));
    for (const auto& [id, indices] : associations) {
      Be16(ipma, id);
      ipma.push_back(static_cast<std::uint8_t>(indices.size()));
      for (std::uint32_t i : indices) {
        if (wide_indices) {
          Be16(ipma, i);
        } else {
          ipma.push_back(static_cast<std::uint8_t>(i));
        }
      }
    }
    Bytes iprp = Box("ipco", ipco);
    Cat(iprp, FullBox("ipma", 0, wide_indices ? 1 : 0, ipma));
    Bytes meta = FullBox("hdlr", 0, 0, hdlr);
    Cat(meta, FullBox("pitm", 0, 0, pitm));
    if (with_iinf) Cat(meta, FullBox("iinf", 0, 0, iinf));
    if (iref) Cat(meta, *iref);
    Cat(meta, Box("iprp", iprp));
    Bytes file = Ftyp(major, compatible);
    Cat(file, FullBox("meta", 0, 0, meta));
    Cat(file, Box("mdat", {1, 2, 3, 4}));
    return file;
  }
};

Heif Branded(std::string_view major, std::vector<std::string_view> compatible,
             std::uint32_t primary = 1) {
  Heif h;
  h.major = major;
  h.compatible = std::move(compatible);
  h.primary = primary;
  return h;
}

Bytes Irot(std::uint8_t angle) { return Box("irot", {angle}); }
Bytes Imir(std::uint8_t axis) { return Box("imir", {axis}); }

TEST(HeifHeader, PrimaryItemIspe) {
  const auto info = InspectImageHeader(Heif{}.Build());
  ASSERT_TRUE(info.has_value()) << Error(info);
  EXPECT_EQ(info->format, "heif");
  EXPECT_EQ(info->width, 640U);
  EXPECT_EQ(info->height, 480U);
  EXPECT_EQ(ImageOrientation(Heif{}.Build(), "heif"), 1U);
}

TEST(HeifHeader, AvifAndPrimaryChoice) {
  Heif h = Branded("avif", {"mif1", "miaf"}, 2);
  h.items = {{1, "Exif"}, {2, "av01"}};
  h.properties = {Ispe(10, 10), Ispe(1920, 1080)};
  h.associations = {{1, {1}}, {2, {2}}};
  const auto info = InspectImageHeader(h.Build());
  ASSERT_TRUE(info.has_value()) << Error(info);
  EXPECT_EQ(info->format, "avif");
  EXPECT_EQ(info->width, 1920U);
  EXPECT_EQ(info->height, 1080U);
}

TEST(HeifHeader, WideIndicesAndLargesizeAndSizeZero) {
  Heif h;
  h.wide_indices = true;
  h.properties = {Irot(0), Ispe(33, 44)};
  h.associations = {{1, {0x8002}}};  // essential bit set
  Bytes file = h.Build();
  // The mdat as a 64-bit largesize box, then one with size 0 (to the end).
  Bytes large;
  Be32(large, 1);
  Put(large, "free");
  Be32(large, 0);
  Be32(large, 20);
  Cat(large, {0, 0, 0, 0});
  Cat(file, large);
  Cat(file, {0, 0, 0, 0, 'm', 'd', 'a', 't', 9, 9});
  const auto info = InspectImageHeader(file);
  ASSERT_TRUE(info.has_value()) << Error(info);
  EXPECT_EQ(info->width, 33U);
  EXPECT_EQ(info->height, 44U);
}

TEST(HeifHeader, GridTakesItsTilesCodedType) {
  Heif h = Branded("avif", {"avif", "mif1"});
  h.items = {{1, "grid"}, {2, "av01"}, {3, "av01"}};
  h.properties = {Ispe(4000, 3000), Ispe(2000, 3000)};
  h.associations = {{1, {1}}, {2, {2}}, {3, {2}}};
  Bytes ref;
  Be16(ref, 1);
  Be16(ref, 2);
  Be16(ref, 2);
  Be16(ref, 3);
  h.iref = FullBox("iref", 0, 0, Box("dimg", ref));
  const auto info = InspectImageHeader(h.Build());
  ASSERT_TRUE(info.has_value()) << Error(info);
  EXPECT_EQ(info->format, "avif");
  EXPECT_EQ(info->width, 4000U);
  EXPECT_EQ(info->height, 3000U);
  h.iref.reset();
  EXPECT_FALSE(InspectImageHeader(h.Build()).has_value());  // a grid without tiles
}

TEST(HeifHeader, Refusals) {
  {
    Heif h;
    h.properties = {Irot(1)};
    EXPECT_NE(Error(InspectImageHeader(h.Build())).find("ispe"), std::string::npos);
  }
  {
    Heif h;
    h.associations = {{1, {2}}};  // past ipco's one property
    EXPECT_NE(Error(InspectImageHeader(h.Build())).find("past"), std::string::npos);
  }
  {
    Heif h;
    h.items = {{1, "iden"}};
    EXPECT_FALSE(InspectImageHeader(h.Build()).has_value());
  }
  {
    Heif h;
    h.primary = 7;  // no infe
    EXPECT_FALSE(InspectImageHeader(h.Build()).has_value());
  }
  {
    Heif h;
    h.with_iinf = false;
    EXPECT_FALSE(InspectImageHeader(h.Build()).has_value());
  }
  {
    Heif h;
    h.properties = {Ispe(0, 480)};
    EXPECT_FALSE(InspectImageHeader(h.Build()).has_value());
  }
  {
    Heif h;
    h.properties = {Ispe(50000, 50000)};
    EXPECT_FALSE(InspectImageHeader(h.Build(), 0, 1 << 24).has_value());
  }
  // Box sizes that overflow their parent, truncation everywhere, 64-bit sizes.
  const Bytes good = Heif{}.Build();
  for (std::size_t cut = 16; cut < good.size() - 12; ++cut) {
    Bytes t = good;
    t.resize(cut);
    EXPECT_FALSE(InspectImageHeader(t).has_value()) << cut;
  }
  {
    Bytes huge = good;
    // The meta box (after the 24-byte ftyp) claims 2^32 - 1 bytes.
    huge[24] = huge[25] = huge[26] = huge[27] = 0xFF;
    EXPECT_NE(Error(InspectImageHeader(huge)).find("out of bounds"), std::string::npos);
    Bytes large = good;
    Bytes box;
    Be32(box, 1);
    Put(box, "free");
    Be32(box, 0xFFFFFFFFU);
    Be32(box, 0xFFFFFFF0U);
    Cat(large, box);
    EXPECT_FALSE(InspectImageHeader(large).has_value());
  }
  // Not a HEIF/AVIF brand: an MP4 is not an image.
  Heif mp4 = Branded("isom", {"iso2", "mp41"});
  EXPECT_EQ(Error(InspectImageHeader(mp4.Build())), "unrecognized image format");
}

// ------------------------------------------------------------ HEIF clap

Bytes Clap(std::uint32_t wn, std::uint32_t wd, std::uint32_t hn, std::uint32_t hd, std::int32_t hon,
           std::uint32_t hod, std::int32_t von, std::uint32_t vod) {
  Bytes p;
  for (std::uint32_t v :
       {wn, wd, hn, hd, static_cast<std::uint32_t>(hon), hod, static_cast<std::uint32_t>(von), vod})
    Be32(p, v);
  return Box("clap", p);
}

Heif Clapped(std::uint32_t w, std::uint32_t h, const Bytes& clap) {
  Heif f;
  f.properties = {Ispe(w, h), clap};
  f.associations = {{1, {1, 2}}};
  return f;
}

void ExpectCrop(const Bytes& file, ImageCrop want) {
  const auto info = InspectImageHeader(file);
  ASSERT_TRUE(info.has_value()) << Error(info);
  EXPECT_EQ(info->width, want.width);
  EXPECT_EQ(info->height, want.height);
  const auto crop = HeifCrop(file);
  ASSERT_TRUE(crop.has_value());
  EXPECT_EQ(crop->left, want.left);
  EXPECT_EQ(crop->top, want.top);
  EXPECT_EQ(crop->width, want.width);
  EXPECT_EQ(crop->height, want.height);
}

TEST(HeifCropTest, OddSizeAsLibheifWritesIt) {
  // libheif's Box_clap::set(77, 51, 78, 52): offsets -(78 - 77)/2, -(52 - 51)/2.
  ExpectCrop(Clapped(78, 52, Clap(77, 1, 51, 1, -1, 2, -1, 2)).Build(), {0, 0, 77, 51});
}

TEST(HeifCropTest, CenteredCrop) {
  ExpectCrop(Clapped(640, 480, Clap(320, 1, 240, 1, 0, 1, 0, 1)).Build(), {160, 120, 320, 240});
  ExpectCrop(Clapped(640, 480, Clap(640, 1, 480, 1, 0, 1, 0, 1)).Build(), {0, 0, 640, 480});
}

TEST(HeifCropTest, LeftRoundsDownTopRoundsToNearest) {
  // Both edges at 9/2 + 1/4 - 4/2 = 2.75: libheif's get_crop takes
  // round_down for left (2) and round for top (3).
  ExpectCrop(Clapped(10, 10, Clap(5, 1, 5, 1, 1, 4, 1, 4)).Build(), {2, 3, 5, 5});
}

TEST(HeifCropTest, ClampedToTheImageAsLibheifClamps) {
  // left = 15/2 - 7/2 = 4, right = round(7 + 4) = 11 clamped to 9; top =
  // round(1/2 - 7/2) = round(-6/2) = (-6 + 1) / 2 = -2 (truncating), bottom
  // = round(7 - 2) = 5 from the unclamped top, then top clamped to 0.
  ExpectCrop(Clapped(10, 10, Clap(8, 1, 8, 1, 3, 1, -4, 1)).Build(), {4, 0, 6, 6});
}

TEST(HeifCropTest, Refusals) {
  // Empty after clamping, zero denominators, fractions outside int32.
  EXPECT_FALSE(InspectImageHeader(Clapped(10, 10, Clap(5, 1, 5, 1, 100, 1, 0, 1)).Build()));
  EXPECT_FALSE(InspectImageHeader(Clapped(10, 10, Clap(5, 0, 5, 1, 0, 1, 0, 1)).Build()));
  EXPECT_FALSE(InspectImageHeader(Clapped(10, 10, Clap(5, 1, 5, 1, 0, 0, 0, 1)).Build()));
  EXPECT_FALSE(InspectImageHeader(Clapped(10, 10, Clap(0x80000000U, 1, 5, 1, 0, 1, 0, 1)).Build()));
  EXPECT_FALSE(InspectImageHeader(Clapped(10, 10, Clap(5, 1, 5, 1, 0, 0x80000000U, 0, 1)).Build()));
  // Two claps; a clap after a rotation.
  Heif two = Clapped(10, 10, Clap(5, 1, 5, 1, 0, 1, 0, 1));
  two.associations = {{1, {1, 2, 2}}};
  EXPECT_FALSE(InspectImageHeader(two.Build()).has_value());
  Heif late = Clapped(10, 10, Clap(5, 1, 5, 1, 0, 1, 0, 1));
  late.properties.push_back(Irot(1));
  late.associations = {{1, {1, 3, 2}}};
  EXPECT_NE(Error(InspectImageHeader(late.Build())).find("after"), std::string::npos);
  // Two rotations.
  Heif rot = Clapped(10, 10, Irot(1));
  rot.associations = {{1, {1, 2, 2}}};
  EXPECT_FALSE(InspectImageHeader(rot.Build()).has_value());
}

TEST(HeifCropTest, CropThenOrientation) {
  Heif f = Clapped(78, 52, Clap(77, 1, 51, 1, -1, 2, -1, 2));
  f.properties.push_back(Irot(1));
  f.associations = {{1, {1, 2, 3}}};
  ExpectCrop(f.Build(), {0, 0, 77, 51});  // stored size, before the rotation
  EXPECT_EQ(ImageOrientation(f.Build(), "heif"), 8U);
}

TEST(HeifCropTest, AvifIgnoresClapAsPillowDoes) {
  Heif f = Clapped(78, 52, Clap(77, 1, 51, 1, -1, 2, -1, 2));
  f.major = "avif";
  f.compatible = {"avif", "mif1"};
  f.items = {{1, "av01"}};
  const auto info = InspectImageHeader(f.Build());
  ASSERT_TRUE(info.has_value()) << Error(info);
  EXPECT_EQ(info->width, 78U);
  EXPECT_EQ(info->height, 52U);
  EXPECT_FALSE(HeifCrop(f.Build()).has_value());
  EXPECT_FALSE(HeifCrop(Heif{}.Build()).has_value());  // no clap
  EXPECT_FALSE(HeifCrop(Bytes{1, 2, 3}).has_value());
}

// libavif's (and crabbyavif's encoder/mini.rs) irot/imir to EXIF table,
// rotation applied before mirroring, an independent statement of the mapping.
TEST(HeifOrientation, AvifMatchesLibavifTable) {
  struct Case {
    int angle;  // -1: none
    int axis;   // -1: none
    std::uint32_t exif;
  };
  const Case cases[] = {{-1, -1, 1}, {-1, 0, 4}, {-1, 1, 2}, {1, -1, 8}, {1, 0, 5},
                        {1, 1, 7},   {2, -1, 3}, {2, 0, 2},  {2, 1, 4},  {3, -1, 6},
                        {3, 0, 7},   {3, 1, 5},  {0, -1, 1}};
  for (const Case& c : cases) {
    Heif h = Branded("avif", {"avif", "mif1"});
    h.items = {{1, "av01"}};
    h.properties = {Ispe(8, 6)};
    std::vector<std::uint32_t> assoc = {1};
    // Mirror listed first, to show AVIF's order does not follow ipma.
    if (c.axis >= 0) {
      h.properties.push_back(Imir(static_cast<std::uint8_t>(c.axis)));
      assoc.push_back(static_cast<std::uint32_t>(h.properties.size()));
    }
    if (c.angle >= 0) {
      h.properties.push_back(Irot(static_cast<std::uint8_t>(c.angle)));
      assoc.push_back(static_cast<std::uint32_t>(h.properties.size()));
    }
    h.associations = {{1, assoc}};
    EXPECT_EQ(ImageOrientation(h.Build(), "avif"), c.exif) << c.angle << "," << c.axis;
  }
}

TEST(HeifOrientation, HeifFollowsIpmaOrder) {
  Heif h;
  h.properties = {Ispe(8, 6), Irot(1), Imir(0)};
  h.associations = {{1, {1, 2, 3}}};
  EXPECT_EQ(ImageOrientation(h.Build(), "heif"), 5U);  // rotate, then top-bottom
  h.associations = {{1, {1, 3, 2}}};
  EXPECT_EQ(ImageOrientation(h.Build(), "heif"), 7U);  // top-bottom, then rotate
  h.properties = {Ispe(8, 6), Irot(3)};
  h.associations = {{1, {1, 2}}};
  EXPECT_EQ(ImageOrientation(h.Build(), "heif"), 6U);  // 270 anticlockwise
  // Another item's properties do not apply.
  h.items = {{1, "hvc1"}, {2, "hvc1"}};
  h.associations = {{1, {1}}, {2, {1, 2}}};
  EXPECT_EQ(ImageOrientation(h.Build(), "heif"), 1U);
  // Malformed reads as upright.
  EXPECT_EQ(ImageOrientation(Bytes{1, 2, 3}, "heif"), 1U);
}

TEST(ImageOrientationTest, OtherFormatsAreUpright) {
  EXPECT_EQ(ImageOrientation(Bytes{}, "png"), 1U);
  EXPECT_EQ(ImageOrientation(Bytes{}, "jpeg"), 1U);
  EXPECT_EQ(ImageOrientation(Bytes{}, "gif"), 1U);
  EXPECT_EQ(ImageOrientation(Bytes{}, "webp"), 1U);
  EXPECT_EQ(ImageOrientation(Bytes{}, "tiff"), 1U);
}

}  // namespace
