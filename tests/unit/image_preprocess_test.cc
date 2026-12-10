// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Chat image decoding and the vision encoders' input preprocessing (slice
// P3a; chat/image_decode.h, chat/image_preprocess.h).
//
// - Against Pillow (the independent reference whose resampling llama.cpp
//   mtmd ports; golden docs/experiments/m35-p3a-vision/golden/
//   vision_preprocess.json from tools/reference/vision_preprocess_golden.py
//   in the pinned hf image): every committed PNG decodes to Pillow's pixels
//   (lossless, so any correct decoder's), and each fit (Gemma 3's 896
//   bilinear aspect-preserving pad; a stretched bicubic resize) is Pillow's
//   byte for byte.
// - Intake bounds refused on the header, before any pixel is decoded:
//   bytes, pixels, a PNG or sequential JPEG stating more pixels than its
//   coded bytes can hold, the decode's peak memory, formats without a
//   decoder (WebP), truncated and inconsistent headers.
// - Slice P3a-3c (golden docs/experiments/m35-p3a3c-jpeg-decode/golden/
//   jpeg_decode.json from tools/reference/vision_preprocess_golden.py
//   `decode`): every committed JPEG decodes by libjpeg-turbo (the lock's
//   3.2.1 since slice T9) to Pillow 12.3.0's pixels byte for byte (its
//   bundled libjpeg-turbo 3.1.4.1; the accurate IDCT and fancy upsampling
//   are exact integer algorithms, so a correct decoder's bytes are the
//   truth here), at full scale and at each DCT scale Pillow's draft takes; the
//   dynamic fit is llama.cpp mtmd's calc_size_preserved_ratio (ported in
//   numpy float32 there) over a sweep of sizes and three pixel limits, with
//   its aspect kept; OpenAI's detail maps to the processor's limits; and
//   images fitted to the rows a context leaves scale down together, as far
//   as the encoder's least size and no further.

#include "chat/image_preprocess.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/json.h"
#include "base/media.h"
#include "base/sha256.h"
#include "chat/image_decode.h"
#include "support/golden.h"

namespace {

namespace chat = llmp::chat;
namespace gd = llmp::test_support::golden;
constexpr std::string_view kExperiment = "m35-p3a-vision";

std::vector<std::uint8_t> ReadFile(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

std::vector<std::uint8_t> Input(std::string_view name) {
  return ReadFile(gd::DefaultPaths().experiments / kExperiment / "inputs" / name);
}

// Bounds roomy enough for every committed input (each is required).
constexpr chat::ImageDecodeBounds kBounds{
    .max_bytes = 64ULL << 20U, .max_pixels = 1ULL << 28U, .max_decode_bytes = 4ULL << 30U};

std::string Hex(std::span<const std::uint8_t> bytes) {
  return llmp::base::ToHex(llmp::base::Sha256().Update(std::as_bytes(bytes)).Finish());
}

TEST(ImagePreprocess, MatchesPillowOnEveryCommittedImage) {
  auto golden = gd::LoadJson(kExperiment, "vision_preprocess.json");
  ASSERT_TRUE(golden.has_value()) << golden.error();
  const auto images = golden->root().find("images");
  ASSERT_TRUE(images.has_value() && images->is_array() && images->size() == 7);
  for (std::size_t i = 0; i < images->size(); ++i) {
    const auto entry = images->at(i);
    const std::string name(entry.find("input")->string());
    SCOPED_TRACE(name);
    const auto bytes = Input(name);
    ASSERT_FALSE(bytes.empty());
    auto decoded = chat::DecodeImage(bytes, kBounds);
    ASSERT_TRUE(decoded.has_value()) << decoded.error();
    EXPECT_EQ(decoded->width, *entry.find("width")->int64());
    EXPECT_EQ(decoded->height, *entry.find("height")->int64());
    EXPECT_EQ(Hex(decoded->rgb), entry.find("decoded_sha256")->string());
    const auto cases = *entry.find("cases");
    for (std::size_t c = 0; c < cases.size(); ++c) {
      const auto k = cases.at(c);
      SCOPED_TRACE(k.find("case")->string());
      auto filter = chat::ResizeFilterNamed(k.find("filter")->string());
      auto pad = chat::ResizePadNamed(k.find("pad")->string());
      ASSERT_TRUE(filter && pad);
      const chat::ImageInputSpec spec{
          .width = static_cast<std::uint32_t>(*k.find("width")->int64()),
          .height = static_cast<std::uint32_t>(*k.find("height")->int64()),
          .filter = *filter,
          .pad = *pad,
          .pad_color = {0, 0, 0}};
      auto fitted = chat::FitImage(*decoded, spec);
      ASSERT_TRUE(fitted.has_value()) << fitted.error();
      ASSERT_EQ(fitted->rgb.size(), std::size_t{spec.width} * spec.height * 3);
      if (Hex(fitted->rgb) == k.find("sha256")->string()) continue;
      // Diagnose: the first differing sample and the channel sums.
      const auto sums = *k.find("channel_sums");
      for (std::size_t ch = 0; ch < 3; ++ch) {
        std::uint64_t sum = 0;
        for (std::size_t p = ch; p < fitted->rgb.size(); p += 3) sum += fitted->rgb[p];
        EXPECT_EQ(sum, *sums.at(ch).int64()) << "channel " << ch;
      }
      const auto step = static_cast<std::size_t>(*k.find("sample_step")->int64());
      const auto sample = *k.find("sample");
      for (std::size_t s = 0; s < sample.size(); ++s) {
        const std::size_t p = s * step * 3;
        const auto px = sample.at(s);
        if (fitted->rgb[p] != *px.at(0).int64() || fitted->rgb[p + 1] != *px.at(1).int64() ||
            fitted->rgb[p + 2] != *px.at(2).int64()) {
          ADD_FAILURE() << "pixel " << (s * step) << " differs";
          break;
        }
      }
      ADD_FAILURE() << "the fitted image's bytes are not Pillow's";
    }
  }
}

// A dynamic geometry's fit (Gemma 4's: 48-pixel cells, 70 to 1,120 of
// them): mtmd's sizes, and at an extreme aspect ratio, where the short
// side's one-cell floor would leave 1,296 cells (60000 x 40 to 62208 x 48),
// the long side cut to the 1,120 cells left, as transformers' processor
// cuts it (max_side_length).
TEST(ImagePreprocess, FitSizeKeepsADynamicGeometryWithinItsMostPixels) {
  const chat::ImageInputSpec spec{.filter = chat::ResizeFilter::kBicubic,
                                  .align = 48,
                                  .min_pixels = 70ULL * 48 * 48,
                                  .max_pixels = 1120ULL * 48 * 48};
  const auto fit = [&](std::uint32_t w, std::uint32_t h) {
    auto size = chat::FitSizeOf(w, h, spec);
    EXPECT_TRUE(size.has_value());
    return size ? std::pair{size->width, size->height} : std::pair{0U, 0U};
  };
  EXPECT_EQ(fit(640, 480), (std::pair{624U, 480U}));      // photo.jpg (mtmd's)
  EXPECT_EQ(fit(4032, 3024), (std::pair{1824U, 1344U}));  // large.jpg (mtmd's)
  EXPECT_EQ(fit(60000, 40), (std::pair{1120U * 48U, 48U}));
  EXPECT_EQ(fit(40, 60000), (std::pair{48U, 1120U * 48U}));
  for (const auto& [w, h] : {std::pair{60000U, 40U}, std::pair{65536U, 1U}, std::pair{1U, 65536U},
                             std::pair{30000U, 100U}}) {
    auto size = chat::FitSizeOf(w, h, spec);
    ASSERT_TRUE(size.has_value()) << w << " x " << h;
    EXPECT_LE(std::uint64_t{size->width} * size->height, spec.max_pixels) << w << " x " << h;
  }
  // Any aspect ratio, any size: within max_pixels, whole cells, at least one.
  std::size_t over = 0;
  for (std::uint32_t w = 1; w <= 65536; w += 61)
    for (std::uint32_t h = 1; h <= 65536; h += 509) {
      auto size = chat::FitSizeOf(w, h, spec);
      if (!size || std::uint64_t{size->width} * size->height > spec.max_pixels ||
          size->width % 48 != 0 || size->height % 48 != 0 || size->width == 0 || size->height == 0)
        ++over;
    }
  EXPECT_EQ(over, 0U);
}

TEST(ImagePreprocess, PlanarUnitIsBytesOver255ChannelMajor) {
  const chat::RgbImage image{.width = 2, .height = 1, .rgb = {0, 51, 255, 1, 2, 3}};
  const auto planes = chat::PlanarUnit(image);
  ASSERT_EQ(planes.size(), 6U);
  EXPECT_EQ(planes[0], 0.0F);
  EXPECT_EQ(planes[1], 1.0F / 255.0F);
  EXPECT_EQ(planes[2], 51.0F / 255.0F);
  EXPECT_EQ(planes[3], 2.0F / 255.0F);
  EXPECT_EQ(planes[4], 1.0F);
  EXPECT_EQ(planes[5], 3.0F / 255.0F);
}

TEST(ImagePreprocess, JpegDecodes) {
  const auto bytes = Input("photo.jpg");
  auto decoded = chat::DecodeImage(bytes, kBounds);
  ASSERT_TRUE(decoded.has_value()) << decoded.error();
  EXPECT_EQ(decoded->width, 640U);
  EXPECT_EQ(decoded->height, 480U);
}

// A PNG of the given IHDR whose IDAT holds `idat` bytes (not a valid zlib
// stream: nothing may read it).
std::vector<std::uint8_t> PngClaiming(std::uint32_t width, std::uint32_t height, std::size_t idat) {
  std::vector<std::uint8_t> out{0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
  const auto be = [&](std::uint32_t v) {
    for (int s = 24; s >= 0; s -= 8) out.push_back(static_cast<std::uint8_t>(v >> s));
  };
  const auto chunk = [&](std::string_view type, std::span<const std::uint8_t> data) {
    be(static_cast<std::uint32_t>(data.size()));
    out.insert(out.end(), type.begin(), type.end());
    out.insert(out.end(), data.begin(), data.end());
    be(0);  // CRC (stb_image does not check it)
  };
  std::vector<std::uint8_t> ihdr;
  for (const std::uint32_t v : {width, height})
    for (int s = 24; s >= 0; s -= 8) ihdr.push_back(static_cast<std::uint8_t>(v >> s));
  ihdr.insert(ihdr.end(), {8, 2, 0, 0, 0});
  chunk("IHDR", ihdr);
  const std::vector<std::uint8_t> data(idat, 0x78);
  chunk("IDAT", data);
  chunk("IEND", {});
  return out;
}

TEST(ImageIntake, RefusedOnTheHeaderBeforeDecode) {
  const auto shapes = Input("shapes.png");
  // Bytes and pixels.
  auto bounds = kBounds;
  bounds.max_bytes = shapes.size() - 1;
  EXPECT_FALSE(chat::PlanImageDecode(shapes, bounds).has_value());
  bounds = kBounds;
  bounds.max_pixels = (448 * 336) - 1;
  EXPECT_FALSE(chat::PlanImageDecode(shapes, bounds).has_value());
  bounds.max_bytes = shapes.size();
  bounds.max_pixels = 448 * 336;
  EXPECT_TRUE(chat::PlanImageDecode(shapes, bounds).has_value());
  // Every bound is required: an unset one refuses.
  EXPECT_FALSE(chat::PlanImageDecode(shapes, {}).has_value());
  // The decode's peak memory.
  auto plan = chat::PlanImageDecode(shapes, kBounds);
  ASSERT_TRUE(plan.has_value()) << plan.error();
  EXPECT_GE(plan->peak_bytes, std::uint64_t{448} * 336 * 3);
  bounds = kBounds;
  bounds.max_decode_bytes = plan->peak_bytes - 1;
  EXPECT_FALSE(chat::DecodeImage(shapes, bounds).has_value());
  // A PNG stating 16000 x 16000 pixels (768 MB) in 64 IDAT bytes: more
  // than deflate's 1032:1 can expand; refused without inflating.
  const auto bomb = PngClaiming(16000, 16000, 64);
  auto refused = chat::DecodeImage(bomb, kBounds);
  ASSERT_FALSE(refused.has_value());
  EXPECT_NE(refused.error().find("deflate"), std::string::npos) << refused.error();
  // A sequential JPEG stating 60000 x 60000 in a few hundred bytes.
  std::vector<std::uint8_t> jpeg{0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x11, 0x08, 0xEA, 0x60, 0xEA, 0x60,
                                 0x03, 0x01, 0x22, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01};
  jpeg.resize(512, 0);
  jpeg.insert(jpeg.end(), {0xFF, 0xD9});
  refused = chat::DecodeImage(jpeg, kBounds);
  ASSERT_FALSE(refused.has_value());
  // WebP (no decoder in the build), truncated and empty payloads.
  const std::vector<std::uint8_t> webp{'R',  'I', 'F', 'F', 30, 0, 0, 0, 'W',  'E',  'B',  'P',
                                       'V',  'P', '8', 'L', 10, 0, 0, 0, 0x2F, 0x3F, 0x00, 0x3F,
                                       0x00, 0,   0,   0,   0,  0, 0, 0, 0,    0};
  refused = chat::DecodeImage(webp, kBounds);
  ASSERT_FALSE(refused.has_value());
  EXPECT_FALSE(chat::DecodeImage(std::span(shapes).first(40), kBounds).has_value());
  EXPECT_FALSE(chat::DecodeImage({}, kBounds).has_value());
}

TEST(ImagePreprocess, NamesAndRanges) {
  EXPECT_FALSE(chat::ResizeFilterNamed("nearest").has_value());
  EXPECT_FALSE(chat::ResizePadNamed("zero").has_value());
  const chat::RgbImage image{.width = 1, .height = 1, .rgb = {1, 2, 3}};
  EXPECT_FALSE(chat::ResizeImage(image, 0, 4, chat::ResizeFilter::kBilinear).has_value());
  EXPECT_FALSE(chat::ResizeImage(image, 65537, 4, chat::ResizeFilter::kBilinear).has_value());
  EXPECT_FALSE(chat::ResizeImage({}, 4, 4, chat::ResizeFilter::kBilinear).has_value());
  auto same = chat::ResizeImage(image, 1, 1, chat::ResizeFilter::kBicubic);
  ASSERT_TRUE(same.has_value());
  EXPECT_EQ(same->rgb, image.rgb);
}

// The review's decompression and decode-work attacks
// (tests/unit/data/images/make_adversarial.py).
std::vector<std::uint8_t> Adversarial(std::string_view name) {
  return ReadFile(gd::DefaultPaths().source_root / "tests" / "unit" / "data" / "images" / name);
}

TEST(ImageIntake, APngInflatingPastItsRowsIsRefusedWithinItsPeak) {
  // A 1x1 RGB PNG (4 raw bytes) whose 65 KB IDAT inflates to 64 MiB: the
  // plan inflates into exactly its rows and refuses it; stb_image would
  // have grown its buffer to 64 MiB within a "bounded" decode.
  const auto bytes = Adversarial("png-inflates-past-rows.png");
  ASSERT_FALSE(bytes.empty());
  auto refused = chat::DecodeImage(
      bytes, {.max_bytes = 20U << 20U, .max_pixels = 2048 * 2048, .max_decode_bytes = 4U << 20U});
  ASSERT_FALSE(refused.has_value());
  EXPECT_NE(refused.error().find("inflate"), std::string::npos) << refused.error();
}

// The review's hand-built scans (make_adversarial.py), stb_image's work
// bounds once and libjpeg's to read now: one scan decodes; a sequential
// frame's second scan (a thousand coding nothing, or its component again)
// is libjpeg's error, as Pillow refuses it (the goldens' emptyscans.jpg and
// twicescan.jpg: JpegsPillowRefusesAreRefused).
TEST(ImageIntake, ASequentialJpegsSecondScanIsLibjpegsRefusal) {
  const auto one = Adversarial("jpeg-one-scan.jpg");
  auto decoded = chat::DecodeImage(one, kBounds);
  ASSERT_TRUE(decoded.has_value()) << decoded.error();
  EXPECT_EQ(decoded->width, 16U);
  for (const std::string_view name : {"jpeg-empty-scans.jpg", "jpeg-component-twice.jpg"}) {
    SCOPED_TRACE(name);
    const auto bytes = Adversarial(name);
    ASSERT_TRUE(chat::PlanImageDecode(bytes, kBounds).has_value());  // its frame is sound
    auto refused = chat::DecodeImage(bytes, kBounds);
    ASSERT_FALSE(refused.has_value());
    EXPECT_NE(refused.error().find("does not decode"), std::string::npos) << refused.error();
  }
}

}  // namespace

namespace {

// Gemma 4's dynamic geometry (its image.input: 48-pixel cells, 70 to
// 1,120 of them, bicubic, aspect kept on black).
constexpr chat::ImageInputSpec kGemma4{.width = 48,
                                       .height = 48,
                                       .filter = chat::ResizeFilter::kBicubic,
                                       .pad = chat::ResizePad::kCeil,
                                       .align = 48,
                                       .min_pixels = 70ULL * 48 * 48,
                                       .max_pixels = 1120ULL * 48 * 48};

// Its rows at a limit: a cell a row (the tower pools 3x3 16-pixel patches).
std::expected<std::uint32_t, std::string> CellsAt(std::uint32_t w, std::uint32_t h,
                                                  std::uint64_t most) {
  auto size = chat::FitSizeOf(w, h, chat::WithMostPixels(kGemma4, most));
  if (!size) return std::unexpected(size.error());
  return (size->width / 48) * (size->height / 48);
}

}  // namespace

// A golden input's bytes: committed, or derived from a committed one (an
// EXIF APP1 segment inserted after its SOI marker), checked against the
// SHA-256 the golden recorded for it.
std::vector<std::uint8_t> GoldenInput(const llmp::base::json::Value& entry) {
  const std::string name(entry.find("input")->string());
  const auto derived = entry.find("derived");
  if (!derived) return Input(name);
  auto bytes = Input(derived->find("from")->string());
  const std::string_view hex = derived->find("insert_after_soi")->string();
  std::vector<std::uint8_t> segment;
  for (std::size_t i = 0; i + 1 < hex.size(); i += 2)
    segment.push_back(
        static_cast<std::uint8_t>(std::stoi(std::string(hex.substr(i, 2)), nullptr, 16)));
  if (bytes.size() < 2) return {};
  bytes.insert(bytes.begin() + 2, segment.begin(), segment.end());
  return bytes;
}

TEST(ImageDecode, JpegsDecodeToPillowsPixelsAtEveryScale) {
  auto golden = gd::LoadJson("m35-p3a3c-jpeg-decode", "jpeg_decode.json");
  ASSERT_TRUE(golden.has_value()) << golden.error();
  // Each input's recorded SHA-256 (the golden's provenance).
  const auto provenance_bytes = ReadFile(gd::DefaultPaths().experiments / "m35-p3a3c-jpeg-decode" /
                                         "golden" / "provenance.json");
  auto provenance = llmp::base::json::Parse(std::string_view(
      reinterpret_cast<const char*>(provenance_bytes.data()), provenance_bytes.size()));
  ASSERT_TRUE(provenance.has_value());
  const auto records = *provenance->root().find("inputs");
  const auto images = *golden->root().find("images");
  // Every JPEG fixture (the streams libjpeg warns about among them), the
  // EXIF-oriented ones (a PNG among them), the Orientation fields Pillow
  // reads its own way and the derived phone-style photo.
  ASSERT_EQ(images.size(), 30U);
  std::size_t compared = 0, reduced = 0, jpegs = 0, turned = 0;
  for (std::size_t i = 0; i < images.size(); ++i) {
    const auto entry = images.at(i);
    const std::string name(entry.find("input")->string());
    SCOPED_TRACE(name);
    const auto bytes = GoldenInput(entry);
    ASSERT_FALSE(bytes.empty());
    EXPECT_EQ(Hex(bytes), records.find(name)->find("sha256")->string());
    const auto orientation = static_cast<std::uint32_t>(*entry.find("orientation")->int64());
    turned += orientation != 1;
    // Its size as shown, from the header.
    auto shape = chat::InspectImage(bytes, kBounds.max_bytes, kBounds.max_pixels);
    ASSERT_TRUE(shape.has_value()) << shape.error();
    EXPECT_EQ(shape->orientation, orientation);
    EXPECT_EQ(shape->width, *entry.find("width")->int64());
    EXPECT_EQ(shape->height, *entry.find("height")->int64());
    jpegs += shape->format == "jpeg";
    const auto scales = *entry.find("scales");
    ASSERT_GE(scales.size(), 1U);
    for (std::size_t s = 0; s < scales.size(); ++s) {
      const auto scale = scales.at(s);
      const auto denom = static_cast<std::uint32_t>(*scale.find("denominator")->int64());
      const auto width = static_cast<std::uint32_t>(*scale.find("width")->int64());
      const auto height = static_cast<std::uint32_t>(*scale.find("height")->int64());
      SCOPED_TRACE(denom);
      // The size Pillow's draft was asked for, upright: its scale is ours.
      chat::ImageDecodeOptions options;
      if (const auto least = *scale.find("least"); least.is_array() && least.size() == 2) {
        options.least_width = static_cast<std::uint32_t>(*least.at(0).int64());
        options.least_height = static_cast<std::uint32_t>(*least.at(1).int64());
      }
      auto plan = chat::PlanImageDecode(bytes, kBounds, options);
      ASSERT_TRUE(plan.has_value()) << plan.error();
      EXPECT_EQ(plan->scale_denominator, denom);
      EXPECT_EQ(plan->orientation, orientation);
      EXPECT_EQ(plan->decoded_width, width);
      EXPECT_EQ(plan->decoded_height, height);
      auto decoded = chat::DecodeImage(bytes, kBounds, options);
      ASSERT_TRUE(decoded.has_value()) << decoded.error();
      EXPECT_EQ(decoded->width, width);
      EXPECT_EQ(decoded->height, height);
      EXPECT_EQ(Hex(decoded->rgb), scale.find("sha256")->string());
      ++compared;
      reduced += denom != 1;
    }
  }
  EXPECT_EQ(compared, images.size() + reduced);
  EXPECT_GE(reduced, jpegs);  // at least one reduced scale each JPEG
  // orient2-8, orient6be, xmp8, orient8.png, phone6 and exifempty (its
  // empty Orientation skipped, its XMP's applies); exifbyte, exif17 and
  // exif18 stay upright, as Pillow leaves them.
  EXPECT_EQ(turned, 12U);
}

// What Pillow refuses, serving refuses: a stream that ends early (a body
// cut short, a missing EOI) as truncated; libjpeg's errors (an
// oversubscribed Huffman table, raised by jpeg_start_decompress after its
// allocations; an unknown marker inside a scan; a sequential frame's second
// scan) as not decoding, each through its error exit's jump.
TEST(ImageDecode, JpegsPillowRefusesAreRefused) {
  auto golden = gd::LoadJson("m35-p3a3c-jpeg-decode", "jpeg_decode.json");
  ASSERT_TRUE(golden.has_value()) << golden.error();
  const auto refused = *golden->root().find("refused");
  ASSERT_EQ(refused.size(), 6U);
  std::size_t truncated = 0;
  for (std::size_t i = 0; i < refused.size(); ++i) {
    const std::string name(refused.at(i).find("input")->string());
    SCOPED_TRACE(name);
    const bool cut = refused.at(i).find("error")->string().find("truncated") != std::string::npos;
    truncated += cut;
    const auto bytes = Input(name);
    auto plan = chat::PlanImageDecode(bytes, kBounds);
    ASSERT_TRUE(plan.has_value()) << plan.error();  // refused by the decode, not the plan
    auto decoded = chat::DecodeImage(bytes, kBounds);
    ASSERT_FALSE(decoded.has_value());
    EXPECT_NE(decoded.error().find(cut ? "truncated" : "does not decode"), std::string::npos)
        << decoded.error();
  }
  EXPECT_EQ(truncated, 2U);
  // The extraneous bytes before EOI are a libjpeg warning, not a refusal
  // (its pixels are Pillow's: JpegsDecodeToPillowsPixelsAtEveryScale).
  EXPECT_TRUE(chat::DecodeImage(Input("extraneous.jpg"), kBounds).has_value());
}

// A 12-bit JPEG is refused on its frame, before any decode.
TEST(ImageDecode, TwelveBitJpegsAreRefused) {
  auto bytes = Input("s444.jpg");
  std::size_t at = 2;
  while (at + 4 < bytes.size() && !(bytes[at] == 0xFF && bytes[at + 1] == 0xC0))
    at += 2 + ((std::size_t{bytes[at + 2]} << 8U) | bytes[at + 3]);
  ASSERT_LT(at + 4, bytes.size());
  ASSERT_EQ(bytes[at + 4], 8U);
  bytes[at + 4] = 12;  // SOF0's sample precision
  auto refused = chat::PlanImageDecode(bytes, kBounds);
  ASSERT_FALSE(refused.has_value());
  EXPECT_NE(refused.error().find("12-bit"), std::string::npos) << refused.error();
}

// A baseline JPEG of the size of a 12-megapixel photo (4032 x 3024, 4:4:4)
// whose components are each coded by their own scan (cjpeg -scans "0;1;2;",
// jpegtran's non-interleaved output): libjpeg buffers its whole image's
// coefficients (jdinput.c, a first scan without every component), which
// the plan charges, and the decode holds in it. Every block's DC
// difference and AC are zero: one-symbol Huffman codes, two bits a block.
std::vector<std::uint8_t> PerComponentScans() {
  std::vector<std::uint8_t> out{0xFF, 0xD8};
  const auto segment = [&](std::uint8_t marker, std::initializer_list<std::uint8_t> body) {
    out.insert(out.end(), {0xFF, marker, static_cast<std::uint8_t>((body.size() + 2) >> 8U),
                           static_cast<std::uint8_t>(body.size() + 2)});
    out.insert(out.end(), body);
  };
  std::vector<std::uint8_t> dqt{0x00};
  dqt.resize(65, 1);
  out.insert(out.end(), {0xFF, 0xDB, 0x00, 67});
  out.insert(out.end(), dqt.begin(), dqt.end());
  segment(0xC0, {8, 0x0B, 0xD0, 0x0F, 0xC0, 3, 1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0});  // 3024 x 4032
  // DC table 0 and AC table 0: one code of one bit, for category 0 and EOB.
  segment(0xC4, {0x00, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00});
  segment(0xC4, {0x10, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00});
  const std::size_t blocks = (4032 / 8) * (3024 / 8);
  for (std::uint8_t c = 1; c <= 3; ++c) {
    segment(0xDA, {1, c, 0x00, 0, 63, 0});
    out.resize(out.size() + (blocks * 2 / 8), 0x00);  // "0" (DC 0) then "0" (EOB), a block
  }
  out.insert(out.end(), {0xFF, 0xD9});
  return out;
}

TEST(ImageDecode, PerComponentScansChargeTheWholeImagesCoefficients) {
  const auto bytes = PerComponentScans();
  auto plan = chat::PlanImageDecode(bytes, kBounds);
  ASSERT_TRUE(plan.has_value()) << plan.error();
  // libjpeg's coefficient buffer: 3 x 504 x 378 blocks of 128 bytes.
  const std::uint64_t coefficients = 3ULL * 504 * 378 * 128;
  EXPECT_GE(plan->peak_bytes, coefficients + (std::uint64_t{4032} * 3024 * 3));
  // Decoded within exactly its plan's peak (libjpeg's own limit).
  auto decoded = chat::DecodeImage(bytes, {.max_bytes = bytes.size(),
                                           .max_pixels = 4032ULL * 3024,
                                           .max_decode_bytes = plan->peak_bytes});
  ASSERT_TRUE(decoded.has_value()) << decoded.error();
  EXPECT_EQ(decoded->width, 4032U);
  EXPECT_EQ(decoded->rgb[0], 128U);  // a zero DC: mid gray
  // The same frame interleaved in one scan buffers none: a smaller plan.
  EXPECT_GT(plan->peak_bytes, coefficients);
}

// The decode polls its caller's cancellation between rows of blocks in
// every scan, and stops at the first poll that says so.
TEST(ImageDecode, AJpegDecodeIsCancellableBetweenScans) {
  const auto bytes = Input("progressive.jpg");
  std::size_t scans = 0;
  for (std::size_t i = 0; i + 1 < bytes.size(); ++i)
    scans += bytes[i] == 0xFF && bytes[i + 1] == 0xDA;
  ASSERT_GE(scans, 5U);
  std::size_t polls = 0;
  const std::function<bool()> count = [&] {
    ++polls;
    return false;
  };
  auto whole = chat::DecodeImage(bytes, kBounds, {.cancelled = &count});
  ASSERT_TRUE(whole.has_value()) << whole.error();
  // At least a poll a scan (each scan's rows of blocks), and the output's.
  EXPECT_GE(polls, scans + whole->height);
  const std::size_t all = polls;
  for (const std::size_t stop : {std::size_t{1}, scans, all / 2}) {
    SCOPED_TRACE(stop);
    polls = 0;
    const std::function<bool()> cancel = [&] { return ++polls >= stop; };
    auto stopped = chat::DecodeImage(bytes, kBounds, {.cancelled = &cancel});
    ASSERT_FALSE(stopped.has_value());
    EXPECT_NE(stopped.error().find("cancelled"), std::string::npos) << stopped.error();
    EXPECT_EQ(polls, stop);  // nothing polled, or decoded, after it
  }
}

// EXIF directories are untrusted (D-109): their offsets and counts are
// checked against the segment; a malformed one reads as upright, a
// well-formed one in either byte order, by any whole-number type, turns
// the image (Pillow's reading; its byte equality is
// JpegsDecodeToPillowsPixelsAtEveryScale's).
TEST(ImageDecode, ExifOrientationIsReadWithinItsSegment) {
  const auto base = Input("s444.jpg");  // 176 x 144
  const auto with = [&](std::vector<std::uint8_t> tiff) {
    std::vector<std::uint8_t> app{0xFF, 0xE1, 0, 0, 'E', 'x', 'i', 'f', 0, 0};
    app.insert(app.end(), tiff.begin(), tiff.end());
    app[2] = static_cast<std::uint8_t>((app.size() - 2) >> 8U);
    app[3] = static_cast<std::uint8_t>(app.size() - 2);
    auto bytes = base;
    bytes.insert(bytes.begin() + 2, app.begin(), app.end());
    auto shape = chat::InspectImage(bytes, kBounds.max_bytes, kBounds.max_pixels);
    EXPECT_TRUE(shape.has_value());
    auto plan = chat::PlanImageDecode(bytes, kBounds);
    EXPECT_TRUE(plan.has_value()) << plan.error();
    if (shape && plan) {
      EXPECT_EQ(shape->orientation, plan->orientation);
      EXPECT_EQ(shape->width, plan->width);
    }
    return shape ? shape->orientation : 0U;
  };
  // Little-endian, one SHORT entry: II*\0, IFD at 8, one entry, next 0.
  const auto entry = [](bool big, std::uint16_t type, std::uint32_t count,
                        std::array<std::uint8_t, 4> value, std::uint32_t ifd = 8,
                        std::uint16_t entries = 1) {
    std::vector<std::uint8_t> t = big ? std::vector<std::uint8_t>{'M', 'M', 0, 0x2A}
                                      : std::vector<std::uint8_t>{'I', 'I', 0x2A, 0};
    const auto put = [&](std::uint64_t v, std::size_t n) {
      for (std::size_t i = 0; i < n; ++i)
        t.push_back(static_cast<std::uint8_t>(v >> (8 * (big ? n - 1 - i : i))));
    };
    put(ifd, 4);
    put(entries, 2);
    put(0x0112, 2);
    put(type, 2);
    put(count, 4);
    t.insert(t.end(), value.begin(), value.end());
    put(0, 4);
    return t;
  };
  EXPECT_EQ(with(entry(false, 3, 1, {6, 0, 0, 0})), 6U);
  EXPECT_EQ(with(entry(true, 3, 1, {0, 8, 0, 0})), 8U);
  EXPECT_EQ(with(entry(false, 4, 1, {5, 0, 0, 0})), 5U);    // LONG
  EXPECT_EQ(with(entry(false, 3, 1, {9, 0, 0, 0})), 1U);    // no such orientation
  EXPECT_EQ(with(entry(false, 3, 0, {6, 0, 0, 0})), 1U);    // no value
  EXPECT_EQ(with(entry(false, 2, 1, {'6', 0, 0, 0})), 1U);  // text
  EXPECT_EQ(with(entry(false, 99, 1, {6, 0, 0, 0})), 1U);   // an unknown type, skipped
  EXPECT_EQ(with(entry(false, 1, 1, {6, 0, 0, 0})), 1U);    // BYTE: bytes to Pillow
  EXPECT_EQ(with(entry(false, 6, 1, {6, 0, 0, 0})), 6U);    // SBYTE: a number
  EXPECT_EQ(with(entry(false, 17, 1, {6, 0, 0, 0})), 1U);   // SLONG8: Pillow skips it
  EXPECT_EQ(with(entry(false, 18, 1, {6, 0, 0, 0})), 1U);   // IFD8: Pillow skips it
  // Offsets past the segment: the IFD, its entries, a value's offset.
  EXPECT_EQ(with(entry(false, 3, 1, {6, 0, 0, 0}, 4000)), 1U);
  EXPECT_EQ(with(entry(false, 3, 1, {6, 0, 0, 0}, 8, 65535)), 6U);    // read up to the end
  EXPECT_EQ(with(entry(false, 5, 1, {0xF0, 0xFF, 0xFF, 0xFF})), 1U);  // a RATIONAL far away
  EXPECT_EQ(with(entry(false, 4, 0x40000001U, {6, 0, 0, 0})), 1U);    // a huge count
  // Not a TIFF header; empty; truncated.
  EXPECT_EQ(with({'X', 'X', 0x2A, 0, 8, 0, 0, 0}), 1U);
  EXPECT_EQ(with({}), 1U);
  EXPECT_EQ(with({'I', 'I', 0x2A}), 1U);
  // A turned image's sides swap.
  auto bytes = base;
  {
    const auto tiff = entry(false, 3, 1, {6, 0, 0, 0});
    std::vector<std::uint8_t> app{
        0xFF, 0xE1, 0, static_cast<std::uint8_t>(tiff.size() + 8), 'E', 'x', 'i', 'f', 0, 0};
    app.insert(app.end(), tiff.begin(), tiff.end());
    bytes.insert(bytes.begin() + 2, app.begin(), app.end());
  }
  auto turned = chat::DecodeImage(bytes, kBounds);
  ASSERT_TRUE(turned.has_value()) << turned.error();
  EXPECT_EQ(turned->width, 144U);
  EXPECT_EQ(turned->height, 176U);
}

// Gemma 4's fit of a reduced decode is Pillow's draft decode then resize
// (from the source's size), byte for byte; its difference from the full
// decode's fit is printed (the reduced decode's loss, which the tower's
// gate judges: docs/experiments/m35-p3a-vision/README.md, P3a-3c).
TEST(ImageDecode, AReducedDecodesFitIsPillowsDraftThenResize) {
  auto golden = gd::LoadJson("m35-p3a3c-jpeg-decode", "jpeg_decode.json");
  ASSERT_TRUE(golden.has_value()) << golden.error();
  const auto images = *golden->root().find("images");
  const auto cases = *golden->root().find("reduced");
  ASSERT_GE(cases.size(), 3U);
  bool large = false;
  for (std::size_t i = 0; i < cases.size(); ++i) {
    const auto c = cases.at(i);
    const std::string name(c.find("input")->string());
    const auto most = static_cast<std::uint64_t>(*c.find("max_pixels")->int64());
    SCOPED_TRACE(std::format("{} at {}", name, most));
    std::vector<std::uint8_t> bytes;
    for (std::size_t k = 0; k < images.size(); ++k)
      if (images.at(k).find("input")->string() == name) bytes = GoldenInput(images.at(k));
    ASSERT_FALSE(bytes.empty());
    const auto spec = chat::WithMostPixels(kGemma4, most);
    auto shape = chat::InspectImage(bytes, kBounds.max_bytes, kBounds.max_pixels);
    ASSERT_TRUE(shape.has_value());
    auto fit = chat::PlanFit(shape->width, shape->height, spec);
    ASSERT_TRUE(fit.has_value()) << fit.error();
    EXPECT_EQ(fit->fitted.width, *c.find("fitted")->at(0).int64());
    EXPECT_EQ(fit->resized.width, *c.find("resized")->at(0).int64());
    EXPECT_EQ(fit->resized.height, *c.find("resized")->at(1).int64());
    auto full = chat::DecodeImage(bytes, kBounds);
    ASSERT_TRUE(full.has_value()) << full.error();
    auto whole = chat::FitImage(*full, spec);
    ASSERT_TRUE(whole.has_value()) << whole.error();
    EXPECT_EQ(Hex(whole->rgb), c.find("full_sha256")->string());
    auto small = chat::DecodeImage(
        bytes, kBounds, {.least_width = fit->resized.width, .least_height = fit->resized.height});
    ASSERT_TRUE(small.has_value()) << small.error();
    EXPECT_EQ(small->width, *c.find("decoded")->at(0).int64());
    EXPECT_EQ(small->height, *c.find("decoded")->at(1).int64());
    auto part = chat::FitImage(*small, spec, shape->width, shape->height);
    ASSERT_TRUE(part.has_value()) << part.error();
    EXPECT_EQ(Hex(part->rgb), c.find("reduced_sha256")->string()) << "not Pillow's draft path";
    ASSERT_EQ(part->rgb.size(), whole->rgb.size());
    std::uint64_t differ = 0, sum = 0;
    double squares = 0.0;
    int worst = 0;
    for (std::size_t b = 0; b < part->rgb.size(); ++b) {
      const int d = std::abs(int{part->rgb[b]} - int{whole->rgb[b]});
      differ += d != 0;
      sum += static_cast<std::uint64_t>(d);
      squares += static_cast<double>(d) * d;
      worst = std::max(worst, d);
    }
    const double mse = squares / static_cast<double>(part->rgb.size());
    std::printf(
        "%s at %llu cells: %u x %u decoded at 1/%u, fitted %u x %u: reduced vs full "
        "max_abs %d mean_abs %.4f differ %llu of %zu psnr %.2f dB\n",
        name.c_str(), static_cast<unsigned long long>(most / (48 * 48)), small->width,
        small->height, shape->width / small->width, part->width, part->height, worst,
        static_cast<double>(sum) / static_cast<double>(part->rgb.size()),
        static_cast<unsigned long long>(differ), part->rgb.size(),
        10.0 * std::log10(255.0 * 255.0 / mse));
    const auto diff = *c.find("difference");
    EXPECT_EQ(worst, *diff.find("max_abs")->int64());
    EXPECT_EQ(differ, static_cast<std::uint64_t>(*diff.find("differ")->int64()));
    large = large || (name == "large.jpg" && most == kGemma4.max_pixels);
  }
  EXPECT_TRUE(large);  // the case the tower's gate measured
}

TEST(ImageDecode, AReducedScaleIsPlannedFromTheSizeItIsResizedTo) {
  const auto bytes = Input("large.jpg");  // 4032 x 3024, its fit 1824 x 1344
  auto fit = chat::PlanFit(4032, 3024, kGemma4);
  ASSERT_TRUE(fit.has_value()) << fit.error();
  EXPECT_EQ(fit->fitted.width, 1824U);
  EXPECT_EQ(fit->fitted.height, 1344U);
  auto full = chat::PlanImageDecode(bytes, kBounds);
  ASSERT_TRUE(full.has_value()) << full.error();
  EXPECT_EQ(full->scale_denominator, 1U);
  auto half = chat::PlanImageDecode(
      bytes, kBounds, {.least_width = fit->resized.width, .least_height = fit->resized.height});
  ASSERT_TRUE(half.has_value()) << half.error();
  EXPECT_EQ(half->scale_denominator, 2U);  // 2016 x 1512 holds 1792 x 1344; 1008 x 756 does not
  EXPECT_EQ(half->decoded_width, 2016U);
  EXPECT_LT(half->peak_bytes, full->peak_bytes);
  auto eighth = chat::PlanImageDecode(bytes, kBounds, {.least_width = 400, .least_height = 300});
  ASSERT_TRUE(eighth.has_value()) << eighth.error();
  EXPECT_EQ(eighth->scale_denominator, 8U);
  EXPECT_EQ(eighth->decoded_height, 378U);
  // A reduced decode's fit is its source's: the same fitted size, near the
  // full decode's pixels (lossy: the quality gate is the tower's, on GPU).
  auto reduced = chat::DecodeImage(
      bytes, kBounds, {.least_width = fit->resized.width, .least_height = fit->resized.height});
  ASSERT_TRUE(reduced.has_value()) << reduced.error();
  auto fitted = chat::FitImage(*reduced, kGemma4, 4032, 3024);
  ASSERT_TRUE(fitted.has_value()) << fitted.error();
  EXPECT_EQ(fitted->width, 1824U);
  EXPECT_EQ(fitted->height, 1344U);
  // A PNG ignores the options.
  auto png =
      chat::PlanImageDecode(Input("wide.png"), kBounds, {.least_width = 1, .least_height = 1});
  ASSERT_TRUE(png.has_value()) << png.error();
  EXPECT_EQ(png->scale_denominator, 1U);
  EXPECT_EQ(png->decoded_width, 900U);
}

// A reduced decode whose pixels happen to have the fitted geometry's size
// is still resized and padded as its source's fit says (the source's
// aspect needs the pad), never passed through unchanged.
TEST(ImagePreprocess, AReducedImageOfTheGeometrysSizeIsStillPadded) {
  chat::RgbImage white{.width = 1824, .height = 1344};
  white.rgb.assign(std::size_t{1824} * 1344 * 3, 255);
  auto plan = chat::PlanFit(4032, 3024, kGemma4);  // resized 1792 x 1344 at x 16
  ASSERT_TRUE(plan.has_value()) << plan.error();
  ASSERT_EQ(plan->resized.width, 1792U);
  auto fitted = chat::FitImage(white, kGemma4, 4032, 3024);
  ASSERT_TRUE(fitted.has_value()) << fitted.error();
  ASSERT_EQ(fitted->width, 1824U);
  const auto at = [&](std::uint32_t x, std::uint32_t y) {
    return fitted->rgb[((std::size_t{y} * fitted->width) + x) * 3];
  };
  EXPECT_EQ(at(0, 600), 0U);  // the pad
  EXPECT_EQ(at(15, 600), 0U);
  EXPECT_EQ(at(16, 600), 255U);  // the image
  EXPECT_EQ(at(1807, 600), 255U);
  EXPECT_EQ(at(1808, 600), 0U);
  // Unreduced, an image of its geometry's size is its own fit.
  auto same = chat::FitImage(white, kGemma4);
  ASSERT_TRUE(same.has_value());
  EXPECT_EQ(same->rgb, white.rgb);
}

TEST(ImagePreprocess, FitSizeIsMtmdsArithmeticAndKeepsTheAspect) {
  auto golden = gd::LoadJson("m35-p3a3c-jpeg-decode", "jpeg_decode.json");
  ASSERT_TRUE(golden.has_value()) << golden.error();
  const auto fit = *golden->root().find("fit");
  ASSERT_EQ(*fit.find("align")->int64(), 48);
  ASSERT_EQ(static_cast<std::uint64_t>(*fit.find("min_pixels")->int64()), kGemma4.min_pixels);
  const auto cases = *fit.find("cases");
  ASSERT_GE(cases.size(), 100U);
  for (std::size_t i = 0; i < cases.size(); ++i) {
    const auto c = cases.at(i);
    const auto w = static_cast<std::uint32_t>(*c.find("width")->int64());
    const auto h = static_cast<std::uint32_t>(*c.find("height")->int64());
    const auto most = static_cast<std::uint64_t>(*c.find("max_pixels")->int64());
    const auto want = *c.find("fitted");
    SCOPED_TRACE(std::format("{} x {} at {}", w, h, most));
    auto got = chat::FitSizeOf(w, h, chat::WithMostPixels(kGemma4, most));
    ASSERT_TRUE(got.has_value()) << got.error();
    EXPECT_EQ(got->width, *want.at(0).int64());
    EXPECT_EQ(got->height, *want.at(1).int64());
    // The aspect kept: one scale puts both of the source's sides within a
    // cell of the fitted ones (unless a side is clamped to one cell).
    if (got->width > 48 && got->height > 48) {
      const double lo = std::max((got->width - 48.0) / w, (got->height - 48.0) / h);
      const double hi = std::min((got->width + 48.0) / w, (got->height + 48.0) / h);
      EXPECT_LE(lo, hi) << got->width << " x " << got->height;
    }
  }
  // Non-square stays non-square: a tall 300 x 700 image is 6 x 15 cells.
  auto tall = chat::FitSizeOf(300, 700, kGemma4);
  ASSERT_TRUE(tall.has_value());
  EXPECT_EQ(tall->width, 288U);
  EXPECT_EQ(tall->height, 720U);
}

TEST(ImagePreprocess, DetailMapsToTheProcessorsLimits) {
  EXPECT_EQ(chat::DetailMostPixels(kGemma4, chat::ImageDetail::kAuto), kGemma4.max_pixels);
  EXPECT_EQ(chat::DetailMostPixels(kGemma4, chat::ImageDetail::kHigh), kGemma4.max_pixels);
  EXPECT_EQ(chat::DetailMostPixels(kGemma4, chat::ImageDetail::kLow), kGemma4.min_pixels);
  // A fixed geometry has one size: detail changes nothing.
  constexpr chat::ImageInputSpec gemma3{.width = 896, .height = 896};
  EXPECT_EQ(chat::DetailMostPixels(gemma3, chat::ImageDetail::kLow), 0U);
  auto fixed = chat::FitSizeOf(4032, 3024, chat::WithMostPixels(gemma3, 1));
  ASSERT_TRUE(fixed.has_value());
  EXPECT_EQ(fixed->width, 896U);
  // low on the phone photo: at most 70 cells, its aspect kept.
  auto low = CellsAt(4032, 3024, chat::DetailMostPixels(kGemma4, chat::ImageDetail::kLow));
  ASSERT_TRUE(low.has_value());
  EXPECT_LE(*low, 70U);
  EXPECT_GE(*low, 60U);
  auto high = CellsAt(4032, 3024, chat::DetailMostPixels(kGemma4, chat::ImageDetail::kHigh));
  ASSERT_TRUE(high.has_value());
  EXPECT_EQ(*high, 1064U);  // mtmd's rows of large.jpg
  // A limit never leaves the processor's range.
  EXPECT_EQ(chat::WithMostPixels(kGemma4, 1).max_pixels, kGemma4.min_pixels);
  EXPECT_EQ(chat::WithMostPixels(kGemma4, 1ULL << 40U).max_pixels, kGemma4.max_pixels);
}

TEST(ImagePreprocess, ImagesFitTheContextTogetherDownToTheirLeast) {
  const std::array<chat::FittedSize, 2> sources{{{4032, 3024}, {640, 480}}};
  const std::array<std::uint64_t, 2> most{kGemma4.max_pixels, kGemma4.max_pixels};
  // Room for both whole: unchanged.
  auto whole = chat::FitImagesToRows(kGemma4, sources, most, 5000, CellsAt);
  ASSERT_TRUE(whole.has_value()) << whole.error();
  EXPECT_EQ(whole->scale, 1.0);
  EXPECT_EQ(whole->rows, 1064U + 130U);
  // 600 rows left: one scale for both, the largest that fits.
  auto fit = chat::FitImagesToRows(kGemma4, sources, most, 600, CellsAt);
  ASSERT_TRUE(fit.has_value()) << fit.error();
  EXPECT_LT(fit->scale, 1.0);
  EXPECT_GT(fit->scale, 0.5);
  EXPECT_LE(fit->rows, 600U);
  std::uint64_t sum = 0;
  for (std::size_t i = 0; i < 2; ++i) {
    auto size = chat::FitSizeOf(sources[i].width, sources[i].height,
                                chat::WithMostPixels(kGemma4, fit->most[i]));
    ASSERT_TRUE(size.has_value());
    sum += (size->width / 48) * (size->height / 48);
    // Each keeps its aspect (4:3 within a cell).
    EXPECT_NEAR(static_cast<double>(size->width) / size->height, 4.0 / 3.0, 0.2);
  }
  EXPECT_EQ(sum, fit->rows);
  // The largest: a little more scale no longer fits.
  auto more = chat::FitImagesToRows(kGemma4, sources, most, fit->rows - 1, CellsAt);
  ASSERT_TRUE(more.has_value());
  EXPECT_LE(more->scale, fit->scale);
  // Down to each image's least size (its 70 cells), and refused below it.
  auto least = chat::FitImagesToRows(kGemma4, sources, most, 140, CellsAt);
  ASSERT_TRUE(least.has_value()) << least.error();
  EXPECT_LE(least->rows, 140U);
  auto refused = chat::FitImagesToRows(kGemma4, sources, most, 100, CellsAt);
  ASSERT_FALSE(refused.has_value());
  EXPECT_NE(refused.error().find("least size"), std::string::npos) << refused.error();
  // A fixed geometry cannot shrink.
  constexpr chat::ImageInputSpec gemma3{.width = 896, .height = 896};
  EXPECT_FALSE(chat::FitImagesToRows(gemma3, sources, most, 600, CellsAt).has_value());
}

TEST(ImagePreprocess, Qwen4ProcessorBoundsPreserve1600x1600Grid) {
  constexpr chat::ImageInputSpec qwen4{.width = 512,
                                       .height = 512,
                                       .filter = chat::ResizeFilter::kBicubic,
                                       .pad = chat::ResizePad::kCeil,
                                       .align = 32,
                                       .min_pixels = 64ULL * 32 * 32,
                                       .max_pixels = 16384ULL * 32 * 32};
  auto fit = chat::FitSizeOf(1600, 1600, qwen4);
  ASSERT_TRUE(fit.has_value()) << fit.error();
  EXPECT_EQ(fit->width, 1600U);
  EXPECT_EQ(fit->height, 1600U);
  EXPECT_EQ(fit->width / 32, 50U);
  EXPECT_EQ(fit->height / 32, 50U);

  // Thumbnail upscaling with tight min == max == 65,536 stays within both bounds.
  constexpr chat::ImageInputSpec tight{.width = 256,
                                       .height = 256,
                                       .filter = chat::ResizeFilter::kBicubic,
                                       .pad = chat::ResizePad::kCeil,
                                       .align = 32,
                                       .min_pixels = 65536ULL,
                                       .max_pixels = 65536ULL};
  auto thumb = chat::FitSizeOf(128, 64, tight);
  ASSERT_TRUE(thumb.has_value()) << thumb.error();
  EXPECT_EQ(thumb->width % 32U, 0U);
  EXPECT_EQ(thumb->height % 32U, 0U);
  const std::uint64_t thumb_px = std::uint64_t{thumb->width} * thumb->height;
  EXPECT_GE(thumb_px, 65536ULL);
  EXPECT_LE(thumb_px, 65536ULL);
}
