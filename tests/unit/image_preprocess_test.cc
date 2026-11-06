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

#include "chat/image_preprocess.h"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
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

TEST(ImageIntake, JpegScansInconsistentWithTheFrameAreRefused) {
  const auto one = Adversarial("jpeg-one-scan.jpg");
  auto decoded = chat::DecodeImage(one, kBounds);
  ASSERT_TRUE(decoded.has_value()) << decoded.error();
  EXPECT_EQ(decoded->width, 16U);
  // A thousand scans coding nothing (each a whole re-decode in stb_image).
  auto refused = chat::DecodeImage(Adversarial("jpeg-empty-scans.jpg"), kBounds);
  ASSERT_FALSE(refused.has_value());
  EXPECT_NE(refused.error().find("codes nothing"), std::string::npos) << refused.error();
  // A sequential component coded by a second scan.
  refused = chat::DecodeImage(Adversarial("jpeg-component-twice.jpg"), kBounds);
  ASSERT_FALSE(refused.has_value());
  EXPECT_NE(refused.error().find("two scans"), std::string::npos) << refused.error();
}

}  // namespace
