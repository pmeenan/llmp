// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "model/image_pipeline.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace llmp::model {
namespace {

// ============================================================================
// 1. Image Size Adjustment Tests
// ============================================================================

TEST(ImageSizeTest, DefaultDimensionsWhenZeroRequested) {
  const auto res = AdjustImageSize(0, 0);
  ASSERT_TRUE(res.has_value()) << res.error();
  EXPECT_EQ(res->requested_width, 1024U);
  EXPECT_EQ(res->requested_height, 1024U);
  EXPECT_EQ(res->width, 1024U);
  EXPECT_EQ(res->height, 1024U);
  EXPECT_FALSE(res->adjusted);
  EXPECT_TRUE(res->log_message.empty());
}

TEST(ImageSizeTest, ExactGranuleMultiplesUnchanged) {
  const auto res = AdjustImageSize(512, 768);
  ASSERT_TRUE(res.has_value()) << res.error();
  EXPECT_EQ(res->requested_width, 512U);
  EXPECT_EQ(res->requested_height, 768U);
  EXPECT_EQ(res->width, 512U);
  EXPECT_EQ(res->height, 768U);
  EXPECT_FALSE(res->adjusted);
  EXPECT_TRUE(res->log_message.empty());
}

TEST(ImageSizeTest, NonMultipleRoundedDownToGranule) {
  // 1000 / 16 = 62.5 -> 62 * 16 = 992
  const auto res = AdjustImageSize(1000, 1000);
  ASSERT_TRUE(res.has_value()) << res.error();
  EXPECT_EQ(res->requested_width, 1000U);
  EXPECT_EQ(res->requested_height, 1000U);
  EXPECT_EQ(res->width, 992U);
  EXPECT_EQ(res->height, 992U);
  EXPECT_TRUE(res->adjusted);
  EXPECT_FALSE(res->log_message.empty());
  EXPECT_NE(res->log_message.find("1000x1000"), std::string::npos);
  EXPECT_NE(res->log_message.find("992x992"), std::string::npos);
}

TEST(ImageSizeTest, ClampedToAtLeastOneGranule) {
  // Tiny positive dimension < granule (16) clamps to 16
  const auto res = AdjustImageSize(5, 10);
  ASSERT_TRUE(res.has_value()) << res.error();
  EXPECT_EQ(res->requested_width, 5U);
  EXPECT_EQ(res->requested_height, 10U);
  EXPECT_EQ(res->width, 16U);
  EXPECT_EQ(res->height, 16U);
  EXPECT_TRUE(res->adjusted);
  EXPECT_FALSE(res->log_message.empty());
}

TEST(ImageSizeTest, MaxSideScaledDownPreservingAspectRatio) {
  ImageSizeLimits limits;
  limits.granule = 16;
  limits.max_side = 4096;
  limits.max_pixels = 0;  // unlimited pixels

  // 8192 x 4096 exceeds max_side 4096 by factor of 0.5 -> 4096 x 2048
  const auto res = AdjustImageSize(8192, 4096, limits);
  ASSERT_TRUE(res.has_value()) << res.error();
  EXPECT_EQ(res->requested_width, 8192U);
  EXPECT_EQ(res->requested_height, 4096U);
  EXPECT_EQ(res->width, 4096U);
  EXPECT_EQ(res->height, 2048U);
  EXPECT_TRUE(res->adjusted);
  EXPECT_FALSE(res->log_message.empty());
}

TEST(ImageSizeTest, MaxPixelsScaledDownPreservingAspectRatio) {
  ImageSizeLimits limits;
  limits.granule = 16;
  limits.max_side = 8192;
  limits.max_pixels = 4194304;  // 2048 x 2048

  // 4096 x 4096 = 16777216 pixels > 4194304 (factor = sqrt(4194304 / 16777216) = 0.5)
  const auto res = AdjustImageSize(4096, 4096, limits);
  ASSERT_TRUE(res.has_value()) << res.error();
  EXPECT_EQ(res->requested_width, 4096U);
  EXPECT_EQ(res->requested_height, 4096U);
  EXPECT_EQ(res->width, 2048U);
  EXPECT_EQ(res->height, 2048U);
  EXPECT_TRUE(res->adjusted);
  EXPECT_FALSE(res->log_message.empty());
}

TEST(ImageSizeTest, BothLimitsBindPicksMostRestrictive) {
  ImageSizeLimits limits;
  limits.granule = 16;
  limits.max_side = 8192;
  limits.max_pixels = 4194304;  // 2048 x 2048

  // 16384 x 16384: max_side gives scale 0.5; max_pixels gives scale 0.125
  const auto res = AdjustImageSize(16384, 16384, limits);
  ASSERT_TRUE(res.has_value()) << res.error();
  EXPECT_EQ(res->width, 2048U);
  EXPECT_EQ(res->height, 2048U);
  EXPECT_TRUE(res->adjusted);
}

TEST(ImageSizeTest, RefusesInvalidParameters) {
  // Granule 0 is refused
  ImageSizeLimits limits;
  limits.granule = 0;
  EXPECT_FALSE(AdjustImageSize(1024, 1024, limits).has_value());

  // Non-positive dimensions (when not both 0)
  EXPECT_FALSE(AdjustImageSize(0, 1024).has_value());
  EXPECT_FALSE(AdjustImageSize(1024, 0).has_value());

  // 32-bit overflowing w * h (0xFFFF0000 * 0xFFFF0000 == 0 in uint32_t) must not bypass
  // max_pixels scaling, and impossible granule > max_pixels is refused (V2-M2).
  const auto scaled_huge = AdjustImageSize(0xFFFF0000U, 0xFFFF0000U);
  ASSERT_TRUE(scaled_huge.has_value()) << scaled_huge.error();
  EXPECT_EQ(scaled_huge->width, 2048U);
  EXPECT_EQ(scaled_huge->height, 2048U);

  ImageSizeLimits impossible_limits;
  impossible_limits.granule = 64;
  impossible_limits.max_pixels = 1024;
  EXPECT_FALSE(AdjustImageSize(128, 128, impossible_limits).has_value());

  ImageHeaderInfo huge_hdr;
  huge_hdr.width = 0xFFFFFFFFU;
  huge_hdr.height = 0xFFFFFFFFU;
  EXPECT_EQ(huge_hdr.pixels(), std::uint64_t{0xFFFFFFFFU} * std::uint64_t{0xFFFFFFFFU});
}

TEST(ParseAndAdjustImageSizeTest, EmptyStringUsesDefaults) {
  const auto res = ParseAndAdjustImageSize("");
  ASSERT_TRUE(res.has_value()) << res.error();
  EXPECT_EQ(res->width, 1024U);
  EXPECT_EQ(res->height, 1024U);
  EXPECT_FALSE(res->adjusted);
}

TEST(ParseAndAdjustImageSizeTest, ParsesValidDimensions) {
  const auto r1 = ParseAndAdjustImageSize("1024x768");
  ASSERT_TRUE(r1.has_value()) << r1.error();
  EXPECT_EQ(r1->width, 1024U);
  EXPECT_EQ(r1->height, 768U);

  // Case insensitive 'X'
  const auto r2 = ParseAndAdjustImageSize("512X512");
  ASSERT_TRUE(r2.has_value()) << r2.error();
  EXPECT_EQ(r2->width, 512U);
  EXPECT_EQ(r2->height, 512U);

  // Needs adjustment
  const auto r3 = ParseAndAdjustImageSize("1000x1000");
  ASSERT_TRUE(r3.has_value()) << r3.error();
  EXPECT_EQ(r3->width, 992U);
  EXPECT_EQ(r3->height, 992U);
  EXPECT_TRUE(r3->adjusted);
}

TEST(ParseAndAdjustImageSizeTest, RefusesMalformedStrings) {
  EXPECT_FALSE(ParseAndAdjustImageSize("1024").has_value());
  EXPECT_FALSE(ParseAndAdjustImageSize("1024x1024x1024").has_value());
  EXPECT_FALSE(ParseAndAdjustImageSize("1024x").has_value());
  EXPECT_FALSE(ParseAndAdjustImageSize("x1024").has_value());
  EXPECT_FALSE(ParseAndAdjustImageSize("-10x20").has_value());
  EXPECT_FALSE(ParseAndAdjustImageSize("1024 x 1024").has_value());
  EXPECT_FALSE(ParseAndAdjustImageSize("0x1024").has_value());
  EXPECT_FALSE(ParseAndAdjustImageSize("1024x0").has_value());
  EXPECT_FALSE(ParseAndAdjustImageSize("0x0").has_value());
  EXPECT_FALSE(ParseAndAdjustImageSize("abcxdef").has_value());
  EXPECT_FALSE(ParseAndAdjustImageSize("99999999999999999999x1024").has_value());
}

// ============================================================================
// 2. Rectangular & 3-Axis RoPE Tests
// ============================================================================

TEST(RotaryTest, RectangularGridDelegatesSquareParity) {
  ImageDenoiserProfile p;
  p.head_dim = 128;
  p.rope_axes = {16, 56, 56};
  p.rope_theta = 10000.0f;

  const std::uint32_t text_rows = 16;
  const std::uint32_t grid = 32;

  const auto square = ImageDenoiserRotary(p, text_rows, grid);
  const auto rect = ImageDenoiserRotaryRect(p, text_rows, grid, grid);

  ASSERT_EQ(square.size(), rect.size());
  for (std::size_t i = 0; i < square.size(); ++i) {
    EXPECT_EQ(square[i], rect[i]) << "mismatch at index " << i;
  }
}

TEST(RotaryTest, RectangularMingImageAxes) {
  // Ming-Image-0.1-Design profile: rope_axes = {32, 48, 48}, rope_theta = 256.0f
  ImageDenoiserProfile p;
  p.head_dim = 128;
  p.rope_axes = {32, 48, 48};
  p.rope_theta = 256.0f;

  const std::uint32_t text_rows = 8;
  const std::uint32_t height = 12;
  const std::uint32_t width = 16;

  const auto rot = ImageDenoiserRotaryRect(p, text_rows, height, width);
  const std::size_t expected_rows = text_rows + (height * width);
  const std::size_t pairs = p.head_dim / 2;
  EXPECT_EQ(rot.size(), expected_rows * pairs * 2);

  // Validate cos^2 + sin^2 ≈ 1.0 for all entries
  for (std::size_t r = 0; r < expected_rows; ++r) {
    for (std::size_t k = 0; k < pairs; ++k) {
      const float c = rot[((r * pairs) + k) * 2];
      const float s = rot[(((r * pairs) + k) * 2) + 1];
      EXPECT_NEAR((c * c) + (s * s), 1.0f, 1e-4f);
    }
  }

  // Validate text row 0: position is {0, 0, 0}, so all angles are 0 and cos is 1.0
  for (std::size_t k = 0; k < pairs; ++k) {
    EXPECT_FLOAT_EQ(rot[k * 2], 1.0f);
    EXPECT_FLOAT_EQ(rot[(k * 2) + 1], 0.0f);
  }
}

// ============================================================================
// 3. PNG Encoder Tests
// ============================================================================

TEST(EncodePngTest, EncodesRgbAndInspectsHeader) {
  const std::uint32_t width = 32;
  const std::uint32_t height = 24;
  const std::uint32_t channels = 3;
  std::vector<std::uint8_t> pixels(width * height * channels);
  for (std::size_t i = 0; i < pixels.size(); ++i) {
    pixels[i] = static_cast<std::uint8_t>(i & 0xFF);
  }

  const auto encoded = EncodePng(pixels, channels, height, width);
  ASSERT_TRUE(encoded.has_value()) << encoded.error();

  // Valid PNG signature
  ASSERT_GE(encoded->size(), 8U);
  const std::array<std::uint8_t, 8> kPngSig = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
  EXPECT_TRUE(std::equal(kPngSig.begin(), kPngSig.end(), encoded->begin()));

  // Inspect header pre-decode
  const auto info = InspectImageHeader(*encoded);
  ASSERT_TRUE(info.has_value()) << info.error();
  EXPECT_EQ(info->format, "png");
  EXPECT_EQ(info->width, width);
  EXPECT_EQ(info->height, height);
  EXPECT_EQ(info->channels, channels);
  EXPECT_EQ(info->pixels(), std::uint64_t{width} * height);
}

TEST(EncodePngTest, EncodesRgbaTransparentAndInspectsHeader) {
  const std::uint32_t width = 48;
  const std::uint32_t height = 36;
  const std::uint32_t channels = 4;
  std::vector<std::uint8_t> pixels(width * height * channels);
  for (std::size_t i = 0; i < pixels.size(); ++i) {
    pixels[i] = static_cast<std::uint8_t>((i * 7) & 0xFF);
  }

  const auto encoded = EncodePng(pixels, channels, height, width);
  ASSERT_TRUE(encoded.has_value()) << encoded.error();

  const auto info = InspectImageHeader(*encoded);
  ASSERT_TRUE(info.has_value()) << info.error();
  EXPECT_EQ(info->format, "png");
  EXPECT_EQ(info->width, width);
  EXPECT_EQ(info->height, height);
  EXPECT_EQ(info->channels, 4U);
}

TEST(EncodePngTest, EncodesLargeMultiBlockImage) {
  // 256x256 RGB image uncompressed scanline data: 256 * (1 + 256*3) = 196864 bytes > 65535
  const std::uint32_t width = 256;
  const std::uint32_t height = 256;
  const std::uint32_t channels = 3;
  std::vector<std::uint8_t> pixels(width * height * channels, 128);

  const auto encoded = EncodePng(pixels, channels, height, width);
  ASSERT_TRUE(encoded.has_value()) << encoded.error();

  const auto info = InspectImageHeader(*encoded);
  ASSERT_TRUE(info.has_value()) << info.error();
  EXPECT_EQ(info->format, "png");
  EXPECT_EQ(info->width, 256U);
  EXPECT_EQ(info->height, 256U);
}

TEST(EncodePngTest, RefusesInvalidArguments) {
  std::vector<std::uint8_t> buf(100);
  // Unsupported channels
  EXPECT_FALSE(EncodePng(buf, 1, 10, 10).has_value());
  EXPECT_FALSE(EncodePng(buf, 2, 10, 10).has_value());
  EXPECT_FALSE(EncodePng(buf, 5, 10, 10).has_value());

  // Zero dimensions
  EXPECT_FALSE(EncodePng(buf, 3, 0, 10).has_value());
  EXPECT_FALSE(EncodePng(buf, 3, 10, 0).has_value());

  // Buffer size mismatch
  EXPECT_FALSE(EncodePng(buf, 3, 10, 10).has_value());  // 100 != 10*10*3
}

// ============================================================================
// 4. Pre-Decode Media Header Bounds Inspection Tests
// ============================================================================

TEST(InspectImageHeaderTest, InspectsJpegHeader) {
  // Construct a synthetic JPEG with SOI, APP0, and SOF0
  std::vector<std::uint8_t> jpeg = {
      0xFF, 0xD8,  // SOI
      // APP0 marker
      0xFF, 0xE0, 0x00, 0x10, 'J', 'F', 'I', 'F', 0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x00, 0x01,
      0x00, 0x00,
      // SOF0 marker: length 17, precision 8, height 480, width 640, components 3
      0xFF, 0xC0, 0x00, 0x11, 0x08, 0x01, 0xE0,  // height = 480
      0x02, 0x80,                                // width = 640
      0x03,                                      // components = 3
      0x01, 0x11, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01,
      // SOS marker
      0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00, 0xFF, 0xD9  // EOI
  };

  const auto info = InspectImageHeader(jpeg);
  ASSERT_TRUE(info.has_value()) << info.error();
  EXPECT_EQ(info->format, "jpeg");
  EXPECT_EQ(info->width, 640U);
  EXPECT_EQ(info->height, 480U);
  EXPECT_EQ(info->channels, 3U);
  EXPECT_EQ(info->pixels(), 640ULL * 480);
}

TEST(InspectImageHeaderTest, InspectsJpegWithFillBytesAndSof2) {
  // JPEG with SOF2 (Progressive) and multiple 0xFF fill bytes
  std::vector<std::uint8_t> jpeg = {
      0xFF, 0xD8,              // SOI
      0xFF, 0xFF, 0xFF, 0xC2,  // Fill bytes before SOF2
      0x00, 0x0B,              // Length 11
      0x08,                    // Precision 8
      0x03, 0x00,              // Height 768
      0x04, 0x00,              // Width 1024
      0x01,                    // Components 1 (Grayscale)
      0x01, 0x11, 0x00         // Component 1
  };

  const auto info = InspectImageHeader(jpeg);
  ASSERT_TRUE(info.has_value()) << info.error();
  EXPECT_EQ(info->format, "jpeg");
  EXPECT_EQ(info->width, 1024U);
  EXPECT_EQ(info->height, 768U);
  EXPECT_EQ(info->channels, 1U);
}

TEST(InspectImageHeaderTest, InspectsWebpVp8Lossy) {
  // RIFF header with "VP8 " chunk
  std::vector<std::uint8_t> webp = {
      'R', 'I', 'F', 'F', 0x20, 0x00, 0x00, 0x00,                      // file size - 8
      'W', 'E', 'B', 'P', 'V', 'P', '8', ' ', 0x10, 0x00, 0x00, 0x00,  // chunk size 16
      // VP8 frame tag: keyframe, version 0, show_frame 1, first_part_size 0
      0x00, 0x00, 0x00, 0x9D, 0x01, 0x2A,  // start code
      0x20, 0x03,                          // width: 800 (0x0320)
      0x58, 0x02,                          // height: 600 (0x0258)
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00   // remaining bytes
  };

  const auto info = InspectImageHeader(webp);
  ASSERT_TRUE(info.has_value()) << info.error();
  EXPECT_EQ(info->format, "webp");
  EXPECT_EQ(info->width, 800U);
  EXPECT_EQ(info->height, 600U);
  EXPECT_EQ(info->channels, 3U);
}

TEST(InspectImageHeaderTest, InspectsWebpVp8lLossless) {
  // RIFF header with "VP8L" chunk: width 512, height 384, alpha 1
  // width-1 = 511 (0x1FF), height-1 = 383 (0x17F)
  // val = 0x1FF | (0x17F << 14) | (1 << 28) = 0x1FF | 0x005FC000 | 0x10000000 = 0x105FC1FF
  const std::uint32_t val = 511 | (383 << 14) | (1 << 28);
  std::vector<std::uint8_t> webp = {
      'R',
      'I',
      'F',
      'F',
      0x18,
      0x00,
      0x00,
      0x00,  // file size - 8
      'W',
      'E',
      'B',
      'P',
      'V',
      'P',
      '8',
      'L',
      0x05,
      0x00,
      0x00,
      0x00,  // chunk size 5
      0x2F,  // VP8L signature
      static_cast<std::uint8_t>(val & 0xFF),
      static_cast<std::uint8_t>((val >> 8) & 0xFF),
      static_cast<std::uint8_t>((val >> 16) & 0xFF),
      static_cast<std::uint8_t>((val >> 24) & 0xFF),
      0x00  // padding byte for odd chunk size
  };

  const auto info = InspectImageHeader(webp);
  ASSERT_TRUE(info.has_value()) << info.error();
  EXPECT_EQ(info->format, "webp");
  EXPECT_EQ(info->width, 512U);
  EXPECT_EQ(info->height, 384U);
  EXPECT_EQ(info->channels, 4U);
}

TEST(InspectImageHeaderTest, InspectsWebpVp8xExtended) {
  // RIFF header with "VP8X" chunk: canvas width 1920, height 1080, alpha flag 0x10
  // width-1 = 1919 (0x00077F), height-1 = 1079 (0x000437)
  std::vector<std::uint8_t> webp = {
      'R',  'I',  'F',  'F', 0x1A, 0x00, 0x00, 0x00, 'W',  'E',
      'B',  'P',  'V',  'P', '8',  'X',  0x0A, 0x00, 0x00, 0x00,  // chunk size 10
      0x10,                                                       // flags: alpha
      0x00, 0x00, 0x00,                                           // reserved
      0x7F, 0x07, 0x00,                                           // width-1 (1919)
      0x37, 0x04, 0x00                                            // height-1 (1079)
  };

  const auto info = InspectImageHeader(webp);
  ASSERT_TRUE(info.has_value()) << info.error();
  EXPECT_EQ(info->format, "webp");
  EXPECT_EQ(info->width, 1920U);
  EXPECT_EQ(info->height, 1080U);
  EXPECT_EQ(info->channels, 4U);
}

TEST(InspectImageHeaderTest, RefusesPastMaxBytesBoundBeforeDecode) {
  std::vector<std::uint8_t> bytes(1000, 0);
  const auto res = InspectImageHeader(bytes, /*max_bytes=*/500);
  ASSERT_FALSE(res.has_value());
  EXPECT_NE(res.error().find("exceeds max_bytes"), std::string::npos);
}

TEST(InspectImageHeaderTest, RefusesPastMaxPixelsBoundBeforeDecode) {
  // 1920 x 1080 = 2073600 pixels
  std::vector<std::uint8_t> webp = {'R',  'I',  'F',  'F',  0x1A, 0x00, 0x00, 0x00, 'W',  'E',
                                    'B',  'P',  'V',  'P',  '8',  'X',  0x0A, 0x00, 0x00, 0x00,
                                    0x10, 0x00, 0x00, 0x00, 0x7F, 0x07, 0x00, 0x37, 0x04, 0x00};

  // Bound at 1000000 pixels
  const auto res = InspectImageHeader(webp, /*max_bytes=*/0, /*max_pixels=*/1000000);
  ASSERT_FALSE(res.has_value());
  EXPECT_NE(res.error().find("exceed max_pixels"), std::string::npos);
}

TEST(InspectImageHeaderTest, RefusesTruncatedOrCorruptHeaders) {
  // Too short
  std::vector<std::uint8_t> short_bytes = {0x89, 'P', 'N', 'G'};
  EXPECT_FALSE(InspectImageHeader(short_bytes).has_value());

  // Unknown format
  std::vector<std::uint8_t> unknown(64, 0x42);
  EXPECT_FALSE(InspectImageHeader(unknown).has_value());

  // Truncated JPEG SOF
  std::vector<std::uint8_t> trunc_jpeg = {0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x05, 0x08};
  EXPECT_FALSE(InspectImageHeader(trunc_jpeg).has_value());

  // Truncated WebP
  std::vector<std::uint8_t> trunc_webp = {'R', 'I', 'F', 'F', 0x10, 0, 0, 0, 'W', 'E', 'B', 'P'};
  EXPECT_FALSE(InspectImageHeader(trunc_webp).has_value());
}

TEST(Ideogram4HostMathTest, TimestepSinusoidHandlesSmallDimSafely) {
  for (const std::uint32_t dim : {0U, 1U, 2U, 3U}) {
    const auto emb = Ideogram4TimestepSinusoid(dim, 0.5f);
    ASSERT_EQ(emb.size(), dim);
    for (const float v : emb) {
      EXPECT_TRUE(std::isfinite(v));
      EXPECT_FLOAT_EQ(v, 0.0f);
    }
  }
  const auto full = Ideogram4TimestepSinusoid(256U, 0.5f);
  ASSERT_EQ(full.size(), 256U);
  for (const float v : full) {
    EXPECT_TRUE(std::isfinite(v));
  }
}

}  // namespace
}  // namespace llmp::model
