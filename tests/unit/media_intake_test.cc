// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "chat/media_intake.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "base/media.h"
#include "expected_error.h"

namespace llmp::chat {
namespace {

template <typename T>
std::string ErrorOrEmpty(const std::expected<T, std::string>& r) {
  return test_support::Failed(r).value_or("");
}

TEST(MediaBaseTest, Base64RoundTripAndRejectsInvalidPadding) {
  const std::vector<std::uint8_t> payload = {0x00, 0x01, 0x7F, 0x80, 0xFE,
                                             0xFF, 'l',  'l',  'm',  'p'};
  const std::string encoded = base::Base64Encode(payload);
  EXPECT_FALSE(encoded.empty());
  EXPECT_GE(base::Base64DecodedByteBound(encoded), payload.size());

  const auto decoded = base::Base64Decode(encoded);
  ASSERT_TRUE(decoded.has_value()) << ErrorOrEmpty(decoded);
  EXPECT_EQ(*decoded, payload);

  const auto bad = base::Base64Decode("abc=def=");
  ASSERT_FALSE(bad.has_value());
}

TEST(MediaBaseTest, PngEncodeInspectAndDecodeRgb8RoundTrip) {
  const std::uint32_t width = 4;
  const std::uint32_t height = 3;
  std::vector<std::uint8_t> rgb(width * height * 3);
  for (std::size_t i = 0; i < rgb.size(); ++i) {
    rgb[i] = static_cast<std::uint8_t>((i * 37U + 11U) & 0xFFU);
  }

  const auto png_bytes = base::EncodePng(rgb, 3, height, width);
  ASSERT_TRUE(png_bytes.has_value()) << ErrorOrEmpty(png_bytes);

  const auto hdr = base::InspectImageHeader(*png_bytes);
  ASSERT_TRUE(hdr.has_value()) << ErrorOrEmpty(hdr);
  EXPECT_EQ(hdr->width, width);
  EXPECT_EQ(hdr->height, height);
  EXPECT_EQ(hdr->format, "png");

  const auto decoded = base::DecodePngRgb8(*png_bytes);
  ASSERT_TRUE(decoded.has_value()) << ErrorOrEmpty(decoded);
  EXPECT_EQ(decoded->width, width);
  EXPECT_EQ(decoded->height, height);
  EXPECT_EQ(decoded->channels, 3U);
  EXPECT_EQ(decoded->pixels, rgb);
}

TEST(MediaBaseTest, WavEncodeInspectAndDecodeMonoF32RoundTrip) {
  const std::uint32_t sample_rate = 16000;
  std::vector<float> samples = {0.0f, 0.25f, -0.25f, 0.5f, -0.5f, 0.75f, -0.75f, 0.125f};

  const auto wav_bytes = base::EncodeWavPcm16(samples, sample_rate, 1);
  ASSERT_TRUE(wav_bytes.has_value()) << ErrorOrEmpty(wav_bytes);

  const auto hdr = base::InspectWavHeader(*wav_bytes);
  ASSERT_TRUE(hdr.has_value()) << ErrorOrEmpty(hdr);
  EXPECT_EQ(hdr->sample_rate, sample_rate);
  EXPECT_EQ(hdr->channels, 1U);
  EXPECT_EQ(hdr->bits_per_sample, 16U);
  EXPECT_EQ(hdr->audio_format, 1U);

  const auto decoded = base::DecodeWavMonoF32(*wav_bytes);
  ASSERT_TRUE(decoded.has_value()) << ErrorOrEmpty(decoded);
  ASSERT_EQ(decoded->size(), samples.size());
  for (std::size_t i = 0; i < samples.size(); ++i) {
    EXPECT_NEAR((*decoded)[i], samples[i], 1e-3f);
  }
}

TEST(MediaIntakeTest, InspectAndValidateChatMediaAcceptsEncodedPngAndWav) {
  const std::vector<std::uint8_t> rgb(16 * 16 * 3, 128);
  const auto png = base::EncodePng(rgb, 3, 16, 16);
  ASSERT_TRUE(png.has_value()) << ErrorOrEmpty(png);

  const std::vector<float> pcm(1600, 0.1f);
  const auto wav = base::EncodeWavPcm16(pcm, 16000, 1);
  ASSERT_TRUE(wav.has_value()) << ErrorOrEmpty(wav);

  Conversation conv;
  std::vector<MessagePart> parts;
  parts.push_back(ImagePart{
      .media_type = "image/png",
      .source = "data:image/png;base64," + base::Base64Encode(*png),
  });
  parts.push_back(AudioPart{
      .media_type = "audio/wav",
      .source = base::Base64Encode(*wav),
      .format = "wav",
  });
  parts.push_back(TextPart{.text = "Describe this image and audio."});
  conv.messages.push_back(Message{
      .role = Role::kUser,
      .content = Content(std::move(parts)),
  });

  const MediaIntakeBounds bounds = DeriveMediaIntakeBounds(1ULL << 30U, 8192, 64);
  const auto items = InspectAndValidateChatMedia(conv, bounds);
  ASSERT_TRUE(items.has_value()) << ErrorOrEmpty(items);
  ASSERT_EQ(items->size(), 2U);
  EXPECT_EQ((*items)[0].kind, MediaKind::kImage);
  EXPECT_EQ((*items)[0].width, 16U);
  EXPECT_EQ((*items)[0].height, 16U);
  EXPECT_EQ((*items)[1].kind, MediaKind::kAudio);
  EXPECT_EQ((*items)[1].audio_windows, 1U);
}

TEST(MediaBaseTest, ReadSafetensorsFileHeaderValidatesOffsetsAndBounds) {
  const auto tmp_dir = std::filesystem::temp_directory_path();
  const auto st_path = tmp_dir / "llmp_media_intake_test_header.safetensors";

  const std::string json_hdr = R"({"weight":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]}})";
  const std::uint64_t hdr_len = json_hdr.size();
  {
    std::ofstream out(st_path, std::ios::binary);
    for (int i = 0; i < 8; ++i) {
      const char b = static_cast<char>((hdr_len >> (i * 8)) & 0xFFU);
      out.write(&b, 1);
    }
    out.write(json_hdr.data(), static_cast<std::streamsize>(json_hdr.size()));
    const std::vector<char> data(24, 0);
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
  }

  const auto parsed = base::ReadSafetensorsFileHeader(st_path.string());
  std::error_code ec;
  std::filesystem::remove(st_path, ec);

  ASSERT_TRUE(parsed.has_value()) << ErrorOrEmpty(parsed);
  ASSERT_EQ(parsed->tensors.size(), 1U);
  const auto* w = parsed->FindTensor("weight");
  ASSERT_NE(w, nullptr);
  EXPECT_EQ(w->dtype, "F32");
  EXPECT_EQ(w->expected_bytes, 24U);
}

}  // namespace
}  // namespace llmp::chat
