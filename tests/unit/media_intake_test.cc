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

TEST(MediaBaseTest, InspectAudioHeaderAcceptsSmallWavFlacOggMp3AndEnforcesMaxDuration) {
  // 1. 44-byte WAV header (< 64 bytes) with 0 samples must be accepted (A1).
  const std::vector<float> empty_pcm;
  const auto wav_44 = base::EncodeWavPcm16(empty_pcm, 16000, 1);
  ASSERT_TRUE(wav_44.has_value());
  ASSERT_EQ(wav_44->size(), 44U);
  const auto wav_hdr =
      base::InspectAudioHeader(*wav_44, /*max_bytes=*/0, /*max_duration_seconds=*/10.0);
  ASSERT_TRUE(wav_hdr.has_value()) << ErrorOrEmpty(wav_hdr);
  EXPECT_EQ(wav_hdr->format, "wav");
  EXPECT_EQ(wav_hdr->sample_rate, 16000U);
  EXPECT_DOUBLE_EQ(wav_hdr->duration_seconds(), 0.0);

  // WAV exceeding max_duration_seconds is rejected (A1).
  const std::vector<float> pcm_2s(32000, 0.0f);
  const auto wav_2s = base::EncodeWavPcm16(pcm_2s, 16000, 1);
  ASSERT_TRUE(wav_2s.has_value());
  EXPECT_FALSE(base::InspectAudioHeader(*wav_2s, 0, /*max_duration_seconds=*/1.0).has_value());
  EXPECT_TRUE(base::InspectAudioHeader(*wav_2s, 0, /*max_duration_seconds=*/3.0).has_value());

  // 2. FLAC STREAMINFO header (42 bytes < 64 bytes): 48kHz, 2 channels, 16 bps, 96000 samples
  // (2.0s)
  std::vector<std::uint8_t> flac(42, 0);
  flac[0] = 'f';
  flac[1] = 'L';
  flac[2] = 'a';
  flac[3] = 'C';
  flac[4] = 0x80;  // last-metadata-block + STREAMINFO (0)
  flac[7] = 34;    // length = 34
  // 20-bit sample_rate = 48000 (0x0BB80), 3-bit channels-1 = 1, 5-bit bps-1 = 15 (0x0F),
  // 36-bit total_samples = 96000 (0x000017700)
  // packed64 = (48000ULL << 44) | (1ULL << 41) | (15ULL << 36) | 96000ULL
  const std::uint64_t packed = (48000ULL << 44U) | (1ULL << 41U) | (15ULL << 36U) | 96000ULL;
  for (std::size_t i = 0; i < 8; ++i) {
    flac[18 + i] = static_cast<std::uint8_t>((packed >> ((7U - i) * 8U)) & 0xFFU);
  }
  const auto flac_hdr = base::InspectAudioHeader(flac, 0, 5.0);
  ASSERT_TRUE(flac_hdr.has_value()) << ErrorOrEmpty(flac_hdr);
  EXPECT_EQ(flac_hdr->format, "flac");
  EXPECT_EQ(flac_hdr->sample_rate, 48000U);
  EXPECT_EQ(flac_hdr->channels, 2U);
  EXPECT_NEAR(flac_hdr->duration_seconds(), 2.0, 1e-4);
  EXPECT_FALSE(base::InspectAudioHeader(flac, 0, 1.0).has_value());

  // 3. OGG Opus header (< 64 bytes: 47 bytes) with granule_pos = 48000 (1.0s at 48kHz)
  std::vector<std::uint8_t> ogg(47, 0);
  ogg[0] = 'O';
  ogg[1] = 'g';
  ogg[2] = 'g';
  ogg[3] = 'S';
  // granule_pos at bytes 6..13 = 48000
  ogg[6] = 0x80;
  ogg[7] = 0xBB;
  ogg[26] = 1;   // 1 segment
  ogg[27] = 19;  // 19-byte OpusHead packet
  const std::string opus_id = "OpusHead";
  std::copy(opus_id.begin(), opus_id.end(), ogg.begin() + 28);
  ogg[36] = 1;  // version 1
  ogg[37] = 2;  // 2 channels
  const auto ogg_hdr = base::InspectAudioHeader(ogg, 0, 2.0);
  ASSERT_TRUE(ogg_hdr.has_value()) << ErrorOrEmpty(ogg_hdr);
  EXPECT_EQ(ogg_hdr->format, "ogg");
  EXPECT_EQ(ogg_hdr->sample_rate, 48000U);
  EXPECT_EQ(ogg_hdr->channels, 2U);
  EXPECT_NEAR(ogg_hdr->duration_seconds(), 1.0, 1e-4);
  EXPECT_FALSE(base::InspectAudioHeader(ogg, 0, 0.5).has_value());

  // 4. MP3 frame header (< 64 bytes: 32 bytes): MPEG1 Layer 3, 128 kbps (index 9), 44100 Hz (index
  // 0)
  std::vector<std::uint8_t> mp3(32, 0);
  mp3[0] = 0xFF;
  mp3[1] = 0xFB;  // sync + MPEG1 + Layer3 + no CRC
  mp3[2] = 0x90;  // bitrate_idx = 9 (128 kbps), sr_idx = 0 (44100 Hz)
  mp3[3] = 0x00;  // stereo
  const auto mp3_hdr = base::InspectAudioHeader(mp3, 0, 1.0);
  ASSERT_TRUE(mp3_hdr.has_value()) << ErrorOrEmpty(mp3_hdr);
  EXPECT_EQ(mp3_hdr->format, "mp3");
  EXPECT_EQ(mp3_hdr->sample_rate, 44100U);
  EXPECT_EQ(mp3_hdr->channels, 2U);
}

TEST(MediaBaseTest, WavAndMp4ParsersRejectNonPcmDeepRecursionAndCorruptTables) {
  // 1. Non-PCM WAV (audio_format = 6, A-law) is rejected by ParseWavSummary / InspectWavHeader
  // (A3).
  const std::vector<float> samples(160, 0.0f);
  auto wav = base::EncodeWavPcm16(samples, 16000, 1);
  ASSERT_TRUE(wav.has_value());
  (*wav)[20] = 6;  // audio_format = 6 (ALAW)
  (*wav)[21] = 0;
  EXPECT_FALSE(base::ParseWavSummary(*wav).has_value());

  // 2. MP4 box recursion depth > 16 is rejected cleanly without stack overflow (A3).
  std::vector<std::uint8_t> deep_mp4(8, 0);
  deep_mp4[3] = 8;
  deep_mp4[4] = 'f';
  deep_mp4[5] = 'r';
  deep_mp4[6] = 'e';
  deep_mp4[7] = 'e';
  for (int depth = 0; depth < 18; ++depth) {
    const std::uint32_t box_size = static_cast<std::uint32_t>(8 + deep_mp4.size());
    std::vector<std::uint8_t> outer(8);
    outer[0] = static_cast<std::uint8_t>((box_size >> 24) & 0xFFU);
    outer[1] = static_cast<std::uint8_t>((box_size >> 16) & 0xFFU);
    outer[2] = static_cast<std::uint8_t>((box_size >> 8) & 0xFFU);
    outer[3] = static_cast<std::uint8_t>(box_size & 0xFFU);
    outer[4] = 'm';
    outer[5] = 'o';
    outer[6] = 'o';
    outer[7] = 'v';
    outer.insert(outer.end(), deep_mp4.begin(), deep_mp4.end());
    deep_mp4 = std::move(outer);
  }
  const auto deep_res = base::ParseMp4Summary(deep_mp4);
  ASSERT_FALSE(deep_res.has_value());
  EXPECT_NE(deep_res.error().find("nesting depth"), std::string::npos);

  // 3. MP4 with negative sample_delta in stts is rejected (A3).
  std::vector<std::uint8_t> bad_stts = {
      0x00, 0x00, 0x00, 0x20, 'm', 'o', 'o',  'v',  0x00, 0x00,
      0x00, 0x18, 's',  't',  't', 's', 0x00, 0x00, 0x00, 0x00,  // version/flags
      0x00, 0x00, 0x00, 0x01,                                    // entry_count = 1
      0x00, 0x00, 0x00, 0x05,                                    // sample_count = 5
      0xFF, 0xFF, 0xFF, 0xFF,                                    // sample_delta = -1 (0xFFFFFFFF)
  };
  const auto stts_res = base::ParseMp4Summary(bad_stts);
  ASSERT_FALSE(stts_res.has_value());
  EXPECT_NE(stts_res.error().find("stts"), std::string::npos);

  // 4. Peak decode byte estimators guard against integer overflow (V2-M3).
  base::PngHeaderInfo huge_png{
      .format = "png", .width = 0xFFFFFFFFU, .height = 0xFFFFFFFFU, .channels = 4};
  EXPECT_FALSE(base::EstimatePngDecodePeakBytes(huge_png).has_value());
  base::PngHeaderInfo valid_png{.format = "png", .width = 100, .height = 200, .channels = 3};
  EXPECT_TRUE(base::EstimatePngDecodePeakBytes(valid_png).has_value());

  base::WavHeaderInfo huge_wav{
      .sample_rate = 48000,
      .channels = 2,
      .bits_per_sample = 16,
      .data_bytes = std::numeric_limits<std::uint64_t>::max(),
  };
  EXPECT_FALSE(base::EstimateWavDecodePeakBytes(huge_wav).has_value());
}

}  // namespace
}  // namespace llmp::chat
