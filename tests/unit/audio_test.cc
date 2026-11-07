// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Audio on the host (slice P4; chat/audio.h): WAV decoding of every PCM and
// float layout with its header bounds and honest refusals, the channel
// downmix, the resampler's arithmetic on analytic signals (a tone's
// amplitude and phase, a tone above the target's Nyquist removed, DC kept),
// the encoder's windows and the extractor's frame count. The resampler and
// the log-mel features are held to their references (soxr, scipy and
// transformers' Gemma4AudioFeatureExtractor) on the committed clips in
// audio_reference_test.

#include "chat/audio.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numbers>
#include <string>
#include <vector>

namespace llmp::chat {
namespace {

void Put16(std::vector<std::uint8_t>& b, std::uint16_t v) {
  b.push_back(static_cast<std::uint8_t>(v));
  b.push_back(static_cast<std::uint8_t>(v >> 8U));
}
void Put32(std::vector<std::uint8_t>& b, std::uint32_t v) {
  for (unsigned i = 0; i < 4; ++i) b.push_back(static_cast<std::uint8_t>(v >> (8U * i)));
}
void Tag(std::vector<std::uint8_t>& b, const char* t) { b.insert(b.end(), t, t + 4); }

// A RIFF WAVE file of `data` (raw sample bytes) with the given format.
std::vector<std::uint8_t> Wav(std::uint16_t format, std::uint16_t channels, std::uint32_t rate,
                              std::uint16_t bits, const std::vector<std::uint8_t>& data,
                              bool extensible = false, std::uint32_t data_size = 0xFFFFFFFEU) {
  std::vector<std::uint8_t> b;
  Tag(b, "RIFF");
  Put32(b, 0);
  Tag(b, "WAVE");
  // A chunk the decoder skips, of odd length (word aligned).
  Tag(b, "LIST");
  Put32(b, 3);
  b.insert(b.end(), {'a', 'b', 'c', 0});
  Tag(b, "fmt ");
  Put32(b, extensible ? 40 : 16);
  Put16(b, extensible ? 0xFFFE : format);
  Put16(b, channels);
  Put32(b, rate);
  Put32(b, rate * channels * bits / 8U);
  Put16(b, static_cast<std::uint16_t>(channels * bits / 8U));
  Put16(b, bits);
  if (extensible) {
    Put16(b, 22);
    Put16(b, bits);
    Put32(b, 0);
    Put16(b, format);  // the subformat GUID's first two bytes
    for (int i = 0; i < 14; ++i) b.push_back(0);
  }
  Tag(b, "data");
  Put32(b, data_size == 0xFFFFFFFEU ? static_cast<std::uint32_t>(data.size()) : data_size);
  b.insert(b.end(), data.begin(), data.end());
  return b;
}

TEST(Audio, DecodesSixteenBitStereoAsTheMeanOfItsChannels) {
  std::vector<std::uint8_t> data;
  for (const int v : {16384, -16384, 32767, 32767, -32768, 0})
    Put16(data, static_cast<std::uint16_t>(v));
  auto decoded = DecodeAudio(Wav(1, 2, 44100, 16, data));
  ASSERT_TRUE(decoded) << decoded.error();
  EXPECT_EQ(decoded->header.rate, 44100U);
  EXPECT_EQ(decoded->header.channels, 2U);
  ASSERT_EQ(decoded->mono.size(), 3U);
  EXPECT_FLOAT_EQ(decoded->mono[0], 0.0F);
  EXPECT_FLOAT_EQ(decoded->mono[1], 32767.0F / 32768.0F);
  EXPECT_FLOAT_EQ(decoded->mono[2], -0.5F);
}

TEST(Audio, DecodesEveryIntegerAndFloatLayout) {
  {  // 8-bit: unsigned, offset by 128.
    auto d = DecodeAudio(Wav(1, 1, 8000, 8, {0, 128, 255}));
    ASSERT_TRUE(d) << d.error();
    EXPECT_FLOAT_EQ(d->mono[0], -1.0F);
    EXPECT_FLOAT_EQ(d->mono[1], 0.0F);
    EXPECT_FLOAT_EQ(d->mono[2], 127.0F / 128.0F);
  }
  {  // 24-bit, sign extended.
    auto d = DecodeAudio(Wav(1, 1, 48000, 24, {0x00, 0x00, 0x80, 0xFF, 0xFF, 0x7F}));
    ASSERT_TRUE(d) << d.error();
    EXPECT_FLOAT_EQ(d->mono[0], -1.0F);
    EXPECT_FLOAT_EQ(d->mono[1], 8388607.0F / 8388608.0F);
  }
  {  // 32-bit integer.
    std::vector<std::uint8_t> data;
    Put32(data, 0x40000000U);
    auto d = DecodeAudio(Wav(1, 1, 16000, 32, data));
    ASSERT_TRUE(d) << d.error();
    EXPECT_FLOAT_EQ(d->mono[0], 0.5F);
  }
  {  // 32-bit float, WAVE_FORMAT_EXTENSIBLE.
    std::vector<std::uint8_t> data;
    const float v = -0.25F;
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    Put32(data, bits);
    auto d = DecodeAudio(Wav(3, 1, 22050, 32, data, true));
    ASSERT_TRUE(d) << d.error();
    EXPECT_TRUE(d->header.floating);
    EXPECT_FLOAT_EQ(d->mono[0], -0.25F);
  }
  {  // 64-bit float.
    std::vector<std::uint8_t> data(8);
    const double v = 0.125;
    std::memcpy(data.data(), &v, 8);
    auto d = DecodeAudio(Wav(3, 1, 22050, 64, data));
    ASSERT_TRUE(d) << d.error();
    EXPECT_FLOAT_EQ(d->mono[0], 0.125F);
  }
}

TEST(Audio, AStreamingWritersSizeReadsTheWholeBlocksPresent) {
  std::vector<std::uint8_t> data;
  for (const int v : {1, 2, 3}) Put16(data, static_cast<std::uint16_t>(v));
  data.push_back(7);  // half a block
  auto d = DecodeAudio(Wav(1, 1, 16000, 16, data, false, 0xFFFFFFFFU));
  ASSERT_TRUE(d) << d.error();
  EXPECT_EQ(d->header.frames, 3U);
}

TEST(Audio, RefusesOnlyWhatItCannotDecode) {
  const std::vector<std::uint8_t> flac{'f', 'L', 'a', 'C', 0, 0, 0, 34, 0, 0, 0, 0};
  EXPECT_FALSE(DecodeAudio(flac));
  EXPECT_FALSE(DecodeAudio(Wav(1, 1, 16000, 12, {0, 0})));  // 12-bit PCM
  EXPECT_FALSE(DecodeAudio(Wav(2, 1, 16000, 16, {0, 0})));  // ADPCM
  EXPECT_FALSE(DecodeAudio(Wav(1, 0, 16000, 16, {0, 0})));  // no channels
  EXPECT_FALSE(DecodeAudio(Wav(1, 1, 0, 16, {0, 0})));      // no rate
  auto big = Wav(1, 1, 16000, 16, std::vector<std::uint8_t>(64));
  EXPECT_FALSE(DecodeAudio(big, 10));  // more frames than the caller holds
  EXPECT_TRUE(DecodeAudio(big, 32));
  auto header = InspectAudio(big);
  ASSERT_TRUE(header) << header.error();
  EXPECT_EQ(header->frames, 32U);
}

TEST(Audio, HostileHeadersAreRefusedBeforeAnythingIsSized) {
  // A declared rate never sizes the resampler: outside 1 kHz to 768 kHz the
  // header is refused (a 4,294,967,291 Hz header once asked for terabytes).
  std::vector<std::uint8_t> two;
  Put16(two, 1);
  Put16(two, 2);
  for (const std::uint32_t rate : {1U, 999U, 768001U, 4294967291U}) {
    SCOPED_TRACE(rate);
    EXPECT_FALSE(DecodeAudio(Wav(1, 1, rate, 16, two)));
    EXPECT_FALSE(InspectAudio(Wav(1, 1, rate, 16, two)));
  }
  EXPECT_TRUE(DecodeAudio(Wav(1, 1, 768000, 16, two)));
  EXPECT_TRUE(DecodeAudio(Wav(1, 1, 1000, 16, two)));
  const std::vector<float> few(768, 0.25F);
  EXPECT_FALSE(Resample(few, 4294967291U, 16000));
  EXPECT_FALSE(Resample(few, 1, 16000));
  EXPECT_FALSE(Resample(few, 16000, 4294967291U));
  // The extremes the range admits run within their bounds: the most taps
  // (768 kHz down, a rate sharing no factor with 16 kHz: the table capped,
  // interpolated) and the largest output (1 kHz up to 768 kHz).
  auto down = Resample(few, 767999, 16000);
  ASSERT_TRUE(down) << down.error();
  EXPECT_EQ(down->size(), (768U * 16000U + 767998U) / 767999U);
  for (const float v : *down) ASSERT_TRUE(std::isfinite(v));
  auto up = Resample(std::vector<float>(100, 0.5F), 1000, 768000);
  ASSERT_TRUE(up) << up.error();
  EXPECT_EQ(up->size(), 76800U);
  // A non-finite float sample is refused, not passed into the features.
  std::vector<std::uint8_t> data(8);
  const float nan = std::numeric_limits<float>::quiet_NaN(), one = 1.0F;
  std::memcpy(data.data(), &one, 4);
  std::memcpy(data.data() + 4, &nan, 4);
  EXPECT_FALSE(DecodeAudio(Wav(3, 1, 16000, 32, data)));
  const float inf = std::numeric_limits<float>::infinity();
  std::memcpy(data.data() + 4, &inf, 4);
  EXPECT_FALSE(DecodeAudio(Wav(3, 1, 16000, 32, data)));
}

double Rms(const std::vector<float>& a, std::size_t from, std::size_t to,
           const std::vector<double>& b) {
  double sum = 0;
  for (std::size_t i = from; i < to; ++i) sum += (a[i] - b[i]) * (a[i] - b[i]);
  return std::sqrt(sum / static_cast<double>(to - from));
}

TEST(Audio, ResamplingKeepsAToneInBandAndRemovesOneAboveIt) {
  for (const std::uint32_t from : {8000U, 22050U, 24000U, 44100U, 48000U, 44056U}) {
    SCOPED_TRACE(from);
    const std::size_t n = from;  // one second
    std::vector<float> tone(n), high(n), dc(n, 0.5F);
    for (std::size_t i = 0; i < n; ++i) {
      const double t = static_cast<double>(i) / from;
      tone[i] = static_cast<float>(0.5 * std::sin(2 * std::numbers::pi * 1000.0 * t));
      // Above 8 kHz, below the source's Nyquist (when it has room).
      high[i] = static_cast<float>(0.5 * std::sin(2 * std::numbers::pi * 0.47 * from * t));
    }
    auto out = Resample(tone, from, 16000);
    ASSERT_TRUE(out) << out.error();
    EXPECT_EQ(out->size(), (n * 16000 + from - 1) / from);
    std::vector<double> want(out->size());
    for (std::size_t i = 0; i < want.size(); ++i)
      want[i] = 0.5 * std::sin(2 * std::numbers::pi * 1000.0 * static_cast<double>(i) / 16000);
    // Away from the edges (the filter's reach), the tone is exact to F32.
    const std::size_t edge = 400;
    EXPECT_LT(Rms(*out, edge, out->size() - edge, want), 2e-6);
    auto flat = Resample(dc, from, 16000);
    ASSERT_TRUE(flat);
    for (std::size_t i = edge; i < flat->size() - edge; ++i) ASSERT_NEAR((*flat)[i], 0.5F, 1e-6F);
    if (0.47 * from > 8500) {
      auto gone = Resample(high, from, 16000);
      ASSERT_TRUE(gone);
      const std::vector<double> zero(gone->size(), 0.0);
      EXPECT_LT(Rms(*gone, edge, gone->size() - edge, zero), 1e-5);
    }
  }
  std::vector<float> same{0.1F, -0.2F};
  auto copy = Resample(same, 16000, 16000);
  ASSERT_TRUE(copy);
  EXPECT_EQ(*copy, same);
  EXPECT_FALSE(Resample(same, 0, 16000));
}

TEST(Audio, WindowsSplitLongAudioAndFramesFollowTheExtractor) {
  const MelSpec spec;
  EXPECT_EQ(MelFrames(480000, spec), 2999U);
  EXPECT_EQ(MelFrames(60800, spec), 379U);  // (60800 + 160 - 321) / 160 + 1
  EXPECT_EQ(MelFrames(160, spec), 0U);
  EXPECT_EQ(MelFrames(161, spec), 1U);
  auto one = AudioWindows(480000, spec);
  ASSERT_EQ(one.size(), 1U);
  auto three = AudioWindows(1000001, spec);
  ASSERT_EQ(three.size(), 3U);
  EXPECT_EQ(three[1].start, 480000U);
  EXPECT_EQ(three[2].end, 1000001U);
  std::vector<float> silence(16000, 0.0F);
  auto features = LogMelFeatures(silence, spec);
  ASSERT_TRUE(features) << features.error();
  ASSERT_EQ(features->size(), MelFrames(16000, spec) * 128);
  for (const float f : *features) ASSERT_FLOAT_EQ(f, static_cast<float>(std::log(1e-3)));
  MelSpec bad = spec;
  bad.fft = 300;
  EXPECT_FALSE(LogMelFeatures(silence, bad));
}

}  // namespace
}  // namespace llmp::chat
