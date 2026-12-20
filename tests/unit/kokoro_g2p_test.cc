// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "chat/kokoro_g2p.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace llmp::chat {
namespace {

constexpr std::string_view kSampleConfig = R"({
  "n_token": 178,
  "plbert": {"max_position_embeddings": 512},
  "vocab": {
    " ": 16, ".": 4, ",": 3, "!": 5, "?": 6,
    "A": 24, "I": 25, "O": 31, "Q": 33, "W": 39, "Y": 41,
    "a": 43, "b": 44, "d": 46, "e": 47, "f": 48, "h": 50, "i": 51,
    "j": 52, "k": 53, "l": 54, "m": 55, "n": 56, "o": 57, "p": 58,
    "s": 61, "t": 62, "u": 63, "v": 64, "w": 65, "z": 68,
    "ɑ": 69, "æ": 72, "ɔ": 76, "ð": 81, "ʤ": 82, "ə": 83, "ɚ": 85,
    "ɛ": 86, "ɜ": 87, "ɡ": 92, "ɪ": 102, "ŋ": 112, "θ": 119,
    "ɹ": 123, "ɾ": 125, "ʃ": 131, "ʧ": 133, "ʊ": 135, "ʌ": 138,
    "ʒ": 147, "ˈ": 156, "ˌ": 157, "ᵻ": 177
  }
})";

TEST(KokoroG2pTest, ReadsVocabAndChunksPhonemes) {
  auto vocab = ReadKokoroVocab(kSampleConfig);
  ASSERT_TRUE(vocab.has_value()) << vocab.error();
  EXPECT_EQ(vocab->n_token, 178U);
  EXPECT_EQ(vocab->max_position_embeddings, 512U);

  const std::string ipa = KokoroEnglishG2p("Hello world! The quick brown fox jumps over 42 dogs.");
  EXPECT_FALSE(ipa.empty());
  EXPECT_NE(ipa.find("həlˈO"), std::string::npos);
  EXPECT_NE(ipa.find("wˈɜɹld"), std::string::npos);

  auto chunks = KokoroChunkPhonemes(ipa, *vocab, 30);
  ASSERT_TRUE(chunks.has_value()) << chunks.error();
  EXPECT_GE(chunks->size(), 2U);
  for (const auto& c : *chunks) {
    EXPECT_LE(c.phoneme_count, 30U);
    ASSERT_EQ(c.input_ids.size(), c.phoneme_count + 2);
    EXPECT_EQ(c.input_ids.front(), 0);
    EXPECT_EQ(c.input_ids.back(), 0);
  }
}

TEST(KokoroG2pTest, DialectSelectionAndHonestLanguageRefusal) {
  auto us = KokoroSelectEnglishDialect("en-us", "af_heart");
  ASSERT_TRUE(us.has_value());
  EXPECT_FALSE(*us);

  auto gb = KokoroSelectEnglishDialect("auto", "bm_george");
  ASSERT_TRUE(gb.has_value());
  EXPECT_TRUE(*gb);

  auto fr = KokoroSelectEnglishDialect("fr", "af_heart");
  EXPECT_FALSE(fr.has_value());

  auto ja_voice = KokoroSelectEnglishDialect("auto", "jf_alpha");
  EXPECT_FALSE(ja_voice.has_value());
}

TEST(KokoroG2pTest, LargeNumbersAndSortedLexiconLookup) {
  // 7+ digit numbers must convert to English words instead of recursing infinitely.
  const std::string million = KokoroEnglishG2p("1000000");
  EXPECT_FALSE(million.empty());
  const std::string billion = KokoroEnglishG2p("1234567890");
  EXPECT_FALSE(billion.empty());
  const std::string phone = KokoroEnglishG2p("Call 5551234567 today.");
  EXPECT_FALSE(phone.empty());

  // "television" must be found in the sorted lexicon (previously after "tell").
  EXPECT_EQ(KokoroEnglishG2p("television"), "tˈɛləvˌɪʒən");
  EXPECT_EQ(KokoroEnglishG2p("tell"), "tˈɛl");

  // Broad vocabulary coverage from the full misaki US & GB IPA dictionaries
  // (words absent from the old ~520-word table).
  EXPECT_EQ(KokoroEnglishG2p("serendipity"), "sˌɛɹəndˈɪpəɾi");
  EXPECT_EQ(KokoroEnglishG2p("algorithm"), "ˈælɡəɹˌɪðəm");
  EXPECT_EQ(KokoroEnglishG2p("quantum"), "kwˈɑntəm");
  EXPECT_EQ(KokoroEnglishG2p("schedule", /*british=*/false), "skˈɛʤˌul");
  EXPECT_EQ(KokoroEnglishG2p("schedule", /*british=*/true), "ʃˈɛdjuːl");
  EXPECT_EQ(KokoroEnglishG2p("world", /*british=*/true), "wˈɜːld");
  EXPECT_EQ(KokoroEnglishG2p("aluminium", /*british=*/true), "ˌaljʊmˈɪnɪəm");
}

std::string MakeStoredZip(const std::vector<std::pair<std::string, std::string>>& files) {
  std::string out;
  std::vector<std::uint32_t> offsets;
  const auto push16 = [](std::string& s, std::uint16_t v) {
    s.push_back(static_cast<char>(v & 0xFFU));
    s.push_back(static_cast<char>((v >> 8U) & 0xFFU));
  };
  const auto push32 = [](std::string& s, std::uint32_t v) {
    s.push_back(static_cast<char>(v & 0xFFU));
    s.push_back(static_cast<char>((v >> 8U) & 0xFFU));
    s.push_back(static_cast<char>((v >> 16U) & 0xFFU));
    s.push_back(static_cast<char>((v >> 24U) & 0xFFU));
  };
  for (const auto& [name, data] : files) {
    offsets.push_back(static_cast<std::uint32_t>(out.size()));
    out.append("PK\x03\x04", 4);
    push16(out, 20);
    push16(out, 0);
    push16(out, 0);
    push16(out, 0);
    push16(out, 0);
    push32(out, 0);
    push32(out, static_cast<std::uint32_t>(data.size()));
    push32(out, static_cast<std::uint32_t>(data.size()));
    push16(out, static_cast<std::uint16_t>(name.size()));
    push16(out, 0);
    out.append(name);
    out.append(data);
  }
  const auto cd_off = static_cast<std::uint32_t>(out.size());
  for (std::size_t i = 0; i < files.size(); ++i) {
    const auto& [name, data] = files[i];
    out.append("PK\x01\x02", 4);
    push16(out, 20);
    push16(out, 20);
    push16(out, 0);
    push16(out, 0);
    push16(out, 0);
    push16(out, 0);
    push32(out, 0);
    push32(out, static_cast<std::uint32_t>(data.size()));
    push32(out, static_cast<std::uint32_t>(data.size()));
    push16(out, static_cast<std::uint16_t>(name.size()));
    push16(out, 0);
    push16(out, 0);
    push16(out, 0);
    push16(out, 0);
    push32(out, 0);
    push32(out, offsets[i]);
    out.append(name);
  }
  const auto cd_size = static_cast<std::uint32_t>(out.size()) - cd_off;
  out.append("PK\x05\x06", 4);
  push16(out, 0);
  push16(out, 0);
  push16(out, static_cast<std::uint16_t>(files.size()));
  push16(out, static_cast<std::uint16_t>(files.size()));
  push32(out, cd_size);
  push32(out, cd_off);
  push16(out, 0);
  return out;
}

std::string MakeVoicePickle(std::string_view storage_cls, std::uint32_t storage_len,
                            std::uint8_t storage_offset, std::uint16_t d0, std::uint8_t d1,
                            std::uint16_t d2) {
  std::string p;
  p.push_back(static_cast<char>(0x80));
  p.push_back(2);
  p.append("ctorch._utils\n_rebuild_tensor_v2\n");
  p.append("((");
  p.append("ctorch\n");
  p.append(storage_cls);
  p.push_back('\n');
  p.push_back('J');
  p.push_back(static_cast<char>(storage_len & 0xFFU));
  p.push_back(static_cast<char>((storage_len >> 8U) & 0xFFU));
  p.push_back(static_cast<char>((storage_len >> 16U) & 0xFFU));
  p.push_back(static_cast<char>((storage_len >> 24U) & 0xFFU));
  p.append("tQ");
  p.push_back('K');
  p.push_back(static_cast<char>(storage_offset));
  p.push_back('M');
  p.push_back(static_cast<char>(d0 & 0xFFU));
  p.push_back(static_cast<char>((d0 >> 8U) & 0xFFU));
  p.push_back('K');
  p.push_back(static_cast<char>(d1));
  p.push_back('M');
  p.push_back(static_cast<char>(d2 & 0xFFU));
  p.push_back(static_cast<char>((d2 >> 8U) & 0xFFU));
  p.push_back(static_cast<char>(0x87));
  p.push_back('M');
  p.push_back(static_cast<char>(256 & 0xFFU));
  p.push_back(static_cast<char>((256 >> 8U) & 0xFFU));
  p.push_back('M');
  p.push_back(static_cast<char>(256 & 0xFFU));
  p.push_back(static_cast<char>((256 >> 8U) & 0xFFU));
  p.push_back('K');
  p.push_back(1);
  p.push_back(static_cast<char>(0x87));
  p.push_back('.');
  return p;
}

TEST(KokoroG2pTest, RejectsMalformedVoicePtFailClosed) {
  EXPECT_FALSE(KokoroParseVoicePt("").has_value());
  EXPECT_FALSE(KokoroParseVoicePt("not a zip archive at all").has_value());

  constexpr std::size_t kFloats = std::size_t{kKokoroVoiceRows} * kKokoroStyleDim;
  std::string payload(kFloats * sizeof(float), '\0');
  const std::string good_pkl =
      MakeVoicePickle("FloatStorage", static_cast<std::uint32_t>(kFloats), 0, 510, 1, 256);

  // Valid synthetic voice .pt parses cleanly.
  const std::string good_zip =
      MakeStoredZip({{"v/byteorder", "little"}, {"v/data.pkl", good_pkl}, {"v/data/0", payload}});
  auto parsed = KokoroParseVoicePt(good_zip);
  ASSERT_TRUE(parsed.has_value()) << parsed.error();
  EXPECT_EQ(parsed->size(), kFloats);

  // Rejects non-little-endian byteorder.
  EXPECT_FALSE(
      KokoroParseVoicePt(
          MakeStoredZip({{"v/byteorder", "big"}, {"v/data.pkl", good_pkl}, {"v/data/0", payload}}))
          .has_value());

  // Rejects missing data.pkl.
  EXPECT_FALSE(KokoroParseVoicePt(MakeStoredZip({{"v/byteorder", "little"}, {"v/data/0", payload}}))
                   .has_value());

  // Rejects wrong dtype (HalfStorage).
  const std::string bad_dtype =
      MakeVoicePickle("HalfStorage", static_cast<std::uint32_t>(kFloats), 0, 510, 1, 256);
  EXPECT_FALSE(KokoroParseVoicePt(MakeStoredZip({{"v/byteorder", "little"},
                                                 {"v/data.pkl", bad_dtype},
                                                 {"v/data/0", payload}}))
                   .has_value());

  // Rejects non-zero storage_offset.
  const std::string bad_off =
      MakeVoicePickle("FloatStorage", static_cast<std::uint32_t>(kFloats), 1, 510, 1, 256);
  EXPECT_FALSE(KokoroParseVoicePt(
                   MakeStoredZip(
                       {{"v/byteorder", "little"}, {"v/data.pkl", bad_off}, {"v/data/0", payload}}))
                   .has_value());

  // Rejects wrong shape.
  const std::string bad_shape =
      MakeVoicePickle("FloatStorage", static_cast<std::uint32_t>(kFloats), 0, 509, 1, 256);
  EXPECT_FALSE(KokoroParseVoicePt(MakeStoredZip({{"v/byteorder", "little"},
                                                 {"v/data.pkl", bad_shape},
                                                 {"v/data/0", payload}}))
                   .has_value());

  // Rejects non-finite float values.
  std::string nan_payload = payload;
  const float nan_v = std::numeric_limits<float>::quiet_NaN();
  std::memcpy(nan_payload.data(), &nan_v, sizeof(float));
  EXPECT_FALSE(KokoroParseVoicePt(MakeStoredZip({{"v/byteorder", "little"},
                                                 {"v/data.pkl", good_pkl},
                                                 {"v/data/0", nan_payload}}))
                   .has_value());
}

TEST(KokoroG2pTest, SineGenAndForwardStftShapesAndFiniteness) {
  EXPECT_TRUE(KokoroForwardStft({}).empty());
  std::vector<float> tiny(4, 0.1F);
  EXPECT_TRUE(KokoroForwardStft(tiny, 20, 0).empty());
  EXPECT_TRUE(KokoroForwardStft(tiny, 0, 5).empty());

  std::vector<float> f0(8, 220.0F);
  f0[0] = 0.0F;
  f0[1] = 0.0F;
  const auto sines = KokoroSineGen(f0, 42, /*zero_noise=*/true);
  ASSERT_EQ(sines.size(), 8U * kKokoroUpsampleScale * kKokoroHarmonics);
  for (float v : sines) EXPECT_TRUE(std::isfinite(v));

  const std::array<float, kKokoroHarmonics> w{0.5F, -0.3F, 0.2F,  0.1F,  -0.4F,
                                              0.6F, -0.1F, 0.25F, -0.15F};
  constexpr float kBias = 0.07F;
  const auto fused = KokoroSineSource(f0, 42, /*zero_noise=*/true, w, kBias);
  const std::size_t wav_len = f0.size() * kKokoroUpsampleScale;
  ASSERT_EQ(fused.size(), wav_len);
  for (std::size_t t = 0; t < wav_len; ++t) {
    float acc = kBias;
    for (std::size_t h = 0; h < kKokoroHarmonics; ++h) acc += w[h] * sines[(h * wav_len) + t];
    EXPECT_NEAR(fused[t], std::tanh(acc), 1e-5F);
  }

  std::vector<float> wav(8 * kKokoroUpsampleScale, 0.0F);
  for (std::size_t i = 0; i < wav.size(); ++i) wav[i] = std::sin(0.05F * static_cast<float>(i));
  const auto stft = KokoroForwardStft(wav);
  const std::size_t frames = (wav.size() / kKokoroStftHop) + 1;
  ASSERT_EQ(stft.size(), frames * 22U);
  for (float v : stft) EXPECT_TRUE(std::isfinite(v));
}

}  // namespace
}  // namespace llmp::chat
