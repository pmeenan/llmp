// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Voice cloning's seam (runtime/voice.h, C7). With no speaker encoder bound
// a reference is refused (400, unsupported), never stood in for; with
// encoders bound the cache keys a voice by everything it depends on, clears
// on a new binding and does not insert a computation that raced one. The
// encoders here are recording doubles that test the cache's mechanics only:
// their values are counters, not speaker embeddings or codec codes, and no
// route or model uses them.

#include "runtime/voice.h"

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <expected>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "expected_error.h"
#include "runtime/api.h"

namespace llmp::runtime {
namespace {

using test_support::Failed;

class RecordingSpeaker final : public SpeakerEncoder {
 public:
  RecordingSpeaker(std::uint32_t rate, std::uint32_t dim, std::string identity = "speaker/1")
      : rate_(rate), dim_(dim), identity_(std::move(identity)) {}
  std::string identity() const override { return identity_; }
  std::uint32_t sample_rate() const override { return rate_; }
  std::uint32_t embedding_dim() const override { return dim_; }
  std::expected<std::vector<float>, std::string> Embed(std::span<const float> pcm) override {
    ++calls;
    last_samples = pcm.size();
    if (during) during();
    return std::vector<float>(returned_dim != 0 ? returned_dim : dim_, static_cast<float>(calls));
  }
  std::atomic<int> calls{0};
  std::size_t last_samples = 0;
  std::uint32_t returned_dim = 0;  // nonzero: break the width contract
  std::function<void()> during;

 private:
  std::uint32_t rate_, dim_;
  std::string identity_;
};

class RecordingCodec final : public ReferenceCodecEncoder {
 public:
  RecordingCodec(std::uint32_t rate, std::uint32_t frames) : rate_(rate), frames_(frames) {}
  std::string identity() const override { return "codec/1"; }
  std::uint32_t sample_rate() const override { return rate_; }
  std::expected<std::vector<std::int32_t>, std::string> Encode(
      std::span<const float> pcm) override {
    ++calls;
    last_samples = pcm.size();
    return std::vector<std::int32_t>(frames_ * codebooks() + extra, calls);
  }
  int calls = 0;
  std::size_t last_samples = 0;
  std::uint32_t extra = 0;  // nonzero: return a partial frame

 private:
  std::uint32_t rate_, frames_;
};

std::vector<float> Tone(std::size_t n, float scale = 0.25f) {
  std::vector<float> pcm(n);
  for (std::size_t i = 0; i < n; ++i) pcm[i] = scale * static_cast<float>(i % 7) / 7.0f;
  return pcm;
}

TEST(Voice, UnboundCacheRefusesCloningAsUnsupported) {
  VoiceCache cache;
  EXPECT_FALSE(cache.CanClone());
  const auto pcm = Tone(2400);
  const auto voice = cache.Resolve({.pcm = pcm, .sample_rate = 24000, .text = {}});
  ASSERT_FALSE(voice.has_value());
  EXPECT_EQ(voice.error().kind, VoiceError::Kind::kUnsupported);
  const api::Error error = VoiceFailure(voice.error());
  EXPECT_EQ(error.status, 400);
  EXPECT_EQ(error.code, "unsupported_parameter");
  EXPECT_EQ(error.param, "reference_audio");
  EXPECT_EQ(cache.size(), 0U);
}

TEST(Voice, TranscriptWithoutACodecIsRefused) {
  VoiceCache cache;
  auto speaker = std::make_shared<RecordingSpeaker>(24000, 8);
  cache.SetEncoders(speaker);
  EXPECT_TRUE(cache.CanClone(false));
  EXPECT_FALSE(cache.CanClone(true));
  const auto pcm = Tone(2400);
  const auto voice = cache.Resolve({.pcm = pcm, .sample_rate = 24000, .text = "hello"});
  EXPECT_EQ(Failed(voice, &VoiceError::param), "reference_text");
  EXPECT_EQ(speaker->calls.load(), 0);
}

TEST(Voice, RouteRefusesCloningWithoutABoundEncoder) {
  api::AudioSpeechRequest request;
  request.model = "tts";
  request.input = "hi";
  EXPECT_FALSE(RefuseCloning(request, "tts", nullptr).has_value());

  request.reference_audio = std::vector<std::uint8_t>(16);
  const auto unbound = RefuseCloning(request, "tts", nullptr);
  ASSERT_TRUE(unbound.has_value());
  EXPECT_EQ(unbound->status, 400);
  EXPECT_EQ(unbound->code, "unsupported_parameter");
  EXPECT_EQ(unbound->param, "reference_audio");
  EXPECT_NE(unbound->message.find("'tts'"), std::string::npos);

  VoiceCache cache;
  EXPECT_TRUE(RefuseCloning(request, "tts", &cache).has_value());
  cache.SetEncoders(std::make_shared<RecordingSpeaker>(24000, 8));
  EXPECT_FALSE(RefuseCloning(request, "tts", &cache).has_value());
  request.reference_text = "words";
  const auto no_codec = RefuseCloning(request, "tts", &cache);
  ASSERT_TRUE(no_codec.has_value());
  EXPECT_EQ(no_codec->param, "reference_text");
  cache.SetEncoders(std::make_shared<RecordingSpeaker>(24000, 8),
                    std::make_shared<RecordingCodec>(24000, 3));
  EXPECT_FALSE(RefuseCloning(request, "tts", &cache).has_value());
}

TEST(Voice, ComputesOnceAndKeysByEverythingTheVoiceDependsOn) {
  VoiceCache cache;
  auto speaker = std::make_shared<RecordingSpeaker>(24000, 8);
  cache.SetEncoders(speaker);
  const auto pcm = Tone(2400);
  const auto first = cache.Resolve({.pcm = pcm, .sample_rate = 24000, .text = {}});
  ASSERT_TRUE(first.has_value()) << first.error().message;
  EXPECT_EQ((*first)->embedding.size(), 8U);
  EXPECT_TRUE((*first)->codes.empty());
  const auto again = cache.Resolve({.pcm = pcm, .sample_rate = 24000, .text = {}});
  ASSERT_TRUE(again.has_value());
  EXPECT_EQ(again->get(), first->get());
  EXPECT_EQ(speaker->calls.load(), 1);
  EXPECT_EQ(cache.size(), 1U);
  EXPECT_GT(cache.bytes(), 0U);

  // The same samples at another rate are another voice (resampled first).
  const auto other_rate = cache.Resolve({.pcm = pcm, .sample_rate = 16000, .text = {}});
  ASSERT_TRUE(other_rate.has_value());
  EXPECT_EQ(speaker->calls.load(), 2);
  EXPECT_EQ(speaker->last_samples, 3600U);  // 2,400 samples at 16 kHz, read at 24 kHz
  // Other samples are another voice.
  const auto louder = Tone(2400, 0.5f);
  ASSERT_TRUE(cache.Resolve({.pcm = louder, .sample_rate = 24000, .text = {}}).has_value());
  EXPECT_EQ(speaker->calls.load(), 3);
  EXPECT_EQ(cache.size(), 3U);
}

TEST(Voice, NewEncodersClearTheCacheAndTheirDimensionsKeyTheVoice) {
  VoiceCache cache;
  cache.SetEncoders(std::make_shared<RecordingSpeaker>(24000, 8));
  const auto pcm = Tone(2400);
  ASSERT_TRUE(cache.Resolve({.pcm = pcm, .sample_rate = 24000, .text = {}}).has_value());
  ASSERT_EQ(cache.size(), 1U);

  auto wider = std::make_shared<RecordingSpeaker>(16000, 16);
  cache.SetEncoders(wider);
  EXPECT_EQ(cache.size(), 0U);
  EXPECT_EQ(cache.bytes(), 0U);
  const auto voice = cache.Resolve({.pcm = pcm, .sample_rate = 24000, .text = {}});
  ASSERT_TRUE(voice.has_value());
  EXPECT_EQ(wider->calls.load(), 1);
  EXPECT_EQ((*voice)->embedding.size(), 16U);
  EXPECT_EQ(wider->last_samples, 1600U);
}

TEST(Voice, ReferenceCodesDefaultToSixteenCodebooksAndTheTranscriptKeysThem) {
  VoiceCache cache;
  auto speaker = std::make_shared<RecordingSpeaker>(16000, 8);
  auto codec = std::make_shared<RecordingCodec>(24000, 5);
  cache.SetEncoders(speaker, codec);
  const auto pcm = Tone(2400);
  const auto voice = cache.Resolve({.pcm = pcm, .sample_rate = 24000, .text = "one"});
  ASSERT_TRUE(voice.has_value()) << voice.error().message;
  EXPECT_EQ((*voice)->codebooks, kDefaultReferenceCodebooks);
  EXPECT_EQ((*voice)->codebooks, 16U);
  EXPECT_EQ((*voice)->frames, 5U);
  EXPECT_EQ((*voice)->codes.size(), 80U);
  EXPECT_EQ((*voice)->text, "one");
  EXPECT_EQ(speaker->last_samples, 1600U);  // each encoder reads its own rate
  EXPECT_EQ(codec->last_samples, 2400U);

  ASSERT_TRUE(cache.Resolve({.pcm = pcm, .sample_rate = 24000, .text = "two"}).has_value());
  EXPECT_EQ(codec->calls, 2);
  ASSERT_TRUE(cache.Resolve({.pcm = pcm, .sample_rate = 24000, .text = "one"}).has_value());
  EXPECT_EQ(codec->calls, 2);
}

TEST(Voice, CloningNeedsAreTheBindingsData) {
  const auto pcm = Tone(2400);
  // Qwen3-TTS's defaults: a speaker embedding; the codec only with a
  // transcript (in-context cloning), so an x-vector voice computes no codes.
  EXPECT_TRUE(CloningNeeds{}.speaker);
  EXPECT_FALSE(CloningNeeds{}.codec);
  EXPECT_FALSE(CloningNeeds{}.transcript);
  {
    VoiceCache cache;
    auto codec = std::make_shared<RecordingCodec>(24000, 4);
    cache.SetEncoders(std::make_shared<RecordingSpeaker>(24000, 8), codec);
    const auto voice = cache.Resolve({.pcm = pcm, .sample_rate = 24000, .text = {}});
    ASSERT_TRUE(voice.has_value()) << voice.error().message;
    EXPECT_EQ((*voice)->embedding.size(), 8U);
    EXPECT_TRUE((*voice)->codes.empty());
    EXPECT_EQ(codec->calls, 0);
  }
  // Breeze-TTS-2's shape: the reference's codes and its exact transcript,
  // no speaker encoder.
  const CloningNeeds codes_and_text{.speaker = false, .codec = true, .transcript = true};
  {
    VoiceCache cache;
    auto codec = std::make_shared<RecordingCodec>(24000, 3);
    cache.SetEncoders(nullptr, codec, codes_and_text);
    EXPECT_FALSE(cache.CanClone(false));
    EXPECT_TRUE(cache.CanClone(true));
    const auto untranscribed = cache.Resolve({.pcm = pcm, .sample_rate = 24000, .text = {}});
    ASSERT_FALSE(untranscribed.has_value());
    EXPECT_EQ(untranscribed.error().kind, VoiceError::Kind::kMissing);
    EXPECT_EQ(untranscribed.error().param, "reference_text");
    EXPECT_EQ(VoiceFailure(untranscribed.error()).status, 400);
    const auto voice = cache.Resolve({.pcm = pcm, .sample_rate = 24000, .text = "exact words"});
    ASSERT_TRUE(voice.has_value()) << voice.error().message;
    EXPECT_TRUE((*voice)->embedding.empty());
    EXPECT_EQ((*voice)->frames, 3U);
    EXPECT_EQ((*voice)->codebooks, 16U);
    EXPECT_EQ(codec->calls, 1);
  }
  {
    // The same needs without their codec bound: unsupported, not missing.
    VoiceCache cache;
    cache.SetEncoders(std::make_shared<RecordingSpeaker>(24000, 8), nullptr,
                      CloningNeeds{.speaker = true, .codec = true, .transcript = false});
    const auto refused = cache.Refusal(false);
    ASSERT_TRUE(refused.has_value());
    EXPECT_EQ(refused->kind, VoiceError::Kind::kUnsupported);
    EXPECT_EQ(refused->param, "reference_audio");
  }
}

TEST(Voice, AnEncoderBreakingItsContractFailsTheRequest) {
  VoiceCache cache;
  auto speaker = std::make_shared<RecordingSpeaker>(24000, 8);
  speaker->returned_dim = 7;
  cache.SetEncoders(speaker);
  const auto pcm = Tone(2400);
  const auto narrow = cache.Resolve({.pcm = pcm, .sample_rate = 24000, .text = {}});
  EXPECT_EQ(Failed(narrow, &VoiceError::kind), VoiceError::Kind::kFailed);
  ASSERT_FALSE(narrow.has_value());
  EXPECT_EQ(VoiceFailure(narrow.error()).status, 500);
  EXPECT_EQ(cache.size(), 0U);

  auto codec = std::make_shared<RecordingCodec>(24000, 2);
  codec->extra = 3;
  cache.SetEncoders(std::make_shared<RecordingSpeaker>(24000, 8), codec);
  // The default needs run the codec only for a transcript.
  EXPECT_EQ(Failed(cache.Resolve({.pcm = pcm, .sample_rate = 24000, .text = "a transcript"}),
                   &VoiceError::kind),
            VoiceError::Kind::kFailed);
  EXPECT_EQ(cache.size(), 0U);
}

TEST(Voice, AnUnusableReferenceIsInvalid) {
  VoiceCache cache;
  cache.SetEncoders(std::make_shared<RecordingSpeaker>(24000, 8));
  const std::vector<float> none;
  EXPECT_EQ(
      Failed(cache.Resolve({.pcm = none, .sample_rate = 24000, .text = {}}), &VoiceError::kind),
      VoiceError::Kind::kInvalid);
  auto pcm = Tone(64);
  EXPECT_EQ(Failed(cache.Resolve({.pcm = pcm, .sample_rate = 10, .text = {}}), &VoiceError::kind),
            VoiceError::Kind::kInvalid);
  pcm[3] = std::numeric_limits<float>::quiet_NaN();
  const auto nan = cache.Resolve({.pcm = pcm, .sample_rate = 24000, .text = {}});
  ASSERT_FALSE(nan.has_value());
  EXPECT_EQ(nan.error().kind, VoiceError::Kind::kInvalid);
  EXPECT_EQ(VoiceFailure(nan.error()).code, "invalid_media");
}

TEST(Voice, AComputationThatRacedNewEncodersIsNotCached) {
  VoiceCache cache;
  auto speaker = std::make_shared<RecordingSpeaker>(24000, 8);
  speaker->during = [&cache] { cache.SetEncoders(std::make_shared<RecordingSpeaker>(24000, 8)); };
  cache.SetEncoders(speaker);
  const auto pcm = Tone(2400);
  const auto voice = cache.Resolve({.pcm = pcm, .sample_rate = 24000, .text = {}});
  ASSERT_TRUE(voice.has_value());  // the request it was computed for gets it
  EXPECT_EQ(cache.size(), 0U);     // the new encoders' cache does not
}

TEST(Voice, TrimDropsTheLeastRecentlyUsedFirst) {
  VoiceCache cache;
  auto speaker = std::make_shared<RecordingSpeaker>(24000, 8);
  cache.SetEncoders(speaker);
  const auto a = Tone(2400, 0.1f), b = Tone(2400, 0.2f), c = Tone(2400, 0.3f);
  for (const auto* pcm : {&a, &b, &c})
    ASSERT_TRUE(cache.Resolve({.pcm = *pcm, .sample_rate = 24000, .text = {}}).has_value());
  ASSERT_TRUE(cache.Resolve({.pcm = a, .sample_rate = 24000, .text = {}}).has_value());  // a used
  ASSERT_EQ(speaker->calls.load(), 3);
  const std::uint64_t each = cache.bytes() / 3;
  EXPECT_EQ(cache.Trim(2 * each), each);
  EXPECT_EQ(cache.size(), 2U);
  // b (least recently used) went; a and c stay.
  ASSERT_TRUE(cache.Resolve({.pcm = a, .sample_rate = 24000, .text = {}}).has_value());
  ASSERT_TRUE(cache.Resolve({.pcm = c, .sample_rate = 24000, .text = {}}).has_value());
  EXPECT_EQ(speaker->calls.load(), 3);
  ASSERT_TRUE(cache.Resolve({.pcm = b, .sample_rate = 24000, .text = {}}).has_value());
  EXPECT_EQ(speaker->calls.load(), 4);
  const std::uint64_t held = cache.bytes();
  EXPECT_EQ(cache.Trim(0), held);
  EXPECT_EQ(cache.size(), 0U);
}

}  // namespace
}  // namespace llmp::runtime
