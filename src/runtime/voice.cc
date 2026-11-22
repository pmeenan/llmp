// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/voice.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <format>
#include <utility>

#include "chat/audio.h"

namespace llmp::runtime {
namespace {

// The key's layout version: a change to what it covers changes this.
constexpr std::string_view kVoiceKeyVersion = "llmp.voice-key/1";

void Put(base::Sha256& hash, std::uint64_t value) {
  std::array<std::byte, 8> bytes{};
  for (std::size_t i = 0; i < bytes.size(); ++i)
    bytes[i] = static_cast<std::byte>((value >> (8 * i)) & 0xffU);
  hash.Update(bytes);
}
void Put(base::Sha256& hash, std::string_view text) {
  Put(hash, text.size());
  hash.Update(text);
}

VoiceError Unsupported(std::string message, std::string param = "reference_audio") {
  return {.kind = VoiceError::Kind::kUnsupported,
          .message = std::move(message),
          .param = std::move(param)};
}
VoiceError Invalid(std::string message) {
  return {.kind = VoiceError::Kind::kInvalid, .message = std::move(message)};
}
VoiceError Failed(std::string message) {
  return {.kind = VoiceError::Kind::kFailed, .message = std::move(message)};
}

bool AllFinite(std::span<const float> values) {
  return std::ranges::all_of(values, [](float v) { return std::isfinite(v); });
}

std::expected<std::vector<float>, VoiceError> At(const VoiceReference& reference,
                                                 std::uint32_t rate) {
  auto resampled = chat::Resample(reference.pcm, reference.sample_rate, rate);
  if (!resampled)
    return std::unexpected(Invalid(std::format("reference audio: {}", resampled.error())));
  if (resampled->empty())
    return std::unexpected(Invalid("the reference audio is too short to resample"));
  return std::move(*resampled);
}

VoiceError Missing(std::string message) {
  return {
      .kind = VoiceError::Kind::kMissing, .message = std::move(message), .param = "reference_text"};
}

std::optional<VoiceError> RefusalOf(bool speaker, bool codec, const CloningNeeds& needs,
                                    bool with_text) {
  if (!speaker && !codec)
    return Unsupported(
        "voice cloning from reference_audio needs the model's own voice encoders, and this model "
        "binds none");
  if (needs.speaker && !speaker)
    return Unsupported(
        "voice cloning from reference_audio needs a speaker encoder, and this model binds none");
  if (needs.codec && !codec)
    return Unsupported(
        "voice cloning from reference_audio needs a reference codec encoder, and this model "
        "binds none");
  if (with_text && !codec)
    return Unsupported(
        "in-context voice cloning from reference_text needs a reference codec encoder, and this "
        "model binds none",
        "reference_text");
  if (needs.transcript && !with_text)
    return Missing(
        "this model clones a voice from reference_audio with its exact transcript, "
        "reference_text");
  return std::nullopt;
}

}  // namespace

api::Error VoiceFailure(const VoiceError& error) {
  const bool server = error.kind == VoiceError::Kind::kFailed;
  const auto code = [&]() -> std::string {
    switch (error.kind) {
      case VoiceError::Kind::kUnsupported:
        return "unsupported_parameter";
      case VoiceError::Kind::kMissing:
        return "invalid_request";
      case VoiceError::Kind::kInvalid:
        return "invalid_media";
      case VoiceError::Kind::kFailed:
        return {};
    }
    return {};
  }();
  return api::Error{.status = server ? 500 : 400,
                    .type = server ? "server_error" : "invalid_request_error",
                    .message = error.message,
                    .param = server ? std::string{} : error.param,
                    .code = code};
}

void VoiceCache::SetEncoders(std::shared_ptr<SpeakerEncoder> speaker,
                             std::shared_ptr<ReferenceCodecEncoder> codec, CloningNeeds needs) {
  const std::scoped_lock lock(mutex_);
  speaker_ = std::move(speaker);
  codec_ = std::move(codec);
  needs_ = needs;
  ++generation_;
  entries_.clear();
  recency_.clear();
  bytes_ = 0;
}

bool VoiceCache::CanClone(bool with_text) const { return !Refusal(with_text).has_value(); }

std::optional<VoiceError> VoiceCache::Refusal(bool with_text) const {
  const std::scoped_lock lock(mutex_);
  return RefusalOf(speaker_ != nullptr, codec_ != nullptr, needs_, with_text);
}

std::expected<std::shared_ptr<const ClonedVoice>, VoiceError> VoiceCache::Resolve(
    const VoiceReference& reference) {
  std::shared_ptr<SpeakerEncoder> speaker;
  std::shared_ptr<ReferenceCodecEncoder> codec;
  CloningNeeds needs;
  std::uint64_t generation = 0;
  {
    const std::scoped_lock lock(mutex_);
    speaker = speaker_;
    codec = codec_;
    needs = needs_;
    generation = generation_;
  }
  const bool with_text = !reference.text.empty();
  if (auto refused = RefusalOf(speaker != nullptr, codec != nullptr, needs, with_text))
    return std::unexpected(std::move(*refused));
  if (reference.pcm.empty()) return std::unexpected(Invalid("the reference audio has no samples"));
  if (reference.sample_rate < chat::kLeastAudioRate || reference.sample_rate > chat::kMostAudioRate)
    return std::unexpected(
        Invalid(std::format("the reference audio's rate {} Hz is outside {}..{}",
                            reference.sample_rate, chat::kLeastAudioRate, chat::kMostAudioRate)));
  if (!AllFinite(reference.pcm))
    return std::unexpected(Invalid("the reference audio holds a non-finite sample"));

  // The encoders this voice takes: the speaker's where the model needs an
  // embedding, the codec's where it needs codes or a transcript is given.
  if (!needs.speaker) speaker = nullptr;
  if (!needs.codec && !with_text) codec = nullptr;
  const std::uint32_t speaker_rate = speaker != nullptr ? speaker->sample_rate() : 0;
  const std::uint32_t dim = speaker != nullptr ? speaker->embedding_dim() : 0;
  if (speaker != nullptr && (speaker_rate == 0 || dim == 0))
    return std::unexpected(Failed("the speaker encoder states no sample rate or embedding width"));
  const std::uint32_t codec_rate = codec != nullptr ? codec->sample_rate() : 0;
  const std::uint32_t codebooks = codec != nullptr ? codec->codebooks() : 0;
  if (codec != nullptr && (codec_rate == 0 || codebooks == 0))
    return std::unexpected(Failed("the reference codec states no sample rate or codebooks"));

  base::Sha256 hash;
  Put(hash, kVoiceKeyVersion);
  Put(hash, (needs.speaker ? 1U : 0U) | (needs.codec ? 2U : 0U) | (needs.transcript ? 4U : 0U));
  Put(hash, speaker != nullptr ? std::string_view(speaker->identity()) : std::string_view{});
  Put(hash, speaker_rate);
  Put(hash, dim);
  Put(hash, codec != nullptr ? std::string_view(codec->identity()) : std::string_view{});
  Put(hash, codec_rate);
  Put(hash, codebooks);
  Put(hash, chat::kResamplerIdentity);
  Put(hash, reference.sample_rate);
  Put(hash, reference.pcm.size());
  hash.Update(std::as_bytes(reference.pcm));
  Put(hash, reference.text);
  const Key key = hash.Finish();

  {
    const std::scoped_lock lock(mutex_);
    if (generation == generation_) {
      if (auto it = entries_.find(key); it != entries_.end()) {
        recency_.splice(recency_.begin(), recency_, it->second.use);
        return it->second.voice;
      }
    }
  }

  // Computed without the lock: the encoders run on the device.
  auto voice = std::make_shared<ClonedVoice>();
  std::vector<float> at_speaker;
  if (speaker != nullptr) {
    auto resampled = At(reference, speaker_rate);
    if (!resampled) return std::unexpected(resampled.error());
    at_speaker = std::move(*resampled);
    auto embedding = speaker->Embed(at_speaker);
    if (!embedding)
      return std::unexpected(
          Failed(std::format("the speaker encoder failed: {}", embedding.error())));
    if (embedding->size() != dim)
      return std::unexpected(
          Failed(std::format("the speaker encoder returned {} values for a {}-wide embedding",
                             embedding->size(), dim)));
    if (!AllFinite(*embedding))
      return std::unexpected(Failed("the speaker encoder returned a non-finite value"));
    voice->embedding = std::move(*embedding);
  }
  if (codec != nullptr) {
    std::vector<float> resampled;
    std::span<const float> pcm = at_speaker;
    if (speaker == nullptr || codec_rate != speaker_rate) {
      auto at_codec = At(reference, codec_rate);
      if (!at_codec) return std::unexpected(at_codec.error());
      resampled = std::move(*at_codec);
      pcm = resampled;
    }
    auto codes = codec->Encode(pcm);
    if (!codes)
      return std::unexpected(Failed(std::format("the reference codec failed: {}", codes.error())));
    if (codes->empty() || codes->size() % codebooks != 0)
      return std::unexpected(
          Failed(std::format("the reference codec returned {} codes, not whole frames of {}",
                             codes->size(), codebooks)));
    voice->codebooks = codebooks;
    voice->frames = static_cast<std::uint32_t>(codes->size() / codebooks);
    voice->codes = std::move(*codes);
  }
  voice->text = std::string(reference.text);

  const std::uint64_t held = sizeof(ClonedVoice) + (voice->embedding.capacity() * sizeof(float)) +
                             (voice->codes.capacity() * sizeof(std::int32_t)) +
                             voice->text.capacity();
  std::shared_ptr<const ClonedVoice> result = std::move(voice);
  const std::scoped_lock lock(mutex_);
  // Encoders bound since this started computed nothing for the new ones.
  if (generation != generation_) return result;
  if (auto it = entries_.find(key); it != entries_.end()) {
    recency_.splice(recency_.begin(), recency_, it->second.use);
    return it->second.voice;
  }
  recency_.push_front(key);
  entries_.emplace(key, Entry{.voice = result, .bytes = held, .use = recency_.begin()});
  bytes_ += held;
  return result;
}

std::uint64_t VoiceCache::bytes() const {
  const std::scoped_lock lock(mutex_);
  return bytes_;
}

std::size_t VoiceCache::size() const {
  const std::scoped_lock lock(mutex_);
  return entries_.size();
}

std::uint64_t VoiceCache::Trim(std::uint64_t keep) {
  const std::scoped_lock lock(mutex_);
  std::uint64_t freed = 0;
  while (bytes_ > keep && !recency_.empty()) {
    auto it = entries_.find(recency_.back());
    bytes_ -= it->second.bytes;
    freed += it->second.bytes;
    entries_.erase(it);
    recency_.pop_back();
  }
  return freed;
}

void VoiceCache::Clear() {
  const std::scoped_lock lock(mutex_);
  entries_.clear();
  recency_.clear();
  bytes_ = 0;
}

std::optional<api::Error> RefuseCloning(const api::AudioSpeechRequest& request,
                                        std::string_view model, const VoiceCache* voices) {
  if (!request.reference_audio && !request.reference_text) return std::nullopt;
  const bool with_text = request.reference_text.has_value();
  std::optional<VoiceError> refused = voices != nullptr
                                          ? voices->Refusal(with_text)
                                          : RefusalOf(false, false, CloningNeeds{}, with_text);
  if (!refused) return std::nullopt;
  refused->message = std::format("model '{}': {}", model, refused->message);
  return VoiceFailure(*refused);
}

}  // namespace llmp::runtime
