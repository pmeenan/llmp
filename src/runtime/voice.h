// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Voice cloning's seam on a speech pipeline (M3.5 C7; P6a binds the real
// encoders): the speaker encoder and reference codec a pipeline binds, what
// its cloning needs of them (data, not family code), and the cache of the
// voices they computed from reference audio.
//
// - Nothing here computes a voice. A cloned voice is the bound encoders'
//   output on the reference audio, or the request is refused (rule 11: no
//   surrogate embedding or codes). A model whose binding lacks what its
//   CloningNeeds name refuses cloning as unsupported (`400`, param
//   `reference_audio`); a transcript where the model takes none, or with no
//   codec to condition on, is refused at `reference_text`.
// - What a model's cloning needs is its binding's data (CloningNeeds):
//   Qwen3-TTS (the default) takes a speaker embedding, and with a
//   transcript also the reference's codes (in-context cloning); Breeze-TTS-2
//   takes the reference's codes and its exact transcript, no speaker
//   embedding.
// - A voice's key is a SHA-256 over everything its value depends on: the
//   needs, each encoder's identity, sample rate and dimensions (embedding
//   width, codebooks), the resampler's identity, the reference audio's rate
//   and samples, and the transcript. Binding other encoders (SetEncoders)
//   clears the cache and bumps a generation; a computation that started
//   before it is returned to its request but not cached. Clear() keeps the
//   generation (the same encoders' in-flight result may be inserted after
//   it, which is valid: it is theirs).
// - The encoders run outside the cache's lock, so Embed and Encode may be
//   called concurrently for different references (an encoder is reentrant
//   or serializes itself). Two concurrent requests for the same reference
//   each compute it; the first to finish is cached, the other returns the
//   cached voice. The cache has no count cap (D-102): its entries' bytes
//   are reported by bytes() and reclaimed via Trim() through
//   EngineSpeech::ReclaimCandidates / EngineSpeech::Reclaim.

#ifndef LLMP_RUNTIME_VOICE_H_
#define LLMP_RUNTIME_VOICE_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "base/sha256.h"
#include "runtime/api.h"

namespace llmp::runtime {

// Qwen3-TTS's defaults: its speaker encoder reads 24 kHz audio, and its
// 12 Hz speech tokenizer (like Breeze-TTS-2's codec) has 16 codebooks.
inline constexpr std::uint32_t kDefaultSpeakerRate = 24000;
inline constexpr std::uint32_t kDefaultReferenceCodebooks = 16;

// A speaker encoder: mono F32 samples at sample_rate() in, one speaker
// embedding of embedding_dim() values out. Embed may be called
// concurrently for different references.
class SpeakerEncoder {
 public:
  SpeakerEncoder() = default;
  virtual ~SpeakerEncoder() = default;
  SpeakerEncoder(const SpeakerEncoder&) = delete;
  SpeakerEncoder& operator=(const SpeakerEncoder&) = delete;
  SpeakerEncoder(SpeakerEncoder&&) = delete;
  SpeakerEncoder& operator=(SpeakerEncoder&&) = delete;
  // What determines its arithmetic (its artifact's digest and version):
  // part of every voice key it computes.
  virtual std::string identity() const = 0;
  virtual std::uint32_t sample_rate() const { return kDefaultSpeakerRate; }
  virtual std::uint32_t embedding_dim() const = 0;
  virtual std::expected<std::vector<float>, std::string> Embed(std::span<const float> pcm) = 0;
};

// A reference codec encoder: mono F32 samples at sample_rate() in, the
// reference's codes out, frame-major ([frames][codebooks()] I32). Encode
// may be called concurrently for different references.
class ReferenceCodecEncoder {
 public:
  ReferenceCodecEncoder() = default;
  virtual ~ReferenceCodecEncoder() = default;
  ReferenceCodecEncoder(const ReferenceCodecEncoder&) = delete;
  ReferenceCodecEncoder& operator=(const ReferenceCodecEncoder&) = delete;
  ReferenceCodecEncoder(ReferenceCodecEncoder&&) = delete;
  ReferenceCodecEncoder& operator=(ReferenceCodecEncoder&&) = delete;
  virtual std::string identity() const = 0;
  virtual std::uint32_t sample_rate() const = 0;
  virtual std::uint32_t codebooks() const { return kDefaultReferenceCodebooks; }
  virtual std::expected<std::vector<std::int32_t>, std::string> Encode(
      std::span<const float> pcm) = 0;
};

// What a model's cloning takes from a reference (its binding's data).
struct CloningNeeds {
  bool speaker = true;  // a speaker embedding, always
  // The reference's codes, always (a transcript, when given, needs them
  // whatever this says: in-context cloning).
  bool codec = false;
  bool transcript = false;  // the reference's exact transcript is required
};

// One request's reference: decoded mono samples at their own rate (they
// are resampled to each encoder's), and the transcript (empty: none).
struct VoiceReference {
  std::span<const float> pcm;
  std::uint32_t sample_rate = 0;
  std::string_view text;
};

// A cloned voice: what the bound encoders computed of the reference.
struct ClonedVoice {
  std::vector<float> embedding;     // empty where the model needs none
  std::vector<std::int32_t> codes;  // [frames][codebooks]; empty where none was computed
  std::uint32_t codebooks = 0;
  std::uint32_t frames = 0;
  std::string text;
};

struct VoiceError {
  enum class Kind : std::uint8_t {
    kUnsupported,  // nothing bound can compute it
    kMissing,      // the request lacks what the model's cloning needs
    kInvalid,      // the reference itself is unusable
    kFailed,       // an encoder failed or broke its contract
  };
  Kind kind = Kind::kFailed;
  std::string message;
  std::string param = "reference_audio";  // the request field it is about
};

// The route's error for a voice refusal: 400 for what the request asked
// (code `unsupported_parameter`, `invalid_request` or `invalid_media`, at
// the error's param), 500 for an encoder's failure.
api::Error VoiceFailure(const VoiceError& error);

class VoiceCache {
 public:
  // Binds the encoders (null: none) and what the model's cloning needs,
  // and clears every cached voice.
  void SetEncoders(std::shared_ptr<SpeakerEncoder> speaker,
                   std::shared_ptr<ReferenceCodecEncoder> codec = {}, CloningNeeds needs = {});
  // Whether a reference (with a transcript: `with_text`) can be cloned.
  bool CanClone(bool with_text = false) const;
  // Why a request's reference cannot be cloned (nullopt: it can be tried).
  std::optional<VoiceError> Refusal(bool with_text) const;

  // The voice of `reference`: cached, or computed by the bound encoders.
  std::expected<std::shared_ptr<const ClonedVoice>, VoiceError> Resolve(
      const VoiceReference& reference);

  // Bytes the cached voices hold, and how many there are.
  std::uint64_t bytes() const;
  std::size_t size() const;
  // Drops the least recently used voices until at most `keep` bytes are
  // held; returns the bytes freed.
  std::uint64_t Trim(std::uint64_t keep);
  // Drops every cached voice; the binding and its generation stay.
  void Clear();

 private:
  using Key = base::Sha256Digest;
  struct Entry {
    std::shared_ptr<const ClonedVoice> voice;
    std::uint64_t bytes = 0;
    std::list<Key>::iterator use;
  };

  mutable std::mutex mutex_;
  std::shared_ptr<SpeakerEncoder> speaker_;
  std::shared_ptr<ReferenceCodecEncoder> codec_;
  CloningNeeds needs_{};
  std::uint64_t generation_ = 0;  // bumped by every SetEncoders
  std::map<Key, Entry> entries_;
  std::list<Key> recency_;  // most recently used first
  std::uint64_t bytes_ = 0;
};

// The route's refusal of a request that asks for cloning the model cannot
// do (`voices` null: the model binds no voice cache at all); nullopt when
// the request asks for none or it can be tried.
std::optional<api::Error> RefuseCloning(const api::AudioSpeechRequest& request,
                                        std::string_view model, const VoiceCache* voices);

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_VOICE_H_
