// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Kokoro-82M native English G2P, phoneme chunking, voice-pack reader, SineGen
// harmonic excitation, and forward STFT helpers (slice P6c).

#ifndef LLMP_CHAT_KOKORO_G2P_H_
#define LLMP_CHAT_KOKORO_G2P_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace llmp::chat {

inline constexpr std::uint32_t kKokoroSampleRate = 24000;
inline constexpr std::uint32_t kKokoroVoiceRows = 510;
inline constexpr std::uint32_t kKokoroStyleDim = 256;
inline constexpr std::uint32_t kKokoroUpsampleScale = 300;
inline constexpr std::uint32_t kKokoroHarmonics = 9;
inline constexpr std::uint32_t kKokoroStftNfft = 20;
inline constexpr std::uint32_t kKokoroStftHop = 5;

struct KokoroVocab {
  std::unordered_map<std::string, std::int32_t> char_to_id{};
  std::uint32_t max_position_embeddings = 512;
  std::uint32_t n_token = 178;
};

// Parses Kokoro-82M config.json's `vocab`, `n_token`, and `plbert.max_position_embeddings`.
std::expected<KokoroVocab, std::string> ReadKokoroVocab(std::string_view config_json);

// Checks whether (language, voice) is supported by native English G2P.
// Returns true for British English, false for American English, or an error
// refusing unsupported languages honestly (D-128).
std::expected<bool, std::string> KokoroSelectEnglishDialect(std::string_view language,
                                                            std::string_view voice);

// Native English grapheme-to-phoneme conversion producing Kokoro/misaki IPA
// phonemes (American English when `british == false`, British when `true`).
std::string KokoroEnglishG2p(std::string_view text, bool british = false);

struct KokoroPhonemeChunk {
  std::string phonemes{};
  // Wrapped token IDs: [0, *ids, 0], length == phoneme_count + 2 <= max_position_embeddings.
  std::vector<std::int32_t> input_ids{};
  std::uint32_t phoneme_count = 0;
};

// Encodes a phoneme string into one or more bounded chunks (at most `max_phonemes`
// phonemes each, split at sentence/clause boundaries).
std::expected<std::vector<KokoroPhonemeChunk>, std::string> KokoroChunkPhonemes(
    std::string_view phonemes, const KokoroVocab& vocab, std::uint32_t max_phonemes = 510);

// Fail-closed extractor for Kokoro `voices/*.pt` uncompressed PyTorch ZIP files:
// returns the 510 x 256 F32 style table.
std::expected<std::vector<float>, std::string> KokoroParseVoicePt(std::string_view bytes);

// Kokoro ISTFTNet SineGen: takes F0 curve [2F] (in Hz) and produces harmonic
// sine excitations [600F, 9] in channel-major layout ([600F, 1, 9, 1], i.e.
// channel h at offset h * 600F + t).
std::vector<float> KokoroSineGen(std::span<const float> f0, std::uint64_t seed,
                                 bool zero_noise = false);

// Fused Kokoro harmonic source: generates the 9 harmonics and applies the
// m_source.l_linear projection + tanh directly into [600F], avoiding the 9x
// intermediate buffer and device round-trip.
std::vector<float> KokoroSineSource(std::span<const float> f0, std::uint64_t seed, bool zero_noise,
                                    std::span<const float, kKokoroHarmonics> weights, float bias);

// Kokoro ISTFTNet forward STFT (n_fft=20, hop=5, periodic Hann window, center
// reflect pad 10): takes `har_source` [600F] and returns `[120F + 1, 1, 22, 1]`
// channel-major (channels 0..10 = magnitude, channels 11..21 = phase angle).
std::vector<float> KokoroForwardStft(std::span<const float> har_source,
                                     std::uint32_t n_fft = kKokoroStftNfft,
                                     std::uint32_t hop = kKokoroStftHop);

// Builds periodic Hann window of length `n` matching torch.hann_window(n, periodic=True).
std::vector<float> KokoroHannWindow(std::uint32_t n);

}  // namespace llmp::chat

#endif  // LLMP_CHAT_KOKORO_G2P_H_
