// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Audio input on the host (M3.5 P4; docs/experiments/m35-p4-audio): a
// container decoded to mono samples, resampled to the encoder's rate, split
// into the encoder's windows, and each window turned into the log-mel
// features its encoder's first stage reads. Each step follows the model's
// own processor, matched to the reference (owner, 2026-11-05: media is
// fitted, not refused for format or rate; only what cannot be decoded is
// refused).
//
// - DecodeAudio: RIFF/RIFX WAVE (WAVE_FORMAT_PCM 8/16/24/32-bit integer,
//   WAVE_FORMAT_IEEE_FLOAT 32/64-bit, WAVE_FORMAT_EXTENSIBLE carrying
//   either), every bound checked on the header before a sample is read;
//   samples as soundfile reads them (integers over 2^(bits-1), 8-bit offset
//   by 128; a non-finite float sample refused), channels downmixed by their mean
//   (librosa.to_mono's, which transformers' audio pipelines apply). FLAC,
//   MP3, AAC, Opus and Vorbis decode through FFmpeg (media_decode.h), the
//   same downmix applied.
// - Resample: a Kaiser-windowed sinc polyphase resampler at the exact
//   rational ratio, gated against soxr (VHQ) within soxr's own distance to
//   another reference resampler (scipy's resample_poly).
// - AudioWindows: the encoder's fixed windows (Gemma 4: 30 s, 480,000
//   samples at 16 kHz), the last one shorter; long audio is split, never
//   refused (D-102).
// - LogMelFeatures: transformers' Gemma4AudioFeatureExtractor
//   (feature_extraction_gemma4.py: a semicausal left pad of half a frame,
//   frames of `frame` samples every `hop`, the periodic Hann window applied
//   in F32, a zero-padded real FFT of `fft` points, its magnitude, an HTK
//   mel filter bank without normalization, log(mel + mel_floor)), only the
//   frames the extractor's mask keeps (those within the samples).

#ifndef LLMP_CHAT_AUDIO_H_
#define LLMP_CHAT_AUDIO_H_

#include <cstdint>
#include <expected>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace llmp::chat {

// What the container held, before any fitting.
struct AudioHeader {
  std::uint32_t rate = 0;
  std::uint16_t channels = 0;
  std::uint16_t bits = 0;
  bool floating = false;
  std::uint64_t frames = 0;  // samples a channel
  std::string container;     // "wav", or media::SniffAudio's name
};
struct DecodedAudio {
  AudioHeader header;
  std::vector<float> mono;  // header.frames samples, channels averaged
};

// The sample rates decoded and resampled: 1 kHz to 768 kHz (every rate a
// WAV writer offers; a header outside them is refused, not decoded, so a
// declared rate never sizes the resampler's filter or output).
inline constexpr std::uint32_t kLeastAudioRate = 1000;
inline constexpr std::uint32_t kMostAudioRate = 768000;

// Reads only the header (no samples): its bounds are checked first.
// WAV by its header; MP3, AAC, FLAC, Opus, Vorbis (and what MP4 and
// Matroska carry) through FFmpeg in the media module's builds (MediaIn,
// media_decode.h), refused by name in the core profile. `max_seconds` bounds
// a compressed clip's stated duration and its decoded count (0: none).
// `max_frames` bounds the samples a channel counted (the memory that would
// hold them; 0: none); `cancelled` is polled while a compressed clip is read.
std::expected<AudioHeader, std::string> InspectAudio(
    std::span<const std::uint8_t> bytes, double max_seconds = 0, std::uint64_t max_frames = 0,
    const std::function<bool()>* cancelled = nullptr, bool* frame_limit_hit = nullptr);
// `max_frames` bounds the samples decoded (a caller's memory; 0: none).
std::expected<DecodedAudio, std::string> DecodeAudio(
    std::span<const std::uint8_t> bytes, std::uint64_t max_frames = 0,
    const std::function<bool()>* cancelled = nullptr);

// The resampler's identity (a media digest's version: a change of its
// arithmetic changes this).
inline constexpr std::string_view kResamplerIdentity = "llmp.resample.kaiser-sinc/1";
// Samples at `to` Hz of `samples` at `from` Hz: ceil(n * to / from) of them
// (soxr's count). The same rate returns the samples unchanged.
std::expected<std::vector<float>, std::string> Resample(std::span<const float> samples,
                                                        std::uint32_t from, std::uint32_t to);

// The log-mel front end (a stored audio.input contract's parameters).
enum class MelStyle : std::uint8_t { kGemma4, kWhisper, kSlaneyMagnitude, kWhisperUnpadded };
struct MelSpec {
  std::uint32_t rate = 16000;
  std::uint32_t bins = 128;
  std::uint32_t frame = 320;
  std::uint32_t hop = 160;
  std::uint32_t fft = 512;
  double min_hz = 0.0, max_hz = 8000.0;
  double mel_floor = 1e-3;
  std::uint64_t window = 480000;  // samples an encoder window (0: one window)
  MelStyle style = MelStyle::kGemma4;
};
std::expected<void, std::string> ValidateMelSpec(const MelSpec& spec);

// The windows a clip of `samples` is split into: [start, end) each.
struct AudioWindow {
  std::uint64_t start = 0, end = 0;
};
std::vector<AudioWindow> AudioWindows(std::uint64_t samples, const MelSpec& spec);
// The frames the extractor keeps for `samples` samples: (samples + frame / 2
// - (frame + 1)) / hop + 1 when positive, else 0.
std::uint64_t MelFrames(std::uint64_t samples, const MelSpec& spec);

// F32 [frames, bins], a frame's bins contiguous, of one window's samples.
std::expected<std::vector<float>, std::string> LogMelFeatures(std::span<const float> samples,
                                                              const MelSpec& spec);

}  // namespace llmp::chat

#endif  // LLMP_CHAT_AUDIO_H_
