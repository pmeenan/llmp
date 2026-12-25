// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The media decoders behind FFmpeg (slice MediaIn): llmpalooza's one
// boundary into libavformat/libavcodec/libswscale, built when the `media`
// module is (D-080; LGPL-2.1-or-later, linked dynamically). The core
// (copyleft-disabled) profile builds media_decode_none.cc instead, whose
// functions refuse every format they would decode, so a request with such an
// input is refused with 400, never decoded by a surrogate (rule 11).
//
// Stills: WebP, GIF (the first frame), TIFF and BMP go to their decoders as
// one packet; HEIF (HEVC items, grids composed here) and AVIF (AV1 through
// dav1d) through the ISO-BMFF demuxer. PNG and JPEG never come here: stb_image
// and libjpeg-turbo stay their decoders in every profile, because their pixels
// define the image identity (image_decode.h). Audio: MP3, AAC (ADTS and
// MP4/M4A), FLAC, Opus and Vorbis (Ogg), and the codecs those containers carry
// in Matroska/WebM; WAV stays with audio.cc's own reader.
//
// Untrusted input: the caller checks bytes and the header's pixels (or
// duration) before calling (D-102); here the demuxer is chosen by our own
// sniffing, never probed, no protocol or external reference is opened (no
// protocols are compiled, and io_open refuses), the decoders' max_pixels is
// the header's size, every frame's size is checked against it, and an audio
// decode stops and refuses at its frame bound. FFmpeg's logging is off (it
// could quote content; D-014).

#ifndef LLMP_CHAT_MEDIA_DECODE_H_
#define LLMP_CHAT_MEDIA_DECODE_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "chat/audio.h"
#include "chat/image_decode.h"

namespace llmp::chat::media {

// Whether this build decodes through FFmpeg (the media module).
bool Available() noexcept;

// Headroom for headers, packet framing and the 64 kb/s encoders at >=8 kHz.
inline std::uint64_t AudioOutputBound(std::uint64_t samples, std::uint32_t rate) {
  return 65536 + (samples * 3) + (rate ? (samples * 16000) / rate : 0);
}
std::expected<std::vector<std::uint8_t>, std::string> EncodeAudio(
    std::span<const float> samples, std::uint32_t rate, std::string_view format,
    const std::function<bool()>& keep_going = {}, bool streaming = false);

// The decoders' identity for a media digest: FFmpeg's and dav1d's versions
// and the conversion's settings ("none" without the module).
std::string_view Identity() noexcept;

// Whether `format` (base::InspectImageHeader's name) is a still format this
// layer decodes: webp, gif, tiff, bmp, heif, avif.
bool DecodesStill(std::string_view format) noexcept;

// The most bytes a still decode holds at its peak, for `width` x `height`
// stored pixels: the RGB output, the decoder's frame (at most 8 bytes a
// pixel: 16-bit 4:4:4 with alpha) and its fixed state.
std::uint64_t StillPeakBytes(std::uint32_t width, std::uint32_t height) noexcept;

struct StillRequest {
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string_view format = {};                      // as InspectImageHeader names it
  std::uint32_t width = 0, height = 0;               // the header's, as stored (before orientation)
  std::uint64_t max_pixels = 0;                      // 0: unchecked here
  std::uint64_t max_decode_bytes = 0;                // 0: unchecked here
  const std::function<bool()>* cancelled = nullptr;  // polled between packets and tiles
};

// The image's first frame as stored (orientation is the caller's), RGB8,
// alpha dropped (Pillow's convert("RGB")).
std::expected<RgbImage, std::string> DecodeStill(std::span<const std::uint8_t> bytes,
                                                 const StillRequest& request);

// The audio container `bytes` holds, by its leading bytes: "mp3", "aac"
// (ADTS), "flac", "ogg", "mp4", "matroska"; empty if none of them (WAV
// included: audio.cc reads it).
std::string_view SniffAudio(std::span<const std::uint8_t> bytes) noexcept;

struct AudioRequest {
  // Refused before decoding when the container states a longer duration, and
  // while decoding once the samples pass it (0: none).
  double max_seconds = 0;
  // Samples a channel decoded at most (0: none).
  std::uint64_t max_frames = 0;
  // Count only: `mono` stays empty and header.frames is the exact count.
  bool count_only = false;
  // Set when the frame budget, rather than invalid input, stopped decoding.
  bool* frame_limit_hit = nullptr;
  // Polled at every read and packet: true stops the decode, refused as
  // cancelled. Null: never.
  const std::function<bool()>* cancelled = nullptr;
};

// Decodes the first audio stream, channels averaged as audio.cc's WAV reader
// does; header.frames is the exact count after the codecs' delay and padding
// are trimmed.
std::expected<DecodedAudio, std::string> DecodeAudio(std::span<const std::uint8_t> bytes,
                                                     const AudioRequest& request);

// ------------------------------------------------------------------ video
// Video (slice P5): H.264, HEVC, VP8, VP9 and AV1 in MP4/MOV and
// Matroska/WebM, the first video stream only (a soundtrack is not read).

// The container a video's bytes name ("mp4" for ISO-BMFF/QuickTime,
// "matroska" for Matroska/WebM), or empty.
std::string_view SniffVideo(std::span<const std::uint8_t> bytes) noexcept;

// A video's stream as its container states it, nothing decoded: what the
// reference processors' metadata holds (transformers' VideoMetadata through
// PyAV: total_num_frames, fps from the stream's average rate, duration
// frames / fps).
struct VideoHeader {
  std::string container;  // SniffVideo's name
  std::string codec;      // FFmpeg's codec name ("h264", "hevc", "vp9", "av1", ...)
  // The first decoded frame's size, cropped as its bitstream states (what
  // PyAV's frames hold), which may differ from the container's.
  std::uint32_t width = 0, height = 0;
  // The container's stated size (its codec parameters'), which may be the
  // coded size (1088 rows for 1080) or larger than the frames by more than
  // a coding unit: the decoder allocates up to the larger of the two, so a
  // decode's bound and its memory take the larger per axis (DecodeWidth).
  std::uint32_t stated_width = 0, stated_height = 0;
  // The stream's frames: its stated count, or, where the container states
  // none (Matroska), its packets counted (a packet per frame; nothing decoded).
  std::uint64_t frames = 0;
  bool frames_counted = false;
  // The stream's average frame rate, as its container states it, or where
  // it states none, from its packets' timestamps (fps_from_timestamps):
  // (packets - 1) over the span of their presentation times, only where
  // every interval is within 10% of that mean (else refused: a
  // variable-rate stream has no rate in the reference either).
  double fps = 0;
  bool fps_from_timestamps = false;
  double duration_seconds = 0;  // frames / fps
};

struct VideoInspect {
  // Refused when the stream's coded size passes it (0: none).
  std::uint64_t max_pixels = 0;
  // Charges the first frame's decode (VideoDecodePeakBytes of the stated
  // size) before the decoder opens: the token it returns is held until the
  // inspection returns, and null refuses it (the memory is not free). Null:
  // nothing is charged.
  const std::function<std::shared_ptr<void>(std::uint64_t bytes)>* hold = nullptr;
  // Refused when the stream states, or its packets count, more frames (0: none).
  std::uint64_t max_frames = 0;
  const std::function<bool()>* cancelled = nullptr;
};

std::expected<VideoHeader, std::string> InspectVideo(std::span<const std::uint8_t> bytes,
                                                     const VideoInspect& request);

struct VideoRequest {
  // The frames kept, by their presentation ordinal (0-based), ascending:
  // the processor's sampled indices. Decoding stops after the last.
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::span<const std::uint64_t> indices = {};
  // The header's size: every decoded frame must be it.
  std::uint32_t width = 0, height = 0;
  // The header's stated size: the decoder's bound is the larger of it and
  // the frames' per axis (0: the frames').
  std::uint32_t stated_width = 0, stated_height = 0;
  // Polled at every read and packet: true stops the decode, refused as cancelled.
  const std::function<bool()>* cancelled = nullptr;
  // Each kept frame handed over as it decodes (its ordinal among the
  // kept), so only one is held at a time; an error stops the decode. Null:
  // the frames are returned.
  const std::function<std::expected<void, std::string>(std::size_t, RgbImage&&)>* sink = nullptr;
};

// The kept frames as RGB8, in `indices` order (none when `sink` takes them). A frame whose size
// differs from the header's, a bitstream error, or a stream that ends before its last index is
// refused.
std::expected<std::vector<RgbImage>, std::string> DecodeVideoFrames(
    std::span<const std::uint8_t> bytes, const VideoRequest& request);

// Peak bytes a decode of `width` x `height` holds beside its kept frames:
// the decoder's reference and threaded frames and its state. A stream's
// decode is charged at its DecodeWidth x DecodeHeight.
std::uint64_t VideoDecodePeakBytes(std::uint32_t width, std::uint32_t height) noexcept;

// The size a stream's decoder allocates at most: per axis the larger of its
// frames' (cropped) and its container's stated size.
constexpr std::uint32_t DecodeWidth(const VideoHeader& h) noexcept {
  return h.width > h.stated_width ? h.width : h.stated_width;
}
constexpr std::uint32_t DecodeHeight(const VideoHeader& h) noexcept {
  return h.height > h.stated_height ? h.height : h.stated_height;
}

}  // namespace llmp::chat::media

#endif  // LLMP_CHAT_MEDIA_DECODE_H_
