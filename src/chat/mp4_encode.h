// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Standards-compliant ISO-BMFF MP4 encoder (ISO/IEC 14496-12 & 14496-14)
// carrying Motion-JPEG (`mp4v`, objectTypeIndication 0x6C) encoded via
// libjpeg-turbo. Produces fast-start (`ftyp` + `moov` + `mdat`) decodable MP4s
// with zero external process spawns.

#ifndef LLMP_CHAT_MP4_ENCODE_H_
#define LLMP_CHAT_MP4_ENCODE_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace llmp::chat {

// Interleaved 16-bit signed PCM audio track to mux alongside video in an MP4.
struct Mp4AudioPcm16 {
  // Interleaved samples of length `num_samples * channels`.
  std::span<const std::int16_t> samples;
  std::uint32_t sample_rate = 32000;
  std::uint16_t channels = 2;
};

// Encodes `num_frames` RGB8 frames (packed `[num_frames, height, width, 3]`)
// into a valid ISO-BMFF MP4 container (`mp4v` / JPEG) at `fps` frames/sec,
// optionally muxing a 16-bit little-endian PCM (`sowt`) audio track.
std::expected<std::vector<std::byte>, std::string> EncodeMp4Rgb8WithPcm16(
    std::span<const std::uint8_t> rgb8_frames, std::uint32_t width, std::uint32_t height,
    std::uint32_t num_frames, std::uint32_t fps, std::optional<Mp4AudioPcm16> audio,
    int jpeg_quality = 95);

// Encodes `num_frames` RGB8 frames (packed `[num_frames, height, width, 3]`)
// into a valid ISO-BMFF MP4 container (`mp4v` / JPEG) at `fps` frames/sec.
std::expected<std::vector<std::byte>, std::string> EncodeMp4Rgb8(
    std::span<const std::uint8_t> rgb8_frames, std::uint32_t width, std::uint32_t height,
    std::uint32_t num_frames, std::uint32_t fps, int jpeg_quality = 95);

}  // namespace llmp::chat

#endif  // LLMP_CHAT_MP4_ENCODE_H_
