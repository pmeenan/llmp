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
#include <span>
#include <string>
#include <vector>

namespace llmp::chat {

// Encodes `num_frames` RGB8 frames (packed `[num_frames, height, width, 3]`)
// into a valid ISO-BMFF MP4 container (`mp4v` / JPEG) at `fps` frames/sec.
std::expected<std::vector<std::byte>, std::string> EncodeMp4Rgb8(
    std::span<const std::uint8_t> rgb8_frames, std::uint32_t width, std::uint32_t height,
    std::uint32_t num_frames, std::uint32_t fps, int jpeg_quality = 95);

}  // namespace llmp::chat

#endif  // LLMP_CHAT_MP4_ENCODE_H_
