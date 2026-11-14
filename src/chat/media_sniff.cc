// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// media::SniffAudio, in every profile: the container named by its leading
// bytes, so the core profile refuses by name and the media module opens
// exactly that demuxer (no probing).

#include <cstring>

#include "chat/media_decode.h"

namespace llmp::chat::media {

std::string_view SniffAudio(std::span<const std::uint8_t> b) noexcept {
  auto at = [&](std::size_t offset, const char* tag) {
    const std::size_t n = std::strlen(tag);
    return b.size() >= offset + n && std::memcmp(b.data() + offset, tag, n) == 0;
  };
  if (at(0, "RIFF") || at(0, "RIFX")) return {};  // WAV: audio.cc
  if (at(0, "fLaC")) return "flac";
  if (at(0, "OggS")) return "ogg";
  if (at(4, "ftyp")) return "mp4";
  if (b.size() >= 4 && b[0] == 0x1A && b[1] == 0x45 && b[2] == 0xDF && b[3] == 0xA3)
    return "matroska";
  if (at(0, "ID3")) return "mp3";
  if (b.size() >= 2 && b[0] == 0xFF) {
    // ADTS: 12 sync bits, layer 00. MPEG audio: 11 sync bits, a layer.
    if ((b[1] & 0xF6) == 0xF0) return "aac";
    if ((b[1] & 0xE0) == 0xE0 && (b[1] & 0x06) != 0) return "mp3";
  }
  return {};
}

}  // namespace llmp::chat::media
