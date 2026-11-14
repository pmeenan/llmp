// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// media_decode.h in the copyleft-disabled core profile (no media module):
// every format FFmpeg would decode is refused, by name (D-002, D-080).

#include <format>

#include "chat/media_decode.h"

namespace llmp::chat::media {

bool Available() noexcept { return false; }

std::string_view Identity() noexcept { return "none"; }

bool DecodesStill(std::string_view format) noexcept {
  return format == "webp" || format == "gif" || format == "tiff" || format == "bmp" ||
         format == "heif" || format == "avif";
}

std::uint64_t StillPeakBytes(std::uint32_t /*width*/, std::uint32_t /*height*/) noexcept {
  return 0;
}

std::expected<RgbImage, std::string> DecodeStill(std::span<const std::uint8_t> /*bytes*/,
                                                 const StillRequest& request) {
  return std::unexpected(std::format(
      "{} images are not decoded by this build (the copyleft-disabled profile decodes PNG and "
      "JPEG; the media module decodes {})",
      request.format, request.format));
}

std::expected<DecodedAudio, std::string> DecodeAudio(std::span<const std::uint8_t> bytes,
                                                     const AudioRequest& /*request*/) {
  const std::string_view container = SniffAudio(bytes);
  return std::unexpected(std::format(
      "{} audio is not decoded by this build (the copyleft-disabled profile decodes WAV)",
      container.empty() ? std::string_view{"this"} : container));
}

}  // namespace llmp::chat::media
