// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "chat/media_intake.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace llmp::chat {
namespace {

std::unexpected<std::string> Refused(std::string why) { return std::unexpected(std::move(why)); }

struct ImageGeometry {
  std::uint32_t width = 0;
  std::uint32_t height = 0;
};

struct AudioGeometry {
  std::uint32_t sample_rate = 0;
  std::uint32_t channels = 0;
  double duration_seconds = 0.0;
};

struct VideoGeometry {
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  double duration_seconds = 0.0;
};

std::expected<std::vector<std::uint8_t>, std::string> DecodeBase64(std::string_view input,
                                                                   std::uint64_t max_bytes) {
  std::size_t valid_len = 0;
  std::size_t padding = 0;
  bool seen_pad = false;
  for (char c : input) {
    if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
    if (c == '=') {
      seen_pad = true;
      ++padding;
    } else if (seen_pad) {
      return Refused("invalid base64 padding (non-'=' character after '=')");
    }
    ++valid_len;
  }
  if (valid_len == 0) {
    return Refused("empty base64 payload");
  }
  if (valid_len % 4 != 0) {
    return Refused("invalid base64 payload length (not a multiple of 4)");
  }
  if (padding > 2 || padding >= valid_len) {
    return Refused("invalid base64 padding (more than 2 '=' characters)");
  }

  const std::size_t decoded_len = (valid_len / 4) * 3 - padding;
  if (max_bytes > 0 && decoded_len > max_bytes) {
    return Refused(std::format("decoded media payload size {} bytes exceeds max_bytes bound {}",
                               decoded_len, max_bytes));
  }

  static constexpr auto kTable = [] {
    std::array<std::int8_t, 256> t;
    t.fill(-1);
    for (int i = 0; i < 26; ++i) t[static_cast<std::size_t>('A' + i)] = static_cast<std::int8_t>(i);
    for (int i = 0; i < 26; ++i)
      t[static_cast<std::size_t>('a' + i)] = static_cast<std::int8_t>(26 + i);
    for (int i = 0; i < 10; ++i)
      t[static_cast<std::size_t>('0' + i)] = static_cast<std::int8_t>(52 + i);
    t[static_cast<std::size_t>('+')] = 62;
    t[static_cast<std::size_t>('-')] = 62;
    t[static_cast<std::size_t>('/')] = 63;
    t[static_cast<std::size_t>('_')] = 63;
    return t;
  }();

  std::vector<std::uint8_t> out;
  out.reserve(decoded_len);

  std::uint32_t buf = 0;
  int bits = 0;
  for (char c : input) {
    if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
    if (c == '=') break;
    const auto val = kTable[static_cast<std::uint8_t>(c)];
    if (val < 0) {
      return Refused("invalid character in base64 payload");
    }
    buf = (buf << 6) | static_cast<std::uint32_t>(val);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(static_cast<std::uint8_t>((buf >> bits) & 0xFF));
    }
  }

  return out;
}

std::expected<ImageGeometry, std::string> InspectImageGeometry(
    std::span<const std::uint8_t> bytes) {
  if (bytes.size() < 12) {
    return Refused("image header truncated (less than 12 bytes)");
  }

  // 1. PNG
  static constexpr std::array<std::uint8_t, 8> kPngSig = {0x89, 0x50, 0x4E, 0x47,
                                                          0x0D, 0x0A, 0x1A, 0x0A};
  if (bytes.size() >= 24 && std::equal(kPngSig.begin(), kPngSig.end(), bytes.begin())) {
    if (bytes[12] != 'I' || bytes[13] != 'H' || bytes[14] != 'D' || bytes[15] != 'R') {
      return Refused("invalid PNG: first chunk is not IHDR");
    }
    const auto width = (static_cast<std::uint32_t>(bytes[16]) << 24) |
                       (static_cast<std::uint32_t>(bytes[17]) << 16) |
                       (static_cast<std::uint32_t>(bytes[18]) << 8) | bytes[19];
    const auto height = (static_cast<std::uint32_t>(bytes[20]) << 24) |
                        (static_cast<std::uint32_t>(bytes[21]) << 16) |
                        (static_cast<std::uint32_t>(bytes[22]) << 8) | bytes[23];
    return ImageGeometry{.width = width, .height = height};
  }

  // 2. JPEG
  if (bytes[0] == 0xFF && bytes[1] == 0xD8) {
    std::size_t offset = 2;
    while (offset < bytes.size()) {
      if (bytes[offset] != 0xFF) {
        return Refused("malformed JPEG: expected marker prefix 0xFF");
      }
      while (offset < bytes.size() && bytes[offset] == 0xFF) {
        ++offset;
      }
      if (offset >= bytes.size()) {
        return Refused("truncated JPEG header");
      }
      const std::uint8_t marker = bytes[offset++];
      if (marker == 0xD8) continue;
      if (marker == 0xD9 || marker == 0xDA) break;
      if (marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) continue;
      if (offset + 2 > bytes.size()) {
        return Refused("truncated JPEG marker length");
      }
      const std::uint32_t seg_len =
          (static_cast<std::uint32_t>(bytes[offset]) << 8) | bytes[offset + 1];
      if (seg_len < 2 || offset + seg_len > bytes.size()) {
        return Refused("invalid JPEG segment bounds");
      }
      const bool is_sof = (marker >= 0xC0 && marker <= 0xC3) ||
                          (marker >= 0xC5 && marker <= 0xC7) ||
                          (marker >= 0xC9 && marker <= 0xCB) || (marker >= 0xCD && marker <= 0xCF);
      if (is_sof) {
        if (seg_len < 8) return Refused("invalid JPEG SOF length");
        const auto height =
            (static_cast<std::uint32_t>(bytes[offset + 3]) << 8) | bytes[offset + 4];
        const auto width = (static_cast<std::uint32_t>(bytes[offset + 5]) << 8) | bytes[offset + 6];
        return ImageGeometry{.width = width, .height = height};
      }
      offset += seg_len;
    }
    return Refused("JPEG missing SOF frame header");
  }

  // 3. WebP
  if (bytes.size() >= 12 && bytes[0] == 'R' && bytes[1] == 'I' && bytes[2] == 'F' &&
      bytes[3] == 'F' && bytes[8] == 'W' && bytes[9] == 'E' && bytes[10] == 'B' &&
      bytes[11] == 'P') {
    std::size_t offset = 12;
    while (offset + 8 <= bytes.size()) {
      const std::string_view fourcc(reinterpret_cast<const char*>(&bytes[offset]), 4);
      const std::uint32_t chunk_len = static_cast<std::uint32_t>(bytes[offset + 4]) |
                                      (static_cast<std::uint32_t>(bytes[offset + 5]) << 8) |
                                      (static_cast<std::uint32_t>(bytes[offset + 6]) << 16) |
                                      (static_cast<std::uint32_t>(bytes[offset + 7]) << 24);
      const std::size_t payload = offset + 8;
      if (std::size_t{chunk_len} > bytes.size() - payload) {
        return Refused("truncated WebP chunk data");
      }
      if (fourcc == "VP8X") {
        if (chunk_len < 10) return Refused("truncated WebP VP8X chunk");
        const auto width = 1 + (static_cast<std::uint32_t>(bytes[payload + 4]) |
                                (static_cast<std::uint32_t>(bytes[payload + 5]) << 8) |
                                (static_cast<std::uint32_t>(bytes[payload + 6]) << 16));
        const auto height = 1 + (static_cast<std::uint32_t>(bytes[payload + 7]) |
                                 (static_cast<std::uint32_t>(bytes[payload + 8]) << 8) |
                                 (static_cast<std::uint32_t>(bytes[payload + 9]) << 16));
        return ImageGeometry{.width = width, .height = height};
      }
      if (fourcc == "VP8 ") {
        if (chunk_len < 10) return Refused("truncated WebP VP8 chunk");
        if (bytes[payload + 3] != 0x9D || bytes[payload + 4] != 0x01 ||
            bytes[payload + 5] != 0x2A) {
          return Refused("invalid WebP VP8 start code");
        }
        const auto width = (static_cast<std::uint32_t>(bytes[payload + 6]) |
                            (static_cast<std::uint32_t>(bytes[payload + 7]) << 8)) &
                           0x3FFF;
        const auto height = (static_cast<std::uint32_t>(bytes[payload + 8]) |
                             (static_cast<std::uint32_t>(bytes[payload + 9]) << 8)) &
                            0x3FFF;
        return ImageGeometry{.width = width, .height = height};
      }
      if (fourcc == "VP8L") {
        if (chunk_len < 5) return Refused("truncated WebP VP8L chunk");
        if (bytes[payload] != 0x2F) return Refused("invalid WebP VP8L signature");
        const auto val = static_cast<std::uint32_t>(bytes[payload + 1]) |
                         (static_cast<std::uint32_t>(bytes[payload + 2]) << 8) |
                         (static_cast<std::uint32_t>(bytes[payload + 3]) << 16) |
                         (static_cast<std::uint32_t>(bytes[payload + 4]) << 24);
        const auto width = (val & 0x3FFF) + 1;
        const auto height = ((val >> 14) & 0x3FFF) + 1;
        return ImageGeometry{.width = width, .height = height};
      }
      const std::size_t padded = std::size_t{chunk_len} + (std::size_t{chunk_len} & 1U);
      if (padded > bytes.size() - payload) break;
      offset = payload + padded;
    }
    return Refused("WebP missing valid VP8/VP8L/VP8X image chunk");
  }

  return Refused("unrecognized image format");
}

std::expected<AudioGeometry, std::string> InspectAudioGeometry(
    std::span<const std::uint8_t> bytes) {
  if (bytes.size() < 12) {
    return Refused("audio header truncated (less than 12 bytes)");
  }
  if (bytes[0] != 'R' || bytes[1] != 'I' || bytes[2] != 'F' || bytes[3] != 'F' || bytes[8] != 'W' ||
      bytes[9] != 'A' || bytes[10] != 'V' || bytes[11] != 'E') {
    return Refused("unrecognized audio format: missing RIFF/WAVE header");
  }

  bool found_fmt = false;
  bool found_data = false;
  std::uint32_t sample_rate = 0;
  std::uint32_t channels = 0;
  std::uint32_t bits_per_sample = 0;
  std::size_t data_bytes = 0;

  std::size_t offset = 12;
  while (offset + 8 <= bytes.size()) {
    const std::string_view chunk_id(reinterpret_cast<const char*>(&bytes[offset]), 4);
    const std::uint32_t chunk_len = static_cast<std::uint32_t>(bytes[offset + 4]) |
                                    (static_cast<std::uint32_t>(bytes[offset + 5]) << 8) |
                                    (static_cast<std::uint32_t>(bytes[offset + 6]) << 16) |
                                    (static_cast<std::uint32_t>(bytes[offset + 7]) << 24);
    const std::size_t payload = offset + 8;
    if (std::size_t{chunk_len} > bytes.size() - payload) {
      return Refused("truncated WAV chunk payload");
    }

    if (chunk_id == "fmt ") {
      if (chunk_len < 16) return Refused("truncated WAV fmt chunk");
      channels = static_cast<std::uint32_t>(bytes[payload + 2] |
                                            (static_cast<std::uint32_t>(bytes[payload + 3]) << 8));
      sample_rate = static_cast<std::uint32_t>(bytes[payload + 4]) |
                    (static_cast<std::uint32_t>(bytes[payload + 5]) << 8) |
                    (static_cast<std::uint32_t>(bytes[payload + 6]) << 16) |
                    (static_cast<std::uint32_t>(bytes[payload + 7]) << 24);
      bits_per_sample = static_cast<std::uint32_t>(
          bytes[payload + 14] | (static_cast<std::uint32_t>(bytes[payload + 15]) << 8));
      found_fmt = true;
    } else if (chunk_id == "data") {
      data_bytes = chunk_len;
      found_data = true;
      if (found_fmt) break;
    }

    const std::size_t padded = std::size_t{chunk_len} + (std::size_t{chunk_len} & 1U);
    if (padded > bytes.size() - payload) break;
    offset = payload + padded;
  }

  if (!found_fmt || !found_data || sample_rate == 0 || channels == 0 || bits_per_sample == 0) {
    return Refused("invalid or incomplete WAV audio header");
  }

  const std::size_t bytes_per_frame = std::size_t{channels} * (bits_per_sample / 8);
  if (bytes_per_frame == 0) return Refused("invalid WAV frame size");
  const std::uint64_t num_frames = data_bytes / bytes_per_frame;
  const double duration = static_cast<double>(num_frames) / static_cast<double>(sample_rate);

  return AudioGeometry{
      .sample_rate = sample_rate,
      .channels = channels,
      .duration_seconds = duration,
  };
}

std::expected<VideoGeometry, std::string> InspectVideoGeometry(
    std::span<const std::uint8_t> bytes) {
  if (bytes.size() < 8) return Refused("video data truncated (less than 8 bytes)");

  std::uint32_t width = 0;
  std::uint32_t height = 0;
  double duration_seconds = 0.0;
  bool found_mvhd = false;

  auto scan_boxes = [&](auto& self, std::span<const std::uint8_t> box_span, int depth) -> void {
    if (depth > 6) return;
    std::size_t offset = 0;
    while (offset + 8 <= box_span.size()) {
      std::uint64_t box_size = (static_cast<std::uint64_t>(box_span[offset]) << 24) |
                               (static_cast<std::uint64_t>(box_span[offset + 1]) << 16) |
                               (static_cast<std::uint64_t>(box_span[offset + 2]) << 8) |
                               static_cast<std::uint64_t>(box_span[offset + 3]);
      const std::string_view type(reinterpret_cast<const char*>(&box_span[offset + 4]), 4);
      std::size_t header_size = 8;
      if (box_size == 1) {
        if (offset + 16 > box_span.size()) break;
        box_size = 0;
        for (std::size_t b = 0; b < 8; ++b) {
          box_size = (box_size << 8) | box_span[offset + 8 + b];
        }
        header_size = 16;
      } else if (box_size == 0) {
        box_size = box_span.size() - offset;
      }
      if (box_size < header_size || box_size > box_span.size() - offset) {
        break;
      }
      const auto payload = box_span.subspan(offset + header_size, box_size - header_size);

      if (type == "moov" || type == "trak" || type == "mdia") {
        self(self, payload, depth + 1);
      } else if (type == "mvhd" && !found_mvhd) {
        if (payload.size() >= 20) {
          const std::uint8_t version = payload[0];
          std::uint32_t timescale = 0;
          std::uint64_t duration = 0;
          if (version == 0 && payload.size() >= 20) {
            timescale = (static_cast<std::uint32_t>(payload[12]) << 24) |
                        (static_cast<std::uint32_t>(payload[13]) << 16) |
                        (static_cast<std::uint32_t>(payload[14]) << 8) | payload[15];
            duration = (static_cast<std::uint32_t>(payload[16]) << 24) |
                       (static_cast<std::uint32_t>(payload[17]) << 16) |
                       (static_cast<std::uint32_t>(payload[18]) << 8) | payload[19];
          } else if (version == 1 && payload.size() >= 28) {
            timescale = (static_cast<std::uint32_t>(payload[20]) << 24) |
                        (static_cast<std::uint32_t>(payload[21]) << 16) |
                        (static_cast<std::uint32_t>(payload[22]) << 8) | payload[23];
            for (std::size_t b = 0; b < 8; ++b) {
              duration = (duration << 8) | payload[24 + b];
            }
          }
          if (timescale > 0) {
            duration_seconds = static_cast<double>(duration) / static_cast<double>(timescale);
            found_mvhd = true;
          }
        }
      } else if (type == "tkhd") {
        if (payload.size() >= 80) {
          const std::uint8_t version = payload[0];
          const std::size_t dim_offset = (version == 0) ? 76 : 88;
          if (payload.size() >= dim_offset + 8) {
            const auto w =
                (static_cast<std::uint32_t>(payload[dim_offset]) << 8) | payload[dim_offset + 1];
            const auto h = (static_cast<std::uint32_t>(payload[dim_offset + 4]) << 8) |
                           payload[dim_offset + 5];
            if (w > 0 && h > 0) {
              width = w;
              height = h;
            }
          }
        }
      }
      offset += box_size;
    }
  };

  scan_boxes(scan_boxes, bytes, 0);

  if (!found_mvhd) {
    return Refused("MP4 missing or truncated mvhd header box");
  }
  if (width == 0) width = 1280;
  if (height == 0) height = 720;

  return VideoGeometry{
      .width = width,
      .height = height,
      .duration_seconds = duration_seconds,
  };
}

}  // namespace

MediaIntakeBounds DeriveMediaIntakeBounds(std::uint64_t available_memory_bytes,
                                          std::uint32_t context_tokens,
                                          std::uint32_t used_prompt_tokens) {
  MediaIntakeBounds bounds;
  bounds.context_tokens = context_tokens;
  bounds.used_prompt_tokens = used_prompt_tokens;
  bounds.allow_remote_urls = false;

  const std::uint32_t rem_tokens =
      context_tokens > used_prompt_tokens ? (context_tokens - used_prompt_tokens) : 0;

  if (available_memory_bytes > 0) {
    bounds.max_image_bytes = std::min(bounds.max_image_bytes, available_memory_bytes / 8);
    bounds.max_audio_bytes = std::min(bounds.max_audio_bytes, available_memory_bytes / 4);
    bounds.max_video_bytes = std::min(bounds.max_video_bytes, available_memory_bytes / 2);
    bounds.max_image_bytes = std::max<std::uint64_t>(bounds.max_image_bytes, 1ULL << 20);
    bounds.max_audio_bytes = std::max<std::uint64_t>(bounds.max_audio_bytes, 1ULL << 20);
    bounds.max_video_bytes = std::max<std::uint64_t>(bounds.max_video_bytes, 1ULL << 20);
  }

  if (rem_tokens > 0) {
    const std::uint64_t max_pix = static_cast<std::uint64_t>(rem_tokens) *
                                  bounds.image_patch_merge * bounds.image_patch_merge;
    bounds.max_image_pixels = std::min(bounds.max_image_pixels, max_pix);

    const double max_audio_sec =
        (static_cast<double>(rem_tokens) / static_cast<double>(bounds.tokens_per_audio_window)) *
        30.0;
    bounds.max_audio_duration_seconds = std::min(bounds.max_audio_duration_seconds, max_audio_sec);

    const std::uint32_t max_vid_frames = rem_tokens / bounds.tokens_per_video_frame;
    bounds.max_video_frames = std::min(bounds.max_video_frames, std::max(1U, max_vid_frames));
  } else {
    bounds.max_image_pixels = 0;
    bounds.max_audio_duration_seconds = 0.0;
    bounds.max_video_frames = 0;
  }

  return bounds;
}

std::expected<ParsedMediaSource, std::string> ParseMediaSource(std::string_view source,
                                                               std::string_view fallback_media_type,
                                                               std::uint64_t max_bytes,
                                                               bool allow_remote_urls) {
  while (!source.empty() && (source.front() == ' ' || source.front() == '\t' ||
                             source.front() == '\r' || source.front() == '\n')) {
    source.remove_prefix(1);
  }
  while (!source.empty() && (source.back() == ' ' || source.back() == '\t' ||
                             source.back() == '\r' || source.back() == '\n')) {
    source.remove_suffix(1);
  }
  if (source.empty()) {
    return Refused("empty media source");
  }

  const auto lower_starts = [](std::string_view s, std::string_view prefix) {
    if (s.size() < prefix.size()) return false;
    for (std::size_t i = 0; i < prefix.size(); ++i) {
      if (std::tolower(static_cast<unsigned char>(s[i])) !=
          std::tolower(static_cast<unsigned char>(prefix[i]))) {
        return false;
      }
    }
    return true;
  };

  const bool is_remote = lower_starts(source, "http://") || lower_starts(source, "https://") ||
                         lower_starts(source, "ftp://") || lower_starts(source, "ws://") ||
                         lower_starts(source, "wss://") || lower_starts(source, "file://");

  if (is_remote) {
    if (!allow_remote_urls) {
      return Refused("remote media URLs are not permitted (allow_remote_urls is false)");
    }
    return Refused("remote media URL fetching is not implemented");
  }

  std::string_view media_type = fallback_media_type;
  std::string_view payload = source;

  if (lower_starts(source, "data:")) {
    const auto comma = source.find(',');
    if (comma == std::string_view::npos) {
      return Refused("malformed data URI: missing comma separator");
    }
    const auto header = source.substr(5, comma - 5);
    payload = source.substr(comma + 1);

    const auto semi = header.find(';');
    if (semi != std::string_view::npos) {
      const auto parsed_type = header.substr(0, semi);
      if (!parsed_type.empty()) {
        media_type = parsed_type;
      }
      const auto encoding = header.substr(semi + 1);
      if (encoding != "base64") {
        return Refused(
            std::format("unsupported data URI encoding '{}': expected 'base64'", encoding));
      }
    } else {
      if (!header.empty()) {
        media_type = header;
      }
    }
  }

  auto decoded = DecodeBase64(payload, max_bytes);
  if (!decoded.has_value()) {
    return Refused(std::move(decoded.error()));
  }

  return ParsedMediaSource{
      .media_type = std::string(media_type),
      .bytes = std::move(*decoded),
  };
}

std::expected<std::vector<ValidatedMediaItem>, std::string> InspectAndValidateChatMedia(
    const Conversation& conversation, const MediaIntakeBounds& bounds) {
  std::vector<ValidatedMediaItem> items;
  std::uint64_t total_media_tokens = 0;

  for (const Message& message : conversation.messages) {
    const auto* parts = message.content.parts();
    if (parts == nullptr) continue;

    for (const MessagePart& part : *parts) {
      if (const auto* img = std::get_if<ImagePart>(&part)) {
        auto parsed =
            ParseMediaSource(img->source, img->media_type.empty() ? "image/png" : img->media_type,
                             bounds.max_image_bytes, bounds.allow_remote_urls);
        if (!parsed.has_value()) {
          return Refused(std::format("image intake failed: {}", parsed.error()));
        }
        auto geom = InspectImageGeometry(parsed->bytes);
        if (!geom.has_value()) {
          return Refused(std::format("image header inspection failed: {}", geom.error()));
        }
        if (geom->width == 0 || geom->height == 0) {
          return Refused("image has zero dimensions");
        }
        const std::uint64_t pixels = std::uint64_t{geom->width} * geom->height;
        if (bounds.max_image_pixels > 0 && pixels > bounds.max_image_pixels) {
          return Refused(
              std::format("image dimensions {}x{} ({} pixels) exceed max_image_pixels bound {}",
                          geom->width, geom->height, pixels, bounds.max_image_pixels));
        }
        const std::uint32_t patch = std::max(1U, bounds.image_patch_merge);
        const std::uint32_t grid_w = (geom->width + patch - 1) / patch;
        const std::uint32_t grid_h = (geom->height + patch - 1) / patch;
        const std::uint32_t est_tokens = std::max(1U, grid_w * grid_h);

        total_media_tokens += est_tokens;
        items.push_back(ValidatedMediaItem{
            .kind = MediaKind::kImage,
            .media_type = std::move(parsed->media_type),
            .bytes = std::move(parsed->bytes),
            .width = geom->width,
            .height = geom->height,
            .duration_seconds = 0.0,
            .audio_windows = 0,
            .video_frames = 0,
            .estimated_tokens = est_tokens,
        });
      } else if (const auto* aud = std::get_if<AudioPart>(&part)) {
        std::string fallback = aud->media_type;
        if (fallback.empty()) {
          if (aud->format == "wav" || aud->format.empty()) {
            fallback = "audio/wav";
          } else {
            fallback = "audio/" + aud->format;
          }
        }
        auto parsed = ParseMediaSource(aud->source, fallback, bounds.max_audio_bytes,
                                       bounds.allow_remote_urls);
        if (!parsed.has_value()) {
          return Refused(std::format("audio intake failed: {}", parsed.error()));
        }
        auto geom = InspectAudioGeometry(parsed->bytes);
        if (!geom.has_value()) {
          return Refused(std::format("audio header inspection failed: {}", geom.error()));
        }
        if (bounds.max_audio_duration_seconds > 0.0 &&
            geom->duration_seconds > bounds.max_audio_duration_seconds) {
          return Refused(
              std::format("audio duration {:.2f}s exceeds max_audio_duration_seconds bound {:.2f}s",
                          geom->duration_seconds, bounds.max_audio_duration_seconds));
        }
        const auto windows =
            std::max(1U, static_cast<std::uint32_t>(std::ceil(geom->duration_seconds / 30.0)));
        const std::uint32_t est_tokens = windows * bounds.tokens_per_audio_window;

        total_media_tokens += est_tokens;
        items.push_back(ValidatedMediaItem{
            .kind = MediaKind::kAudio,
            .media_type = std::move(parsed->media_type),
            .bytes = std::move(parsed->bytes),
            .width = 0,
            .height = 0,
            .duration_seconds = geom->duration_seconds,
            .audio_windows = windows,
            .video_frames = 0,
            .estimated_tokens = est_tokens,
        });
      } else if (const auto* vid = std::get_if<VideoPart>(&part)) {
        auto parsed =
            ParseMediaSource(vid->source, vid->media_type.empty() ? "video/mp4" : vid->media_type,
                             bounds.max_video_bytes, bounds.allow_remote_urls);
        if (!parsed.has_value()) {
          return Refused(std::format("video intake failed: {}", parsed.error()));
        }
        auto geom = InspectVideoGeometry(parsed->bytes);
        if (!geom.has_value()) {
          return Refused(std::format("video header inspection failed: {}", geom.error()));
        }
        const auto frames =
            std::max(1U, static_cast<std::uint32_t>(std::ceil(geom->duration_seconds * 2.0)));
        if (bounds.max_video_frames > 0 && frames > bounds.max_video_frames) {
          return Refused(std::format(
              "sampled video frames {} (at 2 fps for {:.2f}s) exceed max_video_frames bound {}",
              frames, geom->duration_seconds, bounds.max_video_frames));
        }
        const std::uint32_t est_tokens = frames * bounds.tokens_per_video_frame;

        total_media_tokens += est_tokens;
        items.push_back(ValidatedMediaItem{
            .kind = MediaKind::kVideo,
            .media_type = std::move(parsed->media_type),
            .bytes = std::move(parsed->bytes),
            .width = geom->width,
            .height = geom->height,
            .duration_seconds = geom->duration_seconds,
            .audio_windows = 0,
            .video_frames = frames,
            .estimated_tokens = est_tokens,
        });
      }
    }
  }

  const std::uint64_t total_tokens = std::uint64_t{bounds.used_prompt_tokens} + total_media_tokens;
  if (bounds.context_tokens > 0 && total_tokens > bounds.context_tokens) {
    return Refused(std::format(
        "media intake context budget exceeded: total tokens {} (prompt {} + media {}) exceeds "
        "context bound {}",
        total_tokens, bounds.used_prompt_tokens, total_media_tokens, bounds.context_tokens));
  }

  return items;
}

}  // namespace llmp::chat
