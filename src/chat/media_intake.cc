// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "chat/media_intake.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/media.h"

namespace llmp::chat {
namespace {

std::unexpected<std::string> Refused(std::string why) { return std::unexpected(std::move(why)); }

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

MediaIntakeBounds DeriveFixedImageIntakeBounds(std::uint64_t available_memory_bytes,
                                               std::uint32_t context_tokens,
                                               std::uint32_t rows_per_image,
                                               std::uint32_t used_prompt_tokens) {
  MediaIntakeBounds bounds =
      DeriveMediaIntakeBounds(available_memory_bytes, context_tokens, used_prompt_tokens);
  bounds.image_tokens = std::max<std::uint32_t>(rows_per_image, 1);
  // Pixels: no header bound here; the decode's planned peak against the
  // request memory is the bound (a memory refusal, not a bad image).
  bounds.max_image_pixels = std::numeric_limits<std::uint64_t>::max();
  // Its encoded bytes: within the memory that holds them (decoded, an
  // image is far larger), with no fixed cap.
  bounds.max_image_bytes = std::max<std::uint64_t>(available_memory_bytes / 8, 1ULL << 20);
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

  auto decoded = base::Base64Decode(payload, max_bytes);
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
        auto geom = base::InspectImageHeader(parsed->bytes, bounds.max_image_bytes,
                                             bounds.max_image_pixels);
        if (!geom.has_value()) {
          return Refused(std::format("image header inspection failed: {}", geom.error()));
        }
        const std::uint64_t patch = std::max<std::uint64_t>(1U, bounds.image_patch_merge);
        const std::uint64_t grid_w = (static_cast<std::uint64_t>(geom->width) + patch - 1) / patch;
        const std::uint64_t grid_h = (static_cast<std::uint64_t>(geom->height) + patch - 1) / patch;
        std::uint64_t est_tokens64 = bounds.image_tokens != 0
                                         ? std::uint64_t{bounds.image_tokens}
                                         : std::max<std::uint64_t>(1ULL, grid_w * grid_h);
        if (bounds.image_rows) {
          auto rows = bounds.image_rows(geom->width, geom->height);
          if (!rows) return Refused(std::format("image intake failed: {}", rows.error()));
          est_tokens64 = *rows;
        }
        const std::uint64_t part_tokens64 =
            std::max<std::uint64_t>(est_tokens64, img->estimated_tokens);
        const auto est_tokens = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(part_tokens64, std::numeric_limits<std::uint32_t>::max()));

        total_media_tokens += part_tokens64;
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
        auto geom = base::InspectAudioHeader(parsed->bytes, bounds.max_audio_bytes,
                                             bounds.max_audio_duration_seconds);
        if (!geom.has_value()) {
          return Refused(std::format("audio header inspection failed: {}", geom.error()));
        }
        const double duration = geom->duration_seconds();
        if (!std::isfinite(duration) || duration < 0.0) {
          return Refused("audio header inspection failed: invalid duration");
        }
        const double raw_windows = std::max(1.0, std::ceil(duration / 30.0));
        if (raw_windows > static_cast<double>(std::numeric_limits<std::uint32_t>::max())) {
          return Refused("audio duration produces too many windows");
        }
        const auto windows = static_cast<std::uint32_t>(raw_windows);
        const std::uint64_t est_tokens64 =
            static_cast<std::uint64_t>(windows) * bounds.tokens_per_audio_window;
        const std::uint64_t part_tokens64 =
            std::max<std::uint64_t>(est_tokens64, aud->estimated_tokens);
        const auto est_tokens = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(part_tokens64, std::numeric_limits<std::uint32_t>::max()));

        total_media_tokens += part_tokens64;
        items.push_back(ValidatedMediaItem{
            .kind = MediaKind::kAudio,
            .media_type = std::move(parsed->media_type),
            .bytes = std::move(parsed->bytes),
            .width = 0,
            .height = 0,
            .duration_seconds = duration,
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
        auto geom = base::InspectMp4Header(parsed->bytes, bounds.max_video_bytes);
        if (!geom.has_value()) {
          return Refused(std::format("video header inspection failed: {}", geom.error()));
        }
        if (!std::isfinite(geom->duration_seconds) || geom->duration_seconds < 0.0) {
          return Refused("video header inspection failed: invalid duration");
        }
        const double raw_frames = std::max(1.0, std::ceil(geom->duration_seconds * 2.0));
        if (bounds.max_video_frames > 0 &&
            raw_frames > static_cast<double>(bounds.max_video_frames)) {
          return Refused(std::format(
              "sampled video frames {:.0f} (at 2 fps for {:.2f}s) exceed max_video_frames bound {}",
              raw_frames, geom->duration_seconds, bounds.max_video_frames));
        }
        if (raw_frames > static_cast<double>(std::numeric_limits<std::uint32_t>::max())) {
          return Refused("video duration produces too many frames");
        }
        const auto frames = static_cast<std::uint32_t>(raw_frames);
        const std::uint64_t est_tokens64 =
            static_cast<std::uint64_t>(frames) * bounds.tokens_per_video_frame;
        const std::uint64_t part_tokens64 =
            std::max<std::uint64_t>(est_tokens64, vid->estimated_tokens);
        const auto est_tokens = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(part_tokens64, std::numeric_limits<std::uint32_t>::max()));

        total_media_tokens += part_tokens64;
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
