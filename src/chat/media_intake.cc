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
        auto geom = base::InspectWavHeader(parsed->bytes, bounds.max_audio_bytes,
                                           bounds.max_audio_duration_seconds);
        if (!geom.has_value()) {
          return Refused(std::format("audio header inspection failed: {}", geom.error()));
        }
        const double duration = geom->duration_seconds();
        const auto windows = std::max(1U, static_cast<std::uint32_t>(std::ceil(duration / 30.0)));
        const std::uint32_t est_tokens = windows * bounds.tokens_per_audio_window;

        total_media_tokens += est_tokens;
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
