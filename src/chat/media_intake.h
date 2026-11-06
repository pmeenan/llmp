// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Multimodal chat content intake (M3.5; docs/plan.md, lines 2220–2227;
// D-101, D-102): inline data URI and raw base64 decoding with remote URL
// refusal by default, pre-decode media header bounds checking (PNG, JPEG, WebP,
// WAV, MP4), 30-second audio windowing, 2 fps video frame sampling, and
// context token budget validation.

#ifndef LLMP_CHAT_MEDIA_INTAKE_H_
#define LLMP_CHAT_MEDIA_INTAKE_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "chat/chat.h"

namespace llmp::chat {

struct MediaIntakeBounds {
  bool allow_remote_urls = false;
  std::uint64_t max_image_bytes = 64ULL << 20;
  std::uint64_t max_image_pixels = 33554432ULL;
  std::uint64_t max_audio_bytes = 128ULL << 20;
  double max_audio_duration_seconds = 3600.0;
  std::uint64_t max_video_bytes = 256ULL << 20;
  std::uint32_t max_video_frames = 1024;
  std::uint32_t context_tokens = 32768;
  std::uint32_t used_prompt_tokens = 0;
  std::uint32_t image_patch_merge = 32;
  std::uint32_t tokens_per_audio_window = 750;
  std::uint32_t tokens_per_video_frame = 256;
  // A fixed-resolution encoder's rows an image (a vision LLM's encoder:
  // every image fits to its one geometry): what each image costs the
  // context, in place of the patch-grid estimate. 0: the estimate.
  std::uint32_t image_tokens = 0;
  // A dynamic-resolution encoder's rows an image of its header's size (a
  // vision LLM's encoder that fits each image to its own geometry): what
  // each image costs the context, in place of image_tokens. Empty: unused.
  std::function<std::expected<std::uint32_t, std::string>(std::uint32_t width,
                                                          std::uint32_t height)>
      image_rows{};
};

// Derives permissive default byte, pixel, duration, and frame bounds from
// available memory and remaining context tokens (context_tokens - used_prompt_tokens)
// without arbitrary item count limits (D-102).
MediaIntakeBounds DeriveMediaIntakeBounds(std::uint64_t available_memory_bytes,
                                          std::uint32_t context_tokens,
                                          std::uint32_t used_prompt_tokens = 0);

// A fixed-resolution vision encoder's intake (D-129): each image costs
// exactly `rows_per_image` of the context, and its source pixels are not
// bounded here by the context: the caller plans each decode's whole peak
// from its header (chat/image_decode.h) against the memory that holds it.
MediaIntakeBounds DeriveFixedImageIntakeBounds(std::uint64_t available_memory_bytes,
                                               std::uint32_t context_tokens,
                                               std::uint32_t rows_per_image,
                                               std::uint32_t used_prompt_tokens = 0);

struct ParsedMediaSource {
  std::string media_type;
  std::vector<std::uint8_t> bytes;
};

// Parses inline RFC 2397 data URIs ("data:[mediatype][;base64],<data>") or raw base64
// payloads, enforcing max_bytes bounds before base64 allocation/decoding, and refusing
// remote URLs (http://, https://, ftp://, file://, etc.) when allow_remote_urls is false.
std::expected<ParsedMediaSource, std::string> ParseMediaSource(std::string_view source,
                                                               std::string_view fallback_media_type,
                                                               std::uint64_t max_bytes,
                                                               bool allow_remote_urls = false);

// Walks all messages and content parts in conversation, decoding inline sources,
// validating media headers (PNG, JPEG, WebP, WAV, MP4) and geometry bounds,
// calculating encoder token costs, and enforcing the aggregate context token budget.
std::expected<std::vector<ValidatedMediaItem>, std::string> InspectAndValidateChatMedia(
    const Conversation& conversation, const MediaIntakeBounds& bounds);

}  // namespace llmp::chat

#endif  // LLMP_CHAT_MEDIA_INTAKE_H_
