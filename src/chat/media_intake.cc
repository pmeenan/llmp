// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "chat/media_intake.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "base/json.h"
#include "base/media.h"
#include "base/sha256.h"
#include "chat/audio.h"
#include "chat/image_decode.h"
#include "chat/media_decode.h"

namespace llmp::chat {

base::Sha256Digest VisualDigest(std::span<const std::uint8_t> bytes, ImageDetail detail,
                                bool reduced) {
  const std::array<std::uint8_t, 2> mode{static_cast<std::uint8_t>(detail),
                                         static_cast<std::uint8_t>(reduced)};
  return base::Sha256()
      .Update(std::as_bytes(std::span(mode)))
      .Update(std::as_bytes(bytes))
      .Finish();
}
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
      // Parameters (";charset=utf-8") may precede the ";base64" marker.
      const auto encoding = header.substr(header.rfind(';') + 1);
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

namespace {

// One length-prefixed, tagged field of a running digest.
void Field(base::Sha256& running, char tag, std::string_view text) {
  const std::uint64_t size = text.size();
  std::array<std::uint8_t, 9> head{static_cast<std::uint8_t>(tag)};
  for (std::size_t i = 0; i < 8; ++i) head[1 + i] = static_cast<std::uint8_t>(size >> (8 * i));
  running.Update(std::as_bytes(std::span(head)));
  running.Update(text);
}

std::string_view Bytes(const std::array<std::uint8_t, 32>& digest) {
  return {reinterpret_cast<const char*>(digest.data()), digest.size()};
}

// A tool call's arguments in the reply digest's canonical form (N3), so a
// client that re-serializes them replays the same digest: RFC 8259 text
// without whitespace, each object's members sorted by key (bytewise), and
// each number by its value as JavaScript's JSON.stringify writes it after
// JSON.parse (1, 1.0 and 1e0 alike; -0 as 0): an integer that fits in 64
// signed bits as its digits, any other integral value below 2^63 likewise,
// anything else as its shortest round-trip double (out of range: null).
// Recursive: a parsed document's depth is bounded (base::json::Limits).
void AppendCanonicalJson(base::json::Value value, std::string& out) {
  using base::json::Kind;
  switch (value.kind()) {
    case Kind::kNull:
      out += "null";
      return;
    case Kind::kTrue:
      out += "true";
      return;
    case Kind::kFalse:
      out += "false";
      return;
    case Kind::kNumber: {
      if (const auto i = value.is_integer() ? value.int64() : std::nullopt) {
        out += std::to_string(*i);
        return;
      }
      const double x = value.float64().value_or(HUGE_VAL);
      if (!std::isfinite(x)) {
        out += "null";
        return;
      }
      constexpr double kInt64Bound = 9223372036854775808.0;  // 2^63
      if (x == std::trunc(x) && std::fabs(x) < kInt64Bound) {
        out += std::to_string(static_cast<std::int64_t>(x));
        return;
      }
      std::array<char, 32> text{};
      const auto written = std::to_chars(text.data(), text.data() + text.size(), x);
      out.append(text.data(), written.ptr);
      return;
    }
    case Kind::kString:
      base::json::AppendQuoted(value.string(), out);
      return;
    case Kind::kArray:
      out += '[';
      for (std::size_t i = 0; i < value.size(); ++i) {
        if (i != 0) out += ',';
        AppendCanonicalJson(value.at(i), out);
      }
      out += ']';
      return;
    case Kind::kObject: {
      std::vector<std::size_t> order(value.size());
      for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
      std::ranges::stable_sort(
          order, [&](std::size_t a, std::size_t b) { return value.key(a) < value.key(b); });
      out += '{';
      for (std::size_t n = 0; n < order.size(); ++n) {
        if (n != 0) out += ',';
        base::json::AppendQuoted(value.key(order[n]), out);
        out += ':';
        AppendCanonicalJson(value.member(order[n]), out);
      }
      out += '}';
      return;
    }
  }
}

// Each media item's context digest (ValidatedMediaItem::context): one
// running SHA-256 over the conversation's content in order (each field
// tagged and length-prefixed; an assistant message by its ReplyDigest), read
// as each media part is passed. An image followed by an assistant reply is
// keyed by the conversation through the turn that sent it and that reply
// and its own ordinal and bytes' digest (FitMemoKey, at the reply); one in
// the latest turn (no reply follows it yet) by the conversation's digest
// through its last message, the prefix its key takes once the reply is
// known. Items are in the conversation's order of media parts.
void DigestMediaContext(const Conversation& conversation, std::vector<ValidatedMediaItem>& items,
                        bool reduced_decode) {
  base::Sha256 running;
  const auto field = [&running](char tag, std::string_view text) { Field(running, tag, text); };
  std::size_t next = 0;
  std::vector<std::size_t> awaiting;  // items whose turn no reply has followed yet
  const auto media = [&](char tag, std::uint8_t detail) {
    if (next >= items.size()) return;
    auto& item = items[next];
    item.ordinal = static_cast<std::uint32_t>(next);
    item.digest = base::Sha256().Update(std::as_bytes(item.bytes.span())).Finish();
    awaiting.push_back(next++);
    field(tag, Bytes(item.digest));
    field('d', std::string_view(reinterpret_cast<const char*>(&detail), 1));
  };
  for (const Message& message : conversation.messages) {
    // The open prefix belongs to the reply hashed at delivery.
    if (conversation.continue_assistant && &message == &conversation.messages.back() &&
        message.role == Role::kAssistant)
      break;
    const bool reply = message.role == Role::kAssistant;
    std::array<std::uint8_t, 32> replied{};
    if (reply) {
      // The reply that followed the awaiting images' turn: their keys.
      replied = ReplyDigestOf(message);
      const auto prefix = base::Sha256(running).Finish();
      for (const std::size_t i : awaiting) {
        items[i].context = FitMemoKey(prefix, replied, items[i].ordinal, items[i].digest);
        items[i].latest_turn = false;
      }
      awaiting.clear();
    }
    field('r', std::string(1, static_cast<char>(message.role)));
    if (reply) field('A', Bytes(replied));
    if (const auto* parts = message.content.parts()) {
      for (const MessagePart& part : *parts) {
        if (const auto* image = std::get_if<ImagePart>(&part)) {
          media('I', static_cast<std::uint8_t>(image->detail));
          field('R', ReducedDecode(image->detail, reduced_decode) ? "1" : "0");
        } else if (std::holds_alternative<AudioPart>(part)) {
          media('A', 0);
        } else if (const auto* video = std::get_if<VideoPart>(&part)) {
          media('V', static_cast<std::uint8_t>(video->detail));
        } else if (reply) {
          continue;  // its text and tool calls are in its ReplyDigest
        } else if (const auto* text = std::get_if<TextPart>(&part)) {
          field('t', text->text);
        } else if (const auto* use = std::get_if<ToolUsePart>(&part)) {
          field('u', use->id);
          field('n', use->name);
          field('i', use->input_json);
        } else if (const auto* result = std::get_if<ToolResultPart>(&part)) {
          field('o', result->tool_use_id);
          field('t', result->text);
          field('e', result->is_error ? "1" : "0");
          field('n', result->name);
        }
      }
    } else if (const auto& text = message.content.text(); text && !reply) {
      field('t', *text);
    }
    if (!reply) {
      if (const auto& reasoning = message.reasoning_content; reasoning) field('R', *reasoning);
      for (const ToolCall& call : message.tool_calls) {
        field('c', call.name);
        field('C', call.id);
        std::string arguments;
        AppendCanonicalJson(call.arguments, arguments);
        field('a', arguments);
      }
    }
    field('k', message.tool_call_id);
    field('.', {});
  }
  // The latest turn's images: the conversation's digest through its end.
  const auto prefix = base::Sha256(running).Finish();
  for (const std::size_t i : awaiting) {
    items[i].context = prefix;
    items[i].latest_turn = true;
  }
}

// A field of the reply's tool calls: its length, then its bytes.
void Framed(base::Sha256& digest, std::string_view text) {
  const std::uint64_t size = text.size();
  std::array<std::uint8_t, 8> head{};
  for (std::size_t i = 0; i < 8; ++i) head[i] = static_cast<std::uint8_t>(size >> (8 * i));
  digest.Update(std::as_bytes(std::span(head)));
  digest.Update(text);
}

}  // namespace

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
        // Its size as shown (its EXIF orientation applied, as the
        // reference's load_image turns it upright): what it is fitted from.
        auto geom = InspectImage(parsed->bytes, bounds.max_image_bytes, bounds.max_image_pixels);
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
          auto rows = bounds.image_rows(geom->width, geom->height, img->detail);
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
            .detail = img->detail,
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
        // A clip the request already holds (AudioPart::bytes) is shared,
        // not copied, and needs no more memory (no byte bound); a source is
        // decoded once, within the bound.
        std::string media_type = fallback;
        MediaBytes clip(aud->bytes);
        const std::uint64_t most_bytes = aud->bytes != nullptr ? 0 : bounds.max_audio_bytes;
        if (aud->bytes == nullptr) {
          auto parsed = ParseMediaSource(aud->source, fallback, bounds.max_audio_bytes,
                                         bounds.allow_remote_urls);
          if (!parsed.has_value()) {
            return Refused(std::format("audio intake failed: {}", parsed.error()));
          }
          media_type = std::move(parsed->media_type);
          clip = std::move(parsed->bytes);
        }
        if (most_bytes != 0 && clip.size() > most_bytes) {
          return Refused("audio intake failed: the clip is larger than the memory that holds it");
        }
        double duration = 0.0;
        if (!media::SniffAudio(clip.span()).empty()) {
          // MediaIn: a compressed clip, counted exactly through FFmpeg
          // within the duration bound (refused by name in the core profile).
          // Counted within the memory that would hold its samples (mono and
          // resampled floats), D-102.
          const std::uint64_t memory = most_bytes != 0 ? most_bytes : bounds.max_audio_bytes;
          auto header = InspectAudio(clip.span(), bounds.max_audio_duration_seconds,
                                     std::max<std::uint64_t>(memory / (2 * sizeof(float)), 1));
          if (!header.has_value()) {
            return Refused(std::format("audio header inspection failed: {}", header.error()));
          }
          duration = static_cast<double>(header->frames) / header->rate;
        } else {
          auto geom =
              base::InspectAudioHeader(clip.span(), most_bytes, bounds.max_audio_duration_seconds);
          if (!geom.has_value()) {
            return Refused(std::format("audio header inspection failed: {}", geom.error()));
          }
          duration = geom->duration_seconds();
        }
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
            .media_type = std::move(media_type),
            .bytes = std::move(clip),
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
        // The stream's header through the media module (slice P5; its first
        // frame decoded for its cropped size, P5b): its frame size within
        // the pixels a decode may hold, its
        // frames at most one a byte (a packet holds at least one), counted
        // where the container states none. Which frames a model sees is
        // its own sampling's (chat/video_sample.h), made by serving.
        auto geom = media::InspectVideo(
            parsed->bytes, {.max_pixels = bounds.max_video_pixels,
                            .hold = bounds.video_hold,
                            .max_frames = std::max<std::uint64_t>(parsed->bytes.size(), 1),
                            .cancelled = bounds.cancelled});
        if (!geom.has_value()) {
          return Refused(std::format("video header inspection failed: {}", geom.error()));
        }
        const auto frames = static_cast<std::uint32_t>(std::min<std::uint64_t>(
            geom->frames, bounds.max_video_frames > 0 ? bounds.max_video_frames : geom->frames));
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
            .detail = vid->detail,
            .video_total_frames = geom->frames,
            .video_fps = geom->fps,
            .video_fps_from_timestamps = geom->fps_from_timestamps,
            .video_stated_width = geom->stated_width,
            .video_stated_height = geom->stated_height,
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

  DigestMediaContext(conversation, items, bounds.image_reduced_decode);
  return items;
}

ReplyDigest& ReplyDigest::Text(std::string_view piece) {
  text_.Update(piece);
  return *this;
}

ReplyDigest& ReplyDigest::ToolCall(std::string_view name, const base::json::Value& arguments) {
  std::string canonical;
  AppendCanonicalJson(arguments, canonical);
  Framed(tools_, name);
  Framed(tools_, "j");
  Framed(tools_, canonical);
  return *this;
}

ReplyDigest& ReplyDigest::ToolCall(std::string_view name, std::string_view arguments_json) {
  if (auto parsed = base::json::Parse(arguments_json)) return ToolCall(name, parsed->root());
  Framed(tools_, name);
  Framed(tools_, "r");
  Framed(tools_, arguments_json);
  return *this;
}

std::array<std::uint8_t, 32> ReplyDigest::Finish() const {
  const auto text = base::Sha256(text_).Finish();
  const auto tools = base::Sha256(tools_).Finish();
  base::Sha256 both;
  both.Update(Bytes(text));
  both.Update(Bytes(tools));
  return both.Finish();
}

std::array<std::uint8_t, 32> ReplyDigestOf(const Message& message) {
  ReplyDigest digest;
  if (const auto* parts = message.content.parts()) {
    for (const MessagePart& part : *parts) {
      if (const auto* text = std::get_if<TextPart>(&part)) {
        digest.Text(text->text);
      } else if (const auto* use = std::get_if<ToolUsePart>(&part)) {
        digest.ToolCall(use->name, use->input_json);
      }
    }
  } else if (const auto& text = message.content.text()) {
    digest.Text(*text);
  }
  for (const ToolCall& call : message.tool_calls) digest.ToolCall(call.name, call.arguments);
  return digest.Finish();
}

std::array<std::uint8_t, 32> FitMemoKey(const std::array<std::uint8_t, 32>& prefix,
                                        const std::array<std::uint8_t, 32>& reply,
                                        std::uint32_t ordinal,
                                        const std::array<std::uint8_t, 32>& digest) {
  base::Sha256 key;
  Field(key, 'P', Bytes(prefix));
  Field(key, 'A', Bytes(reply));
  std::array<std::uint8_t, 4> at{};
  for (std::size_t i = 0; i < at.size(); ++i) at[i] = static_cast<std::uint8_t>(ordinal >> (8 * i));
  Field(key, 'O', {reinterpret_cast<const char*>(at.data()), at.size()});
  Field(key, 'M', Bytes(digest));
  return key.Finish();
}

}  // namespace llmp::chat
