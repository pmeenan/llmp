// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Chat templates (D-067 as amended 2026-10-02): a protocol-neutral
// conversation in, the exact text the model's own template renders out,
// with the control tokens the template placed marked so that the tokenizer
// never takes a control token from message content
// (tokenizer::Tokenizer::EncodeMarked).
//
// A model's template (ChatTemplate::ForText) is rendered by:
//
// 1. A native family renderer, when the template's SHA-256 is one whose
//    fixtures it passes, or when it reproduces the template's own output,
//    rendered by the interpreter, byte for byte on every conversation of
//    the family's probe corpus (probe equivalence: a whitespace-tweaked or
//    repackaged copy of a supported template is still recognized).
// 2. Otherwise the template itself, through the bounded, sandboxed
//    Jinja-subset interpreter (chat/jinja.h). Its control tokens are those
//    the template's own text placed; message content stays text.
//
// Native renderers, each byte-equal to its reference on the fixtures in
// tests/unit/data/chat (docs/tokenizer.md):
//
// - DeepSeek V4 Flash 0731, the GGUF's embedded template (Unsloth's port of
//   DeepSeek's encoding_dsv4.py): roles system, user, assistant and tool;
//   request-level tools, DSML tool calls, reasoning, `thinking` and
//   `reasoning_effort`.
// - DeepSeek V4 Flash "chat-v2", the community GGUF's embedded template
//   (antirez/deepseek-v4-gguf@f71f23d5): the same roles, tools, DSML tool
//   calls, reasoning and `thinking`; it has no reasoning effort, so any
//   `reasoning_effort` renders as none.
// - Qwen3.8, the NVFP4 checkpoint's chat_template.jinja: roles system
//   (first only), user, assistant and tool; tools with XML tool calls,
//   <think> blocks, `enable_thinking`, `reasoning_effort` and
//   `preserve_thinking`; and Unsloth's GGUF variant of it (merged leading
//   system messages, `high` effort as `xhigh`, no user query required).
// - Gemma 3, the template Unsloth's and the converted Gemma 3 GGUFs carry:
//   roles system (first, prefixed to the first user turn), user and
//   assistant (`model`) alternating, as the template requires.
// - Gemma 4, google/gemma-4-31B-it's template (2026-07-15) and the E2B/E4B
//   checkpoints': roles system, user, assistant and tool; tool declarations
//   in Gemma's notation, tool calls and the tool results after them, the
//   thought channel, `enable_thinking` and `preserve_thinking`; and
//   variants chosen by probe: Unsloth's two (string tool-call arguments
//   render) and Google's 2026-04-28 template (NVIDIA's NVFP4 checkpoints).
// - Qwen-Image 2.1's text-to-image prompt (the pinned diffusers pipeline's
//   fixed template, not a chat template): RenderQwenImagePrompt.
//
// A native renderer refuses what its template does not support (another
// role, an image, a DeepSeek task or latest_reminder, a message-level tool
// list) rather than approximating it (kUnsupported), and ChatTemplate then
// renders that case through the interpreter. Where the template raises an
// exception, rendering returns kInvalid. A native rendering is bounded as
// the interpreter's output is (Conversation::max_render_bytes, which
// serving sets for each request within the model's bound).

#ifndef LLMP_CHAT_CHAT_H_
#define LLMP_CHAT_CHAT_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "base/json.h"
#include "chat/jinja.h"
#include "tokenizer/tekken.h"
#include "tokenizer/tokenizer.h"

namespace llmp::chat {

enum class Rule : std::uint8_t {
  kUnknownTemplate,  // no renderer for this template
  kUnsupported,      // a role, content type, option or template construct not implemented
  kInvalid,          // what the template itself rejects
};

inline constexpr std::uint64_t kNoItem = std::numeric_limits<std::uint64_t>::max();

struct Error {
  Rule rule = Rule::kInvalid;
  std::string_view reason;          // static text
  std::uint64_t item = kNoItem;     // usually a message index
  std::uint32_t template_line = 0;  // where an interpreted template failed, from 1
  // A native rendering grew past the interpreter's output bound: the
  // interpreter would refuse it too, so ChatTemplate does not retry it there.
  bool bound = false;
  // The caller's cancellation stopped an interpreted rendering (its request
  // ended; jinja::Budget::cancelled).
  bool cancelled = false;

  std::string ToString() const;
};

enum class Role : std::uint8_t { kSystem, kUser, kAssistant, kTool };

// Ordered content is owned by the conversation, including tool JSON and image
// sources. Image payloads are descriptions only: text rendering never fetches them.
struct TextPart {
  std::string text;
};
struct ToolUsePart {
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string id = {};
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string name = {};
  std::string input_json;
};
struct ToolResultPart {
  std::string tool_use_id;
  std::string text;
  bool is_error = false;
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string name = {};  // legacy function-result evidence, not a synthetic ID
};
// OpenAI's image_url.detail (P3a-3c): the fit an image asks for. A
// dynamic-resolution encoder fits `low` to its processor's least budget
// (image.input's min_pixels) and `auto` and `high` to its most
// (max_pixels); a fixed-resolution encoder has one size and ignores it.
// Anthropic's image block has no such field (kAuto).
enum class ImageDetail : std::uint8_t { kAuto, kLow, kHigh };

constexpr bool ReducedDecode(ImageDetail detail, bool configured) {
  return configured || detail == ImageDetail::kLow;
}

struct ImagePart {
  std::string media_type;
  std::string source;
  std::uint32_t estimated_tokens = 0;
  ImageDetail detail = ImageDetail::kAuto;
};
struct AudioPart {
  std::string media_type;
  std::string source;
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string format = {};
  std::uint32_t estimated_tokens = 0;
  // The clip's bytes as the request already holds them (a transcription's
  // uploaded file, slice P4b), in place of `source`: shared, never
  // re-encoded. Null: `source` holds them.
  std::shared_ptr<const std::vector<std::uint8_t>> bytes = nullptr;
};
struct VideoPart {
  std::string media_type;
  std::string source;
  ImageDetail detail = ImageDetail::kAuto;
  std::uint32_t estimated_tokens = 0;
};
using MessagePart =
    std::variant<TextPart, ToolUsePart, ToolResultPart, ImagePart, AudioPart, VideoPart>;

class Content {
 public:
  Content() = default;
  Content(std::nullopt_t /*unused*/) {}
  Content(std::string text) : value_(std::optional<std::string>(std::move(text))) {}
  Content(const char* text) : Content(std::string(text)) {}
  Content(std::optional<std::string> text) : value_(std::move(text)) {}
  Content(std::vector<MessagePart> parts) : value_(std::move(parts)) {}

  // Scalar text is a template projection, not a flattening accessor. Callers
  // must project structured content before using it.
  const std::optional<std::string>& text() const { return std::get<0>(value_); }
  const std::vector<MessagePart>* parts() const { return std::get_if<1>(&value_); }
  // The same, for a caller that moves them out (the Content is then empty).
  std::optional<std::string>* mutable_text() { return std::get_if<0>(&value_); }
  std::vector<MessagePart>* mutable_parts() { return std::get_if<1>(&value_); }
  std::uint64_t PayloadBytes() const;
  std::uint64_t StorageBytes() const;
  // Extra owned storage and JSON parser working memory during projection.
  std::uint64_t ProjectionBytes() const;

 private:
  std::variant<std::optional<std::string>, std::vector<MessagePart>> value_;
};

struct ToolCall {
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string name = {};
  // The arguments as a JSON object, parsed from the client's string: what
  // vLLM and llama.cpp hand the template.
  base::json::Value arguments;
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string id = {};
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::shared_ptr<const base::json::Document> owner = {};
};

// JSON values point into documents the caller keeps alive while rendering.
struct Message {
  Role role = Role::kUser;
  Content content;
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::optional<std::string> reasoning_content = {};
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::vector<ToolCall> tool_calls = {};
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string tool_call_id = {};
  // Local association into the immediately preceding assistant's calls. Never
  // serialized as an invented persistent ID. Missing associations remain explicit.
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::optional<std::size_t> resolved_tool_call = {};
  // The only name the preceding assistant's unclaimed calls share (calls no
  // result of this group resolves to), by the index of a call that bears it;
  // absent when they have several names or none. It names a function, never
  // an occurrence: renderers that need a result's name and have neither its
  // call nor tool_result_name read it. Set on each result by ProjectContent.
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::optional<std::size_t> implied_name_call = {};
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string tool_result_name = {};
  bool tool_result_is_error = false;
  bool tool_result_normalized = false;
};

enum class MediaKind : std::uint8_t { kImage, kAudio, kVideo };

// A media item's encoded bytes, held once: decoded at intake from a part's
// source, or the part's own bytes shared with the request that holds (and
// is charged for) them, never copied (AudioPart::bytes). Read as a span;
// made implicitly from either, a vector only by moving it in (an lvalue
// does not convert: no silent copy).
class MediaBytes {
 public:
  MediaBytes() = default;
  MediaBytes(std::vector<std::uint8_t>&& bytes)
      : held_(std::make_shared<const std::vector<std::uint8_t>>(std::move(bytes))) {}
  MediaBytes(std::shared_ptr<const std::vector<std::uint8_t>> shared) : held_(std::move(shared)) {}

  const std::uint8_t* data() const { return held_ ? held_->data() : nullptr; }
  std::size_t size() const { return held_ ? held_->size() : 0; }
  bool empty() const { return size() == 0; }
  const std::uint8_t* begin() const { return data(); }
  const std::uint8_t* end() const { return data() + size(); }
  std::span<const std::uint8_t> span() const { return {data(), size()}; }
  // Whether these bytes are `shared`'s own (not a copy).
  bool Shares(const std::vector<std::uint8_t>* shared) const { return held_.get() == shared; }

 private:
  std::shared_ptr<const std::vector<std::uint8_t>> held_;
};

struct ValidatedMediaItem {
  MediaKind kind = MediaKind::kImage;
  std::string media_type;
  MediaBytes bytes;
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  double duration_seconds = 0.0;
  std::uint32_t audio_windows = 0;
  std::uint32_t video_frames = 0;
  std::uint32_t estimated_tokens = 0;
  std::uint32_t token_count = 0;
  // An image's fit (P3a-3c): the detail it asked for, the most pixels it is
  // fitted to (0: its encoder's own max_pixels) and the linear scale the
  // server applied to fit the remaining context (1: none).
  ImageDetail detail = ImageDetail::kAuto;
  std::uint64_t fit_pixels = 0;
  double fit_scale = 1.0;
  // Its key in the fit memo (runtime::FitMemo; P3a-3c), which keeps an
  // image's fit stable across its conversation's turns. An item followed by
  // an assistant reply: FitMemoKey of the conversation's digest through the
  // turn that sent it (every message and part in order; each media part by
  // its bytes' digest, each assistant message by its ReplyDigest), that
  // reply's digest, which only this conversation's later turns carry, and
  // the item's own identity (`ordinal`, `digest`), so each image of one turn
  // has its own entry. An item of the latest turn: the conversation's digest
  // through its last message, the prefix of the key its fit is remembered
  // under once the reply is known (media_intake.h).
  std::array<std::uint8_t, 32> context{};
  // Its identity in its key: its position among the conversation's media
  // parts (0-based) and its bytes' SHA-256.
  std::uint32_t ordinal = 0;
  std::array<std::uint8_t, 32> digest{};
  // In the request's latest turn: no assistant message follows it (the
  // user's or tools' new content), so its fit is chosen now.
  bool latest_turn = false;
  // A video's stream (slice P5; media::VideoHeader): its frames and their
  // rate, from which a model samples (`video_frames` then its sampled count).
  std::uint64_t video_total_frames = 0;
  double video_fps = 0;
  bool video_fps_from_timestamps = false;  // the stream stated none (media::VideoHeader)
  // Its container's stated size (media::VideoHeader): the decoder's bound and
  // its decode's memory take per axis the larger of it and width x height.
  std::uint32_t video_stated_width = 0, video_stated_height = 0;
};
using MediaItem = ValidatedMediaItem;

// The variables a request's chat_template_kwargs set beyond the named options
// below (CTK): each name a top-level variable of the template that reads it
// (ChatTemplate::ReadsVariable), its value the client's JSON. The values live
// in `documents`, shared by copies of the conversation. A conversation that
// has any renders through the template's interpreter (a native renderer
// implements none of them).
struct TemplateVariables {
  std::vector<std::shared_ptr<const base::json::Document>> documents;
  std::vector<std::pair<std::string, base::json::Value>> values;
  bool empty() const { return values.empty(); }
};

struct Conversation {
  std::vector<Message> messages;
  std::vector<base::json::Value> tools;  // each as the client sent it
  bool add_generation_prompt = true;
  bool continue_assistant = false;  // Leave the final assistant text open, preserving whitespace.
  // Template options; absent means the template's own default.
  std::optional<bool> enable_thinking;
  std::optional<std::string> reasoning_effort;
  std::optional<bool> preserve_thinking;  // Qwen3.8 and Gemma 4 read it
  TemplateVariables template_variables;   // any other kwarg the template reads
  // A rendering's most bytes (an interpreted one's at most its template's
  // jinja::Limits::max_output_bytes too), and an interpreted rendering's
  // values' (0: its template's): serving sets them from what the request is
  // charged, within the model's bound (Llm::RenderCharge, D-102).
  std::size_t max_render_bytes = jinja::Limits{}.max_output_bytes;
  std::size_t max_live_bytes = 0;
  // ProjectContent's most storage (ProjectionStorageBytes; 0: unchecked):
  // serving sets it to the projection it charged.
  std::size_t max_projection_bytes = 0;
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::vector<ValidatedMediaItem> validated_media = {};
  // A vision model's rendering of its image parts (D-129), when set: each
  // image renders as `begin`, its rows (each the placeholder `begin` again)
  // and `end`, all three the model's control tokens; rows[i] is image i's,
  // in conversation order. Unset, an image part is refused (no renderer).
  struct MediaRender {
    std::string begin;
    std::string end;
    // Optional token inserted between consecutive rows of a 2-D image grid
    // (e.g. Pixtral's `[IMG_BREAK]`), and optional placeholder token repeated
    // for each patch row when `begin` is empty (e.g. `[IMG]`). When non-empty,
    // each row of a grid is emitted as its own span with `row_break` marked
    // between adjacent rows of the same part and `end` after the final row.
    // NOLINTBEGIN(readability-redundant-member-init)
    std::string row_break = {};
    std::string placeholder = {};
    // NOLINTEND(readability-redundant-member-init)
    // One entry a span (an image, or one 30 s window of a clip), in order.
    std::vector<std::uint32_t> rows;
    // The encoder's modality: audio parts (slice P4) or image parts are
    // its media; the other kind is refused, unless `mixed`.
    bool audio = false;
    // Both kinds (AUDIO-3: a model with an image encoder and an audio
    // one): audio parts and image (and video) parts, each in its own wrap
    // (part_wraps).
    bool mixed = false;
    // The spans each media part takes, in order (a clip's windows); empty:
    // one a part.
    // NOLINTNEXTLINE(readability-redundant-member-init)
    std::vector<std::uint32_t> spans = {};
    // A part's spans in one begin/end around them all (llama.cpp mtmd's
    // clip), not each in its own.
    bool wrap_clip = false;
    // An extra begin/end around the whole part's timestamped spans
    // (Qwen3VLProcessor's chat_template + replace_video_token).
    bool wrap_outer = false;
    // Video parts are taken beside images (slice P5): each a part of its
    // frames' spans (`spans`).
    bool video = false;
    // Text before each span's `begin` (a video frame's timestamp), as
    // ordinary text, one entry a span; empty: none.
    // NOLINTNEXTLINE(readability-redundant-member-init)
    std::vector<std::string> span_text = {};
    // Each media part's own wrap, one entry a part, in order; empty: every
    // part's is begin, end and wrap_clip.
    struct Wrap {
      std::string begin;
      std::string end;
      bool wrap_clip = false;
      bool wrap_outer = false;
      bool timestamp_after = false;
      // The encoder supplies both boundary rows, with no text tokens outside them.
      bool embedded_boundaries = false;
      std::string outer_begin{}, outer_end{};
    };
    // NOLINTNEXTLINE(readability-redundant-member-init)
    std::vector<Wrap> part_wraps = {};
    std::string block_separator{};
  };
  const MediaRender* media = nullptr;
};

// The text an image part projects to before a vision model's rendering
// expands it (ChatTemplate::Render): llama.cpp mtmd's default marker
// (mtmd_default_marker), so a conversation renders as mtmd's chat path
// renders it. A conversation whose own text holds it is refused.
inline constexpr std::string_view kMediaMarker = "<__media__>";

// The shared template boundary. Text parts concatenate exactly; tools project
// to template fields with IDs preserved. Results with complete IDs are reordered;
// missing IDs retain supplied order and resolve only from unambiguous evidence.
// Error results retain status and render with an explicit "[tool error] " prefix.
// Images and unrepresentable content ordering fail before template rendering.
// Projection is linear in the conversation's messages, parts and calls.
bool HasStructuredContent(const Conversation& conversation,
                          bool extract_gemma_native_calls = false);
// With `media`, an image part (or with `audio` an audio part instead, or
// with `mixed` both) projects to kMediaMarker in its message's text (a
// multimodal model's rendering); the other kind, and every media part
// without `media`, is refused. With `extract_gemma_native_calls`, assistant
// text containing native Gemma `<|tool_call>call:...<tool_call|>` blocks is
// projected into structured tool calls (Gemma format only).
std::expected<Conversation, Error> ProjectContent(const Conversation& conversation,
                                                  bool supports_tools = true, bool media = false,
                                                  bool audio = false, bool mixed = false,
                                                  bool extract_gemma_native_calls = false);
// At most what ProjectContent's copy of a conversation and its working
// tables (parsed tool arguments, association indexes) hold: what a caller
// funds before projecting, and the bound max_projection_bytes checks.
std::uint64_t ProjectionStorageBytes(const Conversation& conversation);

using jinja::Boundary;
using jinja::BoundaryKind;

struct Rendered {
  std::string text;
  std::vector<tokenizer::SpecialSpan> specials;  // control tokens the template placed
  std::vector<Boundary> boundaries;
  // A vision model's images (Conversation::media): the index in `specials`
  // of each image's first row, in conversation order.
  std::vector<std::size_t> media;
};

// How generation stops for a template's model: its end-of-turn tokens (by
// text; the tokenizer gives their IDs).
struct StopRules {
  std::vector<std::string_view> tokens;
};

struct ToolCallFormat;

// A native renderer and the template hash its fixtures pin.
struct Template {
  std::string_view sha256;  // of the template's UTF-8 bytes, lower-case hex
  std::string_view name;
  std::expected<Rendered, Error> (*render)(const Conversation& conversation);
  StopRules stop;
  // The reasoning_effort values the renderer accepts, which probes try.
  std::span<const std::string_view> probe_efforts;
  // Probes first try the conversations where the family's template variants
  // part (Gemma 4's): unparsed tool-call arguments, a system message without
  // content, properties named like schema keys, blank content beside tool
  // results (template.cc's VariantConversations).
  bool probe_variants = false;
  // Whether structured tool parts can be projected without losing their work.
  bool supports_tools = true;
  const ToolCallFormat* tool_calls = nullptr;
  // Verified template consumes association IDs solely to recover a tool name
  // and never emits them. Render-local keys may therefore project name-only
  // evidence without asserting a stable occurrence or changing caller IDs.
  bool tool_association_name_only = false;
  std::expected<Rendered, Error> (*render_with_now)(
      const Conversation& conversation, const std::optional<jinja::CivilTime>& now) = nullptr;
  bool supports_continuation = false;
};

// The native renderer for a template hash, or nullptr.
const Template* FindTemplate(std::string_view sha256);

// The native renderer pinned to a template's exact text by its SHA-256;
// otherwise an error naming the hash. For harnesses that require a pinned
// renderer; serving chooses with ChatTemplate::ForText.
std::expected<const Template*, std::string> FindTemplateForText(std::string_view template_text);

// The native renderers, for probe recognition.
std::span<const Template> NativeTemplates();

// What a template needs from the model's tokenizer: the BOS and EOS texts
// (bos_token and eos_token, trusted) and the control tokens' texts, which
// an interpreted template's own text may place.
struct TokenFacts {
  std::optional<std::string> bos;
  std::optional<std::string> eos;
  std::vector<std::string> control;

  static TokenFacts From(const tokenizer::Tokenizer& tokenizer);
};

// How a model's template is rendered (see the top of this file).
class ChatTemplate {
 public:
  enum class How : std::uint8_t {
    kNativeByHash,   // a native renderer pinned to this exact template
    kNativeByProbe,  // a native renderer equal to this template on its probe corpus
    kInterpreted,    // the template itself, through the interpreter
  };

  // The renderer for a template's text; an error names the template's hash
  // and what the interpreter could not accept. `limits` bound its
  // interpreted renderings (serving derives their memory bounds,
  // runtime/intake_limits.h RenderBytes); max_bytes() is their output's.
  static std::expected<ChatTemplate, std::string> ForText(std::string_view template_text,
                                                          TokenFacts tokens,
                                                          const jinja::Limits& limits = {});
  // Native Mistral Tekken v15 chat template derived from `tekken.json`'s
  // `model_settings_builder` (no `chat_template.jinja` shipped).
  static std::expected<ChatTemplate, std::string> ForTekkenV15(
      const tokenizer::TekkenModelSettings& settings, TokenFacts tokens,
      const jinja::Limits& limits = {});

  ChatTemplate(ChatTemplate&&) noexcept;
  ChatTemplate& operator=(ChatTemplate&&) noexcept;
  ChatTemplate(const ChatTemplate&) = delete;
  ChatTemplate& operator=(const ChatTemplate&) = delete;
  ~ChatTemplate();

  // `now` is strftime_now's clock for an interpreted template. A case a
  // native renderer does not implement (kUnsupported, short of the output
  // bound) renders through the interpreter, from the template's own text;
  // the stop tokens stay the native renderer's. An interpreted rendering
  // has no time or work bound (D-102): `cancelled`, when given, is asked
  // as it goes (jinja::Budget::cancelled), and true ends it (an Error
  // with `cancelled`). A native rendering is linear in its conversation.
  std::expected<Rendered, Error> Render(const Conversation& conversation,
                                        const std::optional<jinja::CivilTime>& now = {},
                                        const std::function<bool()>* cancelled = nullptr) const;

  How how() const { return how_; }
  // Whether a rendering may run through the interpreter (an interpreted
  // template, or a native one's fallback).
  bool interprets() const { return program_ != nullptr; }
  // Whether the template reads the top-level variable `name` (what a
  // chat_template_kwargs entry may set); false when it has no interpreter
  // program to say.
  bool ReadsVariable(std::string_view name) const;
  // Whether this interpreted template unconditionally opens `<think>` at the
  // generation prompt without reading `enable_thinking` or `thinking`
  // (e.g. GLM-5.3); when true, `enable_thinking: false` and
  // `reasoning_effort: "none"` close the opened think tag at render time.
  bool closes_unconditional_think() const { return !unconditional_think_close_.empty(); }
  // The interpreter's live-value bound (its Limits').
  std::size_t max_live_bytes() const { return max_live_bytes_; }
  // An interpreted rendering's output bound (its Limits'); a conversation's
  // max_render_bytes may lower it.
  std::size_t max_bytes() const { return max_bytes_; }
  std::string_view sha256() const { return sha256_; }
  // The native renderer's name, or "interpreted".
  std::string_view name() const;
  // End-of-turn token texts: the native renderer's; for an interpreted
  // template, those pinned to its hash (harmony's, template.cc), else the
  // control token it places after an assistant message (the tokenizer's
  // EOS is added where the model registers).
  const std::vector<std::string>& stop() const { return stop_; }
  // Generated-output grammar only when verified with this native template.
  // An interpreted template can render tools without having a known grammar.
  const ToolCallFormat* tool_calls() const { return tool_calls_; }

 private:
  ChatTemplate() = default;
  How how_ = How::kInterpreted;
  std::string sha256_;
  const Template* native_ = nullptr;
  const ToolCallFormat* tool_calls_ = nullptr;
  std::unique_ptr<jinja::Template> program_;
  std::vector<std::string> reads_;  // program_'s ReadVariables
  TokenFacts tokens_;
  std::vector<std::string> stop_;
  std::size_t max_bytes_ = jinja::Limits{}.max_output_bytes;
  std::size_t max_live_bytes_ = jinja::Limits{}.max_live_bytes;
  // Trusted control tokens emitted for a `{"type": "image"}` part when this
  // interpreted template renders structured content lists directly (probed in
  // ForText). Empty when the template expects flattened kMediaMarker text.
  std::vector<std::string> structured_image_tokens_;
  // Closing tag (`"</think>"` or `"</think>\n"`) appended when thinking is
  // disabled on an interpreted template that unconditionally opens `<think>`
  // at the generation prompt without reading `enable_thinking`/`thinking`.
  std::string unconditional_think_close_;
  std::optional<tokenizer::TekkenModelSettings> tekken_settings_;
};

// A request's or a model's chat_template_kwargs (CTK): a JSON object, held
// as its own document. The names the runtime types are checked here: `thinking`,
// `enable_thinking` and `preserve_thinking` must be booleans, `reasoning_effort`
// one of the efforts (IsValidReasoningEffort); the variables the runtime owns
// (messages, tools, documents, add_generation_prompt, bos_token, eos_token) are
// refused; any other name takes any JSON value. Whether a template reads a
// name is the caller's check (ChatTemplate::ReadsVariable). The error is the
// client's message, naming the entry; `text` is the object as written.
std::expected<std::shared_ptr<const base::json::Document>, std::string> ParseTemplateKwargs(
    std::string_view text, std::size_t max_depth);
// The same for an object already parsed (copied into its own document).
std::expected<std::shared_ptr<const base::json::Document>, std::string> CopyTemplateKwargs(
    base::json::Value object, std::size_t max_depth);

// Why a chat_template_kwargs entry was refused: the client's message, and the
// entry's name; `internal`: the model's own configured default is invalid.
struct TemplateKwargsError {
  std::string message;
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string name = {};
  bool internal = false;
};

// Sets a conversation's template options from chat_template_kwargs: the
// model's configured defaults (a JSON object's text, "": none) and the
// request's entries (null: none) over them name by name. Each name must be a
// variable `tmpl` reads (ChatTemplate::ReadsVariable), else the entry is
// refused, never ignored. `thinking` and `enable_thinking` are one option (a
// template reads either); given different values, both are passed as sent
// (`thinking` wins in DeepSeek's). They, reasoning_effort
// (also accepted by `effort_ok`) and preserve_thinking set the conversation's
// fields, which the native renderers read; any other name is kept in
// Conversation::template_variables, as sent.
std::expected<void, TemplateKwargsError> ApplyTemplateKwargs(
    const ChatTemplate& tmpl, std::string_view defaults,
    const std::shared_ptr<const base::json::Document>& request,
    const std::function<bool(std::string_view)>& effort_ok, std::size_t max_depth,
    Conversation& conversation);

// The interpreter's rendering of a conversation, with the specials its
// template text placed and the generation prompt's boundary where the
// rendering without it is a prefix of the rendering with it.
// `budget` lowers the interpreter's bounds (probes use it).
std::expected<Rendered, Error> RenderInterpreted(const jinja::Template& program,
                                                 const Conversation& conversation,
                                                 const TokenFacts& tokens,
                                                 const std::optional<jinja::CivilTime>& now,
                                                 jinja::Budget budget = {},
                                                 bool tool_association_name_only = false);

// All of one registration's probes: a heuristic with its own fixed basis
// (what one rendering's former bounds were, about 6 s of a GB10 core),
// since renderings themselves are no longer capped (D-102).
inline constexpr jinja::Usage kProbePool{.steps = 50'000'000,
                                         .work_bytes = std::uint64_t{2} << 30U};

// A native renderer's output equals the template's own on the family's
// probe corpus (docs/tokenizer.md): the evidence for How::kNativeByProbe.
// Probes draw on one pool, kProbePool: `spent` (its own when null) carries
// what earlier probes used, across families; once it is spent the template
// is no family's.
bool ProbeEquivalent(const Template& native, const jinja::Template& program,
                     const TokenFacts& tokens, jinja::Usage* spent = nullptr);

std::expected<Rendered, Error> RenderDeepSeekV4(const Conversation& conversation);
std::expected<Rendered, Error> RenderDeepSeekV4ChatV2(const Conversation& conversation);
std::expected<Rendered, Error> RenderQwen38(const Conversation& conversation);
std::expected<Rendered, Error> RenderQwen38Unsloth(const Conversation& conversation);
std::expected<Rendered, Error> RenderGemma3(const Conversation& conversation);
std::expected<Rendered, Error> RenderGemma4(const Conversation& conversation);
std::expected<Rendered, Error> RenderGemma4E(const Conversation& conversation);
std::expected<Rendered, Error> RenderGemma4Unsloth(const Conversation& conversation);
std::expected<Rendered, Error> RenderGemma4EUnsloth(const Conversation& conversation);
std::expected<Rendered, Error> RenderGemma4April(const Conversation& conversation);
std::expected<Rendered, Error> RenderMistralV15(const Conversation& conversation);
std::expected<Rendered, Error> RenderMistralV15(const Conversation& conversation,
                                                const tokenizer::TekkenModelSettings& settings);
std::expected<Rendered, Error> RenderMuseGlimmer15(const Conversation& conversation);
std::expected<Rendered, Error> RenderMuseGlimmer15(const Conversation& conversation,
                                                   const std::optional<jinja::CivilTime>& now);

// Returns true when every assistant tool call in `conversation` (whether given
// as structured `tool_calls` or native `<|tool_call>call:NAME{...}<tool_call|>`
// text) has a corresponding `Role::kTool` response message.
bool GemmaToolCallsHaveTypedResponses(const Conversation& conversation);

// Orders reasoning_effort values ("none" < "minimal" < "low" < "medium" <
// "high" < "xhigh" < "max"). Returns std::nullopt for unrecognized strings.
constexpr std::optional<int> ReasoningEffortRank(std::string_view effort) noexcept {
  if (effort == "none") return 0;
  if (effort == "minimal") return 1;
  if (effort == "low") return 2;
  if (effort == "medium") return 3;
  if (effort == "high") return 4;
  if (effort == "xhigh") return 5;
  if (effort == "max") return 6;
  return std::nullopt;
}

constexpr bool IsValidReasoningEffort(std::string_view effort) noexcept {
  return ReasoningEffortRank(effort).has_value();
}

// Image prompts return a renderer-authored special-span index at the end
// of the dropped system prefix. Encode the complete rendering once with
// EncodeMarked(span_tokens): span_tokens[drop_span] is the exact token count
// to drop, under that encoding's normalization/splitting policy.
struct ImagePrompt {
  Rendered rendered;
  std::size_t drop_span = 0;
};
// The native image renderer's exact output bytes (empty becomes one space).
// No escaping is performed. Saturates on overflow; fund output, tokenization
// and span-token indexes before rendering. Every registered renderer honors it.
std::uint64_t ImagePromptBytesBound(std::size_t n);
std::uint64_t ImageEditPromptBytesBound(std::size_t prompt_bytes, std::size_t image_count);
std::expected<ImagePrompt, Error> RenderQwenImagePrompt(std::string_view prompt);
std::expected<ImagePrompt, Error> RenderQwenImageEditPrompt(std::string_view prompt,
                                                            std::size_t image_count);
std::expected<ImagePrompt, Error> RenderFlux2KleinPrompt(std::string_view prompt);
std::expected<ImagePrompt, Error> RenderIdeogram4Prompt(std::string_view prompt);
std::expected<ImagePrompt, Error> RenderLtx25Prompt(std::string_view prompt);

using ImagePromptRenderer = std::expected<ImagePrompt, Error> (*)(std::string_view prompt);
using ImageEditPromptRenderer = std::expected<ImagePrompt, Error> (*)(std::string_view prompt,
                                                                      std::size_t image_count);
ImagePromptRenderer FindImagePromptRenderer(std::string_view name);
ImageEditPromptRenderer FindImageEditPromptRenderer(std::string_view name);

// Python's str.strip(): the characters str.isspace() accepts, which
// Jinja's `trim` removes.
std::string_view PythonStrip(std::string_view text);

// Token IDs for stop texts; an error names the first missing one.
std::expected<std::vector<tokenizer::TokenId>, Error> StopTokens(
    const StopRules& rules, const tokenizer::Tokenizer& tokenizer);
std::expected<std::vector<tokenizer::TokenId>, Error> StopTokens(
    const std::vector<std::string>& texts, const tokenizer::Tokenizer& tokenizer);

}  // namespace llmp::chat

#endif  // LLMP_CHAT_CHAT_H_
