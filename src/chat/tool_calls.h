// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Generated output only: never feed rendered prompts or conversation content
// through this interpreter. Format syntax is data, independent of model identity.
#ifndef LLMP_CHAT_TOOL_CALLS_H_
#define LLMP_CHAT_TOOL_CALLS_H_

#include <bitset>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

#include "base/json.h"
#include "chat/chat.h"

namespace llmp::chat {

using ToolStatus = std::expected<void, std::string>;

enum class ToolChoiceKind { kAuto, kNone, kRequired, kNamed };
struct ToolChoice {
  ToolChoiceKind kind = ToolChoiceKind::kAuto;
  std::string name;
};

// Protocol decoders supply this neutral contract; neither route translates
// through another route's JSON. Values are copied into owned stable documents.
struct ToolDefinition {
  std::string name;
  std::string description;
  std::string parameters_json = "{}";
  // Accepted and ignored, as vLLM does: arguments are not schema-validated.
  bool strict = false;
  // The client's function object as JSON text, when the route has one. The
  // template then receives exactly the fields the client sent; otherwise the
  // fields above are normalized into one.
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string function_json = {};
};
// Conservative peak bytes to prepay before constructing the owned request.
// The caller derives limits.max_bytes from real request memory/context.
// Includes temporary parsing/escaping; excludes the caller's input. Empty
// means size overflow.
std::optional<std::size_t> ToolRequestBytes(std::span<const ToolDefinition> definitions);
struct ToolCallFormat;
// Peak bytes one request's tool-output state holds while its open call (or
// held text) is `open_bytes` raw bytes: the output parser's and the
// sampler's buffered bytes with their speculative copies, and one call's
// conversion and JSON working set when it closes. Serving funds this as the
// output grows (never from max_tokens). Empty means size overflow.
std::optional<std::size_t> ToolOutputBytes(const ToolCallFormat& format, std::size_t open_bytes);

class ToolRequest {
 public:
  // max_bytes bounds aggregate raw definition fields. Normalized envelopes
  // use the checked expansion included in ToolRequestBytes; other JSON limits
  // also apply to those envelopes.
  static std::expected<ToolRequest, std::string> Create(std::span<const ToolDefinition> definitions,
                                                        ToolChoice choice, bool parallel,
                                                        const base::json::Limits& limits);
  const ToolChoice& choice() const { return data_->choice; }
  bool parallel() const { return data_->parallel; }
  // How many definitions the request declares.
  std::size_t size() const { return data_->definitions.size(); }
  bool Declared(std::string_view name) const;
  std::size_t NameBytes() const;
  // Exact name identity in the selected grammar. Named choice checks only
  // its exposed definition; none is harmless. Caller prepays NameBytes()
  // scratch (the object scanner); JSON envelopes escape arbitrary names.
  ToolStatus ValidateNames(const ToolCallFormat& format) const;
  // Each exposed definition's name (one the output may name), in
  // declaration order (for admission checks that need the tokenizer).
  std::vector<std::string_view> ExposedNames() const;
  // Every definition's normalized bytes (TemplateTools).
  std::size_t TemplateBytes() const;
  // Checks a partial name plus its declarative terminator without allocating.
  bool NamePrefix(std::string_view prefix, std::string_view terminator) const;
  std::optional<base::json::Value> Parameter(std::string_view name, std::string_view key) const;
  // OpenAI-shaped definitions are the template contract, owned by this
  // request: every declared definition, whatever the choice (as OpenAI and
  // vLLM render them), so a conversation's rendered prefix does not change
  // when a later turn changes tool_choice. Sampling enforces the choice.
  std::vector<base::json::Value> TemplateTools() const;

 private:
  friend std::optional<std::size_t> ToolRequestBytes(std::span<const ToolDefinition> definitions);
  struct Definition {
    std::string name;
    std::shared_ptr<const base::json::Document> owner;
    std::size_t bytes = 0;
  };
  struct Data {
    ToolChoice choice;
    bool parallel = true;
    std::vector<Definition> definitions;
    // Name -> index into definitions; keys borrow definitions' names.
    std::unordered_map<std::string_view, std::size_t> index;
    std::size_t name_bytes = 0;  // the longest name (probes ask on every byte)
  };
  const Definition* Find(std::string_view name) const;
  std::shared_ptr<const Data> data_;
};

enum class ToolArguments { kJsonEnvelope, kTaggedParameters, kObjectNotation, kPythonicCalls };
struct ToolParameterHeader {
  std::string begin, name_end;
};
struct ToolCallFormat {
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string block_begin = {}, block_end = {};  // optional wrappers; inner calls stand alone
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string call_begin = {}, call_end = {};
  // Name immediately after call_begin, terminated by name_end. For an object
  // envelope, name_key/arguments_key select fields instead.
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string name_end = {};
  std::string name_key = "name", arguments_key = "arguments";
  ToolArguments arguments = ToolArguments::kJsonEnvelope;
  // Bare JSON object: call_begin/end delimit the envelope itself. Only an
  // opener at the start of the answer (after whitespace) or right after a
  // call is a candidate (as vLLM and llama.cpp); a candidate that is not a
  // call is ordinary answer text in auto mode.
  bool bare_envelope = false;
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string parameter_begin = {}, parameter_name_end = {}, parameter_end = {};
  // An optional parameter-header suffix says string or JSON explicitly.
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string string_suffix = {}, json_suffix = {};
  bool trim_wrapping_newline = false;
  bool opener_ends_reasoning = false;
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string reasoning_end = {};
  // The rendered reasoning opener. Output that starts with it opens
  // reasoning the template did not prefill (the model's own choice).
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string reasoning_begin = {};
  // Object notation: strings use this delimiter; keys may be bare. null_word
  // accepts a template's spelling in addition to JSON null.
  std::string quote = "\"", null_word = "null";
  // Alternate tagged spellings are recognized only between parameters, with
  // one exception: a call that ends with an unclosed parameter is closed by
  // the first call-end alias in that value. They never change the rendered form.
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::vector<std::string> call_end_aliases = {};
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::vector<ToolParameterHeader> parameter_aliases = {};
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::vector<std::string> call_begin_aliases = {};
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::vector<std::string> name_end_aliases = {};
  // Exact route-only stop spellings consumed by this tool protocol. Actual
  // model/EOS stops still end generation; arbitrary substrings do not qualify.
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::vector<std::string> continued_route_stops = {};
  bool strip_call_index = false;
  // Optional inline call-ID marker between tool name and name_end
  // (e.g. Mistral's "[CALL_ID]<id>[ARGS]{"). Stripped from name into call.id.
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string_view call_id_marker = {};
  // Role and channel headers the output parser consumes as structure, never
  // answer text, wherever they occur outside a call (harmony's
  // `<|start|>assistant` before each message and `<|channel|>final<|message|>`
  // before the answer).
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::vector<std::string> silent_headers = {};
  // Reasoning is a channel the chat route splits even without tools
  // (harmony's analysis channel, Inkling 2's thinking/text channels): a request
  // with no tools still runs this format's interpreter, tool calls refused (or
  // rescued if rescue_stray_calls is set) and sampling unconstrained.
  bool channel_reasoning = false;
  // Optional separator between calls inside a block (e.g. "," for Command-R 7B).
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string call_separator = {};
  // When true, call_begin only opens a call while inside block_begin/block_end.
  bool require_block = false;
  // When true on a no-tools request (tool_choice none with no declared tools),
  // stray tool-call markup is cleanly stripped instead of failing the reply.
  bool rescue_stray_calls = false;
  // When true, reasoning_begin may reopen reasoning after earlier output or
  // prior reasoning blocks (e.g. ATEM 1.5 re-entering ` to=self<|message|>`
  // after `to=commentary<|message|>`).
  bool repeat_reasoning = false;
  // Optional dynamic recipient header consumed silently outside reasoning and
  // call blocks when no whitespace/control marker occurs between prefix and
  // suffix (e.g. ATEM 1.5 ` to=<func><|message|>` before `<atem:function_calls>`).
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string recipient_prefix = {}, recipient_suffix = {};
};

// Declarations from the checked-in renderers and pinned templates, shared by
// their hash/probe registrations. No family selection in the interpreter.
const ToolCallFormat& QwenToolCalls();
const ToolCallFormat& QwenJsonToolCalls();
const ToolCallFormat& DsmlToolCalls();
const ToolCallFormat& GemmaToolCalls();
const ToolCallFormat& JsonToolCalls();
const ToolCallFormat& GlmToolCalls();
const ToolCallFormat& MistralToolCalls();
const ToolCallFormat& HarmonyToolCalls();
const ToolCallFormat& AtemToolCalls();
const ToolCallFormat& Atem15ToolCalls();
const ToolCallFormat& KimiToolCalls();
const ToolCallFormat& InklingToolCalls();
const ToolCallFormat& CommandRToolCalls();
const ToolCallFormat& Llama4ToolCalls();
const ToolCallFormat* ToolCallsForTemplate(std::string_view sha256);
// The format a chat request without tools still interprets (its reasoning
// a channel the route splits: ToolCallFormat::channel_reasoning with both
// reasoning markers), or null: the plain path, every other format's.
const ToolCallFormat* NoToolsReasoningFormat(const ToolCallFormat* format);

// The sampler binds these texts to tokenizer IDs. End-of-reasoning is the
// optional forcing boundary.
struct ToolTrigger {
  std::string begin;
  std::optional<std::string> bound;
  bool required = false;
  std::optional<std::string> name;
  bool ends_reasoning = false;
};
ToolTrigger ToolTriggerFor(const ToolCallFormat& format, const ToolRequest& request);

// The whitespace a template renders around a tool call's opener, so that a
// forced opener spells exactly what the model was trained on (and what the
// next turn re-renders): Qwen3.8 writes `</think>\n\n<tool_call>\n<function=
// NAME>\n`. Read from the template's own rendering of a probe reply (one
// call); a field the rendering does not show as whitespace stays empty, and
// empty fields force the markers alone.
struct ToolOpenerSpelling {
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string lead = {};  // before the opener at the reply's start
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string after_reasoning = {};  // before the opener right after the reasoning's end
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string inner = {};  // between a block opener and its first call
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string after_name = {};  // after a call's name end
};
ToolOpenerSpelling ToolSpellingFor(const ChatTemplate& chat_template, const ToolCallFormat& format);

struct ToolReasoningBegin {};
struct ToolReasoningEnd {};
using ToolEvent = std::variant<TextPart, ToolUsePart, ToolReasoningEnd, ToolReasoningBegin>;
enum class ToolFinish { kStop, kLength };

namespace detail {
// Copyable lexical cursors only; argument bytes remain in the interpreter's
// buffer. No member allocates: a probe copies the whole cursor.
struct ToolScan {
  std::size_t at = 0, depth = 0;
  bool quoted = false, escaped = false;
  // A tagged value's first call-end alias (raw position, its bytes): it closes
  // the call only if the value never closes before generation ends.
  std::size_t alias_at = std::string::npos, alias_bytes = 0;
};
struct ToolEnvelopeInfo {
  bool name = false, arguments = false, allowed = false;
};
struct ToolEnvelopeCursor {
  enum class Phase { kBetween, kKey, kColon, kValueStart, kValue, kStopped };
  Phase phase = Phase::kBetween;
  std::size_t at = 0, key_start = 0, value_start = 0, trim_end = 0, depth = 0;
  bool escaped = false, quoted = false, name_key = false, arguments_key = false;
  ToolEnvelopeInfo committed, projected;
};
// Object notation (GemmaToolCalls): one byte-stepped grammar validates
// sampled prefixes and converts complete calls, so they cannot disagree.
// Nesting is bounded by limits.max_depth and at most 64 levels.
struct ToolObjectCursor {
  enum class State : std::uint8_t {
    kValue,         // a value is next
    kValueOrClose,  // after '[': a value or ']'
    kKeyOrClose,    // after '{': a key or '}'
    kKey,           // after ',' in an object: a key
    kQuoteOpen,     // matching the quote delimiter that opens a string
    kBareKey,       // inside an unquoted key, up to ':'
    kColon,         // after a quoted key: ':'
    kScalar,        // inside true/false/null/null_word/number
    kQuoted,        // inside a delimiter-quoted string (raw bytes)
    kJsonString,    // inside a JSON string (quote is '"')
    kAfterValue,    // ',' or the container's close
    kDone,          // the top-level object closed
    kRejected,
  };
  State state = State::kValue;
  bool key = false;             // the open string or quote match is a key
  std::uint8_t matched = 0;     // quote delimiter bytes matched
  std::uint8_t number = 0;      // number recognizer state
  std::uint8_t words = 0;       // literal words still possible (bit per word)
  std::uint8_t escape = 0;      // JSON string escape state
  std::uint16_t word_at = 0;    // bytes into the literal words
  std::uint16_t hex = 0;        // \u escape value so far
  bool high_surrogate = false;  // a \u high surrogate needs its low half
  bool key_text = false;        // an unquoted key has non-space bytes
  std::uint32_t depth = 0;
  std::uint64_t objects = 0;  // bit d: level d is an object
  std::size_t at = 0;         // bytes stepped
};
struct ToolCursor {
  // Offsets are relative to `start`: the first unconsumed buffered byte in
  // text mode, the open call's body in call mode.
  std::size_t start = 0;
  std::size_t calls = 0, block_calls = 0;
  bool in_call = false, in_block = false;
  bool in_stray_call = false, in_list_tail = false;
  bool reasoning_active = false, reasoning_ended = false;
  bool started = false;  // any output beyond a reasoning opener was consumed
  bool content = false;  // non-space answer text was emitted
  ToolScan scan;
  unsigned tag_phase = 0;
  int tag_json = -1;
  std::size_t tag_name_end = std::string::npos, tag_header_search = 0;
  ToolEnvelopeCursor envelope;
  ToolObjectCursor object;
};
}  // namespace detail

class ToolInterpreter {
 public:
  // max_bytes bounds raw generated bytes (a consistency bound: the caller
  // funds actual growth with ToolOutputBytes). The other JSON limits bound
  // depth, values and decoded strings. No call-count or time limit.
  ToolInterpreter(ToolCallFormat format, ToolRequest request, base::json::Limits limits);
  struct Flow {
    enum Action { kContinue, kPause, kCancel } action;
    Flow(bool go) : action(go ? kContinue : kCancel) {}
    Flow(Action value) : action(value) {}
  };
  using Sink = std::function<Flow(ToolEvent)>;  // every event is accepted exactly once
  // A pause retains the unconsumed input suffix; Resume drains it before new input.
  ToolStatus Resume(const Sink& sink);
  bool paused() const { return paused_; }
  bool ended() const { return ended_; }
  // Whether appending candidate bytes keeps the output in the grammar this
  // interpreter's Push enforces: the same code runs on a copied cursor over
  // the buffered bytes plus the candidate, without emitting or copying them.
  // A false answer means Push refuses them. The one refusal it leaves to
  // Push is a call that closes but cannot be converted (its body is fixed,
  // so masking the close would only run a constrained reply to its length):
  // Push's error then starts with kClosedToolCall.
  bool Allows(std::string_view candidate) const;
  static constexpr std::string_view kClosedToolCall = "the closed tool call is invalid: ";
  void Reasoning(bool active) { cursor_.reasoning_active = active; }
  bool reasoning() const { return cursor_.reasoning_active; }
  // Whether Finish(kStop) now would succeed.
  bool CanStop() const;
  // The bytes a candidate may still add (Allows refuses a longer one).
  std::size_t room() const { return limits_.max_bytes - received_; }
  // A byte the grammar can react to: a marker's or quote's first byte,
  // structural JSON or a control character. A candidate of other bytes only
  // (and complete UTF-8) is plain.
  bool Attends(unsigned char byte) const { return attention_.test(byte); }
  // What Allows answers now for every plain candidate within room(), where
  // the grammar's state judges them all alike (answer text, reasoning, a
  // string or raw value, with nothing held back): one verdict instead of a
  // probe each. Nullopt where plain bytes still differ (a name, a scalar,
  // between parameters, a held marker prefix).
  std::optional<bool> PlainVerdict() const;
  std::optional<std::string_view> error() const {
    return error_ ? std::optional<std::string_view>(*error_) : std::nullopt;
  }
  ToolStatus Push(std::string_view generated, const Sink& sink);
  ToolStatus Finish(ToolFinish reason, const Sink& sink);
  std::size_t calls() const { return cursor_.calls; }
  // Buffered raw bytes: the open call's body or held text (ToolOutputBytes).
  std::size_t buffered() const { return pending_.size(); }

 private:
  ToolStatus Drain(bool final, const Sink& sink);
  ToolStatus Fail(std::string error);
  ToolCallFormat format_;
  ToolRequest request_;
  base::json::Limits limits_;
  std::string pending_;
  detail::ToolCursor cursor_;
  std::size_t received_ = 0;
  bool ended_ = false, busy_ = false, paused_ = false;
  std::optional<ToolFinish> finishing_;
  std::optional<std::string> error_;
  std::bitset<256> attention_;
};

// Reorder a parallel result group only when IDs prove its association. Missing
// IDs are tolerated in supplied order; they never invent a stable association.
// A duplicate/unknown supplied ID is an error. Returned parts own all payloads.
std::expected<std::vector<ToolResultPart>, std::string> OrderToolResults(
    std::span<const ToolUsePart> calls, std::span<const ToolResultPart> results);

}  // namespace llmp::chat
#endif  // LLMP_CHAT_TOOL_CALLS_H_
