// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// M3's bounded inference routes (D-097, D-100; docs/runtime-serving.md):
// an OpenAI-shaped POST /v1/chat/completions request read from untrusted
// bytes under fixed numeric bounds, and the JSON the route answers with.
// The full front door (client-api-baseline.md) is M5's; this is a subset of
// its Chat Completions profile, vendor-free and CPU-tested.
// Literal /v1/completions additionally accepts raw text/exact IDs and
// unfiltered target likelihoods through legacy echo and vLLM prompt scores.
//
// What a request may hold. `model`, `messages` (system, developer, user and
// assistant text; a string or an array of text parts), `max_tokens` or
// `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `min_p`,
// `n`, `prediction`, `seed`, `stop`, `stream` and `stream_options.include_usage` are honored.
// Fields this route knows but does not implement are accepted only at the
// value that means "off" (no audio) and refused otherwise, since ignoring them
// would silently answer a different question; OpenRouter's `transforms` and
// `plugins` are always refused (D-046). A documented set of metadata is
// ignored (user, metadata, prompt_cache_key, safety_identifier,
// parallel_tool_calls, store = false). Any other field, at
// the top, in a message, a text part or stream_options, is unknown: it is
// ignored (the owner's 2026-09-28 amendment of D-097), and its name, never
// its value, is counted in IgnoredFields.

#ifndef LLMP_RUNTIME_API_H_
#define LLMP_RUNTIME_API_H_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "chat/chat.h"
#include "chat/document_intake.h"
#include "chat/fim.h"
#include "chat/tool_calls.h"
#include "config/node_config.h"
#include "execution/sampling.h"
#include "runtime/intake_limits.h"
#include "runtime/moderation_verdict.h"
#include "runtime/reasoning_sig.h"
#include "runtime/retain_mode.h"
#include "scheduler/switching_policy.h"

namespace llmp::base::json {
class Value;
}  // namespace llmp::base::json

namespace llmp::runtime::api {

struct ServerVadSettings {
  double threshold = 0.5;
  std::uint32_t prefix_padding_ms = 300, silence_duration_ms = 500;
  bool create_response = true, interrupt_response = true;
};
using ServiceTier = scheduler::RequestClass;

constexpr std::string_view TierName(ServiceTier tier) {
  if (tier == ServiceTier::kRealtime) return "realtime";
  if (tier == ServiceTier::kPriority) return "priority";
  return tier == ServiceTier::kBackground ? "flex" : "default";
}

constexpr std::optional<ServiceTier> ParseServiceTier(std::string_view value) {
  if (value == "priority" || value == "scale") return ServiceTier::kPriority;
  if (value == "flex") return ServiceTier::kBackground;
  if (value == "auto" || value == "default") return ServiceTier::kInteractive;
  return std::nullopt;
}

// The intake bounds (client-api-baseline.md#shared-correctness-and-limits);
// the resource each protects is in runtime-serving.md. Only real resources
// bound a request (D-102): a body's bytes (the server's, from memory or
// [client] max_body_bytes, intake_limits.h), the parser's stack, a
// header's buffer, the model's context and vocabulary, and the types'
// ranges. Messages, content parts and stop strings have no count; their
// bytes are the body's.
inline constexpr std::size_t kMaxHeaderBytes = std::size_t{16} << 10U;  // request line + headers
inline constexpr std::size_t kMaxHeaders = 64;
inline constexpr std::size_t kMaxTargetBytes = 2048;
// The JSON parser's recursion: a stack bound, not a size bound.
inline constexpr std::size_t kMaxJsonDepth = 64;
inline constexpr std::size_t kMaxModelBytes = 64;
// max_tokens at parse: the type's; the model's usable context decides.
inline constexpr std::uint32_t kMaxTokensCeiling = 0xFFFF'FFFFU;
inline constexpr double kMaxTemperature = 2.0;
inline constexpr std::int64_t kMaxTopK = std::int64_t{1} << 31U;
// Unknown fields: names recorded per request, and a name's recorded bytes.
inline constexpr std::size_t kMaxIgnoredPerRequest = 64;
inline constexpr std::size_t kMaxIgnoredNameBytes = 64;
// The SSE comment interval, Backend::Maintain's interval while idle, and
// the Retry-After of a 429 or 503. The server's timeouts, queue and
// connection limits are its options (api_server.h), each from [client].
inline constexpr std::uint32_t kKeepaliveMs = 15'000;
inline constexpr std::uint32_t kMaintenanceMs = 250;
inline constexpr std::uint32_t kRetryAfterSeconds = 10;

// An OpenAI-shaped error: the HTTP status and the body's error object.
struct Error {
  int status = 400;
  std::string type = "invalid_request_error";
  std::string message;
  std::string param;  // empty: null
  std::string code;   // empty: null
};

enum class Role : std::uint8_t { kSystem, kUser, kAssistant, kTool };

struct Message {
  Role role = Role::kUser;                // "developer" is read as system
  chat::Content content = std::string();  // ordered parts survive intake
  std::optional<std::string> reasoning;   // an assistant's reasoning, sent back
};

// A request's stop strings, matched together (Aho-Corasick): a trie of
// their bytes with failure links, so the output's matching costs a few
// steps a byte however many stop strings there are, and duplicates and
// shared prefixes take no more room. Built once when the request is
// parsed and shared by its output; immutable.
class StopMatcher {
 public:
  // From the stop strings (each non-empty), in any order. With `charge`,
  // the tables are charged to `memory` as they grow (a node a distinct
  // prefix, so shared prefixes and duplicates cost nothing more); when a
  // growth does not fit, the bytes it needed.
  static std::expected<StopMatcher, std::uint64_t> Build(std::span<const std::string_view> stops,
                                                         RequestMemory* memory,
                                                         MemoryCharge* charge);
  static StopMatcher Build(std::span<const std::string_view> stops);
  // The bytes Build allocates for `count` stop strings of `bytes` bytes in
  // all, at most: a node a byte, grown by doubling, and its queue.
  static std::uint64_t BuildBytes(std::size_t count, std::size_t bytes);

  bool empty() const { return nodes_.size() <= 1; }
  std::size_t count() const { return count_; }      // stop strings, duplicates included
  std::size_t longest() const { return longest_; }  // the longest's bytes
  std::size_t bytes() const;                        // the tables' allocation

  // From `state` (0: nothing matched) past `byte`.
  std::uint32_t Next(std::uint32_t state, unsigned char byte) const;
  // The longest prefix of a stop string the text so far ends with.
  std::uint32_t depth(std::uint32_t state) const { return nodes_[state].depth; }
  // The longest stop string the text so far ends with (0: none).
  std::uint32_t matched(std::uint32_t state) const { return nodes_[state].out; }

 private:
  struct Node {
    std::uint32_t child = 0;    // the first child (0: none; the root is never one)
    std::uint32_t sibling = 0;  // the next child of the same parent, by byte
    std::uint32_t fail = 0;     // the longest proper suffix that is a node
    std::uint32_t depth = 0;
    std::uint32_t out = 0;  // the longest stop string ending here or along `fail`
    unsigned char byte = 0;
  };
  std::uint32_t Child(std::uint32_t node, unsigned char byte) const;

  std::vector<Node> nodes_;
  std::array<std::uint32_t, 256> root_{};  // the root's children by byte (0: none)
  std::size_t count_ = 0;
  std::size_t longest_ = 0;
};

// A model's sampling defaults (its settings, D-103): what a request that
// sends none of a field samples with.
struct SamplingDefaults {
  double temperature = 1.0;
  double top_p = 1.0;
  std::uint32_t top_k = 0;
  double min_p = 0.0;
};

// Shared neutral tool definitions and the payment made before normalization.
// Copies of ChatRequest share both; RequestBytes excludes this separately paid owner.
struct ToolOptions {
  chat::ToolRequest request;
  MemoryCharge charge;
};

enum class ResponseFormatKind : std::uint8_t {
  kText = 0,
  kJsonObject,
  kJsonSchema,
  kEbnf,
  kRegex,
};

struct StructuredOutputSpec {
  ResponseFormatKind kind = ResponseFormatKind::kText;
  // NOLINTBEGIN(readability-redundant-member-init)
  std::string schema_name = {};
  std::string canonical_schema_json = {};
  // NOLINTEND(readability-redundant-member-init)
  bool strict = true;
};

inline constexpr std::uint32_t kMaxCandidates = 16;
struct PredictionUsage {
  std::uint64_t accepted = 0;
  std::uint64_t rejected = 0;
};
inline PredictionUsage VerifyPrediction(std::span<const std::int32_t> prediction,
                                        std::span<const std::int32_t> generated) {
  PredictionUsage counts{.rejected = prediction.size()};
  for (std::size_t i = 0; i < prediction.size() && i < generated.size(); ++i) {
    if (prediction[i] == generated[i]) {
      ++counts.accepted;
      --counts.rejected;
    }
  }
  return counts;
}

class PromptTokens;
// Owned by sibling requests, accessed only by the backend driver.
struct CandidatePrefix {
  std::shared_ptr<const PromptTokens> tokens;
  std::shared_ptr<const PromptTokens> prediction;
};
struct ChatRequest {
  std::shared_ptr<CandidatePrefix> prefix = nullptr;
  std::uint32_t candidates = 1;
  std::uint32_t choice = 0;
  std::shared_ptr<const std::string> prediction = nullptr;
  std::string model;
  std::vector<Message> messages;  // chat history
  execution::SamplingModifiers modifiers = {};
  bool continue_assistant = false;
  bool add_special_tokens = false;  // /tokenize chat only
  std::optional<std::uint32_t> max_tokens;
  std::shared_ptr<const ToolOptions> tools = nullptr;
  // Each as sent; one not sent takes the model's default (Sampling).
  double temperature = 1.0;  // [0, 2]; 0 is greedy (OpenAI's default is 1)
  double top_p = 1.0;        // (0, 1]
  std::uint32_t top_k = 0;   // 0 (or -1 sent): off
  double min_p = 0.0;        // [0, 1]; 0: off
  // Which of the four the request sent (kSent* bits).
  std::uint8_t sent = 0;
  static constexpr std::uint8_t kSentTemperature = 1;
  static constexpr std::uint8_t kSentTopP = 2;
  static constexpr std::uint8_t kSentTopK = 4;
  static constexpr std::uint8_t kSentMinP = 8;
  // The request's sampling: each field it sent, else `defaults`'.
  SamplingDefaults Sampling(const SamplingDefaults& defaults) const {
    return {.temperature = (sent & kSentTemperature) != 0 ? temperature : defaults.temperature,
            .top_p = (sent & kSentTopP) != 0 ? top_p : defaults.top_p,
            .top_k = (sent & kSentTopK) != 0 ? top_k : defaults.top_k,
            .min_p = (sent & kSentMinP) != 0 ? min_p : defaults.min_p};
  }
  std::optional<std::uint64_t> seed;
  // Matched against the answer's text; shared, never copied (null: none).
  std::shared_ptr<const StopMatcher> stop;
  // Literal Completions only (vLLM's `ignore_eos`): never end at the model's
  // stop tokens, so the reply runs to max_tokens (stop strings still apply).
  bool ignore_eos = false;
  bool stream = false;
  bool include_usage = false;
  // Chat Completions `logprobs: true` (T6a-4): the `top_logprobs` count
  // (0 to 20, default 0); unset: no scores. Always unset on literal requests.
  std::optional<std::uint32_t> chat_logprobs;
  std::optional<std::string> reasoning_effort;
  std::optional<bool> enable_thinking;
  // True when Messages `thinking.type == "adaptive"` (degrades to disabled on
  // models that do not advertise a served thought channel).
  bool thinking_adaptive = false;
  // `chat_template_kwargs` as sent (chat::ParseTemplateKwargs checked its
  // types); null: none. Charged to the request's memory when parsed.
  std::shared_ptr<const base::json::Document> template_kwargs;
  std::optional<std::uint32_t> thinking_budget_tokens;
  // OpenRouter `reasoning.exclude`: suppress reasoning output while allowing internal reasoning.
  bool exclude_reasoning = false;
  // The one-byte fields below stay together (padding).
  // A transcription (/v1/audio/transcriptions, slice P4b) as a chat turn:
  // the model's own transcription instruction (its audio encoder's
  // audio.input `transcribe`) follows the turn's clip. A model that states
  // none refuses it.
  bool transcribe = false;
  ServiceTier tier = ServiceTier::kInteractive;
  // Advisory Claude Code gateway hint (D-045; M6 continuation release).
  bool context_compacted = false;
  // What the request may retain (D-148): `llmp-retain: final` or `none`;
  // absent, `auxiliary` requests retain nothing of their own (kNoRetain).
  RetainMode retain = RetainMode::kRetain;
  // OpenAI Responses `reasoning.summary` ("auto", "concise", "detailed").
  std::optional<std::string> reasoning_summary;
  // Structured output constraint (response_format / structured_outputs / output_config.format /
  // Responses text.format), validated before compilation.
  std::optional<StructuredOutputSpec> structured_output;
  // The unknown fields' names, each once, at most kMaxIgnoredPerRequest:
  // "x" at the top, "messages[].x", "messages[].content[].x",
  // "stream_options.x"; a name cut to kMaxIgnoredNameBytes at a character.
  std::vector<std::string> ignored;
  // Keyed HMAC-SHA256 principal scope derived from the HTTP request's bearer
  // token or x-api-key header (empty in local/unauthenticated mode, D-019).
  std::string principal_scope;
  // Advisory Claude Code gateway hint headers (D-045).
  std::string claude_session_id;
  std::string claude_agent_id;
  // Parsed anthropic-beta header tokens (bounded, D-045).
  std::vector<std::string> anthropic_betas;
};

// Literal /v1/completions, with one text prompt or one exact token-ID
// sequence. No chat template is applied. Token IDs never acquire a BOS.
// Score rows are bounded by the model's context (prompt plus output) and
// with their top scores by the response's bytes (the request memory's,
// intake_limits.h); top scores at parse by the
// largest vocabulary a tokenizer accepts, then by the model's own.
inline constexpr std::uint32_t kMaxTopLogprobsAtParse = std::uint32_t{1} << 22U;
// Chat Completions' `top_logprobs`: OpenAI's range, 0 to 20 (T6a-4).
inline constexpr std::int64_t kMaxChatTopLogprobs = 20;
// The response bytes a score row and each of its top scores are charged
// (twice: prompt rows can appear in both response forms), which admission
// figures before any work.
inline constexpr std::size_t kScoreRowBytes = 256;
inline constexpr std::size_t kTopScoreBytes = 128;
struct CompletionRequest {
  ChatRequest options;  // the shared model/sampling/stop controls; no messages
  std::optional<std::string> prompt;
  // Fill-in-the-middle (D-101): suffix and optional extra context files
  // (llama.cpp `/infill` `input_extra`). When `fim_required` or `suffix` is
  // set, the tokenizer must carry FIM tokens (`chat::DetectFimTokens`).
  std::optional<std::string> suffix;
  std::vector<chat::FimExtraFile> extra_files;
  bool fim_required = false;
  std::vector<std::int32_t> token_ids;
  bool echo = false;
  bool add_special_tokens = true;  // text only: tokenizer's add-BOS policy, never EOS
  bool return_tokens_as_token_ids = false;
  std::optional<std::uint32_t> logprobs;
  std::optional<std::uint32_t> prompt_logprobs;
};

struct Usage {
  ServiceTier tier = ServiceTier::kInteractive;
  PredictionUsage prediction = {};
  std::uint32_t prompt_tokens = 0;
  std::uint32_t completion_tokens = 0;
  std::uint32_t cached_tokens = 0;       // the prompt's tokens the conversation state already held
  std::uint32_t cache_write_tokens = 0;  // prompt tokens newly written to prefix/continuation cache
  std::uint32_t reasoning_tokens = 0;    // output tokens spent in reasoning
  // The response's `llmp` object's members, JSON (D-062's one top-level
  // extension object; P3a-3c's "images": each image's fit). Empty: none.
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string llmp{};
};

// ---------------------------------------------------------------- Jev / SystemOne decision API
// (D-101)

enum class SystemOneQuestionType : std::uint8_t { kNoul, kChoice, kScore };

struct SystemOneQuestion {
  std::string id;
  SystemOneQuestionType type = SystemOneQuestionType::kNoul;
  std::string prompt;
  std::optional<std::string> instructions;
  std::optional<std::string> criteria;
  std::optional<std::string> false_criteria;
  std::vector<std::string> options;
  std::vector<std::string> option_descriptions;
  std::optional<std::uint32_t> levels;
  // As sent (minimal JSON text): instructions that are not a string, and
  // each option's description ("null": none), which a decision model renders
  // as its record does (runtime/decision_record.h); noul's true and false
  // criteria likewise (empty: not given).
  std::optional<std::string> instructions_json;
  std::vector<std::string> option_json;
  std::string true_json, false_json;
};

// One of a decision request's images (upstream's `images`): its encoded
// bytes, from a base64 data URL (or raw base64) decoded at parse; its media
// type as the URL stated it. Decoded and fitted by the decision model's
// encoder (slice P1c).
struct SystemOneImage {
  std::string media_type;
  std::vector<std::uint8_t> bytes;
};

struct SystemOneAudio {
  std::string media_type;
  std::vector<std::uint8_t> bytes;
};

struct SystemOneRequest {
  std::string model;
  // The state as sent: a string's text, or (state_json) a JSON value's
  // minimal text, which a decision model renders as its record does.
  std::string state;
  bool state_json = false;
  std::vector<SystemOneQuestion> questions;
  // Its images and audio clips in order (upstream's record places images then
  // audio after the system turn's STATE line, before the state); empty: a text
  // record.
  std::vector<SystemOneImage> images;
  std::vector<SystemOneAudio> audio;
  // Optional layout override for LM-head decision models (e.g.
  // "state_sees_own_question", "state_sees_no_questions",
  // "state_sees_all_questions"). Empty uses meta/decision.json's default.
  std::optional<std::string> decision_attention_layout;
  std::vector<std::string> ignored;
};

struct SystemOneAnswer {
  std::string question_id;
  SystemOneQuestionType type = SystemOneQuestionType::kNoul;
  double confidence = 0.0;
  double top_probability = 0.0;
  std::vector<double> probabilities;
  // True when `probabilities` are already aligned with request.questions[i].options
  // (LM-head decision models). False for Clef's sorted option order.
  bool probabilities_in_request_order = false;
  std::optional<bool> noul_true;
  std::optional<double> noul_probability;  // P(true)
  std::optional<std::string> choice_answer;
  std::optional<double> score_value;
  std::vector<std::string> legend;
};

struct SystemOneResult {
  std::vector<SystemOneAnswer> answers;
  Usage usage{};
  std::string model;
};

// ---------------------------------------------------------------- OpenAI /v1/embeddings (M3.5 EMB)

enum class EmbeddingFormat : std::uint8_t { kFloat, kBase64 };

enum class TextProtocol : std::uint8_t { kOpenAI, kTei, kCohere };
enum class Truncation : std::uint8_t { kNone, kStart, kEnd };

struct RerankRequest {
  TextProtocol protocol = TextProtocol::kOpenAI;
  std::string model;
  std::string query;
  std::vector<std::string> documents;
  std::optional<std::size_t> top_n;
  bool return_documents = false;
  bool raw_scores = false;
  Truncation truncate = Truncation::kNone;
};
struct RerankResult {
  MemoryCharge charge;
  // One finite score per document in input order, raw only when requested.
  std::vector<float> scores;
  std::uint64_t prompt_tokens = 0;
  std::uint64_t search_units = 0;  // Cohere usage supplied by the backend.
};
struct ModerationRequest {
  std::string model;
  std::vector<std::string> inputs;
};
struct ModerationResult {
  MemoryCharge charge;
  std::vector<ModerationVerdict> results;
};
std::expected<RerankRequest, Error> ParseRerankRequest(std::string_view body, RequestMemory& memory,
                                                       TextProtocol protocol);
std::expected<ModerationRequest, Error> ParseModerationRequest(std::string_view body,
                                                               RequestMemory& memory);
std::uint64_t RequestBytes(const RerankRequest& request);
std::uint64_t RequestBytes(const ModerationRequest& request);
std::expected<std::string, Error> RerankJson(std::string_view id, const RerankRequest& request,
                                             const RerankResult& result);
std::expected<std::string, Error> ModerationJson(std::string_view id,
                                                 const ModerationRequest& request,
                                                 const ModerationResult& result);

enum class EmbeddingInputKind : std::uint8_t { kText, kImageUrl, kFileId };

struct EmbeddingRequest {
  TextProtocol protocol = TextProtocol::kOpenAI;
  bool normalize = true;
  Truncation truncate = Truncation::kNone;
  std::string input_type;
  bool ollama = false;
  std::string model;
  std::vector<std::string> inputs;
  // Empty for text-only requests. Otherwise one discriminant per input.
  std::vector<EmbeddingInputKind> input_kinds;
  EmbeddingFormat encoding_format = EmbeddingFormat::kFloat;
  std::optional<std::uint32_t> dimensions;
  std::vector<std::string> ignored;
};

struct EmbeddingResult {
  MemoryCharge matrix_charge;
  std::string model;
  std::vector<std::vector<float>> embeddings;
  // Nonzero for late interaction. Each input holds flattened token rows.
  std::uint32_t row_width = 0;
  std::uint32_t prompt_tokens = 0;
};

std::expected<EmbeddingRequest, Error> ParseEmbeddingRequest(
    std::string_view body, RequestMemory* memory = nullptr,
    TextProtocol protocol = TextProtocol::kOpenAI);
std::uint64_t RequestBytes(const EmbeddingRequest& request);
std::expected<std::string, Error> EmbeddingJson(std::string_view model,
                                                const EmbeddingRequest& request,
                                                const EmbeddingResult& result,
                                                std::string_view id = {},
                                                RequestMemory* memory = nullptr,
                                                MemoryCharge* serialization = nullptr);

struct SystemOneRenderedPrompt {
  std::string text;
  std::pair<std::size_t, std::size_t> state_span{0, 0};
  std::vector<std::pair<std::size_t, std::size_t>> question_spans;
  std::vector<std::vector<std::pair<std::size_t, std::size_t>>> option_spans;
};

// Scoped default model for request parsers when a request omits `model`
// (populated from `[client] default_model` by `Server::Parse::Run`).
class DefaultModelScope {
 public:
  explicit DefaultModelScope(std::string_view model);
  ~DefaultModelScope();
  DefaultModelScope(const DefaultModelScope&) = delete;
  DefaultModelScope& operator=(const DefaultModelScope&) = delete;
  DefaultModelScope(DefaultModelScope&&) = delete;
  DefaultModelScope& operator=(DefaultModelScope&&) = delete;
  static std::string_view Current();

 private:
  std::string_view prev_;
};

using SignatureModelResolver = std::function<std::string(std::string_view)>;

// Parses and checks a request body (JSON), before any model work. With
// `memory`, the parse's working set (json::ParseWorkingBytes and the
// request it builds) and the stop matcher's building are charged to it
// while they last, and a request that cannot fit is refused (413 past the
// whole pool, else 503) before the work.
std::expected<ChatRequest, Error> ParseInspectionRequest(
    std::string_view body, bool decode, std::optional<CompletionRequest>& raw,
    RequestMemory* memory, std::string_view principal_scope = {},
    const SignatureModelResolver& resolve = {});
std::expected<ChatRequest, Error> ParseChatRequest(std::string_view body,
                                                   RequestMemory* memory = nullptr,
                                                   std::string_view principal_scope = {},
                                                   const SignatureModelResolver& resolve = {});
std::expected<ChatRequest, Error> ParseMessagesRequest(std::string_view body,
                                                       RequestMemory* memory = nullptr,
                                                       bool require_max_tokens = true,
                                                       std::string_view principal_scope = {},
                                                       std::string_view session_id = {},
                                                       const SignatureModelResolver& resolve = {});
std::expected<CompletionRequest, Error> ParseCompletionRequest(std::string_view body,
                                                               RequestMemory* memory = nullptr,
                                                               bool legacy_default = true);
std::expected<SystemOneRequest, Error> ParseSystemOneRequest(std::string_view body,
                                                             RequestMemory* memory = nullptr);

// The bytes a parsed request holds (its strings, prompt IDs and stop
// matcher, by allocation), which the server charges while it lives.
std::uint64_t RequestBytes(const ChatRequest& request);
std::uint64_t RequestBytes(const CompletionRequest& request);
std::uint64_t RequestBytes(const SystemOneRequest& request);

// Numerically stable softmax and TypeSafe-published confidence calculation.
SystemOneAnswer EvaluateSystemOneQuestion(const SystemOneQuestion& question,
                                          std::span<const double> option_logits);

// Renders the canonical Clef/SystemOne joint prompt and computes exact byte spans.
SystemOneRenderedPrompt RenderSystemOnePrompt(const SystemOneRequest& request);

// ---------------------------------------------------------------- Media Generation (D-101, D-102)

using ApiError = Error;

struct ImageGenerationRequest {
  std::string model;
  std::string prompt;
  std::optional<std::string> negative_prompt;
  std::string size = "1024x1024";
  std::uint32_t adjusted_width = 1024;
  std::uint32_t adjusted_height = 1024;
  bool size_adjusted = false;
  std::string size_adjustment_log;
  std::uint32_t n = 1;
  std::uint32_t num_inference_steps = 20;
  float guidance_scale = 4.0f;
  bool has_guidance_scale = false;
  float denoising_strength = 0.75f;
  std::optional<std::uint64_t> seed;
  std::string response_format = "b64_json";
  std::string background = "auto";
  bool is_edit = false;
  std::vector<std::vector<std::uint8_t>> reference_images;
  std::optional<std::vector<std::uint8_t>> mask_image;
  std::vector<std::string> ignored;
};

struct ImageGenerationResult {
  std::int64_t created = 0;
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  bool size_adjusted = false;
  std::string size_adjustment_log;
  std::optional<std::uint64_t> seed;
  // The seed of each image (base seed + index); empty from a backend that
  // reports only `seed`.
  std::vector<std::uint64_t> seeds;
  std::vector<std::string> b64_images;
};

struct AudioSpeechRequest {
  std::string model;
  ServiceTier tier = ServiceTier::kInteractive;
  std::string input;
  std::string voice = "alloy";
  std::optional<std::string> instructions;
  // Voice cloning's reference (a WAV) and its transcript (in-context
  // cloning); refused unless the model binds the encoders (runtime/voice.h).
  std::optional<std::vector<std::uint8_t>> reference_audio;
  std::optional<std::string> reference_text;
  std::string response_format = "wav";
  float speed = 1.0f;
  bool stream = false;
  // Extensions (docs/client-api-baseline.md, speech): the language (the
  // model's names, or "auto"), the seed, and the sampling (absent: the
  // model's generation defaults; temperature 0 greedy), applied to every
  // codebook's choice, the repetition penalty to code 0's.
  std::optional<std::string> language;
  std::optional<std::uint64_t> seed;
  std::optional<float> temperature, top_p, repetition_penalty;
  std::optional<std::uint32_t> top_k;
  std::vector<std::string> ignored;

  // Offsets survive a move between the driver and the parked queue. The
  // complete request (including any cloning audio) stays charged once.
  std::size_t sentence_begin = 0, sentence_end = std::string::npos;
  void NextSentence();
  std::string_view SpeechText() const {
    return std::string_view(input).substr(sentence_begin, sentence_end - sentence_begin);
  }
  bool MoreSpeech() const { return sentence_end < input.size(); }
};

struct VideoJobRequest {
  std::string model;
  std::string prompt;
  std::optional<std::vector<std::uint8_t>> image;
  std::string size = "832x480";
  std::uint32_t adjusted_width = 832;
  std::uint32_t adjusted_height = 480;
  bool size_adjusted = false;
  std::uint32_t num_frames = 81;
  std::uint32_t fps = 24;
  std::uint32_t num_inference_steps = 30;
  bool num_inference_steps_set = false;
  float guidance_scale = 6.0f;
  std::optional<std::uint64_t> seed;
  std::vector<std::string> ignored;
};

enum class VideoJobState : std::uint8_t {
  kQueued,
  kRunning,
  kCompleted,
  kFailed,
  kCancelled,
  kExpired
};

struct VideoJobStatus {
  std::string id;
  std::string model;
  VideoJobState state = VideoJobState::kQueued;
  std::int64_t created_at = 0;
  std::int64_t completed_at = 0;
  std::int64_t expires_at = 0;
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  std::uint32_t num_frames = 0;
  std::uint32_t fps = 0;
  std::string error_message;
  bool content_available = false;
};

bool IsValidVideoJobId(std::string_view id);

class VideoJobStore {
 public:
  using ApiError = Error;
  static constexpr std::int64_t kRetentionSeconds = 3600;
  static constexpr std::size_t kDefaultMaxStoredJobs = 0;
  struct FundedContent {
    std::vector<std::byte> body;
    MemoryCharge charge;
    std::shared_ptr<const std::vector<std::byte>> shared_body;
    std::shared_ptr<MemoryCharge> shared_charge;

    std::size_t size() const noexcept {
      return body.empty() && shared_body ? shared_body->size() : body.size();
    }
    bool empty() const noexcept { return size() == 0; }
    const std::byte* data() const noexcept {
      return body.empty() && shared_body ? shared_body->data() : body.data();
    }
    std::byte operator[](std::size_t i) const noexcept { return data()[i]; }
  };

  explicit VideoJobStore(std::size_t max_stored_jobs = kDefaultMaxStoredJobs,
                         std::int64_t retention_seconds = kRetentionSeconds)
      : max_stored_jobs_(max_stored_jobs),
        retention_seconds_(retention_seconds > 0 ? retention_seconds : kRetentionSeconds) {}
  ~VideoJobStore();
  VideoJobStore(const VideoJobStore&) = delete;
  VideoJobStore& operator=(const VideoJobStore&) = delete;
  VideoJobStore(VideoJobStore&&) = delete;
  VideoJobStore& operator=(VideoJobStore&&) = delete;

  void set_max_stored_jobs(std::size_t max_jobs);
  std::size_t max_stored_jobs() const noexcept;
  void set_retention_seconds(std::int64_t retention_seconds) noexcept;
  std::int64_t retention_seconds() const noexcept;
  // When non-empty, completed MP4 results spill to owner-only files under this
  // directory instead of staying pinned in RequestMemory RAM (M3.5 P8 / MediaAPI).
  void set_spill_dir(std::filesystem::path dir);
  std::filesystem::path spill_dir() const;
  // Maximum total bytes of spilled MP4 files on disk (0 = unlimited).
  void set_spill_budget_bytes(std::uint64_t bytes) noexcept;
  std::uint64_t spill_budget_bytes() const noexcept;
  std::uint64_t spilled_bytes() const noexcept;
  std::size_t size() const noexcept;
  // The bytes the queued jobs' requests hold (their parsed bodies wait in
  // the store, not the dispatch queue), for the queue-headroom sum.
  std::uint64_t QueuedRequestBytes() const;

  std::expected<VideoJobStatus, Error> CreateJob(VideoJobRequest req, std::int64_t now_epoch_s,
                                                 std::int64_t ttl_s = 0, MemoryCharge charge = {});
  bool StartJob(std::string_view job_id, std::int64_t now_epoch_s);
  bool CompleteJob(std::string_view job_id, std::vector<std::byte> mp4_bytes,
                   std::int64_t now_epoch_s, RequestMemory* memory = nullptr);
  bool FailJob(std::string_view job_id, std::string_view error_message, std::int64_t now_epoch_s);
  bool CancelJob(std::string_view job_id, std::int64_t now_epoch_s);
  std::optional<VideoJobStatus> GetJob(std::string_view job_id, std::int64_t now_epoch_s);
  std::shared_ptr<const VideoJobRequest> GetJobRequest(std::string_view job_id) const;
  std::expected<FundedContent, Error> GetContentResult(std::string_view job_id,
                                                       std::int64_t now_epoch_s,
                                                       RequestMemory* memory = nullptr);
  std::optional<FundedContent> GetContent(std::string_view job_id, std::int64_t now_epoch_s,
                                          RequestMemory* memory = nullptr);
  bool DeleteJob(std::string_view job_id);
  std::size_t PruneExpired(std::int64_t now_epoch_s);

 private:
  struct FundedRequest {
    VideoJobRequest request;
    MemoryCharge charge;
  };
  struct Entry {
    VideoJobStatus status;
    std::int64_t ttl_s = kRetentionSeconds;
    std::shared_ptr<const FundedRequest> request;
    std::shared_ptr<const std::vector<std::byte>> content;
    std::shared_ptr<MemoryCharge> content_charge;
    std::filesystem::path spill_path;
    std::uint64_t spilled_bytes = 0;
    std::int64_t last_accessed_at = 0;
    // The entry's own bookkeeping (status, strings, the error text), charged
    // from creation to removal; empty when the job was created unfunded.
    MemoryCharge meta_charge;
  };
  static void SetErrorLocked(Entry& entry, std::string_view message);
  void RemoveSpillLocked(Entry& entry);
  void EnforceSpillBudgetLocked(std::string_view keep_id);
  std::size_t PruneExpiredLocked(std::int64_t now_epoch_s);
  void ExpireBeforeLocked(std::int64_t now_epoch_s);

  mutable std::mutex mutex_;
  std::unordered_map<std::string, Entry> jobs_;
  std::size_t max_stored_jobs_ = kDefaultMaxStoredJobs;
  std::int64_t retention_seconds_ = kRetentionSeconds;
  std::filesystem::path spill_dir_;
  std::uint64_t spill_budget_bytes_ = 0;
  std::uint64_t spilled_bytes_ = 0;
};

std::string Base64Encode(std::span<const std::uint8_t> data);

std::expected<ImageGenerationRequest, Error> ParseImageGenerationRequest(
    std::string_view body, RequestMemory* memory = nullptr, bool is_edit = false,
    std::uint32_t granule = 16, std::uint32_t max_side = 2048,
    std::uint32_t max_pixels = 2048U * 2048U);
inline std::expected<ImageGenerationRequest, Error> ParseImageGenerationRequest(
    std::string_view body, bool is_edit, std::uint32_t granule = 16, std::uint32_t max_side = 2048,
    std::uint32_t max_pixels = 2048U * 2048U) {
  return ParseImageGenerationRequest(body, nullptr, is_edit, granule, max_side, max_pixels);
}

std::expected<ImageGenerationRequest, Error> ParseSdWebUiRequest(
    std::string_view body, RequestMemory* memory = nullptr, bool is_img2img = false,
    std::string_view default_model = {}, std::uint32_t granule = 16, std::uint32_t max_side = 2048,
    std::uint32_t max_pixels = 2048U * 2048U);
inline std::expected<ImageGenerationRequest, Error> ParseSdWebUiRequest(
    std::string_view body, bool is_img2img, std::string_view default_model = {},
    std::uint32_t granule = 16, std::uint32_t max_side = 2048,
    std::uint32_t max_pixels = 2048U * 2048U) {
  return ParseSdWebUiRequest(body, nullptr, is_img2img, default_model, granule, max_side,
                             max_pixels);
}
std::expected<std::string, Error> EncodeImageAsBase64Png(std::span<const std::uint8_t> pixels,
                                                         std::uint32_t width, std::uint32_t height,
                                                         std::uint32_t channels = 3);
std::string FormatImageGenerationResponse(const ImageGenerationResult& result);
std::string FormatSdWebUiResponse(const ImageGenerationRequest& req,
                                  const ImageGenerationResult& res);

struct AudioSegment {
  std::uint32_t id = 0;
  std::uint32_t seek = 0;
  double start = 0.0;
  double end = 0.0;
  std::string text;
  std::vector<std::int64_t> tokens;
  double temperature = 0.0;
  double avg_logprob = 0.0;
  double compression_ratio = 1.0;
  double no_speech_prob = 0.0;
};

struct AudioWord {
  std::string word;
  double start = 0.0;
  double end = 0.0;
};

std::string_view SpeechMime(std::string_view format);
std::string_view SpeechFormatsJson();

struct AudioTranscriptionRequest {
  std::string model;
  ServiceTier tier = ServiceTier::kInteractive;
  // The uploaded clip, shared with the chat turn that transcribes it
  // (TranscriptionChat): never copied or re-encoded.
  std::shared_ptr<const std::vector<std::uint8_t>> audio = nullptr;
  std::optional<std::string> language;
  std::optional<std::string> prompt;
  std::string response_format = "json";
  double temperature = 0.0;
  bool stream = false;
  bool translate = false;
  bool word_times = false;
  bool segment_times = false;
  double duration_seconds = 0.0;
  std::vector<std::string> ignored;
  // Keyed HMAC-SHA256 principal scope derived from the HTTP request's bearer
  // token or x-api-key header (empty in local/unauthenticated mode, D-019).
  std::string principal_scope;
  // Advisory client priority (D-042, D-045): false = interactive (default),
  // true = background (e.g., x-claude-code-request-class: auxiliary).
  bool background_priority = false;
  // Advisory Claude Code gateway hint headers (D-045; M6 continuation release).
  bool context_compacted = false;
  std::string claude_session_id;
  std::string claude_agent_id;
  // Parsed anthropic-beta header tokens (bounded, D-045).
  std::vector<std::string> anthropic_betas;
};

struct AudioTranscriptionResult {
  std::string text;
  std::string language;
  double duration = 0.0;
  // The `llmp` response object's members (P4: "audio":[...], the clip as
  // decoded, resampled and split); empty: none.
  std::string llmp;
  std::vector<AudioSegment> segments;
  std::vector<AudioWord> words;
};

std::expected<AudioTranscriptionRequest, Error> ParseAudioTranscriptionRequest(
    std::string_view body, RequestMemory* memory = nullptr,
    std::string_view content_type = "application/json",
    const std::function<bool()>* cancelled = nullptr);
inline std::expected<AudioTranscriptionRequest, Error> ParseAudioTranscriptionRequest(
    std::string_view body, std::string_view content_type) {
  return ParseAudioTranscriptionRequest(body, nullptr, content_type);
}
std::pair<std::string, std::string> FormatAudioTranscriptionResponse(
    const AudioTranscriptionRequest& req, const AudioTranscriptionResult& res);
// The chat turn that transcribes `request`'s clip (slice P4b): the user's
// prompt, if any, then the clip, then the model's own instruction
// (ChatRequest::transcribe); greedy unless a temperature was sent, without
// thinking. It shares the clip's bytes.
ChatRequest TranscriptionChat(const AudioTranscriptionRequest& request);
// The answer a transcription returns: the completion's text without the
// whitespace around it.
std::string TranscriptText(std::string_view completion);

std::expected<AudioSpeechRequest, Error> ParseAudioSpeechRequest(std::string_view body,
                                                                 RequestMemory* memory = nullptr);
// WSOLA over mono PCM. Empty input yields empty audio. Cancellation is a separate error.
std::expected<std::vector<float>, Error> StretchSpeech(std::span<const float> samples,
                                                       std::uint32_t rate, float speed,
                                                       const std::function<bool()>& live = {});
std::expected<std::vector<std::uint8_t>, Error> EncodeAudioSpeechWav(
    std::span<const float> samples_24khz, std::uint32_t sample_rate = 24000);

std::expected<VideoJobRequest, Error> ParseVideoJobRequest(std::string_view body,
                                                           RequestMemory* memory = nullptr);
std::string FormatVideoJobStatus(const VideoJobStatus& status);

std::uint64_t RequestBytes(const ImageGenerationRequest& request);
std::uint64_t RequestBytes(const AudioTranscriptionRequest& request);
std::uint64_t RequestBytes(const AudioSpeechRequest& request);
std::uint64_t RequestBytes(const VideoJobRequest& request);

bool PayParser(RequestMemory* memory, MemoryCharge& charge, std::uint64_t bytes);
Error MemoryLimitError(
    std::string message = "request exceeds the server's parsed-request memory limit");

// The refusal for a charge of `bytes` that `memory` could not take: a 413
// when it is more than the whole pool, a 503 (retry) otherwise; `what`
// says what needed it.
Error MemoryRefusal(const RequestMemory& memory, std::uint64_t bytes, std::string_view what);

// The refusal for a PDF that could not be read (chat::PdfFailure) at `at`
// (the field's path, which prefixes the message): a 400 that says why
// (`unsupported_content_type`: encrypted, no text layer, damaged, no extractor
// in this build), a 413 `request_too_large` for a bound passed, and a 500
// `pdf_extractor_failed` when the extractor itself broke.
std::unexpected<Error> PdfRefusal(const chat::PdfFailure& failure, const std::string& at,
                                  std::string param);

// A document's parts (chat/document_intake.h) as the turn's message parts: its
// text as text parts, each page image (PNG) as an image part holding it in
// base64 (the image intake reads it like any image of the request). Charges
// `memory` for them as it goes and frees each PNG after it is encoded.
std::expected<void, Error> AppendDocumentParts(std::vector<chat::DocumentPart> parts,
                                               std::vector<chat::MessagePart>& out,
                                               RequestMemory* memory, MemoryCharge& charge,
                                               std::string_view what);

// Immutable prepared prompt IDs shared by active work and continuations.
// Their charge follows the allocation until its last owner releases it.
class PromptTokens {
 public:
  PromptTokens() = default;
  ~PromptTokens() = default;
  PromptTokens(const PromptTokens&) = delete;
  PromptTokens& operator=(const PromptTokens&) = delete;
  PromptTokens(PromptTokens&&) = delete;
  PromptTokens& operator=(PromptTokens&&) = delete;
  static std::expected<std::shared_ptr<const PromptTokens>, Error> Hold(
      std::vector<std::int32_t> tokens, RequestMemory& memory);
  const std::vector<std::int32_t>& values() const { return tokens_; }
  std::uint64_t bytes() const { return charge_.bytes(); }

 private:
  // Release backing before its payment, including on shared-owner retirement.
  MemoryCharge charge_;
  std::vector<std::int32_t> tokens_;
};

// The unknown fields requests have carried, by name (never a value;
// D-014): how often, and when first and last (Unix seconds). At most
// kMaxNames names; later new names are only counted. Thread-safe.
class IgnoredFields {
 public:
  static constexpr std::size_t kMaxNames = 256;

  // Counts a request's names; returns those never seen before (to log
  // once each).
  std::vector<std::string> Record(const std::vector<std::string>& names, std::int64_t now);
  // {"object":"list","data":[{"name","count","first_seen","last_seen"}],
  //  "unrecorded":N}, names in order.
  std::string Json() const;

 private:
  struct Entry {
    std::uint64_t count = 0;
    std::int64_t first = 0;
    std::int64_t last = 0;
  };
  mutable std::mutex mutex_;
  std::map<std::string, Entry> names_;
  std::uint64_t unrecorded_ = 0;  // occurrences of names past kMaxNames
};

// ---------------------------------------------------------------- output

enum class Finish : std::uint8_t { kStop, kLength, kToolCalls, kStopSequence };

// A reply's finish reason. A generation its allowance ended (neither it nor
// a stop string stopped it) is length; otherwise a reply that emitted tool
// calls is tool_calls, also when a stop string matched after them; else stop.
inline Finish FinishReason(bool text_stopped, bool generation_stopped, std::uint64_t tool_calls) {
  if (!text_stopped && !generation_stopped) return Finish::kLength;
  return tool_calls != 0 ? Finish::kToolCalls : Finish::kStop;
}

// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
// includers.
struct TokenLogprob {
  struct Ranked {
    std::int32_t id = 0;
    std::string token;
    double logprob = 0;
    std::uint32_t rank = 0;
    std::string raw = {};  // the token's bytes, kept for the chat route's `bytes`
  };
  std::int32_t id = 0;
  std::string token;
  std::optional<double> logprob;  // null only for the first supplied token
  std::vector<Ranked> top;
  std::size_t text_offset = 0;  // Unicode characters in the decoded text
  // The chat route's (T6a-4): the token's raw bytes (`bytes`), and the bytes
  // of text it added to the answer (an incomplete UTF-8 sequence adds none
  // until a later token completes it), which place it among the released text.
  std::string raw = {};
  std::size_t text_bytes = 0;
};
// NOLINTEND(readability-redundant-member-init)
struct LiteralResult {
  std::string prompt_text;
  std::vector<TokenLogprob> logprobs;
  std::vector<TokenLogprob> prompt_logprobs;
};

// {"error":{...}}
std::string ErrorJson(const Error& error);
// `json` (one object) with the `llmp` extension object of `members` added
// as its last key; unchanged when `members` is empty.
void AppendLlmp(std::string& json, std::string_view members);
// A single reserved serialization buffer, including JSON escaping and fixed
// numeric/envelope fields. No quoted payload or tool-list copies are built.
// `logprobs` (T6a-4): the request asked for them, these the content tokens'
// (an empty list is still `{"content":[]}`); null: `"logprobs":null`.
std::optional<std::size_t> CompletionJsonBytes(
    std::string_view id, std::string_view model, std::string_view content,
    std::optional<std::string_view> reasoning, std::span<const chat::ToolUsePart> calls = {},
    std::span<const std::string> images = {}, const std::vector<TokenLogprob>* logprobs = nullptr,
    std::optional<std::string_view> reasoning_signature = std::nullopt);
// The scored tokens as `choices[].logprobs.content` entries (token, logprob,
// bytes, top_logprobs; the top lists as the rows hold them), comma-joined
// without the array's brackets, and the bytes that takes at most.
void AppendChatLogprobEntries(std::span<const TokenLogprob> scores, std::string& out);
std::optional<std::size_t> ChatLogprobBytes(std::span<const TokenLogprob> scores);
// A non-streaming response (object "chat.completion").
std::string CompletionJson(std::string_view id, std::int64_t created, std::string_view model,
                           std::string_view content, std::optional<std::string_view> reasoning,
                           Finish finish, const Usage& usage,
                           std::span<const chat::ToolUsePart> calls = {},
                           std::span<const std::string> images = {},
                           const std::vector<TokenLogprob>* logprobs = nullptr,
                           std::optional<std::string_view> reasoning_signature = std::nullopt,
                           std::optional<std::uint32_t> choice_only = {});
std::string ChoicesJson(std::string_view id, std::int64_t created, std::string_view model,
                        std::span<const std::string> choices, const Usage& usage);
// Anthropic Messages non-streaming envelope.
std::optional<std::size_t> MessageJsonBytes(
    std::string_view id, std::string_view model, std::string_view content,
    std::span<const chat::ToolUsePart> calls = {},
    std::optional<std::string_view> reasoning = std::nullopt,
    std::optional<std::string_view> stop_sequence = std::nullopt,
    std::optional<std::string_view> reasoning_signature = std::nullopt);
std::string MessageJson(std::string_view id, std::string_view model, std::string_view content,
                        Finish finish, const Usage& usage,
                        std::span<const chat::ToolUsePart> calls = {},
                        std::optional<std::string_view> reasoning = std::nullopt,
                        std::optional<std::string_view> stop_sequence = std::nullopt,
                        std::optional<std::string_view> reasoning_signature = std::nullopt);
// Legacy OpenAI arrays and the vLLM prompt_logprobs extension. The result's
// scores come from the natural target distribution, before sampling filters.
// The body is at most `max_bytes` (the request memory's capacity).
std::expected<std::string, Error> LiteralCompletionJson(std::string_view id, std::int64_t created,
                                                        const CompletionRequest& request,
                                                        std::string_view content,
                                                        const LiteralResult& result, Finish finish,
                                                        const Usage& usage, std::size_t max_bytes);
// One streamed chunk (object "chat.completion.chunk"): a delta of the role,
// the reasoning or the content, or with `finish` the last one.
enum class Delta : std::uint8_t { kRole, kReasoning, kContent, kFinish };
// `scores`: the content delta's tokens' `logprobs.content` entries as
// AppendChatLogprobEntries makes them (T6a-4); empty: `"logprobs":null`.
std::string ChunkJson(std::string_view id, std::int64_t created, std::string_view model,
                      Delta delta, std::string_view text, Finish finish = Finish::kStop,
                      std::string_view scores = {}, std::uint32_t choice = 0,
                      ServiceTier tier = ServiceTier::kInteractive);
// OpenRouter format delta.images chunk.
std::string ImageChunkJson(std::string_view id, std::int64_t created, std::string_view model,
                           std::span<const std::string> images,
                           ServiceTier tier = ServiceTier::kInteractive);
// The usage chunk (stream_options.include_usage): empty choices.
std::string UsageChunkJson(std::string_view id, std::int64_t created, std::string_view model,
                           const Usage& usage);

// A model on the route's list (GET /v1/models, GET /api/tags, POST /api/show).
struct ModelInfo {
  std::string name;
  bool chat = true;  // false: a pipeline that is not a chat model
  std::uint32_t context = 0;
  // The most text a prompt that fits the context could render to
  // (runtime/intake_limits.h RenderBytes; 0: unknown): a request whose text
  // is longer is refused before it is queued (D-102).
  std::uint64_t render_bytes = 0;
  // NOLINTBEGIN(readability-redundant-member-init)
  // Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
  // includers.
  std::string display_name = {};
  std::string description = {};
  std::string artifact_id = {};           // immutable 64-hex artifact/composition ID (D-045/D-062)
  std::string architecture = {};          // e.g. "qwen3", "llama"
  std::string tokenizer = {};             // e.g. "BPE", "SentencePiece"
  std::string instruct_type = {};         // chat template family if known
  std::string hugging_face_id = {};       // upstream HF repo ID when known (D-046)
  std::string source_repo = {};           // upstream `<org>/<repo>` slug (M3.11)
  std::string huggingface_url = {};       // direct https://huggingface.co/<org>/<repo> URL (M3.11)
  std::string format = {};                // artifact container/format (e.g. "llmp", "gguf")
  std::string parameter_size = {};        // e.g. "8B" when known
  std::string quantization = {};          // e.g. "Q4_K_M", "BF16" when known
  std::vector<std::string> aliases = {};  // configured `[client.aliases]` targeting this model
  // NOLINTEND(readability-redundant-member-init)
  std::uint64_t resident_weight_bytes = 0;
  std::uint64_t size_bytes = 0;             // artifact weight size in bytes (0: unknown)
  std::uint32_t max_completion_tokens = 0;  // 0: defaults to context for chat models
  std::uint32_t max_slots = 0;              // concurrent slots / batch capacity (0: unknown)
  bool is_default = false;                  // true: resolves for `"model": "default"`
  SamplingDefaults default_parameters = {};
  bool has_default_parameters = false;
  bool image = false;   // true: an image generation pipeline
  bool audio = false;   // true: a chat model that takes audio (P4)
  bool speech = false;  // true: a speech synthesis pipeline
  std::vector<std::string> speech_voices = {};
  std::uint32_t speech_sample_rate = 0;
  bool transcription = false;  // true: an audio transcription pipeline
  bool translation = false;
  bool word_times = false;
  bool segment_times = false;
  bool video = false;     // true: a video generation pipeline
  bool decision = false;  // true: a schema decision (/v1/systemone) pipeline
  bool rerank = false;
  bool moderation = false;
  bool embedding = false;  // true: an embedding (/v1/embeddings) pipeline
  bool token_embeddings = false;
  bool vision = false;    // true: multimodal vision input supported
  bool tools = true;      // true: tool calling supported on chat route
  bool thinking = false;  // true: reasoning/thinking supported on chat route
  bool fim = false;       // true: tokenizer carries FIM special tokens (D-101)
};
std::string ModelJson(const ModelInfo& model, std::int64_t created);
std::string ModelsJson(const std::vector<ModelInfo>& models, std::int64_t created);
std::string AnthropicModelJson(const ModelInfo& model, std::int64_t created);
std::string AnthropicModelsJson(const std::vector<ModelInfo>& models, std::int64_t created,
                                std::optional<std::size_t> limit = std::nullopt);
// Read-only Ollama discovery payloads (D-144, D-041/D-045).
std::string OllamaVersionJson(std::string_view version);
std::string OllamaTagsJson(const std::vector<ModelInfo>& models, std::int64_t created,
                           const std::map<std::string, std::int64_t>* expiry = nullptr);
std::string OllamaShowJson(const ModelInfo& model);
std::string OllamaErrorJson(std::string_view message);
// Native D-041 machine-readable discovery document.
struct DiscoveryInfo {
  std::string_view product_version;
  std::uint32_t inference_version = 0;
  std::uint32_t reasoning_signature_version = 0;
  bool auth_required = false;
  std::uint64_t max_body_bytes = 0;
  std::size_t max_header_bytes = 0;
  std::size_t max_connections = 0;
  std::optional<std::size_t> max_queued;
  std::uint32_t request_inactivity_seconds = 0;
  std::optional<std::uint32_t> write_inactivity_seconds;
  std::uint32_t idle_timeout_seconds = 0;
  std::uint32_t keepalive_ms = 0;
};
std::string DiscoveryJson(const DiscoveryInfo& info, const std::vector<ModelInfo>& models);
// Client-aware /v1/models discovery helpers (D-045, M3.11):
inline constexpr std::string_view kClaudeLocalAliasPrefix = "claude-local-";
bool IsChatOnlyModel(const ModelInfo& model);
bool NeedsClaudeLocalAlias(std::string_view model_id);
std::string ClaudeLocalAliasFor(const ModelInfo& model);
std::vector<ModelInfo> FilterChatModels(std::span<const ModelInfo> models);
std::vector<ModelInfo> ClaudeAliasModels(std::span<const ModelInfo> models);
// Resolves a truthful `claude-local-<id>` alias back to the real `<id>` in
// `models`. Exact matches in `models` are returned unchanged; non-chat models
// and IDs already containing "claude"/"anthropic" are never aliased.
std::optional<std::string_view> ResolveClaudeLocalAlias(std::span<const ModelInfo> models,
                                                        std::string_view requested_id);
// Front-door discovery documents (M3.11; never embed raw secrets).
std::string McpServerCardJson(std::string_view base_url, std::string_view version,
                              bool auth_required, bool mcp_available, std::size_t model_count);
std::string SkillMarkdown(std::string_view base_url, std::string_view version,
                          std::span<const ModelInfo> models);
std::expected<std::string, Error> ClientConfigJson(std::string_view client,
                                                   std::string_view base_url,
                                                   std::span<const ModelInfo> models,
                                                   bool auth_required);
// Streamed literal /v1/completions chunk and usage chunk (text_completion).
std::string CompletionChunkJson(std::string_view id, std::int64_t created, std::string_view model,
                                std::string_view text, std::optional<Finish> finish = std::nullopt);
std::string CompletionUsageChunkJson(std::string_view id, std::int64_t created,
                                     std::string_view model, const Usage& usage);
std::string FormatSdModelsJson(std::span<const ModelInfo> models);
std::string FormatSdOptionsJson(std::string_view current_checkpoint);
std::expected<std::optional<std::string>, Error> ParseSdOptionsRequest(
    std::string_view body, std::span<const ModelInfo> models, RequestMemory* memory = nullptr);

// The generated text on its way out: the reasoning (before the template's
// end-of-reasoning marker) and the answer, with the request's stop strings
// matched in the answer. What might still become a stop string is held
// back until it cannot (at most the longest stop string, less a byte); the
// answer's leading whitespace after reasoning is dropped, as the chat
// command does. The stop strings are matched together, incrementally
// (StopMatcher), so the work is a few steps a byte whatever their number
// and lengths (D-102 removed their count and length caps; the body and the
// request memory bound their bytes).
class OutputText {
 public:
  // The request's shared matcher (null: no stop strings).
  explicit OutputText(std::shared_ptr<const StopMatcher> stops) : stops_(std::move(stops)) {}
  // Builds a matcher from the strings (tests, commands).
  explicit OutputText(const std::vector<std::string>& stops);

  struct Out {
    std::string reasoning;
    std::string content;
    // The chat route's scored tokens (T6a-4) whose first byte is in the text
    // released by this call (every one still held at Finish).
    std::vector<TokenLogprob> scores;
  };
  // Adds generated text; returns what may be sent now. After a stop
  // string, stopped() is true and nothing more is taken. Reasoning with
  // empty text marks a reasoning block that said nothing, so the answer's
  // leading whitespace is still dropped.
  Out Reasoning(std::string_view text);
  // `scores`: the tokens that made `text` (or, with empty text, tokens that
  // added none yet), each placed by its text_bytes after the text before it.
  Out Content(std::string_view text, std::vector<TokenLogprob> scores = {});
  // At the end: whatever was held back.
  Out Finish();
  // A tool event separates contiguous answer segments; stop strings never span it.
  Out Boundary();
  bool stopped() const { return stopped_; }
  const std::optional<std::string>& stop_sequence() const { return matched_stop_; }

 private:
  std::shared_ptr<const StopMatcher> stops_;
  std::uint32_t state_ = 0;  // the matcher's, over the answer so far
  // The unconsumed tail may begin a stop string. An emitted prefix stays
  // allocated until compacting it moves at most as many bytes as emitted.
  std::string held_;
  std::size_t held_start_ = 0;
  std::optional<std::string> matched_stop_;
  bool had_reasoning_ = false;
  bool content_started_ = false;
  bool stopped_ = false;
  // Content bytes accepted (after dropped leading whitespace), and the scored
  // tokens not yet released with their text, each with its first byte's place.
  std::size_t fed_ = 0;
  struct Placed {
    std::size_t start = 0;
    TokenLogprob score;
  };
  std::vector<Placed> placed_;
  std::vector<TokenLogprob> Release(std::size_t boundary);
};

// Report from releasing the working set in shared-machine or manual mode (D-124).
struct ReleaseReport {
  // The model that ran (empty: none), and every model that went out: the
  // running one first, then each other whose state or weights were
  // resident (co-resident placements, M6 P4), in configuration order.
  std::string evicted_model;
  std::vector<std::string> evicted_models;
  std::uint64_t spilled_bytes = 0;
  std::uint64_t reclaimed_bytes = 0;
  std::size_t released_backings = 0;
};

namespace detail {
bool ModifierField(std::string_view key);
std::expected<void, Error> ParseModifier(ChatRequest& request, std::string_view key,
                                         const base::json::Value& value);
std::expected<StructuredOutputSpec, Error> ParseConstraint(std::string_view kind,
                                                           const base::json::Value& value);

inline constexpr std::uint64_t kNameIndexEntryBytes = 64;

std::unexpected<Error> Bad(std::string message, std::string param = {}, std::string code = {});
std::string Quoted(std::string_view text);
std::optional<Error> ChargeParser(RequestMemory* memory, MemoryCharge& charge, std::uint64_t bytes,
                                  std::string_view what, std::uint64_t already_held = 0);

// The unknown fields' names a request carries (ChatRequest::ignored).
class Ignored {
 public:
  explicit Ignored(std::vector<std::string>& names) : names_(names) {}

  void Add(std::string_view prefix, std::string_view key) {
    if (names_.size() >= kMaxIgnoredPerRequest) {
      return;
    }
    std::string name(prefix);
    name += key;
    if (name.size() > kMaxIgnoredNameBytes) {
      // Cut at a character: never inside a UTF-8 sequence (the parser
      // checked the key's encoding).
      std::size_t cut = kMaxIgnoredNameBytes;
      while (cut > 0 && (static_cast<unsigned char>(name[cut]) & 0xC0U) == 0x80U) {
        --cut;
      }
      name.resize(cut);
    }
    if (std::ranges::find(names_, name) == names_.end()) {
      names_.push_back(std::move(name));
    }
  }

 private:
  std::vector<std::string>& names_;
};

std::expected<std::shared_ptr<const StopMatcher>, Error> ParseStop(const base::json::Value& v,
                                                                   RequestMemory* memory,
                                                                   MemoryCharge& charge);
std::expected<std::uint32_t, Error> ParseMaxTokens(const base::json::Value& v,
                                                   std::string_view name, std::int64_t least = 1);

}  // namespace detail

// Derives an opaque, process-ephemeral HMAC-SHA256 principal scope from a
// bearer token / API key so distinct API keys never share cross-conversation
// history (D-014, D-031, D-097). Empty `api_key` returns "" (local shared
// scope, D-019).
std::string PrincipalScopeForApiKey(std::string_view api_key);

}  // namespace llmp::runtime::api

#endif  // LLMP_RUNTIME_API_H_
