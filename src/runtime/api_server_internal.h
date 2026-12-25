// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
// Private connection, channel and exchange state shared by the API I/O and
// driver units. Public API declarations remain in api_server.h.
#ifndef LLMP_RUNTIME_API_SERVER_INTERNAL_H_
#define LLMP_RUNTIME_API_SERVER_INTERNAL_H_
#include <sys/socket.h>

#include <array>
#include <charconv>
#include <deque>
#include <format>
#include <utility>

#include "base/surface_versions.h"
#include "platform/memory_pressure.h"
#include "runtime/api_files.h"
#include "runtime/api_fim.h"
#include "runtime/api_gemini.h"
#include "runtime/api_responses.h"
#include "runtime/api_server.h"
#include "runtime/api_wire.h"
#include "runtime/silero_vad.h"
#include "runtime/stream_encoder.h"
namespace llmp::runtime::api {
namespace server_detail {
inline constexpr std::string_view kJson = "application/json";
inline constexpr std::string_view kContinue = "HTTP/1.1 100 Continue\r\n\r\n";
// Event-loop tags beside connection IDs (which count up from 1).
inline constexpr std::uint64_t kListenerTag = std::uint64_t{1} << 56U;
inline constexpr std::uint64_t kStopTag = std::uint64_t{2} << 56U;
inline constexpr std::uint64_t kWakeTag = std::uint64_t{3} << 56U;
// A closing connection's last reads, so a response is not lost to a reset.
inline constexpr auto kLinger = std::chrono::milliseconds(200);
inline constexpr std::size_t kLingerBytes = std::size_t{1} << 20U;
// Accepting pauses this long when the process is out of descriptors.
inline constexpr auto kAcceptPause = std::chrono::milliseconds(100);
// How long a stopping server lets responses finish going out.
inline constexpr auto kDrain = std::chrono::seconds(1);
inline constexpr std::size_t kReadChunk = 65536;
// Sent to an HTTP/1.1 client whose input side closed while its
// non-streaming response is being made: a client that half-closed must
// accept an interim response (RFC 9110, section 15.2), though Python's
// http.client takes any 1xx but 100 as the final one (and undici fails on
// an unasked 100); one that closed entirely answers with a reset, which
// ends the request as a disconnect.
inline constexpr std::string_view kProcessing = "HTTP/1.1 102 Processing\r\n\r\n";
// A body's buffer grows by doubling from this, charged as it grows.
inline constexpr std::size_t kFirstBodyBytes = std::size_t{64} << 10U;
// How often a body waiting for the request memory tries again (a check of
// the pool's epoch, not a parse), and how often the parse thread looks.
inline constexpr auto kMemoryRetry = std::chrono::milliseconds(50);
inline constexpr auto kParseRetryPoll = std::chrono::milliseconds(50);
// A request that held this much of the request memory gives the C
// library's free heap back to the system when it ends (D-102): a large
// parse leaves many small allocations freed.
inline constexpr std::uint64_t kTrimAfterBytes = std::uint64_t{16} << 20U;
// Consecutive pauses with no paused member before the cohort is a fault
// (a member's reader may resume between the backend's look and the
// server's: that pass only resumes).
inline constexpr int kMaxEmptyPauses = 16;

void Release(std::string& buffer);
Error Refusal(int status, std::string message, std::string code = {});
Error Unresponsive();
Error Stalled(Clock::duration idle);
bool Readable(int fd);
std::string RequestId();
double Seconds(Clock::duration duration);
bool PeerIsLoopback(const sockaddr_storage& peer);

// Segmented output queue for Server::Channel and Server::Connection.
// Appending or reserving new capacity adds a fresh chunk instead of doubling
// and copying already-queued bytes, so queued output never causes an old+new
// reallocation spike.
class OutputQueue {
 public:
  static constexpr std::size_t kMinChunkCapacity = 4096;
  // Upper bound on allocator metadata + NUL terminator rounding per new chunk.
  static constexpr std::uint64_t kChunkAllocOverhead = 64;

  OutputQueue() = default;
  OutputQueue(const OutputQueue&) = delete;
  OutputQueue& operator=(const OutputQueue&) = delete;
  OutputQueue(OutputQueue&& other) noexcept
      : head_(std::move(other.head_)),
        tail_(std::exchange(other.tail_, nullptr)),
        size_(std::exchange(other.size_, 0)),
        capacity_(std::exchange(other.capacity_, 0)) {}
  OutputQueue& operator=(OutputQueue&& other) noexcept {
    if (this != &other) {
      Clear();
      head_ = std::move(other.head_);
      tail_ = std::exchange(other.tail_, nullptr);
      size_ = std::exchange(other.size_, 0);
      capacity_ = std::exchange(other.capacity_, 0);
    }
    return *this;
  }
  ~OutputQueue() { Clear(); }

  bool empty() const { return size_ == 0; }
  std::size_t size() const { return size_; }
  std::size_t capacity() const { return capacity_; }
  std::size_t TailAvailable() const {
    return tail_ != nullptr ? (tail_->data.capacity() - tail_->data.size()) : 0;
  }
  std::string_view front() const {
    return head_ != nullptr ? std::string_view(head_->data) : std::string_view{};
  }

  // Exact capacity increase needed to fit `extra_bytes` in the tail chunk
  // without reallocating any existing chunk.
  std::uint64_t GrowthBytes(std::uint64_t extra_bytes) const {
    if (extra_bytes == 0 || TailAvailable() >= extra_bytes) {
      return 0;
    }
    const std::uint64_t chunk_cap = std::max<std::uint64_t>(extra_bytes, kMinChunkCapacity);
    std::uint64_t total = 0;
    constexpr std::uint64_t kPerChunkMeta =
        static_cast<std::uint64_t>(sizeof(Node)) + kChunkAllocOverhead;
    if (__builtin_add_overflow(chunk_cap, kPerChunkMeta, &total)) {
      return std::numeric_limits<std::uint64_t>::max();
    }
    return total;
  }

  void ReserveNext(std::size_t extra_bytes) {
    if (extra_bytes == 0 || TailAvailable() >= extra_bytes) {
      return;
    }
    const std::size_t chunk_cap = std::max<std::size_t>(extra_bytes, kMinChunkCapacity);
    if (tail_ != nullptr && tail_->data.empty()) {
      capacity_ -= ChunkMemory(*tail_);
      std::string().swap(tail_->data);
      tail_->data.reserve(chunk_cap);
      capacity_ += ChunkMemory(*tail_);
      return;
    }
    auto node = std::make_unique<Node>();
    node->data.reserve(chunk_cap);
    capacity_ += ChunkMemory(*node);
    if (tail_ != nullptr) {
      tail_->next = std::move(node);
      tail_ = tail_->next.get();
    } else {
      head_ = std::move(node);
      tail_ = head_.get();
    }
  }

  void Append(std::string_view data) {
    if (data.empty()) {
      return;
    }
    EnsureTail(data.size());
    tail_->data.append(data);
    size_ += data.size();
  }

  void AppendChunked(std::string_view data) {
    if (data.empty()) {
      return;
    }
    std::array<char, 24> prefix{};
    auto [ptr, ec] =
        std::to_chars(prefix.data(), prefix.data() + prefix.size() - 2, data.size(), 16);
    if (ec != std::errc{}) {
      return;
    }
    *ptr++ = '\r';
    *ptr++ = '\n';
    const std::size_t prefix_len = static_cast<std::size_t>(ptr - prefix.data());
    const std::size_t total_len = prefix_len + data.size() + 2;
    EnsureTail(total_len);
    tail_->data.append(prefix.data(), prefix_len);
    tail_->data.append(data);
    tail_->data.append("\r\n");
    size_ += total_len;
  }

  void PopFront() {
    while (head_ != nullptr) {
      auto next = std::move(head_->next);
      capacity_ -= ChunkMemory(*head_);
      size_ -= head_->data.size();
      head_ = std::move(next);
      if (head_ == nullptr) {
        tail_ = nullptr;
        break;
      }
      if (!head_->data.empty()) {
        break;
      }
    }
  }

  void Clear() noexcept {
    while (head_ != nullptr) {
      head_ = std::move(head_->next);
    }
    tail_ = nullptr;
    size_ = 0;
    capacity_ = 0;
  }

  void Swap(OutputQueue& other) noexcept {
    std::swap(head_, other.head_);
    std::swap(tail_, other.tail_);
    std::swap(size_, other.size_);
    std::swap(capacity_, other.capacity_);
  }

  std::string Flatten() const {
    std::string out;
    out.reserve(size_);
    for (const Node* n = head_.get(); n != nullptr; n = n->next.get()) {
      out.append(n->data);
    }
    return out;
  }

 private:
  struct Node {
    std::string data;
    std::unique_ptr<Node> next;
  };

  static std::size_t ChunkMemory(const Node& node) {
    return node.data.capacity() + sizeof(Node) + static_cast<std::size_t>(kChunkAllocOverhead);
  }

  void EnsureTail(std::size_t needed) { ReserveNext(needed); }

  std::unique_ptr<Node> head_;
  Node* tail_ = nullptr;
  std::size_t size_ = 0;
  std::size_t capacity_ = 0;
};

struct RouteDescriptor {
  Route route;
  std::string_view id_prefix;
  StreamRoute stream_route;
  bool cooperative;
  bool needs_dispatcher_slot;
  bool requires_text_model;
  bool allows_stream;
  bool is_sd_webui;
  bool is_image_edit;
};

inline constexpr std::array<RouteDescriptor, 25> kRouteDescriptors = {{
    {.route = Route::kChat,
     .id_prefix = "chatcmpl-",
     .stream_route = StreamRoute::kChatCompletions,
     .cooperative = true,
     .needs_dispatcher_slot = true,
     .requires_text_model = true,
     .allows_stream = true,
     .is_sd_webui = false,
     .is_image_edit = false},
    {.route = Route::kChatImage,
     .id_prefix = "chatcmpl-",
     .stream_route = StreamRoute::kChatCompletions,
     .cooperative = false,
     .needs_dispatcher_slot = true,
     .requires_text_model = false,
     .allows_stream = true,
     .is_sd_webui = false,
     .is_image_edit = false},
    {.route = Route::kCompletion,
     .id_prefix = "cmpl-",
     .stream_route = StreamRoute::kCompletions,
     .cooperative = true,
     .needs_dispatcher_slot = true,
     .requires_text_model = true,
     .allows_stream = true,
     .is_sd_webui = false,
     .is_image_edit = false},
    {.route = Route::kMessages,
     .id_prefix = "msg_",
     .stream_route = StreamRoute::kMessages,
     .cooperative = true,
     .needs_dispatcher_slot = true,
     .requires_text_model = true,
     .allows_stream = true,
     .is_sd_webui = false,
     .is_image_edit = false},
    {.route = Route::kCountTokens,
     .id_prefix = "chatcmpl-",
     .stream_route = StreamRoute::kMessages,
     .cooperative = false,
     .needs_dispatcher_slot = false,
     .requires_text_model = true,
     .allows_stream = false,
     .is_sd_webui = false,
     .is_image_edit = false},
    {.route = Route::kInspect,
     .id_prefix = "chatcmpl-",
     .stream_route = StreamRoute::kChatCompletions,
     .cooperative = false,
     .needs_dispatcher_slot = false,
     .requires_text_model = true,
     .allows_stream = false,
     .is_sd_webui = false,
     .is_image_edit = false},
    {.route = Route::kResponses,
     .id_prefix = "resp_",
     .stream_route = StreamRoute::kResponses,
     .cooperative = true,
     .needs_dispatcher_slot = true,
     .requires_text_model = true,
     .allows_stream = true,
     .is_sd_webui = false,
     .is_image_edit = false},
    {.route = Route::kSystemOne,
     .id_prefix = "sys1-",
     .stream_route = StreamRoute::kChatCompletions,
     .cooperative = false,
     .needs_dispatcher_slot = true,
     // A decision pipeline (ModelInfo::decision, checked below), no chat model.
     .requires_text_model = false,
     .allows_stream = false,
     .is_sd_webui = false,
     .is_image_edit = false},
    {.route = Route::kImageGeneration,
     .id_prefix = "img-",
     .stream_route = StreamRoute::kChatCompletions,
     .cooperative = false,
     .needs_dispatcher_slot = true,
     .requires_text_model = false,
     .allows_stream = false,
     .is_sd_webui = false,
     .is_image_edit = false},
    {.route = Route::kImageEdit,
     .id_prefix = "img-",
     .stream_route = StreamRoute::kChatCompletions,
     .cooperative = false,
     .needs_dispatcher_slot = true,
     .requires_text_model = false,
     .allows_stream = false,
     .is_sd_webui = false,
     .is_image_edit = true},
    {.route = Route::kSdTxt2Img,
     .id_prefix = "sd-",
     .stream_route = StreamRoute::kChatCompletions,
     .cooperative = false,
     .needs_dispatcher_slot = true,
     .requires_text_model = false,
     .allows_stream = false,
     .is_sd_webui = true,
     .is_image_edit = false},
    {.route = Route::kSdImg2Img,
     .id_prefix = "sd-",
     .stream_route = StreamRoute::kChatCompletions,
     .cooperative = false,
     .needs_dispatcher_slot = true,
     .requires_text_model = false,
     .allows_stream = false,
     .is_sd_webui = true,
     .is_image_edit = true},
    {.route = Route::kAudioSpeech,
     .id_prefix = "aud-",
     .stream_route = StreamRoute::kChatCompletions,
     .cooperative = false,
     .needs_dispatcher_slot = true,
     .requires_text_model = false,
     .allows_stream = false,
     .is_sd_webui = false,
     .is_image_edit = false},
    {.route = Route::kAudioTranscription,
     .id_prefix = "trsc-",
     .stream_route = StreamRoute::kChatCompletions,
     .cooperative = true,
     .needs_dispatcher_slot = true,
     .requires_text_model = false,
     .allows_stream = false,
     .is_sd_webui = false,
     .is_image_edit = false},
    {.route = Route::kVideoJob,
     .id_prefix = "vid-",
     .stream_route = StreamRoute::kChatCompletions,
     .cooperative = false,
     .needs_dispatcher_slot = true,
     .requires_text_model = false,
     .allows_stream = false,
     .is_sd_webui = false,
     .is_image_edit = false},
    {.route = Route::kEmbeddings,
     .id_prefix = "emb-",
     .stream_route = StreamRoute::kChatCompletions,
     .cooperative = false,
     .needs_dispatcher_slot = true,
     .requires_text_model = false,
     .allows_stream = false,
     .is_sd_webui = false,
     .is_image_edit = false},
    {.route = Route::kRerank,
     .id_prefix = "rank-",
     .stream_route = StreamRoute::kChatCompletions,
     .cooperative = false,
     .needs_dispatcher_slot = true,
     .requires_text_model = false,
     .allows_stream = false,
     .is_sd_webui = false,
     .is_image_edit = false},
    {.route = Route::kModeration,
     .id_prefix = "modr-",
     .stream_route = StreamRoute::kChatCompletions,
     .cooperative = false,
     .needs_dispatcher_slot = true,
     .requires_text_model = false,
     .allows_stream = false,
     .is_sd_webui = false,
     .is_image_edit = false},
    {.route = Route::kGeminiGenerate,
     .id_prefix = "gem-",
     .stream_route = StreamRoute::kGemini,
     .cooperative = true,
     .needs_dispatcher_slot = true,
     .requires_text_model = true,
     .allows_stream = false,
     .is_sd_webui = false,
     .is_image_edit = false},
    {.route = Route::kGeminiGenerateImage,
     .id_prefix = "gem-",
     .stream_route = StreamRoute::kGemini,
     .cooperative = false,
     .needs_dispatcher_slot = true,
     .requires_text_model = false,
     .allows_stream = true,
     .is_sd_webui = false,
     .is_image_edit = false},
    {.route = Route::kGeminiStreamGenerate,
     .id_prefix = "gem-",
     .stream_route = StreamRoute::kGemini,
     .cooperative = true,
     .needs_dispatcher_slot = true,
     .requires_text_model = true,
     .allows_stream = true,
     .is_sd_webui = false,
     .is_image_edit = false},
    {.route = Route::kGeminiCountTokens,
     .id_prefix = "gem-",
     .stream_route = StreamRoute::kGemini,
     .cooperative = false,
     .needs_dispatcher_slot = false,
     .requires_text_model = true,
     .allows_stream = false,
     .is_sd_webui = false,
     .is_image_edit = false},
    {.route = Route::kFimCompletions,
     .id_prefix = "cmpl-",
     .stream_route = StreamRoute::kChatCompletions,
     .cooperative = true,
     .needs_dispatcher_slot = true,
     .requires_text_model = true,
     .allows_stream = true,
     .is_sd_webui = false,
     .is_image_edit = false},
    {.route = Route::kInfill,
     .id_prefix = "infill-",
     .stream_route = StreamRoute::kInfill,
     .cooperative = true,
     .needs_dispatcher_slot = true,
     .requires_text_model = true,
     .allows_stream = true,
     .is_sd_webui = false,
     .is_image_edit = false},
    {Route::kRealtime, "resp_", StreamRoute::kChatCompletions, false, true, true, true, false,
     false},
}};

static_assert(
    [] {
      for (std::size_t i = 0; i < kRouteDescriptors.size(); ++i) {
        if (static_cast<std::size_t>(kRouteDescriptors[i].route) != i) {
          return false;
        }
      }
      return true;
    }(),
    "kRouteDescriptors order must match Route enum values");

constexpr const RouteDescriptor& DescribeRoute(Route route) {
  return kRouteDescriptors[static_cast<std::size_t>(route)];
}

inline std::optional<Route> ClassifyPostRoute(std::string_view path) {
  if (path == "/tokenize" || path == "/detokenize") return Route::kInspect;
  if (path == "/v1/chat/completions") return Route::kChat;
  if (path == "/v1/completions") return Route::kCompletion;
  if (path == "/v1/fim/completions") return Route::kFimCompletions;
  if (path == "/infill") return Route::kInfill;
  if (path == "/v1/messages") return Route::kMessages;
  if (path == "/v1/messages/count_tokens") return Route::kCountTokens;
  if (path == "/api/embed") return Route::kEmbeddings;
  if (path == "/api/chat" || path == "/api/generate") return Route::kChat;
  if (path == "/v1/responses") return Route::kResponses;
  if (path == "/v1/systemone") return Route::kSystemOne;
  if (path == "/v1/images/generations") return Route::kImageGeneration;
  if (path == "/v1/images/edits") return Route::kImageEdit;
  if (path == "/sdapi/v1/txt2img") return Route::kSdTxt2Img;
  if (path == "/sdapi/v1/img2img") return Route::kSdImg2Img;
  if (path == "/v1/audio/speech") return Route::kAudioSpeech;
  if (path == "/v1/audio/transcriptions" || path == "/v1/audio/translations")
    return Route::kAudioTranscription;
  if (path == "/v1/videos") return Route::kVideoJob;
  if (path == "/v1/moderations") return Route::kModeration;
  if (path == "/rerank" || path == "/v1/rerank" || path == "/v2/rerank") return Route::kRerank;
  if (path == "/v1/embeddings" || path == "/embed" || path == "/v2/embed")
    return Route::kEmbeddings;
  if (const auto gem = MatchGeminiPath(path)) {
    if (gem->endpoint == GeminiEndpoint::kGenerateContent) return Route::kGeminiGenerate;
    if (gem->endpoint == GeminiEndpoint::kStreamGenerateContent) {
      return Route::kGeminiStreamGenerate;
    }
    if (gem->endpoint == GeminiEndpoint::kCountTokens) return Route::kGeminiCountTokens;
  }
  return std::nullopt;
}
}  // namespace server_detail
// ---------------------------------------------------------------- Channel

struct RealtimeSettings {
  std::optional<ServerVadSettings> vad;
  std::string input_format = "pcm16";
  std::string modalities = R"(["text"])", instructions, voice, tools = "[]", choice = R"("auto")",
              temperature = "0.8", limit = R"("inf")";
  bool Audio() const { return modalities.contains("\"audio\""); }
  std::string Json() const;
  std::string Chat(std::string_view model, std::string_view history) const;
};
struct RealtimeItem {
  // A generated turn stores quoted text and individual function calls so
  // deleting one item preserves the others in the same assistant message.
  std::string id, message, call, result, response;
  std::size_t audio_bytes = 0;
  MemoryCharge charge;
};
struct RealtimeSession {
  struct Segment {
    std::vector<std::uint8_t> pcm;
    std::string id;
    bool create = false;
    MemoryCharge charge;
  };
  struct Input {
    std::string event;
    bool audio = false;
    MemoryCharge charge;
  };
  std::deque<Input> backlog;
  std::vector<std::uint8_t> incoming;
  MemoryCharge incoming_charge;
  std::size_t offset = 0;
  bool scheduled = false, auto_create = false;
  std::deque<Segment> segments;
  SileroVad::State vad_state;
  std::string speech_id;
  std::uint64_t received = 0, silent_ms = 0;
  std::size_t processed = 0;
  void ResetVad() {
    vad_state = {};
    speech_id.clear();
    silent_ms = processed = 0;
  }
  std::vector<RealtimeItem> history;
  std::vector<std::string> deferred;
  MemoryCharge deferred_charge;
  std::optional<std::size_t> pending_create;
  bool beta = false;
  std::set<std::string> pinned_models;
  RetainMode retain = RetainMode::kRetain;
  std::string History() const;
  std::string SessionEvent(std::string_view type) const;
  RealtimeSettings settings;
  std::string id, model, principal, asr, tts, events;
  std::vector<std::uint8_t> pcm;
  MemoryCharge audio_charge, settings_charge, events_charge;
};
struct RealtimeTurn {
  std::string tts, voice, audio_part, partial, partial_id;
  bool beta = false;
  std::vector<RealtimeItem> history;
  std::vector<std::string> terminal;
  std::optional<AudioTranscriptionRequest> transcription;
  MemoryCharge partial_charge, terminal_charge;
  std::string AudioDelta(std::span<const std::uint8_t> bytes) const;
  static std::string ErrorEvent(const Error& error);
  static std::string Failed(std::string_view id);
};
// One request's response, shared by the I/O thread (which writes it to the
// socket) and the driver (which produces it). The first fields are fixed
// when it is made; the rest are under Server::mutex_.
struct Server::Channel {
  std::unique_ptr<RealtimeTurn> realtime;
  bool interrogate = false;
  bool batch = false;
  int response_status = 0;
  bool sd_request = false, sd_active = false, interrupted = false;
  std::uint32_t sd_step = 0, sd_steps = 0;
  bool websocket = false;
  std::optional<std::int64_t> keep_hint;
  std::string requested_model;
  RequestBreakdown::Report durations;
  Ollama ollama = Ollama::kNone;
  void OllamaChunk(std::string_view text = {}, std::string_view reasoning = {},
                   std::span<const chat::ToolUsePart> tools = {}, std::optional<Finish> finish = {},
                   const Usage& usage = {}) {
    PutBody(OllamaReply(ollama == Ollama::kGenerate, requested_model, created, text, reasoning,
                        tools, finish, usage, durations) +
            "\n");
  }
  std::uint64_t connection = 0;  // the Connection's ID
  std::string id;                // the request's opaque ID
  std::string model;
  ServiceTier tier = ServiceTier::kInteractive;
  std::string artifact_id;      // immutable artifact/composition ID (D-045/D-062)
  std::string cors_origin;      // Access-Control-Allow-Origin value to emit (empty: none)
  std::string principal_scope;  // bound into reasoning signatures
  std::string session_id;       // optional session scope (e.g. x-claude-code-session-id)
  // The lineage handle admission returned (Exchange::Admission::continuation,
  // D-148): the `llmp-continuation` header of every head sent after it.
  std::string continuation;
  std::int64_t created = 0;
  bool stream = false;  // SSE
  bool transcript_sent = false;
  bool speech_sent = false;
  std::vector<std::uint8_t> audio;
  std::size_t audio_offset = 0;
  struct Candidates {
    std::vector<StreamEncoder> encoders;
    std::vector<std::string> choices;
    std::vector<MemoryCharge> charges;
    std::uint32_t selected = 0;
    std::uint32_t finished = 0;
    bool started = false;  // First dispatch ends the queue deadline for every sibling.
    Usage total{};
  };
  std::unique_ptr<Candidates> candidates;
  void SelectChoice(std::uint32_t index) {
    if (!candidates || candidates->selected == index) return;
    auto& group = *candidates;
    std::swap(encoder, group.encoders[group.selected]);
    std::swap(encoder, group.encoders[index]);
    group.selected = index;
  }
  StreamEncoder encoder;  // selected by the route before admission
  std::optional<Error> encoding_error;
  bool http10 = false;
  Clock::time_point queued_at;
  std::chrono::seconds idle_timeout{0};

  server_detail::OutputQueue out;   // bytes the I/O thread has not taken yet
  std::string body;                 // a non-streaming body, kept apart so it is moved, never copied
  std::vector<std::byte> raw_body;  // a non-streaming binary body (e.g., MP4), moved without copy
  std::shared_ptr<const std::vector<std::byte>> shared_raw_body;
  MemoryCharge response;  // `body`/`raw_body`'s allocation, which follows it to the socket
  std::shared_ptr<MemoryCharge> shared_response;
  MemoryCharge unread;          // `out`'s allocation, as a stream's output grows
  MemoryCharge encoder_charge;  // `encoder`'s retained allocations (e.g. Responses
                                // active_text/completed_outputs)
  Clock::time_point paused_at;  // when `paused` was last set
  bool head_sent = false;       // the head is in `out` or gone out
  bool chunked = false;         // the body is framed in chunks
  bool keep_alive = false;      // the connection serves another request after this
  bool ended = false;           // the response is whole
  bool gone = false;            // the client left (or was dropped): the generation ends
  bool stalled = false;         // the watchdog answered it: the generation ends
  bool paused = false;          // more unread than stream_buffer: the request waits (backpressure)
  bool queued = false;          // waiting in Server::queue_
  bool parked = false;          // yielded and waiting for its client to read (Server::parked_)
  bool dirty = false;           // on Server::dirty_
  Clock::time_point last_out;
  // Request control (D-042; docs/runtime-serving.md "Request control"):
  // the client's own bound on its wait in the queue (`llmp-max-queue-wait`),
  // and whether it asked for progress events (`llmp-progress`), with the
  // last one sent (none yet: empty).
  std::optional<Clock::duration> max_queue_wait;
  bool progress = false;
  std::string progress_sent;

  // Everything below: with Server::mutex_ held.
  void PutHead(int status, std::string_view type, std::optional<std::size_t> length,
               std::vector<std::string> extra = {}) {
    response_status = status;
    if (batch) {
      head_sent = true;
      return;
    }
    if (websocket) {
      head_sent = true;
      last_out = Clock::now();
      return;
    }
    extra.push_back(std::format("llmp-inference-version: {}", surface::kInferenceVersion));
    if (!artifact_id.empty() && std::ranges::all_of(artifact_id, [](char c) {
          const auto b = static_cast<unsigned char>(c);
          return b >= 0x21 && b <= 0x7E;
        })) {
      extra.push_back(std::format("llmp-artifact-id: {}", artifact_id));
    }
    if (!continuation.empty()) {
      extra.push_back(std::format("llmp-continuation: {}", continuation));
    }
    if (!cors_origin.empty()) {
      extra.push_back(std::format("Access-Control-Allow-Origin: {}", cors_origin));
      extra.push_back("Vary: Origin");
      if (!continuation.empty()) {
        extra.push_back("Access-Control-Expose-Headers: llmp-continuation");
      }
    }
    chunked = !length && !http10;
    if (!length && http10) {
      keep_alive = false;  // the body ends with the connection
    }
    out.Append(http::Head({.status = status,
                           .content_type = type,
                           .length = length,
                           .chunked = chunked,
                           .keep_alive = keep_alive,
                           .idle_timeout = idle_timeout,
                           .extra = std::move(extra)}));
    head_sent = true;
    last_out = Clock::now();
  }
  void PutBody(std::string_view data) {
    if (data.empty()) {
      return;
    }
    if (websocket) {
      if (data.starts_with(":")) return;
      const auto pos = data.find("data: ");
      if (pos != std::string_view::npos && data.ends_with("\n\n"))
        data = data.substr(pos + 6, data.size() - pos - 8);
      // Keep the SSE encoder's event allocation as the sole scratch copy.
      out.Append(WebSocketHeader(1, data.size()));
      out.Append(data);
    } else if (chunked) {
      out.AppendChunked(data);
    } else {
      out.Append(data);
    }
    last_out = Clock::now();
  }
  StreamIdentity identity() const {
    return {.tier = tier,
            .id = id,
            .model = model,
            .created = created,
            .principal_scope = principal_scope,
            .session_id = session_id,
            .choice = candidates ? candidates->selected : 0,
            .last_choice = !candidates || candidates->finished == candidates->encoders.size()};
  }
  StreamEncoder::Sink sink() {
    return [this](std::string_view event) { PutBody(event); };
  }
  void Encoded(StreamEncoder::Status status) {
    if (!status) {
      encoding_error = server_detail::Refusal(500, std::string(status.error()), "internal");
      PutError(*encoding_error);
    }
  }
  void PutStart(std::optional<Usage> usage = {}) {
    if (ended) return;
    if (!head_sent) {
      PutHead(200, ollama != Ollama::kNone ? "application/x-ndjson" : "text/event-stream",
              std::nullopt);
    }
    if (ollama != Ollama::kNone) return;
    Encoded(encoder.Start(identity(), std::move(usage), sink()));
  }
  void PutText(StreamText kind, std::string_view text, std::string_view scores = {}) {
    if (!ended) {
      if (ollama != Ollama::kNone) {
        if (kind == StreamText::kReasoning)
          OllamaChunk({}, text);
        else
          OllamaChunk(text);
        return;
      }
      Encoded(encoder.Text(identity(), kind, text, sink(), scores));
    }
  }
  void PutFinish(Finish finish, const Usage& usage, bool include_usage,
                 std::optional<std::string_view> stop_sequence = std::nullopt) {
    if (!ended) {
      if (ollama != Ollama::kNone) {
        OllamaChunk({}, {}, {}, finish, usage);
        PutEnd();
        return;
      }
      const auto stop = [&] {
        switch (finish) {
          case Finish::kStop:
            return StreamStop::kStop;
          case Finish::kStopSequence:
            return StreamStop::kStopSequence;
          case Finish::kToolCalls:
            return StreamStop::kToolUse;
          case Finish::kLength:
            return StreamStop::kLength;
        }
        return StreamStop::kLength;
      }();
      Encoded(encoder.End(identity(), stop, usage, include_usage, sink(), stop_sequence));
    }
    if (!ended && identity().last_choice) {
      PutEnd();
    }
  }
  void PutKeepalive() {
    if (websocket) {
      out.Append(WebSocketFrame(9, {}));
      last_out = Clock::now();
    } else if (ollama != Ollama::kNone)
      last_out = Clock::now();  // NDJSON has no keepalive event.
    else
      encoder.Keepalive(sink());
  }
  // A progress event (D-042): an SSE comment line, which every streaming
  // protocol's parsers skip, so clients that did not ask lose nothing.
  // `state` is a small JSON object without request content (D-014).
  void PutProgress(std::string state) {
    if (ended || !head_sent || !stream || websocket || ollama != Ollama::kNone) return;
    PutBody(std::format(": llmp-progress {}\n\n", state));
    progress_sent = std::move(state);
  }
  void PutEnd() {
    if (chunked) {
      out.Append("0\r\n\r\n");
    }
    ended = true;
  }
  // An error: the whole response before the head, an in-stream error
  // event after it (without a successful protocol finish).
  void PutError(const Error& error, std::vector<std::string> extra = {}) {
    if (ended) {
      return;
    }
    if (realtime) {
      PutBody(RealtimeTurn::ErrorEvent(error));
      if (!realtime->transcription) PutBody(RealtimeTurn::Failed(id));
    } else if (!head_sent) {
      const std::string json =
          websocket
              ? R"({"type":"error","error":{"message":)" + detail::Quoted(error.message) +
                    ",\"code\":" + detail::Quoted(error.code.empty() ? error.type : error.code) +
                    ",\"type\":" + detail::Quoted(error.type) + "}}"
          : ollama != Ollama::kNone ? OllamaErrorJson(error.message)
                                    : encoder.ErrorBody(error);
      if (error.status == 429 || error.status == 503) {
        extra.push_back(std::format("Retry-After: {}", kRetryAfterSeconds));
        extra.emplace_back("x-should-retry: true");
      }
      PutHead(error.status, server_detail::kJson, json.size(), std::move(extra));
      PutBody(json);
    } else if (speech_sent) {
      keep_alive = false;
      ended = true;
      return;
    } else if (transcript_sent) {
      PutBody("event: error\ndata: " + ErrorJson(error) + "\n\n");
    } else if (stream) {
      if (ollama != Ollama::kNone)
        PutBody(OllamaErrorJson(error.message) + "\n");
      else
        encoder.Fail(error, sink());
    }
    encoder_charge.Reset();
    PutEnd();
  }
};

// ---------------------------------------------------------------- Inflight guards

struct Server::SpeechInflightGuard {
  Server* server = nullptr;
  SpeechInflightGuard() = default;
  explicit SpeechInflightGuard(Server* s) : server(s) {
    if (server != nullptr) {
      server->AdjustSpeechInflight(1);
    }
  }
  SpeechInflightGuard(const SpeechInflightGuard&) = delete;
  SpeechInflightGuard& operator=(const SpeechInflightGuard&) = delete;
  SpeechInflightGuard(SpeechInflightGuard&& other) noexcept
      : server(std::exchange(other.server, nullptr)) {}
  SpeechInflightGuard& operator=(SpeechInflightGuard&& other) noexcept {
    if (this != &other) {
      Reset();
      server = std::exchange(other.server, nullptr);
    }
    return *this;
  }
  ~SpeechInflightGuard() { Reset(); }
  void Reset() {
    if (server != nullptr) {
      server->AdjustSpeechInflight(-1);
      server = nullptr;
    }
  }
  // Caller holds Server::mutex_.
  void ReleaseLocked() {
    if (server != nullptr) {
      server->ReleaseSpeechInflightLocked();
      server = nullptr;
    }
  }
  explicit operator bool() const { return server != nullptr; }
};

struct Server::SystemOneInflightGuard {
  Server* server = nullptr;
  SystemOneInflightGuard() = default;
  explicit SystemOneInflightGuard(Server* s) : server(s) {
    if (server != nullptr) {
      server->AdjustSystemOneInflight(1);
    }
  }
  SystemOneInflightGuard(const SystemOneInflightGuard&) = delete;
  SystemOneInflightGuard& operator=(const SystemOneInflightGuard&) = delete;
  SystemOneInflightGuard(SystemOneInflightGuard&& other) noexcept
      : server(std::exchange(other.server, nullptr)) {}
  SystemOneInflightGuard& operator=(SystemOneInflightGuard&& other) noexcept {
    if (this != &other) {
      Reset();
      server = std::exchange(other.server, nullptr);
    }
    return *this;
  }
  ~SystemOneInflightGuard() { Reset(); }
  void Reset() {
    if (server != nullptr) {
      server->AdjustSystemOneInflight(-1);
      server = nullptr;
    }
  }
  // Caller holds Server::mutex_.
  void ReleaseLocked() {
    if (server != nullptr) {
      server->ReleaseSystemOneInflightLocked();
      server = nullptr;
    }
  }
  explicit operator bool() const { return server != nullptr; }
};

struct Server::CoopInflightGuard {
  Server* server = nullptr;
  CoopInflightGuard() = default;
  explicit CoopInflightGuard(Server* s) : server(s) {
    if (server != nullptr) {
      server->AdjustCoopInflight(1);
    }
  }
  CoopInflightGuard(const CoopInflightGuard&) = delete;
  CoopInflightGuard& operator=(const CoopInflightGuard&) = delete;
  CoopInflightGuard(CoopInflightGuard&& other) noexcept
      : server(std::exchange(other.server, nullptr)) {}
  CoopInflightGuard& operator=(CoopInflightGuard&& other) noexcept {
    if (this != &other) {
      Reset();
      server = std::exchange(other.server, nullptr);
    }
    return *this;
  }
  ~CoopInflightGuard() { Reset(); }
  void Reset() {
    if (server != nullptr) {
      server->AdjustCoopInflight(-1);
      server = nullptr;
    }
  }
  // Caller holds Server::mutex_.
  void ReleaseLocked() {
    if (server != nullptr) {
      server->ReleaseCoopInflightLocked();
      server = nullptr;
    }
  }
  explicit operator bool() const { return server != nullptr; }
};

struct Server::HeadReadingGuard {
  Server* server = nullptr;
  HeadReadingGuard() = default;
  explicit HeadReadingGuard(Server* s) : server(s) {
    if (server != nullptr) {
      server->AdjustHeadReading(1);
    }
  }
  HeadReadingGuard(const HeadReadingGuard&) = delete;
  HeadReadingGuard& operator=(const HeadReadingGuard&) = delete;
  HeadReadingGuard(HeadReadingGuard&& other) noexcept
      : server(std::exchange(other.server, nullptr)) {}
  HeadReadingGuard& operator=(HeadReadingGuard&& other) noexcept {
    if (this != &other) {
      Reset();
      server = std::exchange(other.server, nullptr);
    }
    return *this;
  }
  ~HeadReadingGuard() { Reset(); }
  void Reset() {
    if (server != nullptr) {
      server->AdjustHeadReading(-1);
      server = nullptr;
    }
  }
  explicit operator bool() const { return server != nullptr; }
};

// ---------------------------------------------------------------- Connection

// A client connection: the I/O thread's alone.
struct Server::Connection {
  std::optional<std::string> batch_scope;
  enum class State : std::uint8_t {
    kIdle,    // between requests (or none yet)
    kHead,    // reading a request's head
    kBody,    // reading its body
    kBusy,    // its response is being made or written
    kLinger,  // half-closed, discarding what still arrives
  };
  std::uint64_t id = 0;
  http::Fd fd;
  // Declared after `fd` so ~Session() runs before `fd` is closed.
  std::unique_ptr<tls::Session> tls;
  bool tls_hs_want_write = false;
  bool tls_read_want_write = false;
  bool tls_write_want_read = false;
  bool peer_loopback = false;
  State state = State::kIdle;
  std::string in;
  struct Socket {
    http::Request request;
    std::unique_ptr<RealtimeSession> realtime;
    std::string header, control, reply, deferred;
    bool ping_sent = false;
    std::size_t length = 0, received = 0;
    bool fragmented = false, closing = false;
  };
  std::unique_ptr<Socket> ws;
  std::size_t head_end = 0;
  http::Request request;
  MemoryCharge body;  // `in`'s allocation while it holds a body (the request memory)
  // The body's buffer could not grow now: the connection is not read until
  // the driver grows the request memory, or refuses (its denials past
  // `wait_denials`).
  bool memory_wait = false;
  std::uint64_t wait_denials = 0;
  Clock::time_point idle_by;
  Clock::time_point inactive_by;  // a head or body: when no byte arriving gets a 408
  Clock::time_point linger_by;
  Clock::time_point progress_at;  // the last write that went out, or when output became pending
  std::string wbuf;
  server_detail::OutputQueue wchunks;
  std::vector<std::byte> raw_wbuf;
  std::shared_ptr<const std::vector<std::byte>> shared_raw_wbuf;
  std::size_t woff = 0;
  MemoryCharge response;  // a non-streaming body's allocation, in `wbuf`/`wchunks`/`raw_wbuf`
  std::shared_ptr<MemoryCharge> shared_response;
  std::shared_ptr<Channel> channel;
  bool close_after = false;   // pipelined, refused mid-request, or input closed: no reuse
  bool input_closed = false;  // the peer shut its sending side after a whole request
  std::uint32_t interest = 0;
  std::uint64_t last_active = 0;
  std::size_t lingered = 0;
  bool dead = false;
  HeadReadingGuard head_reading;
  SpeechInflightGuard speech_inflight;
  SystemOneInflightGuard systemone_inflight;
  CoopInflightGuard coop_inflight;

  std::size_t wbuf_size() const {
    if (!wbuf.empty()) return wbuf.size();
    if (!wchunks.empty()) return wchunks.front().size();
    if (!raw_wbuf.empty()) return raw_wbuf.size();
    return shared_raw_wbuf ? shared_raw_wbuf->size() : 0;
  }
  const char* wbuf_data() const {
    if (!wbuf.empty()) return wbuf.data();
    if (!wchunks.empty()) return wchunks.front().data();
    if (!raw_wbuf.empty()) return reinterpret_cast<const char*>(raw_wbuf.data());
    return shared_raw_wbuf ? reinterpret_cast<const char*>(shared_raw_wbuf->data()) : nullptr;
  }
  std::size_t pending_output_bytes() const {
    std::size_t total = 0;
    if (!wbuf.empty()) {
      total += wbuf.size() - woff;
      total += wchunks.size();
    } else if (!wchunks.empty()) {
      total += wchunks.size() - woff;
    } else if (!raw_wbuf.empty()) {
      total += raw_wbuf.size() - woff;
    } else if (shared_raw_wbuf) {
      total += shared_raw_wbuf->size() - woff;
    }
    return total;
  }
  bool pending_output() const { return woff < wbuf_size(); }
};

// ---------------------------------------------------------------- Parse

// A body to parse, on the I/O thread or (kParseOffThreadBytes and longer)
// the parse thread, and what came of it.
struct Server::Parse {
  // File registry work runs serially on the ordinary parser. Only the
  // completion callback may touch the socket or synthetic connection.
  std::function<void(Parse&)> local_work, local_done;
  std::optional<http::Request> local_request;
  std::string vision_model;
  FileReader files;
  std::uint64_t connection = 0;
  std::shared_ptr<Channel> channel;
  Route route = Route::kChat;
  std::string default_model;
  TextProtocol protocol = TextProtocol::kOpenAI;
  std::string client_default_model;
  std::map<std::string, std::string> model_aliases;
  std::span<const ModelInfo> models;
  bool model_resolved = false;
  void ResolveRequest();
  std::string ResolveModel(std::string_view name) const;
  std::string gemini_model;
  bool translate = false;
  std::string content_type;
  std::string principal_scope;
  bool background_priority = false;
  bool context_compacted = false;
  std::string claude_session_id;
  std::string claude_agent_id;
  // A chat-shaped request's arrival (Backend::Arrived), made as it was
  // received; the queued request takes it.
  std::shared_ptr<const Arrival> arrival;
  std::vector<std::string> anthropic_betas;
  RetainMode retain = RetainMode::kRetain;
  std::string body;
  MemoryCharge body_charge;  // the body's buffer
  std::expected<ChatRequest, Error> parsed;
  std::optional<std::int64_t> keep_seconds;
  std::optional<CompletionRequest> literal;
  std::optional<SystemOneRequest> systemone;
  std::optional<EmbeddingRequest> embedding;
  std::optional<RerankRequest> rerank;
  std::optional<ModerationRequest> moderation;
  std::optional<ImageGenerationRequest> image_gen;
  std::optional<AudioSpeechRequest> audio_speech;
  std::optional<AudioTranscriptionRequest> audio_transcription;
  std::optional<VideoJobRequest> video_job;
  std::optional<std::expected<std::uint32_t, Error>> count_tokens_result;
  bool decode = false;
  std::optional<std::expected<std::string, Error>> inspection;
  MemoryCharge inspection_charge;
  Clock::time_point count_tokens_started;
  MemoryCharge request_charge;  // the parsed request's bytes
  SpeechInflightGuard speech_inflight;
  SystemOneInflightGuard systemone_inflight;
  CoopInflightGuard coop_inflight;
  std::uint64_t denials = 0;  // the request memory's when it began to wait
  bool large = false;         // its body was large (the heap is trimmed after it)
  // Whether the client left (a PDF's extractor process is killed then); unset
  // for a parse that has no client to lose.
  std::function<bool()> cancelled;
  chat::PdfResultCache pdf_cache;  // PDFs read by earlier runs of this parse
  // Whether the named model takes images: a PDF's pages are drawn for one that
  // does (DocIn-2c). Unset: none are.
  std::function<bool(std::string_view)> takes_images;

  // Parses, charging the parse's working set as it goes, then the parsed
  // request; frees the body. False, the body kept, when the request memory
  // cannot take the charges now but its driver may grow it (`may_wait`):
  // the caller waits for it and runs the parse again.
  bool Run(RequestMemory& memory, bool may_wait) {
    const FileScope file_scope(files);
    const chat::PdfCancelScope pdf_cancel(cancelled ? &cancelled : nullptr);
    const chat::PdfCacheScope pdf_cache_scope(&pdf_cache);
    const chat::PdfImageScope pdf_image_scope(takes_images ? &takes_images : nullptr);
    const SignatureModelResolver resolve = [this](std::string_view name) {
      return ResolveModel(name);
    };
    const DefaultModelScope default_model_scope(client_default_model);
    MemoryCharge normalization;
    std::optional<WireRequest> wire;
    if (channel->interrogate || channel->websocket || channel->ollama != Ollama::kNone) {
      auto result = channel->interrogate
                        ? NormalizeInterrogate(body, vision_model, memory, normalization)
                        : NormalizeWire(body, channel->ollama, memory, normalization);
      if (!result) {
        parsed = std::unexpected(result.error());
        if (parsed.error().code == "request_memory_busy" && may_wait && memory.grows())
          return false;
        std::string().swap(body);
        body_charge.Reset();
        return true;
      }
      wire = std::move(*result);
      if (wire->literal) route = Route::kCompletion;
      keep_seconds = wire->keep_seconds;
    }
    const std::string_view input = wire ? std::string_view(wire->json) : std::string_view(body);
    const auto& desc = server_detail::DescribeRoute(route);
    switch (route) {
      case Route::kVideoJob: {
        auto raw = ParseVideoJobRequest(body, &memory);
        if (raw) {
          video_job = std::move(*raw);
          ChatRequest req;
          req.model = video_job->model;
          parsed = std::move(req);
        } else {
          parsed = std::unexpected(raw.error());
        }
        break;
      }
      case Route::kSdTxt2Img:
      case Route::kSdImg2Img: {
        auto raw = ParseSdWebUiRequest(body, &memory, desc.is_image_edit, default_model);
        if (raw) {
          image_gen = std::move(*raw);
          ChatRequest req;
          req.model = image_gen->model;
          parsed = std::move(req);
        } else {
          parsed = std::unexpected(raw.error());
        }
        break;
      }
      case Route::kAudioTranscription: {
        auto raw = ParseAudioTranscriptionRequest(body, &memory, content_type,
                                                  cancelled ? &cancelled : nullptr);
        if (raw) {
          if (translate && raw->language) {
            auto error = server_detail::Refusal(400, "translations do not accept language",
                                                "unsupported_parameter");
            error.param = "language";
            parsed = std::unexpected(std::move(error));
            break;
          }
          raw->translate = translate;
          audio_transcription = std::move(*raw);
          // Its chat turn (sharing the clip's bytes), which the cohort runs
          // with other requests (slice P4b: every model batches).
          parsed = TranscriptionChat(*audio_transcription);
        } else {
          parsed = std::unexpected(raw.error());
        }
        break;
      }
      case Route::kImageGeneration:
      case Route::kImageEdit: {
        auto raw = ParseImageGenerationRequest(body, &memory, desc.is_image_edit);
        if (raw) {
          image_gen = std::move(*raw);
          ChatRequest req;
          req.model = image_gen->model;
          parsed = std::move(req);
        } else {
          parsed = std::unexpected(raw.error());
        }
        break;
      }
      case Route::kAudioSpeech: {
        auto raw = ParseAudioSpeechRequest(body, &memory);
        if (raw) {
          audio_speech = std::move(*raw);
          ChatRequest req;
          req.model = audio_speech->model;
          parsed = std::move(req);
        } else {
          parsed = std::unexpected(raw.error());
        }
        break;
      }
      case Route::kSystemOne: {
        auto raw = ParseSystemOneRequest(body, &memory);
        if (raw) {
          systemone = std::move(*raw);
          ChatRequest req;
          req.model = systemone->model;
          parsed = std::move(req);
        } else {
          parsed = std::unexpected(raw.error());
        }
        break;
      }
      case Route::kRerank: {
        auto raw = ParseRerankRequest(input, memory, protocol);
        if (raw) {
          rerank = std::move(*raw);
          parsed = ChatRequest{};
          parsed->model = rerank->model;
        } else {
          parsed = std::unexpected(raw.error());
        }
        break;
      }
      case Route::kModeration: {
        auto raw = ParseModerationRequest(input, memory);
        if (raw) {
          moderation = std::move(*raw);
          parsed = ChatRequest{};
          parsed->model = moderation->model;
        } else {
          parsed = std::unexpected(raw.error());
        }
        break;
      }
      case Route::kEmbeddings: {
        auto raw = ParseEmbeddingRequest(input, &memory, protocol);
        // Resolve uploads within the principal's FileScope. Keep the resulting
        // data URL in the request so the ordinary retained-byte charge covers
        // it even when a file is deleted while a batch waits.
        MemoryCharge media_charge;
        if (raw && !raw->input_kinds.empty() && takes_images &&
            takes_images(ResolveModel(raw->model))) {
          for (std::size_t i = 0; i < raw->input_kinds.size(); ++i) {
            auto& kind = raw->input_kinds[i];
            if (kind != EmbeddingInputKind::kFileId) continue;
            MemoryCharge file_charge;
            auto image = FileImage(raw->inputs[i], file_charge);
            if (!image) {
              parsed = std::unexpected(image.error());
              break;
            }
            if (!media_charge.Add(memory, image->source.capacity())) {
              parsed = std::unexpected(
                  MemoryRefusal(memory, image->source.capacity(), "embedding image URL"));
              break;
            }
            raw->inputs[i] = std::move(image->source);
            kind = EmbeddingInputKind::kImageUrl;
          }
          if (std::ranges::contains(raw->input_kinds, EmbeddingInputKind::kFileId)) break;
        }
        if (raw) {
          embedding = std::move(*raw);
          embedding->ollama = channel->ollama == Ollama::kEmbed;
          if (embedding->ollama) embedding->truncate = Truncation::kEnd;
          ChatRequest req;
          req.model = embedding->model;
          parsed = std::move(req);
        } else {
          parsed = std::unexpected(raw.error());
        }
        break;
      }
      case Route::kInspect:
        parsed = ParseInspectionRequest(body, decode, literal, &memory, principal_scope, resolve);
        break;
      case Route::kCompletion: {
        auto raw = ParseCompletionRequest(input, &memory, !wire);
        if (raw) {
          parsed = raw->options;
          literal = std::move(*raw);
        } else {
          parsed = std::unexpected(raw.error());
        }
        break;
      }
      case Route::kMessages:
      case Route::kCountTokens: {
        const bool is_count_tokens = route == Route::kCountTokens;
        parsed = ParseMessagesRequest(body, &memory, /*require_max_tokens=*/!is_count_tokens,
                                      principal_scope, claude_session_id, resolve);
        if (is_count_tokens && parsed) {
          parsed->stream = false;
        }
        break;
      }
      case Route::kResponses: {
        parsed = ParseResponsesRequest(input, &memory, principal_scope, resolve);
        break;
      }
      case Route::kRealtime:
      case Route::kChat:
      case Route::kChatImage: {
        parsed = ParseChatRequest(input, &memory, principal_scope, resolve);
        break;
      }
      case Route::kGeminiGenerate:
      case Route::kGeminiGenerateImage:
      case Route::kGeminiStreamGenerate:
      case Route::kGeminiCountTokens: {
        const bool is_stream = route == Route::kGeminiStreamGenerate;
        const bool is_count = route == Route::kGeminiCountTokens;
        parsed = ParseGeminiRequest(gemini_model, body, &memory, is_stream, is_count);
        break;
      }
      case Route::kFimCompletions: {
        auto raw = ParseFimCompletionRequest(body, &memory);
        if (raw) {
          parsed = raw->options;
          literal = std::move(*raw);
        } else {
          parsed = std::unexpected(raw.error());
        }
        break;
      }
      case Route::kInfill: {
        auto raw = ParseInfillRequest(body, default_model, &memory);
        if (raw) {
          parsed = raw->options;
          literal = std::move(*raw);
        } else {
          parsed = std::unexpected(raw.error());
        }
        break;
      }
    }
    const auto busy = [&] {
      return !parsed && parsed.error().code == "request_memory_busy" && may_wait && memory.grows();
    };
    if (parsed) {
      parsed->principal_scope = principal_scope;
      if (background_priority) parsed->tier = ServiceTier::kBackground;
      parsed->context_compacted = context_compacted;
      parsed->claude_session_id = claude_session_id;
      parsed->claude_agent_id = claude_agent_id;
      parsed->anthropic_betas = anthropic_betas;
      parsed->retain = retain;
      if (literal) {
        // The serial path hands FIM and /v1/completions their literal
        // request, not `parsed`: the header metadata goes there too.
        literal->options.principal_scope = principal_scope;
        literal->options.tier = parsed->tier;
        literal->options.context_compacted = context_compacted;
        literal->options.claude_session_id = claude_session_id;
        literal->options.claude_agent_id = claude_agent_id;
        literal->options.anthropic_betas = anthropic_betas;
        literal->options.retain = retain;
      }
      if (audio_transcription) audio_transcription->principal_scope = principal_scope;
      const std::uint64_t bytes = [&] {
        if (video_job) return RequestBytes(*video_job);
        if (audio_transcription) return RequestBytes(*audio_transcription);
        if (image_gen) return RequestBytes(*image_gen);
        if (audio_speech) return RequestBytes(*audio_speech);
        if (systemone) return RequestBytes(*systemone);
        if (embedding) return RequestBytes(*embedding);
        if (rerank) return RequestBytes(*rerank);
        if (moderation) return RequestBytes(*moderation);
        if (literal) return RequestBytes(*literal);
        return RequestBytes(*parsed);
      }();
      if (!request_charge.Add(memory, bytes)) {
        parsed = std::unexpected(MemoryRefusal(memory, bytes, "the parsed request"));
        literal.reset();
        systemone.reset();
        embedding.reset();
        rerank.reset();
        moderation.reset();
        image_gen.reset();
        audio_speech.reset();
        audio_transcription.reset();
        video_job.reset();
      }
    }
    if (busy()) {
      literal.reset();
      systemone.reset();
      embedding.reset();
      rerank.reset();
      moderation.reset();
      image_gen.reset();
      audio_speech.reset();
      audio_transcription.reset();
      video_job.reset();
      return false;
    }
    pdf_cache.framed.clear();  // not retried: its text is not charged to the request memory
    large = body.size() >= server_detail::kTrimAfterBytes;
    std::string().swap(body);
    body_charge.Reset();
    if (large) {
      platform::ReleaseFreeHeap();  // the parse's many small allocations, freed
    }
    return true;
  }
};

// ---------------------------------------------------------------- Stream

// One admitted request's response as the driver makes it.
class Server::Stream final : public Exchange {
 public:
  // `started`: when the driver took the request up, which a non-streaming
  // deadline counts from (a request that yielded its place: when it was
  // first taken up, its response's progress carried on from `pending`).
  Stream(Server& server, Pending& pending, int wake_fd, const std::function<bool()>& on_wake,
         Clock::time_point started, bool cooperative = false);

  bool Admit(const Admission& admission) override;
  bool Next(Phase phase, std::uint64_t size) override;
  void ImageWave(std::uint32_t completed, std::uint32_t width) override;
  std::uint32_t wave_width_ = 1;
  bool Reasoning(std::string_view text) override;

  bool TranscriptDelta(std::string_view text) override;
  bool MediaWrite(std::string_view type, std::string_view bytes);
  bool FinishTranscript(std::string_view text);
  void ChargeUnreadLocked();
  bool Content(std::string_view text) override;
  bool Content(std::string_view text, std::vector<TokenLogprob>&& scores) override;
  bool ToolCall(const chat::ToolUsePart& call) override;
  bool Stopped() const override { return text_.stopped(); }
  bool Continue() override;
  // Its TTFT or ITL (/metrics), from when it was queued (Pending::emitted).
  void Generated() override;
  // Its breakdown (M6 S2), carried in `pending` across yields.
  void Paged(const Paging& paging) override { pending_.breakdown.Paged(paging); }
  void Computed(double seconds) override { pending_.breakdown.Computed(seconds); }
  void Preempted(double seconds) override { pending_.breakdown.Preempted(seconds); }
  bool Paused() const override;
  bool timed_out() const override { return timed_out_; }
  bool Yielding() const override;
  const Arrival* arrival() const override { return pending_.arrival.get(); }
  // A cooperative member that yields (Work::Yield).
  void SetYielding();

  // A yielded request's response so far, for its next Stream (Requeue, or
  // a deferral back to the queue); `taken_up`: it ran, so its next Stream
  // counts from when it was first taken up.
  void Carry(Pending& pending, bool taken_up);

  // Hands the rest of the response to the I/O thread for the backend's
  // result; the status for the log.
  int End(const std::expected<Completion, Error>& result);

  const Usage& usage() const;
  // How often the request paused for its client (backpressure).
  std::uint64_t pauses() const;

 private:
  // With the lock held.
  void Dirty();

  // `digested`: its content is already in reply_. Returns true if the caller
  // should release Server::mutex_, call memory_->Settle(), and retry once.
  bool EmitLocked(const OutputText::Out& out, bool digested = false, bool allow_settle = false);

  // With the lock held: paused, and not ended otherwise.
  bool PausedLocked() const;

  // The serial path waits here, at a completed step, while its client is
  // behind; a cooperative backend leaves the request out of its units
  // instead (Paused). False once the runtime stops, or when the request is
  // to yield its place: queued requests waited behind its pause for
  // ServerOptions::yield_after (Yielding).
  bool Backpressure();

  void Emit(const OutputText::Out& out);

  // Progress: the watchdog's beat, `next` the unit that follows (none:
  // the one under way goes on) and its expected seconds at the floors.
  void Progress(std::optional<Phase> next, double expected);

  // A beat (above), then whether the generation goes on.
  bool Check(std::optional<Phase> next, double expected);

  Server& server_;
  Pending& pending_;
  Channel& channel_;
  int wake_fd_;
  const std::function<bool()>& on_wake_;
  Clock::time_point started_;
  Clock::time_point deadline_ = Clock::time_point::max();  // a stream's: none
  Floors floors_;
  OutputText text_;
  Usage usage_;
  std::string reasoning_;             // a non-streaming response's text so far
  std::vector<TokenLogprob> scores_;  // its content tokens' scores (T6a-4)
  std::uint64_t score_bytes_ = 0;     // what they hold, charged with the text
  std::string content_;
  chat::ReplyDigest reply_;  // the reply as delivered (the fit memo's key)
  std::vector<chat::ToolUsePart> tool_calls_;
  std::uint64_t tool_count_ = 0;
  MemoryCharge tool_charge_;
  MemoryCharge text_charge_;  // theirs, in the request memory
  bool timed_out_ = false;
  bool stopping_ = false;
  bool yielding_ = false;
  std::uint64_t pauses_ = 0;  // under the server's lock
  bool cooperative_ = false;
};

// Stable addresses: Start may borrow the exchange and the parsed request
// until Retire proves every such reference has gone. Slots are never moved.
struct Server::Active {
  Pending pending;
  CooperativeBackend::Request request;
  Clock::time_point started;
  Stream exchange;
  std::unique_ptr<CooperativeBackend::Work> work;
  bool model_paused = false;

  Active(Server& server, Pending request, int wake_fd, const std::function<bool()>& on_wake)
      : pending(std::move(request)),
        request{.options = pending.request,
                .literal = pending.literal ? &*pending.literal : nullptr,
                .resume = pending.resume.get(),
                .prepared = &pending.prepared,
                .arrival = pending.arrival.get()},
        started(pending.started.value_or(Clock::now())),
        exchange(server, pending, wake_fd, on_wake, started, true) {}
};

}  // namespace llmp::runtime::api
#endif  // LLMP_RUNTIME_API_SERVER_INTERNAL_H_
