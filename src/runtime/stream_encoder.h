// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Route-owned SSE serialization. The sink consumes one complete event during
// the call; neither it nor input views are retained. HTTP chunking, request
// memory, backpressure and cancellation remain the channel's responsibility.
#ifndef LLMP_RUNTIME_STREAM_ENCODER_H_
#define LLMP_RUNTIME_STREAM_ENCODER_H_

#include <array>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include "runtime/api.h"

namespace llmp::runtime::api {

enum class StreamRoute : std::uint8_t {
  kChatCompletions,
  kCompletions,
  kMessages,
  kResponses,
  kGemini,
  kInfill,
};
enum class StreamText : std::uint8_t { kContent, kReasoning };
enum class StreamStop : std::uint8_t { kStop, kLength, kToolUse, kStopSequence };

struct StreamIdentity {
  ServiceTier tier = ServiceTier::kInteractive;
  std::string_view id;
  std::string_view model;
  std::int64_t created = 0;
  std::string_view principal_scope = {};
  std::string_view session_id = {};
  std::uint32_t choice = 0;
  bool last_choice = true;
};

class StreamEncoder {
 public:
  using Sink = std::function<void(std::string_view)>;
  using Status = std::expected<void, std::string_view>;

  struct MemoryEstimate {
    std::uint64_t retained_delta = 0;  // additional retained bytes in StreamEncoder
    std::uint64_t output_bytes = 0;    // bytes emitted to sink (incl. chunk framing slack)
    std::uint64_t scratch_bytes = 0;   // transient peak bytes during serialization
  };

  explicit StreamEncoder(StreamRoute route = StreamRoute::kChatCompletions);
  StreamEncoder(StreamEncoder&&) noexcept;
  StreamEncoder& operator=(StreamEncoder&&) noexcept;
  StreamEncoder(const StreamEncoder&) = delete;
  StreamEncoder& operator=(const StreamEncoder&) = delete;
  ~StreamEncoder();

  // Idempotent: the queue may open the stream before the driver admits it.
  // Messages sends pings until prompt usage is known, then message_start;
  // OpenAI Chat sends its role immediately; Responses sends response.created
  // and response.in_progress immediately.
  Status Start(const StreamIdentity& identity, std::optional<Usage> usage, const Sink& sink);
  // Text comes from the tokenizer's complete UTF-8 output; tool inputs may
  // instead split a UTF-8 character between arbitrary JSON fragments.
  // `scores` (the chat route's content): the delta's tokens' logprobs entries
  // (AppendChatLogprobEntries), carried by the same chunk.
  Status Text(const StreamIdentity& identity, StreamText kind, std::string_view text,
              const Sink& sink, std::string_view scores = {});
  // Tools are serialized one block at a time. The extractor owns JSON syntax
  // and tool identity. Input forwards fragments, without parsing or retaining
  // the whole JSON document; at most three trailing UTF-8 bytes are retained.
  Status ToolStart(const StreamIdentity& identity, std::string_view id, std::string_view name,
                   const Sink& sink);
  Status ToolInput(const StreamIdentity& identity, std::string_view fragment, const Sink& sink);
  Status ToolEnd(const Sink& sink);
  Status End(const StreamIdentity& identity, StreamStop stop, const Usage& usage,
             bool include_usage, const Sink& sink,
             std::optional<std::string_view> stop_sequence = std::nullopt);
  void Keepalive(const Sink& sink) const;
  // A terminal error emits no successful finish marker. Also works before
  // Start (e.g. Messages sent queue pings but admission subsequently failed).
  void Fail(const Error& error, const Sink& sink);
  std::string ErrorBody(const Error& error) const;
  // Heap bytes currently retained by the encoder (e.g. Responses active_text
  // and completed_outputs, Messages thinking buffer, Gemini tool buffer).
  std::uint64_t RetainedBytes() const;
  // Upper bound on additional memory required for the next Text() call,
  // including any implicit CloseBlock() on a block-type switch.
  MemoryEstimate EstimateTextMemory(StreamText kind, std::string_view text) const;
  // Upper bound on additional memory required for the next ToolStart() call,
  // including any implicit CloseBlock() on a preceding text or reasoning block.
  MemoryEstimate EstimateToolStartMemory(std::string_view id, std::string_view name) const;
  // Upper bound on memory required for End() (closing any open block plus
  // serializing the final summary event such as Responses response.completed).
  MemoryEstimate EstimateEndMemory(const StreamIdentity& identity, const Usage& usage) const;

 private:
  struct Extra;
  Extra& EnsureExtra();
  enum class Block : std::uint8_t { kNone, kThinking, kText, kTool };
  void CloseBlock(const StreamIdentity* identity, const Sink& sink);
  std::string ToolDelta(const StreamIdentity& identity, std::string_view delta) const;
  StreamRoute route_;
  bool started_ = false;
  bool ended_ = false;
  Block block_ = Block::kNone;
  std::array<char, 3> tail_{};
  std::uint8_t tail_size_ = 0;
  std::uint64_t index_ = 0;  // Messages content block, OpenAI tool call, Responses output_index
  std::unique_ptr<Extra> extra_;
};

}  // namespace llmp::runtime::api
#endif  // LLMP_RUNTIME_STREAM_ENCODER_H_
