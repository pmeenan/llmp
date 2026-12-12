// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "runtime/stream_encoder.h"

#include <algorithm>
#include <format>
#include <limits>
#include <vector>

#include "base/json.h"
#include "runtime/api_fim.h"
#include "runtime/api_gemini.h"
#include "runtime/reasoning_sig.h"

namespace llmp::runtime::api {
namespace {
std::string Quote(std::string_view text) {
  std::string result;
  base::json::AppendQuoted(text, result);
  return result;
}
std::uint64_t SatAdd(std::uint64_t a, std::uint64_t b) {
  std::uint64_t out = 0;
  return __builtin_add_overflow(a, b, &out) ? std::numeric_limits<std::uint64_t>::max() : out;
}
std::uint64_t SatMul(std::uint64_t a, std::uint64_t b) {
  std::uint64_t out = 0;
  return __builtin_mul_overflow(a, b, &out) ? std::numeric_limits<std::uint64_t>::max() : out;
}
std::uint64_t QuotedBytes(std::string_view text) {
  std::uint64_t n = 2;
  for (const char ch : text) {
    const auto c = static_cast<unsigned char>(ch);
    if (c == '"' || c == '\\' || c == '\b' || c == '\f' || c == '\n' || c == '\r' || c == '\t') {
      n = SatAdd(n, 2);
    } else if (c < 0x20U) {
      n = SatAdd(n, 6);
    } else {
      n = SatAdd(n, 1);
    }
  }
  return n;
}
void Event(std::string_view name, std::string_view json, const StreamEncoder::Sink& sink) {
  std::string event;
  if (!name.empty()) {
    event = std::format("event: {}\n", name);
  }
  event += "data: ";
  event += json;
  event += "\n\n";
  sink(event);
}
}  // namespace

struct StreamEncoder::Extra {
  std::uint64_t seq = 0;
  std::string response_id;
  std::string response_model;
  std::int64_t response_created = 0;
  std::string principal_scope;
  std::string session_id;
  std::string active_item_id;
  std::string active_call_id;
  std::string active_tool_name;
  std::string active_text;
  std::vector<std::string> completed_outputs;
};

StreamEncoder::StreamEncoder(StreamRoute route) : route_(route) {}
StreamEncoder::StreamEncoder(StreamEncoder&&) noexcept = default;
StreamEncoder& StreamEncoder::operator=(StreamEncoder&&) noexcept = default;
StreamEncoder::~StreamEncoder() = default;

StreamEncoder::Extra& StreamEncoder::EnsureExtra() {
  if (!extra_) {
    extra_ = std::make_unique<Extra>();
  }
  return *extra_;
}

StreamEncoder::Status StreamEncoder::Start(const StreamIdentity& identity,
                                           std::optional<Usage> usage, const Sink& sink) {
  if (ended_) {
    return std::unexpected("stream already ended");
  }
  if (started_) {
    return {};
  }
  if (route_ == StreamRoute::kChatCompletions) {
    Event({}, ChunkJson(identity.id, identity.created, identity.model, Delta::kRole, {}), sink);
  } else if (route_ == StreamRoute::kCompletions || route_ == StreamRoute::kGemini ||
             route_ == StreamRoute::kInfill) {
    // Gemini, /v1/completions, and /infill emit no empty role chunk on start.
  } else if (route_ == StreamRoute::kResponses) {
    Extra& ex = EnsureExtra();
    ex.response_id = std::string(identity.id);
    ex.response_model = std::string(identity.model);
    ex.response_created = identity.created;
    ex.principal_scope = std::string(identity.principal_scope);
    ex.session_id = std::string(identity.session_id);
    const std::string base_resp = std::format(
        R"({{"id":{},"object":"response","created_at":{},"status":"in_progress",)"
        R"("error":null,"incomplete_details":null,"model":{},"output":[]}})",
        Quote(identity.id), identity.created, Quote(identity.model));
    Event("response.created",
          std::format(R"({{"type":"response.created","sequence_number":{},"response":{}}})",
                      ex.seq++, base_resp),
          sink);
    Event("response.in_progress",
          std::format(R"({{"type":"response.in_progress","sequence_number":{},"response":{}}})",
                      ex.seq++, base_resp),
          sink);
  } else {
    if (!usage) {
      Keepalive(sink);
      return {};
    }
    if (usage->cached_tokens > usage->prompt_tokens) {
      return std::unexpected("cached prompt tokens exceed input tokens");
    }
    if (!identity.principal_scope.empty() || !identity.session_id.empty()) {
      Extra& ex = EnsureExtra();
      ex.response_model = std::string(identity.model);
      ex.principal_scope = std::string(identity.principal_scope);
      ex.session_id = std::string(identity.session_id);
    }
    Event("message_start",
          std::format(
              R"({{"type":"message_start","message":{{"id":{},"type":"message",)"
              R"("role":"assistant","model":{},"content":[],"stop_reason":null,)"
              R"("stop_sequence":null,"usage":{{"input_tokens":{},)"
              R"("cache_creation_input_tokens":{},"cache_read_input_tokens":{},)"
              R"("output_tokens":0}}}}}})",
              Quote(identity.id), Quote(identity.model),
              usage->prompt_tokens - usage->cached_tokens, usage->cache_write_tokens,
              usage->cached_tokens),
          sink);
  }
  started_ = true;
  return {};
}

void StreamEncoder::CloseBlock(const StreamIdentity* identity, const Sink& sink) {
  if (block_ == Block::kNone) {
    return;
  }
  const std::string_view model_sv =
      identity != nullptr ? identity->model
                          : (extra_ ? std::string_view(extra_->response_model) : std::string_view{});
  const std::string_view principal_sv =
      identity != nullptr && !identity->principal_scope.empty()
          ? identity->principal_scope
          : (extra_ ? std::string_view(extra_->principal_scope) : std::string_view{});
  const std::string_view session_sv =
      identity != nullptr && !identity->session_id.empty()
          ? identity->session_id
          : (extra_ ? std::string_view(extra_->session_id) : std::string_view{});

  if (route_ == StreamRoute::kMessages) {
    if (block_ == Block::kThinking) {
      const std::string_view thinking_text =
          extra_ ? std::string_view(extra_->active_text) : std::string_view{};
      const std::string conv_scope = MakeConversationScope(model_sv, session_sv);
      const std::string sig = SignReasoningBlock(
          ReasoningSigContext{.principal_scope = principal_sv, .conversation_scope = conv_scope},
          thinking_text);
      Event("content_block_delta",
            std::format(R"({{"type":"content_block_delta","index":{},)"
                        R"("delta":{{"type":"signature_delta","signature":{}}}}})",
                        index_, Quote(sig)),
            sink);
    }
    Event("content_block_stop",
          std::format(R"({{"type":"content_block_stop","index":{}}})", index_), sink);
  } else if (route_ == StreamRoute::kResponses && extra_) {
    Extra& ex = *extra_;
    if (block_ == Block::kThinking) {
      const std::string conv_scope = MakeConversationScope(model_sv);
      const std::string sig = SignReasoningBlock(
          ReasoningSigContext{.principal_scope = principal_sv, .conversation_scope = conv_scope},
          ex.active_text);
      Event("response.reasoning_summary_text.done",
            std::format(
                R"({{"type":"response.reasoning_summary_text.done","sequence_number":{},)"
                R"("item_id":{},"output_index":{},"summary_index":0,"text":{}}})",
                ex.seq++, Quote(ex.active_item_id), index_, Quote(ex.active_text)),
            sink);
      Event("response.content_part.done",
            std::format(
                R"({{"type":"response.content_part.done","sequence_number":{},)"
                R"("item_id":{},"output_index":{},"content_index":0,)"
                R"("part":{{"type":"summary_text","text":{}}}}})",
                ex.seq++, Quote(ex.active_item_id), index_, Quote(ex.active_text)),
            sink);
      std::string item_json = std::format(
          R"({{"id":{},"type":"reasoning","status":"completed",)"
          R"("summary":[{{"type":"summary_text","text":{}}}],"signature":{}}})",
          Quote(ex.active_item_id), Quote(ex.active_text), Quote(sig));
      Event("response.output_item.done",
            std::format(
                R"({{"type":"response.output_item.done","sequence_number":{},)"
                R"("output_index":{},"item":{}}})",
                ex.seq++, index_, item_json),
            sink);
      ex.completed_outputs.push_back(std::move(item_json));
    } else if (block_ == Block::kText) {
      Event("response.output_text.done",
            std::format(
                R"({{"type":"response.output_text.done","sequence_number":{},)"
                R"("item_id":{},"output_index":{},"content_index":0,"text":{}}})",
                ex.seq++, Quote(ex.active_item_id), index_, Quote(ex.active_text)),
            sink);
      Event("response.content_part.done",
            std::format(
                R"({{"type":"response.content_part.done","sequence_number":{},)"
                R"("item_id":{},"output_index":{},"content_index":0,)"
                R"("part":{{"type":"output_text","text":{},"annotations":[]}}}})",
                ex.seq++, Quote(ex.active_item_id), index_, Quote(ex.active_text)),
            sink);
      std::string item_json = std::format(
          R"({{"id":{},"type":"message","status":"completed","role":"assistant",)"
          R"("content":[{{"type":"output_text","text":{},"annotations":[]}}]}})",
          Quote(ex.active_item_id), Quote(ex.active_text));
      Event("response.output_item.done",
            std::format(
                R"({{"type":"response.output_item.done","sequence_number":{},)"
                R"("output_index":{},"item":{}}})",
                ex.seq++, index_, item_json),
            sink);
      ex.completed_outputs.push_back(std::move(item_json));
    } else if (block_ == Block::kTool) {
      Event("response.function_call_arguments.done",
            std::format(
                R"({{"type":"response.function_call_arguments.done","sequence_number":{},)"
                R"("item_id":{},"output_index":{},"arguments":{}}})",
                ex.seq++, Quote(ex.active_item_id), index_, Quote(ex.active_text)),
            sink);
      std::string item_json = std::format(
          R"({{"id":{},"type":"function_call","status":"completed",)"
          R"("call_id":{},"name":{},"arguments":{}}})",
          Quote(ex.active_item_id), Quote(ex.active_call_id), Quote(ex.active_tool_name),
          Quote(ex.active_text));
      Event("response.output_item.done",
            std::format(
                R"({{"type":"response.output_item.done","sequence_number":{},)"
                R"("output_index":{},"item":{}}})",
                ex.seq++, index_, item_json),
            sink);
      ex.completed_outputs.push_back(std::move(item_json));
    }
  }
  if (extra_) {
    std::string().swap(extra_->active_text);
    extra_->active_item_id.clear();
    extra_->active_call_id.clear();
    extra_->active_tool_name.clear();
  }
  ++index_;  // guarded when a block starts
  block_ = Block::kNone;
}

StreamEncoder::Status StreamEncoder::Text(const StreamIdentity& identity, StreamText kind,
                                          std::string_view text, const Sink& sink,
                                          std::string_view scores) {
  if (!started_ || ended_) {
    return std::unexpected("text requires an active stream");
  }
  if (block_ == Block::kTool) {
    return std::unexpected("text cannot interrupt a tool input");
  }
  if (route_ == StreamRoute::kChatCompletions) {
    if (!text.empty() || !scores.empty()) {
      Event({},
            ChunkJson(identity.id, identity.created, identity.model,
                      kind == StreamText::kContent ? Delta::kContent : Delta::kReasoning, text,
                      Finish::kStop, scores),
            sink);
    }
    return {};
  }
  if (route_ == StreamRoute::kGemini) {
    if (!text.empty()) {
      Event({}, GeminiStreamTextChunkJson(text, kind == StreamText::kReasoning), sink);
    }
    return {};
  }
  if (route_ == StreamRoute::kCompletions) {
    if (!text.empty() && kind == StreamText::kContent) {
      Event({}, CompletionChunkJson(identity.id, identity.created, identity.model, text), sink);
    }
    return {};
  }
  if (route_ == StreamRoute::kInfill) {
    if (!text.empty() && kind == StreamText::kContent) {
      Event({}, InfillChunkJson(text, /*stop=*/false), sink);
    }
    return {};
  }
  if (text.empty()) {
    return {};
  }
  if (route_ == StreamRoute::kResponses) {
    Extra& ex = EnsureExtra();
    if (kind == StreamText::kReasoning) {
      if (block_ == Block::kText) {
        CloseBlock(&identity, sink);
      }
      if (block_ == Block::kNone) {
        if (index_ == std::numeric_limits<std::uint64_t>::max()) {
          return std::unexpected("output item index overflows");
        }
        ex.active_item_id = std::format("rs_{}_{}", identity.id, index_);
        ex.active_text.clear();
        Event("response.output_item.added",
              std::format(
                  R"({{"type":"response.output_item.added","sequence_number":{},)"
                  R"("output_index":{},"item":{{"id":{},"type":"reasoning",)"
                  R"("status":"in_progress","summary":[]}}}})",
                  ex.seq++, index_, Quote(ex.active_item_id)),
              sink);
        Event("response.content_part.added",
              std::format(
                  R"({{"type":"response.content_part.added","sequence_number":{},)"
                  R"("item_id":{},"output_index":{},"content_index":0,)"
                  R"("part":{{"type":"summary_text","text":""}}}})",
                  ex.seq++, Quote(ex.active_item_id), index_),
              sink);
        block_ = Block::kThinking;
      }
      ex.active_text += text;
      Event("response.reasoning_summary_text.delta",
            std::format(
                R"({{"type":"response.reasoning_summary_text.delta","sequence_number":{},)"
                R"("item_id":{},"output_index":{},"summary_index":0,"delta":{}}})",
                ex.seq++, Quote(ex.active_item_id), index_, Quote(text)),
            sink);
      return {};
    }
    if (block_ == Block::kThinking) {
      CloseBlock(&identity, sink);
    }
    if (block_ == Block::kNone) {
      if (index_ == std::numeric_limits<std::uint64_t>::max()) {
        return std::unexpected("output item index overflows");
      }
      ex.active_item_id = std::format("msg_{}_{}", identity.id, index_);
      ex.active_text.clear();
      Event("response.output_item.added",
            std::format(
                R"({{"type":"response.output_item.added","sequence_number":{},)"
                R"("output_index":{},"item":{{"id":{},"type":"message",)"
                R"("status":"in_progress","role":"assistant","content":[]}}}})",
                ex.seq++, index_, Quote(ex.active_item_id)),
            sink);
      Event("response.content_part.added",
            std::format(
                R"({{"type":"response.content_part.added","sequence_number":{},)"
                R"("item_id":{},"output_index":{},"content_index":0,)"
                R"("part":{{"type":"output_text","text":"","annotations":[]}}}})",
                ex.seq++, Quote(ex.active_item_id), index_),
            sink);
      block_ = Block::kText;
    }
    ex.active_text += text;
    Event("response.output_text.delta",
          std::format(
              R"({{"type":"response.output_text.delta","sequence_number":{},)"
              R"("item_id":{},"output_index":{},"content_index":0,"delta":{}}})",
              ex.seq++, Quote(ex.active_item_id), index_, Quote(text)),
          sink);
    return {};
  }

  // StreamRoute::kMessages
  if (kind == StreamText::kReasoning) {
    if (block_ == Block::kText) {
      CloseBlock(&identity, sink);
    }
    Extra& ex = EnsureExtra();
    if (block_ == Block::kNone) {
      if (index_ == std::numeric_limits<std::uint64_t>::max()) {
        return std::unexpected("content block index overflows");
      }
      ex.active_text.clear();
      Event("content_block_start",
            std::format(R"({{"type":"content_block_start","index":{},)"
                        R"("content_block":{{"type":"thinking","thinking":""}}}})",
                        index_),
            sink);
      block_ = Block::kThinking;
    }
    ex.active_text += text;
    Event("content_block_delta",
          std::format(R"({{"type":"content_block_delta","index":{},)"
                      R"("delta":{{"type":"thinking_delta","thinking":{}}}}})",
                      index_, Quote(text)),
          sink);
    return {};
  }
  if (block_ == Block::kThinking) {
    CloseBlock(&identity, sink);
  }
  if (block_ == Block::kNone) {
    if (index_ == std::numeric_limits<std::uint64_t>::max()) {
      return std::unexpected("content block index overflows");
    }
    Event("content_block_start",
          std::format(R"({{"type":"content_block_start","index":{},)"
                      R"("content_block":{{"type":"text","text":""}}}})",
                      index_),
          sink);
    block_ = Block::kText;
  }
  Event("content_block_delta",
        std::format(R"({{"type":"content_block_delta","index":{},)"
                    R"("delta":{{"type":"text_delta","text":{}}}}})",
                    index_, Quote(text)),
        sink);
  return {};
}

std::string StreamEncoder::ToolDelta(const StreamIdentity& identity, std::string_view delta) const {
  return std::format(R"({{"id":{},"object":"chat.completion.chunk","created":{},"model":{},)"
                     R"("choices":[{{"index":0,"delta":{{"tool_calls":[{{"index":{},{}}}]}},)"
                     R"("logprobs":null,"finish_reason":null}}]}})",
                     Quote(identity.id), identity.created, Quote(identity.model), index_, delta);
}

StreamEncoder::Status StreamEncoder::ToolStart(const StreamIdentity& identity, std::string_view id,
                                               std::string_view name, const Sink& sink) {
  if (!started_ || ended_ || block_ == Block::kTool) {
    return std::unexpected("tool start requires an active stream without a tool input");
  }
  if (route_ == StreamRoute::kCompletions || route_ == StreamRoute::kInfill) {
    return std::unexpected("tool calls are not supported on completion or infill streams");
  }
  // Closing a text or thinking block consumes an index before the tool's own index.
  if (index_ >= std::numeric_limits<std::uint64_t>::max() -
                    ((block_ == Block::kText || block_ == Block::kThinking) ? 1U : 0U)) {
    return std::unexpected("content block index overflows");
  }
  CloseBlock(&identity, sink);
  if (route_ == StreamRoute::kMessages) {
    Event("content_block_start",
          std::format(R"({{"type":"content_block_start","index":{},)"
                      R"("content_block":{{"type":"tool_use","id":{},"name":{},"input":{{}}}}}})",
                      index_, Quote(id), Quote(name)),
          sink);
  } else if (route_ == StreamRoute::kGemini) {
    Extra& ex = EnsureExtra();
    ex.active_tool_name = std::string(name);
    ex.active_text.clear();
  } else if (route_ == StreamRoute::kResponses) {
    Extra& ex = EnsureExtra();
    ex.active_item_id = std::format("fc_{}_{}", identity.id, index_);
    ex.active_call_id = std::string(id);
    ex.active_tool_name = std::string(name);
    ex.active_text.clear();
    Event("response.output_item.added",
          std::format(
              R"({{"type":"response.output_item.added","sequence_number":{},)"
              R"("output_index":{},"item":{{"id":{},"type":"function_call",)"
              R"("status":"in_progress","call_id":{},"name":{},"arguments":""}}}})",
              ex.seq++, index_, Quote(ex.active_item_id), Quote(id), Quote(name)),
          sink);
  } else {
    Event({},
          ToolDelta(identity, std::format(R"("id":{},"type":"function",)"
                                          R"("function":{{"name":{},"arguments":""}})",
                                          Quote(id), Quote(name))),
          sink);
  }
  block_ = Block::kTool;
  return {};
}

StreamEncoder::Status StreamEncoder::ToolInput(const StreamIdentity& identity,
                                               std::string_view fragment, const Sink& sink) {
  if (!started_ || ended_ || block_ != Block::kTool) {
    return std::unexpected("tool input requires an open tool block");
  }
  if (route_ == StreamRoute::kCompletions || route_ == StreamRoute::kInfill) {
    return std::unexpected("tool calls are not supported on completion or infill streams");
  }
  std::string joined(tail_.data(), tail_size_);
  joined += fragment;
  std::size_t complete = joined.size();
  if (const auto invalid = base::json::FirstInvalidUtf8(joined)) {
    // The only accepted invalid suffix is a valid but incomplete character.
    const std::string_view suffix = std::string_view(joined).substr(*invalid);
    const auto lead = static_cast<unsigned char>(suffix[0]);
    const std::size_t width = [&]() -> std::size_t {
      if (lead >= 0xc2 && lead <= 0xdf) return 2U;
      if (lead >= 0xe0 && lead <= 0xef) return 3U;
      if (lead >= 0xf0 && lead <= 0xf4) return 4U;
      return 0U;
    }();
    if (width == 0 || suffix.size() >= width ||
        !std::ranges::all_of(suffix.substr(1),
                             [](char ch) {
                               const auto c = static_cast<unsigned char>(ch);
                               return c >= 0x80 && c <= 0xbf;
                             }) ||
        (suffix.size() >= 2 && ((lead == 0xe0 && static_cast<unsigned char>(suffix[1]) < 0xa0) ||
                                (lead == 0xed && static_cast<unsigned char>(suffix[1]) >= 0xa0) ||
                                (lead == 0xf0 && static_cast<unsigned char>(suffix[1]) < 0x90) ||
                                (lead == 0xf4 && static_cast<unsigned char>(suffix[1]) >= 0x90)))) {
      return std::unexpected("tool input contains invalid UTF-8");
    }
    complete = *invalid;
  }
  tail_size_ = static_cast<std::uint8_t>(joined.size() - complete);
  std::ranges::copy(std::string_view(joined).substr(complete), tail_.begin());
  const std::string_view text(joined.data(), complete);
  if (text.empty()) {
    return {};
  }
  if (route_ == StreamRoute::kMessages) {
    Event("content_block_delta",
          std::format(R"({{"type":"content_block_delta","index":{},)"
                      R"("delta":{{"type":"input_json_delta","partial_json":{}}}}})",
                      index_, Quote(text)),
          sink);
  } else if (route_ == StreamRoute::kGemini) {
    if (extra_) {
      extra_->active_text += text;
    }
  } else if (route_ == StreamRoute::kResponses) {
    Extra& ex = EnsureExtra();
    ex.active_text += text;
    Event("response.function_call_arguments.delta",
          std::format(
              R"({{"type":"response.function_call_arguments.delta","sequence_number":{},)"
              R"("item_id":{},"output_index":{},"delta":{}}})",
              ex.seq++, Quote(ex.active_item_id), index_, Quote(text)),
          sink);
  } else {
    Event({}, ToolDelta(identity, std::format(R"("function":{{"arguments":{}}})", Quote(text))),
          sink);
  }
  return {};
}

StreamEncoder::Status StreamEncoder::ToolEnd(const Sink& sink) {
  if (!started_ || ended_ || block_ != Block::kTool) {
    return std::unexpected("tool end requires an open tool block");
  }
  if (tail_size_ != 0) {
    return std::unexpected("tool input ends inside a UTF-8 character");
  }
  if (route_ == StreamRoute::kGemini) {
    if (extra_) {
      Event({}, GeminiStreamFunctionCallChunkJson(extra_->active_tool_name, extra_->active_text),
            sink);
      extra_->active_tool_name.clear();
      extra_->active_text.clear();
    }
  }
  CloseBlock(nullptr, sink);
  return {};
}

StreamEncoder::Status StreamEncoder::End(const StreamIdentity& identity, StreamStop stop,
                                         const Usage& usage, bool include_usage, const Sink& sink,
                                         std::optional<std::string_view> stop_sequence) {
  if (!started_ || ended_ || block_ == Block::kTool) {
    return std::unexpected("finish requires an active stream without an open tool input");
  }
  if (route_ == StreamRoute::kMessages && usage.cached_tokens > usage.prompt_tokens) {
    return std::unexpected("cached prompt tokens exceed input tokens");
  }
  CloseBlock(&identity, sink);
  if (route_ == StreamRoute::kGemini) {
    const Finish f = stop == StreamStop::kLength ? Finish::kLength : Finish::kStop;
    Event({}, GeminiStreamFinishChunkJson(identity.model, f, usage), sink);
    extra_.reset();
    ended_ = true;
    return {};
  }
  if (route_ == StreamRoute::kInfill) {
    const Finish f = [&] {
      if (stop == StreamStop::kLength) return Finish::kLength;
      if (stop == StreamStop::kStopSequence || stop_sequence.has_value()) {
        return Finish::kStopSequence;
      }
      return Finish::kStop;
    }();
    Event({}, InfillChunkJson({}, /*stop=*/true, &usage, f, stop_sequence), sink);
    extra_.reset();
    ended_ = true;
    return {};
  }
  if (route_ == StreamRoute::kChatCompletions) {
    if (stop == StreamStop::kToolUse) {
      // The tool finish shares the chunk envelope, but no tool delta.
      Event(
          {},
          std::format(
              R"({{"id":{},"object":"chat.completion.chunk","created":{},"model":{},)"
              R"("choices":[{{"index":0,"delta":{{}},"logprobs":null,"finish_reason":"tool_calls"}}]}})",
              Quote(identity.id), identity.created, Quote(identity.model)),
          sink);
    } else {
      std::string finish = ChunkJson(
          identity.id, identity.created, identity.model, Delta::kFinish, {},
          (stop == StreamStop::kStop || stop == StreamStop::kStopSequence) ? Finish::kStop
                                                                           : Finish::kLength);
      // The `llmp` object rides the finish chunk (P3a-3c's image fit).
      AppendLlmp(finish, usage.llmp);
      Event({}, finish, sink);
    }
    if (include_usage) {
      Event({}, UsageChunkJson(identity.id, identity.created, identity.model, usage), sink);
    }
    sink("data: [DONE]\n\n");
  } else if (route_ == StreamRoute::kCompletions) {
    const Finish reason = (stop == StreamStop::kStop || stop == StreamStop::kStopSequence)
                              ? Finish::kStop
                              : Finish::kLength;
    std::string finish = CompletionChunkJson(identity.id, identity.created, identity.model, {},
                                             reason);
    AppendLlmp(finish, usage.llmp);
    Event({}, finish, sink);
    if (include_usage) {
      Event({}, CompletionUsageChunkJson(identity.id, identity.created, identity.model, usage),
            sink);
    }
    sink("data: [DONE]\n\n");
  } else if (route_ == StreamRoute::kResponses) {
    Extra& ex = EnsureExtra();
    const bool incomplete = stop == StreamStop::kLength;
    const std::string_view event_name = incomplete ? "response.incomplete" : "response.completed";
    const std::string_view status = incomplete ? "incomplete" : "completed";
    std::string outputs = "[";
    for (std::size_t i = 0; i < ex.completed_outputs.size(); ++i) {
      if (i != 0) outputs += ',';
      outputs += ex.completed_outputs[i];
    }
    outputs += ']';
    const std::uint64_t total_tokens =
        std::uint64_t{usage.prompt_tokens} + std::uint64_t{usage.completion_tokens};
    std::string resp = std::format(
        R"({{"id":{},"object":"response","created_at":{},"status":{},"error":null,)"
        R"("incomplete_details":{},"model":{},"output":{},)"
        R"("usage":{{"input_tokens":{},"input_tokens_details":{{"cached_tokens":{}}},)"
        R"("output_tokens":{},"output_tokens_details":{{"reasoning_tokens":{}}},)"
        R"("total_tokens":{}}}}})",
        Quote(identity.id), identity.created, Quote(status),
        incomplete ? R"({"reason":"max_output_tokens"})" : "null", Quote(identity.model), outputs,
        usage.prompt_tokens, usage.cached_tokens, usage.completion_tokens, usage.reasoning_tokens,
        total_tokens);
    AppendLlmp(resp, usage.llmp);
    Event(event_name,
          std::format(R"({{"type":{},"sequence_number":{},"response":{}}})", Quote(event_name),
                      ex.seq++, resp),
          sink);
  } else {
    const std::string_view reason = [&]() -> std::string_view {
      if (stop == StreamStop::kToolUse) return "tool_use";
      if (stop == StreamStop::kLength) return "max_tokens";
      if (stop == StreamStop::kStopSequence || stop_sequence.has_value()) return "stop_sequence";
      return "end_turn";
    }();
    const std::string stop_seq_json = stop_sequence.has_value() ? Quote(*stop_sequence) : "null";
    std::string delta = std::format(
        R"({{"type":"message_delta","delta":{{"stop_reason":{},)"
        R"("stop_sequence":{}}},"usage":{{"input_tokens":{},)"
        R"("cache_creation_input_tokens":{},"cache_read_input_tokens":{},)"
        R"("output_tokens":{}}}}})",
        Quote(reason), stop_seq_json, usage.prompt_tokens - usage.cached_tokens,
        usage.cache_write_tokens, usage.cached_tokens, usage.completion_tokens);
    AppendLlmp(delta, usage.llmp);
    Event("message_delta", delta, sink);
    Event("message_stop", R"({"type":"message_stop"})", sink);
  }
  extra_.reset();
  ended_ = true;
  return {};
}

void StreamEncoder::Keepalive(const Sink& sink) const {
  if (ended_) {
    return;
  }
  if (route_ == StreamRoute::kMessages) {
    Event("ping", R"({"type":"ping"})", sink);
  } else {
    sink(": keepalive\n\n");
  }
}

std::string StreamEncoder::ErrorBody(const Error& error) const {
  if (route_ == StreamRoute::kGemini) {
    return GeminiErrorJson(error);
  }
  if (route_ == StreamRoute::kChatCompletions || route_ == StreamRoute::kCompletions ||
      route_ == StreamRoute::kResponses || route_ == StreamRoute::kInfill) {
    return ErrorJson(error);
  }
  const std::string_view type = [&]() -> std::string_view {
    if (error.status == 401) return "authentication_error";
    if (error.status == 403) return "permission_error";
    if (error.status == 404) return "not_found_error";
    if (error.status == 413) return "request_too_large";
    if (error.status == 429) return "rate_limit_error";
    if (error.status == 503) return "overloaded_error";
    if (error.status >= 500) return "api_error";
    return "invalid_request_error";
  }();
  std::string message = error.message;
  if (error.code == "context_length_exceeded" &&
      message.find("prompt is too long") == std::string::npos) {
    message = "prompt is too long: " + message;
  }
  return std::format(R"({{"type":"error","error":{{"type":{},"message":{}}}}})", Quote(type),
                     Quote(message));
}

void StreamEncoder::Fail(const Error& error, const Sink& sink) {
  if (!ended_) {
    if (route_ == StreamRoute::kResponses) {
      Extra& ex = EnsureExtra();
      std::string().swap(ex.active_text);
      std::vector<std::string>().swap(ex.completed_outputs);
      Event("response.failed",
            std::format(
                R"({{"type":"response.failed","sequence_number":{},)"
                R"("response":{{"id":{},"object":"response","created_at":{},"status":"failed",)"
                R"("model":{},"error":{{"code":{},"message":{}}},"output":[]}}}})",
                ex.seq++, Quote(ex.response_id), ex.response_created, Quote(ex.response_model),
                Quote(error.code.empty() ? std::string_view(error.type)
                                         : std::string_view(error.code)),
                Quote(error.message)),
            sink);
    } else {
      Event(route_ == StreamRoute::kMessages ? "error" : "", ErrorBody(error), sink);
    }
    extra_.reset();
    ended_ = true;
    tail_size_ = 0;
  }
}

std::uint64_t StreamEncoder::RetainedBytes() const {
  if (!extra_) {
    return 0;
  }
  std::uint64_t total = sizeof(Extra);
  total = SatAdd(total, extra_->response_id.capacity());
  total = SatAdd(total, extra_->response_model.capacity());
  total = SatAdd(total, extra_->principal_scope.capacity());
  total = SatAdd(total, extra_->session_id.capacity());
  total = SatAdd(total, extra_->active_item_id.capacity());
  total = SatAdd(total, extra_->active_call_id.capacity());
  total = SatAdd(total, extra_->active_tool_name.capacity());
  total = SatAdd(total, extra_->active_text.capacity());
  total = SatAdd(total, SatMul(extra_->completed_outputs.capacity(), sizeof(std::string)));
  for (const auto& item : extra_->completed_outputs) {
    total = SatAdd(total, item.capacity());
  }
  return total;
}

StreamEncoder::MemoryEstimate StreamEncoder::EstimateTextMemory(StreamText kind,
                                                                std::string_view text) const {
  MemoryEstimate est;
  if (text.empty()) {
    return est;
  }
  if (route_ == StreamRoute::kResponses) {
    const bool switching = (kind == StreamText::kReasoning && block_ == Block::kText) ||
                           (kind == StreamText::kContent && block_ == Block::kThinking);
    if (switching && extra_) {
      const std::uint64_t q_text = QuotedBytes(extra_->active_text);
      const std::uint64_t q_id = QuotedBytes(extra_->active_item_id);
      const std::uint64_t per_event = SatAdd(SatAdd(q_text, q_id), 280);
      est.output_bytes = SatAdd(SatMul(3, per_event), 128);
      est.retained_delta = SatAdd(SatAdd(per_event, text.size()), 128);
      est.scratch_bytes = SatAdd(SatMul(2, per_event), 256);
      return est;
    }
    if (!extra_) {
      est.retained_delta = SatAdd(sizeof(Extra) + 256, text.size());
      return est;
    }
    const std::size_t cur_size = (block_ == Block::kNone) ? 0U : extra_->active_text.size();
    const std::size_t cur_cap = extra_->active_text.capacity();
    const std::uint64_t need = SatAdd(cur_size, text.size());
    if (need > cur_cap) {
      const std::uint64_t new_cap = std::max<std::uint64_t>(need, SatMul(cur_cap, 2));
      est.retained_delta = new_cap - cur_cap;
    }
    return est;
  }
  if (route_ == StreamRoute::kMessages && kind == StreamText::kReasoning) {
    if (!extra_) {
      est.retained_delta = SatAdd(sizeof(Extra) + 128, text.size());
      return est;
    }
    const std::size_t cur_size = (block_ == Block::kThinking) ? extra_->active_text.size() : 0U;
    const std::size_t cur_cap = extra_->active_text.capacity();
    const std::uint64_t need = SatAdd(cur_size, text.size());
    if (need > cur_cap) {
      const std::uint64_t new_cap = std::max<std::uint64_t>(need, SatMul(cur_cap, 2));
      est.retained_delta = new_cap - cur_cap;
    }
  }
  return est;
}

StreamEncoder::MemoryEstimate StreamEncoder::EstimateToolStartMemory(std::string_view id,
                                                                     std::string_view name) const {
  MemoryEstimate est;
  const std::uint64_t q_call_id = QuotedBytes(id);
  const std::uint64_t q_name = QuotedBytes(name);
  if (route_ == StreamRoute::kResponses) {
    if ((block_ == Block::kText || block_ == Block::kThinking) && extra_) {
      const std::uint64_t q_text = QuotedBytes(extra_->active_text);
      const std::uint64_t q_id = QuotedBytes(extra_->active_item_id);
      const std::uint64_t per_event = SatAdd(SatAdd(q_text, q_id), 280);
      const std::uint64_t vec_growth =
          extra_->completed_outputs.size() == extra_->completed_outputs.capacity()
              ? SatMul(std::max<std::size_t>(1, extra_->completed_outputs.capacity()),
                       sizeof(std::string))
              : 0;
      est.output_bytes = SatAdd(SatMul(3, per_event), 128);
      est.retained_delta = SatAdd(SatAdd(per_event, vec_growth), 128);
      est.scratch_bytes = SatAdd(SatMul(2, per_event), 256);
    } else if (!extra_) {
      est.retained_delta = sizeof(Extra);
    }
    const std::uint64_t resp_id_len = extra_ ? extra_->response_id.size() : 64;
    const std::uint64_t q_item_id = SatAdd(SatMul(resp_id_len, 6), 32);
    const std::uint64_t added_event = SatAdd(SatAdd(q_item_id, SatAdd(q_call_id, q_name)), 320);
    est.output_bytes = SatAdd(est.output_bytes, added_event);
    est.retained_delta =
        SatAdd(est.retained_delta, SatAdd(SatAdd(id.size(), name.size()), SatAdd(resp_id_len, 64)));
    est.scratch_bytes = SatAdd(est.scratch_bytes, SatAdd(added_event, 128));
    return est;
  }
  if (route_ == StreamRoute::kMessages) {
    const std::uint64_t base =
        SatAdd(SatAdd(q_call_id, q_name), block_ == Block::kThinking ? 384 : 256);
    est.output_bytes = base;
    est.scratch_bytes = base;
    return est;
  }
  if (route_ == StreamRoute::kGemini) {
    est.retained_delta = SatAdd(extra_ ? 0 : sizeof(Extra), name.size());
    return est;
  }
  const std::uint64_t base = SatAdd(SatAdd(q_call_id, q_name), 256);
  est.output_bytes = base;
  est.scratch_bytes = base;
  return est;
}

StreamEncoder::MemoryEstimate StreamEncoder::EstimateEndMemory(const StreamIdentity& identity,
                                                               const Usage& usage) const {
  MemoryEstimate est;
  if (route_ == StreamRoute::kResponses) {
    std::uint64_t open_item_bytes = 0;
    std::uint64_t close_output_bytes = 0;
    if (block_ != Block::kNone && extra_) {
      const std::uint64_t q_text = QuotedBytes(extra_->active_text);
      const std::uint64_t q_id = QuotedBytes(extra_->active_item_id);
      if (block_ == Block::kText) {
        open_item_bytes = SatAdd(SatAdd(q_text, q_id), 160);
        close_output_bytes = SatAdd(SatMul(3, SatAdd(SatAdd(q_text, q_id), 220)), 128);
      } else if (block_ == Block::kThinking) {
        open_item_bytes = SatAdd(SatAdd(q_text, q_id), 280);
        close_output_bytes = SatAdd(SatMul(3, SatAdd(SatAdd(q_text, q_id), 280)), 128);
      } else if (block_ == Block::kTool) {
        const std::uint64_t tool_meta =
            SatAdd(QuotedBytes(extra_->active_call_id), QuotedBytes(extra_->active_tool_name));
        open_item_bytes = SatAdd(SatAdd(SatAdd(q_text, q_id), tool_meta), 180);
        close_output_bytes =
            SatAdd(SatMul(2, SatAdd(SatAdd(SatAdd(q_text, q_id), tool_meta), 220)), 128);
      }
    }
    std::uint64_t completed_bytes = SatAdd(open_item_bytes, 2);
    if (extra_) {
      for (const auto& item : extra_->completed_outputs) {
        completed_bytes = SatAdd(completed_bytes, SatAdd(item.size(), 1));
      }
    }
    const std::uint64_t final_event_bytes =
        SatAdd(completed_bytes,
               SatAdd(SatAdd(QuotedBytes(identity.id), QuotedBytes(identity.model)),
                      SatAdd(usage.llmp.size(), 640)));
    est.retained_delta = open_item_bytes;
    est.output_bytes = SatAdd(close_output_bytes, SatAdd(final_event_bytes, 128));
    est.scratch_bytes = SatAdd(completed_bytes, SatMul(3, final_event_bytes));
    return est;
  }
  const std::uint64_t base = SatAdd(SatAdd(QuotedBytes(identity.id), QuotedBytes(identity.model)),
                                    SatAdd(usage.llmp.size(), 1024));
  est.output_bytes = base;
  est.scratch_bytes = base;
  return est;
}
}  // namespace llmp::runtime::api
