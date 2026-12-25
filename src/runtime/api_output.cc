// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <expected>
#include <format>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/check.h"
#include "base/json.h"
#include "runtime/api.h"
#include "runtime/api_openapi.h"
#include "runtime/api_wire.h"

namespace llmp::runtime::api {
namespace {

namespace json = base::json;
using detail::Quoted;

std::string_view FinishName(Finish finish) {
  if (finish == Finish::kStop) return "stop";
  return finish == Finish::kToolCalls ? "tool_calls" : "length";
}

std::string UsageJson(const Usage& u) {
  auto out =
      std::format(R"({{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{},)"
                  R"("prompt_tokens_details":{{"cached_tokens":{},"cache_write_tokens":{}}}}})",
                  u.prompt_tokens, u.completion_tokens,
                  std::uint64_t{u.prompt_tokens} + std::uint64_t{u.completion_tokens},
                  u.cached_tokens, u.cache_write_tokens);
  if (u.prediction.accepted || u.prediction.rejected) {
    out.pop_back();
    out += std::format(
        R"(,"completion_tokens_details":{{"accepted_prediction_tokens":{},"rejected_prediction_tokens":{}}}}})",
        u.prediction.accepted, u.prediction.rejected);
  }
  return out;
}

void AppendBytes(std::string_view raw, std::string& out) {
  out += '[';
  for (std::size_t i = 0; i < raw.size(); ++i) {
    if (i != 0) out += ',';
    out += std::to_string(static_cast<unsigned>(static_cast<unsigned char>(raw[i])));
  }
  out += ']';
}

// A string's JSON bound: two quotes and up to six bytes a byte.
std::size_t QuotedBound(std::string_view text) { return 2 + (6 * text.size()); }

}  // namespace

std::optional<std::size_t> ChatLogprobBytes(std::span<const TokenLogprob> scores) {
  std::size_t bytes = 64;
  const auto add = [&](std::size_t more) { return !__builtin_add_overflow(bytes, more, &bytes); };
  for (const auto& row : scores) {
    // Fixed keys and a number (at most 24 bytes), the token, its bytes (at
    // most four a byte, with the comma) and each of its top scores likewise.
    if (!add(160 + QuotedBound(row.token) + (4 * row.raw.size()))) return std::nullopt;
    for (const auto& top : row.top) {
      if (!add(128 + QuotedBound(top.token) + (4 * top.raw.size()))) return std::nullopt;
    }
  }
  return bytes;
}

void AppendChatLogprobEntries(std::span<const TokenLogprob> scores, std::string& out) {
  for (std::size_t i = 0; i < scores.size(); ++i) {
    const auto& row = scores[i];
    if (i != 0) out += ',';
    out += "{\"token\":";
    json::AppendQuoted(row.token, out);
    out += std::format(R"(,"logprob":{:.17g},"bytes":)", row.logprob.value_or(0));
    AppendBytes(row.raw, out);
    out += ",\"top_logprobs\":[";
    for (std::size_t j = 0; j < row.top.size(); ++j) {
      if (j != 0) out += ',';
      out += "{\"token\":";
      json::AppendQuoted(row.top[j].token, out);
      out += std::format(R"(,"logprob":{:.17g},"bytes":)", row.top[j].logprob);
      AppendBytes(row.top[j].raw, out);
      out += '}';
    }
    out += "]}";
  }
}

void AppendLlmp(std::string& json, std::string_view members) {
  if (members.empty() || json.empty() || json.back() != '}') return;
  json.pop_back();
  json += ",\"llmp\":{";
  json += members;
  json += "}}";
}

std::string ErrorJson(const Error& error) {
  return std::format(R"({{"error":{{"message":{},"type":{},"param":{},"code":{}}}}})",
                     Quoted(error.message), Quoted(error.type),
                     error.param.empty() ? "null" : Quoted(error.param),
                     error.code.empty() ? "null" : Quoted(error.code));
}

std::optional<std::size_t> CompletionJsonBytes(
    std::string_view id, std::string_view model, std::string_view content,
    std::optional<std::string_view> reasoning, std::span<const chat::ToolUsePart> calls,
    std::span<const std::string> images, const std::vector<TokenLogprob>* logprobs,
    std::optional<std::string_view> reasoning_signature) {
  // Fixed keys, punctuation, bounded-width integer formatting and its temporary
  // usage string. The variable payload is counted with its actual escaping.
  std::size_t bytes = 1280;
  const auto quoted = [&](std::string_view value) {
    if (__builtin_add_overflow(bytes, std::size_t{2}, &bytes)) return false;
    for (const char ch : value) {
      const auto c = static_cast<unsigned char>(ch);
      const std::size_t width = [&]() -> std::size_t {
        if (c == '"' || c == '\\' || c == '\n' || c == '\r' || c == '\t' || c == '\b' || c == '\f')
          return 2;
        return c < 0x20 ? 6 : 1;
      }();
      if (__builtin_add_overflow(bytes, width, &bytes)) return false;
    }
    return true;
  };
  if (!quoted(id) || !quoted(model) || !quoted(content)) return std::nullopt;
  if (reasoning) {
    // Emitted in both `reasoning` and `reasoning_details[].text`.
    if (!quoted(*reasoning) || !quoted(*reasoning)) return std::nullopt;
    if (__builtin_add_overflow(bytes, std::size_t{256}, &bytes)) return std::nullopt;
  }
  if (reasoning_signature && !quoted(*reasoning_signature)) return std::nullopt;
  for (const auto& call : calls) {
    if (__builtin_add_overflow(bytes, std::size_t{128}, &bytes) || !quoted(call.id) ||
        !quoted(call.name) || !quoted(call.input_json))
      return std::nullopt;
  }
  for (const auto& img : images) {
    if (__builtin_add_overflow(bytes, std::size_t{128}, &bytes) || !quoted(img))
      return std::nullopt;
  }
  if (logprobs != nullptr) {
    const auto scored = ChatLogprobBytes(*logprobs);
    if (!scored || __builtin_add_overflow(bytes, *scored, &bytes)) return std::nullopt;
  }
  return bytes;
}

std::string ChoicesJson(std::string_view id, std::int64_t created, std::string_view model,
                        std::span<const std::string> choices, const Usage& usage) {
  auto out = std::format(
      R"({{"id":{},"object":"chat.completion","created":{},"model":{},"service_tier":"{}","choices":[)",
      Quoted(id), created, Quoted(model), TierName(usage.tier));
  for (const auto& choice : choices) {
    if (&choice != &choices.front()) out += ',';
    out += choice;
  }
  out += R"(],"usage":)" + UsageJson(usage) + "}";
  AppendLlmp(out, usage.llmp);
  return out;
}
std::string CompletionJson(std::string_view id, std::int64_t created, std::string_view model,
                           std::string_view content, std::optional<std::string_view> reasoning,
                           Finish finish, const Usage& usage,
                           std::span<const chat::ToolUsePart> calls,
                           std::span<const std::string> images,
                           const std::vector<TokenLogprob>* logprobs,
                           std::optional<std::string_view> reasoning_signature,
                           std::optional<std::uint32_t> choice_only) {
  const auto bound = CompletionJsonBytes(id, model, content, reasoning, calls, images, logprobs,
                                         reasoning_signature);
  if (!bound) {
    base::Check(false, "completion serialization exceeds addressable storage");
    return {};
  }
  std::string out;
  out.reserve(*bound + usage.llmp.size() + 16);
  if (!choice_only) {
    out = "{\"id\":";
    json::AppendQuoted(id, out);
    out += std::format(R"(,"object":"chat.completion","created":{},"model":)", created);
    json::AppendQuoted(model, out);
    out += std::format(R"(,"service_tier":"{}","choices":[)", TierName(usage.tier));
  }
  out += R"({"index":)" + std::to_string(choice_only.value_or(0)) +
         R"(,"message":{"role":"assistant","content":)";
  // A reply of tool calls alone has no content (null, as OpenAI sends it);
  // the fixed allowance in CompletionJsonBytes covers the two extra bytes.
  if (content.empty() && !calls.empty())
    out += "null";
  else
    json::AppendQuoted(content, out);
  if (reasoning) {
    out += ",\"reasoning\":";
    json::AppendQuoted(*reasoning, out);
    out += R"(,"reasoning_details":[{"type":"reasoning.text","text":)";
    json::AppendQuoted(*reasoning, out);
    out += R"(,"format":"unknown","index":0)";
    if (reasoning_signature && !reasoning_signature->empty()) {
      out += ",\"signature\":";
      json::AppendQuoted(*reasoning_signature, out);
    }
    out += "}]";
  }
  if (!calls.empty()) {
    out += ",\"tool_calls\":[";
    for (std::size_t i = 0; i < calls.size(); ++i) {
      if (i != 0) out += ',';
      out += "{\"id\":";
      json::AppendQuoted(calls[i].id, out);
      out += R"(,"type":"function","function":{"name":)";
      json::AppendQuoted(calls[i].name, out);
      out += ",\"arguments\":";
      json::AppendQuoted(calls[i].input_json, out);
      out += "}}";
    }
    out += ']';
  }
  if (!images.empty()) {
    out += ",\"images\":[";
    for (std::size_t i = 0; i < images.size(); ++i) {
      if (i != 0) out += ',';
      out += R"({"type":"image_url","image_url":{"url":)";
      json::AppendQuoted(images[i], out);
      out += "}}";
    }
    out += ']';
  }
  out += "},\"logprobs\":";
  if (logprobs == nullptr) {
    out += "null";
  } else {
    // Content tokens only: no reasoning's, no tool call's (T6a-4).
    out += "{\"content\":[";
    AppendChatLogprobEntries(*logprobs, out);
    out += R"(],"refusal":null})";
  }
  out += R"(,"finish_reason":")";
  out += FinishName(finish);
  out += R"("})";
  if (choice_only) return out;
  out += R"(],"usage":)";
  out += UsageJson(usage);
  out += '}';
  AppendLlmp(out, usage.llmp);
  base::Check(out.size() <= *bound + usage.llmp.size() + 16,
              "completion serialization exceeded its paid bound");
  return out;
}

std::optional<std::size_t> MessageJsonBytes(std::string_view id, std::string_view model,
                                            std::string_view content,
                                            std::span<const chat::ToolUsePart> calls,
                                            std::optional<std::string_view> reasoning,
                                            std::optional<std::string_view> stop_sequence,
                                            std::optional<std::string_view> reasoning_signature) {
  std::size_t bytes = 1280;
  const auto quoted = [&](std::string_view value) {
    if (__builtin_add_overflow(bytes, std::size_t{2}, &bytes)) return false;
    for (const char ch : value) {
      const auto c = static_cast<unsigned char>(ch);
      const std::size_t width = [&]() -> std::size_t {
        if (c == '"' || c == '\\' || c == '\n' || c == '\r' || c == '\t' || c == '\b' || c == '\f')
          return 2;
        return c < 0x20 ? 6 : 1;
      }();
      if (__builtin_add_overflow(bytes, width, &bytes)) return false;
    }
    return true;
  };
  if (!quoted(id) || !quoted(model) || !quoted(content) || (reasoning && !quoted(*reasoning)) ||
      (stop_sequence && !quoted(*stop_sequence)) ||
      (reasoning_signature && !quoted(*reasoning_signature))) {
    return std::nullopt;
  }
  for (const auto& call : calls) {
    if (__builtin_add_overflow(bytes, std::size_t{128}, &bytes) || !quoted(call.id) ||
        !quoted(call.name) || !quoted(call.input_json)) {
      return std::nullopt;
    }
  }
  return bytes;
}

std::string MessageJson(std::string_view id, std::string_view model, std::string_view content,
                        Finish finish, const Usage& usage, std::span<const chat::ToolUsePart> calls,
                        std::optional<std::string_view> reasoning,
                        std::optional<std::string_view> stop_sequence,
                        std::optional<std::string_view> reasoning_signature) {
  const auto bound =
      MessageJsonBytes(id, model, content, calls, reasoning, stop_sequence, reasoning_signature);
  if (!bound) {
    base::Check(false, "message serialization exceeds addressable storage");
    return {};
  }
  std::string out;
  out.reserve(*bound + usage.llmp.size() + 16);
  out = "{\"id\":";
  json::AppendQuoted(id, out);
  out += R"(,"type":"message","role":"assistant","model":)";
  json::AppendQuoted(model, out);
  out += ",\"content\":[";
  bool first_block = true;
  if (reasoning && !reasoning->empty()) {
    out += R"({"type":"thinking","thinking":)";
    json::AppendQuoted(*reasoning, out);
    if (reasoning_signature && !reasoning_signature->empty()) {
      out += ",\"signature\":";
      json::AppendQuoted(*reasoning_signature, out);
    }
    out += '}';
    first_block = false;
  }
  if (!content.empty()) {
    if (!first_block) out += ',';
    out += R"({"type":"text","text":)";
    json::AppendQuoted(content, out);
    out += '}';
    first_block = false;
  }
  for (const auto& call : calls) {
    if (!first_block) out += ',';
    first_block = false;
    out += R"({"type":"tool_use","id":)";
    json::AppendQuoted(call.id, out);
    out += ",\"name\":";
    json::AppendQuoted(call.name, out);
    out += ",\"input\":";
    if (call.input_json.empty()) {
      out += "{}";
    } else {
      out += call.input_json;
    }
    out += '}';
  }
  out += "],\"stop_reason\":";
  const std::string_view reason = [&]() -> std::string_view {
    if (finish == Finish::kToolCalls || !calls.empty()) return "tool_use";
    if (finish == Finish::kLength) return "max_tokens";
    if (finish == Finish::kStopSequence || stop_sequence.has_value()) return "stop_sequence";
    return "end_turn";
  }();
  json::AppendQuoted(reason, out);
  out += ",\"stop_sequence\":";
  if (stop_sequence.has_value()) {
    json::AppendQuoted(*stop_sequence, out);
  } else {
    out += "null";
  }
  out += ",\"usage\":";
  const std::uint64_t prompt_tokens = usage.prompt_tokens;
  const std::uint64_t cached_tokens = usage.cached_tokens;
  const std::uint64_t input_tokens =
      prompt_tokens >= cached_tokens ? prompt_tokens - cached_tokens : 0;
  out += std::format(
      R"({{"input_tokens":{},"cache_creation_input_tokens":{},"cache_read_input_tokens":{},"output_tokens":{}}})",
      input_tokens, usage.cache_write_tokens, cached_tokens, usage.completion_tokens);
  out += '}';
  AppendLlmp(out, usage.llmp);
  base::Check(out.size() <= *bound + usage.llmp.size() + 16,
              "message serialization exceeded its paid bound");
  return out;
}

std::expected<std::string, Error> LiteralCompletionJson(std::string_view id, std::int64_t created,
                                                        const CompletionRequest& request,
                                                        std::string_view content,
                                                        const LiteralResult& result, Finish finish,
                                                        const Usage& usage, std::size_t max_bytes) {
  std::size_t allowance = 1024;
  const auto charge = [&](std::size_t bytes) {
    if (allowance > max_bytes || bytes > max_bytes - allowance) {
      return false;
    }
    allowance += bytes;
    return true;
  };
  const auto charge_text = [&](std::string_view text) {
    return text.size() <= max_bytes / 6 && charge(6 * text.size());
  };
  // A row's top scores: those asked for, and the supplied token beside them.
  const std::size_t most_top =
      std::size_t{std::max(
          {request.logprobs.value_or(0), request.prompt_logprobs.value_or(0), std::uint32_t{1}})} +
      1;
  constexpr double kLogprobEpsilon = 1e-5;
  const auto clamp_logprob = [](double lp) -> std::optional<double> {
    if (!std::isfinite(lp) || lp > kLogprobEpsilon) {
      return std::nullopt;
    }
    return lp > 0.0 ? 0.0 : lp;
  };
  const auto charge_rows = [&](std::span<const TokenLogprob> rows) {
    for (const auto& row : rows) {
      if (!charge(kScoreRowBytes) || !charge_text(row.token) || row.top.size() > most_top ||
          (row.logprob && !clamp_logprob(*row.logprob))) {
        return false;
      }
      for (const auto& score : row.top) {
        if (!charge(kTopScoreBytes) || !charge_text(score.token) || !clamp_logprob(score.logprob) ||
            score.rank == 0) {
          return false;
        }
      }
    }
    return true;
  };
  if (!charge_text(content) || (request.echo && !charge_text(result.prompt_text)) ||
      (request.logprobs && !charge_rows(result.logprobs)) ||
      (request.prompt_logprobs && !charge_rows(result.prompt_logprobs))) {
    return std::unexpected(Error{.status = 413,
                                 .type = "invalid_request_error",
                                 .message = "completion scores exceed the finite bounded response",
                                 .param = "logprobs",
                                 .code = "response_too_large"});
  }
  const auto arrays = [&](std::span<const TokenLogprob> rows) {
    std::string tokens = "[";
    std::string scores = "[";
    std::string top = "[";
    std::string offsets = "[";
    for (std::size_t i = 0; i < rows.size(); ++i) {
      const auto& row = rows[i];
      if (i != 0) {
        tokens += ',';
        scores += ',';
        top += ',';
        offsets += ',';
      }
      tokens += Quoted(row.token);
      scores += row.logprob ? std::format("{:.17g}", *clamp_logprob(*row.logprob)) : "null";
      offsets += std::to_string(row.text_offset);
      if (!row.logprob) {
        top += "null";
      } else {
        top += '{';
        std::map<std::string, double> unique;
        for (std::size_t j = 0; j < row.top.size(); ++j) {
          const auto& score = row.top[j];
          if (j >= *request.logprobs && score.id != row.id) {
            continue;
          }
          const double clamped = *clamp_logprob(score.logprob);
          const auto [at, inserted] = unique.try_emplace(score.token, clamped);
          if (!inserted) {
            at->second = std::max(at->second, clamped);
          }
        }
        bool first = true;
        for (const auto& [token, score] : unique) {
          if (!first) {
            top += ',';
          }
          first = false;
          top += Quoted(token) + ':' + std::format("{:.17g}", score);
        }
        top += '}';
      }
    }
    return "{\"tokens\":" + tokens + "],\"token_logprobs\":" + scores +
           "],\"top_logprobs\":" + top + "],\"text_offset\":" + offsets + "]}";
  };
  std::string text = request.echo ? result.prompt_text : std::string();
  text += content;
  std::string prompt_scores;
  if (request.prompt_logprobs) {
    prompt_scores = ",\"prompt_logprobs\":[";
    for (std::size_t i = 0; i < result.prompt_logprobs.size(); ++i) {
      if (i != 0) {
        prompt_scores += ',';
      }
      const auto& row = result.prompt_logprobs[i];
      if (!row.logprob) {
        prompt_scores += "null";
      } else {
        prompt_scores += '{';
        bool first = true;
        for (std::size_t j = 0; j < row.top.size(); ++j) {
          const auto& score = row.top[j];
          if (j >= *request.prompt_logprobs && score.id != row.id) {
            continue;
          }
          if (!first) {
            prompt_scores += ',';
          }
          first = false;
          prompt_scores +=
              std::format(R"({}:{{"logprob":{:.17g},"rank":{},"decoded_token":{}}})",
                          Quoted(std::to_string(score.id)), std::min(score.logprob, 0.0),
                          score.rank, Quoted(score.token));
        }
        prompt_scores += '}';
      }
    }
    prompt_scores += ']';
  }
  std::string body = std::format(
      R"({{"id":{},"object":"text_completion","created":{},"model":{},"choices":[{{"index":0,"text":{},"logprobs":{},"finish_reason":"{}"{}}}],"usage":{}}})",
      Quoted(id), created, Quoted(request.options.model), Quoted(text),
      request.logprobs ? arrays(result.logprobs) : "null", FinishName(finish), prompt_scores,
      UsageJson(usage));
  AppendLlmp(body, usage.llmp);
  if (body.size() > max_bytes) {
    return std::unexpected(Error{.status = 413,
                                 .type = "invalid_request_error",
                                 .message = "completion exceeds the bounded response size",
                                 .param = "logprobs",
                                 .code = "response_too_large"});
  }
  return body;
}

std::string ChunkJson(std::string_view id, std::int64_t created, std::string_view model,
                      Delta delta, std::string_view text, Finish finish, std::string_view scores,
                      std::uint32_t choice, ServiceTier tier) {
  std::string body;
  switch (delta) {
    case Delta::kRole:
      body = R"({"role":"assistant","content":""})";
      break;
    case Delta::kReasoning:
      body = "{\"reasoning\":" + Quoted(text) + "}";
      break;
    case Delta::kContent:
      body = "{\"content\":" + Quoted(text) + "}";
      break;
    case Delta::kFinish:
      body = "{}";
      break;
  }
  const std::string logprobs = scores.empty()
                                   ? std::string("null")
                                   : "{\"content\":[" + std::string(scores) + "],\"refusal\":null}";
  return std::format(
      R"({{"id":{},"object":"chat.completion.chunk","created":{},"model":{},"service_tier":"{}","choices":[{{)"
      R"("index":{},"delta":{},"logprobs":{},"finish_reason":{}}}]}})",
      Quoted(id), created, Quoted(model), TierName(tier), choice, body, logprobs,
      delta == Delta::kFinish ? Quoted(FinishName(finish)) : std::string("null"));
}

std::string ImageChunkJson(std::string_view id, std::int64_t created, std::string_view model,
                           std::span<const std::string> images, ServiceTier tier) {
  std::string images_json = "{\"images\":[";
  for (std::size_t i = 0; i < images.size(); ++i) {
    if (i != 0) images_json += ',';
    images_json += R"({"type":"image_url","image_url":{"url":)";
    json::AppendQuoted(images[i], images_json);
    images_json += "}}";
  }
  images_json += "]}";

  return std::format(
      R"({{"id":{},"object":"chat.completion.chunk","created":{},"model":{},"service_tier":"{}","choices":[{{)"
      R"("index":0,"delta":{},"logprobs":null,"finish_reason":null}}]}})",
      Quoted(id), created, Quoted(model), TierName(tier), images_json);
}

std::string UsageChunkJson(std::string_view id, std::int64_t created, std::string_view model,
                           const Usage& usage) {
  return std::format(
      R"({{"id":{},"object":"chat.completion.chunk","created":{},"model":{},"service_tier":"{}","choices":[],)"
      R"("usage":{}}})",
      Quoted(id), created, Quoted(model), TierName(usage.tier), UsageJson(usage));
}

std::string CompletionChunkJson(std::string_view id, std::int64_t created, std::string_view model,
                                std::string_view text, std::optional<Finish> finish) {
  return std::format(R"({{"id":{},"object":"text_completion","created":{},"model":{},"choices":[{{)"
                     R"("text":{},"index":0,"logprobs":null,"finish_reason":{}}}]}})",
                     Quoted(id), created, Quoted(model), Quoted(text),
                     finish ? Quoted(FinishName(*finish)) : std::string("null"));
}

std::string CompletionUsageChunkJson(std::string_view id, std::int64_t created,
                                     std::string_view model, const Usage& usage) {
  return std::format(R"({{"id":{},"object":"text_completion","created":{},"model":{},"choices":[],)"
                     R"("usage":{}}})",
                     Quoted(id), created, Quoted(model), UsageJson(usage));
}

namespace {
std::string FormatRfc3339(std::int64_t created) {
  auto t = static_cast<std::time_t>(created);
  std::tm tm{};
  gmtime_r(&t, &tm);
  std::array<char, 32> buf{};
  const std::size_t n = std::strftime(buf.data(), buf.size(), "%Y-%m-%dT%H:%M:%SZ", &tm);
  return {buf.data(), n};
}

std::string JsonStringArray(std::span<const std::string_view> items) {
  std::string out = "[";
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (i != 0) out += ',';
    json::AppendQuoted(items[i], out);
  }
  out += ']';
  return out;
}
}  // namespace

std::string ModelJson(const ModelInfo& model, std::int64_t created) {
  // D-046 OpenRouter metadata fields + D-062 `llmp` extension object.
  // Pricing and uptime are omitted, never fabricated.
  std::vector<std::string_view> inputs;
  std::vector<std::string_view> outputs;
  if (model.chat) {
    inputs.emplace_back("text");
    if (model.vision) inputs.emplace_back("image");
    if (model.audio) inputs.emplace_back("audio");
    outputs.emplace_back("text");
  } else if (model.speech) {
    inputs.emplace_back("text");
    outputs.emplace_back("audio");
  } else if (model.transcription) {
    inputs.emplace_back("audio");
    outputs.emplace_back("text");
  } else if (model.image) {
    inputs.emplace_back("text");
    outputs.emplace_back("image");
  } else if (model.video) {
    inputs.emplace_back("text");
    outputs.emplace_back("video");
  } else if (model.embedding) {
    inputs.emplace_back("text");
    if (model.vision) inputs.emplace_back("image");
    outputs.emplace_back("embeddings");
  } else if (model.rerank || model.moderation) {
    inputs.emplace_back("text");
    if (model.rerank) outputs.emplace_back("rerank");
    if (model.moderation) outputs.emplace_back("moderation");
  } else {
    inputs.emplace_back("text");
    if (model.decision && model.vision) inputs.emplace_back("image");
    if (model.decision && model.audio) inputs.emplace_back("audio");
    outputs.emplace_back("text");
  }

  std::string modality;
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    if (i != 0) modality += '+';
    modality += inputs[i];
  }
  modality += "->";
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    if (i != 0) modality += '+';
    modality += outputs[i];
  }

  const std::string tokenizer_json =
      model.tokenizer.empty() ? std::string("null") : Quoted(model.tokenizer);
  const std::string instruct_json =
      model.instruct_type.empty() ? std::string("null") : Quoted(model.instruct_type);
  const std::string context_json =
      model.context > 0 ? std::to_string(model.context) : std::string("null");
  const std::uint32_t max_comp =
      model.max_completion_tokens > 0 ? model.max_completion_tokens : model.context;
  const std::string max_comp_json =
      (model.chat && max_comp > 0) ? std::to_string(max_comp) : std::string("null");

  std::vector<std::string_view> supported_params;
  if (model.chat) {
    supported_params = {"n",
                        "prediction",
                        "service_tier",
                        "max_tokens",
                        "max_completion_tokens",
                        "temperature",
                        "top_p",
                        "top_k",
                        "min_p",
                        "stop",
                        "seed",
                        "stream",
                        "stream_options",
                        "logprobs",
                        "top_logprobs",
                        "chat_template_kwargs"};
    if (model.tools) {
      supported_params.emplace_back("tools");
      supported_params.emplace_back("tool_choice");
    }
    if (model.thinking) {
      supported_params.emplace_back("reasoning");
      supported_params.emplace_back("include_reasoning");
    }
  } else if (model.speech) {
    supported_params = {
        "voice",    "instructions", "response_format", "speed", "stream", "stream_format",
        "language", "seed",         "temperature",     "top_k", "top_p"};
  } else if (model.transcription) {
    supported_params = {"file", "language", "prompt", "temperature", "response_format", "stream"};
    if (model.word_times || model.segment_times)
      supported_params.emplace_back("timestamp_granularities");
  } else if (model.token_embeddings) {
    supported_params = {"input", "encoding_format"};
  } else if (model.embedding) {
    supported_params = {
        "encoding_format", "dimensions",           "inputs",           "normalize",      "truncate",
        "texts",           "truncation_direction", "output_dimension", "embedding_types"};
  } else if (model.image) {
    supported_params = {"prompt", "size", "n", "response_format", "seed"};
  } else if (model.video) {
    supported_params = {"prompt", "size", "seconds", "seed"};
  } else if (model.decision) {
    supported_params = {"state", "questions", "images", "audio", "decision_attention_layout"};
  }

  std::vector<std::string_view> endpoints;
  if (model.chat) {
    endpoints.emplace_back("/v1/chat/completions");
    endpoints.emplace_back("/v1/responses");
    endpoints.emplace_back("/api/chat");
    endpoints.emplace_back("/api/generate");
    endpoints.emplace_back("/v1/messages");
    endpoints.emplace_back("/v1/messages/count_tokens");
    endpoints.emplace_back("/tokenize");
    endpoints.emplace_back("/detokenize");
    endpoints.emplace_back("/v1/completions");
    if (model.fim) {
      endpoints.emplace_back("/v1/fim/completions");
      endpoints.emplace_back("/infill");
    }
    if (model.transcription) {
      endpoints.emplace_back("/v1/audio/transcriptions");
      if (model.translation) endpoints.emplace_back("/v1/audio/translations");
    }
  }
  if (model.embedding) {
    endpoints.emplace_back("/v1/embeddings");
    if (!model.token_embeddings) {
      endpoints.emplace_back("/api/embed");
      endpoints.emplace_back("/embed");
      endpoints.emplace_back("/v2/embed");
    }
  }
  if (model.rerank) {
    endpoints.insert(endpoints.end(), {"/v1/rerank", "/v2/rerank", "/rerank"});
    supported_params.insert(
        supported_params.end(),
        {"query", "documents", "top_n", "return_documents", "texts", "return_text", "raw_scores",
         "truncate", "truncation_direction", "user"});
  }
  if (model.moderation) {
    endpoints.emplace_back("/v1/moderations");
    supported_params.emplace_back("input");
  }
  if (model.decision) endpoints.emplace_back("/v1/systemone");
  if (model.image) {
    endpoints.emplace_back("/v1/images/generations");
    endpoints.emplace_back("/v1/images/edits");
    endpoints.emplace_back("/sdapi/v1/txt2img");
    endpoints.emplace_back("/sdapi/v1/img2img");
  }
  if (model.speech) endpoints.emplace_back("/v1/audio/speech");
  if (model.transcription && !model.chat) {
    endpoints.emplace_back("/v1/audio/transcriptions");
    if (model.translation) endpoints.emplace_back("/v1/audio/translations");
  }
  if (model.video) endpoints.emplace_back("/v1/videos");

  std::vector<std::string_view> alias_views;
  alias_views.reserve(model.aliases.size());
  for (const std::string& a : model.aliases) {
    alias_views.push_back(a);
  }

  std::string_view effective_repo = !model.source_repo.empty()
                                        ? std::string_view(model.source_repo)
                                        : std::string_view(model.hugging_face_id);
  std::string effective_hf_url = !model.huggingface_url.empty()
                                     ? model.huggingface_url
                                     : HuggingFaceUrlForRepo(effective_repo);

  std::vector<std::string_view> decision_layouts;
  if (model.decision) {
    decision_layouts = {"state_sees_own_question", "state_sees_no_questions",
                        "state_sees_all_questions"};
  }

  std::string default_params_json = "{}";
  if (model.has_default_parameters || model.chat) {
    const SamplingDefaults& d = model.default_parameters;
    default_params_json =
        std::format(R"({{"temperature":{:.6g},"top_p":{:.6g},"top_k":{},"min_p":{:.6g}}})",
                    d.temperature, d.top_p, d.top_k, d.min_p);
  }

  std::string out =
      std::format(R"({{"id":{},"object":"model","created":{},"owned_by":"llmp","display_name":{})",
                  Quoted(model.name), created,
                  Quoted(model.display_name.empty() ? model.name : model.display_name));
  if (!model.description.empty()) {
    out += ",\"description\":" + Quoted(model.description);
  }
  out += std::format(R"(,"default":{},"aliases":{})", model.is_default ? "true" : "false",
                     JsonStringArray(alias_views));
  if (!model.format.empty()) {
    out += ",\"format\":" + Quoted(model.format);
  }
  out += std::format(R"(,"max_slots":{})", model.max_slots);
  out += std::format(
      R"(,"context_length":{},"architecture":{{"modality":{},"input_modalities":{},)"
      R"("output_modalities":{},"tokenizer":{},"instruct_type":{}}},)"
      R"("capabilities":{{"modalities":{{"input":{},"output":{}}},"streaming":{},)"
      R"("tools":{},"reasoning":{},"json_schema":{},"vision":{},"audio":{},"fim":{},)"
      R"("rerank":{},"moderation":{},"decision_layouts":{},"endpoints":{}{}}},)"
      R"("top_provider":{{"context_length":{},"max_completion_tokens":{},"is_moderated":false}},)"
      R"("supported_parameters":{},"default_parameters":{},"per_request_limits":null)",
      context_json, Quoted(modality), JsonStringArray(inputs), JsonStringArray(outputs),
      tokenizer_json, instruct_json, JsonStringArray(inputs), JsonStringArray(outputs),
      (model.chat || model.speech || model.transcription) ? "true" : "false",
      (model.chat && model.tools) ? "true" : "false",
      (model.chat && model.thinking) ? "true" : "false", model.chat ? "true" : "false",
      model.vision ? "true" : "false", model.audio ? "true" : "false", model.fim ? "true" : "false",
      model.rerank, model.moderation, JsonStringArray(decision_layouts), JsonStringArray(endpoints),
      model.embedding ? R"(,"embedding_modalities":)" + JsonStringArray(inputs) : std::string{},
      context_json, max_comp_json, JsonStringArray(supported_params), default_params_json);
  if (!model.hugging_face_id.empty()) {
    out += ",\"hugging_face_id\":" + Quoted(model.hugging_face_id);
  }
  if (!effective_repo.empty()) {
    out += ",\"source_repo\":" + Quoted(effective_repo);
  }
  if (!effective_hf_url.empty()) {
    out += ",\"huggingface_url\":" + Quoted(effective_hf_url);
  }
  out += std::format(R"(,"tools":{},"thinking":{})", model.tools ? "true" : "false",
                     model.thinking ? "true" : "false");

  // D-062 `llmp` extension object.
  std::string llmp_members;
  const auto add_llmp = [&](std::string_view member) {
    if (!llmp_members.empty()) llmp_members += ',';
    llmp_members += member;
  };
  if (model.translation) add_llmp(R"("translation":true)");
  if (model.word_times) add_llmp(R"("word_times":true)");
  if (model.segment_times) add_llmp(R"("segment_times":true)");
  if (model.transcription) add_llmp(R"("transcription":true)");
  if (model.speech) {
    add_llmp(R"("speech":true)");
    if (model.speech_sample_rate != 0)
      add_llmp(std::format(R"("speech_sample_rate":{})", model.speech_sample_rate));
    if (!model.speech_voices.empty()) {
      const std::vector<std::string_view> voices(model.speech_voices.begin(),
                                                 model.speech_voices.end());
      add_llmp(R"("speech_voices":)" + JsonStringArray(voices));
    }
  }
  if (!model.artifact_id.empty()) {
    add_llmp("\"artifact_id\":" + Quoted(model.artifact_id));
  }
  if (!llmp_members.empty()) {
    out += ",\"llmp\":{" + llmp_members + "}";
  }
  out += '}';
  return out;
}

std::string ModelsJson(const std::vector<ModelInfo>& models, std::int64_t created) {
  std::string data;
  for (const ModelInfo& m : models) {
    data += (data.empty() ? "" : ",") + ModelJson(m, created);
  }
  return std::format(R"({{"object":"list","data":[{}]}})", data);
}

std::string AnthropicModelJson(const ModelInfo& model, std::int64_t created) {
  const std::string rfc3339 = FormatRfc3339(created);

  std::string out;
  out.reserve(256 + model.name.size() + model.display_name.size() + model.description.size());
  out = "{\"id\":";
  json::AppendQuoted(model.name, out);
  out += R"(,"type":"model","display_name":)";
  json::AppendQuoted(model.display_name.empty() ? model.name : model.display_name, out);
  if (!model.description.empty()) {
    out += ",\"description\":";
    json::AppendQuoted(model.description, out);
  }
  out += ",\"created_at\":";
  json::AppendQuoted(rfc3339, out);
  out += '}';
  return out;
}

std::string AnthropicModelsJson(const std::vector<ModelInfo>& models, std::int64_t created,
                                std::optional<std::size_t> limit) {
  const std::size_t count = limit ? std::min(models.size(), *limit) : models.size();
  const bool has_more = count < models.size();
  std::string data = "[";
  for (std::size_t i = 0; i < count; ++i) {
    if (i != 0) data += ',';
    data += AnthropicModelJson(models[i], created);
  }
  data += ']';
  std::string first_id = "null";
  std::string last_id = "null";
  if (count > 0) {
    first_id.clear();
    json::AppendQuoted(models.front().name, first_id);
    last_id.clear();
    json::AppendQuoted(models[count - 1].name, last_id);
  }
  return std::format(R"({{"data":{},"has_more":{},"first_id":{},"last_id":{}}})", data,
                     has_more ? "true" : "false", first_id, last_id);
}

std::string OllamaReply(bool generate, std::string_view model, std::int64_t created,
                        std::string_view text, std::string_view reasoning,
                        std::span<const chat::ToolUsePart> tools, std::optional<Finish> finish,
                        const Usage& usage, const RequestBreakdown::Report& durations) {
  std::string out =
      R"({"model":)" + Quoted(model) + R"(,"created_at":)" + Quoted(FormatRfc3339(created));
  out += generate ? R"(,"response":)" : R"(,"message":{"role":"assistant","content":)";
  out += Quoted(text);
  if (!reasoning.empty()) out += R"(,"thinking":)" + Quoted(reasoning);
  if (!tools.empty()) {
    out += R"(,"tool_calls":[)";
    for (std::size_t i = 0; i < tools.size(); ++i) {
      if (i) out += ",";
      out += R"({"function":{"name":)" + Quoted(tools[i].name) + R"(,"arguments":)" +
             tools[i].input_json + "}}";
    }
    out += "]";
  }
  if (!generate) out += "}";
  if (!finish) return out + R"(,"done":false})";
  return out + R"(,"done":true,"done_reason":)" +
         Quoted(*finish == Finish::kLength ? "length" : "stop") + R"(,"prompt_eval_count":)" +
         std::to_string(usage.prompt_tokens) + R"(,"eval_count":)" +
         std::to_string(usage.completion_tokens) +
         std::format(
             R"(,"total_duration":{:.0f},"load_duration":{:.0f},"prompt_eval_duration":{:.0f},"eval_duration":{:.0f}}})",
             durations.wall * 1e9, durations.paging * 1e9, durations.first_token * 1e9,
             durations.compute * 1e9);
}
std::string OllamaVersionJson(std::string_view version) {
  return std::format(R"({{"version":{}}})", Quoted(version));
}

std::string OllamaTagsJson(const std::vector<ModelInfo>& models, std::int64_t created,
                           const std::map<std::string, std::int64_t>* expiry) {
  const std::string modified_at = FormatRfc3339(created);
  std::string items;
  for (const ModelInfo& m : models) {
    if (m.token_embeddings) continue;
    if (!items.empty()) items += ',';
    const std::string families =
        m.architecture.empty() ? std::string("[]") : ("[" + Quoted(m.architecture) + "]");
    items += std::format(
        R"({{"name":{},"model":{},"modified_at":{},"size":{},"digest":{},)"
        R"("details":{{"parent_model":"","format":{},"family":{},"families":{},)"
        R"("parameter_size":{},"quantization_level":{}}}}})",
        Quoted(m.name), Quoted(m.name), Quoted(modified_at), m.size_bytes, Quoted(m.artifact_id),
        Quoted(m.format.empty() ? std::string_view("llmp") : std::string_view(m.format)),
        Quoted(m.architecture), families, Quoted(m.parameter_size), Quoted(m.quantization));
    if (expiry) {
      items.pop_back();
      items += R"(,"size_vram":)" + std::to_string(m.resident_weight_bytes);
      auto it = expiry->find(m.name);
      items += R"(,"expires_at":)" +
               (it == expiry->end() ? std::string("null") : Quoted(FormatRfc3339(it->second))) +
               "}";
    }
  }
  return std::format(R"({{"models":[{}]}})", items);
}

std::string OllamaShowJson(const ModelInfo& model) {
  const std::string families =
      model.architecture.empty() ? std::string("[]") : ("[" + Quoted(model.architecture) + "]");
  std::vector<std::string_view> caps;
  if (model.chat) {
    caps.emplace_back("completion");
    if (model.tools) caps.emplace_back("tools");
    if (model.vision) caps.emplace_back("vision");
    if (model.thinking) caps.emplace_back("thinking");
  }
  if (model.embedding && !model.token_embeddings) {
    caps.emplace_back("embedding");
  }
  std::string info = "{";
  bool first = true;
  const auto add_kv = [&](std::string_view k, std::string_view raw_val) {
    if (!first) info += ',';
    first = false;
    info += Quoted(k);
    info += ':';
    info += raw_val;
  };
  if (!model.architecture.empty()) {
    add_kv("general.architecture", Quoted(model.architecture));
  }
  if (model.context > 0) {
    const std::string key = model.architecture.empty() ? std::string("context_length")
                                                       : (model.architecture + ".context_length");
    add_kv(key, std::to_string(model.context));
  }
  if (!model.artifact_id.empty()) {
    add_kv("llmp.artifact_id", Quoted(model.artifact_id));
  }
  info += '}';
  return std::format(
      R"({{"details":{{"parent_model":"","format":{},"family":{},"families":{},)"
      R"("parameter_size":{},"quantization_level":{}}},"capabilities":{},"model_info":{}}})",
      Quoted(model.format.empty() ? std::string_view("llmp") : std::string_view(model.format)),
      Quoted(model.architecture), families, Quoted(model.parameter_size),
      Quoted(model.quantization), JsonStringArray(caps), info);
}

std::string OllamaErrorJson(std::string_view message) {
  return std::format(R"({{"error":{}}})", Quoted(message));
}

std::string DiscoveryJson(const DiscoveryInfo& info, const std::vector<ModelInfo>& models) {
  bool any_vision = false;
  bool any_audio = false;
  bool any_speech = false;
  bool any_transcription = false;
  bool any_translation = false;
  bool any_image = false;
  bool any_video = false;
  bool any_rerank = false;
  bool any_moderation = false;
  bool any_embedding = false;
  bool any_decision = false;
  bool any_thinking = false;
  for (const ModelInfo& m : models) {
    any_vision |= m.vision;
    any_audio |= m.audio;
    any_speech |= m.speech;
    any_transcription |= m.transcription;
    any_translation |= m.translation;
    any_image |= m.image;
    any_video |= m.video;
    any_rerank |= m.rerank;
    any_moderation |= m.moderation;
    any_embedding |= m.embedding;
    any_decision |= m.decision;
    any_thinking |= m.thinking;
  }
  static constexpr std::array<std::string_view, 7> kProtocols = {
      "openai", "anthropic", "ollama_discovery", "ollama", "llmp", "tei", "cohere"};
  std::vector<std::string_view> routes = {
      "GET /",
      "HEAD /",
      "GET /healthz",
      "HEAD /healthz",
      "GET /readyz",
      "HEAD /readyz",
      "GET /metrics",
      "GET /api/version",
      "GET /api/tags",
      "GET /api/ps",
      "POST /api/chat",
      "POST /api/generate",
      "POST /api/embed",
      "GET /v1/responses",
      "GET /v1/realtime",
      "POST /api/show",
      "GET /llmp/v1/discovery",
      "POST /llmp/v1/continuations/close",
      "GET /v1/models",
      "GET /v1/models/{id}",
      "POST /v1/chat/completions",
      "POST /v1/completions",
      "POST /v1/messages",
      "POST /v1/messages/count_tokens",
      "POST /tokenize",
      "POST /detokenize",
      "POST /v1/responses",
      "POST /v1/embeddings",
      "POST /embed",
      "POST /v2/embed",
      "POST /rerank",
      "POST /v1/rerank",
      "POST /v2/rerank",
      "POST /v1/moderations",
      "POST /v1/images/generations",
      "POST /v1/images/edits",
      "POST /v1/audio/speech",
      "POST /v1/audio/transcriptions",
      "POST /v1/videos",
      "GET /v1/files",
      "POST /v1/files",
      "GET /v1/files/{id}",
      "DELETE /v1/files/{id}",
      "GET /v1/files/{id}/content",
      "GET /v1/batches",
      "POST /v1/batches",
      "GET /v1/batches/{id}",
      "POST /v1/batches/{id}/cancel",
      "GET /sdapi/v1/samplers",
      "GET /sdapi/v1/schedulers",
      "GET /sdapi/v1/progress",
      "POST /sdapi/v1/interrupt",
      "POST /sdapi/v1/interrogate",
      "GET /sdapi/v1/sd-models",
  };
  if (any_translation) routes.emplace_back("POST /v1/audio/translations");
  const std::string max_queued_json =
      info.max_queued ? std::to_string(*info.max_queued) : std::string("null");
  const std::string write_inactivity_json = info.write_inactivity_seconds
                                                ? std::to_string(*info.write_inactivity_seconds)
                                                : std::string("null");
  return std::format(
      R"({{"object":"llmp.discovery","product_version":{},"api_versions":{{"inference":{},)"
      R"("reasoning_signature":{}}},"auth_required":{},"protocols":{},"routes":{},)"
      R"("limits":{{"max_body_bytes":{},"max_header_bytes":{},"max_connections":{},)"
      R"("max_queued":{},"request_inactivity_seconds":{},"write_inactivity_seconds":{},)"
      R"("idle_timeout_seconds":{},"keepalive_ms":{}}},)"
      R"("capabilities":{{"streaming":true,"tools":true,"thinking":{},"vision":{},"audio":{},)"
      R"("speech":{},"transcription":{},"translation":{},"image_generation":{},"video_generation":{},)"
      R"("embeddings":{},"rerank":{},"moderation":{},"decision":{},"speech_formats":{}}},"model_count":{}}})",
      Quoted(info.product_version), info.inference_version, info.reasoning_signature_version,
      info.auth_required ? "true" : "false", JsonStringArray(kProtocols), JsonStringArray(routes),
      info.max_body_bytes, info.max_header_bytes, info.max_connections, max_queued_json,
      info.request_inactivity_seconds, write_inactivity_json, info.idle_timeout_seconds,
      info.keepalive_ms, any_thinking ? "true" : "false", any_vision ? "true" : "false",
      any_audio ? "true" : "false", any_speech ? "true" : "false",
      any_transcription ? "true" : "false", any_translation, any_image ? "true" : "false",
      any_video ? "true" : "false", any_embedding ? "true" : "false", any_rerank, any_moderation,
      any_decision ? "true" : "false", SpeechFormatsJson(), models.size());
}

namespace {

bool ContainsCaseInsensitive(std::string_view haystack, std::string_view needle) {
  if (needle.empty() || haystack.size() < needle.size()) return false;
  const auto lower = [](char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
  };
  return !std::ranges::search(haystack, needle, [&](char a, char b) {
            return lower(a) == lower(b);
          }).empty();
}

std::string_view FirstChatModelName(std::span<const ModelInfo> models) {
  for (const ModelInfo& m : models) {
    if (IsChatOnlyModel(m)) return m.name;
  }
  return {};
}

}  // namespace

bool IsChatOnlyModel(const ModelInfo& model) {
  return model.chat && !model.image && !model.video && !model.speech && !model.transcription &&
         !model.embedding && !model.rerank && !model.moderation && !model.decision;
}

bool NeedsClaudeLocalAlias(std::string_view model_id) {
  return !ContainsCaseInsensitive(model_id, "claude") &&
         !ContainsCaseInsensitive(model_id, "anthropic");
}

std::string ClaudeLocalAliasFor(const ModelInfo& model) {
  if (NeedsClaudeLocalAlias(model.name)) {
    return std::string(kClaudeLocalAliasPrefix) + model.name;
  }
  return model.name;
}

std::vector<ModelInfo> FilterChatModels(std::span<const ModelInfo> models) {
  std::vector<ModelInfo> out;
  out.reserve(models.size());
  for (const ModelInfo& m : models) {
    if (IsChatOnlyModel(m)) {
      out.push_back(m);
    }
  }
  return out;
}

std::vector<ModelInfo> ClaudeAliasModels(std::span<const ModelInfo> models) {
  std::vector<ModelInfo> out;
  out.reserve(models.size());
  for (const ModelInfo& m : models) {
    if (!IsChatOnlyModel(m)) continue;
    ModelInfo copy = m;
    if (NeedsClaudeLocalAlias(copy.name)) {
      const std::string real_name = copy.name;
      const std::string real_display = copy.display_name.empty() ? real_name : copy.display_name;
      copy.name = std::string(kClaudeLocalAliasPrefix) + real_name;
      copy.display_name = std::format("{} (local llmp: {})", real_display, real_name);
    }
    out.push_back(std::move(copy));
  }
  return out;
}

std::optional<std::string_view> ResolveClaudeLocalAlias(std::span<const ModelInfo> models,
                                                        std::string_view requested_id) {
  for (const ModelInfo& m : models) {
    if (m.name == requested_id) return m.name;
  }
  if (!requested_id.starts_with(kClaudeLocalAliasPrefix)) {
    return std::nullopt;
  }
  const std::string_view real_id = requested_id.substr(kClaudeLocalAliasPrefix.size());
  for (const ModelInfo& m : models) {
    if (m.name == real_id && IsChatOnlyModel(m) && NeedsClaudeLocalAlias(m.name)) {
      return m.name;
    }
  }
  return std::nullopt;
}

std::string McpServerCardJson(std::string_view base_url, std::string_view version,
                              bool auth_required, bool mcp_available, std::size_t model_count) {
  const std::string mcp_url = std::format("{}/mcp", base_url);
  const std::string schemes = auth_required ? R"(["bearer"])" : "[]";
  return std::format(
      R"({{"serverInfo":{{"name":"llmpalooza","version":{}}},"protocolVersion":"2025-11-25",)"
      R"("transport":{{"type":"streamable-http","url":{}}},"endpoint":"/mcp",)"
      R"("authentication":{{"required":{},"schemes":{}}},)"
      R"("capabilities":{{"tools":true,"resources":true,"prompts":false,"streaming":true}},)"
      R"("mcp_available":{},"version":{},"models_count":{}}})",
      Quoted(version), Quoted(mcp_url), auth_required ? "true" : "false", schemes,
      mcp_available ? "true" : "false", Quoted(version), model_count);
}

std::string SkillMarkdown(std::string_view base_url, std::string_view version,
                          std::span<const ModelInfo> models) {
  const std::string_view chat_model = FirstChatModelName(models);
  const std::string_view model_example = chat_model.empty() ? "<model>" : chat_model;
  return std::format(
      "---\n"
      "name: llmpalooza\n"
      "description: Live local inference and node control API for llmpalooza ({})\n"
      "version: {}\n"
      "---\n\n"
      "# Llmpalooza API\n\n"
      "Base URL: `{}`\n\n"
      "Authentication: export `LLMP_API_KEY` (never embed raw keys in configs or prompts).\n\n"
      "## Inference Routes\n\n"
      "### List Models\n"
      "```sh\n"
      "curl -sS -H \"Authorization: Bearer $LLMP_API_KEY\" {}/v1/models\n"
      "```\n\n"
      "### Chat Completions\n"
      "```sh\n"
      "curl -sS -X POST -H \"Authorization: Bearer $LLMP_API_KEY\" \\\n"
      "  -H \"Content-Type: application/json\" \\\n"
      "  -d '{{\"model\":\"{}\",\"messages\":[{{\"role\":\"user\",\"content\":\"hello\"}}]}}' \\\n"
      "  {}/v1/chat/completions\n"
      "```\n\n"
      "### Responses API\n"
      "```sh\n"
      "curl -sS -X POST -H \"Authorization: Bearer $LLMP_API_KEY\" \\\n"
      "  -H \"Content-Type: application/json\" \\\n"
      "  -d '{{\"model\":\"{}\",\"input\":\"hello\"}}' \\\n"
      "  {}/v1/responses\n"
      "```\n\n"
      "### Images\n"
      "```sh\n"
      "curl -sS -X POST -H \"Authorization: Bearer $LLMP_API_KEY\" \\\n"
      "  -H \"Content-Type: application/json\" \\\n"
      "  -d '{{\"model\":\"<image-model>\",\"prompt\":\"a lighthouse\"}}' \\\n"
      "  {}/v1/images/generations\n"
      "curl -sS -X POST -H \"Authorization: Bearer $LLMP_API_KEY\" \\\n"
      "  -H \"Content-Type: application/json\" \\\n"
      "  -d '{{\"model\":\"<image-model>\",\"prompt\":\"brighten "
      "sky\",\"image\":\"data:image/png;base64,...\"}}' \\\n"
      "  {}/v1/images/edits\n"
      "```\n\n"
      "### Audio (Speech & Transcriptions)\n"
      "```sh\n"
      "curl -sS -X POST -H \"Authorization: Bearer $LLMP_API_KEY\" \\\n"
      "  -H \"Content-Type: application/json\" \\\n"
      "  -d '{{\"model\":\"<tts-model>\",\"input\":\"hello\"}}' \\\n"
      "  --output speech.wav {}/v1/audio/speech\n"
      "curl -sS -X POST -H \"Authorization: Bearer $LLMP_API_KEY\" \\\n"
      "  -F model=<stt-model> -F file=@clip.wav {}/v1/audio/transcriptions\n"
      "```\n\n"
      "### Video\n"
      "```sh\n"
      "curl -sS -X POST -H \"Authorization: Bearer $LLMP_API_KEY\" \\\n"
      "  -H \"Content-Type: application/json\" \\\n"
      "  -d '{{\"model\":\"<video-model>\",\"prompt\":\"ocean waves\"}}' \\\n"
      "  {}/v1/videos\n"
      "```\n\n"
      "### Decision (SystemOne)\n"
      "```sh\n"
      "curl -sS -X POST -H \"Authorization: Bearer $LLMP_API_KEY\" \\\n"
      "  -H \"Content-Type: application/json\" \\\n"
      "  -d '{{\"model\":\"<decision-model>\",\"state\":\"...\",\"questions\":[]}}' \\\n"
      "  {}/v1/systemone\n"
      "```\n\n"
      "### Embeddings\n"
      "```sh\n"
      "curl -sS -X POST -H \"Authorization: Bearer $LLMP_API_KEY\" \\\n"
      "  -H \"Content-Type: application/json\" \\\n"
      "  -d '{{\"model\":\"<embedding-model>\",\"input\":[\"hello\"]}}' \\\n"
      "  {}/v1/embeddings\n"
      "```\n\n"
      "## Control & Discovery (`/llmp/v1/*`)\n\n"
      "- `GET {}/llmp/v1/status` — live node memory and residency status\n"
      "- `POST {}/llmp/v1/warm` — warm model weights and optional conversation state\n"
      "- `POST {}/llmp/v1/release` — unload a model or close a continuation\n"
      "- `POST {}/llmp/v1/models/install` — submit an async model install job\n"
      "- `GET {}/llmp/v1/jobs` / `GET {}/llmp/v1/jobs/{{id}}` — inspect jobs\n"
      "- `GET {}/llmp/v1/client-config?client=<name>` — client setup snippet\n"
      "- `DELETE {}/llmp/v1/models/{{id}}` — remove artifact (admin key required)\n",
      base_url, version, base_url, base_url, model_example, base_url, model_example, base_url,
      base_url, base_url, base_url, base_url, base_url, base_url, base_url, base_url, base_url,
      base_url, base_url, base_url, base_url, base_url, base_url);
}

std::expected<std::string, Error> ClientConfigJson(std::string_view client,
                                                   std::string_view base_url,
                                                   std::span<const ModelInfo> models,
                                                   bool auth_required) {
  const std::string_view chat_model = FirstChatModelName(models);
  const std::string_view model_name = chat_model.empty() ? "default" : chat_model;
  std::string cli_cmd;
  std::string config_json;
  std::string config_path;

  if (client == "pi" || client == "hermes") {
    config_path = client == "pi" ? R"(,"config_path":"~/.pi/agent/models.json")"
                                 : R"(,"config_path":"~/.hermes/config.yaml")";
    const auto endpoint = Quoted(std::format("{}/v1", base_url));
    const auto* const credential =
        auth_required ? R"("key_env":"LLMP_API_KEY")" : R"("api_key":"local")";
    std::string entries;
    std::string optional;
    std::uint32_t context = 0;
    bool vision = false;
    bool embedding = false;
    bool speech = false;
    bool transcription = false;
    bool rerank = false;
    for (const auto& m : models) {
      const auto id = Quoted(m.name);
      if (IsChatOnlyModel(m)) {
        if (m.name == model_name) context = m.context;
        if (!entries.empty()) entries += ',';
        if (client == "pi") {
          entries += std::format(
              R"({{"id":{},"name":{},"contextWindow":{},"maxTokens":{},"reasoning":{},"input":{},"compat":{{"supportsStore":false,"supportsDeveloperRole":false,"supportsUsageInStreaming":true,"supportsReasoningEffort":{}}}}})",
              id, Quoted(m.display_name.empty() ? m.name : m.display_name), m.context,
              m.max_completion_tokens ? m.max_completion_tokens : m.context, m.thinking,
              m.vision ? R"(["text","image"])" : R"(["text"])", m.thinking);
        } else {
          entries += std::format(R"({}:{{"context_length":{}}})", id, m.context);
        }
        if (m.vision && !vision) {
          optional += std::format(
              R"(,"auxiliary":{{"vision":{{"provider":"custom","base_url":{},"model":{},{}}}}})",
              endpoint, id, credential);
          vision = true;
        }
      }
      const auto wire = [&](bool enabled, bool& seen, std::string_view key) {
        if (enabled && !seen) {
          optional +=
              std::format(R"(,"{}":{{"provider":"openai","openai":{{"base_url":{},"model":{}}}}})",
                          key, endpoint, id);
          seen = true;
        }
      };
      wire(m.speech, speech, "tts");
      wire(m.transcription, transcription, "stt");
      wire(m.embedding && !m.token_embeddings, embedding, "embeddings");
      wire(m.rerank, rerank, "rerank");
    }
    if (client == "pi") {
      cli_cmd = "pi --provider llmp";
      config_json = std::format(
          R"({{"providers":{{"llmp":{{"baseUrl":{},"api":"openai-completions","apiKey":{},"models":[{}]}}}}}})",
          endpoint, Quoted(auth_required ? "$LLMP_API_KEY" : "local"), entries);
    } else {
      cli_cmd = "hermes";
      config_json = std::format(
          R"({{"model":{{"provider":"custom","default":{},"base_url":{},"context_length":{},{}}},"custom_providers":[{{"name":"llmp","base_url":{},{}, "models":{{{}}}}}]{} }})",
          Quoted(model_name), endpoint, context, credential, endpoint, credential, entries,
          optional);
    }
  } else if (client == "opencode") {
    cli_cmd = std::format("OPENAI_BASE_URL={}/v1 OPENAI_API_KEY=\"${{LLMP_API_KEY}}\" opencode",
                          base_url);
    config_json = std::format(
        R"({{"provider":{{"llmp":{{"npm":"@ai-sdk/openai-compatible","options":{{"baseURL":{},"apiKey":"{{env:LLMP_API_KEY}}"}}}}}}}})",
        Quoted(std::format("{}/v1", base_url)));
  } else if (client == "claude-code") {
    std::string claude_model(model_name);
    if (NeedsClaudeLocalAlias(claude_model)) {
      claude_model = std::string(kClaudeLocalAliasPrefix) + claude_model;
    }
    cli_cmd = std::format(
        "ANTHROPIC_BASE_URL={} ANTHROPIC_AUTH_TOKEN=\"${{LLMP_API_KEY}}\" claude --model {}",
        base_url, claude_model);
    config_json = std::format(
        R"({{"env":{{"ANTHROPIC_BASE_URL":{},"ANTHROPIC_AUTH_TOKEN":"$LLMP_API_KEY","ANTHROPIC_MODEL":{}}}}})",
        Quoted(base_url), Quoted(claude_model));
  } else if (client == "codex") {
    cli_cmd =
        std::format("OPENAI_BASE_URL={}/v1 OPENAI_API_KEY=\"${{LLMP_API_KEY}}\" codex --model {}",
                    base_url, model_name);
    config_json = std::format(
        R"({{"model_provider":"llmp","model":{},"model_providers":{{"llmp":{{"name":"llmpalooza","base_url":{},"env_key":"LLMP_API_KEY","wire_api":"responses"}}}}}})",
        Quoted(model_name), Quoted(std::format("{}/v1", base_url)));
  } else if (client == "gemini") {
    cli_cmd = std::format(
        "GOOGLE_GEMINI_BASE_URL={} GEMINI_API_KEY=\"${{LLMP_API_KEY}}\" gemini --model {}",
        base_url, model_name);
    config_json = std::format(
        R"({{"env":{{"GOOGLE_GEMINI_BASE_URL":{},"GEMINI_API_KEY":"$LLMP_API_KEY"}},"model":{}}})",
        Quoted(base_url), Quoted(model_name));
  } else if (client == "antigravity") {
    cli_cmd =
        std::format("OPENAI_BASE_URL={}/v1 OPENAI_API_KEY=\"${{LLMP_API_KEY}}\" agy", base_url);
    config_json =
        std::format(R"({{"endpoint":{},"mcp_url":{},"auth_env":"LLMP_API_KEY","model":{}}})",
                    Quoted(std::format("{}/v1", base_url)), Quoted(std::format("{}/mcp", base_url)),
                    Quoted(model_name));
  } else if (client == "cursor") {
    cli_cmd = std::format("Configure OpenAI Base URL: {}/v1 (API Key: $LLMP_API_KEY)", base_url);
    config_json = std::format(R"({{"openai_base_url":{},"api_key_env":"LLMP_API_KEY","model":{}}})",
                              Quoted(std::format("{}/v1", base_url)), Quoted(model_name));
  } else if (client == "openai") {
    cli_cmd = std::format(
        "OPENAI_BASE_URL={}/v1 OPENAI_API_KEY=\"${{LLMP_API_KEY}}\" curl -sS {}/v1/models "
        "-H \"Authorization: Bearer $LLMP_API_KEY\"",
        base_url, base_url);
    config_json =
        std::format(R"({{"base_url":{},"api_key_env":"LLMP_API_KEY","default_model":{}}})",
                    Quoted(std::format("{}/v1", base_url)), Quoted(model_name));
  } else if (client == "ollama") {
    cli_cmd = std::format("OLLAMA_HOST={} ollama list", base_url);
    config_json = std::format(R"({{"host":{},"model":{}}})", Quoted(base_url), Quoted(model_name));
  } else if (client == "env") {
    cli_cmd = std::format(
        "export LLMP_BASE_URL={} OPENAI_BASE_URL={}/v1 ANTHROPIC_BASE_URL={} "
        "OPENAI_API_KEY=\"$LLMP_API_KEY\" ANTHROPIC_AUTH_TOKEN=\"$LLMP_API_KEY\"",
        base_url, base_url, base_url);
    config_json = std::format(
        R"({{"LLMP_BASE_URL":{},"OPENAI_BASE_URL":{},"ANTHROPIC_BASE_URL":{},"LLMP_API_KEY":"$LLMP_API_KEY","auth_required":{}}})",
        Quoted(base_url), Quoted(std::format("{}/v1", base_url)), Quoted(base_url),
        auth_required ? "true" : "false");
  } else {
    return std::unexpected(
        Error{.status = 400,
              .type = "invalid_request_error",
              .message = "unknown client; expected one of: opencode, claude-code, codex, gemini, "
                         "antigravity, cursor, openai, ollama, env, pi, hermes",
              .param = "client",
              .code = "invalid_client"});
  }
  return std::format(
      R"({{"client":{},"base_url":{},"auth_required":{},"auth_env":{},"model":{},"cli_command":{}{},"config":{}}})",
      Quoted(client), Quoted(base_url), auth_required ? "true" : "false", Quoted("LLMP_API_KEY"),
      Quoted(model_name), Quoted(cli_cmd), config_path, config_json);
}

}  // namespace llmp::runtime::api
