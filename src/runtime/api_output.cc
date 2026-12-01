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

namespace llmp::runtime::api {
namespace {

namespace json = base::json;
using detail::Quoted;

std::string_view FinishName(Finish finish) {
  if (finish == Finish::kStop) return "stop";
  return finish == Finish::kToolCalls ? "tool_calls" : "length";
}

std::string UsageJson(const Usage& u) {
  return std::format(R"({{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{},)"
                     R"("prompt_tokens_details":{{"cached_tokens":{}}}}})",
                     u.prompt_tokens, u.completion_tokens,
                     std::uint64_t{u.prompt_tokens} + std::uint64_t{u.completion_tokens},
                     u.cached_tokens);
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

std::optional<std::size_t> CompletionJsonBytes(std::string_view id, std::string_view model,
                                               std::string_view content,
                                               std::optional<std::string_view> reasoning,
                                               std::span<const chat::ToolUsePart> calls,
                                               std::span<const std::string> images,
                                               const std::vector<TokenLogprob>* logprobs) {
  // Fixed keys, punctuation, bounded-width integer formatting and its temporary
  // usage string. The variable payload is counted with its actual escaping.
  std::size_t bytes = 1024;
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
  if (!quoted(id) || !quoted(model) || !quoted(content) || (reasoning && !quoted(*reasoning)))
    return std::nullopt;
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

std::string CompletionJson(std::string_view id, std::int64_t created, std::string_view model,
                           std::string_view content, std::optional<std::string_view> reasoning,
                           Finish finish, const Usage& usage,
                           std::span<const chat::ToolUsePart> calls,
                           std::span<const std::string> images,
                           const std::vector<TokenLogprob>* logprobs) {
  const auto bound = CompletionJsonBytes(id, model, content, reasoning, calls, images, logprobs);
  if (!bound) {
    base::Check(false, "completion serialization exceeds addressable storage");
    return {};
  }
  std::string out;
  out.reserve(*bound + usage.llmp.size() + 16);
  out = "{\"id\":";
  json::AppendQuoted(id, out);
  out += std::format(R"(,"object":"chat.completion","created":{},"model":)", created);
  json::AppendQuoted(model, out);
  out += R"(,"choices":[{"index":0,"message":{"role":"assistant","content":)";
  // A reply of tool calls alone has no content (null, as OpenAI sends it);
  // the fixed allowance in CompletionJsonBytes covers the two extra bytes.
  if (content.empty() && !calls.empty())
    out += "null";
  else
    json::AppendQuoted(content, out);
  if (reasoning) {
    out += ",\"reasoning\":";
    json::AppendQuoted(*reasoning, out);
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
  out += R"("}],"usage":)";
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
                                            std::optional<std::string_view> stop_sequence) {
  std::size_t bytes = 1024;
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
      (stop_sequence && !quoted(*stop_sequence))) {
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
                        std::optional<std::string_view> stop_sequence) {
  const auto bound = MessageJsonBytes(id, model, content, calls, reasoning, stop_sequence);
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
      R"({{"input_tokens":{},"cache_creation_input_tokens":0,"cache_read_input_tokens":{},"output_tokens":{}}})",
      input_tokens, cached_tokens, usage.completion_tokens);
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
          prompt_scores += std::format(R"({}:{{"logprob":{:.17g},"rank":{},"decoded_token":{}}})",
                                       Quoted(std::to_string(score.id)),
                                       *clamp_logprob(score.logprob), score.rank,
                                       Quoted(score.token));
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
                      Delta delta, std::string_view text, Finish finish, std::string_view scores) {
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
      R"({{"id":{},"object":"chat.completion.chunk","created":{},"model":{},"choices":[{{)"
      R"("index":0,"delta":{},"logprobs":{},"finish_reason":{}}}]}})",
      Quoted(id), created, Quoted(model), body, logprobs,
      delta == Delta::kFinish ? Quoted(FinishName(finish)) : std::string("null"));
}

std::string ImageChunkJson(std::string_view id, std::int64_t created, std::string_view model,
                           std::span<const std::string> images) {
  std::string images_json = "{\"images\":[";
  for (std::size_t i = 0; i < images.size(); ++i) {
    if (i != 0) images_json += ',';
    images_json += R"({"type":"image_url","image_url":{"url":)";
    json::AppendQuoted(images[i], images_json);
    images_json += "}}";
  }
  images_json += "]}";

  return std::format(
      R"({{"id":{},"object":"chat.completion.chunk","created":{},"model":{},"choices":[{{)"
      R"("index":0,"delta":{},"logprobs":null,"finish_reason":null}}]}})",
      Quoted(id), created, Quoted(model), images_json);
}

std::string UsageChunkJson(std::string_view id, std::int64_t created, std::string_view model,
                           const Usage& usage) {
  return std::format(
      R"({{"id":{},"object":"chat.completion.chunk","created":{},"model":{},"choices":[],)"
      R"("usage":{}}})",
      Quoted(id), created, Quoted(model), UsageJson(usage));
}

std::string ModelJson(const ModelInfo& model, std::int64_t created) {
  // A chat model's modalities (D-046's OpenRouter `architecture`), and the
  // llmp routes beyond chat it serves (the `llmp` object, D-062).
  std::string extra;
  if (model.chat) {
    std::string inputs = R"("text")";
    if (model.vision) inputs += R"(,"image")";
    if (model.audio) inputs += R"(,"audio")";
    extra = std::format(
        R"(,"architecture":{{"input_modalities":[{}],"output_modalities":["text"]}})", inputs);
    if (model.transcription) extra += R"(,"llmp":{"transcription":true})";
  } else if (model.speech) {
    // A served speech pipeline (P6a-2g): text in, audio out, on
    // /v1/audio/speech.
    extra = R"(,"architecture":{"input_modalities":["text"],"output_modalities":["audio"]},)"
            R"("llmp":{"speech":true})";
  }
  return std::format(R"({{"id":{},"object":"model","created":{},"owned_by":"llmp"{}}})",
                     Quoted(model.name), created, extra);
}

std::string ModelsJson(const std::vector<ModelInfo>& models, std::int64_t created) {
  std::string data;
  for (const ModelInfo& m : models) {
    data += (data.empty() ? "" : ",") + ModelJson(m, created);
  }
  return std::format(R"({{"object":"list","data":[{}]}})", data);
}

std::string AnthropicModelJson(const ModelInfo& model, std::int64_t created) {
  auto t = static_cast<std::time_t>(created);
  std::tm tm{};
  gmtime_r(&t, &tm);
  std::array<char, 32> buf{};
  const std::size_t n = std::strftime(buf.data(), buf.size(), "%Y-%m-%dT%H:%M:%SZ", &tm);
  const std::string_view rfc3339(buf.data(), n);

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

std::string AnthropicModelsJson(const std::vector<ModelInfo>& models, std::int64_t created) {
  std::string data = "[";
  for (std::size_t i = 0; i < models.size(); ++i) {
    if (i != 0) data += ',';
    data += AnthropicModelJson(models[i], created);
  }
  data += ']';
  std::string first_id = "null";
  std::string last_id = "null";
  if (!models.empty()) {
    first_id.clear();
    json::AppendQuoted(models.front().name, first_id);
    last_id.clear();
    json::AppendQuoted(models.back().name, last_id);
  }
  return std::format(R"({{"data":{},"has_more":false,"first_id":{},"last_id":{}}})", data, first_id,
                     last_id);
}

}  // namespace llmp::runtime::api
