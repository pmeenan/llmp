// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "mcp/mcp_tools.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <format>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/json.h"
#include "base/media.h"
#include "mcp/client_snippets.h"

namespace llmp::mcp {
namespace {

constexpr std::string_view kProtocolVersionDefault = "2025-11-25";

std::string Quoted(std::string_view s) {
  std::string out;
  base::json::AppendQuoted(s, out);
  return out;
}

std::string LowerAscii(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (char ch : s) {
    out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
  }
  return out;
}

bool IsValidSafeId(std::string_view id, std::size_t max_len = 160) {
  if (id.empty() || id.size() > max_len) return false;
  if (id == "." || id == ".." || id.find("..") != std::string_view::npos) return false;
  return std::ranges::all_of(id, [](char ch) {
    const auto c = static_cast<unsigned char>(ch);
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
           c == '_' || c == '-' || c == '.' || c == ':';
  });
}

bool IsValidArtifactIdForPath(std::string_view id) {
  if (id.empty() || id.size() > 256) return false;
  if (id.find("..") != std::string_view::npos || id.find('\\') != std::string_view::npos ||
      id.find('/') != std::string_view::npos) {
    return false;
  }
  return std::ranges::all_of(id, [](char ch) {
    const auto c = static_cast<unsigned char>(ch);
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
           c == '_' || c == '-' || c == '.' || c == ':';
  });
}

std::string MakeJsonRpcError(std::string_view id_raw, int code, std::string_view message) {
  return std::format(R"({{"jsonrpc":"2.0","id":{},"error":{{"code":{},"message":{}}}}})",
                     id_raw.empty() ? "null" : id_raw, code, Quoted(message));
}

std::string MakeJsonRpcResult(std::string_view id_raw, std::string_view result_json) {
  return std::format(R"({{"jsonrpc":"2.0","id":{},"result":{}}})",
                     id_raw.empty() ? "null" : id_raw, result_json);
}

std::string MakeToolResult(std::string_view id_raw, std::string_view content_json, bool is_error,
                           std::string_view structured_json = {}) {
  std::string out = std::format(R"({{"content":{},"isError":{})", content_json,
                                is_error ? "true" : "false");
  if (!structured_json.empty()) {
    out += ",\"structuredContent\":";
    out += structured_json;
  }
  out += "}";
  return MakeJsonRpcResult(id_raw, out);
}

std::string MakeToolText(std::string_view id_raw, std::string_view text, bool is_error = false,
                         std::string_view structured_json = {}) {
  return MakeToolResult(id_raw, std::format(R"([{{"type":"text","text":{}}}])", Quoted(text)),
                        is_error, structured_json);
}

std::string MakeToolBody(std::string_view id_raw, std::string_view body) {
  if (auto doc = base::json::Parse(body); doc && doc->root().is_object()) {
    return MakeToolText(id_raw, body, false, body);
  }
  const std::string structured = std::format(R"({{"text":{}}})", Quoted(body));
  return MakeToolText(id_raw, body, false, structured);
}

std::string ExtractUpstreamError(std::string_view body) {
  auto doc = base::json::Parse(body);
  if (doc && doc->root().is_object()) {
    if (auto err = doc->root().find("error")) {
      if (err->is_string() && !err->string().empty()) return std::string(err->string());
      if (err->is_object()) {
        if (auto msg = err->find("message"); msg && msg->is_string() && !msg->string().empty()) {
          if (auto code = err->find("code"); code && code->is_string() && !code->string().empty()) {
            return std::format("{} ({})", msg->string(), code->string());
          }
          return std::string(msg->string());
        }
      }
    }
    if (auto msg = doc->root().find("message"); msg && msg->is_string() && !msg->string().empty()) {
      return std::string(msg->string());
    }
  }
  return std::string(body);
}

std::expected<UpstreamResponse, std::string> CallUpstream(
    const McpToolContext& ctx, std::string_view method, std::string_view path,
    std::string_view content_type = {}, std::string_view body = {},
    std::vector<std::pair<std::string, std::string>> extra_headers = {},
    bool stream_sse = false, std::function<void(std::string_view)> on_sse_line = nullptr) {
  if (!ctx.transport) {
    return std::unexpected("upstream transport is not configured");
  }
  UpstreamRequest req;
  req.method = std::string(method);
  req.path = std::string(path);
  req.content_type = std::string(content_type);
  req.body = std::string(body);
  req.stream_sse = stream_sse;
  req.on_sse_line = std::move(on_sse_line);
  if (!ctx.authorization_header.empty()) {
    req.headers.emplace_back("Authorization", ctx.authorization_header);
  }
  if (!ctx.x_api_key_header.empty()) {
    req.headers.emplace_back("X-Api-Key", ctx.x_api_key_header);
  }
  for (auto& h : extra_headers) {
    req.headers.push_back(std::move(h));
  }
  return ctx.transport(req);
}

LiveCapabilities FetchLiveCapabilities(const McpToolContext& ctx) {
  auto resp = CallUpstream(ctx, "GET", "/v1/models");
  if (!resp || resp->status != 200) {
    return {};
  }
  return ParseCapabilitiesFromModelsJson(resp->body);
}

void RecordModality(SkillModelSummary& m, LiveCapabilities& caps, std::string_view mod) {
  const std::string lower = LowerAscii(mod);
  auto add = [&](std::string_view canonical) {
    if (!std::ranges::contains(m.modalities, canonical)) {
      m.modalities.emplace_back(canonical);
    }
  };
  if (lower == "text" || lower == "chat" || lower == "llm") {
    add("chat");
    caps.has_chat = true;
  } else if (lower == "image" || lower == "vision") {
    add("vision");
    caps.has_vision = true;
  } else if (lower == "audio" || lower == "audio_in") {
    add("audio_in");
    caps.has_audio_in = true;
  } else if (lower == "video" || lower == "video_in") {
    add("video_in");
    caps.has_video_in = true;
  } else if (lower == "pdf" || lower == "file" || lower == "document") {
    add("pdf");
    caps.has_pdf = true;
  } else if (lower == "image_generation" || lower == "image_gen" || lower == "images") {
    add("image_gen");
    caps.has_image_gen = true;
  } else if (lower == "video_generation" || lower == "video_gen" || lower == "videos") {
    add("video_gen");
    caps.has_video_gen = true;
  } else if (lower == "speech" || lower == "tts" || lower == "audio_out") {
    add("tts");
    caps.has_tts = true;
  } else if (lower == "transcription" || lower == "transcriptions" || lower == "stt" ||
             lower == "asr") {
    add("stt");
    caps.has_stt = true;
  } else if (lower == "embedding" || lower == "embeddings") {
    add("embedding");
    caps.has_embedding = true;
  } else if (lower == "decision" || lower == "systemone") {
    add("decision");
    caps.has_decision = true;
  }
}

std::string StoreOrInlineMedia(const McpToolContext& ctx, std::span<const std::uint8_t> bytes,
                               std::string_view mime_type, std::string_view filename,
                               std::string_view mcp_block_type, std::string_view summary_prefix,
                               std::string* out_handle = nullptr) {
  std::optional<ArtifactMeta> meta;
  if (ctx.artifacts != nullptr) {
    auto stored = ctx.artifacts->Put(bytes, mime_type, filename);
    if (stored) {
      meta = std::move(*stored);
      if (out_handle != nullptr) *out_handle = meta->handle;
    }
  }

  std::string summary(summary_prefix);
  if (meta) {
    summary += std::format(" Stored as artifact {} ({} bytes, {}). Use get_artifact or pass "
                           "the handle to another tool.",
                           meta->handle, meta->byte_size, meta->mime_type);
  } else {
    summary += std::format(" ({} bytes, {}).", bytes.size(), mime_type);
  }

  std::string content = std::format(R"([{{"type":"text","text":{}}})", Quoted(summary));
  if (bytes.size() <= ctx.inline_media_max_bytes && !bytes.empty()) {
    const std::string b64 = base::Base64Encode(bytes);
    if (mcp_block_type == "image" || mcp_block_type == "audio") {
      content += std::format(R"(,{{"type":{},"data":{},"mimeType":{}}})", Quoted(mcp_block_type),
                             Quoted(b64), Quoted(mime_type));
    } else if (meta) {
      content += std::format(
          R"(,{{"type":"resource","resource":{{"uri":{},"mimeType":{},"blob":{}}}}})",
          Quoted(std::format("{}{}", kArtifactUriPrefix, meta->handle)), Quoted(mime_type),
          Quoted(b64));
    }
  }
  content += "]";
  return content;
}

std::string AppendJsonObjectField(const base::json::Value& src, std::string_view key,
                                  std::string& out) {
  auto v = src.find(key);
  if (!v || v->is_null()) return {};
  out += ",";
  out += Quoted(key);
  out += ":";
  base::json::AppendValue(*v, out);
  return std::string(key);
}

std::string BuildAskModelContentJson(const base::json::Value& raw_content,
                                     const McpToolContext& ctx, std::string& err_out) {
  if (raw_content.is_string()) {
    return Quoted(raw_content.string());
  }
  if (!raw_content.is_array()) {
    return Quoted("");
  }
  std::string out = "[";
  for (std::size_t i = 0; i < raw_content.size(); ++i) {
    if (i > 0) out += ",";
    const auto part = raw_content.at(i);
    if (!part.is_object()) {
      base::json::AppendValue(part, out);
      continue;
    }
    const auto type_v = part.find("type");
    const std::string_view type = type_v && type_v->is_string() ? type_v->string() : "";
    if (type == "image_url") {
      const auto img_obj = part.find("image_url");
      if (img_obj && img_obj->is_object()) {
        if (auto url_v = img_obj->find("url"); url_v && url_v->is_string()) {
          auto resolved = ResolveMediaRef(url_v->string(), ctx.artifacts, "image/png");
          if (!resolved) {
            err_out = resolved.error();
            return {};
          }
          out += std::format(R"({{"type":"image_url","image_url":{{"url":{}}}}})",
                             Quoted(resolved->data_or_uri));
          continue;
        }
      }
    } else if (type == "image" || type == "audio" || type == "video" || type == "file" ||
               type == "pdf") {
      std::string_view default_mime = "application/octet-stream";
      if (type == "image") default_mime = "image/png";
      if (type == "audio") default_mime = "audio/wav";
      if (type == "video") default_mime = "video/mp4";
      if (type == "pdf") default_mime = "application/pdf";
      std::string_view ref;
      if (auto d = part.find("data"); d && d->is_string()) ref = d->string();
      else if (auto u = part.find("url"); u && u->is_string()) ref = u->string();
      else if (auto h = part.find("artifact"); h && h->is_string()) ref = h->string();
      if (!ref.empty()) {
        if (auto m = part.find("mimeType"); m && m->is_string() && !m->string().empty()) {
          default_mime = m->string();
        }
        auto resolved = ResolveMediaRef(ref, ctx.artifacts, default_mime);
        if (!resolved) {
          err_out = resolved.error();
          return {};
        }
        if (type == "image") {
          out += std::format(R"({{"type":"image_url","image_url":{{"url":{}}}}})",
                             Quoted(resolved->data_or_uri));
        } else if (type == "audio") {
          out += std::format(R"({{"type":"input_audio","input_audio":{{"data":{},"format":"wav"}}}})",
                             Quoted(resolved->data_or_uri));
        } else if (type == "video") {
          out += std::format(R"({{"type":"video_url","video_url":{{"url":{}}}}})",
                             Quoted(resolved->data_or_uri));
        } else {
          out += std::format(
              R"({{"type":"file","file":{{"file_data":{},"filename":"document.{}"}}}})",
              Quoted(resolved->data_or_uri), type == "pdf" ? "pdf" : "bin");
        }
        continue;
      }
    }
    base::json::AppendValue(part, out);
  }
  out += "]";
  return out;
}

std::string HandleListModels(std::string_view id_raw, const McpToolContext& ctx,
                             bool media_only) {
  auto resp = CallUpstream(ctx, "GET", "/v1/models");
  if (!resp) return MakeToolText(id_raw, "HTTP request failed: " + resp.error(), true);
  if (resp->status != 200) {
    return MakeToolText(id_raw,
                        std::format("HTTP {}: {}", resp->status, ExtractUpstreamError(resp->body)),
                        true);
  }
  if (!media_only) {
    return MakeToolBody(id_raw, resp->body);
  }
  const LiveCapabilities caps = ParseCapabilitiesFromModelsJson(resp->body);
  std::string out = R"({"models":[)";
  bool first = true;
  for (const auto& m : caps.models) {
    const bool is_media = std::ranges::contains(m.modalities, "image_gen") ||
                          std::ranges::contains(m.modalities, "video_gen") ||
                          std::ranges::contains(m.modalities, "tts") ||
                          std::ranges::contains(m.modalities, "stt");
    if (!is_media) continue;
    if (!first) out += ",";
    first = false;
    out += std::format(R"({{"id":{},"modalities":[)", Quoted(m.id));
    for (std::size_t i = 0; i < m.modalities.size(); ++i) {
      if (i > 0) out += ",";
      out += Quoted(m.modalities[i]);
    }
    out += "]";
    if (!m.voices.empty()) {
      out += ",\"voices\":[";
      for (std::size_t i = 0; i < m.voices.size(); ++i) {
        if (i > 0) out += ",";
        out += Quoted(m.voices[i]);
      }
      out += "]";
    }
    out += "}";
  }
  out += "]}";
  return MakeToolText(id_raw, out, false, out);
}

std::string HandleAskModel(std::string_view id_raw, const base::json::Value& args,
                           const McpToolContext& ctx) {
  auto model_v = args.find("model");
  if (!model_v || !model_v->is_string() || model_v->string().empty()) {
    return MakeToolText(id_raw, "model is required", true);
  }
  const std::string model(model_v->string());

  std::string conversation_id;
  if (auto cid = args.find("conversation_id"); cid && cid->is_string()) {
    conversation_id = std::string(cid->string());
  }

  std::vector<std::string> prior_messages;
  std::string prior_continuation;
  if (!conversation_id.empty() && ctx.conversations != nullptr) {
    if (auto existing = ctx.conversations->Lookup(ctx.session_id, conversation_id)) {
      prior_continuation = existing->continuation_handle;
      if (auto pdoc = base::json::Parse(existing->messages_json);
          pdoc && pdoc->root().is_array()) {
        for (std::size_t i = 0; i < pdoc->root().size(); ++i) {
          std::string m_str;
          base::json::AppendValue(pdoc->root().at(i), m_str);
          prior_messages.push_back(std::move(m_str));
        }
      }
    }
  }

  std::string err;
  std::vector<std::string> messages;
  const bool prior_has_system =
      !prior_messages.empty() && prior_messages.front().find(R"("role":"system")") != std::string::npos;
  if (auto sys_v = args.find("system");
      sys_v && sys_v->is_string() && !sys_v->string().empty() && !prior_has_system) {
    messages.push_back(std::format(R"({{"role":"system","content":{}}})", Quoted(sys_v->string())));
  }
  if (!prior_messages.empty()) {
    messages.insert(messages.end(), prior_messages.begin(), prior_messages.end());
  }
  if (auto msgs_v = args.find("messages"); msgs_v && msgs_v->is_array()) {
    for (std::size_t i = 0; i < msgs_v->size(); ++i) {
      const auto m = msgs_v->at(i);
      if (!m.is_object()) continue;
      const auto role_v = m.find("role");
      const std::string_view role = role_v && role_v->is_string() ? role_v->string() : "user";
      const auto c_v = m.find("content");
      std::string content_json = "\"\"";
      if (c_v) {
        content_json = BuildAskModelContentJson(*c_v, ctx, err);
        if (!err.empty()) return MakeToolText(id_raw, err, true);
      }
      std::string msg = std::format(R"({{"role":{},"content":{})", Quoted(role), content_json);
      AppendJsonObjectField(m, "tool_calls", msg);
      AppendJsonObjectField(m, "tool_call_id", msg);
      AppendJsonObjectField(m, "name", msg);
      msg += "}";
      messages.push_back(std::move(msg));
    }
  } else if (auto prompt_v = args.find("prompt");
             prompt_v && prompt_v->is_string() && !prompt_v->string().empty()) {
    messages.push_back(
        std::format(R"({{"role":"user","content":{}}})", Quoted(prompt_v->string())));
  } else if (auto input_v = args.find("input"); input_v) {
    std::string content_json = BuildAskModelContentJson(*input_v, ctx, err);
    if (!err.empty()) return MakeToolText(id_raw, err, true);
    messages.push_back(std::format(R"({{"role":"user","content":{}}})", content_json));
  }

  if (messages.empty()) {
    return MakeToolText(id_raw, "messages (or prompt/input) is required", true);
  }

  std::string body = std::format(R"({{"model":{},"messages":[)", Quoted(model));
  for (std::size_t i = 0; i < messages.size(); ++i) {
    if (i > 0) body += ",";
    body += messages[i];
  }
  body += "]";

  for (const std::string_view field :
       {"max_tokens", "temperature", "top_p", "seed", "reasoning_effort", "tools", "tool_choice"}) {
    AppendJsonObjectField(args, field, body);
  }
  if (auto schema_v = args.find("json_schema"); schema_v && schema_v->is_object()) {
    std::string schema_str;
    base::json::AppendValue(*schema_v, schema_str);
    body += std::format(
        R"(,"response_format":{{"type":"json_schema","json_schema":{{"name":"response","schema":{}}}}})",
        schema_str);
  }

  const bool want_stream = static_cast<bool>(ctx.progress);
  if (want_stream) {
    body += R"(,"stream":true,"stream_options":{"include_usage":true})";
  }
  body += "}";

  std::vector<std::pair<std::string, std::string>> extra_headers;
  if (!conversation_id.empty()) {
    extra_headers.emplace_back("llmp-retain", "final");
    if (!prior_continuation.empty()) {
      extra_headers.emplace_back("llmp-continuation", prior_continuation);
    }
  }
  if (want_stream) {
    extra_headers.emplace_back("llmp-progress", "true");
  }

  std::string acc_text;
  std::string acc_reasoning;
  std::string acc_usage_json = "null";
  std::string acc_finish = "stop";
  std::string acc_tool_calls_json;
  std::string stream_error;
  struct StreamToolCall {
    std::string id;
    std::string type = "function";
    std::string fn_name;
    std::string fn_arguments;
  };
  std::vector<StreamToolCall> acc_tool_calls;
  std::uint64_t chunk_count = 0;

  const auto start_tp = std::chrono::steady_clock::now();
  auto resp = CallUpstream(
      ctx, "POST", "/v1/chat/completions", "application/json", body, std::move(extra_headers),
      want_stream,
      want_stream ? std::function<void(std::string_view)>([&](std::string_view data) {
        if (data == "[DONE]") return;
        auto cdoc = base::json::Parse(data);
        if (!cdoc || !cdoc->root().is_object()) return;
        if (cdoc->root().find("error")) {
          stream_error = ExtractUpstreamError(data);
          return;
        }
        ++chunk_count;
        if (auto choices = cdoc->root().find("choices"); choices && choices->is_array() &&
            choices->size() > 0) {
          auto ch = choices->at(0);
          if (auto delta = ch.find("delta"); delta && delta->is_object()) {
            if (auto content = delta->find("content"); content && content->is_string()) {
              acc_text += content->string();
            }
            if (auto r = delta->find("reasoning_content"); r && r->is_string()) {
              acc_reasoning += r->string();
            } else if (auto r2 = delta->find("reasoning"); r2 && r2->is_string()) {
              acc_reasoning += r2->string();
            }
            if (auto tcs = delta->find("tool_calls"); tcs && tcs->is_array()) {
              for (std::size_t i = 0; i < tcs->size(); ++i) {
                const auto tc = tcs->at(i);
                if (!tc.is_object()) continue;
                std::size_t idx = acc_tool_calls.size();
                if (auto idx_v = tc.find("index"); idx_v && idx_v->is_integer()) {
                  const std::int64_t raw_idx = idx_v->int64().value_or(-1);
                  if (raw_idx < 0 || raw_idx >= 1024) continue;
                  idx = static_cast<std::size_t>(raw_idx);
                }
                if (idx >= acc_tool_calls.size()) {
                  acc_tool_calls.resize(idx + 1);
                }
                StreamToolCall& slot = acc_tool_calls[idx];
                if (auto id_v = tc.find("id"); id_v && id_v->is_string() && !id_v->string().empty()) {
                  slot.id = std::string(id_v->string());
                }
                if (auto type_v = tc.find("type");
                    type_v && type_v->is_string() && !type_v->string().empty()) {
                  slot.type = std::string(type_v->string());
                }
                if (auto fn = tc.find("function"); fn && fn->is_object()) {
                  if (auto name_v = fn->find("name"); name_v && name_v->is_string()) {
                    slot.fn_name += name_v->string();
                  }
                  if (auto args_v = fn->find("arguments"); args_v && args_v->is_string()) {
                    slot.fn_arguments += args_v->string();
                  }
                }
              }
            }
          }
          if (auto fr = ch.find("finish_reason"); fr && fr->is_string()) {
            acc_finish = std::string(fr->string());
          }
        }
        if (auto u = cdoc->root().find("usage"); u && u->is_object()) {
          acc_usage_json.clear();
          base::json::AppendValue(*u, acc_usage_json);
        }
        if (ctx.progress && (chunk_count == 1 || chunk_count % 8 == 0)) {
          ctx.progress(static_cast<double>(chunk_count), std::nullopt,
                       std::format("generated {} chunks", chunk_count));
        }
      })
                  : nullptr);

  const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - start_tp)
                              .count();
  if (!resp) return MakeToolText(id_raw, "HTTP request failed: " + resp.error(), true);
  if (resp->status != 200) {
    return MakeToolText(id_raw,
                        std::format("HTTP {}: {}", resp->status, ExtractUpstreamError(resp->body)),
                        true);
  }
  if (want_stream && !stream_error.empty()) {
    return MakeToolText(id_raw, "Stream error: " + stream_error, true);
  }
  if (!acc_tool_calls.empty()) {
    acc_tool_calls_json = "[";
    for (std::size_t i = 0; i < acc_tool_calls.size(); ++i) {
      if (i > 0) acc_tool_calls_json += ",";
      const StreamToolCall& tc = acc_tool_calls[i];
      acc_tool_calls_json += std::format(
          R"({{"id":{},"type":{},"function":{{"name":{},"arguments":{}}}}})",
          Quoted(tc.id), Quoted(tc.type.empty() ? "function" : tc.type),
          Quoted(tc.fn_name), Quoted(tc.fn_arguments));
    }
    acc_tool_calls_json += "]";
  }

  std::string cont_handle(resp->FindHeader("llmp-continuation"));
  if (cont_handle.empty()) cont_handle = prior_continuation;

  if (!want_stream ||
      (acc_text.empty() && acc_reasoning.empty() && acc_tool_calls.empty() && !resp->body.empty())) {
    auto doc = base::json::Parse(resp->body);
    if (doc && doc->root().is_object()) {
      if (auto choices = doc->root().find("choices"); choices && choices->is_array() &&
          choices->size() > 0) {
        auto ch = choices->at(0);
        if (auto fr = ch.find("finish_reason"); fr && fr->is_string()) {
          acc_finish = std::string(fr->string());
        }
        if (auto msg = ch.find("message"); msg && msg->is_object()) {
          if (auto c = msg->find("content"); c && c->is_string()) {
            acc_text = std::string(c->string());
          }
          if (auto r = msg->find("reasoning_content"); r && r->is_string()) {
            acc_reasoning = std::string(r->string());
          } else if (auto r2 = msg->find("reasoning"); r2 && r2->is_string()) {
            acc_reasoning = std::string(r2->string());
          }
          if (auto tc = msg->find("tool_calls"); tc && tc->is_array()) {
            acc_tool_calls_json.clear();
            base::json::AppendValue(*tc, acc_tool_calls_json);
          }
        }
      }
      if (auto u = doc->root().find("usage"); u && u->is_object()) {
        acc_usage_json.clear();
        base::json::AppendValue(*u, acc_usage_json);
      }
    }
  }

  if (!conversation_id.empty() && ctx.conversations != nullptr) {
    std::string assistant_msg =
        std::format(R"({{"role":"assistant","content":{})", Quoted(acc_text));
    if (!acc_tool_calls_json.empty()) {
      assistant_msg += ",\"tool_calls\":" + acc_tool_calls_json;
    }
    assistant_msg += "}";
    messages.push_back(std::move(assistant_msg));
    std::string msgs_arr = "[";
    for (std::size_t i = 0; i < messages.size(); ++i) {
      if (i > 0) msgs_arr += ",";
      msgs_arr += messages[i];
    }
    msgs_arr += "]";
    ctx.conversations->Store(
        ctx.session_id, conversation_id,
        ConversationRecord{
            .model = model,
            .continuation_handle = cont_handle,
            .messages_json = std::move(msgs_arr),
        });
  }

  std::string structured = std::format(
      R"({{"model":{},"text":{},"finish_reason":{},"elapsed_ms":{},"usage":{})",
      Quoted(model), Quoted(acc_text), Quoted(acc_finish), elapsed_ms, acc_usage_json);
  if (!acc_reasoning.empty()) {
    structured += ",\"reasoning\":" + Quoted(acc_reasoning);
  }
  if (!acc_tool_calls_json.empty()) {
    structured += ",\"tool_calls\":" + acc_tool_calls_json;
  }
  if (!conversation_id.empty()) {
    structured += ",\"conversation_id\":" + Quoted(conversation_id);
  }
  if (!cont_handle.empty()) {
    structured += ",\"continuation_handle\":" + Quoted(cont_handle);
  }
  structured += "}";

  const std::string display = acc_text.empty() ? structured : acc_text;
  return MakeToolText(id_raw, display, false, structured);
}

std::string HandleGenerateImage(std::string_view id_raw, const base::json::Value& args,
                                const McpToolContext& ctx) {
  auto prompt_v = args.find("prompt");
  if (!prompt_v || !prompt_v->is_string() || prompt_v->string().empty()) {
    return MakeToolText(id_raw, "prompt is required", true);
  }
  std::string body =
      std::format(R"({{"prompt":{},"response_format":"b64_json")", Quoted(prompt_v->string()));
  for (const std::string_view f : {"model", "negative_prompt", "size", "n", "num_inference_steps",
                                   "guidance_scale", "seed"}) {
    if (f == "seed") {
      if (auto s = args.find("seed"); s && !s->is_null()) {
        auto u = s->uint64();
        if (!u) return MakeToolText(id_raw, "seed must be an unsigned 64-bit integer", true);
        body += std::format(",\"seed\":{}", *u);
      }
    } else {
      AppendJsonObjectField(args, f, body);
    }
  }
  body += "}";

  auto resp = CallUpstream(ctx, "POST", "/v1/images/generations", "application/json", body);
  if (!resp) return MakeToolText(id_raw, "HTTP request failed: " + resp.error(), true);
  if (resp->status != 200) {
    return MakeToolText(id_raw,
                        std::format("HTTP {}: {}", resp->status, ExtractUpstreamError(resp->body)),
                        true);
  }
  auto doc = base::json::Parse(resp->body);
  auto data = doc ? doc->root().find("data") : std::nullopt;
  if (!data || !data->is_array()) {
    return MakeToolText(id_raw, "missing data array in image response", true);
  }
  if (data->size() == 0) {
    return MakeToolText(id_raw, "image response contained 0 images", true);
  }
  auto b64 = data->at(0).find("b64_json");
  if (!b64 || !b64->is_string()) {
    return MakeToolBody(id_raw, resp->body);
  }
  auto decoded = base::Base64Decode(b64->string(), std::size_t{32} << 20U);
  if (!decoded) {
    return MakeToolText(id_raw, "failed to decode generated image base64: " + decoded.error(),
                        true);
  }
  std::string handle;
  std::string content = StoreOrInlineMedia(ctx, *decoded, "image/png", "generated.png", "image",
                                           "Generated image.", &handle);
  std::string structured = std::format(R"({{"count":{},"byte_size":{})", data->size(),
                                       decoded->size());
  if (!handle.empty()) structured += ",\"artifact_handle\":" + Quoted(handle);
  structured += "}";
  return MakeToolResult(id_raw, content, false, structured);
}

std::string HandleEditImage(std::string_view id_raw, const base::json::Value& args,
                            const McpToolContext& ctx) {
  auto img_v = args.find("image");
  auto prompt_v = args.find("prompt");
  if (!img_v || !img_v->is_string() || img_v->string().empty()) {
    return MakeToolText(id_raw, "image is required", true);
  }
  if (!prompt_v || !prompt_v->is_string() || prompt_v->string().empty()) {
    return MakeToolText(id_raw, "prompt is required", true);
  }
  auto resolved_img = ResolveMediaRef(img_v->string(), ctx.artifacts, "image/png");
  if (!resolved_img) return MakeToolText(id_raw, resolved_img.error(), true);

  std::string body = std::format(R"({{"image":{},"prompt":{},"response_format":"b64_json")",
                                 Quoted(resolved_img->data_or_uri), Quoted(prompt_v->string()));
  if (auto mask_v = args.find("mask"); mask_v && mask_v->is_string() && !mask_v->string().empty()) {
    auto resolved_mask = ResolveMediaRef(mask_v->string(), ctx.artifacts, "image/png");
    if (!resolved_mask) return MakeToolText(id_raw, resolved_mask.error(), true);
    body += ",\"mask\":" + Quoted(resolved_mask->data_or_uri);
  }
  for (const std::string_view f : {"model", "negative_prompt", "size", "num_inference_steps",
                                   "guidance_scale", "seed"}) {
    if (f == "seed") {
      if (auto s = args.find("seed"); s && !s->is_null()) {
        auto u = s->uint64();
        if (!u) return MakeToolText(id_raw, "seed must be an unsigned 64-bit integer", true);
        body += std::format(",\"seed\":{}", *u);
      }
    } else {
      AppendJsonObjectField(args, f, body);
    }
  }
  body += "}";

  auto resp = CallUpstream(ctx, "POST", "/v1/images/edits", "application/json", body);
  if (!resp) return MakeToolText(id_raw, "HTTP request failed: " + resp.error(), true);
  if (resp->status != 200) {
    return MakeToolText(id_raw,
                        std::format("HTTP {}: {}", resp->status, ExtractUpstreamError(resp->body)),
                        true);
  }
  auto doc = base::json::Parse(resp->body);
  auto data = doc ? doc->root().find("data") : std::nullopt;
  if (!data || !data->is_array() || data->size() == 0) {
    return MakeToolText(id_raw, "missing image in edit response", true);
  }
  auto b64 = data->at(0).find("b64_json");
  if (!b64 || !b64->is_string()) {
    return MakeToolBody(id_raw, resp->body);
  }
  auto decoded = base::Base64Decode(b64->string(), std::size_t{32} << 20U);
  if (!decoded) {
    return MakeToolText(id_raw, "failed to decode edited image base64: " + decoded.error(), true);
  }
  std::string handle;
  std::string content = StoreOrInlineMedia(ctx, *decoded, "image/png", "edited.png", "image",
                                           "Edited image.", &handle);
  std::string structured = std::format(R"({{"byte_size":{})", decoded->size());
  if (!handle.empty()) structured += ",\"artifact_handle\":" + Quoted(handle);
  structured += "}";
  return MakeToolResult(id_raw, content, false, structured);
}

std::string HandleGenerateSpeech(std::string_view id_raw, const base::json::Value& args,
                                 const McpToolContext& ctx) {
  auto input_v = args.find("input");
  if (!input_v || !input_v->is_string() || input_v->string().empty()) {
    return MakeToolText(id_raw, "input is required", true);
  }
  std::string body =
      std::format(R"({{"input":{},"response_format":"wav")", Quoted(input_v->string()));
  for (const std::string_view f : {"model", "voice", "speed", "reference_text"}) {
    AppendJsonObjectField(args, f, body);
  }
  if (auto ref_a = args.find("reference_audio"); ref_a && ref_a->is_string() &&
      !ref_a->string().empty()) {
    auto resolved = ResolveMediaRef(ref_a->string(), ctx.artifacts, "audio/wav");
    if (!resolved) return MakeToolText(id_raw, resolved.error(), true);
    body += ",\"reference_audio\":" + Quoted(resolved->data_or_uri);
  }
  body += "}";

  auto resp = CallUpstream(ctx, "POST", "/v1/audio/speech", "application/json", body);
  if (!resp) return MakeToolText(id_raw, "HTTP request failed: " + resp.error(), true);
  if (resp->status != 200) {
    return MakeToolText(id_raw,
                        std::format("HTTP {}: {}", resp->status, ExtractUpstreamError(resp->body)),
                        true);
  }
  const std::span<const std::uint8_t> audio_bytes(
      reinterpret_cast<const std::uint8_t*>(resp->body.data()), resp->body.size());
  std::string handle;
  std::string content = StoreOrInlineMedia(ctx, audio_bytes, "audio/wav", "speech.wav", "audio",
                                           "Synthesized speech.", &handle);
  std::string structured = std::format(R"({{"byte_size":{},"mime_type":"audio/wav")",
                                       audio_bytes.size());
  if (!handle.empty()) structured += ",\"artifact_handle\":" + Quoted(handle);
  structured += "}";
  return MakeToolResult(id_raw, content, false, structured);
}

std::string HandleTranscribeAudio(std::string_view id_raw, const base::json::Value& args,
                                  const McpToolContext& ctx) {
  auto file_v = args.find("file");
  if (!file_v || !file_v->is_string() || file_v->string().empty()) {
    return MakeToolText(id_raw, "file is required", true);
  }
  auto resolved = ResolveMediaRef(file_v->string(), ctx.artifacts, "audio/wav");
  if (!resolved) return MakeToolText(id_raw, resolved.error(), true);
  std::string body = std::format(R"({{"file":{})", Quoted(resolved->data_or_uri));
  for (const std::string_view f : {"model", "language", "prompt", "response_format"}) {
    AppendJsonObjectField(args, f, body);
  }
  body += "}";

  auto resp = CallUpstream(ctx, "POST", "/v1/audio/transcriptions", "application/json", body);
  if (!resp) return MakeToolText(id_raw, "HTTP request failed: " + resp.error(), true);
  if (resp->status != 200) {
    return MakeToolText(id_raw,
                        std::format("HTTP {}: {}", resp->status, ExtractUpstreamError(resp->body)),
                        true);
  }
  return MakeToolBody(id_raw, resp->body);
}

std::string HandleGenerateVideo(std::string_view id_raw, const base::json::Value& args,
                                const McpToolContext& ctx) {
  auto prompt_v = args.find("prompt");
  if (!prompt_v || !prompt_v->is_string() || prompt_v->string().empty()) {
    return MakeToolText(id_raw, "prompt is required", true);
  }
  std::string body = std::format(R"({{"prompt":{})", Quoted(prompt_v->string()));
  for (const std::string_view f :
       {"model", "size", "seconds", "fps", "num_inference_steps", "guidance_scale", "seed"}) {
    if (f == "seed") {
      if (auto s = args.find("seed"); s && !s->is_null()) {
        auto u = s->uint64();
        if (!u) return MakeToolText(id_raw, "seed must be an unsigned 64-bit integer", true);
        body += std::format(",\"seed\":{}", *u);
      }
    } else if (f == "seconds" && !args.find("seconds") && args.find("duration_seconds")) {
      body += ",\"seconds\":";
      base::json::AppendValue(*args.find("duration_seconds"), body);
    } else {
      AppendJsonObjectField(args, f, body);
    }
  }
  if (auto img_v = args.find("image"); img_v && img_v->is_string() && !img_v->string().empty()) {
    auto resolved = ResolveMediaRef(img_v->string(), ctx.artifacts, "image/png");
    if (!resolved) return MakeToolText(id_raw, resolved.error(), true);
    body += ",\"image\":" + Quoted(resolved->data_or_uri);
  }
  body += "}";

  auto resp = CallUpstream(ctx, "POST", "/v1/videos", "application/json", body);
  if (!resp) return MakeToolText(id_raw, "HTTP request failed: " + resp.error(), true);
  if (resp->status != 200 && resp->status != 202) {
    return MakeToolText(id_raw,
                        std::format("HTTP {}: {}", resp->status, ExtractUpstreamError(resp->body)),
                        true);
  }
  return MakeToolBody(id_raw, resp->body);
}

std::string HandleGetVideoStatus(std::string_view id_raw, const base::json::Value& args,
                                 const McpToolContext& ctx) {
  auto job_v = args.find("id");
  if (!job_v || !job_v->is_string() || !IsValidSafeId(job_v->string(), 128)) {
    return MakeToolText(id_raw, "valid video job id is required", true);
  }
  const std::string job_id(job_v->string());
  bool include_content = true;
  if (auto inc = args.find("include_content"); inc && inc->is_bool()) {
    include_content = inc->boolean();
  }
  auto resp = CallUpstream(ctx, "GET", "/v1/videos/" + job_id);
  if (!resp) return MakeToolText(id_raw, "HTTP request failed: " + resp.error(), true);
  if (resp->status != 200) {
    return MakeToolText(id_raw,
                        std::format("HTTP {}: {}", resp->status, ExtractUpstreamError(resp->body)),
                        true);
  }
  auto doc = base::json::Parse(resp->body);
  const bool completed = doc && doc->root().find("status") &&
                         doc->root().find("status")->string() == "completed";
  const bool avail = doc && doc->root().find("content_available") &&
                     doc->root().find("content_available")->boolean();
  if (include_content && completed && avail) {
    auto cresp = CallUpstream(ctx, "GET", "/v1/videos/" + job_id + "/content");
    if (cresp && cresp->status == 200) {
      const std::span<const std::uint8_t> vbytes(
          reinterpret_cast<const std::uint8_t*>(cresp->body.data()), cresp->body.size());
      std::string handle;
      std::string content = StoreOrInlineMedia(ctx, vbytes, "video/mp4", job_id + ".mp4",
                                               "resource", resp->body, &handle);
      std::string structured = resp->body;
      if (!handle.empty() && structured.ends_with('}')) {
        structured.pop_back();
        structured += ",\"artifact_handle\":" + Quoted(handle) + "}";
      }
      return MakeToolResult(id_raw, content, false, structured);
    }
  }
  return MakeToolBody(id_raw, resp->body);
}

std::string HandleCancelVideo(std::string_view id_raw, const base::json::Value& args,
                              const McpToolContext& ctx) {
  auto job_v = args.find("id");
  if (!job_v || !job_v->is_string() || !IsValidSafeId(job_v->string(), 128)) {
    return MakeToolText(id_raw, "valid video job id is required", true);
  }
  auto resp = CallUpstream(ctx, "DELETE", "/v1/videos/" + std::string(job_v->string()));
  if (!resp) return MakeToolText(id_raw, "HTTP request failed: " + resp.error(), true);
  if (resp->status != 200 && resp->status != 204) {
    return MakeToolText(id_raw,
                        std::format("HTTP {}: {}", resp->status, ExtractUpstreamError(resp->body)),
                        true);
  }
  const std::string out = resp->body.empty() ? R"({"status":"cancelled"})" : resp->body;
  return MakeToolText(id_raw, out, false, out);
}

std::string HandleDecide(std::string_view id_raw, const base::json::Value& args,
                         const McpToolContext& ctx) {
  auto model_v = args.find("model");
  if (!model_v || !model_v->is_string() || model_v->string().empty()) {
    return MakeToolText(id_raw, "model is required", true);
  }
  std::string body = std::format(R"({{"model":{})", Quoted(model_v->string()));
  for (const std::string_view f : {"state", "questions", "decision_attention_layout",
                                   "read_kwargs", "max_tokens", "temperature"}) {
    AppendJsonObjectField(args, f, body);
  }
  body += "}";

  auto resp = CallUpstream(ctx, "POST", "/v1/systemone", "application/json", body);
  if (!resp) return MakeToolText(id_raw, "HTTP request failed: " + resp.error(), true);
  if (resp->status != 200) {
    return MakeToolText(id_raw,
                        std::format("HTTP {}: {}", resp->status, ExtractUpstreamError(resp->body)),
                        true);
  }
  return MakeToolBody(id_raw, resp->body);
}

std::string HandleEmbed(std::string_view id_raw, const base::json::Value& args,
                        const McpToolContext& ctx) {
  auto model_v = args.find("model");
  auto input_v = args.find("input");
  if (!model_v || !model_v->is_string() || model_v->string().empty()) {
    return MakeToolText(id_raw, "model is required", true);
  }
  if (!input_v) {
    return MakeToolText(id_raw, "input is required", true);
  }
  std::string body = std::format(R"({{"model":{},"input":)", Quoted(model_v->string()));
  base::json::AppendValue(*input_v, body);
  AppendJsonObjectField(args, "encoding_format", body);
  AppendJsonObjectField(args, "dimensions", body);
  body += "}";

  auto resp = CallUpstream(ctx, "POST", "/v1/embeddings", "application/json", body);
  if (!resp) return MakeToolText(id_raw, "HTTP request failed: " + resp.error(), true);
  if (resp->status != 200) {
    return MakeToolText(id_raw,
                        std::format("HTTP {}: {}", resp->status, ExtractUpstreamError(resp->body)),
                        true);
  }
  return MakeToolBody(id_raw, resp->body);
}

std::string HandleGetArtifact(std::string_view id_raw, const base::json::Value& args,
                              const McpToolContext& ctx) {
  if (ctx.artifacts == nullptr) {
    return MakeToolText(id_raw, "artifact store is unavailable", true);
  }
  auto h_v = args.find("handle");
  if (!h_v || !h_v->is_string() || h_v->string().empty()) {
    return MakeToolText(id_raw, "handle is required", true);
  }
  std::size_t offset = 0;
  std::size_t max_bytes = 0;
  if (auto o = args.find("offset"); o && o->is_integer()) {
    offset = static_cast<std::size_t>(std::max<std::int64_t>(0, o->int64().value_or(0)));
  }
  if (auto m = args.find("max_bytes"); m && m->is_integer()) {
    max_bytes = static_cast<std::size_t>(std::max<std::int64_t>(0, m->int64().value_or(0)));
  }
  auto slice = ctx.artifacts->GetSlice(h_v->string(), offset, max_bytes);
  if (!slice) return MakeToolText(id_raw, slice.error(), true);
  const std::string b64 = base::Base64Encode(slice->bytes);
  const std::string structured = std::format(
      R"({{"handle":{},"mime_type":{},"total_bytes":{},"offset":{},"returned_bytes":{},"has_more":{},"next_offset":{},"data_base64":{}}})",
      Quoted(slice->meta.handle), Quoted(slice->meta.mime_type), slice->meta.byte_size,
      slice->offset, slice->bytes.size(), slice->has_more ? "true" : "false", slice->next_offset,
      Quoted(b64));
  return MakeToolText(id_raw, structured, false, structured);
}

std::string HandleWarmModel(std::string_view id_raw, const base::json::Value& args,
                            const McpToolContext& ctx) {
  auto model_v = args.find("model");
  if (!model_v || !model_v->is_string() || model_v->string().empty()) {
    return MakeToolText(id_raw, "model is required", true);
  }
  std::string body = std::format(R"({{"model":{})", Quoted(model_v->string()));
  if (auto ch = args.find("conversation_handle"); ch && ch->is_string() && !ch->string().empty()) {
    body += ",\"conversation_handle\":" + Quoted(ch->string());
  } else if (auto h = args.find("handle"); h && h->is_string() && !h->string().empty()) {
    body += ",\"conversation_handle\":" + Quoted(h->string());
  }
  body += "}";
  auto resp = CallUpstream(ctx, "POST", "/llmp/v1/warm", "application/json", body);
  if (!resp) return MakeToolText(id_raw, "HTTP request failed: " + resp.error(), true);
  if (resp->status != 200 && resp->status != 202) {
    return MakeToolText(id_raw,
                        std::format("HTTP {}: {}", resp->status, ExtractUpstreamError(resp->body)),
                        true);
  }
  return MakeToolBody(id_raw, resp->body);
}

std::string HandleReleaseModel(std::string_view id_raw, const base::json::Value& args,
                               const McpToolContext& ctx) {
  std::string body = "{";
  bool has_field = false;
  if (auto m = args.find("model"); m && m->is_string() && !m->string().empty()) {
    body += "\"model\":" + Quoted(m->string());
    has_field = true;
  }
  if (auto h = args.find("handle"); h && h->is_string() && !h->string().empty()) {
    if (has_field) body += ",";
    body += "\"handle\":" + Quoted(h->string());
    has_field = true;
  }
  body += "}";
  if (!has_field) {
    return MakeToolText(id_raw, "model or handle is required", true);
  }
  auto resp = CallUpstream(ctx, "POST", "/llmp/v1/release", "application/json", body);
  if (!resp) return MakeToolText(id_raw, "HTTP request failed: " + resp.error(), true);
  if (resp->status != 200 && resp->status != 202) {
    return MakeToolText(id_raw,
                        std::format("HTTP {}: {}", resp->status, ExtractUpstreamError(resp->body)),
                        true);
  }
  return MakeToolBody(id_raw, resp->body);
}

std::string HandleCloseContinuation(std::string_view id_raw, const base::json::Value& args,
                                    const McpToolContext& ctx) {
  std::string handle;
  if (auto h = args.find("handle"); h && h->is_string() && !h->string().empty()) {
    handle = std::string(h->string());
  }
  if (auto cid = args.find("conversation_id"); cid && cid->is_string() && !cid->string().empty() &&
      ctx.conversations != nullptr) {
    auto removed = ctx.conversations->RemoveConversation(ctx.session_id, cid->string());
    if (handle.empty() && removed) {
      handle = *removed;
    }
  } else if (!handle.empty() && ctx.conversations != nullptr) {
    if (auto found_cid = ctx.conversations->FindByContinuationHandle(ctx.session_id, handle)) {
      (void)ctx.conversations->RemoveConversation(ctx.session_id, *found_cid);
    }
  }
  if (handle.empty()) {
    return MakeToolText(id_raw, R"({"closed":true,"note":"no server continuation handle to close"})",
                        false, R"({"closed":true})");
  }
  const std::string body = std::format(R"({{"handle":{}}})", Quoted(handle));
  auto resp = CallUpstream(ctx, "POST", "/llmp/v1/continuations/close", "application/json", body);
  if (!resp) return MakeToolText(id_raw, "HTTP request failed: " + resp.error(), true);
  if (resp->status != 200 && resp->status != 204) {
    return MakeToolText(id_raw,
                        std::format("HTTP {}: {}", resp->status, ExtractUpstreamError(resp->body)),
                        true);
  }
  const std::string out = resp->body.empty() ? R"({"closed":true})" : resp->body;
  return MakeToolText(id_raw, out, false, out);
}

std::string HandleInstallModel(std::string_view id_raw, const base::json::Value& args,
                               const McpToolContext& ctx) {
  auto repo_v = args.find("repo");
  if (!repo_v || !repo_v->is_string() || repo_v->string().empty()) {
    return MakeToolText(id_raw, "repo is required (e.g. 'org/model')", true);
  }
  std::string body = std::format(R"({{"repo":{})", Quoted(repo_v->string()));
  AppendJsonObjectField(args, "quant", body);
  AppendJsonObjectField(args, "conflict_key", body);
  body += "}";
  auto resp = CallUpstream(ctx, "POST", "/llmp/v1/models/install", "application/json", body);
  if (!resp) return MakeToolText(id_raw, "HTTP request failed: " + resp.error(), true);
  if (resp->status != 200 && resp->status != 202) {
    return MakeToolText(id_raw,
                        std::format("HTTP {}: {}", resp->status, ExtractUpstreamError(resp->body)),
                        true);
  }
  return MakeToolBody(id_raw, resp->body);
}

std::string HandleImportStatus(std::string_view id_raw, const base::json::Value& args,
                               const McpToolContext& ctx) {
  std::string path = "/llmp/v1/jobs";
  if (auto jid = args.find("job_id"); jid && jid->is_string() && !jid->string().empty()) {
    if (!IsValidSafeId(jid->string(), 128)) {
      return MakeToolText(id_raw, "invalid job_id", true);
    }
    path += "/" + std::string(jid->string());
  }
  auto resp = CallUpstream(ctx, "GET", path);
  if (!resp) return MakeToolText(id_raw, "HTTP request failed: " + resp.error(), true);
  if (resp->status != 200) {
    return MakeToolText(id_raw,
                        std::format("HTTP {}: {}", resp->status, ExtractUpstreamError(resp->body)),
                        true);
  }
  return MakeToolBody(id_raw, resp->body);
}

bool IsValidArchiveRepoPath(std::string_view repo) {
  if (repo.empty() || repo.size() > 256) return false;
  if (repo.starts_with('/') || repo.ends_with('/') || repo.find("..") != std::string_view::npos ||
      repo.find('\\') != std::string_view::npos) {
    return false;
  }
  return std::ranges::all_of(repo, [](char ch) {
    const auto c = static_cast<unsigned char>(ch);
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
           c == '_' || c == '-' || c == '.' || c == '/' || c == '@';
  });
}

std::string HandleGetModelInfo(std::string_view id_raw, const base::json::Value& args,
                               const McpToolContext& ctx) {
  auto model_v = args.find("model");
  if (!model_v || !model_v->is_string() || model_v->string().empty()) {
    model_v = args.find("id");
  }
  if (!model_v || !model_v->is_string() || !IsValidArtifactIdForPath(model_v->string())) {
    return MakeToolText(id_raw, "valid model id is required", true);
  }
  const std::string id(model_v->string());
  auto resp = CallUpstream(ctx, "GET", "/llmp/v1/models/" + id);
  if (!resp) return MakeToolText(id_raw, "HTTP request failed: " + resp.error(), true);
  if (resp->status == 404) {
    auto fallback = CallUpstream(ctx, "GET", "/v1/models/" + id);
    if (fallback && fallback->status == 200) {
      return MakeToolBody(id_raw, fallback->body);
    }
  }
  if (resp->status != 200) {
    return MakeToolText(id_raw,
                        std::format("HTTP {}: {}", resp->status, ExtractUpstreamError(resp->body)),
                        true);
  }
  return MakeToolBody(id_raw, resp->body);
}

std::string HandleListArchive(std::string_view id_raw, const McpToolContext& ctx) {
  auto resp = CallUpstream(ctx, "GET", "/llmp/v1/archive");
  if (!resp) return MakeToolText(id_raw, "HTTP request failed: " + resp.error(), true);
  if (resp->status != 200) {
    return MakeToolText(id_raw,
                        std::format("HTTP {}: {}", resp->status, ExtractUpstreamError(resp->body)),
                        true);
  }
  return MakeToolBody(id_raw, resp->body);
}

std::string HandleGetArchiveInfo(std::string_view id_raw, const base::json::Value& args,
                                 const McpToolContext& ctx) {
  auto repo_v = args.find("repo");
  if (!repo_v || !repo_v->is_string() || repo_v->string().empty()) {
    repo_v = args.find("id");
  }
  if (!repo_v || !repo_v->is_string() || !IsValidArchiveRepoPath(repo_v->string())) {
    return MakeToolText(id_raw, "valid archive repo or id is required", true);
  }
  auto resp = CallUpstream(ctx, "GET", "/llmp/v1/archive/" + std::string(repo_v->string()));
  if (!resp) return MakeToolText(id_raw, "HTTP request failed: " + resp.error(), true);
  if (resp->status != 200) {
    return MakeToolText(id_raw,
                        std::format("HTTP {}: {}", resp->status, ExtractUpstreamError(resp->body)),
                        true);
  }
  return MakeToolBody(id_raw, resp->body);
}

std::string HandleRemoveModel(std::string_view id_raw, const base::json::Value& args,
                              const McpToolContext& ctx) {
  if (ctx.auth_scope != AuthScope::kAdmin) {
    return MakeJsonRpcError(id_raw, -32602,
                            "remove_model requires admin scope (X-Llmp-Auth-Scope: admin)");
  }
  auto model_v = args.find("model");
  if (!model_v || !model_v->is_string() || !IsValidArtifactIdForPath(model_v->string())) {
    return MakeToolText(id_raw, "valid model artifact id is required", true);
  }
  auto resp = CallUpstream(ctx, "DELETE", "/llmp/v1/models/" + std::string(model_v->string()));
  if (!resp) return MakeToolText(id_raw, "HTTP request failed: " + resp.error(), true);
  if (resp->status != 200 && resp->status != 204) {
    return MakeToolText(id_raw,
                        std::format("HTTP {}: {}", resp->status, ExtractUpstreamError(resp->body)),
                        true);
  }
  const std::string out = resp->body.empty() ? R"({"deleted":true})" : resp->body;
  return MakeToolText(id_raw, out, false, out);
}

}  // namespace

AuthScope ParseAuthScope(std::string_view header_value) {
  while (!header_value.empty() && (header_value.front() == ' ' || header_value.front() == '\t')) {
    header_value.remove_prefix(1);
  }
  while (!header_value.empty() && (header_value.back() == ' ' || header_value.back() == '\t')) {
    header_value.remove_suffix(1);
  }
  const std::string lower = LowerAscii(header_value);
  if (lower == "admin") return AuthScope::kAdmin;
  if (lower == "inference") return AuthScope::kInference;
  return AuthScope::kAnonymous;
}

std::string_view AuthScopeName(AuthScope scope) {
  switch (scope) {
    case AuthScope::kAdmin:
      return "admin";
    case AuthScope::kInference:
      return "inference";
    case AuthScope::kAnonymous:
      break;
  }
  return "anonymous";
}

std::string_view UpstreamResponse::FindHeader(std::string_view lower_name) const {
  auto it = headers.find(std::string(lower_name));
  if (it == headers.end()) return {};
  return it->second;
}

std::string ConversationState::Key(std::string_view session_id, std::string_view conversation_id) {
  return std::format("{}\x1f{}", session_id, conversation_id);
}

std::optional<ConversationRecord> ConversationState::Lookup(std::string_view session_id,
                                                            std::string_view conversation_id) {
  std::scoped_lock lock(mutex_);
  auto it = records_.find(Key(session_id, conversation_id));
  if (it == records_.end()) return std::nullopt;
  return it->second;
}

void ConversationState::Store(std::string_view session_id, std::string_view conversation_id,
                              ConversationRecord record) {
  std::scoped_lock lock(mutex_);
  records_[Key(session_id, conversation_id)] = std::move(record);
}

std::optional<std::string> ConversationState::RemoveConversation(std::string_view session_id,
                                                                 std::string_view conversation_id) {
  std::scoped_lock lock(mutex_);
  auto it = records_.find(Key(session_id, conversation_id));
  if (it == records_.end()) return std::nullopt;
  std::string handle = it->second.continuation_handle;
  records_.erase(it);
  return handle;
}

std::optional<std::string> ConversationState::FindByContinuationHandle(
    std::string_view session_id, std::string_view handle) {
  const std::string prefix = std::format("{}\x1f", session_id);
  std::scoped_lock lock(mutex_);
  for (const auto& [k, rec] : records_) {
    if (k.starts_with(prefix) && rec.continuation_handle == handle) {
      return k.substr(prefix.size());
    }
  }
  return std::nullopt;
}

std::vector<std::string> ConversationState::CloseSession(std::string_view session_id) {
  const std::string prefix = std::format("{}\x1f", session_id);
  std::vector<std::string> handles;
  std::scoped_lock lock(mutex_);
  for (auto it = records_.begin(); it != records_.end();) {
    if (it->first.starts_with(prefix)) {
      if (!it->second.continuation_handle.empty()) {
        handles.push_back(it->second.continuation_handle);
      }
      it = records_.erase(it);
    } else {
      ++it;
    }
  }
  return handles;
}

LiveCapabilities ParseCapabilitiesFromModelsJson(std::string_view models_json) {
  LiveCapabilities caps;
  auto doc = base::json::Parse(models_json);
  if (!doc || !doc->root().is_object()) return caps;
  auto data = doc->root().find("data");
  if (!data || !data->is_array()) return caps;
  caps.fetched_ok = true;

  for (std::size_t i = 0; i < data->size(); ++i) {
    const auto item = data->at(i);
    if (!item.is_object()) continue;
    SkillModelSummary summary;
    if (auto id = item.find("id"); id && id->is_string()) {
      summary.id = std::string(id->string());
    }
    if (summary.id.empty()) continue;

    if (auto ctx = item.find("context_length"); ctx && ctx->is_integer()) {
      summary.context_window = ctx->uint64().value_or(0);
    } else if (auto ctx2 = item.find("context_window"); ctx2 && ctx2->is_integer()) {
      summary.context_window = ctx2->uint64().value_or(0);
    }
    if (auto r = item.find("reasoning"); r && r->is_bool()) {
      summary.reasoning = r->boolean();
    }
    if (auto arch = item.find("architecture"); arch && arch->is_object()) {
      if (auto in_m = arch->find("input_modalities"); in_m && in_m->is_array()) {
        for (std::size_t j = 0; j < in_m->size(); ++j) {
          if (in_m->at(j).is_string()) RecordModality(summary, caps, in_m->at(j).string());
        }
      }
      if (auto out_m = arch->find("output_modalities"); out_m && out_m->is_array()) {
        for (std::size_t j = 0; j < out_m->size(); ++j) {
          if (out_m->at(j).is_string()) {
            const std::string_view om = out_m->at(j).string();
            if (om == "image") RecordModality(summary, caps, "image_gen");
            else if (om == "video") RecordModality(summary, caps, "video_gen");
            else if (om == "audio") RecordModality(summary, caps, "tts");
            else RecordModality(summary, caps, om);
          }
        }
      }
    }
    if (auto mods = item.find("modalities"); mods && mods->is_array()) {
      for (std::size_t j = 0; j < mods->size(); ++j) {
        if (mods->at(j).is_string()) RecordModality(summary, caps, mods->at(j).string());
      }
    }
    if (auto kind = item.find("kind"); kind && kind->is_string()) {
      RecordModality(summary, caps, kind->string());
    }
    if (auto caps_obj = item.find("capabilities"); caps_obj && caps_obj->is_object()) {
      if (auto r = caps_obj->find("reasoning"); r && r->is_bool()) summary.reasoning = r->boolean();
      if (auto v = caps_obj->find("vision"); v && v->is_bool() && v->boolean()) {
        RecordModality(summary, caps, "vision");
      }
      if (auto emb = caps_obj->find("embedding"); emb && emb->is_bool() && emb->boolean()) {
        RecordModality(summary, caps, "embedding");
      }
      if (auto dec = caps_obj->find("decision"); dec && dec->is_bool() && dec->boolean()) {
        RecordModality(summary, caps, "decision");
      }
      if (auto voices = caps_obj->find("voices"); voices && voices->is_array()) {
        for (std::size_t j = 0; j < voices->size(); ++j) {
          if (voices->at(j).is_string()) summary.voices.emplace_back(voices->at(j).string());
        }
      }
    }
    if (summary.modalities.empty()) {
      RecordModality(summary, caps, "chat");
    }
    caps.models.push_back(std::move(summary));
  }
  return caps;
}

std::string BuildInitializeInstructions(const LiveCapabilities& caps, AuthScope scope) {
  std::string mods;
  auto add_mod = [&](bool present, std::string_view label) {
    if (!present) return;
    if (!mods.empty()) mods += ", ";
    mods += label;
  };
  add_mod(caps.has_chat, "chat");
  add_mod(caps.has_vision, "vision");
  add_mod(caps.has_audio_in, "audio");
  add_mod(caps.has_video_in, "video");
  add_mod(caps.has_pdf, "pdf");
  add_mod(caps.has_image_gen, "image_gen");
  add_mod(caps.has_video_gen, "video_gen");
  add_mod(caps.has_tts, "tts");
  add_mod(caps.has_stt, "stt");
  add_mod(caps.has_embedding, "embedding");
  add_mod(caps.has_decision, "decision");
  if (mods.empty()) mods = "discover via list_models";

  std::string out = std::format(
      "llmpalooza MCP server ({} installed model(s); modalities: {}). "
      "1) Call list_models (or read llmp://models) first to discover exact installed model IDs and "
      "modalities — never guess IDs. "
      "2) Reuse a stable conversation_id across multi-turn ask_model calls to hit KV/continuation "
      "cache, and call close_continuation when finished to free GPU memory. "
      "3) Pass bounded artifact handles (art_...) between tools and fetch slices with "
      "get_artifact instead of echoing large inline base64 blobs. "
      "4) Route to specialist tools (decide, embed, generate_image/edit_image, generate_speech, "
      "transcribe_audio, generate_video) only for modalities actually installed on this node.",
      caps.models.size(), mods);
  if (scope == AuthScope::kAdmin) {
    out += " Admin scope active: destructive tool remove_model is available.";
  }
  return out;
}

std::string BuildGuideMarkdown(const LiveCapabilities& caps, const McpToolContext& ctx) {
  std::string out = std::format(
      "# Llmpalooza MCP Guide\n\n"
      "Public endpoint: `{}`\n"
      "Auth scope: `{}`\n"
      "Installed models: {}\n\n"
      "## Recommended Workflow\n"
      "1. Discover real installed IDs and modalities with `list_models` or `llmp://models`.\n"
      "2. For multi-turn subagent chats, pass a stable `conversation_id` to `ask_model` so llmp "
      "reuses KV/continuation state; call `close_continuation` when the task finishes.\n"
      "3. Large media outputs return bounded `art_...` artifact handles. Pass handles directly "
      "into `ask_model`, `edit_image`, `transcribe_audio`, or `generate_video`, or page through "
      "bytes via `get_artifact`.\n"
      "4. Inspect node memory/queues via `llmp://status`, warm weights via `warm_model`, and "
      "unload idle models via `release_model`.\n\n"
      "## Specialist Tool Routing\n",
      ctx.public_base_url, AuthScopeName(ctx.auth_scope), caps.models.size());
  out += std::format("- Chat / VLM / tools / JSON schema: `ask_model` (available: {})\n",
                     caps.has_chat ? "yes" : "check list_models");
  out += std::format("- Image gen / edit: `generate_image`, `edit_image` (available: {})\n",
                     caps.has_image_gen ? "yes" : "no");
  out += std::format("- Speech / STT: `generate_speech`, `transcribe_audio` (available: {}/{})\n",
                     caps.has_tts ? "yes" : "no", caps.has_stt ? "yes" : "no");
  out += std::format("- Video: `generate_video`, `get_video_status`, `cancel_video` (available: "
                     "{})\n",
                     caps.has_video_gen ? "yes" : "no");
  out += std::format("- Decision (SystemOne): `decide` (available: {})\n",
                     caps.has_decision ? "yes" : "no");
  out += std::format("- Embeddings: `embed` (available: {})\n", caps.has_embedding ? "yes" : "no");
  out += "\n## Zero-MCP Alternative\n";
  out += std::format("Fetch `{}/llmp/v1/skill.md` or run `llmp client skill <client>`.\n",
                     ctx.public_base_url);
  return out;
}

std::string BuildToolsListJson(AuthScope scope) {
  std::string out = R"({"tools":[)";
  // Discovery (readOnly, idempotent)
  out += R"({"name":"list_models","description":"List all installed models on this llmpalooza node with modalities, context windows, reasoning support, and voices. Call first before invoking any model.","inputSchema":{"type":"object","properties":{}},"annotations":{"title":"List Models","readOnlyHint":true,"destructiveHint":false,"idempotentHint":true,"openWorldHint":false}},)";
  out += R"({"name":"get_model_info","description":"Inspect metadata, modalities, supported parameters, and Hugging Face URL for an active or imported model via GET /llmp/v1/models/{id} (falling back to /v1/models/{id}). Provide either model or id.","inputSchema":{"type":"object","properties":{"model":{"type":"string","description":"Model name or artifact ID."},"id":{"type":"string","description":"Alias for model."}}},"annotations":{"title":"Get Model Info","readOnlyHint":true,"destructiveHint":false,"idempotentHint":true,"openWorldHint":false}},)";
  out += R"({"name":"list_archive","description":"List models stored in the local checkpoint archive available to import via GET /llmp/v1/archive.","inputSchema":{"type":"object","properties":{}},"annotations":{"title":"List Archive","readOnlyHint":true,"destructiveHint":false,"idempotentHint":true,"openWorldHint":false}},)";
  out += R"({"name":"get_archive_info","description":"Inspect files, variants, formats, Hugging Face URL, and import status of an archived checkpoint via GET /llmp/v1/archive/{repo}. Provide either repo or id.","inputSchema":{"type":"object","properties":{"repo":{"type":"string","description":"Archive repo (org/name) or repo@commit ID."},"id":{"type":"string","description":"Alias for repo."}}},"annotations":{"title":"Get Archive Info","readOnlyHint":true,"destructiveHint":false,"idempotentHint":true,"openWorldHint":false}},)";
  out += R"({"name":"list_media_models","description":"List installed image, video, speech (TTS), and transcription (STT) models and supported voices.","inputSchema":{"type":"object","properties":{}},"annotations":{"title":"List Media Models","readOnlyHint":true,"destructiveHint":false,"idempotentHint":true,"openWorldHint":false}},)";
  // Chat / subagent
  out += R"({"name":"ask_model","description":"Run chat, vision/audio/video/PDF, tool-calling, reasoning, or structured JSON inference on an installed model. Pass a stable conversation_id to reuse KV/continuation state across turns; call close_continuation when done. Example: {\"model\":\"<id>\",\"conversation_id\":\"task-1\",\"messages\":[{\"role\":\"user\",\"content\":\"Summarize.\"}],\"reasoning_effort\":\"medium\"}","inputSchema":{"type":"object","properties":{"model":{"type":"string","description":"Exact installed model ID from list_models."},"conversation_id":{"type":"string","description":"Optional logical conversation ID for stateful multi-turn KV/continuation reuse."},"system":{"type":"string","description":"Optional system prompt."},"messages":{"type":"array","description":"OpenAI-style chat messages; content may be a string or multimodal array referencing data URIs, base64, or art_... handles."},"prompt":{"type":"string","description":"Convenience single user prompt when messages is omitted."},"reasoning_effort":{"type":"string","enum":["low","medium","high","xhigh"],"description":"Optional reasoning effort control."},"json_schema":{"type":"object","description":"Optional JSON Schema for grammar-constrained structured output."},"max_tokens":{"type":"integer","description":"Maximum tokens to generate."},"temperature":{"type":"number","description":"Sampling temperature."},"top_p":{"type":"number","description":"Nucleus sampling p."},"seed":{"type":"integer","description":"Optional RNG seed."},"tools":{"type":"array","description":"Optional OpenAI-style function tool definitions."},"tool_choice":{"description":"Optional tool choice directive."}},"required":["model"]},"annotations":{"title":"Ask Model","readOnlyHint":true,"destructiveHint":false,"idempotentHint":false,"openWorldHint":false}},)";
  // Media & specialist tools
  out += R"({"name":"generate_image","description":"Generate image(s) via /v1/images/generations. Large outputs return an art_... artifact handle instead of giant inline base64.","inputSchema":{"type":"object","properties":{"prompt":{"type":"string","description":"Text description of the image."},"model":{"type":"string","description":"Installed image model ID."},"negative_prompt":{"type":"string"},"size":{"type":"string","description":"Dimensions WxH (e.g. '1024x1024')."},"n":{"type":"integer","description":"Number of images (1-16)."},"num_inference_steps":{"type":"integer"},"guidance_scale":{"type":"number"},"seed":{"type":"integer","description":"Unsigned 64-bit RNG seed."}},"required":["prompt"]},"annotations":{"title":"Generate Image","readOnlyHint":false,"destructiveHint":false,"idempotentHint":false,"openWorldHint":false}},)";
  out += R"({"name":"edit_image","description":"Edit an existing image via /v1/images/edits. Accepts base64, data URI, or an art_... artifact handle.","inputSchema":{"type":"object","properties":{"image":{"type":"string","description":"Input image (data URI, base64, or art_... handle)."},"prompt":{"type":"string","description":"Edit instructions."},"model":{"type":"string"},"mask":{"type":"string","description":"Optional mask (data URI, base64, or art_... handle)."},"negative_prompt":{"type":"string"},"size":{"type":"string"},"num_inference_steps":{"type":"integer"},"guidance_scale":{"type":"number"},"seed":{"type":"integer"}},"required":["image","prompt"]},"annotations":{"title":"Edit Image","readOnlyHint":false,"destructiveHint":false,"idempotentHint":false,"openWorldHint":false}},)";
  out += R"({"name":"generate_speech","description":"Synthesize WAV speech audio via /v1/audio/speech. Large audio outputs return an art_... artifact handle.","inputSchema":{"type":"object","properties":{"input":{"type":"string","description":"Text to synthesize."},"model":{"type":"string"},"voice":{"type":"string"},"speed":{"type":"number"},"reference_audio":{"type":"string","description":"Optional WAV voice-cloning reference (data URI, base64, or art_... handle)."},"reference_text":{"type":"string"}},"required":["input"]},"annotations":{"title":"Generate Speech","readOnlyHint":false,"destructiveHint":false,"idempotentHint":false,"openWorldHint":false}},)";
  out += R"({"name":"transcribe_audio","description":"Transcribe WAV audio to text via /v1/audio/transcriptions. Accepts base64, data URI, or an art_... artifact handle.","inputSchema":{"type":"object","properties":{"file":{"type":"string","description":"WAV audio (data URI, base64, or art_... handle)."},"model":{"type":"string"},"language":{"type":"string"},"prompt":{"type":"string"},"response_format":{"type":"string","enum":["json","verbose_json","text","srt","vtt"]}},"required":["file"]},"annotations":{"title":"Transcribe Audio","readOnlyHint":true,"destructiveHint":false,"idempotentHint":true,"openWorldHint":false}},)";
  out += R"({"name":"generate_video","description":"Submit an asynchronous video generation job via /v1/videos.","inputSchema":{"type":"object","properties":{"prompt":{"type":"string"},"model":{"type":"string"},"size":{"type":"string"},"seconds":{"type":"number"},"duration_seconds":{"type":"number"},"fps":{"type":"integer"},"num_inference_steps":{"type":"integer"},"guidance_scale":{"type":"number"},"seed":{"type":"integer"},"image":{"type":"string","description":"Optional initial frame (data URI, base64, or art_... handle)."}},"required":["prompt"]},"annotations":{"title":"Generate Video","readOnlyHint":false,"destructiveHint":false,"idempotentHint":false,"openWorldHint":false}},)";
  out += R"({"name":"get_video_status","description":"Check video job status and optionally store completed MP4 content as an art_... artifact handle.","inputSchema":{"type":"object","properties":{"id":{"type":"string","description":"Video job ID."},"include_content":{"type":"boolean","description":"Fetch video content when completed (default true)."}},"required":["id"]},"annotations":{"title":"Get Video Status","readOnlyHint":true,"destructiveHint":false,"idempotentHint":true,"openWorldHint":false}},)";
  out += R"({"name":"cancel_video","description":"Cancel and delete a queued or active video generation job via DELETE /v1/videos/{id}.","inputSchema":{"type":"object","properties":{"id":{"type":"string","description":"Video job ID."}},"required":["id"]},"annotations":{"title":"Cancel Video","readOnlyHint":false,"destructiveHint":false,"idempotentHint":true,"openWorldHint":false}},)";
  out += R"json({"name":"decide","description":"Evaluate structured decisions/questions using a Decision model via /v1/systemone. Supports decision_attention_layout for zero-dense-mask layout control.","inputSchema":{"type":"object","properties":{"model":{"type":"string","description":"Installed decision model ID."},"state":{"description":"State text or structured object to evaluate."},"questions":{"type":"array","description":"Decision questions specification."},"decision_attention_layout":{"type":"string","description":"Optional attention layout selector forwarded to /v1/systemone (e.g. 'auto', 'packed', 'causal')."},"read_kwargs":{"type":"object"},"max_tokens":{"type":"integer"},"temperature":{"type":"number"}},"required":["model","state","questions"]},"annotations":{"title":"Decide (SystemOne)","readOnlyHint":true,"destructiveHint":false,"idempotentHint":true,"openWorldHint":false}},)json";
  out += R"({"name":"embed","description":"Compute dense vector embeddings via /v1/embeddings.","inputSchema":{"type":"object","properties":{"model":{"type":"string","description":"Installed embedding model ID."},"input":{"description":"String or array of strings to embed."},"encoding_format":{"type":"string"},"dimensions":{"type":"integer"}},"required":["model","input"]},"annotations":{"title":"Embed","readOnlyHint":true,"destructiveHint":false,"idempotentHint":true,"openWorldHint":false}},)";
  out += R"({"name":"get_artifact","description":"Retrieve a bounded base64 chunk of a stored media artifact handle (art_...).","inputSchema":{"type":"object","properties":{"handle":{"type":"string","description":"Artifact handle (art_... or llmp-artifact://art_...)."},"offset":{"type":"integer","description":"Byte offset (default 0)."},"max_bytes":{"type":"integer","description":"Maximum raw bytes to return (capped by server chunk limit)."}},"required":["handle"]},"annotations":{"title":"Get Artifact","readOnlyHint":true,"destructiveHint":false,"idempotentHint":true,"openWorldHint":false}},)";
  // Non-destructive lifecycle (default enabled)
  out += R"({"name":"warm_model","description":"Warm a model's weights (and optional continuation handle) into memory via /llmp/v1/warm.","inputSchema":{"type":"object","properties":{"model":{"type":"string"},"conversation_handle":{"type":"string","description":"Optional continuation/conversation handle to warm."},"handle":{"type":"string","description":"Alias for conversation_handle."}},"required":["model"]},"annotations":{"title":"Warm Model","readOnlyHint":false,"destructiveHint":false,"idempotentHint":true,"openWorldHint":false}},)";
  out += R"({"name":"release_model","description":"Unload a model or release a continuation handle via /llmp/v1/release.","inputSchema":{"type":"object","properties":{"model":{"type":"string"},"handle":{"type":"string"}}},"annotations":{"title":"Release Model","readOnlyHint":false,"destructiveHint":false,"idempotentHint":true,"openWorldHint":false}},)";
  out += R"({"name":"close_continuation","description":"Close a stateful conversation or continuation handle via /llmp/v1/continuations/close to free KV/state memory.","inputSchema":{"type":"object","properties":{"conversation_id":{"type":"string","description":"Logical conversation_id used with ask_model."},"handle":{"type":"string","description":"Explicit llmp-continuation handle."}}},"annotations":{"title":"Close Continuation","readOnlyHint":false,"destructiveHint":false,"idempotentHint":true,"openWorldHint":false}},)";
  out += R"({"name":"install_model","description":"Submit an asynchronous Hugging Face model download and import job via /llmp/v1/models/install.","inputSchema":{"type":"object","properties":{"repo":{"type":"string","description":"Hugging Face repo ID (org/name)."},"quant":{"type":"string"},"conflict_key":{"type":"string"}},"required":["repo"]},"annotations":{"title":"Install Model","readOnlyHint":false,"destructiveHint":false,"idempotentHint":false,"openWorldHint":true}},)";
  out += R"({"name":"import_status","description":"Inspect model install/import jobs via /llmp/v1/jobs or /llmp/v1/jobs/{job_id}.","inputSchema":{"type":"object","properties":{"job_id":{"type":"string","description":"Optional specific job ID."}}},"annotations":{"title":"Import Status","readOnlyHint":true,"destructiveHint":false,"idempotentHint":true,"openWorldHint":false}})";
  // Admin-only destructive tool (hidden & refused for anonymous/inference)
  if (scope == AuthScope::kAdmin) {
    out += R"(,{"name":"remove_model","description":"ADMIN ONLY: Permanently delete a prepared model artifact via DELETE /llmp/v1/models/{id}.","inputSchema":{"type":"object","properties":{"model":{"type":"string","description":"Artifact ID to remove."}},"required":["model"]},"annotations":{"title":"Remove Model","readOnlyHint":false,"destructiveHint":true,"idempotentHint":true,"openWorldHint":false}})";
  }
  out += "]}";
  return out;
}

std::optional<std::string> HandleMcpMessage(std::string_view body, const McpToolContext& ctx) {
  auto doc = base::json::Parse(body);
  if (!doc || !doc->root().is_object()) {
    return MakeJsonRpcError("", -32700, "Parse error");
  }
  const auto& root = doc->root();
  auto id_val = root.find("id");
  const bool is_notification = !id_val.has_value();
  std::string id_raw = "null";
  if (id_val) {
    if (id_val->is_number()) id_raw = std::string(id_val->number());
    else if (id_val->is_string()) id_raw = Quoted(id_val->string());
  }

  auto method_val = root.find("method");
  if (!method_val || !method_val->is_string()) {
    if (is_notification) return std::nullopt;
    return MakeJsonRpcError(id_raw, -32600, "Invalid Request: missing method");
  }
  const std::string_view method = method_val->string();

  if (method == "notifications/initialized" ||
      (is_notification && method.starts_with("notifications/"))) {
    return std::nullopt;
  }

  if (method == "initialize") {
    std::string proto(kProtocolVersionDefault);
    if (auto params = root.find("params"); params && params->is_object()) {
      if (auto pv = params->find("protocolVersion");
          pv && pv->is_string() && !pv->string().empty()) {
        proto = std::string(pv->string());
      }
    }
    const LiveCapabilities caps = FetchLiveCapabilities(ctx);
    const std::string instructions = BuildInitializeInstructions(caps, ctx.auth_scope);
    const std::string ver = ctx.version.empty() ? "0.1.0" : ctx.version;
    const std::string result = std::format(
        R"({{"protocolVersion":{},"capabilities":{{"tools":{{"listChanged":false}},"resources":{{"listChanged":false,"subscribe":false}}}},"serverInfo":{{"name":"llmp-mcp","version":{}}},"instructions":{}}})",
        Quoted(proto), Quoted(ver), Quoted(instructions));
    return MakeJsonRpcResult(id_raw, result);
  }

  if (method == "ping") {
    return MakeJsonRpcResult(id_raw, "{}");
  }

  if (method == "tools/list") {
    return MakeJsonRpcResult(id_raw, BuildToolsListJson(ctx.auth_scope));
  }

  if (method == "resources/list") {
    return MakeJsonRpcResult(
        id_raw,
        R"({"resources":[{"uri":"llmp://models","name":"Installed Models","description":"Live model catalog with modalities, context windows, reasoning support, and voices.","mimeType":"application/json"},{"uri":"llmp://status","name":"Node Status","description":"Resident vs paged-out models, VRAM/RAM/spill usage, active queues, and swap timings.","mimeType":"application/json"},{"uri":"llmp://guide","name":"Usage Guide","description":"Live-capability-aware guide for optimal llmpalooza MCP usage.","mimeType":"text/markdown"}]})");
  }

  if (method == "resources/read") {
    auto params = root.find("params");
    auto uri_v = params && params->is_object() ? params->find("uri") : std::nullopt;
    if (!uri_v || !uri_v->is_string()) {
      return MakeJsonRpcError(id_raw, -32602, "Invalid params: uri is required");
    }
    const std::string_view uri = uri_v->string();
    if (uri == "llmp://models") {
      auto resp = CallUpstream(ctx, "GET", "/v1/models");
      if (!resp || resp->status != 200) {
        return MakeJsonRpcError(id_raw, -32000,
                                resp ? ExtractUpstreamError(resp->body) : resp.error());
      }
      return MakeJsonRpcResult(
          id_raw, std::format(R"({{"contents":[{{"uri":"llmp://models","mimeType":"application/json","text":{}}}]}})",
                              Quoted(resp->body)));
    }
    if (uri == "llmp://status") {
      auto resp = CallUpstream(ctx, "GET", "/llmp/v1/status");
      if (!resp || resp->status != 200) {
        return MakeJsonRpcError(id_raw, -32000,
                                resp ? ExtractUpstreamError(resp->body) : resp.error());
      }
      return MakeJsonRpcResult(
          id_raw, std::format(R"({{"contents":[{{"uri":"llmp://status","mimeType":"application/json","text":{}}}]}})",
                              Quoted(resp->body)));
    }
    if (uri == "llmp://guide") {
      const LiveCapabilities caps = FetchLiveCapabilities(ctx);
      const std::string guide = BuildGuideMarkdown(caps, ctx);
      return MakeJsonRpcResult(
          id_raw, std::format(R"({{"contents":[{{"uri":"llmp://guide","mimeType":"text/markdown","text":{}}}]}})",
                              Quoted(guide)));
    }
    return MakeJsonRpcError(id_raw, -32002, std::format("Resource not found: {}", uri));
  }

  if (method == "tools/call") {
    auto params = root.find("params");
    if (!params || !params->is_object()) {
      return MakeJsonRpcError(id_raw, -32602, "Invalid params: params must be an object");
    }
    auto name_v = params->find("name");
    if (!name_v || !name_v->is_string()) {
      return MakeJsonRpcError(id_raw, -32602, "Invalid params: name is required");
    }
    const std::string_view name = name_v->string();
    base::json::Value args = *params;
    if (auto a = params->find("arguments"); a && a->is_object()) {
      args = *a;
    }

    if (name == "list_models") return HandleListModels(id_raw, ctx, false);
    if (name == "get_model_info") return HandleGetModelInfo(id_raw, args, ctx);
    if (name == "list_archive") return HandleListArchive(id_raw, ctx);
    if (name == "get_archive_info") return HandleGetArchiveInfo(id_raw, args, ctx);
    if (name == "list_media_models") return HandleListModels(id_raw, ctx, true);
    if (name == "ask_model") return HandleAskModel(id_raw, args, ctx);
    if (name == "generate_image") return HandleGenerateImage(id_raw, args, ctx);
    if (name == "edit_image") return HandleEditImage(id_raw, args, ctx);
    if (name == "generate_speech") return HandleGenerateSpeech(id_raw, args, ctx);
    if (name == "transcribe_audio") return HandleTranscribeAudio(id_raw, args, ctx);
    if (name == "generate_video") return HandleGenerateVideo(id_raw, args, ctx);
    if (name == "get_video_status") return HandleGetVideoStatus(id_raw, args, ctx);
    if (name == "cancel_video") return HandleCancelVideo(id_raw, args, ctx);
    if (name == "decide") return HandleDecide(id_raw, args, ctx);
    if (name == "embed") return HandleEmbed(id_raw, args, ctx);
    if (name == "get_artifact") return HandleGetArtifact(id_raw, args, ctx);
    if (name == "warm_model") return HandleWarmModel(id_raw, args, ctx);
    if (name == "release_model") return HandleReleaseModel(id_raw, args, ctx);
    if (name == "close_continuation") return HandleCloseContinuation(id_raw, args, ctx);
    if (name == "install_model") return HandleInstallModel(id_raw, args, ctx);
    if (name == "import_status") return HandleImportStatus(id_raw, args, ctx);
    if (name == "remove_model") return HandleRemoveModel(id_raw, args, ctx);

    return MakeToolText(id_raw, std::format("unknown tool: {}", name), true);
  }

  if (is_notification) return std::nullopt;
  return MakeJsonRpcError(id_raw, -32601, std::format("Method not found: {}", method));
}

}  // namespace llmp::mcp
