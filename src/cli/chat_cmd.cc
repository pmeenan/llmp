// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "cli/chat_cmd.h"

#include <curl/curl.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/json.h"
#include "cli/cli.h"
#include "config/node_config.h"

namespace llmp::cli {
namespace {

constexpr std::size_t kMaxHttpResponseBytes = std::size_t{32} << 20U;
constexpr std::string_view kDefaultEndpoint = "http://127.0.0.1:8114";

constexpr std::string_view kChatHelp =
    "Usage: llmp chat [model] [-p/--prompt TEXT] [--system TEXT] [--endpoint URL]\n"
    "                 [--api-key KEY] [--ca-cert PATH] [--max-tokens N]\n"
    "                 [--temperature F] [--no-stream] [--json] [--help]\n"
    "\n"
    "Built-in terminal chat client backed by /v1/chat/completions with streaming\n"
    "SSE output and multi-turn llmp-continuation reuse.\n"
    "\n"
    "REPL commands:\n"
    "  /exit, /quit         exit the chat session\n"
    "  /reset               clear conversation history and continuation state\n"
    "  /model <name>        switch active model and reset continuation state\n"
    "  /help                show REPL commands\n";

bool WriteText(std::FILE* stream, std::string_view text) {
  return std::fwrite(text.data(), 1, text.size(), stream) == text.size() &&
         std::fflush(stream) == 0;
}

class CurlGlobalInit {
 public:
  CurlGlobalInit() { (void)curl_global_init(CURL_GLOBAL_DEFAULT); }
};

void EnsureCurlInit() {
  static CurlGlobalInit init;
  (void)init;
}

struct CurlDeleter {
  void operator()(CURL* h) const noexcept {
    if (h != nullptr) curl_easy_cleanup(h);
  }
};

struct SlistDeleter {
  void operator()(curl_slist* l) const noexcept {
    if (l != nullptr) curl_slist_free_all(l);
  }
};

using CurlHandle = std::unique_ptr<CURL, CurlDeleter>;
using CurlSlist = std::unique_ptr<curl_slist, SlistDeleter>;

std::string_view TrimAscii(std::string_view s) {
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front())) != 0) {
    s.remove_prefix(1);
  }
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back())) != 0) {
    s.remove_suffix(1);
  }
  return s;
}

std::string LowerAscii(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }
  return out;
}

std::string StripTrailingSlash(std::string url) {
  while (!url.empty() && url.back() == '/') {
    url.pop_back();
  }
  return url;
}

bool ValidateEndpointUrl(std::string_view url) {
  return url.starts_with("http://") || url.starts_with("https://");
}

std::string ResolveDefaultEndpoint() {
  if (const char* env = std::getenv("LLMP_ENDPOINT"); env != nullptr && env[0] != '\0') {
    return StripTrailingSlash(env);
  }
  config::LoadOptions opts;
  opts.main_file = std::filesystem::path(config::kDefaultConfigFile);
  if (const char* env_cfg = std::getenv("LLMP_CONFIG"); env_cfg != nullptr && env_cfg[0] != '\0') {
    opts.main_file = std::filesystem::path(env_cfg);
  }
  opts.main_file_optional = true;
  if (auto cfg = config::LoadNodeConfig(opts)) {
    return std::format("http://127.0.0.1:{}", cfg->client.port);
  }
  return std::string(kDefaultEndpoint);
}

std::string ResolveDefaultModelFromConfig() {
  config::LoadOptions opts;
  opts.main_file = std::filesystem::path(config::kDefaultConfigFile);
  if (const char* env_cfg = std::getenv("LLMP_CONFIG"); env_cfg != nullptr && env_cfg[0] != '\0') {
    opts.main_file = std::filesystem::path(env_cfg);
  }
  opts.main_file_optional = true;
  if (auto cfg = config::LoadNodeConfig(opts)) {
    return cfg->client.default_model;
  }
  return {};
}

std::string ResolveDefaultApiKey() {
  if (const char* env = std::getenv("LLMP_API_KEY"); env != nullptr && env[0] != '\0') {
    return env;
  }
  return {};
}

struct HeaderState {
  std::string continuation;
};

std::size_t HeaderCallback(char* buffer, std::size_t size, std::size_t nitems, void* userdata) {
  const std::size_t bytes = size * nitems;
  auto* st = static_cast<HeaderState*>(userdata);
  std::string_view line(buffer, bytes);
  const std::size_t colon = line.find(':');
  if (colon != std::string_view::npos) {
    const std::string key = LowerAscii(TrimAscii(line.substr(0, colon)));
    if (key == "llmp-continuation") {
      const std::string_view val = TrimAscii(line.substr(colon + 1));
      if (!val.empty()) {
        st->continuation = std::string(val);
      }
    }
  }
  return bytes;
}

struct BufferWriteState {
  std::string body;
  bool overflow = false;
};

std::size_t BufferWriteCallback(char* ptr, std::size_t size, std::size_t nmemb, void* userdata) {
  const std::size_t bytes = size * nmemb;
  auto* st = static_cast<BufferWriteState*>(userdata);
  if (st->body.size() + bytes > kMaxHttpResponseBytes) {
    st->overflow = true;
    return 0;
  }
  st->body.append(ptr, bytes);
  return bytes;
}

struct StreamWriteState {
  SseChatParser parser;
  std::function<void(const SseChatDelta&)> on_delta;
  std::string raw_body;  // captured for error reporting on non-2xx
  bool raw_overflow = false;
  CURL* curl = nullptr;
  long http_status = 0;
};

std::size_t StreamWriteCallback(char* ptr, std::size_t size, std::size_t nmemb, void* userdata) {
  const std::size_t bytes = size * nmemb;
  auto* st = static_cast<StreamWriteState*>(userdata);
  if (st->http_status == 0 && st->curl != nullptr) {
    (void)curl_easy_getinfo(st->curl, CURLINFO_RESPONSE_CODE, &st->http_status);
  }
  if (st->http_status >= 400) {
    if (st->raw_body.size() + bytes <= kMaxHttpResponseBytes) {
      st->raw_body.append(ptr, bytes);
    } else {
      st->raw_overflow = true;
    }
    return bytes;
  }
  st->parser.Feed(std::string_view(ptr, bytes), st->on_delta);
  return bytes;
}

void ParseSseDataPayload(std::string_view data,
                         const std::function<void(const SseChatDelta&)>& on_delta) {
  const std::string_view trimmed = TrimAscii(data);
  if (trimmed.empty()) return;
  if (trimmed == "[DONE]") {
    SseChatDelta d;
    d.done = true;
    on_delta(d);
    return;
  }
  auto doc = base::json::Parse(trimmed);
  if (!doc || !doc->root().is_object()) return;
  const auto& root = doc->root();
  if (const auto err = root.find("error")) {
    SseChatDelta delta;
    delta.has_error = true;
    if (err->is_string() && !err->string().empty()) {
      delta.error = std::string(err->string());
    } else if (err->is_object()) {
      if (const auto msg = err->find("message"); msg && msg->is_string() && !msg->string().empty()) {
        delta.error = std::string(msg->string());
      } else {
        delta.error = std::string(trimmed);
      }
    } else {
      delta.error = std::string(trimmed);
    }
    if (delta.error.empty()) delta.error = "stream error";
    on_delta(delta);
    return;
  }
  SseChatDelta delta;
  bool any = false;

  if (const auto choices = root.find("choices"); choices && choices->is_array() &&
                                                 choices->size() > 0) {
    const auto c0 = choices->at(0);
    if (c0.is_object()) {
      if (const auto fr = c0.find("finish_reason"); fr && fr->is_string()) {
        delta.finish_reason = std::string(fr->string());
        any = true;
      }
      const auto d_opt = c0.find("delta");
      const auto m_opt = c0.find("message");
      const auto src = (d_opt && d_opt->is_object()) ? d_opt : m_opt;
      if (src && src->is_object()) {
        if (const auto rc = src->find("reasoning_content"); rc && rc->is_string()) {
          delta.reasoning = std::string(rc->string());
          any = true;
        } else if (const auto r = src->find("reasoning"); r && r->is_string()) {
          delta.reasoning = std::string(r->string());
          any = true;
        }
        if (const auto c = src->find("content"); c && c->is_string()) {
          delta.content = std::string(c->string());
          any = true;
        }
      }
    }
  }
  if (const auto usage = root.find("usage"); usage && usage->is_object()) {
    if (const auto pt = usage->find("prompt_tokens"); pt && pt->uint64()) {
      delta.prompt_tokens = *pt->uint64();
      delta.has_usage = true;
      any = true;
    }
    if (const auto ct = usage->find("completion_tokens"); ct && ct->uint64()) {
      delta.completion_tokens = *ct->uint64();
      delta.has_usage = true;
      any = true;
    }
  }
  if (any) {
    on_delta(delta);
  }
}

void ProcessSseEvent(std::string_view event_block,
                     const std::function<void(const SseChatDelta&)>& on_delta) {
  std::string data_joined;
  std::size_t pos = 0;
  while (pos <= event_block.size()) {
    const std::size_t nl = event_block.find('\n', pos);
    std::string_view line =
        (nl == std::string_view::npos) ? event_block.substr(pos) : event_block.substr(pos, nl - pos);
    if (!line.empty() && line.back() == '\r') {
      line.remove_suffix(1);
    }
    if (line.starts_with("data:")) {
      std::string_view payload = line.substr(5);
      if (!payload.empty() && payload.front() == ' ') {
        payload.remove_prefix(1);
      }
      if (!data_joined.empty()) data_joined.push_back('\n');
      data_joined.append(payload);
    }
    if (nl == std::string_view::npos) break;
    pos = nl + 1;
  }
  if (!data_joined.empty()) {
    ParseSseDataPayload(data_joined, on_delta);
  }
}

std::string ExtractErrorMessage(std::string_view body) {
  auto doc = base::json::Parse(body);
  if (doc && doc->root().is_object()) {
    if (const auto err = doc->root().find("error")) {
      if (err->is_string() && !err->string().empty()) return std::string(err->string());
      if (err->is_object()) {
        if (const auto msg = err->find("message"); msg && msg->is_string()) {
          return std::string(msg->string());
        }
      }
    }
    if (const auto msg = doc->root().find("message"); msg && msg->is_string()) {
      return std::string(msg->string());
    }
  }
  return std::string(TrimAscii(body));
}

struct ChatMessage {
  std::string role;
  std::string content;
};

struct ChatOptions {
  std::string model;
  std::optional<std::string> prompt;
  std::optional<std::string> system_prompt;
  std::string endpoint;
  std::string api_key;
  std::string ca_cert;
  std::optional<std::uint32_t> max_tokens;
  std::optional<double> temperature;
  bool stream = true;
  bool as_json = false;
};

void RestrictCurlProtocols(CURL* curl) {
#if LIBCURL_VERSION_NUM >= 0x075500
  curl_easy_setopt(curl, CURLOPT_PROTOCOLS_STR, "http,https");
#else
  curl_easy_setopt(curl, CURLOPT_PROTOCOLS, CURLPROTO_HTTP | CURLPROTO_HTTPS);
#endif
}

std::expected<std::string, std::string> HttpGet(const std::string& url, const std::string& api_key,
                                                const std::string& ca_cert, long timeout_s) {
  if (!ValidateEndpointUrl(url)) {
    return std::unexpected("unsupported URL scheme (only http:// and https:// are allowed)");
  }
  EnsureCurlInit();
  CurlHandle curl(curl_easy_init());
  if (!curl) return std::unexpected("curl_easy_init() failed");
  BufferWriteState buf;
  CurlSlist headers;
  if (!api_key.empty()) {
    headers.reset(curl_slist_append(headers.release(),
                                    std::format("Authorization: Bearer {}", api_key).c_str()));
  }
  RestrictCurlProtocols(curl.get());
  curl_easy_setopt(curl.get(), CURLOPT_URL, url.c_str());
  curl_easy_setopt(curl.get(), CURLOPT_HTTPHEADER, headers.get());
  curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION, BufferWriteCallback);
  curl_easy_setopt(curl.get(), CURLOPT_WRITEDATA, &buf);
  curl_easy_setopt(curl.get(), CURLOPT_CONNECTTIMEOUT, 10L);
  curl_easy_setopt(curl.get(), CURLOPT_TIMEOUT, timeout_s);
  curl_easy_setopt(curl.get(), CURLOPT_FOLLOWLOCATION, 0L);
  if (!ca_cert.empty()) {
    curl_easy_setopt(curl.get(), CURLOPT_CAINFO, ca_cert.c_str());
  }
  const CURLcode rc = curl_easy_perform(curl.get());
  if (rc != CURLE_OK) {
    return std::unexpected(std::format("GET {} failed: {}", url, curl_easy_strerror(rc)));
  }
  long status = 0;
  (void)curl_easy_getinfo(curl.get(), CURLINFO_RESPONSE_CODE, &status);
  if (status < 200 || status >= 300) {
    return std::unexpected(std::format("HTTP {}: {}", status, ExtractErrorMessage(buf.body)));
  }
  return std::move(buf.body);
}

std::expected<std::string, std::string> AutoPickModel(const ChatOptions& opts) {
  auto body = HttpGet(opts.endpoint + "/v1/models", opts.api_key, opts.ca_cert, 15L);
  if (!body) return std::unexpected(body.error());
  auto doc = base::json::Parse(*body);
  if (!doc || !doc->root().is_object()) {
    return std::unexpected("invalid JSON response from GET /v1/models");
  }
  const auto data = doc->root().find("data");
  if (!data || !data->is_array() || data->size() == 0) {
    return std::unexpected("no models available on server (GET /v1/models returned empty list)");
  }
  std::string fallback_id;
  for (std::size_t i = 0; i < data->size(); ++i) {
    const auto item = data->at(i);
    if (!item.is_object()) continue;
    const auto id = item.find("id");
    if (!id || !id->is_string() || id->string().empty()) continue;
    if (fallback_id.empty()) fallback_id = std::string(id->string());
    // Prefer a model whose modality/type hints chat or is not obviously an
    // embedding/audio/image-only endpoint.
    if (const auto mod = item.find("modality"); mod && mod->is_string()) {
      const std::string m = LowerAscii(mod->string());
      if (m == "chat" || m == "text" || m == "vlm") {
        return std::string(id->string());
      }
      continue;
    }
    const std::string lower = LowerAscii(id->string());
    if (lower.find("embed") == std::string::npos && lower.find("whisper") == std::string::npos &&
        lower.find("tts") == std::string::npos && lower.find("flux") == std::string::npos) {
      return std::string(id->string());
    }
  }
  if (fallback_id.empty()) {
    return std::unexpected("no usable model id found in GET /v1/models");
  }
  return fallback_id;
}

std::string BuildRequestBody(const ChatOptions& opts, const std::string& model,
                             const std::vector<ChatMessage>& messages, bool stream) {
  std::string out = "{\"model\":";
  base::json::AppendQuoted(model, out);
  out.append(",\"messages\":[");
  for (std::size_t i = 0; i < messages.size(); ++i) {
    if (i > 0) out.push_back(',');
    out.append("{\"role\":");
    base::json::AppendQuoted(messages[i].role, out);
    out.append(",\"content\":");
    base::json::AppendQuoted(messages[i].content, out);
    out.push_back('}');
  }
  out.push_back(']');
  out.append(std::format(",\"stream\":{}", stream ? "true" : "false"));
  if (stream) {
    out.append(",\"stream_options\":{\"include_usage\":true}");
  }
  if (opts.max_tokens) {
    out.append(std::format(",\"max_tokens\":{}", *opts.max_tokens));
  }
  if (opts.temperature) {
    out.append(std::format(",\"temperature\":{:.4g}", *opts.temperature));
  }
  out.push_back('}');
  return out;
}

struct TurnResult {
  std::string content;
  std::string reasoning;
  std::string continuation;
  std::uint64_t prompt_tokens = 0;
  std::uint64_t completion_tokens = 0;
  bool has_usage = false;
};

void CloseContinuation(const ChatOptions& opts, const std::string& handle) {
  if (handle.empty() || !ValidateEndpointUrl(opts.endpoint)) return;
  EnsureCurlInit();
  CurlHandle curl(curl_easy_init());
  if (!curl) return;

  std::string body = "{\"handle\":";
  base::json::AppendQuoted(handle, body);
  body.push_back('}');

  CurlSlist headers;
  headers.reset(curl_slist_append(headers.release(), "Content-Type: application/json"));
  if (!opts.api_key.empty()) {
    headers.reset(curl_slist_append(
        headers.release(), std::format("Authorization: Bearer {}", opts.api_key).c_str()));
  }

  BufferWriteState sink;
  const std::string url = opts.endpoint + "/llmp/v1/continuations/close";
  RestrictCurlProtocols(curl.get());
  curl_easy_setopt(curl.get(), CURLOPT_URL, url.c_str());
  curl_easy_setopt(curl.get(), CURLOPT_POST, 1L);
  curl_easy_setopt(curl.get(), CURLOPT_POSTFIELDS, body.data());
  curl_easy_setopt(curl.get(), CURLOPT_POSTFIELDSIZE_LARGE, static_cast<curl_off_t>(body.size()));
  curl_easy_setopt(curl.get(), CURLOPT_HTTPHEADER, headers.get());
  curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION, BufferWriteCallback);
  curl_easy_setopt(curl.get(), CURLOPT_WRITEDATA, &sink);
  curl_easy_setopt(curl.get(), CURLOPT_CONNECTTIMEOUT, 3L);
  curl_easy_setopt(curl.get(), CURLOPT_TIMEOUT, 5L);
  curl_easy_setopt(curl.get(), CURLOPT_FOLLOWLOCATION, 0L);
  if (!opts.ca_cert.empty()) {
    curl_easy_setopt(curl.get(), CURLOPT_CAINFO, opts.ca_cert.c_str());
  }
  (void)curl_easy_perform(curl.get());
}

std::expected<TurnResult, std::string> ExecuteChatTurn(const ChatOptions& opts,
                                                       const std::string& model,
                                                       const std::vector<ChatMessage>& messages,
                                                       const std::string& continuation_in,
                                                       bool is_final, std::FILE* out,
                                                       bool print_live) {
  EnsureCurlInit();
  CurlHandle curl(curl_easy_init());
  if (!curl) return std::unexpected("curl_easy_init() failed");

  const std::string url = opts.endpoint + "/v1/chat/completions";
  const bool use_stream = opts.stream && !opts.as_json;
  const std::string req_body = BuildRequestBody(opts, model, messages, use_stream);

  CurlSlist headers;
  headers.reset(curl_slist_append(headers.release(), "Content-Type: application/json"));
  // Omitting `llmp-retain` defaults to RetainMode::kRetain (publishes a
  // `llmp-continuation` handle for multi-turn reuse); only one-shot prompts
  // send `llmp-retain: final`.
  if (is_final) {
    headers.reset(curl_slist_append(headers.release(), "llmp-retain: final"));
  }
  if (!continuation_in.empty()) {
    headers.reset(curl_slist_append(
        headers.release(), std::format("llmp-continuation: {}", continuation_in).c_str()));
  }
  if (!opts.api_key.empty()) {
    headers.reset(curl_slist_append(
        headers.release(), std::format("Authorization: Bearer {}", opts.api_key).c_str()));
  }

  HeaderState hdr_state;
  TurnResult result;

  RestrictCurlProtocols(curl.get());
  curl_easy_setopt(curl.get(), CURLOPT_URL, url.c_str());
  curl_easy_setopt(curl.get(), CURLOPT_POST, 1L);
  curl_easy_setopt(curl.get(), CURLOPT_POSTFIELDS, req_body.data());
  curl_easy_setopt(curl.get(), CURLOPT_POSTFIELDSIZE_LARGE,
                   static_cast<curl_off_t>(req_body.size()));
  curl_easy_setopt(curl.get(), CURLOPT_HTTPHEADER, headers.get());
  curl_easy_setopt(curl.get(), CURLOPT_HEADERFUNCTION, HeaderCallback);
  curl_easy_setopt(curl.get(), CURLOPT_HEADERDATA, &hdr_state);
  curl_easy_setopt(curl.get(), CURLOPT_CONNECTTIMEOUT, 10L);
  curl_easy_setopt(curl.get(), CURLOPT_FOLLOWLOCATION, 0L);
  if (!opts.ca_cert.empty()) {
    curl_easy_setopt(curl.get(), CURLOPT_CAINFO, opts.ca_cert.c_str());
  }

  const bool is_tty = (::isatty(fileno(out)) == 1);
  if (use_stream) {
    bool in_reasoning = false;
    bool printed_content = false;
    bool saw_done = false;
    bool saw_finish_reason = false;
    std::string stream_error;
    StreamWriteState st;
    st.curl = curl.get();
    st.on_delta = [&](const SseChatDelta& d) {
      if (d.has_error) {
        if (stream_error.empty()) {
          stream_error = d.error.empty() ? "stream error" : d.error;
        }
        return;
      }
      if (d.done) {
        saw_done = true;
      }
      if (!d.finish_reason.empty()) {
        saw_finish_reason = true;
      }
      if (!d.reasoning.empty()) {
        result.reasoning.append(d.reasoning);
        if (print_live) {
          if (!in_reasoning) {
            in_reasoning = true;
            WriteText(out, is_tty ? "\x1b[2m[thinking] " : "[thinking] ");
          }
          WriteText(out, d.reasoning);
        }
      }
      if (!d.content.empty()) {
        if (in_reasoning && print_live) {
          in_reasoning = false;
          WriteText(out, is_tty ? "\x1b[0m\n\n" : "\n\n");
        }
        result.content.append(d.content);
        if (print_live) {
          printed_content = true;
          WriteText(out, d.content);
        }
      }
      if (d.has_usage) {
        result.has_usage = true;
        result.prompt_tokens = d.prompt_tokens;
        result.completion_tokens = d.completion_tokens;
      }
    };
    curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION, StreamWriteCallback);
    curl_easy_setopt(curl.get(), CURLOPT_WRITEDATA, &st);

    const CURLcode rc = curl_easy_perform(curl.get());
    if (!stream_error.empty()) {
      if (in_reasoning && print_live && is_tty) WriteText(out, "\x1b[0m\n");
      return std::unexpected(stream_error);
    }
    if (rc != CURLE_OK) {
      if (in_reasoning && print_live && is_tty) WriteText(out, "\x1b[0m\n");
      return std::unexpected(std::format("POST {} failed: {}", url, curl_easy_strerror(rc)));
    }
    long status = 0;
    (void)curl_easy_getinfo(curl.get(), CURLINFO_RESPONSE_CODE, &status);
    if (status < 200 || status >= 300) {
      if (in_reasoning && print_live && is_tty) WriteText(out, "\x1b[0m\n");
      return std::unexpected(
          std::format("HTTP {}: {}", status, ExtractErrorMessage(st.raw_body)));
    }
    st.parser.Finish(st.on_delta);
    if (in_reasoning && print_live) {
      WriteText(out, is_tty ? "\x1b[0m\n" : "\n");
    } else if (printed_content && print_live && !result.content.ends_with('\n')) {
      WriteText(out, "\n");
    }
    if (!stream_error.empty()) {
      return std::unexpected(stream_error);
    }
    if (!saw_done && !saw_finish_reason) {
      return std::unexpected("incomplete stream: missing [DONE] or finish_reason");
    }
  } else {
    BufferWriteState buf;
    curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION, BufferWriteCallback);
    curl_easy_setopt(curl.get(), CURLOPT_WRITEDATA, &buf);
    const CURLcode rc = curl_easy_perform(curl.get());
    if (buf.overflow) {
      return std::unexpected("HTTP response exceeded size limit");
    }
    if (rc != CURLE_OK) {
      return std::unexpected(std::format("POST {} failed: {}", url, curl_easy_strerror(rc)));
    }
    long status = 0;
    (void)curl_easy_getinfo(curl.get(), CURLINFO_RESPONSE_CODE, &status);
    if (status < 200 || status >= 300) {
      return std::unexpected(std::format("HTTP {}: {}", status, ExtractErrorMessage(buf.body)));
    }
    auto doc = base::json::Parse(buf.body);
    if (!doc || !doc->root().is_object()) {
      return std::unexpected("invalid JSON response from /v1/chat/completions");
    }
    if (doc->root().find("error")) {
      return std::unexpected(ExtractErrorMessage(buf.body));
    }
    if (const auto choices = doc->root().find("choices"); choices && choices->is_array() &&
                                                          choices->size() > 0) {
      const auto c0 = choices->at(0);
      if (const auto msg = c0.find("message"); msg && msg->is_object()) {
        if (const auto r = msg->find("reasoning_content"); r && r->is_string()) {
          result.reasoning = std::string(r->string());
        } else if (const auto r2 = msg->find("reasoning"); r2 && r2->is_string()) {
          result.reasoning = std::string(r2->string());
        }
        if (const auto c = msg->find("content"); c && c->is_string()) {
          result.content = std::string(c->string());
        }
      }
    }
    if (const auto usage = doc->root().find("usage"); usage && usage->is_object()) {
      if (const auto pt = usage->find("prompt_tokens"); pt && pt->uint64()) {
        result.prompt_tokens = *pt->uint64();
        result.has_usage = true;
      }
      if (const auto ct = usage->find("completion_tokens"); ct && ct->uint64()) {
        result.completion_tokens = *ct->uint64();
        result.has_usage = true;
      }
    }
    if (print_live) {
      if (!result.reasoning.empty()) {
        WriteText(out, is_tty ? std::format("\x1b[2m[thinking] {}\x1b[0m\n\n", result.reasoning)
                              : std::format("[thinking] {}\n\n", result.reasoning));
      }
      WriteText(out, result.content);
      if (!result.content.ends_with('\n')) WriteText(out, "\n");
    }
  }

  result.continuation = std::move(hdr_state.continuation);
  return result;
}

std::string FormatChatJson(const std::string& model, const TurnResult& res) {
  std::string out = "{\"model\":";
  base::json::AppendQuoted(model, out);
  out.append(",\"content\":");
  base::json::AppendQuoted(res.content, out);
  if (!res.reasoning.empty()) {
    out.append(",\"reasoning\":");
    base::json::AppendQuoted(res.reasoning, out);
  }
  if (!res.continuation.empty()) {
    out.append(",\"continuation\":");
    base::json::AppendQuoted(res.continuation, out);
  }
  if (res.has_usage) {
    out.append(std::format(",\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{}}}",
                           res.prompt_tokens, res.completion_tokens));
  }
  out.append("}\n");
  return out;
}

std::optional<std::uint32_t> ParseU32(std::string_view s) {
  std::uint32_t val = 0;
  const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), val);
  if (ec != std::errc{} || ptr != s.data() + s.size()) return std::nullopt;
  return val;
}

std::optional<double> ParseDouble(std::string_view s) {
  std::string tmp(s);
  char* end = nullptr;
  const double v = std::strtod(tmp.c_str(), &end);
  if (end == tmp.c_str() || *end != '\0') return std::nullopt;
  return v;
}

}  // namespace

void SseChatParser::Feed(std::string_view chunk,
                         const std::function<void(const SseChatDelta&)>& on_delta) {
  if (overflowed) return;
  while (!chunk.empty()) {
    const std::size_t avail = kMaxBufferBytes > buffer.size() ? kMaxBufferBytes - buffer.size() : 0;
    const std::size_t take = std::min(chunk.size(), avail);
    buffer.append(chunk.data(), take);
    chunk.remove_prefix(take);

    bool drained_any = false;
    while (true) {
      std::size_t sep = std::string::npos;
      std::size_t sep_len = 0;
      const std::size_t lf_lf = buffer.find("\n\n");
      const std::size_t crlf_crlf = buffer.find("\r\n\r\n");
      if (lf_lf != std::string::npos && (crlf_crlf == std::string::npos || lf_lf < crlf_crlf)) {
        sep = lf_lf;
        sep_len = 2;
      } else if (crlf_crlf != std::string::npos) {
        sep = crlf_crlf;
        sep_len = 4;
      }
      if (sep == std::string::npos) break;
      const std::string event = buffer.substr(0, sep);
      buffer.erase(0, sep + sep_len);
      ProcessSseEvent(event, on_delta);
      drained_any = true;
    }
    if (!chunk.empty() && !drained_any && buffer.size() >= kMaxBufferBytes) {
      buffer.clear();
      overflowed = true;
      SseChatDelta err;
      err.has_error = true;
      err.overflow = true;
      err.error = "SSE event buffer exceeded 4 MiB limit";
      on_delta(err);
      return;
    }
  }
}

void SseChatParser::Finish(const std::function<void(const SseChatDelta&)>& on_delta) {
  if (overflowed) {
    buffer.clear();
    return;
  }
  if (!TrimAscii(buffer).empty()) {
    const std::string event = std::move(buffer);
    buffer.clear();
    ProcessSseEvent(event, on_delta);
  }
  buffer.clear();
}

int RunChat(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  ChatOptions opts;
  opts.endpoint = ResolveDefaultEndpoint();
  opts.api_key = ResolveDefaultApiKey();

  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "--help" || arg == "-h") {
      return WriteText(out, kChatHelp) ? kExitOk : kExitFailure;
    }
    if (arg == "-p" || arg == "--prompt") {
      if (i + 1 >= args.size()) {
        WriteText(err, "llmp chat: --prompt requires text\n");
        return kExitUsage;
      }
      opts.prompt = std::string(args[++i]);
    } else if (arg == "--system") {
      if (i + 1 >= args.size()) {
        WriteText(err, "llmp chat: --system requires text\n");
        return kExitUsage;
      }
      opts.system_prompt = std::string(args[++i]);
    } else if (arg == "--endpoint") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp chat: --endpoint requires a URL\n");
        return kExitUsage;
      }
      opts.endpoint = StripTrailingSlash(std::string(args[++i]));
    } else if (arg == "--api-key") {
      if (i + 1 >= args.size()) {
        WriteText(err, "llmp chat: --api-key requires a value\n");
        return kExitUsage;
      }
      opts.api_key = std::string(args[++i]);
    } else if (arg == "--ca-cert") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp chat: --ca-cert requires a path\n");
        return kExitUsage;
      }
      opts.ca_cert = std::string(args[++i]);
    } else if (arg == "--max-tokens") {
      if (i + 1 >= args.size()) {
        WriteText(err, "llmp chat: --max-tokens requires a number\n");
        return kExitUsage;
      }
      const auto n = ParseU32(args[++i]);
      if (!n || *n == 0) {
        WriteText(err, "llmp chat: --max-tokens must be a positive integer\n");
        return kExitUsage;
      }
      opts.max_tokens = *n;
    } else if (arg == "--temperature") {
      if (i + 1 >= args.size()) {
        WriteText(err, "llmp chat: --temperature requires a number\n");
        return kExitUsage;
      }
      const auto t = ParseDouble(args[++i]);
      if (!t || *t < 0.0 || *t > 4.0) {
        WriteText(err, "llmp chat: --temperature must be between 0.0 and 4.0\n");
        return kExitUsage;
      }
      opts.temperature = *t;
    } else if (arg == "--no-stream") {
      opts.stream = false;
    } else if (arg == "--json") {
      opts.as_json = true;
    } else if (arg.starts_with('-')) {
      WriteText(err, std::format("llmp chat: unknown option '{}'\n", arg));
      return kExitUsage;
    } else if (opts.model.empty()) {
      opts.model = std::string(arg);
    } else {
      WriteText(err, std::format("llmp chat: unexpected argument '{}'\n", arg));
      return kExitUsage;
    }
  }

  if (!ValidateEndpointUrl(opts.endpoint)) {
    WriteText(err, std::format("llmp chat: invalid endpoint URL '{}'\n", opts.endpoint));
    return kExitUsage;
  }

  if (opts.model.empty()) {
    opts.model = ResolveDefaultModelFromConfig();
  }
  if (opts.model.empty()) {
    auto picked = AutoPickModel(opts);
    if (!picked) {
      WriteText(err, std::format("llmp chat: {}\n", picked.error()));
      return kExitFailure;
    }
    opts.model = std::move(*picked);
  }

  std::vector<ChatMessage> history;
  if (opts.system_prompt && !opts.system_prompt->empty()) {
    history.push_back({.role = "system", .content = *opts.system_prompt});
  }

  if (opts.prompt) {
    history.push_back({.role = "user", .content = *opts.prompt});
    auto res = ExecuteChatTurn(opts, opts.model, history, {}, /*is_final=*/true, out, !opts.as_json);
    if (!res) {
      WriteText(err, std::format("llmp chat: {}\n", res.error()));
      return kExitFailure;
    }
    if (opts.as_json) {
      return WriteText(out, FormatChatJson(opts.model, *res)) ? kExitOk : kExitFailure;
    }
    return kExitOk;
  }

  // Interactive multi-turn REPL.
  std::string continuation;
  WriteText(out, std::format("llmp chat (model: {}, endpoint: {})\n"
                             "Type /help for commands, /exit to quit.\n\n",
                             opts.model, opts.endpoint));

  std::string line;
  while (true) {
    WriteText(out, "you> ");
    if (!std::getline(std::cin, line)) {
      WriteText(out, "\n");
      break;
    }
    const std::string_view trimmed = TrimAscii(line);
    if (trimmed.empty()) continue;
    if (trimmed == "/exit" || trimmed == "/quit") break;
    if (trimmed == "/help") {
      WriteText(out, "  /exit, /quit    exit\n"
                     "  /reset          clear history and continuation handle\n"
                     "  /model <name>   switch model and reset continuation\n"
                     "  /help           show this help\n");
      continue;
    }
    if (trimmed == "/reset") {
      CloseContinuation(opts, continuation);
      history.clear();
      if (opts.system_prompt && !opts.system_prompt->empty()) {
        history.push_back({.role = "system", .content = *opts.system_prompt});
      }
      continuation.clear();
      WriteText(out, "[conversation reset]\n");
      continue;
    }
    if (trimmed == "/model" || trimmed.starts_with("/model ")) {
      const std::string_view next_model =
          trimmed.size() > 6 ? TrimAscii(trimmed.substr(6)) : std::string_view{};
      if (next_model.empty()) {
        WriteText(out, std::format("current model: {}\n", opts.model));
      } else {
        CloseContinuation(opts, continuation);
        opts.model = std::string(next_model);
        history.clear();
        if (opts.system_prompt && !opts.system_prompt->empty()) {
          history.push_back({.role = "system", .content = *opts.system_prompt});
        }
        continuation.clear();
        WriteText(out, std::format("[switched model to {}]\n", opts.model));
      }
      continue;
    }

    history.push_back({.role = "user", .content = std::string(trimmed)});
    WriteText(out, "ai> ");
    auto res =
        ExecuteChatTurn(opts, opts.model, history, continuation, /*is_final=*/false, out, true);
    if (!res) {
      history.pop_back();
      WriteText(err, std::format("\nllmp chat: {}\n", res.error()));
      continue;
    }
    if (!res->continuation.empty()) {
      continuation = res->continuation;
    }
    history.push_back({.role = "assistant", .content = res->content});
    WriteText(out, "\n");
  }

  CloseContinuation(opts, continuation);
  return kExitOk;
}

}  // namespace llmp::cli
