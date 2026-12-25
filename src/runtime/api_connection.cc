// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <expected>
#include <format>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

#include "base/build_info.h"
#include "base/json.h"
#include "base/report.h"
#include "base/sha256.h"
#include "base/surface_versions.h"
#include "base/work_pulse.h"
#include "platform/crash_policy.h"
#include "platform/event_loop.h"
#include "platform/memory_pressure.h"
#include "platform/sockets.h"
#include "runtime/api_openapi.h"
#include "runtime/api_server.h"
#include "runtime/api_server_internal.h"
#include "runtime/metrics.h"

namespace llmp::runtime::api {
using server_detail::kAcceptPause;
using server_detail::kContinue;
using server_detail::kDrain;
using server_detail::kFirstBodyBytes;
using server_detail::kJson;
using server_detail::kLinger;
using server_detail::kLingerBytes;
using server_detail::kListenerTag;
using server_detail::kMemoryRetry;
using server_detail::kParseRetryPoll;
using server_detail::kProcessing;
using server_detail::kReadChunk;
using server_detail::kStopTag;
using server_detail::kWakeTag;
using server_detail::PeerIsLoopback;
using server_detail::Refusal;
using server_detail::Release;
using server_detail::RequestId;
using server_detail::Unresponsive;

namespace {

std::string_view TrimOws(std::string_view sv) {
  while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t')) sv.remove_prefix(1);
  while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t')) sv.remove_suffix(1);
  return sv;
}

bool ConstantTimeDigestEqual(const base::Sha256Digest& a, const base::Sha256Digest& b) {
  std::uint8_t diff = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    diff |= static_cast<std::uint8_t>(a[i] ^ b[i]);
  }
  return diff == 0;
}

bool ConstantTimeKeyValid(std::string_view candidate, std::span<const std::string> api_keys) {
  if (candidate.empty()) return false;
  const base::Sha256Digest cand_digest = base::Sha256().Update(candidate).Finish();
  bool matched = false;
  for (const std::string& key : api_keys) {
    const base::Sha256Digest key_digest = base::Sha256().Update(key).Finish();
    if (ConstantTimeDigestEqual(cand_digest, key_digest)) {
      matched = true;
    }
  }
  return matched;
}

std::optional<std::string_view> Protocol(const http::Request& request, std::string_view prefix,
                                         bool exact = false) {
  for (const auto& h : request.headers) {
    if (h.name != "sec-websocket-protocol") continue;
    std::string_view list = h.value;
    while (!list.empty()) {
      const auto comma = list.find(',');
      const auto token = TrimOws(list.substr(0, comma));
      if (exact ? token == prefix : token.starts_with(prefix)) return token.substr(prefix.size());
      if (comma == list.npos) break;
      list.remove_prefix(comma + 1);
    }
  }
  return {};
}
std::optional<std::string_view> ExtractBearerToken(const http::Request& request) {
  const std::string* auth = request.Find("authorization");
  if (auth == nullptr && request.path == "/v1/realtime" && request.method == "GET")
    return Protocol(request, "openai-insecure-api-key.");
  if (auth == nullptr) return std::nullopt;
  std::string_view sv = TrimOws(*auth);
  if (sv.size() <= 7) return std::string_view{};
  if (!std::ranges::equal(sv.substr(0, 7), std::string_view("bearer "), [](char a, char b) {
        return std::tolower(static_cast<unsigned char>(a)) == b;
      })) {
    return std::string_view{};
  }
  return TrimOws(sv.substr(7));
}

std::optional<std::string_view> ExtractXApiKey(const http::Request& request) {
  const std::string* key = request.Find("x-api-key");
  if (key == nullptr) return std::nullopt;
  return TrimOws(*key);
}

std::size_t CountHeader(const http::Request& request, std::string_view lowercase) {
  std::size_t count = 0;
  for (const http::Header& h : request.headers) {
    if (h.name == lowercase) ++count;
  }
  return count;
}

// The caller's principal scope (D-019, D-042): the keyed hash of the API key
// it presented (bearer, then x-api-key, then x-goog-api-key), empty with none.
std::string PrincipalScope(const http::Request& request) {
  std::string_view api_key = ExtractBearerToken(request).value_or(std::string_view());
  if (api_key.empty()) api_key = ExtractXApiKey(request).value_or(std::string_view());
  if (const std::string* key = request.Find("x-goog-api-key"); api_key.empty() && key != nullptr) {
    api_key = TrimOws(*key);
  }
  return api_key.empty() ? std::string() : PrincipalScopeForApiKey(api_key);
}

std::optional<std::string_view> QueryParam(std::string_view target, std::string_view key) {
  const std::size_t q = target.find('?');
  if (q == std::string_view::npos) return std::nullopt;
  std::string_view query = target.substr(q + 1);
  while (!query.empty()) {
    const std::size_t amp = query.find('&');
    const std::string_view pair = amp == std::string_view::npos ? query : query.substr(0, amp);
    const std::size_t eq = pair.find('=');
    if (eq != std::string_view::npos && pair.substr(0, eq) == key) {
      return pair.substr(eq + 1);
    }
    if (amp == std::string_view::npos) break;
    query.remove_prefix(amp + 1);
  }
  return std::nullopt;
}

bool IsValidAnthropicVersion(std::string_view v) {
  // Standard Anthropic date version: YYYY-MM-DD (e.g. 2023-06-01).
  if (v.size() != 10) return false;
  for (std::size_t i = 0; i < 10; ++i) {
    if (i == 4 || i == 7) {
      if (v[i] != '-') return false;
    } else if (v[i] < '0' || v[i] > '9') {
      return false;
    }
  }
  const int month = (v[5] - '0') * 10 + (v[6] - '0');
  const int day = (v[8] - '0') * 10 + (v[9] - '0');
  return month >= 1 && month <= 12 && day >= 1 && day <= 31;
}

inline constexpr std::size_t kMaxAnthropicBetaBytes = 1024;
inline constexpr std::size_t kMaxAnthropicBetaTokens = 32;

std::expected<std::vector<std::string>, Error> ParseAnthropicBetaHeaders(
    const http::Request& request) {
  std::vector<std::string> betas;
  std::size_t total_bytes = 0;
  for (const http::Header& h : request.headers) {
    if (h.name != "anthropic-beta") continue;
    total_bytes += h.value.size();
    if (total_bytes > kMaxAnthropicBetaBytes) {
      return std::unexpected(
          Refusal(400, "anthropic-beta header exceeds maximum length", "invalid_header"));
    }
    std::string_view rest = h.value;
    for (;;) {
      const std::size_t comma = rest.find(',');
      const std::string_view tok =
          TrimOws(comma == std::string_view::npos ? rest : rest.substr(0, comma));
      if (tok.empty()) {
        return std::unexpected(
            Refusal(400, "anthropic-beta header contains an empty beta value", "invalid_header"));
      }
      if (betas.size() >= kMaxAnthropicBetaTokens) {
        return std::unexpected(
            Refusal(400, "anthropic-beta header exceeds maximum token count", "invalid_header"));
      }
      betas.emplace_back(tok);
      if (comma == std::string_view::npos) break;
      rest.remove_prefix(comma + 1);
    }
  }
  return betas;
}

std::string LowercaseMediaType(const std::string* type) {
  std::string media;
  if (type != nullptr) {
    for (const char ch : std::string_view(*type).substr(0, type->find(';'))) {
      if (ch != ' ' && ch != '\t') {
        media += ch >= 'A' && ch <= 'Z' ? static_cast<char>(ch - 'A' + 'a') : ch;
      }
    }
  }
  return media;
}

// POST /llmp/v1/continuations/close (D-148): its body is
// `{"handle":"<lineage handle>"}`, a few dozen bytes.
constexpr std::string_view kClosePath = "/llmp/v1/continuations/close";
constexpr std::size_t kMaxCloseBody = 4096;

// Llmpalooza's request-control headers, each absent or sent once with a
// valid value, anything else a 400 `invalid_header` before any work:
// `llmp-retain` (D-148), and `llmp-request-class`, `llmp-max-queue-wait`
// and `llmp-progress` (D-042; docs/runtime-serving.md "Request control").
struct ControlHeaders {
  std::optional<RetainMode> retain;
  std::optional<bool> background;  // llmp-request-class
  std::optional<std::chrono::seconds> max_queue_wait;
  bool progress = false;
};

// Thirty days: the bound of every [client] seconds key (kMaxClientSeconds),
// spelled out in the header's refusal below.
constexpr std::uint32_t kMaxQueueWaitSeconds = 2'592'000;

std::expected<ControlHeaders, Error> ControlHeadersOf(const http::Request& request) {
  ControlHeaders control;
  const auto bad = [](std::string_view name, std::string_view expect) {
    return std::unexpected(
        Refusal(400, std::format("the {} header must be sent once, as {}", name, expect),
                "invalid_header"));
  };
  // The header's one value; null when absent; an error when repeated.
  const auto once = [&](std::string_view name,
                        std::string_view expect) -> std::expected<const std::string*, Error> {
    const std::string* value = request.Find(name);
    if (value == nullptr || CountHeader(request, name) == 1) return value;
    return bad(name, expect);
  };
  constexpr std::string_view kRetain = R"("final" or "none")";
  auto retain = once("llmp-retain", kRetain);
  if (!retain) return std::unexpected(std::move(retain.error()));
  if (*retain != nullptr) {
    const std::string_view v = TrimOws(**retain);
    if (v == "final") {
      control.retain = RetainMode::kFinal;
    } else if (v == "none") {
      control.retain = RetainMode::kNoRetain;
    } else {
      return bad("llmp-retain", kRetain);
    }
  }
  constexpr std::string_view kClass = R"("interactive" or "background")";
  auto cls = once("llmp-request-class", kClass);
  if (!cls) return std::unexpected(std::move(cls.error()));
  if (*cls != nullptr) {
    const std::string_view v = TrimOws(**cls);
    if (v != "interactive" && v != "background") return bad("llmp-request-class", kClass);
    control.background = v == "background";
  }
  constexpr std::string_view wait_expect = "whole seconds from 1 to 2592000";
  auto wait = once("llmp-max-queue-wait", wait_expect);
  if (!wait) return std::unexpected(std::move(wait.error()));
  if (*wait != nullptr) {
    const std::string_view v = TrimOws(**wait);
    std::uint32_t seconds = 0;
    const auto [end, ec] = std::from_chars(v.data(), v.data() + v.size(), seconds);
    if (v.empty() || ec != std::errc{} || end != v.data() + v.size() || seconds < 1 ||
        seconds > kMaxQueueWaitSeconds) {
      return bad("llmp-max-queue-wait", wait_expect);
    }
    control.max_queue_wait = std::chrono::seconds(seconds);
  }
  constexpr std::string_view kProgress = R"("true" or "false")";
  auto progress = once("llmp-progress", kProgress);
  if (!progress) return std::unexpected(std::move(progress.error()));
  if (*progress != nullptr) {
    const std::string_view v = TrimOws(**progress);
    if (v != "true" && v != "false") return bad("llmp-progress", kProgress);
    control.progress = v == "true";
  }
  return control;
}

std::string LowerAscii(std::string_view sv) {
  std::string out(sv);
  for (char& c : out) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return out;
}

std::string UrlDecodeBasic(std::string_view in) {
  const auto hex_val = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  };
  std::string out;
  out.reserve(in.size());
  for (std::size_t i = 0; i < in.size(); ++i) {
    if (in[i] == '%' && i + 2 < in.size()) {
      const int hi = hex_val(in[i + 1]);
      const int lo = hex_val(in[i + 2]);
      if (hi >= 0 && lo >= 0) {
        out.push_back(static_cast<char>((hi << 4) | lo));
        i += 2;
        continue;
      }
    }
    out.push_back(in[i]);
  }
  return out;
}

bool ContainsFold(std::string_view haystack, std::string_view needle) {
  if (needle.empty() || haystack.size() < needle.size()) return false;
  return !std::ranges::search(haystack, needle, [](char a, char b) {
            return std::tolower(static_cast<unsigned char>(a)) ==
                   std::tolower(static_cast<unsigned char>(b));
          }).empty();
}

bool IsClaudeCodeClient(const http::Request& request) {
  if (const std::string* ua = request.Find("user-agent")) {
    if (ContainsFold(*ua, "claude-cli/")) return true;
  }
  if (const std::string* app = request.Find("x-app")) {
    if (LowerAscii(TrimOws(*app)) == "cli") return true;
  }
  if (request.Find("x-claude-code-session-id") != nullptr &&
      request.Find("anthropic-version") != nullptr) {
    return true;
  }
  return false;
}

bool WantsChatOnlyModels(const http::Request& request) {
  for (const std::string_view header : {"user-agent", "x-title", "referer", "http-referer"}) {
    if (const std::string* val = request.Find(header)) {
      if (ContainsFold(*val, "opencode")) return true;
    }
  }
  if (const std::string* filt = request.Find("x-llmp-models-filter")) {
    if (LowerAscii(TrimOws(*filt)) == "chat") return true;
  }
  if (const auto q = QueryParam(request.target, "filter")) {
    if (LowerAscii(*q) == "chat") return true;
  }
  return false;
}

bool IsValidJobIdFrontDoor(std::string_view id) {
  if (id.empty() || id.size() > 64) return false;
  return std::ranges::all_of(id, [](char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' ||
           c == '_';
  });
}

bool IsValidArtifactIdFrontDoor(std::string_view id) {
  if (id.size() != 64) return false;
  return std::ranges::all_of(
      id, [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
}

struct LoopbackUpstream {
  std::string host;
  std::uint16_t port = 0;
  bool ipv6 = false;
};

std::optional<LoopbackUpstream> ParseLoopbackUpstream(std::string_view url) {
  if (!url.starts_with("http://")) return std::nullopt;
  std::string_view rest = url.substr(7);
  if (const std::size_t slash = rest.find('/'); slash != std::string_view::npos) {
    rest = rest.substr(0, slash);
  }
  if (rest.empty()) return std::nullopt;
  LoopbackUpstream out;
  std::string_view port_str;
  if (rest.starts_with('[')) {
    const std::size_t rb = rest.find(']');
    if (rb == std::string_view::npos) return std::nullopt;
    out.host = std::string(rest.substr(1, rb - 1));
    out.ipv6 = true;
    if (rb + 1 >= rest.size() || rest[rb + 1] != ':') return std::nullopt;
    port_str = rest.substr(rb + 2);
  } else {
    const std::size_t colon = rest.rfind(':');
    if (colon == std::string_view::npos) return std::nullopt;
    out.host = std::string(rest.substr(0, colon));
    port_str = rest.substr(colon + 1);
  }
  const std::string low = LowerAscii(out.host);
  if (low != "127.0.0.1" && low != "localhost" && low != "::1") {
    return std::nullopt;  // strictly loopback to prevent SSRF
  }
  if (low == "localhost") {
    out.host = "127.0.0.1";
    out.ipv6 = false;
  }
  std::uint32_t port = 0;
  const auto [ptr, ec] = std::from_chars(port_str.data(), port_str.data() + port_str.size(), port);
  if (port_str.empty() || ec != std::errc{} || ptr != port_str.data() + port_str.size() ||
      port == 0 || port > 65535) {
    return std::nullopt;
  }
  out.port = static_cast<std::uint16_t>(port);
  return out;
}

bool IsSafeMcpForwardHeader(std::string_view lower_name) {
  return lower_name == "content-type" || lower_name == "accept" || lower_name == "authorization" ||
         lower_name == "x-api-key" || lower_name == "mcp-session-id" ||
         lower_name == "last-event-id" || lower_name == "mcp-protocol-version";
}

const char* AuthScopeHeaderValue(AuthScope scope) {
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

bool HasParentTraversal(std::string_view target) {
  const std::size_t cut = target.find_first_of("?#");
  const std::string_view path = cut == std::string_view::npos ? target : target.substr(0, cut);
  if (path.find('\\') != std::string_view::npos) return true;
  const auto hex_val = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  };
  const auto decode_dots = [&](std::string_view seg) -> std::string {
    std::string out;
    out.reserve(seg.size());
    for (std::size_t i = 0; i < seg.size(); ++i) {
      if (seg[i] == '%' && i + 2 < seg.size()) {
        const int hi = hex_val(seg[i + 1]);
        const int lo = hex_val(seg[i + 2]);
        if (hi >= 0 && lo >= 0) {
          out.push_back(static_cast<char>((hi << 4) | lo));
          i += 2;
          continue;
        }
      }
      out.push_back(seg[i]);
    }
    return out;
  };
  std::size_t pos = 0;
  while (pos <= path.size()) {
    const std::size_t slash = path.find('/', pos);
    const std::string_view seg =
        slash == std::string_view::npos ? path.substr(pos) : path.substr(pos, slash - pos);
    if (seg == ".." || decode_dots(seg) == "..") return true;
    if (slash == std::string_view::npos) break;
    pos = slash + 1;
  }
  return false;
}

bool HasHeaderToken(std::string_view value, std::string_view token_lower) {
  std::size_t pos = 0;
  while (pos <= value.size()) {
    const std::size_t comma = value.find(',', pos);
    const std::string_view part = TrimOws(
        comma == std::string_view::npos ? value.substr(pos) : value.substr(pos, comma - pos));
    if (LowerAscii(part) == token_lower) return true;
    if (comma == std::string_view::npos) break;
    pos = comma + 1;
  }
  return false;
}

std::optional<std::uint64_t> ParseContentLengthValue(std::string_view value) {
  const std::string_view trimmed = TrimOws(value);
  if (trimmed.empty()) return std::nullopt;
  std::uint64_t out = 0;
  const auto [ptr, ec] = std::from_chars(trimmed.data(), trimmed.data() + trimmed.size(), out);
  if (ec != std::errc{} || ptr != trimmed.data() + trimmed.size()) return std::nullopt;
  return out;
}

std::string ResolveConfiguredModelAlias(std::string_view name,
                                        const std::map<std::string, std::string>& aliases) {
  std::string current(name);
  std::size_t hops = 0;
  while (hops <= aliases.size()) {
    const auto it = aliases.find(current);
    if (it == aliases.end() || it->second == current) break;
    current = it->second;
    ++hops;
  }
  return current;
}

bool ModelCompatibleWithRoute(const ModelInfo& m, Route route, bool translate = false,
                              bool single_vector = false) {
  switch (route) {
    case Route::kRealtime:
    case Route::kChat:
    case Route::kChatImage:
    case Route::kCompletion:
    case Route::kMessages:
    case Route::kCountTokens:
    case Route::kInspect:
    case Route::kResponses:
    case Route::kGeminiGenerate:
    case Route::kGeminiGenerateImage:
    case Route::kGeminiStreamGenerate:
    case Route::kGeminiCountTokens:
      return m.chat;
    case Route::kFimCompletions:
    case Route::kInfill:
      return m.chat && m.fim;
    case Route::kSystemOne:
      return m.decision;
    case Route::kEmbeddings:
      return m.embedding && (!single_vector || !m.token_embeddings);
    case Route::kRerank:
      return m.rerank;
    case Route::kModeration:
      return m.moderation;
    case Route::kImageGeneration:
    case Route::kImageEdit:
    case Route::kSdTxt2Img:
    case Route::kSdImg2Img:
      return m.image;
    case Route::kAudioSpeech:
      return m.speech;
    case Route::kAudioTranscription:
      return m.transcription && (!translate || m.translation);
    case Route::kVideoJob:
      return m.video;
  }
  return false;
}

std::string_view DefaultModelForRoute(std::span<const ModelInfo> models, Route route,
                                      bool translate = false, bool single_vector = false) {
  switch (route) {
    case Route::kRealtime:
    case Route::kChat:
    case Route::kChatImage:
    case Route::kCompletion:
    case Route::kMessages:
    case Route::kCountTokens:
    case Route::kInspect:
    case Route::kResponses:
    case Route::kGeminiGenerate:
    case Route::kGeminiGenerateImage:
    case Route::kGeminiStreamGenerate:
    case Route::kGeminiCountTokens:
      for (const ModelInfo& m : models) {
        if (IsChatOnlyModel(m)) return m.name;
      }
      for (const ModelInfo& m : models) {
        if (m.chat) return m.name;
      }
      return {};
    case Route::kFimCompletions:
    case Route::kInfill:
      for (const ModelInfo& m : models) {
        if (m.chat && m.fim) return m.name;
      }
      return {};
    case Route::kSystemOne:
      for (const ModelInfo& m : models) {
        if (m.decision) return m.name;
      }
      return {};
    case Route::kRerank:
    case Route::kModeration: {
      std::string_view only;
      for (const auto& m : models) {
        if (!ModelCompatibleWithRoute(m, route)) continue;
        if (!only.empty()) return {};
        only = m.name;
      }
      return only;
    }
    case Route::kEmbeddings:
      for (const ModelInfo& m : models) {
        if (ModelCompatibleWithRoute(m, route, translate, single_vector)) return m.name;
      }
      return {};
    case Route::kImageGeneration:
    case Route::kImageEdit:
    case Route::kSdTxt2Img:
    case Route::kSdImg2Img:
      for (const ModelInfo& m : models) {
        if (m.image) return m.name;
      }
      return {};
    case Route::kAudioSpeech:
      for (const ModelInfo& m : models) {
        if (m.speech) return m.name;
      }
      return {};
    case Route::kAudioTranscription:
      for (const ModelInfo& m : models) {
        if (ModelCompatibleWithRoute(m, route, translate)) return m.name;
      }
      return {};
    case Route::kVideoJob:
      for (const ModelInfo& m : models) {
        if (m.video) return m.name;
      }
      return {};
  }
  return {};
}

std::string EffectiveDefaultModel(std::span<const ModelInfo> models,
                                  std::string_view configured_default,
                                  const std::map<std::string, std::string>& aliases) {
  if (!configured_default.empty()) {
    return ResolveConfiguredModelAlias(configured_default, aliases);
  }
  const std::string_view first_chat = DefaultModelForRoute(models, Route::kChat);
  if (!first_chat.empty()) return std::string(first_chat);
  return models.empty() ? std::string() : models.front().name;
}

ModelInfo EnrichModelView(const ModelInfo& src, std::string_view effective_default,
                          const std::map<std::string, std::string>& aliases) {
  ModelInfo view = src;
  view.is_default = !effective_default.empty() && src.name == effective_default;
  if (view.source_repo.empty()) {
    if (!view.hugging_face_id.empty()) {
      view.source_repo = view.hugging_face_id;
    } else if (const std::string_view repo = LookupCatalogRepoForModel(view.name); !repo.empty()) {
      view.source_repo = std::string(repo);
    }
  }
  if (view.huggingface_url.empty() && !view.source_repo.empty()) {
    view.huggingface_url = HuggingFaceUrlForRepo(view.source_repo);
  }
  if (view.format.empty() || view.format == "llmp") {
    if (const std::string_view fmt = LookupCatalogFormatForModel(view.name); !fmt.empty()) {
      view.format = std::string(fmt);
    }
  }
  for (const auto& [alias, target] : aliases) {
    (void)target;
    if (ResolveConfiguredModelAlias(alias, aliases) == src.name &&
        std::ranges::find(view.aliases, alias) == view.aliases.end()) {
      view.aliases.push_back(alias);
    }
  }
  return view;
}

std::vector<ModelInfo> EnrichModelList(std::span<const ModelInfo> models,
                                       std::string_view effective_default,
                                       const std::map<std::string, std::string>& aliases) {
  std::vector<ModelInfo> out;
  out.reserve(models.size());
  for (const ModelInfo& m : models) {
    out.push_back(EnrichModelView(m, effective_default, aliases));
  }
  return out;
}

class ChunkedDecoder {
 public:
  bool Feed(std::string_view input, std::string& decoded_out, std::size_t max_total_bytes,
            bool enforce_cap) {
    if (state_ == State::kError) return false;
    if (state_ == State::kDone) return true;
    buf_.append(input);
    std::size_t consumed = 0;
    while (consumed < buf_.size()) {
      const std::string_view rem(buf_.data() + consumed, buf_.size() - consumed);
      if (state_ == State::kSizeLine) {
        const std::size_t crlf = rem.find("\r\n");
        if (crlf == std::string_view::npos) {
          if (rem.size() > 16384) {
            state_ = State::kError;
            return false;
          }
          break;
        }
        std::string_view line = rem.substr(0, crlf);
        if (const std::size_t semi = line.find(';'); semi != std::string_view::npos) {
          line = line.substr(0, semi);
        }
        line = TrimOws(line);
        if (line.empty()) {
          state_ = State::kError;
          return false;
        }
        std::uint64_t size = 0;
        const auto [ptr, ec] = std::from_chars(line.data(), line.data() + line.size(), size, 16);
        if (ec != std::errc{} || ptr != line.data() + line.size()) {
          state_ = State::kError;
          return false;
        }
        consumed += crlf + 2;
        if (size == 0) {
          state_ = State::kTrailers;
        } else {
          chunk_remaining_ = size;
          state_ = State::kData;
        }
      } else if (state_ == State::kData) {
        const std::size_t take =
            static_cast<std::size_t>(std::min<std::uint64_t>(chunk_remaining_, rem.size()));
        if (enforce_cap &&
            (total_decoded_ > max_total_bytes || take > max_total_bytes - total_decoded_)) {
          overflowed_ = true;
          state_ = State::kError;
          return false;
        }
        decoded_out.append(rem.data(), take);
        total_decoded_ += take;
        chunk_remaining_ -= take;
        consumed += take;
        if (chunk_remaining_ == 0) {
          state_ = State::kDataCrlf;
        }
      } else if (state_ == State::kDataCrlf) {
        if (rem.size() < 2) break;
        if (rem[0] != '\r' || rem[1] != '\n') {
          state_ = State::kError;
          return false;
        }
        consumed += 2;
        state_ = State::kSizeLine;
      } else if (state_ == State::kTrailers) {
        const std::size_t crlf = rem.find("\r\n");
        if (crlf == std::string_view::npos) {
          if (rem.size() > 65536) {
            state_ = State::kError;
            return false;
          }
          break;
        }
        consumed += crlf + 2;
        if (crlf == 0) {
          state_ = State::kDone;
          break;
        }
      }
    }
    if (consumed > 0) buf_.erase(0, consumed);
    return true;
  }

  bool done() const { return state_ == State::kDone; }
  bool error() const { return state_ == State::kError; }
  bool overflowed() const { return overflowed_; }

 private:
  enum class State : std::uint8_t { kSizeLine, kData, kDataCrlf, kTrailers, kDone, kError };
  State state_ = State::kSizeLine;
  std::string buf_;
  std::uint64_t chunk_remaining_ = 0;
  std::size_t total_decoded_ = 0;
  bool overflowed_ = false;
};

bool IsValidPemCertOnly(std::string_view pem) {
  return pem.find("-----BEGIN CERTIFICATE-----") != std::string_view::npos &&
         pem.find("PRIVATE KEY") == std::string_view::npos;
}

int ConnectLoopbackNonBlocking(const LoopbackUpstream& up, const std::stop_token& stop,
                               const std::function<bool()>& cancelled) {
  const int family = up.ipv6 ? AF_INET6 : AF_INET;
  const int fd = ::socket(family, SOCK_STREAM, 0);
  if (fd < 0) return -1;
  (void)::fcntl(fd, F_SETFD, FD_CLOEXEC);
  const int flags = ::fcntl(fd, F_GETFL, 0);
  if (flags >= 0) (void)::fcntl(fd, F_SETFL, flags | O_NONBLOCK);

  int rc = -1;
  if (up.ipv6) {
    sockaddr_in6 addr{};
    addr.sin6_family = AF_INET6;
    addr.sin6_port = htons(up.port);
    if (::inet_pton(AF_INET6, up.host.c_str(), &addr.sin6_addr) != 1) {
      ::close(fd);
      return -1;
    }
    rc = ::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr));
  } else {
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(up.port);
    if (::inet_pton(AF_INET, up.host.c_str(), &addr.sin_addr) != 1) {
      ::close(fd);
      return -1;
    }
    rc = ::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr));
  }
  if (rc == 0) return fd;
  if (errno != EINPROGRESS) {
    ::close(fd);
    return -1;
  }
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (std::chrono::steady_clock::now() < deadline) {
    if (stop.stop_requested() || cancelled()) {
      ::close(fd);
      return -1;
    }
    pollfd pfd{.fd = fd, .events = POLLOUT, .revents = 0};
    const int pr = ::poll(&pfd, 1, 50);
    if (pr > 0) {
      int err = 0;
      socklen_t len = sizeof(err);
      if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &len) == 0 && err == 0) {
        return fd;
      }
      ::close(fd);
      return -1;
    }
    if (pr < 0 && errno != EINTR) {
      ::close(fd);
      return -1;
    }
  }
  ::close(fd);
  return -1;
}

enum class SendOutcome : std::uint8_t { kOk, kTimeout, kError };

SendOutcome SendAllPoll(int fd, std::string_view data,
                        std::chrono::steady_clock::time_point deadline, const std::stop_token& stop,
                        const std::function<bool()>& cancelled) {
  std::size_t off = 0;
  while (off < data.size()) {
    if (stop.stop_requested() || cancelled()) return SendOutcome::kError;
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) return SendOutcome::kTimeout;
    const ssize_t n = platform::SendNoSignal(fd, data.data() + off, data.size() - off, false);
    if (n > 0) {
      off += static_cast<std::size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) continue;
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
      const auto left_ms =
          std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
      const int wait_ms = static_cast<int>(std::clamp<std::int64_t>(left_ms, 1, 50));
      pollfd pfd{.fd = fd, .events = POLLOUT, .revents = 0};
      const int pr = ::poll(&pfd, 1, wait_ms);
      if (pr < 0 && errno != EINTR) return SendOutcome::kError;
      continue;
    }
    return SendOutcome::kError;
  }
  return SendOutcome::kOk;
}

}  // namespace

std::string Server::ResolveRealtimeModel(std::string_view name) const {
  if (name == "default" && !options_.model_aliases.contains("default") &&
      std::ranges::find(models_, name, &ModelInfo::name) == models_.end())
    return EffectiveDefaultModel(models_, options_.default_model, options_.model_aliases);
  return ResolveConfiguredModelAlias(name, options_.model_aliases);
}

bool Server::AuthConfigured() const {
  return !options_.api_keys.empty() || !options_.admin_api_keys.empty() ||
         static_cast<bool>(options_.key_scope_resolver);
}

AuthScope Server::ResolveAuthScope(const http::Request& request, bool& invalid_presented) const {
  invalid_presented = false;
  if (CountHeader(request, "authorization") > 1 || CountHeader(request, "x-api-key") > 1) {
    invalid_presented = true;
    return AuthScope::kAnonymous;
  }
  const auto bearer = ExtractBearerToken(request);
  const auto x_key = ExtractXApiKey(request);
  if (!bearer && !x_key) {
    return AuthScope::kAnonymous;
  }
  if (bearer && x_key) {
    const base::Sha256Digest b_dig = base::Sha256().Update(*bearer).Finish();
    const base::Sha256Digest x_dig = base::Sha256().Update(*x_key).Finish();
    if (!ConstantTimeDigestEqual(b_dig, x_dig)) {
      invalid_presented = true;
      return AuthScope::kAnonymous;
    }
  }
  const std::string_view presented = bearer ? *bearer : *x_key;
  if (presented.empty()) {
    invalid_presented = true;
    return AuthScope::kAnonymous;
  }
  if (options_.key_scope_resolver) {
    if (const auto scope = options_.key_scope_resolver(presented)) {
      return *scope;
    }
    invalid_presented = true;
    return AuthScope::kAnonymous;
  }
  if (!options_.admin_api_keys.empty() &&
      ConstantTimeKeyValid(presented, options_.admin_api_keys)) {
    return AuthScope::kAdmin;
  }
  if (!options_.api_keys.empty() && ConstantTimeKeyValid(presented, options_.api_keys)) {
    return AuthScope::kInference;
  }
  if (AuthConfigured()) {
    invalid_presented = true;
  }
  return AuthScope::kAnonymous;
}

void Server::ApplyPendingDynamicOptions() {
  if (!dynamic_options_dirty_.exchange(false, std::memory_order_acq_rel)) {
    return;
  }
  std::optional<DynamicOptions> next;
  {
    const std::scoped_lock lock(dynamic_options_mutex_);
    next.swap(pending_dynamic_options_);
  }
  if (!next) return;
  options_.api_keys = std::move(next->api_keys);
  options_.admin_api_keys = std::move(next->admin_api_keys);
  options_.key_scope_resolver = std::move(next->key_scope_resolver);
  options_.hosts.ReplaceCorsOrigins(next->cors_allowed_origins);
  if (next->mcp_upstream_url) {
    options_.mcp_upstream_url = std::move(*next->mcp_upstream_url);
  }
  if (next->allowed_hosts) {
    options_.hosts.ReplaceAllowedHosts(*next->allowed_hosts);
  }
  if (next->default_model) {
    options_.default_model = std::move(*next->default_model);
  }
  if (next->model_aliases) {
    options_.model_aliases = std::move(*next->model_aliases);
  }
  if (next->default_model || next->model_aliases) {
    for (auto& entry : connections_) {
      if (!entry.second->dead) UpdateRealtimeModels(*entry.second, true);
    }
  }
  bool loopback_only = true;
  for (const config::ClientEndpoint& ep : options_.bind) {
    if (ep.address != "127.0.0.1" && ep.address != "::1") {
      loopback_only = false;
    }
  }
  options_.hosts.SetAllowWildcardOrigin(loopback_only && AuthConfigured());
}

std::string Server::BaseUrlForRequest(const Connection& c, const http::Request& request) const {
  if (!options_.public_base_url.empty()) {
    std::string base = options_.public_base_url;
    while (!base.empty() && base.back() == '/') base.pop_back();
    return base;
  }
  const std::string_view scheme = c.tls != nullptr ? "https" : "http";
  const std::string* host = request.Find("host");
  if (host != nullptr && !host->empty()) {
    return std::format("{}://{}", scheme, *host);
  }
  if (!options_.bind.empty()) {
    const auto& ep = options_.bind.front();
    return ep.ipv6 ? std::format("{}://[{}]:{}", scheme, ep.address, ep.port)
                   : std::format("{}://{}:{}", scheme, ep.address, ep.port);
  }
  return std::format("{}://127.0.0.1:8114", scheme);
}

void Server::SendControlReply(const std::shared_ptr<Channel>& channel,
                              const std::expected<std::string, Error>& reply, int ok_status,
                              std::vector<std::string> extra_headers) {
  {
    const std::scoped_lock lock(mutex_);
    if (!channel->gone && !channel->ended) {
      if (!reply) {
        channel->PutError(reply.error());
      } else {
        channel->PutHead(ok_status, kJson, reply->size(), std::move(extra_headers));
        channel->PutBody(*reply);
        channel->PutEnd();
      }
      if (!channel->dirty) {
        channel->dirty = true;
        dirty_.push_back(channel->connection);
      }
    }
  }
  WakeIo();
}

bool Server::SpawnControlWorker(Connection& c, std::shared_ptr<Channel> channel,
                                std::function<void(const std::stop_token&)> fn) {
  ReapControlWorkers(/*all=*/false);
  auto done = std::make_shared<std::atomic<bool>>(false);
  int refuse_status = 0;
  std::string refuse_msg;
  {
    const std::scoped_lock lock(control_workers_mutex_);
    if (control_callbacks_cleared_.load(std::memory_order_acquire)) {
      refuse_status = 503;
      refuse_msg = "the runtime is stopping";
    } else if (control_workers_.size() >= kMaxControlWorkers) {
      refuse_status = 503;
      refuse_msg = "too many concurrent control or MCP requests; retry";
    } else {
      control_workers_.push_back(
          ControlWorker{.thread = std::jthread([done, channel = std::move(channel),
                                                fn = std::move(fn)](const std::stop_token& stop) {
                          fn(stop);
                          done->store(true, std::memory_order_release);
                        }),
                        .done = done});
      return true;
    }
  }
  Refuse(c, Refusal(refuse_status, std::move(refuse_msg)));
  return false;
}

void Server::HandleMcpProxy(Connection& c, std::shared_ptr<Channel> channel,
                            http::Request request) {
  if (HasParentTraversal(request.target) || HasParentTraversal(request.path)) {
    Refuse(c, Refusal(400, "invalid MCP request path"));
    return;
  }
  const std::string upstream_url = options_.mcp_upstream_url;
  if (upstream_url.empty()) {
    Refuse(c, Refusal(503, "MCP backend is not configured", "mcp_unavailable"));
    return;
  }
  const auto upstream = ParseLoopbackUpstream(upstream_url);
  if (!upstream) {
    Refuse(c, Refusal(503, "MCP upstream URL is invalid or not loopback", "mcp_unavailable"));
    return;
  }
  bool invalid_auth = false;
  const AuthScope auth_scope = ResolveAuthScope(request, invalid_auth);
  const std::string_view scope_header =
      invalid_auth ? "anonymous" : AuthScopeHeaderValue(auth_scope);
  SpawnControlWorker(
      c, channel,
      [this, channel, up = *upstream, req = std::move(request),
       scope_str = std::string(scope_header)](const std::stop_token& stop) {
        const auto is_gone = [this, &channel] {
          const std::scoped_lock lock(mutex_);
          return channel->gone || stopping_;
        };
        const int fd = ConnectLoopbackNonBlocking(up, stop, is_gone);
        if (fd < 0) {
          SendControlReply(channel, std::unexpected(Refusal(503, "MCP backend is unavailable",
                                                            "mcp_unavailable")));
          return;
        }
        struct FdCloser {
          int fd;
          ~FdCloser() {
            if (fd >= 0) ::close(fd);
          }
        } closer{fd};

        std::string wire =
            std::format("{} {} HTTP/1.1\r\nHost: {}{}{}:{}\r\nConnection: close\r\n", req.method,
                        req.target, up.ipv6 ? "[" : "", up.host, up.ipv6 ? "]" : "", up.port);
        // Allowlist strips any client-supplied X-Llmp-Auth-Scope;
        // always inject the verified scope below.
        for (const http::Header& h : req.headers) {
          if (IsSafeMcpForwardHeader(h.name)) {
            wire += std::format("{}: {}\r\n", h.name, h.value);
          }
        }
        wire += std::format("X-Llmp-Auth-Scope: {}\r\n", scope_str);
        if (req.method == "POST" || !req.body.empty()) {
          wire += std::format("Content-Length: {}\r\n", req.body.size());
        }
        wire += "\r\n";
        wire += req.body;
        const auto write_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        const SendOutcome wrote = SendAllPoll(fd, wire, write_deadline, stop, is_gone);
        if (wrote == SendOutcome::kTimeout) {
          SendControlReply(
              channel, std::unexpected(Refusal(504, "MCP backend write timed out", "mcp_timeout")));
          return;
        }
        if (wrote != SendOutcome::kOk) {
          SendControlReply(channel, std::unexpected(Refusal(503, "MCP backend write failed",
                                                            "mcp_unavailable")));
          return;
        }

        std::string buf;
        buf.reserve(4096);
        std::array<char, 8192> chunk{};
        std::size_t head_end = std::string::npos;
        const auto header_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(300);
        bool header_timed_out = false;
        while (head_end == std::string::npos) {
          if (stop.stop_requested() || is_gone()) return;
          const auto now = std::chrono::steady_clock::now();
          if (now >= header_deadline) {
            header_timed_out = true;
            break;
          }
          const auto left_ms =
              std::chrono::duration_cast<std::chrono::milliseconds>(header_deadline - now).count();
          pollfd pfd{.fd = fd, .events = POLLIN, .revents = 0};
          const int pr =
              ::poll(&pfd, 1, static_cast<int>(std::clamp<std::int64_t>(left_ms, 1, 50)));
          if (pr == 0) continue;
          if (pr < 0) {
            if (errno == EINTR) continue;
            break;
          }
          const ssize_t n = ::recv(fd, chunk.data(), chunk.size(), 0);
          if (n > 0) {
            buf.append(chunk.data(), static_cast<std::size_t>(n));
            head_end = buf.find("\r\n\r\n");
            if (head_end == std::string::npos && buf.size() > kMaxHeaderBytes) {
              SendControlReply(
                  channel, std::unexpected(
                               Refusal(502, "MCP response headers too large", "mcp_bad_gateway")));
              return;
            }
          } else if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) {
            continue;
          } else {
            break;
          }
        }
        if (header_timed_out) {
          SendControlReply(channel, std::unexpected(Refusal(504, "MCP response header timed out",
                                                            "mcp_timeout")));
          return;
        }
        if (head_end == std::string::npos) {
          SendControlReply(
              channel, std::unexpected(
                           Refusal(503, "MCP backend closed before headers", "mcp_unavailable")));
          return;
        }

        const std::string_view head(buf.data(), head_end);
        const std::size_t first_crlf = head.find("\r\n");
        const std::string_view status_line =
            first_crlf == std::string_view::npos ? head : head.substr(0, first_crlf);
        int status_code = 502;
        if (const std::size_t sp = status_line.find(' ');
            sp != std::string_view::npos && sp + 4 <= status_line.size()) {
          const std::string_view code_sv = status_line.substr(sp + 1, 3);
          int parsed_code = 0;
          const auto [ptr, ec] =
              std::from_chars(code_sv.data(), code_sv.data() + code_sv.size(), parsed_code);
          if (ec == std::errc{} && ptr == code_sv.data() + code_sv.size() && parsed_code >= 200 &&
              parsed_code <= 599) {
            status_code = parsed_code;
          }
        }
        std::string content_type = "application/json";
        std::vector<std::string> extra;
        bool is_chunked = false;
        std::optional<std::uint64_t> content_length;
        bool bad_framing = false;
        std::size_t pos = first_crlf == std::string_view::npos ? head.size() : first_crlf + 2;
        while (pos < head.size()) {
          const std::size_t next = head.find("\r\n", pos);
          const std::string_view line =
              next == std::string_view::npos ? head.substr(pos) : head.substr(pos, next - pos);
          if (const std::size_t colon = line.find(':'); colon != std::string_view::npos) {
            const std::string hname = LowerAscii(TrimOws(line.substr(0, colon)));
            const std::string_view hval = TrimOws(line.substr(colon + 1));
            if (hname == "content-type") {
              content_type = std::string(hval);
            } else if (hname == "mcp-session-id" || hname == "cache-control") {
              extra.push_back(std::format("{}: {}", hname, hval));
            } else if (hname == "transfer-encoding") {
              if (HasHeaderToken(hval, "chunked")) {
                is_chunked = true;
              } else {
                bad_framing = true;
              }
            } else if (hname == "content-length") {
              const auto parsed_len = ParseContentLengthValue(hval);
              if (!parsed_len || (content_length.has_value() && *content_length != *parsed_len)) {
                bad_framing = true;
              } else {
                content_length = *parsed_len;
              }
            }
          }
          if (next == std::string_view::npos) break;
          pos = next + 2;
        }
        if (bad_framing || (is_chunked && content_length.has_value())) {
          SendControlReply(channel, std::unexpected(Refusal(502, "MCP response had invalid framing",
                                                            "mcp_bad_gateway")));
          return;
        }

        const std::string initial_body = buf.substr(head_end + 4);
        const bool is_sse = ContainsFold(content_type, "text/event-stream");
        if (is_sse) {
          ChunkedDecoder decoder;
          std::string first_chunk;
          std::uint64_t forwarded = 0;
          if (is_chunked) {
            if (!decoder.Feed(initial_body, first_chunk, 0, false)) {
              SendControlReply(channel,
                               std::unexpected(Refusal(502, "MCP chunked SSE response invalid",
                                                       "mcp_bad_gateway")));
              return;
            }
          } else if (content_length.has_value()) {
            const std::size_t take = static_cast<std::size_t>(
                std::min<std::uint64_t>(*content_length, initial_body.size()));
            first_chunk.assign(initial_body.data(), take);
            forwarded += take;
          } else {
            first_chunk = initial_body;
          }
          {
            const std::scoped_lock lock(mutex_);
            if (channel->gone || channel->ended) return;
            channel->stream = true;
            channel->PutHead(status_code, content_type, std::nullopt, std::move(extra));
            if (!first_chunk.empty()) {
              channel->PutBody(first_chunk);
            }
            if (!channel->dirty) {
              channel->dirty = true;
              dirty_.push_back(channel->connection);
            }
          }
          WakeIo();
          auto idle_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(300);
          while (!stop.stop_requested() && !is_gone()) {
            if (is_chunked && (decoder.done() || decoder.error())) break;
            if (content_length.has_value() && forwarded >= *content_length) break;
            const auto now = std::chrono::steady_clock::now();
            if (now >= idle_deadline) break;
            const auto left_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(idle_deadline - now).count();
            pollfd pfd{.fd = fd, .events = POLLIN, .revents = 0};
            const int pr =
                ::poll(&pfd, 1, static_cast<int>(std::clamp<std::int64_t>(left_ms, 1, 50)));
            if (pr == 0) continue;
            if (pr < 0) {
              if (errno == EINTR) continue;
              break;
            }
            const ssize_t n = ::recv(fd, chunk.data(), chunk.size(), 0);
            if (n > 0) {
              idle_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(300);
              std::string_view raw(chunk.data(), static_cast<std::size_t>(n));
              std::string decoded;
              std::string_view out_view;
              if (is_chunked) {
                if (!decoder.Feed(raw, decoded, 0, false)) break;
                out_view = decoded;
              } else if (content_length.has_value()) {
                const std::uint64_t rem = *content_length - forwarded;
                const std::size_t take =
                    static_cast<std::size_t>(std::min<std::uint64_t>(rem, raw.size()));
                out_view = raw.substr(0, take);
                forwarded += take;
              } else {
                out_view = raw;
              }
              if (!out_view.empty()) {
                const std::scoped_lock lock(mutex_);
                if (channel->gone || channel->ended) return;
                channel->PutBody(out_view);
                if (!channel->dirty) {
                  channel->dirty = true;
                  dirty_.push_back(channel->connection);
                }
                WakeIo();
              }
            } else if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) {
              continue;
            } else {
              break;
            }
          }
          {
            const std::scoped_lock lock(mutex_);
            if (!channel->gone && !channel->ended) {
              channel->PutEnd();
              if (!channel->dirty) {
                channel->dirty = true;
                dirty_.push_back(channel->connection);
              }
            }
          }
          WakeIo();
          return;
        }

        constexpr std::size_t kMaxMcpBody = std::size_t{16} << 20U;
        if (content_length.has_value() && *content_length > kMaxMcpBody) {
          SendControlReply(
              channel, std::unexpected(Refusal(502, "MCP response too large", "mcp_bad_gateway")));
          return;
        }
        std::string body;
        ChunkedDecoder decoder;
        if (is_chunked) {
          if (!decoder.Feed(initial_body, body, kMaxMcpBody, true)) {
            SendControlReply(channel, std::unexpected(Refusal(502,
                                                              decoder.overflowed()
                                                                  ? "MCP response too large"
                                                                  : "MCP chunked response invalid",
                                                              "mcp_bad_gateway")));
            return;
          }
        } else if (content_length.has_value()) {
          const std::size_t take = static_cast<std::size_t>(
              std::min<std::uint64_t>(*content_length, initial_body.size()));
          body.assign(initial_body.data(), take);
        } else {
          if (initial_body.size() > kMaxMcpBody) {
            SendControlReply(channel, std::unexpected(Refusal(502, "MCP response too large",
                                                              "mcp_bad_gateway")));
            return;
          }
          body = initial_body;
        }

        const auto body_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        bool body_timed_out = false;
        while (!stop.stop_requested() && !is_gone()) {
          if (is_chunked && decoder.done()) break;
          if (content_length.has_value() && body.size() >= *content_length) break;
          const auto now = std::chrono::steady_clock::now();
          if (now >= body_deadline) {
            body_timed_out = true;
            break;
          }
          const auto left_ms =
              std::chrono::duration_cast<std::chrono::milliseconds>(body_deadline - now).count();
          pollfd pfd{.fd = fd, .events = POLLIN, .revents = 0};
          const int pr =
              ::poll(&pfd, 1, static_cast<int>(std::clamp<std::int64_t>(left_ms, 1, 50)));
          if (pr == 0) continue;
          if (pr < 0) {
            if (errno == EINTR) continue;
            break;
          }
          const ssize_t n = ::recv(fd, chunk.data(), chunk.size(), 0);
          if (n > 0) {
            const std::string_view raw(chunk.data(), static_cast<std::size_t>(n));
            if (is_chunked) {
              if (!decoder.Feed(raw, body, kMaxMcpBody, true)) {
                SendControlReply(channel, std::unexpected(Refusal(
                                              502,
                                              decoder.overflowed() ? "MCP response too large"
                                                                   : "MCP chunked response invalid",
                                              "mcp_bad_gateway")));
                return;
              }
            } else if (content_length.has_value()) {
              const std::size_t rem = static_cast<std::size_t>(*content_length) - body.size();
              body.append(raw.data(), std::min(rem, raw.size()));
            } else {
              if (body.size() + raw.size() > kMaxMcpBody) {
                SendControlReply(channel, std::unexpected(Refusal(502, "MCP response too large",
                                                                  "mcp_bad_gateway")));
                return;
              }
              body.append(raw);
            }
          } else if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) {
            continue;
          } else {
            break;
          }
        }
        if (stop.stop_requested() || is_gone()) return;
        if (body_timed_out) {
          SendControlReply(
              channel, std::unexpected(Refusal(504, "MCP response body timed out", "mcp_timeout")));
          return;
        }
        if ((is_chunked && !decoder.done()) ||
            (content_length.has_value() && body.size() < *content_length)) {
          SendControlReply(
              channel, std::unexpected(
                           Refusal(502, "MCP upstream response was truncated", "mcp_bad_gateway")));
          return;
        }
        {
          const std::scoped_lock lock(mutex_);
          if (!channel->gone && !channel->ended) {
            channel->PutHead(status_code, content_type, body.size(), std::move(extra));
            if (!body.empty()) {
              channel->PutBody(body);
            }
            channel->PutEnd();
            if (!channel->dirty) {
              channel->dirty = true;
              dirty_.push_back(channel->connection);
            }
          }
        }
        WakeIo();
      });
}

void Server::Watch(Connection& c) {
  if (c.dead) {
    return;
  }
  // A closed input side reads as ready forever: it is watched no longer,
  // except while lingering, which reads to the end and then drops. Nor
  // while a body waits, unread, for the request memory: the epoll watch is
  // level-triggered, so a peer that shut its sending side would wake the
  // loop on every pass until the body is read (a reset is still an error
  // event); what it sent is read, and its close seen, once the body fits.
  std::uint32_t want = (c.input_closed || c.memory_wait) ? 0U : platform::kPeerClosed;
  const bool want_read = c.state == Connection::State::kLinger ||
                         (!c.input_closed && !c.memory_wait &&
                          (c.state != Connection::State::kBusy || !c.close_after));
  const bool want_write = c.pending_output();
  if (c.tls) {
    if (!c.tls->HandshakeDone()) {
      want =
          platform::kPeerClosed | (c.tls_hs_want_write ? platform::kWritable : platform::kReadable);
    } else {
      if ((want_read && !c.tls_read_want_write) || (want_write && c.tls_write_want_read)) {
        want |= platform::kReadable;
      }
      if ((want_write && !c.tls_write_want_read) || (want_read && c.tls_read_want_write)) {
        want |= platform::kWritable;
      }
    }
  } else {
    if (want_read) {
      want |= platform::kReadable;  // not while its body waits for the request memory
    }
    if (want_write) {
      want |= platform::kWritable;
    }
  }
  if (want != c.interest) {
    std::ignore = loop_.Change(c.fd.get(), c.id, want);
    c.interest = want;
  }
}

bool Server::EvictIdle() {
  Connection* oldest = nullptr;
  for (auto& [id, c] : connections_) {
    if (!c->dead && c->state == Connection::State::kIdle && c->in.empty() &&
        (oldest == nullptr || c->last_active < oldest->last_active)) {
      oldest = c.get();
    }
  }
  if (oldest == nullptr) {
    return false;
  }
  if (oldest->ws)
    CloseSocket(*oldest);
  else
    Drop(*oldest);
  return true;
}

void Server::AcceptAll(std::size_t index) {
  const int listener = listeners_[index].get();
  for (;;) {
    sockaddr_storage peer{};
    const int fd = platform::AcceptConnection(listener, peer);
    if (fd < 0) {
      if (errno == EINTR || errno == ECONNABORTED || errno == EPROTO) {
        continue;
      }
      if (errno == EMFILE || errno == ENFILE || errno == ENOBUFS || errno == ENOMEM) {
        // Out of descriptors: stop accepting for a moment rather than spin,
        // and say so at most once a minute (the pause repeats every 100 ms).
        if (out_of_files_logged_ == Clock::time_point{} ||
            Clock::now() - out_of_files_logged_ >= std::chrono::minutes(1)) {
          Log("the chat route is out of file descriptors; pausing new connections");
          out_of_files_logged_ = Clock::now();
        }
        accept_paused_until_ = Clock::now() + kAcceptPause;
        for (const http::Fd& l : listeners_) {
          loop_.Remove(l.get());
        }
      }
      return;
    }
    http::Fd accepted(fd);
    const bool use_tls = index < listener_tls_.size() && listener_tls_[index] && options_.tls;
    std::size_t live = 0;
    for (const auto& [id, c] : connections_) {
      live += c->dead ? 0 : 1;
    }
    if (live >= options_.max_connections && !EvictIdle()) {
      if (!use_tls) {
        const std::string body = ErrorJson(Refusal(503, "too many connections; retry later"));
        const std::string response =
            http::Head({.status = 503,
                        .content_type = kJson,
                        .length = body.size(),
                        .chunked = false,
                        .keep_alive = false,
                        .idle_timeout = {},
                        .extra = {std::format("Retry-After: {}", kRetryAfterSeconds),
                                  "x-should-retry: true"}}) +
            body;
        (void)platform::SendNoSignal(fd, response.data(), response.size(), false);
      }
      continue;
    }
    const int on = 1;
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &on, sizeof on);
    auto c = std::make_unique<Connection>();
    c->id = ++next_id_;
    c->fd = std::move(accepted);
    if (use_tls) {
      auto session = options_.tls->CreateSession(fd);
      if (!session) {
        Log(std::format("failed to create TLS session: {}", session.error()));
        continue;
      }
      c->tls = std::move(*session);
    }
    c->peer_loopback = PeerIsLoopback(peer);
    c->idle_by = Clock::now() + options_.idle_timeout;
    c->last_active = ++activity_;
    c->interest = platform::kReadable | platform::kPeerClosed;
    if (!loop_.Add(fd, c->id, c->interest)) {
      continue;
    }
    connections_.emplace(c->id, std::move(c));
  }
}

void Server::CancelChannel(Connection& c) {
  const std::scoped_lock lock(mutex_);
  CancelChannelLocked(c.channel);
}
void Server::CancelChannelLocked(const std::shared_ptr<Channel>& channel) {
  if (channel) {
    channel->gone = true;
    drained_.notify_all();  // a paused stream or coalescing speech batch no longer waits for it
    channel->queued = false;
    channel->parked = false;
    std::erase_if(queue_, [&](const Pending& p) { return p.channel == channel; });
    std::erase_if(parked_, [&](const Pending& p) { return p.channel == channel; });
    Release(channel->body);
    std::vector<std::uint8_t>().swap(channel->audio);
    std::vector<std::byte>().swap(channel->raw_body);
    channel->shared_raw_body.reset();
    channel->response.Reset();
    channel->shared_response.reset();
    channel->out.Clear();
    channel->unread.Reset();
  }
}

void Server::Drop(Connection& c) {
  if (c.dead) {
    return;
  }
  UpdateRealtimeModels(c, false);
  CancelChannel(c);
  c.head_reading.Reset();
  c.speech_inflight.Reset();
  c.systemone_inflight.Reset();
  c.coop_inflight.Reset();
  {
    const std::scoped_lock lock(mutex_);
    Release(c.wbuf);
    c.wchunks.Clear();
    std::vector<std::byte>().swap(c.raw_wbuf);
    c.shared_raw_wbuf.reset();
    c.response.Reset();
    c.shared_response.reset();
  }
  Release(c.in);
  c.body.Reset();
  c.memory_wait = false;
  loop_.Remove(c.fd.get());
  c.tls.reset();
  c.fd = http::Fd();
  c.channel.reset();
  c.dead = true;
}

void Server::Linger(Connection& c) {
  if (c.tls) {
    c.tls->Shutdown();
  }
  (void)::shutdown(c.fd.get(), SHUT_WR);
  c.state = Connection::State::kLinger;
  c.linger_by = Clock::now() + kLinger;
  c.channel.reset();
  Watch(c);
}

void Server::Refuse(Connection& c, const Error& error, std::vector<std::string> extra, bool log) {
  c.head_reading.Reset();
  c.speech_inflight.Reset();
  c.systemone_inflight.Reset();
  c.coop_inflight.Reset();
  if (log) {
    Log(std::format("refused a request: {}", error.status));
  }
  if (!c.channel) {
    // Before a request was whole: nobody knows where the next would begin.
    c.close_after = true;
    auto channel = std::make_shared<Channel>();
    channel->connection = c.id;
    if (c.request.path == "/api/chat") channel->ollama = Ollama::kChat;
    if (c.request.path == "/api/generate") channel->ollama = Ollama::kGenerate;
    if (c.request.path == "/api/embed") channel->ollama = Ollama::kEmbed;
    if (c.request.path == "/v1/messages" || c.request.path == "/v1/messages/count_tokens") {
      channel->encoder = StreamEncoder(StreamRoute::kMessages);
    } else if (c.request.path.starts_with("/v1beta/")) {
      channel->encoder = StreamEncoder(StreamRoute::kGemini);
    }
    if (CountHeader(c.request, "origin") == 1) {
      if (const std::string* origin = c.request.Find("origin")) {
        if (auto allowed = options_.hosts.CorsAllowOrigin(*origin)) {
          channel->cors_origin = std::move(*allowed);
        }
      }
    }
    channel->http10 = c.request.http10;
    channel->idle_timeout = std::chrono::duration_cast<std::chrono::seconds>(options_.idle_timeout);
    c.channel = std::move(channel);
    Release(c.in);
    c.body.Reset();
  }
  c.state = Connection::State::kBusy;
  {
    const std::scoped_lock lock(mutex_);
    if (c.close_after) {
      c.channel->keep_alive = false;
    }
    c.channel->PutError(error, std::move(extra));
  }
  Flush(c);
}

void Server::Flush(Connection& c) {
  if (c.batch_scope) return;
  while (!c.dead) {
    if (!c.pending_output()) {
      if (!c.wbuf.empty()) {
        Release(c.wbuf);
        c.woff = 0;
        if (c.pending_output()) {
          continue;
        }
      } else if (!c.wchunks.empty()) {
        c.wchunks.PopFront();
        c.woff = 0;
        if (c.pending_output()) {
          continue;
        }
      } else {
        std::vector<std::byte>().swap(c.raw_wbuf);
        c.shared_raw_wbuf.reset();
        c.woff = 0;
      }
      if (c.ws && !c.ws->reply.empty()) {
        c.wbuf.swap(c.ws->reply);
        c.progress_at = Clock::now();
        continue;
      }
      if (c.ws && c.ws->closing) {
        Linger(c);
        return;
      }
      bool ended = false;
      bool gone = false;
      bool keep_alive = false;
      {
        const std::scoped_lock lock(mutex_);
        c.response.Reset();
        c.shared_response.reset();
        if (c.channel) {
          // Frame one block only after the previous socket write drains.
          // The channel retains the waveform and its charge until disconnect or completion.
          auto& ch = *c.channel;
          if (ch.realtime && ch.out.empty() && !ch.ended && !ch.realtime->terminal.empty()) {
            auto& turn = *ch.realtime;
            if (ch.audio_offset < ch.audio.size()) {
              auto chunk = std::span<const std::uint8_t>(ch.audio).subspan(ch.audio_offset);
              chunk = chunk.first(std::min<std::size_t>(chunk.size(), 12000));
              ch.PutBody(turn.AudioDelta(chunk));
              ch.audio_offset += chunk.size();
            } else {
              for (const auto& event : turn.terminal) ch.PutBody(event);
              ch.PutEnd();
            }
            ch.unread.Force(*memory_, ch.out.capacity());
          } else if (ch.out.empty() && !ch.ended && ch.audio_offset < ch.audio.size()) {
            const auto n = std::min<std::size_t>(16384, ch.audio.size() - ch.audio_offset);
            ch.PutBody({reinterpret_cast<const char*>(ch.audio.data() + ch.audio_offset), n});
            ch.audio_offset += n;
            if (ch.audio_offset == ch.audio.size()) {
              if (ch.parked) {
                std::vector<std::uint8_t>().swap(ch.audio);
                ch.response.Reset();
                UnparkLocked(ch);
              } else {
                ch.PutEnd();
              }
            }
            ch.unread.Force(*memory_, ch.out.capacity());
          }
          if (!c.channel->out.empty()) {
            // Its allocation's charge follows it to the socket.
            c.wchunks.Swap(c.channel->out);
            c.response = std::move(c.channel->unread);
            if (c.channel->paused) {
              // The client took what was sent before: its request goes on,
              // with up to stream_buffer more to fill before it waits again
              // (a request that yielded its place is queued again).
              c.channel->paused = false;
              drained_.notify_all();
              UnparkLocked(*c.channel);
            }
          } else if (!c.channel->body.empty()) {
            c.wbuf.swap(c.channel->body);
            c.response = std::move(c.channel->response);
          } else if (!c.channel->raw_body.empty()) {
            c.raw_wbuf.swap(c.channel->raw_body);
            c.response = std::move(c.channel->response);
          } else if (c.channel->shared_raw_body != nullptr &&
                     !c.channel->shared_raw_body->empty()) {
            c.shared_raw_wbuf = std::move(c.channel->shared_raw_body);
            c.shared_response = std::move(c.channel->shared_response);
          }
          ended = c.channel->ended;
          gone = c.channel->gone;
          keep_alive = c.channel->keep_alive;
        }
      }
      if (gone) {
        Drop(c);
        return;
      }
      if (!c.wbuf_size() && c.ws && c.ws->realtime && !c.ws->realtime->events.empty()) {
        c.wbuf.swap(c.ws->realtime->events);
        c.response = std::move(c.ws->realtime->events_charge);
        c.progress_at = Clock::now();
        continue;
      }
      if (c.wbuf_size() == 0) {
        if (c.channel && ended && c.state == Connection::State::kBusy) {
          if (auto* turn = c.channel->realtime.get()) {
            auto& rt = *c.ws->realtime;
            for (auto& item : turn->history) rt.history.push_back(std::move(item));
            bool failed_asr = turn->transcription && turn->history.empty();
            if (failed_asr) rt.auto_create = false;
            c.channel.reset();
            UpdateRealtimeModels(c, true);
            if (!draining_ && !c.close_after &&
                (rt.auto_create || !rt.deferred.empty() || !rt.segments.empty())) {
              auto deferred = std::exchange(rt.deferred, {});
              auto charge = std::move(rt.deferred_charge);
              auto create = std::exchange(rt.pending_create, std::nullopt);
              c.state = Connection::State::kIdle;
              c.idle_by = Clock::now() + options_.idle_timeout;
              for (std::size_t i = 0; i < deferred.size(); ++i) {
                if (failed_asr && create == i) continue;
                auto& input = deferred[i];
                RealtimeInput(c, input, false, true);
                if (c.dead || c.ws->closing) return;
              }
              DrainVad(c);
              if (c.dead || c.ws->closing) return;
              continue;
            }
          } else
            c.channel.reset();
          if (keep_alive && !c.close_after && !draining_) {
            c.state = Connection::State::kIdle;
            if (!c.ws) {
              Release(c.in);
              c.body.Reset();
            }  // a refused request's body, or one no route read
            c.head_end = 0;
            c.request = {};
            c.idle_by = Clock::now() + options_.idle_timeout;
            if (c.ws) c.ws->ping_sent = false;
            if (!c.ws && c.tls && c.tls->HasPending()) {
              OnReadable(c);
              return;
            }
          } else {
            if (c.ws)
              CloseSocket(c);
            else
              Linger(c);
            return;
          }
        }
        Watch(c);
        return;
      }
      c.progress_at = Clock::now();
    }
    if (c.tls) {
      c.tls_write_want_read = false;
      const tls::IoResult res =
          c.tls->Write(std::string_view(c.wbuf_data() + c.woff, c.wbuf_size() - c.woff));
      if (res.status == tls::IoStatus::kOk) {
        c.woff += res.bytes;
        c.progress_at = Clock::now();
        c.last_active = ++activity_;
        continue;
      }
      if (res.status == tls::IoStatus::kWantRead) {
        c.tls_write_want_read = true;
        Watch(c);
        return;
      }
      if (res.status == tls::IoStatus::kWantWrite) {
        Watch(c);
        return;
      }
      Drop(c);
      return;
    }
    const ssize_t n =
        platform::SendNoSignal(c.fd.get(), c.wbuf_data() + c.woff, c.wbuf_size() - c.woff, false);
    if (n > 0) {
      c.woff += static_cast<std::size_t>(n);
      c.progress_at = Clock::now();
      c.last_active = ++activity_;
      continue;
    }
    if (n < 0 && errno == EINTR) {
      continue;
    }
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
      Watch(c);  // writable
      return;
    }
    Drop(c);  // the peer is gone
    return;
  }
}

// Input runs on the I/O thread, including while a generation is paused. Only
// message bytes grow beyond the fixed RFC header and control payload bounds.
void Server::CloseSocket(Connection& c, unsigned code, std::string_view echo) {
  UpdateRealtimeModels(c, false);
  auto& ws = *c.ws;
  Release(c.in);
  Release(ws.deferred);
  c.body.Reset();
  c.memory_wait = false;
  std::string reason;
  if (code) {
    reason += static_cast<char>(code >> 8);
    reason += static_cast<char>(code);
  } else
    reason = echo;
  ws.reply = WebSocketFrame(8, reason);
  ws.closing = true;
  c.close_after = true;
  c.state = Connection::State::kBusy;
  CancelChannel(c);
  c.channel.reset();
  Flush(c);
}
void Server::SocketInput(Connection& c, std::string_view input) {
  auto& ws = *c.ws;
  auto close = [&](unsigned code, std::string_view echo = {}) { CloseSocket(c, code, echo); };
  while (!input.empty() && !c.dead && !ws.closing) {
    auto& h = ws.header;
    auto byte = [&](std::size_t i) { return static_cast<unsigned char>(h[i]); };
    while (h.size() < 2 && !input.empty()) {
      h += input.front();
      input.remove_prefix(1);
    }
    if (h.size() < 2) return;
    const unsigned op = byte(0) & 15U;
    const bool final = (byte(0) & 128U) != 0;
    const unsigned len = byte(1) & 127U;
    const bool control = op >= 8;
    if ((byte(0) & 112U) != 0 || (byte(1) & 128U) == 0 || op > 10 || (op > 2 && op < 8) ||
        (control && (!final || len > 125)) || (!control && ((op == 0) != ws.fragmented)))
      return close(1002);
    if (op == 2) return close(1003);
    const std::size_t ext = len == 127 ? 8 : len == 126 ? 2 : 0;
    while (h.size() < 2 + ext && !input.empty()) {
      h += input.front();
      input.remove_prefix(1);
    }
    if (h.size() < 2 + ext) return;
    if (h.size() == 2 + ext) {
      ws.length = ext ? 0 : len;
      for (std::size_t i = 0; i < ext; ++i) ws.length = (ws.length << 8) | byte(i + 2);
      if ((ext == 2 && ws.length < 126) || (ext == 8 && (ws.length <= 65535 || byte(2) >= 128)))
        return close(1002);
      if (!control && ws.length > options_.intake.max_body - c.in.size()) return close(1009);
    }
    while (h.size() < 6 + ext && !input.empty()) {
      h += input.front();
      input.remove_prefix(1);
    }
    if (h.size() < 6 + ext) return;
    auto& payload = control ? ws.control : c.in;
    const auto n = std::min(input.size(), ws.length - ws.received);
    if (!control && n) {
      // Retain only the unread tail of this one bounded read. The header,
      // mask offset and previously unmasked payload stay intact across retries.
      if (auto growth = GrowBody(c, n); growth != Growth::kOk) {
        if (growth == Growth::kWait) ws.deferred.assign(input);
        return;
      }
    }
    for (char b : input.substr(0, n))
      payload += static_cast<char>(b ^ h[2 + ext + (ws.received++ % 4)]);
    input.remove_prefix(n);
    if (ws.received != ws.length) return;
    ws.received = 0;
    ws.length = 0;
    h.clear();
    if (control) {
      if (op == 8) {
        if (payload.size() == 1) return close(1002);
        if (payload.size() >= 2) {
          const unsigned code = static_cast<unsigned char>(payload[0]) * 256U +
                                static_cast<unsigned char>(payload[1]);
          if (code < 1000 || code >= 5000 || (code >= 1015 && code < 3000) || code == 1004 ||
              code == 1005 || code == 1006)
            return close(1002);
          if (base::json::FirstInvalidUtf8(std::string_view(payload).substr(2))) return close(1007);
        }
        return close(0, payload);
      }
      if (op == 9) {
        // RFC 6455 permits coalescing outstanding pongs to the most recent.
        ws.reply = WebSocketFrame(10, payload);
        Flush(c);
      }
      payload.clear();
      continue;
    }
    ws.fragmented = !final;
    if (!final) continue;
    if (base::json::FirstInvalidUtf8(payload)) return close(1007);
    if (ws.realtime) {
      std::string body;
      body.swap(payload);
      auto charge = std::move(c.body);
      RealtimeInput(c, body);
      if (!c.dead && !ws.closing) Flush(c);
      continue;
    }
    if (c.channel) return close(1008);
    auto request = ws.request;
    request.body_bytes = payload.size();
    request.body.swap(payload);
    c.coop_inflight = CoopInflightGuard(this);
    OnRequest(c, std::move(request));
  }
}

void Server::OnReadable(Connection& c) {
  using State = Connection::State;
  if (c.tls && !c.tls->HandshakeDone()) {
    c.tls_hs_want_write = false;
    const tls::IoResult hs = c.tls->Handshake();
    if (hs.status == tls::IoStatus::kWantRead) {
      Watch(c);
      return;
    }
    if (hs.status == tls::IoStatus::kWantWrite) {
      c.tls_hs_want_write = true;
      Watch(c);
      return;
    }
    if (hs.status != tls::IoStatus::kOk) {
      Drop(c);
      return;
    }
    Watch(c);
  }
  const auto read_conn = [&](char* dst, std::size_t len) -> ssize_t {
    if (!c.tls) {
      return ::recv(c.fd.get(), dst, len, 0);
    }
    c.tls_read_want_write = false;
    const tls::IoResult res = c.tls->Read(std::span<char>(dst, len));
    switch (res.status) {
      case tls::IoStatus::kOk:
        return static_cast<ssize_t>(res.bytes);
      case tls::IoStatus::kWantRead:
        Watch(c);
        errno = EAGAIN;
        return -1;
      case tls::IoStatus::kWantWrite:
        c.tls_read_want_write = true;
        Watch(c);
        errno = EAGAIN;
        return -1;
      case tls::IoStatus::kClosed:
        return 0;
      case tls::IoStatus::kError:
        errno = EIO;
        return -1;
    }
    errno = EIO;
    return -1;
  };
  const http::Limits limits{.max_header_bytes = kMaxHeaderBytes,
                            .max_headers = kMaxHeaders,
                            .max_target_bytes = kMaxTargetBytes,
                            .max_body_bytes = static_cast<std::size_t>(options_.intake.max_body)};
  std::array<char, kReadChunk> chunk{};
  while (!c.dead) {
    if (c.state == State::kLinger) {
      const ssize_t n = read_conn(chunk.data(), chunk.size());
      if (n > 0) {
        c.lingered += static_cast<std::size_t>(n);
        if (c.lingered < kLingerBytes) {
          continue;
        }
      } else if (n < 0 && errno == EINTR) {
        continue;
      } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
        return;
      }
      Drop(c);
      return;
    }
    if (c.ws) {
      if (c.ws->closing || c.memory_wait) return;
      // Limit control traffic to at most one small read. Large data frames
      // can still consume a full chunk without reading past their payload.
      const auto remaining = c.ws->length - c.ws->received;
      const auto budget = std::clamp<std::size_t>(remaining, 4096, chunk.size());
      const ssize_t n = read_conn(chunk.data(), budget);
      if (n < 0 && errno == EINTR) continue;
      if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return;
      if (n <= 0) {
        Drop(c);
        return;
      }
      c.last_active = ++activity_;
      c.idle_by = Clock::now() + options_.idle_timeout;
      c.ws->ping_sent = false;
      // One read per level-triggered wake also bounds empty masked frames
      // (at least six wire bytes each). Sweep handles buffered TLS records.
      SocketInput(c, {chunk.data(), static_cast<std::size_t>(n)});
      return;
    }
    if (c.state == State::kBusy) {
      // Bytes before the response has ended: a pipelined request, which is
      // not served; the connection closes after this response. Or the end.
      const ssize_t n = read_conn(chunk.data(), 1);
      if (n == 0) {
        InputClosed(c);
        return;
      }
      if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
        Drop(c);
        return;
      }
      if (n > 0) {
        c.close_after = true;
        if (c.channel) {
          const std::scoped_lock lock(mutex_);
          c.channel->keep_alive = false;
        }
        Watch(c);
      }
      return;
    }
    // kIdle, kHead, kBody: at most what the request may still hold.
    std::size_t most = kReadChunk;
    if (c.state == State::kBody) {
      // What the body still owes: none when it all arrived (with pipelined
      // bytes after it, perhaps) while it waited for the request memory.
      const std::size_t whole = c.head_end + c.request.body_bytes;
      most = std::min(most, whole - std::min(whole, c.in.size()));
      // Room for it in the request memory first, or the connection waits,
      // unread, until the driver grows the memory (or refuses).
      if (const Growth grown = GrowBody(c, most); grown != Growth::kOk) {
        return;
      }
      if (most == 0) {
        BodyArrived(c);
        return;
      }
    } else {
      most = std::min(most,
                      limits.max_header_bytes + 4 - std::min(c.in.size(), limits.max_header_bytes));
    }
    const ssize_t n = read_conn(chunk.data(), most);
    if (n < 0 && errno == EINTR) {
      continue;
    }
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
      return;
    }
    if (n <= 0) {
      Drop(c);  // the peer closed (mid-request: nobody to answer)
      return;
    }
    c.last_active = ++activity_;
    if (c.state == State::kIdle) {
      c.state = State::kHead;
      c.head_reading = HeadReadingGuard(this);
    }
    // An inactivity timeout (D-102): a request that keeps sending, however
    // slowly, is never cut off; one that sends nothing for this long is.
    c.inactive_by = Clock::now() + options_.request_inactivity;
    c.in.append(chunk.data(), static_cast<std::size_t>(n));
    if (c.state == State::kHead) {
      auto end = http::FindHeadEnd(c.in, limits);
      if (!end) {
        Refuse(c, Refusal(end.error().status, end.error().message));
        return;
      }
      if (!*end) {
        continue;
      }
      auto head_limits = limits;
      head_limits.max_body_bytes = std::numeric_limits<std::size_t>::max();
      auto request = http::ParseHead(std::string_view(c.in).substr(0, **end), head_limits);
      if (!request) {
        Refuse(c, Refusal(request.error().status, request.error().message));
        return;
      }
      c.head_end = **end;
      c.request = std::move(*request);
      if (c.request.body_bytes > limits.max_body_bytes) {
        Refuse(c, Refusal(413,
                          std::format("the body is longer than {} bytes ([client] max_body_bytes)",
                                      limits.max_body_bytes)));
        return;
      }
      c.state = State::kBody;
      // Its head's checks come first: a request the head refuses has none
      // of its body read or charged, and is not asked to continue. With its
      // body still to come it closes the connection (where the next request
      // would begin is unknown); one whole already is refused as usual.
      if (std::optional<HeadRefusal> refused = Screen(c, c.request)) {
        c.head_reading.Reset();
        if (c.in.size() < c.head_end + c.request.body_bytes) {
          Refuse(c, refused->error, std::move(refused->extra));
        } else {
          BodyArrived(c);
        }
        return;
      }
      if ((c.request.path == "/v1/responses" || c.request.path == "/v1/realtime") &&
          c.request.method == "GET") {
        c.head_reading.Reset();
        c.ws = std::make_unique<Connection::Socket>();
        auto& req = c.ws->request;
        req = std::move(c.request);
        c.request = {};
        c.wbuf =
            "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: "
            "Upgrade\r\nSec-WebSocket-Accept: " +
            WebSocketAccept(*req.Find("sec-websocket-key")) + "\r\n\r\n";
        if (req.path == "/v1/realtime") {
          if (Protocol(req, "realtime", true))
            c.wbuf.insert(c.wbuf.size() - 2, "Sec-WebSocket-Protocol: realtime\r\n");
          auto& rt = *(c.ws->realtime = std::make_unique<RealtimeSession>());
          rt.id = "sess_" + RequestId().substr(9);
          rt.beta = Protocol(req, "openai-beta.realtime-v1", true).has_value();
          auto control = ControlHeadersOf(req);
          rt.retain = control->retain.value_or(RetainMode::kRetain);
          rt.model = UrlDecodeBasic(*QueryParam(req.target, "model"));
          if (rt.model == "default" && options_.default_model.empty() &&
              !options_.model_aliases.contains("default") &&
              std::ranges::find(models_, "default", &ModelInfo::name) == models_.end())
            rt.model = EffectiveDefaultModel(models_, {}, options_.model_aliases);
          rt.principal = PrincipalScope(req);
          rt.asr = DefaultModelForRoute(models_, Route::kAudioTranscription);
          for (const auto& model : models_) {
            if (!model.speech || model.speech_sample_rate != 24000 || model.speech_voices.empty())
              continue;
            rt.tts = model.name;
            rt.settings.voice = model.speech_voices.front();
            rt.settings.modalities = R"(["text","audio"])";
            break;
          }
          UpdateRealtimeModels(c, true);
          c.wbuf += WebSocketFrame(1, rt.SessionEvent("session.created"));
          req = {};  // No credential or upgrade headers in retained session state.
        } else {
          req.method = "POST";
          std::erase_if(req.headers, [](const auto& h) { return h.name == "content-type"; });
          req.headers.push_back({"content-type", "application/json"});
        }
        c.state = State::kIdle;
        c.idle_by = Clock::now() + options_.idle_timeout;
        c.progress_at = Clock::now();
        std::string initial;
        initial.swap(c.in);
        Flush(c);
        if (!c.dead) SocketInput(c, std::string_view(initial).substr(c.head_end));
        return;
      }
      if (const auto route = server_detail::ClassifyPostRoute(c.request.path)) {
        if (*route == Route::kAudioSpeech) {
          c.speech_inflight = SpeechInflightGuard(this);
        } else if (*route == Route::kSystemOne) {
          c.systemone_inflight = SystemOneInflightGuard(this);
        } else if (server_detail::DescribeRoute(*route).cooperative) {
          c.coop_inflight = CoopInflightGuard(this);
        }
      }
      c.head_reading.Reset();
      // The body is charged to the request memory as it arrives, not as
      // declared (D-102): a client that declares a large body and sends
      // little holds little. What arrived with the head is charged now; a
      // body the memory cannot take now waits (RetryBody), and is not
      // asked to continue until it can.
      if (c.request.body_bytes > 0) {
        if (const Growth grown = GrowBody(c, 0); grown != Growth::kOk) {
          return;
        }
      }
      if (c.request.expect_continue && c.in.size() < c.head_end + c.request.body_bytes) {
        c.request.expect_continue = false;  // answered once, not again after a memory wait
        c.wbuf.append(kContinue);
        c.progress_at = Clock::now();
        Flush(c);
        if (c.dead) {
          return;
        }
      }
    }
    if (c.state == State::kBody && c.in.size() >= c.head_end + c.request.body_bytes) {
      BodyArrived(c);
      return;
    }
  }
}

void Server::BodyArrived(Connection& c) {
  http::Request request = std::move(c.request);
  if (c.in.size() > c.head_end + request.body_bytes) {
    c.close_after = true;  // bytes after the body: a pipelined request
  }
  // The body's bytes are the request's now, not the connection's: moved,
  // not copied, since a body may be large (D-102).
  c.in.erase(0, c.head_end);
  c.in.resize(request.body_bytes);
  request.body = std::move(c.in);
  c.in = std::string();
  c.request = {};
  c.request.http10 = request.http10;
  OnRequest(c, std::move(request));
}

std::optional<Server::HeadRefusal> Server::Screen(const Connection& c,
                                                  const http::Request& request) const {
  const auto refuse = [](Error error, std::vector<std::string> extra = {}) {
    return std::optional<HeadRefusal>(
        HeadRefusal{.error = std::move(error), .extra = std::move(extra)});
  };
  // Browser guards (D-045, D-064): the Host names this node as it listens,
  // and nothing arrives from another site's page.
  const std::string* host = request.Find("host");
  if (host == nullptr || !options_.hosts.AllowsHost(*host)) {
    return refuse(Refusal(403, "the Host header must name this node as the chat route listens"));
  }
  const std::size_t origin_count = CountHeader(request, "origin");
  if (origin_count > 1) {
    return refuse(Refusal(403, "requests with duplicate Origin headers are refused on this route"));
  }
  const std::string* origin = request.Find("origin");
  const std::string* site = request.Find("sec-fetch-site");
  const bool explicit_cors =
      origin != nullptr && options_.hosts.MatchesConfiguredCorsOrigin(*origin);
  if ((origin != nullptr && !options_.hosts.AllowsOrigin(*origin)) ||
      (!explicit_cors && site != nullptr && *site != "none" && *site != "same-origin")) {
    return refuse(Refusal(403, "requests from other sites' web pages are refused on this route"));
  }
  const auto method_not_allowed = [&](std::string_view allow) {
    return refuse(Refusal(405, std::format("use {}", allow)), {std::format("Allow: {}", allow)});
  };
  // CORS preflight (D-045): browsers send OPTIONS without credentials.
  if (request.method == "OPTIONS") {
    return std::nullopt;
  }
  // Unauthenticated liveness, probe & discovery routes (D-041, D-045, D-144,
  // D-145).
  if (request.path == "/" || request.path == "/llms.txt" || request.path == "/healthz" ||
      request.path == "/readyz") {
    if (request.method != "GET" && request.method != "HEAD") {
      return method_not_allowed("GET, HEAD");
    }
    return std::nullopt;
  }
  if (request.path == "/api/version" || request.path == "/llmp/v1/discovery" ||
      request.path == "/openapi.json" || request.path == "/llmp/v1/openapi.json" ||
      request.path == "/.well-known/mcp/server-card.json" ||
      request.path == "/.well-known/llmp-skill.md" || request.path == "/llmp/v1/skill.md") {
    if (request.method != "GET") {
      return method_not_allowed("GET");
    }
    return std::nullopt;
  }
  if (request.path == "/.well-known/llmp-ca.pem") {
    if (request.method != "GET" && request.method != "HEAD") {
      return method_not_allowed("GET, HEAD");
    }
    return std::nullopt;
  }
  // DELETE /llmp/v1/models/{id} is strictly admin-key-gated ONLY (403 for
  // anonymous or inference-scoped callers; 401 only when an invalid key was
  // presented). GET /llmp/v1/models/{id} falls through to the standard
  // optional AuthConfigured() gate below.
  if (request.path.starts_with("/llmp/v1/models/") && request.path != "/llmp/v1/models/install" &&
      request.method != "GET") {
    if (request.method != "DELETE") {
      return method_not_allowed("GET, DELETE");
    }
    bool invalid = false;
    const AuthScope scope = ResolveAuthScope(request, invalid);
    if (invalid) {
      return refuse(Error{.status = 401,
                          .type = "authentication_error",
                          .message = "invalid API key",
                          .param = {},
                          .code = "invalid_api_key"},
                    {"WWW-Authenticate: Bearer"});
    }
    if (scope != AuthScope::kAdmin) {
      return refuse(
          Refusal(403, "admin API key required for DELETE /llmp/v1/models/{id}", "admin_required"));
    }
    return std::nullopt;
  }
  // Inference API-key auth (D-045, D-014): optional by default; enforced when
  // configured on all inference, catalog, /mcp, and local control routes.
  if (AuthConfigured()) {
    bool invalid = false;
    const AuthScope scope = ResolveAuthScope(request, invalid);
    if (invalid || scope == AuthScope::kAnonymous) {
      return refuse(Error{.status = 401,
                          .type = "authentication_error",
                          .message = invalid ? "invalid API key" : "missing API key",
                          .param = {},
                          .code = "invalid_api_key"},
                    {"WWW-Authenticate: Bearer"});
    }
  }
  if (request.path == "/llmp/v1/models" ||
      (request.path.starts_with("/llmp/v1/models/") && request.path != "/llmp/v1/models/install") ||
      request.path == "/llmp/v1/catalog" || request.path.starts_with("/llmp/v1/catalog/") ||
      request.path == "/llmp/v1/archive" || request.path.starts_with("/llmp/v1/archive/") ||
      request.path == "/llmp/v1/client-config" || request.path == "/llmp/v1/status" ||
      request.path == "/llmp/v1/jobs" || request.path.starts_with("/llmp/v1/jobs/")) {
    if (request.method != "GET") {
      return method_not_allowed("GET");
    }
    return std::nullopt;
  }
  if (request.path == "/llmp/v1/warm" || request.path == "/llmp/v1/release" ||
      request.path == "/llmp/v1/models/install") {
    if (request.method != "POST") {
      return method_not_allowed("POST");
    }
    if (LowercaseMediaType(request.Find("content-type")) != kJson) {
      return refuse(Refusal(415, "the body must be Content-Type: application/json"));
    }
    return std::nullopt;
  }
  if (request.path == "/mcp" || request.path.starts_with("/mcp/")) {
    if (request.method != "GET" && request.method != "POST" && request.method != "DELETE") {
      return method_not_allowed("GET, POST, DELETE");
    }
    return std::nullopt;
  }
  if (request.path == "/llmp/v1/memory/release") {
    if (!c.peer_loopback) {
      return refuse(Refusal(403, "/llmp/v1/memory/release is restricted to loopback"));
    }
    if (request.method != "POST") {
      return method_not_allowed("POST");
    }
    return std::nullopt;
  }
  if (request.path == kClosePath) {
    // JSON only, so a browser's no-preflight request cannot release (D-045).
    if (request.method != "POST") {
      return method_not_allowed("POST");
    }
    if (LowercaseMediaType(request.Find("content-type")) != kJson) {
      return refuse(Refusal(415, "the body must be Content-Type: application/json"));
    }
    if (request.body_bytes > kMaxCloseBody) {
      return refuse(Refusal(413, std::format("a close's body is at most {} bytes", kMaxCloseBody)));
    }
    return std::nullopt;
  }
  // Prometheus scrapes (D-044): behind the key like every route but the
  // probes and discovery.
  if (request.path == "/metrics" && options_.metrics != nullptr) {
    if (request.method != "GET") {
      return method_not_allowed("GET");
    }
    return std::nullopt;
  }
  if (request.path == "/llmp/v1/ignored-fields" && c.peer_loopback) {
    if (request.method != "GET") {
      return method_not_allowed("GET");
    }
    return std::nullopt;
  }
  if (request.path == "/v1/models" || request.path.starts_with("/v1/models/") ||
      request.path == "/api/tags" || request.path == "/api/ps") {
    if (request.method != "GET") {
      return method_not_allowed("GET");
    }
    return std::nullopt;
  }
  if (request.path == "/api/show") {
    if (request.method != "POST") {
      return method_not_allowed("POST");
    }
    if (LowercaseMediaType(request.Find("content-type")) != kJson) {
      return refuse(Refusal(415, "the body must be Content-Type: application/json"));
    }
    return std::nullopt;
  }
  if (request.path == "/v1/files" || request.path == "/v1/batches") {
    if (request.method != "GET" && request.method != "POST") return method_not_allowed("GET, POST");
    if (request.method == "POST") {
      const bool upload = request.path == "/v1/files";
      if (LowercaseMediaType(request.Find("content-type")) !=
          (upload ? "multipart/form-data" : kJson))
        return refuse(Refusal(415, "invalid content type"));
      if (upload && request.body_bytes > options_.max_file_bytes &&
          request.body_bytes - options_.max_file_bytes > 65536)
        return refuse(Refusal(413, "file too large"));
    }
    return std::nullopt;
  }
  if (request.path.starts_with("/v1/files/")) {
    if (request.path.ends_with("/content") && request.method != "GET")
      return method_not_allowed("GET");
    if (request.method != "GET" && request.method != "DELETE")
      return method_not_allowed("GET, DELETE");
    return std::nullopt;
  }
  if (request.path.starts_with("/v1/batches/")) {
    auto method = request.path.ends_with("/cancel") ? "POST" : "GET";
    if (request.method != method) return method_not_allowed(method);
    return std::nullopt;
  }
  if (request.path == "/sdapi/v1/interrupt" || request.path == "/sdapi/v1/interrogate") {
    if (request.method != "POST") return method_not_allowed("POST");
    if (request.path.ends_with("interrogate") &&
        LowercaseMediaType(request.Find("content-type")) != kJson)
      return refuse(Refusal(415, "expected JSON"));
    return std::nullopt;
  }
  if (request.path == "/sdapi/v1/samplers" || request.path == "/sdapi/v1/schedulers" ||
      request.path == "/sdapi/v1/progress" || request.path == "/sdapi/v1/sd-models") {
    if (request.method != "GET") {
      return method_not_allowed("GET");
    }
    return std::nullopt;
  }
  if (request.path == "/sdapi/v1/options") {
    if (request.method != "GET" && request.method != "POST") {
      return method_not_allowed("GET, POST");
    }
    if (request.method == "POST") {
      const std::string* type = request.Find("content-type");
      std::string media;
      if (type != nullptr) {
        for (const char ch : std::string_view(*type).substr(0, type->find(';'))) {
          if (ch != ' ' && ch != '\t') {
            media += ch >= 'A' && ch <= 'Z' ? static_cast<char>(ch - 'A' + 'a') : ch;
          }
        }
      }
      if (media != kJson) {
        return refuse(Refusal(415, "the body must be Content-Type: application/json"));
      }
    }
    return std::nullopt;
  }
  if (request.path.starts_with("/v1/videos/")) {
    std::string_view rest = std::string_view(request.path).substr(11);
    if (rest.ends_with("/content")) {
      if (request.method != "GET") {
        return method_not_allowed("GET");
      }
      return std::nullopt;
    }
    if (request.method != "GET" && request.method != "DELETE") {
      return method_not_allowed("GET, DELETE");
    }
    return std::nullopt;
  }
  if (const auto gem = MatchGeminiPath(request.path)) {
    if (gem->endpoint == GeminiEndpoint::kListModels ||
        gem->endpoint == GeminiEndpoint::kGetModel) {
      if (request.method != "GET") {
        return method_not_allowed("GET");
      }
      return std::nullopt;
    }
    if (request.method != "POST") {
      return method_not_allowed("POST");
    }
    if (gem->endpoint == GeminiEndpoint::kStreamGenerateContent) {
      if (auto bad_query = ValidateGeminiStreamQuery(request.target)) {
        return refuse(std::move(*bad_query));
      }
    }
    const std::string* type = request.Find("content-type");
    std::string media;
    if (type != nullptr) {
      for (const char ch : std::string_view(*type).substr(0, type->find(';'))) {
        if (ch != ' ' && ch != '\t') {
          media += ch >= 'A' && ch <= 'Z' ? static_cast<char>(ch - 'A' + 'a') : ch;
        }
      }
    }
    if (media != kJson) {
      return refuse(Refusal(415, "the body must be Content-Type: application/json"));
    }
    if (auto control = ControlHeadersOf(request); !control) {
      return refuse(std::move(control.error()));
    }
    return std::nullopt;
  }
  if (request.path == "/v1/messages" || request.path == "/v1/messages/count_tokens") {
    if (const std::string* version = request.Find("anthropic-version")) {
      const std::string_view v = TrimOws(*version);
      if (v.empty()) {
        return refuse(Refusal(400, "anthropic-version header must not be empty"));
      }
      if (!IsValidAnthropicVersion(v)) {
        return refuse(Refusal(400, "anthropic-version header must be a valid YYYY-MM-DD version",
                              "invalid_header"));
      }
    }
    if (request.Find("anthropic-beta") != nullptr) {
      if (auto parsed_betas = ParseAnthropicBetaHeaders(request); !parsed_betas) {
        return refuse(parsed_betas.error());
      }
    }
  }
  if (request.path == "/v1/realtime" && request.method != "GET")
    return refuse(Refusal(405, "GET required"), {"Allow: GET"});
  if ((request.path == "/v1/responses" || request.path == "/v1/realtime") &&
      request.method == "GET") {
    const auto header = [&](std::string_view name) -> std::string_view {
      if (CountHeader(request, name) != 1) return {};
      return *request.Find(name);
    };
    if (request.path == "/v1/realtime") {
      auto model = UrlDecodeBasic(QueryParam(request.target, "model").value_or(""));
      if (model.empty()) return refuse(Refusal(400, "model is required"));
      auto selected = std::ranges::find(models_, ResolveRealtimeModel(model), &ModelInfo::name);
      if (selected == models_.end() || !selected->chat)
        return refuse(Refusal(404, "unknown chat model", "model_not_found"));
    }
    if (request.Find("sec-websocket-version") && header("sec-websocket-version") != "13")
      return refuse(Refusal(426, "unsupported WebSocket version"), {"Sec-WebSocket-Version: 13"});
    if (request.http10 || request.body_bytes || !request.KeepAlive() ||
        !std::ranges::any_of(request.headers,
                             [](const auto& h) {
                               return h.name == "connection" && HasHeaderToken(h.value, "upgrade");
                             }) ||
        LowerAscii(header("upgrade")) != "websocket" || header("sec-websocket-version") != "13" ||
        WebSocketAccept(header("sec-websocket-key")).empty())
      return refuse(Refusal(400, "invalid WebSocket upgrade"), {"Sec-WebSocket-Version: 13"});
    if (auto control = ControlHeadersOf(request); !control)
      return refuse(std::move(control.error()));
    return std::nullopt;
  }
  if (request.path != "/api/chat" && request.path != "/api/generate" &&
      request.path != "/api/embed" && request.path != "/tokenize" &&
      request.path != "/detokenize" && request.path != "/v1/chat/completions" &&
      request.path != "/v1/completions" && request.path != "/v1/fim/completions" &&
      request.path != "/infill" && request.path != "/v1/messages" &&
      request.path != "/v1/messages/count_tokens" && request.path != "/v1/responses" &&
      request.path != "/v1/systemone" && request.path != "/v1/embeddings" &&
      request.path != "/embed" && request.path != "/v2/embed" && request.path != "/rerank" &&
      request.path != "/v1/rerank" && request.path != "/v2/rerank" &&
      request.path != "/v1/moderations" && request.path != "/v1/images/generations" &&
      request.path != "/v1/images/edits" && request.path != "/v1/audio/speech" &&
      request.path != "/v1/audio/transcriptions" && request.path != "/v1/audio/translations" &&
      request.path != "/sdapi/v1/txt2img" && request.path != "/sdapi/v1/img2img" &&
      request.path != "/v1/videos") {
    return refuse(Refusal(
        404,
        "no such route; this runtime serves /v1/chat/completions, "
        "/tokenize, /detokenize, /v1/completions, /v1/messages, /v1/responses, /v1/systemone, "
        "/v1/embeddings, /embed, /v2/embed, /rerank, /v1/rerank, /v2/rerank, /v1/moderations, "
        "/v1/images/generations, "
        "/v1/images/edits, /v1/audio/speech, /v1/audio/transcriptions, /v1/audio/translations, "
        "/sdapi/v1/txt2img, /sdapi/v1/img2img, /v1/videos and /v1/models"));
  }
  if (request.method != "POST") {
    return method_not_allowed(request.path == "/v1/responses" ? "GET, POST" : "POST");
  }
  if (auto control = ControlHeadersOf(request); !control) {
    return refuse(std::move(control.error()));
  }
  const std::string* type = request.Find("content-type");
  std::string media;
  if (type != nullptr) {
    for (const char ch : std::string_view(*type).substr(0, type->find(';'))) {
      if (ch != ' ' && ch != '\t') {
        media += ch >= 'A' && ch <= 'Z' ? static_cast<char>(ch - 'A' + 'a') : ch;
      }
    }
  }
  if (request.path == "/v1/audio/translations" && media != "multipart/form-data")
    return refuse(Refusal(415, "translation requires multipart/form-data"));
  if (request.path == "/v1/audio/transcriptions" || request.path == "/v1/audio/translations") {
    if (media != kJson && media != "multipart/form-data") {
      return refuse(
          Refusal(415, "the body must be Content-Type: application/json or multipart/form-data"));
    }
  } else if (media != kJson) {
    return refuse(Refusal(415, "the body must be Content-Type: application/json"));
  }
  return std::nullopt;
}

void Server::OnRequest(Connection& c, http::Request request) {
  // The body's charge is the request's now: handed to its parse, or
  // released with the body when another route answers or refuses it.
  MemoryCharge body_charge = std::move(c.body);
  SpeechInflightGuard speech_inflight = std::move(c.speech_inflight);
  SystemOneInflightGuard systemone_inflight = std::move(c.systemone_inflight);
  CoopInflightGuard coop_inflight = std::move(c.coop_inflight);
  auto channel = std::make_shared<Channel>();
  channel->connection = c.id;
  channel->id = RequestId();
  channel->created = static_cast<std::int64_t>(std::time(nullptr));
  channel->websocket = c.ws != nullptr;
  if (request.path == "/api/chat") channel->ollama = Ollama::kChat;
  if (request.path == "/api/generate") channel->ollama = Ollama::kGenerate;
  if (request.path == "/api/embed") channel->ollama = Ollama::kEmbed;
  channel->http10 = request.http10;
  channel->idle_timeout = std::chrono::duration_cast<std::chrono::seconds>(options_.idle_timeout);
  channel->keep_alive = request.KeepAlive() && !c.close_after;
  if (request.path == "/v1/messages" || request.path == "/v1/messages/count_tokens") {
    channel->encoder = StreamEncoder(StreamRoute::kMessages);
  } else if (request.path.starts_with("/v1beta/")) {
    channel->encoder = StreamEncoder(StreamRoute::kGemini);
  }
  if (CountHeader(request, "origin") == 1) {
    if (const std::string* origin = request.Find("origin")) {
      if (auto allowed = options_.hosts.CorsAllowOrigin(*origin)) {
        channel->cors_origin = std::move(*allowed);
      }
    }
  }
  c.channel = channel;
  c.state = Connection::State::kBusy;

  // Its head's checks: here a request whose body arrived with its head (the
  // others were screened before their bodies were read).
  channel->batch = c.batch_scope.has_value();
  if (!channel->batch) {
    if (std::optional<HeadRefusal> refused = Screen(c, request)) {
      Refuse(c, refused->error, std::move(refused->extra));
      return;
    }
  }
  if (request.method == "OPTIONS") {
    {
      const std::scoped_lock lock(mutex_);
      channel->PutHead(204, {}, std::size_t{0},
                       {"Access-Control-Allow-Methods: GET, POST, DELETE, HEAD, OPTIONS",
                        "Access-Control-Allow-Headers: Authorization, Content-Type, X-Api-Key, "
                        "Anthropic-Version, Anthropic-Beta, X-Claude-Code-Session-Id, "
                        "X-Claude-Code-Agent-Id, X-Claude-Code-Request-Class, "
                        "X-Claude-Code-Context-Compacted, Llmp-Retain",
                        "Access-Control-Max-Age: 600"});
      channel->PutEnd();
    }
    Flush(c);
    return;
  }
  const auto answer = [&](const std::string& body) {
    {
      const std::scoped_lock lock(mutex_);
      channel->PutHead(200, kJson, body.size());
      channel->PutBody(body);
      channel->PutEnd();
    }
    Flush(c);
  };
  if (request.path == "/") {
    const std::string base_url = BaseUrlForRequest(c, request);
    const std::string_view version = base::GetBuildInfo().version;
    const bool auth_required = AuthConfigured();
    const std::string eff_default =
        EffectiveDefaultModel(models_, options_.default_model, options_.model_aliases);
    const std::string* accept = request.Find("accept");
    const RootFormat fmt =
        NegotiateRootFormat(request.target, accept != nullptr ? std::string_view(*accept) : "");
    std::string body;
    std::string_view content_type = "text/markdown; charset=utf-8";
    if (fmt == RootFormat::kJson) {
      content_type = kJson;
      body = RootDiscoveryJson(base_url, version, auth_required, eff_default, models_.size(),
                               std::ranges::any_of(models_, &ModelInfo::translation));
    } else if (fmt == RootFormat::kHtml) {
      content_type = "text/html; charset=utf-8";
      body = RootDiscoveryHtml(base_url, version, auth_required, eff_default, models_.size());
    } else {
      const std::vector<ModelInfo> enriched =
          EnrichModelList(models_, eff_default, options_.model_aliases);
      body = RootDiscoveryMarkdown(base_url, version, auth_required, eff_default, enriched);
    }
    {
      const std::scoped_lock lock(mutex_);
      channel->PutHead(200, content_type, body.size(), {"Vary: Accept", "Cache-Control: no-store"});
      if (request.method != "HEAD") {
        channel->PutBody(body);
      }
      channel->PutEnd();
    }
    Flush(c);
    return;
  }
  if (request.path == "/llms.txt") {
    const std::string base_url = BaseUrlForRequest(c, request);
    const std::string eff_default =
        EffectiveDefaultModel(models_, options_.default_model, options_.model_aliases);
    const std::vector<ModelInfo> enriched =
        EnrichModelList(models_, eff_default, options_.model_aliases);
    const std::string body = LlmsTxtMarkdown(base_url, base::GetBuildInfo().version,
                                             AuthConfigured(), eff_default, enriched);
    {
      const std::scoped_lock lock(mutex_);
      channel->PutHead(200, "text/markdown; charset=utf-8", body.size(),
                       {"Cache-Control: no-store"});
      if (request.method != "HEAD") {
        channel->PutBody(body);
      }
      channel->PutEnd();
    }
    Flush(c);
    return;
  }
  if (request.path == "/openapi.json" || request.path == "/llmp/v1/openapi.json") {
    const std::string base_url = BaseUrlForRequest(c, request);
    const std::string body = OpenApiJson(base_url, base::GetBuildInfo().version, AuthConfigured(),
                                         std::ranges::any_of(models_, &ModelInfo::translation));
    {
      const std::scoped_lock lock(mutex_);
      channel->PutHead(200, kJson, body.size(), {"Cache-Control: no-store"});
      channel->PutBody(body);
      channel->PutEnd();
    }
    Flush(c);
    return;
  }
  if (request.path == "/llmp/v1/models") {
    const std::string eff_default =
        EffectiveDefaultModel(models_, options_.default_model, options_.model_aliases);
    std::vector<ModelInfo> enriched = EnrichModelList(models_, eff_default, options_.model_aliases);
    const std::filesystem::path store_dir = options_.store_dir;
    SpawnControlWorker(
        c, channel,
        [this, channel, enriched = std::move(enriched), store_dir](const std::stop_token&) {
          SendControlReply(channel, LlmpModelsJson(enriched, store_dir), 200,
                           {"Cache-Control: no-store"});
        });
    return;
  }
  if (request.path.starts_with("/llmp/v1/models/") && request.path != "/llmp/v1/models/install" &&
      request.method == "GET") {
    const std::string model_id = UrlDecodeBasic(std::string_view(request.path).substr(16));
    const std::string eff_default =
        EffectiveDefaultModel(models_, options_.default_model, options_.model_aliases);
    std::vector<ModelInfo> enriched = EnrichModelList(models_, eff_default, options_.model_aliases);
    const std::filesystem::path store_dir = options_.store_dir;
    SpawnControlWorker(c, channel,
                       [this, channel, model_id, enriched = std::move(enriched),
                        store_dir](const std::stop_token&) {
                         SendControlReply(channel, LlmpModelByIdJson(model_id, enriched, store_dir),
                                          200, {"Cache-Control: no-store"});
                       });
    return;
  }
  if (request.path == "/llmp/v1/catalog") {
    const std::string eff_default =
        EffectiveDefaultModel(models_, options_.default_model, options_.model_aliases);
    std::vector<ModelInfo> enriched = EnrichModelList(models_, eff_default, options_.model_aliases);
    const std::filesystem::path archive_dir = options_.archive_dir;
    SpawnControlWorker(
        c, channel,
        [this, channel, enriched = std::move(enriched), archive_dir](const std::stop_token&) {
          SendControlReply(channel, CatalogJson(enriched, archive_dir), 200,
                           {"Cache-Control: no-store"});
        });
    return;
  }
  if (request.path.starts_with("/llmp/v1/catalog/")) {
    const std::string cat_id = UrlDecodeBasic(std::string_view(request.path).substr(17));
    const std::string eff_default =
        EffectiveDefaultModel(models_, options_.default_model, options_.model_aliases);
    std::vector<ModelInfo> enriched = EnrichModelList(models_, eff_default, options_.model_aliases);
    const std::filesystem::path archive_dir = options_.archive_dir;
    SpawnControlWorker(c, channel,
                       [this, channel, cat_id, enriched = std::move(enriched),
                        archive_dir](const std::stop_token&) {
                         SendControlReply(channel, CatalogByIdJson(cat_id, enriched, archive_dir),
                                          200, {"Cache-Control: no-store"});
                       });
    return;
  }
  if (request.path == "/llmp/v1/archive") {
    const std::string eff_default =
        EffectiveDefaultModel(models_, options_.default_model, options_.model_aliases);
    std::vector<ModelInfo> enriched = EnrichModelList(models_, eff_default, options_.model_aliases);
    const std::filesystem::path archive_dir = options_.archive_dir;
    const std::filesystem::path store_dir = options_.store_dir;
    if (const auto repo_q = QueryParam(request.target, "repo"); repo_q && !repo_q->empty()) {
      const std::string decoded = UrlDecodeBasic(*repo_q);
      SpawnControlWorker(c, channel,
                         [this, channel, decoded, archive_dir, enriched = std::move(enriched),
                          store_dir](const std::stop_token&) {
                           SendControlReply(
                               channel, ArchiveEntryJson(decoded, archive_dir, enriched, store_dir),
                               200, {"Cache-Control: no-store"});
                         });
      return;
    }
    SpawnControlWorker(c, channel,
                       [this, channel, archive_dir, enriched = std::move(enriched),
                        store_dir](const std::stop_token&) {
                         SendControlReply(channel,
                                          ArchiveListJson(archive_dir, enriched, store_dir), 200,
                                          {"Cache-Control: no-store"});
                       });
    return;
  }
  if (request.path.starts_with("/llmp/v1/archive/")) {
    const std::string selector = UrlDecodeBasic(std::string_view(request.path).substr(17));
    const std::string eff_default =
        EffectiveDefaultModel(models_, options_.default_model, options_.model_aliases);
    std::vector<ModelInfo> enriched = EnrichModelList(models_, eff_default, options_.model_aliases);
    const std::filesystem::path archive_dir = options_.archive_dir;
    const std::filesystem::path store_dir = options_.store_dir;
    SpawnControlWorker(c, channel,
                       [this, channel, selector, archive_dir, enriched = std::move(enriched),
                        store_dir](const std::stop_token&) {
                         SendControlReply(
                             channel, ArchiveEntryJson(selector, archive_dir, enriched, store_dir),
                             200, {"Cache-Control: no-store"});
                       });
    return;
  }
  if (request.path == "/healthz" || request.path == "/readyz") {
    // Probes (D-145), answered here on the I/O thread: liveness is this
    // answer itself; readiness reads the server's own state under mutex_
    // (held briefly, as for every answer; the driver never holds it across
    // a backend call) and the lifecycle registry's lock-free pending count,
    // never waiting on the driver or taking the registry's or the catalog's
    // lock (D-007). The body names a fixed reason only: no model, request or
    // path (D-014).
    static constexpr std::string_view kReady = R"({"status":"ok"})";
    static constexpr std::string_view kStopping = R"({"status":"not_ready","reason":"stopping"})";
    static constexpr std::string_view kStalled = R"({"status":"not_ready","reason":"stalled"})";
    static constexpr std::string_view kRegistering =
        R"({"status":"not_ready","reason":"registering"})";
    std::string_view body = kReady;
    if (request.path == "/readyz") {
      {
        const std::scoped_lock lock(mutex_);
        if (stopping_) {
          body = kStopping;
        } else if (!watchdog_.health().healthy) {
          body = kStalled;
        }
      }
      if (body == kReady && backend_.PendingRegistrations() > 0) {
        body = kRegistering;
      }
    }
    {
      const std::scoped_lock lock(mutex_);
      channel->PutHead(body == kReady ? 200 : 503, kJson, body.size());
      if (request.method != "HEAD") {
        channel->PutBody(body);
      }
      channel->PutEnd();
    }
    Flush(c);
    return;
  }
  if (request.path == "/metrics" && options_.metrics != nullptr) {
    // Rendered here on the I/O thread from the driver's last published
    // snapshot (a pointer copy under the registry's own mutex): no wait on
    // the driver, no catalog or scheduler lock (D-007). Counts and model
    // aliases only (D-014).
    const std::string body = metrics::Render(*options_.metrics->Latest());
    {
      const std::scoped_lock lock(mutex_);
      channel->PutHead(200, metrics::kContentType, body.size());
      channel->PutBody(body);
      channel->PutEnd();
    }
    Flush(c);
    return;
  }
  if (request.path == "/api/version") {
    answer(OllamaVersionJson(base::GetBuildInfo().version));
    return;
  }
  if (request.path == "/api/ps") {
    SpawnControlWorker(c, channel, [this, channel](const std::stop_token&) {
      SendControlReply(channel, AskNode("ollama-ps", ""));
    });
    return;
  }
  if (request.path == "/api/tags") {
    answer(OllamaTagsJson(models_, created_));
    return;
  }
  if (request.path == "/api/show") {
    auto doc = base::json::Parse(request.body, {.max_depth = kMaxJsonDepth});
    if (!doc || !doc->root().is_object()) {
      Refuse(c, Refusal(400, "request body must be a JSON object"));
      return;
    }
    std::string_view name;
    if (auto m = doc->root().find("model"); m && m->is_string() && !m->string().empty()) {
      name = m->string();
    } else if (auto n = doc->root().find("name"); n && n->is_string() && !n->string().empty()) {
      name = n->string();
    } else {
      Refuse(c, Refusal(400, "model is required"));
      return;
    }
    const std::string resolved_show = ResolveConfiguredModelAlias(name, options_.model_aliases);
    const auto it = std::ranges::find(models_, resolved_show, &ModelInfo::name);
    if (it == models_.end() || it->token_embeddings) {
      const std::string err_body = OllamaErrorJson(std::format("model '{}' not found", name));
      {
        const std::scoped_lock lock(mutex_);
        channel->PutHead(404, kJson, err_body.size());
        channel->PutBody(err_body);
        channel->PutEnd();
      }
      Flush(c);
      return;
    }
    answer(OllamaShowJson(*it));
    return;
  }
  if (request.path == "/.well-known/llmp-ca.pem") {
    std::string pem;
    if (options_.local_ca_pem_provider) {
      pem = options_.local_ca_pem_provider();
    } else if (options_.tls && options_.tls->HasLocalCa()) {
      pem = options_.tls->LocalCaPem();
    }
    if (pem.empty() || !IsValidPemCertOnly(pem)) {
      Refuse(c, Refusal(404, "local CA certificate is not active", "local_ca_unavailable"));
      return;
    }
    {
      const std::scoped_lock lock(mutex_);
      channel->PutHead(200, "application/x-pem-file", pem.size(),
                       {"X-Content-Type-Options: nosniff", "Cache-Control: no-store"});
      if (request.method != "HEAD") {
        channel->PutBody(pem);
      }
      channel->PutEnd();
    }
    Flush(c);
    return;
  }
  if (request.path == "/.well-known/mcp/server-card.json") {
    const std::string base_url = BaseUrlForRequest(c, request);
    const std::string card =
        McpServerCardJson(base_url, base::GetBuildInfo().version, AuthConfigured(),
                          !options_.mcp_upstream_url.empty(), models_.size());
    {
      const std::scoped_lock lock(mutex_);
      channel->PutHead(200, kJson, card.size(), {"Cache-Control: no-store"});
      channel->PutBody(card);
      channel->PutEnd();
    }
    Flush(c);
    return;
  }
  if (request.path == "/llmp/v1/skill.md" || request.path == "/.well-known/llmp-skill.md") {
    const std::string base_url = BaseUrlForRequest(c, request);
    const std::string md = SkillMarkdown(base_url, base::GetBuildInfo().version, models_);
    {
      const std::scoped_lock lock(mutex_);
      channel->PutHead(200, "text/markdown; charset=utf-8", md.size(), {"Cache-Control: no-store"});
      channel->PutBody(md);
      channel->PutEnd();
    }
    Flush(c);
    return;
  }
  if (request.path == "/llmp/v1/client-config") {
    const auto client_param = QueryParam(request.target, "client");
    if (!client_param || client_param->empty()) {
      Refuse(c, Refusal(400, "missing required query parameter 'client'", "invalid_client"));
      return;
    }
    const std::string base_url = BaseUrlForRequest(c, request);
    auto cfg = ClientConfigJson(*client_param, base_url, models_, AuthConfigured());
    if (!cfg) {
      Refuse(c, cfg.error());
      return;
    }
    {
      const std::scoped_lock lock(mutex_);
      channel->PutHead(200, kJson, cfg->size(), {"Cache-Control: no-store"});
      channel->PutBody(*cfg);
      channel->PutEnd();
    }
    Flush(c);
    return;
  }
  if (request.path == "/llmp/v1/status") {
    SpawnControlWorker(c, channel, [this, channel](const std::stop_token&) {
      SendControlReply(channel, AskNode("status", ""));
    });
    return;
  }
  if (request.path == "/llmp/v1/warm") {
    std::string scope = PrincipalScope(request);
    SpawnControlWorker(c, channel,
                       [this, channel, body = std::move(request.body),
                        scope = std::move(scope)](const std::stop_token&) {
                         SendControlReply(channel, AskNode("warm", body, scope), 202);
                       });
    return;
  }
  if (request.path == "/llmp/v1/release") {
    const auto require_whole_node_release = [&]() -> bool {
      bool invalid = false;
      const AuthScope scope = ResolveAuthScope(request, invalid);
      if (invalid) {
        Refuse(c,
               Error{.status = 401,
                     .type = "authentication_error",
                     .message = "invalid API key",
                     .param = {},
                     .code = "invalid_api_key"},
               {"WWW-Authenticate: Bearer"});
        return false;
      }
      if (!c.peer_loopback && scope != AuthScope::kAdmin) {
        Refuse(c, Refusal(403, "whole-node release requires loopback or admin API key",
                          "admin_required"));
        return false;
      }
      return true;
    };
    std::string_view trimmed_body = TrimOws(request.body);
    if (trimmed_body.empty() || trimmed_body == "{}") {
      if (!require_whole_node_release()) return;
      {
        const std::scoped_lock lock(mutex_);
        pending_releases_.push_back({.connection = c.id, .channel = channel});
      }
      ready_.Signal();
      return;
    }
    auto doc = base::json::Parse(request.body, {.max_depth = kMaxJsonDepth});
    if (!doc || !doc->root().is_object()) {
      Refuse(c, Refusal(400, "release body must be a JSON object"));
      return;
    }
    if (const auto handle = doc->root().find("handle"); handle && handle->is_string()) {
      bool stopping = false;
      bool unhealthy = false;
      {
        const std::scoped_lock lock(mutex_);
        stopping = stopping_;
        unhealthy = options_.stall_fails && !watchdog_.health().healthy;
        if (!stopping && !unhealthy) {
          pending_closes_.emplace_back(PendingClose{.channel = channel,
                                                    .scope = PrincipalScope(request),
                                                    .handle = std::string(handle->string())});
          drained_.notify_all();
        }
      }
      if (stopping) {
        Refuse(c, Refusal(503, "the runtime is stopping"));
        return;
      }
      if (unhealthy) {
        Refuse(c, Unresponsive(), {}, false);
        return;
      }
      ready_.Signal();
      return;
    }
    if (const auto model = doc->root().find("model"); model && model->is_string()) {
      std::string model_name(model->string());
      if (model_name.empty()) {
        Refuse(c, Refusal(400, "release 'model' must not be empty"));
        return;
      }
      SpawnControlWorker(
          c, channel, [this, channel, model_name = std::move(model_name)](const std::stop_token&) {
            std::function<std::expected<std::string, Error>(std::string_view)> fn;
            {
              const std::scoped_lock lock(control_callbacks_mutex_);
              fn = options_.unload_model;
            }
            if (!fn) {
              SendControlReply(channel, std::unexpected(Refusal(
                                            501, "per-model unload is not wired on this backend",
                                            "unload_unsupported")));
              return;
            }
            SendControlReply(channel, fn(model_name));
          });
      return;
    }
    if (doc->root().size() == 0) {
      if (!require_whole_node_release()) return;
      {
        const std::scoped_lock lock(mutex_);
        pending_releases_.push_back({.connection = c.id, .channel = channel});
      }
      ready_.Signal();
      return;
    }
    Refuse(c, Refusal(400, "release body must specify \"model\", \"handle\", or be empty"));
    return;
  }
  if (request.path == "/llmp/v1/models/install") {
    auto doc = base::json::Parse(request.body, {.max_depth = kMaxJsonDepth});
    if (!doc || !doc->root().is_object()) {
      Refuse(c, Refusal(400, "install request body must be a JSON object"));
      return;
    }
    const base::json::Value& root = doc->root();
    for (std::size_t i = 0; i < root.size(); ++i) {
      const std::string_view key = root.key(i);
      if (key == "endpoint" || key == "archive" || key == "config") {
        Refuse(c, Refusal(400, std::format("field '{}' is not permitted on the front-door install "
                                           "route",
                                           key)));
        return;
      }
      if (key != "repo" && key != "quant" && key != "conflict_key") {
        Refuse(c, Refusal(400, std::format("unknown field '{}' in install request", key)));
        return;
      }
    }
    SpawnControlWorker(
        c, channel, [this, channel, body = std::move(request.body)](const std::stop_token&) {
          std::function<std::expected<std::string, Error>(std::string_view)> fn;
          {
            const std::scoped_lock lock(control_callbacks_mutex_);
            fn = options_.submit_install_job;
          }
          if (!fn) {
            SendControlReply(
                channel, std::unexpected(
                             Refusal(501, "model install jobs are not configured on this listener",
                                     "install_unavailable")));
            return;
          }
          SendControlReply(channel, fn(body), 202);
        });
    return;
  }
  if (request.path == "/llmp/v1/jobs") {
    SpawnControlWorker(c, channel, [this, channel](const std::stop_token&) {
      std::function<std::expected<std::string, Error>()> fn;
      {
        const std::scoped_lock lock(control_callbacks_mutex_);
        fn = options_.list_jobs;
      }
      if (!fn) {
        SendControlReply(channel, std::unexpected(Refusal(501, "job listing is not configured",
                                                          "jobs_unavailable")));
        return;
      }
      SendControlReply(channel, fn());
    });
    return;
  }
  if (request.path.starts_with("/llmp/v1/jobs/")) {
    const std::string job_id(std::string_view(request.path).substr(14));
    if (!IsValidJobIdFrontDoor(job_id)) {
      Refuse(c, Refusal(400, "invalid job ID"));
      return;
    }
    SpawnControlWorker(c, channel, [this, channel, job_id](const std::stop_token&) {
      std::function<std::expected<std::string, Error>(std::string_view)> fn;
      {
        const std::scoped_lock lock(control_callbacks_mutex_);
        fn = options_.get_job;
      }
      if (!fn) {
        SendControlReply(channel, std::unexpected(Refusal(501, "job lookup is not configured",
                                                          "jobs_unavailable")));
        return;
      }
      SendControlReply(channel, fn(job_id));
    });
    return;
  }
  if (request.path.starts_with("/llmp/v1/models/") && request.path != "/llmp/v1/models/install") {
    const std::string artifact_id(std::string_view(request.path).substr(16));
    if (!IsValidArtifactIdFrontDoor(artifact_id)) {
      Refuse(c, Refusal(400, "invalid artifact ID"));
      return;
    }
    SpawnControlWorker(c, channel, [this, channel, artifact_id](const std::stop_token&) {
      std::function<std::expected<std::string, Error>(std::string_view)> fn;
      {
        const std::scoped_lock lock(control_callbacks_mutex_);
        fn = options_.delete_model;
      }
      if (!fn) {
        SendControlReply(channel, std::unexpected(Refusal(501, "model deletion is not configured",
                                                          "delete_unavailable")));
        return;
      }
      SendControlReply(channel, fn(artifact_id));
    });
    return;
  }
  if (request.path == "/mcp" || request.path.starts_with("/mcp/")) {
    HandleMcpProxy(c, channel, std::move(request));
    return;
  }
  if (request.path == "/llmp/v1/discovery") {
    DiscoveryInfo info;
    info.product_version = base::GetBuildInfo().version;
    info.inference_version = surface::kInferenceVersion;
    info.reasoning_signature_version = surface::kReasoningSignatureVersion;
    info.auth_required = AuthConfigured();
    info.max_body_bytes = options_.intake.max_body;
    info.max_header_bytes = kMaxHeaderBytes;
    info.max_connections = options_.max_connections;
    info.max_queued = options_.max_queued;
    info.request_inactivity_seconds = static_cast<std::uint32_t>(
        std::chrono::duration_cast<std::chrono::seconds>(options_.request_inactivity).count());
    if (options_.write_inactivity) {
      info.write_inactivity_seconds = static_cast<std::uint32_t>(
          std::chrono::duration_cast<std::chrono::seconds>(*options_.write_inactivity).count());
    }
    info.idle_timeout_seconds = static_cast<std::uint32_t>(
        std::chrono::duration_cast<std::chrono::seconds>(options_.idle_timeout).count());
    info.keepalive_ms = static_cast<std::uint32_t>(options_.keepalive.count());
    answer(DiscoveryJson(info, models_));
    return;
  }
  if (request.path == kClosePath) {
    auto doc = base::json::Parse(request.body, {.max_depth = kMaxJsonDepth});
    const auto handle = doc && doc->root().is_object() ? doc->root().find("handle") : std::nullopt;
    if (!handle || !handle->is_string()) {
      Refuse(c, Refusal(400, R"(the body must be a JSON object with a string "handle")"));
      return;
    }
    // Applied and answered by the driver between units (ProcessPendingCloses),
    // never behind queued work.
    bool stopping = false;
    bool unhealthy = false;
    {
      const std::scoped_lock lock(mutex_);
      stopping = stopping_;
      // A backend already stalled answers nothing (the stall's refusal ran
      // once, at the transition): refused now, not left waiting.
      unhealthy = options_.stall_fails && !watchdog_.health().healthy;
      if (!stopping && !unhealthy) {
        pending_closes_.emplace_back(PendingClose{.channel = channel,
                                                  .scope = PrincipalScope(request),
                                                  .handle = std::string(handle->string())});
        drained_.notify_all();  // a cohort waiting for its readers applies it now
      }
    }
    if (stopping) {
      Refuse(c, Refusal(503, "the runtime is stopping"));
      return;
    }
    if (unhealthy) {
      Refuse(c, Unresponsive(), {}, false);
      return;
    }
    ready_.Signal();
    return;
  }
  if (request.path == "/llmp/v1/memory/release") {
    // Answered by the driver where the running work or turn ends, not
    // refused at once while requests run (ProcessPendingRelease).
    {
      const std::scoped_lock lock(mutex_);
      pending_releases_.push_back({.connection = c.id, .channel = channel});
    }
    ready_.Signal();
    return;
  }
  if (request.path == "/llmp/v1/ignored-fields") {
    answer(ignored_.Json());
    return;
  }
  const bool anthropic_client =
      request.Find("anthropic-version") != nullptr || request.Find("x-api-key") != nullptr;
  if (request.path == "/v1/files" || request.path.starts_with("/v1/files/") ||
      request.path == "/v1/batches" || request.path.starts_with("/v1/batches/")) {
    auto scope = PrincipalScope(request);
    LocalRequest(c, std::move(request), std::move(body_charge), std::move(scope));
    return;
  }
  if (request.path == "/sdapi/v1/samplers" || request.path == "/sdapi/v1/schedulers") {
    answer(request.path.ends_with("samplers")
               ? R"([{"name":"Default","aliases":[],"options":{}}])"
               : R"([{"name":"automatic","label":"Automatic","aliases":[]}])");
    return;
  }
  if (request.path == "/sdapi/v1/progress" || request.path == "/sdapi/v1/interrupt") {
    const auto scope = PrincipalScope(request);
    bool interrupt = request.method == "POST";
    unsigned jobs = 0, step = 0, steps = 0;
    bool interrupted = false;
    {
      const std::scoped_lock lock(mutex_);
      if (interrupt) {
        for (auto& p : queue_)
          if (p.channel->sd_request && p.channel->principal_scope == scope)
            p.channel->interrupted = true;
      }
      for (auto& ch : running_)
        if (ch->sd_request && ch->principal_scope == scope) {
          if (interrupt) ch->interrupted = true;
          if (!ch->sd_active) continue;
          if (!jobs++) {
            step = ch->sd_step;
            steps = ch->sd_steps;
            interrupted = ch->interrupted;
          }
        }
    }
    answer(
        interrupt
            ? "{}"
            : std::format(
                  R"({{"progress":{},"eta_relative":0,"state":{{"job":{},"job_count":{},"job_no":0,"sampling_step":{},"sampling_steps":{},"interrupted":{}}},"current_image":null,"textinfo":null}})",
                  steps ? static_cast<double>(step) / steps : 0.0,
                  jobs ? R"("generation")" : R"("")", jobs, step, steps, interrupted));
    return;
  }
  if (request.path == "/sdapi/v1/interrogate") {
    request.path = "/v1/chat/completions";
    channel->interrogate = true;
  }
  if (request.path == "/sdapi/v1/sd-models") {
    answer(FormatSdModelsJson(models_));
    return;
  }
  if (request.path == "/sdapi/v1/options") {
    if (request.method == "GET") {
      answer(FormatSdOptionsJson(DefaultSdModel()));
      return;
    }
    if (request.method == "POST") {
      auto checkpoint = ParseSdOptionsRequest(request.body, models_, memory_.get());
      if (!checkpoint) {
        Refuse(c, checkpoint.error());
        return;
      }
      if (checkpoint->has_value() && !(*checkpoint)->empty()) {
        SetSdModelCheckpoint(std::move(**checkpoint));
      }
      answer("{}");
      return;
    }
  }
  if (const auto gem = MatchGeminiPath(request.path)) {
    if (gem->endpoint == GeminiEndpoint::kListModels) {
      answer(GeminiModelsJson(models_));
      return;
    }
    if (gem->endpoint == GeminiEndpoint::kGetModel) {
      const auto it = std::ranges::find(models_, gem->model, &ModelInfo::name);
      if (it == models_.end()) {
        Refuse(c, Refusal(404, "The model does not exist", "model_not_found"));
        return;
      }
      answer(GeminiModelJson(*it));
      return;
    }
  }
  if (request.path == "/v1/models") {
    std::optional<std::size_t> limit;
    if (auto lim_str = QueryParam(request.target, "limit")) {
      std::size_t val = 0;
      const auto [ptr, ec] =
          std::from_chars(lim_str->data(), lim_str->data() + lim_str->size(), val);
      if (ec != std::errc{} || ptr != lim_str->data() + lim_str->size() || val == 0 || val > 1000) {
        Refuse(c, Refusal(400, "limit must be an integer between 1 and 1000", "invalid_param"));
        return;
      }
      limit = val;
    }
    const std::string eff_default =
        EffectiveDefaultModel(models_, options_.default_model, options_.model_aliases);
    const std::vector<ModelInfo> enriched =
        EnrichModelList(models_, eff_default, options_.model_aliases);
    const bool claude_code = IsClaudeCodeClient(request);
    const bool chat_only = WantsChatOnlyModels(request);
    if (claude_code) {
      const std::vector<ModelInfo> aliased = ClaudeAliasModels(enriched);
      answer(anthropic_client ? AnthropicModelsJson(aliased, created_, limit)
                              : ModelsJson(aliased, created_));
      return;
    }
    if (chat_only) {
      const std::vector<ModelInfo> filtered = FilterChatModels(enriched);
      answer(anthropic_client ? AnthropicModelsJson(filtered, created_, limit)
                              : ModelsJson(filtered, created_));
      return;
    }
    answer(anthropic_client ? AnthropicModelsJson(enriched, created_, limit)
                            : ModelsJson(enriched, created_));
    return;
  }
  if (request.path.starts_with("/v1/models/")) {
    const std::string_view id = std::string_view(request.path).substr(11);
    const std::string eff_default =
        EffectiveDefaultModel(models_, options_.default_model, options_.model_aliases);
    std::string alias_target = ResolveConfiguredModelAlias(id, options_.model_aliases);
    if (id == "default" && alias_target == "default" &&
        std::ranges::find(models_, "default", &ModelInfo::name) == models_.end() &&
        !eff_default.empty()) {
      alias_target = eff_default;
    }
    const auto resolved = ResolveClaudeLocalAlias(models_, alias_target);
    if (!resolved) {
      Refuse(c, Refusal(404, "The model does not exist", "model_not_found"));
      return;
    }
    const auto it = std::ranges::find(models_, *resolved, &ModelInfo::name);
    if (it == models_.end()) {
      Refuse(c, Refusal(404, "The model does not exist", "model_not_found"));
      return;
    }
    ModelInfo view = EnrichModelView(*it, eff_default, options_.model_aliases);
    if (*resolved != id && id != "default") {
      const std::string real_name = view.name;
      const std::string real_display = view.display_name.empty() ? real_name : view.display_name;
      view.name = std::string(id);
      view.display_name = std::format("{} (local llmp: {})", real_display, real_name);
    }
    answer(anthropic_client ? AnthropicModelJson(view, created_) : ModelJson(view, created_));
    return;
  }
  if (request.path.starts_with("/v1/videos/")) {
    std::string_view rest = std::string_view(request.path).substr(11);
    const auto now = static_cast<std::int64_t>(std::time(nullptr));
    if (rest.ends_with("/content")) {
      if (request.method != "GET") {
        Refuse(c, Refusal(405, "use GET"), {"Allow: GET"});
        return;
      }
      // Load video content (potentially a large spilled MP4 on disk) on the
      // background parse thread so disk I/O never stalls the HTTP event loop.
      std::string_view id = rest.substr(0, rest.size() - 8);
      auto load = std::make_unique<Parse>();
      load->connection = c.id;
      load->channel = channel;
      load->route = Route::kVideoJob;
      load->content_type = "llmp/video-content";
      load->default_model = std::string(id);
      {
        const std::scoped_lock lock(parse_mutex_);
        parse_in_.push_back(std::move(load));
      }
      parse_ready_.notify_one();
      return;
    }
    std::string_view id = rest;
    if (request.method == "DELETE") {
      if (!video_jobs_.DeleteJob(id)) {
        Refuse(c, Refusal(404, "video job not found", "job_not_found"));
        return;
      }
      {
        const std::scoped_lock lock(mutex_);
        std::erase_if(queue_, [&](Pending& p) {
          if (p.route == Route::kVideoJob && p.video_job_id == id) {
            if (p.channel != nullptr) {
              p.channel->queued = false;
              p.channel->gone = true;
            }
            return true;
          }
          return false;
        });
        for (const auto& ch : running_) {
          if (ch != nullptr && ch->id == id) {
            ch->gone = true;
          }
        }
        drained_.notify_all();
      }
      std::string out = "{\"id\":";
      base::json::AppendQuoted(id, out);
      out += ",\"deleted\":true}";
      answer(out);
      return;
    }
    if (request.method == "GET") {
      auto job = video_jobs_.GetJob(id, now);
      if (!job) {
        Refuse(c, Refusal(404, "video job not found", "job_not_found"));
        return;
      }
      answer(FormatVideoJobStatus(*job));
      return;
    }
    Refuse(c, Refusal(405, "use GET, DELETE"), {"Allow: GET, DELETE"});
    return;
  }
  const Route route = server_detail::ClassifyPostRoute(request.path).value_or(Route::kChat);
  const auto& desc = server_detail::DescribeRoute(route);
  channel->encoder = StreamEncoder(desc.stream_route);
  if (desc.id_prefix != "chatcmpl-" && channel->id.starts_with("chatcmpl-")) {
    channel->id.replace(0, 9, desc.id_prefix);
  }
  auto parse = std::make_unique<Parse>();
  parse->connection = c.id;
  parse->channel = channel;
  parse->route = route;
  parse->translate = request.path == "/v1/audio/translations";
  channel->sd_request = server_detail::DescribeRoute(route).is_sd_webui;
  if (channel->interrogate) {
    auto preferred = ResolveConfiguredModelAlias(options_.default_model, options_.model_aliases);
    for (const auto& model : models_) {
      if (!model.chat || !model.vision) continue;
      if (parse->vision_model.empty() || model.name == preferred) parse->vision_model = model.name;
    }
    if (parse->vision_model.empty()) {
      Refuse(c, Refusal(503, "no vision chat model configured"));
      return;
    }
  }
  parse->decode = request.path == "/detokenize";
  if (route == Route::kInfill) {
    for (const auto& m : models_) {
      if (m.chat && m.fim) {
        parse->default_model = m.name;
        break;
      }
    }
  } else {
    parse->default_model = DefaultSdModel();
  }
  const bool single_vector = route == Route::kEmbeddings && request.path != "/v1/embeddings";
  if (!options_.default_model.empty()) {
    const std::string resolved_default =
        ResolveConfiguredModelAlias(options_.default_model, options_.model_aliases);
    const auto it = std::ranges::find(models_, resolved_default, &ModelInfo::name);
    if (it != models_.end() &&
        !ModelCompatibleWithRoute(*it, route, parse->translate, single_vector)) {
      parse->client_default_model =
          std::string(DefaultModelForRoute(models_, route, parse->translate, single_vector));
    } else {
      parse->client_default_model = options_.default_model;
    }
  } else {
    parse->client_default_model =
        std::string(DefaultModelForRoute(models_, route, parse->translate, single_vector));
  }
  if (request.path == "/embed" || request.path == "/rerank") parse->protocol = TextProtocol::kTei;
  if (request.path.starts_with("/v2/")) parse->protocol = TextProtocol::kCohere;
  parse->models = models_;
  parse->model_aliases = options_.model_aliases;
  if (const auto gem = MatchGeminiPath(request.path)) {
    parse->gemini_model = std::string(gem->model);
  }
  if (const std::string* ct = request.Find("content-type")) {
    parse->content_type = *ct;
  }
  parse->principal_scope = c.batch_scope.value_or(PrincipalScope(request));
  parse->background_priority = channel->batch;
  BindFiles(*parse);
  if (const std::string* req_class = request.Find("x-claude-code-request-class")) {
    const std::string_view cls = TrimOws(*req_class);
    if (cls == "auxiliary") {
      parse->background_priority = true;
    }
  }
  if (const std::string* compacted = request.Find("x-claude-code-context-compacted")) {
    const std::string_view val = TrimOws(*compacted);
    if (!val.empty() && val != "0" && val != "false") {
      parse->context_compacted = true;
      Log(std::format("request {} received x-claude-code-context-compacted hint", channel->id));
    }
  }
  if (const std::string* sid = request.Find("x-claude-code-session-id")) {
    parse->claude_session_id = std::string(TrimOws(*sid).substr(0, 128));
  }
  // Screened: absent or valid. Without `llmp-retain`, Claude Code's
  // auxiliary request keeps nothing of its own (docs/retention-policy.md
  // "Hints"); `llmp-request-class` sets the class alone (D-042).
  if (const auto control = ControlHeadersOf(request)) {
    if (control->retain) {
      parse->retain = *control->retain;
    } else if (parse->background_priority) {
      parse->retain = RetainMode::kNoRetain;
    }
    parse->background_priority = control->background.value_or(parse->background_priority);
    channel->max_queue_wait = control->max_queue_wait;
    channel->progress = control->progress;
  }
  channel->principal_scope = parse->principal_scope;
  channel->session_id = parse->claude_session_id;
  if (const std::string* aid = request.Find("x-claude-code-agent-id")) {
    parse->claude_agent_id = std::string(TrimOws(*aid).substr(0, 128));
  }
  // A chat-shaped request reaches the release ledger (Backend::Arrived) in
  // the order the requests were received, with the closes, whether its body
  // is parsed here or off this thread (M6 B2b). One that is refused or left
  // takes its record with it.
  if (route == Route::kChat || route == Route::kMessages || route == Route::kResponses ||
      route == Route::kGeminiGenerate || route == Route::kGeminiStreamGenerate) {
    parse->arrival =
        std::make_shared<const Arrival>(Arrival{.scope = parse->principal_scope,
                                                .claude_session_id = parse->claude_session_id,
                                                .claude_agent_id = parse->claude_agent_id,
                                                .retain = parse->retain,
                                                .context_compacted = parse->context_compacted});
    const std::scoped_lock lock(mutex_);
    pending_closes_.emplace_back(std::weak_ptr<const Arrival>(parse->arrival));
  }
  if (request.Find("anthropic-beta") != nullptr) {
    if (auto betas = ParseAnthropicBetaHeaders(request)) {
      parse->anthropic_betas = std::move(*betas);
    }
  }
  parse->body = std::move(request.body);
  parse->body_charge = std::move(body_charge);
  parse->speech_inflight = std::move(speech_inflight);
  parse->systemone_inflight = std::move(systemone_inflight);
  parse->coop_inflight = std::move(coop_inflight);
  parse->cancelled = [this, channel] {
    std::unique_lock lock(mutex_, std::try_to_lock);
    return lock.owns_lock() && (channel->gone || stopping_);
  };
  parse->takes_images = [this, aliases = parse->model_aliases](std::string_view name) {
    const std::string resolved = ResolveConfiguredModelAlias(name, aliases);
    const auto it = std::ranges::find(models_, resolved, &ModelInfo::name);
    return it != models_.end() && it->vision;
  };
  // A PDF's extraction runs a child process for as long as the document
  // takes: off the I/O thread, whatever the body's size.
  // (JSON escapes can spell "pdf" differently, so a body with any \u escape
  // goes there too.) The rule is complete because IsPdfDocument decides from
  // the media type, filename and title alone and never sniffs "%PDF-" in the
  // decoded bytes, so every PDF part's text carries "pdf" or an escape.
  const bool may_hold_pdf =
      parse->body.contains("file_id") ||
      !std::ranges::search(
           parse->body, std::string_view("pdf"),
           [](char a, char b) { return std::tolower(static_cast<unsigned char>(a)) == b; })
           .empty() ||
      parse->body.contains("\\u");
  // A large body is parsed on the parse thread, so this thread goes on
  // serving every other connection (TakeParsed hands it back); so is one
  // the request memory cannot take now, which waits there for it.
  // Route::kCountTokens always runs on the parse thread so tokenization
  // never blocks the HTTP I/O event loop.
  // Counting compressed transcription and translation samples decodes the entire clip.
  if (route != Route::kAudioTranscription && route != Route::kInspect &&
      route != Route::kCountTokens && route != Route::kGeminiCountTokens && !may_hold_pdf &&
      parse->body.size() < kParseOffThreadBytes && parse->Run(*memory_, true)) {
    OnParsed(c, *parse);
    return;
  }
  if (may_hold_pdf) {
    bool full = false;
    {
      const std::scoped_lock lock(pdf_parse_mutex_);
      if (options_.pdf_parse_queue_limit > 0 &&
          pdf_parse_in_.size() >= options_.pdf_parse_queue_limit) {
        full = true;
      } else {
        pdf_parse_in_.push_back(std::move(parse));
      }
    }
    if (full) {
      parse.reset();
      Refuse(c, Error{.status = 503,
                      .type = "server_error",
                      .message = "too many PDF documents are being parsed; retry shortly",
                      .param = {},
                      .code = "pdf_parse_busy"});
      return;
    }
    pdf_parse_ready_.notify_one();
    return;
  }
  {
    const std::scoped_lock lock(parse_mutex_);
    parse_in_.push_back(std::move(parse));
  }
  parse_ready_.notify_one();
}

void Server::TakeParsed() {
  std::vector<std::unique_ptr<Parse>> done;
  {
    const std::scoped_lock lock(parse_mutex_);
    done.swap(parse_out_);
  }
  bool large = false;
  for (const std::unique_ptr<Parse>& parse : done) {
    if (parse->local_done) {
      parse->local_done(*parse);
      continue;
    }
    large = large || parse->large;
    if (parse->channel->batch) {
      if (batch_connection_ && batch_connection_->channel == parse->channel)
        OnParsed(*batch_connection_, *parse);
      continue;
    }
    // The connection may have gone (or moved on) while its body parsed.
    if (auto it = connections_.find(parse->connection);
        it != connections_.end() && !it->second->dead && it->second->channel == parse->channel) {
      if (parse->content_type == "llmp/video-content") {
        Flush(*it->second);
      } else {
        OnParsed(*it->second, *parse);
      }
    }
  }
  done.clear();
}

std::string Server::Parse::ResolveModel(std::string_view name) const {
  if (name == "default" && !model_aliases.contains("default") &&
      std::ranges::find(models, "default", &ModelInfo::name) == models.end() &&
      !client_default_model.empty())
    name = client_default_model;
  auto target = ResolveConfiguredModelAlias(name, model_aliases);
  if (route == Route::kMessages || route == Route::kCountTokens) {
    if (const auto local = ResolveClaudeLocalAlias(models, target)) target = *local;
  }
  return target;
}

void Server::Parse::ResolveRequest() {
  if (model_resolved) return;
  parsed->model = ResolveModel(parsed->model);
  if (literal) literal->options.model = parsed->model;
  model_resolved = true;
}

void Server::ParseLoop(const std::stop_token& stop) {
  ParseWorkerLoop(stop, parse_mutex_, parse_ready_, parse_in_);
}

void Server::PdfParseLoop(const std::stop_token& stop) {
  ParseWorkerLoop(stop, pdf_parse_mutex_, pdf_parse_ready_, pdf_parse_in_);
}

void Server::ParseWorkerLoop(const std::stop_token& stop, std::mutex& in_mutex,
                             std::condition_variable_any& in_ready,
                             std::deque<std::unique_ptr<Parse>>& in_queue) {
  if (auto stack = platform::InstallThreadSignalStack(); !stack) {
    Log("the chat route's parse thread has no signal stack: " + stack.error());
  }
  base::WorkPulse parse_pulse;
  struct PulseReset {
    explicit PulseReset(base::WorkPulse* p) { base::SetThreadPulse(p); }
    ~PulseReset() { base::SetThreadPulse(nullptr); }
    PulseReset(const PulseReset&) = delete;
    PulseReset& operator=(const PulseReset&) = delete;
    PulseReset(PulseReset&&) = delete;
    PulseReset& operator=(PulseReset&&) = delete;
  } const scoped_pulse(&parse_pulse);
  // Parses the request memory cannot take now are set aside, so the bodies
  // behind them go on, and tried again only when what may let them fit
  // moves (RequestMemory::epoch: the grant grown or shrunk, a denial, room
  // now); one the driver could not grow the memory for is refused (503).
  std::deque<std::unique_ptr<Parse>> waiting;
  std::uint64_t seen = memory_->epoch();
  const auto run_count_tokens = [this, &parse_pulse](Parse& p) {
    if ((p.route != Route::kInspect && p.route != Route::kCountTokens &&
         p.route != Route::kGeminiCountTokens) ||
        !p.parsed) {
      return;
    }
    bool gone = false;
    bool stopping = false;
    bool unhealthy = false;
    {
      const std::scoped_lock lock(mutex_);
      gone = p.channel != nullptr && p.channel->gone;
      stopping = stopping_;
      unhealthy = options_.stall_fails && !watchdog_.health().healthy;
    }
    if (gone || stopping || unhealthy) {
      return;
    }
    p.ResolveRequest();
    const auto model = std::ranges::find(models_, p.parsed->model, &ModelInfo::name);
    if (model == models_.end() || !model->chat) return;
    std::uint64_t text = 0;
    for (const Message& m : p.parsed->messages) {
      text += m.content.PayloadBytes() + (m.reasoning ? m.reasoning->size() : 0);
    }
    if (p.literal && p.literal->prompt) text += p.literal->prompt->size();
    if ((model->render_bytes != 0 && text > model->render_bytes) ||
        (p.literal && model->context != 0 && p.literal->token_ids.size() > model->context)) {
      return;
    }
    p.count_tokens_started = Clock::now();
    parse_pulse.Clear();
    parse_pulse.Beat();
    if (p.route == Route::kInspect) {
      p.inspection = backend_.InspectTokens(*p.parsed, p.literal ? &*p.literal : nullptr, p.decode);
      if (*p.inspection) p.inspection_charge.Force(*memory_, (**p.inspection).capacity());
      return;
    }
    p.count_tokens_result = backend_.CountTokens(*p.parsed);
  };
  const auto hand_back = [this](std::unique_ptr<Parse> parse) {
    {
      const std::scoped_lock lock(parse_mutex_);
      parse_out_.push_back(std::move(parse));
    }
    WakeIo();
  };
  for (;;) {
    std::unique_ptr<Parse> parse;
    {
      std::unique_lock lock(in_mutex);
      const auto ready = [&in_queue] { return !in_queue.empty(); };
      if (waiting.empty()) {
        if (!in_ready.wait(lock, stop, ready)) {
          return;  // stopping
        }
      } else {
        (void)in_ready.wait_for(lock, stop, kParseRetryPoll, ready);
      }
      if (stop.stop_requested()) {
        return;
      }
      if (!in_queue.empty()) {
        parse = std::move(in_queue.front());
        in_queue.pop_front();
      }
    }
    if (parse != nullptr) {
      if (parse->local_work) {
        parse->local_work(*parse);
        hand_back(std::move(parse));
      } else if (parse->content_type == "llmp/video-content") {
        bool gone = false;
        {
          const std::scoped_lock lock(mutex_);
          gone = parse->channel == nullptr || parse->channel->gone;
        }
        if (!gone) {
          const auto now = static_cast<std::int64_t>(std::time(nullptr));
          auto content = video_jobs_.GetContentResult(parse->default_model, now, memory_.get());
          {
            const std::scoped_lock lock(mutex_);
            if (parse->channel != nullptr && !parse->channel->gone) {
              if (!content) {
                parse->channel->PutError(content.error());
              } else {
                parse->channel->PutHead(200, "video/mp4", content->size());
                if (content->shared_body) {
                  parse->channel->shared_response = std::move(content->shared_charge);
                  parse->channel->shared_raw_body = std::move(content->shared_body);
                } else {
                  parse->channel->shared_response =
                      std::make_shared<MemoryCharge>(std::move(content->charge));
                  parse->channel->shared_raw_body =
                      std::make_shared<const std::vector<std::byte>>(std::move(content->body));
                }
                parse->channel->PutEnd();
              }
            }
          }
          hand_back(std::move(parse));
        }
      } else {
        parse->denials = memory_->denials();
        if (parse->Run(*memory_, true)) {
          run_count_tokens(*parse);
          hand_back(std::move(parse));
        } else {
          waiting.push_back(std::move(parse));
        }
      }
    }
    if (!waiting.empty()) {
      // A departed client's parse waits no longer: handed back, it answers
      // no one (TakeParsed) and its body and charges are freed.
      std::vector<std::unique_ptr<Parse>> departed;
      {
        const std::scoped_lock lock(mutex_);
        for (auto it = waiting.begin(); it != waiting.end();) {
          if ((*it)->channel != nullptr && (*it)->channel->gone) {
            departed.push_back(std::move(*it));
            it = waiting.erase(it);
          } else {
            ++it;
          }
        }
      }
      for (auto& gone : departed) {
        hand_back(std::move(gone));
      }
    }
    if (const std::uint64_t epoch = memory_->epoch(); epoch != seen && !waiting.empty()) {
      seen = epoch;
      const std::uint64_t denials = memory_->denials();
      for (auto it = waiting.begin(); it != waiting.end();) {
        if ((*it)->Run(*memory_, denials == (*it)->denials)) {
          run_count_tokens(**it);
          hand_back(std::move(*it));
          it = waiting.erase(it);
        } else {
          ++it;
        }
      }
    } else if (waiting.empty()) {
      seen = memory_->epoch();
    }
  }
}

Server::Growth Server::GrowBody(Connection& c, std::size_t more) {
  const std::size_t whole = c.ws ? options_.intake.max_body : c.head_end + c.request.body_bytes;
  const std::size_t need = c.in.size() + more;
  std::size_t target = c.in.capacity();
  if (need > target) {
    target = std::min(whole, std::max({need, 2 * c.in.capacity(), kFirstBodyBytes}));
  }
  if (target > c.body.bytes() && !c.body.Add(*memory_, target - c.body.bytes())) {
    if (target > memory_->capacity() || !memory_->grows() ||
        (c.ws && c.memory_wait && memory_->denials() != c.wait_denials)) {
      if (c.ws) {
        CloseSocket(c, 1013);
        return Growth::kRefused;
      }
      c.memory_wait = false;  // refused: no longer waiting
      Refuse(c, MemoryRefusal(*memory_, target, "the request body"));
      return Growth::kRefused;
    }
    // Not now: the connection is not read until the driver grows the
    // request memory (RetryBody), its inactivity clock held meanwhile.
    if (!c.memory_wait) {
      c.memory_wait = true;
      c.wait_denials = memory_->denials();
      Watch(c);
    }
    return Growth::kWait;
  }
  if (target > c.in.capacity()) {
    if (c.ws && target < 2 * c.in.capacity()) {
      // reserve on the old string may round the last step up to double.
      std::string bounded;
      bounded.reserve(target);
      bounded.append(c.in);
      c.in.swap(bounded);
    } else
      c.in.reserve(target);
    // The library may round an allocation up: charged as it is.
    if (c.in.capacity() > c.body.bytes()) {
      c.body.Force(*memory_, c.in.capacity() - c.body.bytes());
    }
  }
  return Growth::kOk;
}

void Server::RetryBody(Connection& c) {
  if (c.dead || !c.memory_wait) {
    return;
  }
  c.inactive_by = Clock::now() + options_.request_inactivity;
  // None when the whole body (and perhaps pipelined bytes after it)
  // arrived with its head.
  const std::size_t whole = c.head_end + c.request.body_bytes;
  const std::size_t remaining = whole - std::min(whole, c.in.size());
  const bool denied = memory_->denials() != c.wait_denials;
  switch (GrowBody(c, std::min(kReadChunk, remaining))) {
    case Growth::kRefused:
      return;
    case Growth::kWait:
      if (denied) {
        // The driver could not grow the request memory for it: refused now
        // (503, to retry), not left waiting.
        c.memory_wait = false;
        Refuse(c, MemoryRefusal(*memory_, c.body.bytes() + std::min(kReadChunk, remaining),
                                "the request body"));
      }
      return;
    case Growth::kOk:
      break;
  }
  c.memory_wait = false;
  if (remaining == 0) {
    Watch(c);
    BodyArrived(c);  // it had all arrived with its head
    return;
  }
  if (c.request.expect_continue) {
    // Only when the head's wait kept it from being sent: a body that waited
    // mid-way was already told to continue.
    c.request.expect_continue = false;
    c.wbuf.append(kContinue);
    c.progress_at = Clock::now();
    Flush(c);
    if (c.dead) {
      return;
    }
  }
  Watch(c);
  OnReadable(c);
}

void Server::OnParsed(Connection& c, Parse& parse) {
  const std::shared_ptr<Channel>& channel = parse.channel;
  std::expected<ChatRequest, Error>& parsed = parse.parsed;
  std::optional<CompletionRequest>& literal = parse.literal;
  std::optional<SystemOneRequest>& systemone = parse.systemone;
  std::optional<EmbeddingRequest>& embedding = parse.embedding;
  std::optional<ImageGenerationRequest>& image_gen = parse.image_gen;
  std::optional<AudioSpeechRequest>& audio_speech = parse.audio_speech;
  std::optional<AudioTranscriptionRequest>& audio_transcription = parse.audio_transcription;
  std::optional<VideoJobRequest>& video_job = parse.video_job;
  if (!parsed) {
    Refuse(c, parsed.error());
    return;
  }
  if (channel->batch && parsed->stream) {
    Refuse(c, Refusal(400, "batch requests cannot stream"));
    return;
  }
  const auto& ignored_names = [&]() -> const std::vector<std::string>& {
    if (audio_transcription) return audio_transcription->ignored;
    if (image_gen) return image_gen->ignored;
    if (audio_speech) return audio_speech->ignored;
    if (video_job) return video_job->ignored;
    if (systemone) return systemone->ignored;
    if (embedding) return embedding->ignored;
    return parsed->ignored;
  }();
  for (const std::string& name :
       ignored_.Record(ignored_names, static_cast<std::int64_t>(std::time(nullptr)))) {
    Log(
        std::format("an unknown request field is ignored: {} (logged once; "
                    "GET /llmp/v1/ignored-fields counts them)",
                    base::Printable(name)));
  }
  if (channel->ollama != Ollama::kNone) channel->requested_model = parsed->model;
  parse.ResolveRequest();
  const auto& resolved = parsed->model;
  if (systemone) systemone->model = resolved;
  if (embedding) embedding->model = resolved;
  if (parse.rerank) parse.rerank->model = resolved;
  if (parse.moderation) parse.moderation->model = resolved;
  if (image_gen) image_gen->model = resolved;
  if (audio_speech) audio_speech->model = resolved;
  if (audio_transcription) audio_transcription->model = resolved;
  if (video_job) video_job->model = resolved;
  if (auto refusal = backend_.CheckRegistrationReady(parsed->model)) {
    if (refusal->retry_after_seconds > 0) {
      Refuse(c, refusal->error, {std::format("Retry-After: {}", refusal->retry_after_seconds)});
    } else {
      Refuse(c, refusal->error);
    }
    return;
  }
  const auto model = std::ranges::find(models_, parsed->model, &ModelInfo::name);
  if (model == models_.end()) {
    Error error = Refusal(404,
                          channel->ollama != Ollama::kNone
                              ? std::format("model '{}' not found", parsed->model)
                              : "The model does not exist or is not configured on this node",
                          "model_not_found");
    error.param = "model";
    Refuse(c, error);
    return;
  }
  const Route route = [&] {
    if (channel->ollama == Ollama::kNone && parse.route == Route::kChat && model->image)
      return Route::kChatImage;
    if ((parse.route == Route::kGeminiGenerate || parse.route == Route::kGeminiStreamGenerate) &&
        model->image) {
      return Route::kGeminiGenerateImage;
    }
    return parse.route;
  }();
  const auto& desc = server_detail::DescribeRoute(route);

  if (desc.requires_text_model && !model->chat) {
    Error error =
        Refusal(400, "This is not a text model and thus not supported by a completions endpoint",
                "model_not_supported");
    error.param = "model";
    Refuse(c, error);
    return;
  }
  if (route == Route::kVideoJob && !model->video) {
    Error error = Refusal(400, "The requested model is not a video generation pipeline",
                          "invalid_model_type");
    error.param = "model";
    Refuse(c, error);
    return;
  }
  if (route == Route::kChatImage || route == Route::kGeminiGenerateImage) {
    if (parsed->continue_assistant) {
      Refuse(c, Refusal(400, "image generation cannot continue assistant text",
                        "unsupported_content_type"));
      return;
    }
    // An image-generation model reads only the last user text prompt; media
    // parts cannot be honored, so they are refused before anything runs.
    for (const Message& m : parsed->messages) {
      if (const auto* parts = m.content.parts()) {
        for (const auto& p : *parts) {
          if (std::holds_alternative<chat::ImagePart>(p) ||
              std::holds_alternative<chat::AudioPart>(p) ||
              std::holds_alternative<chat::VideoPart>(p)) {
            Error error = Refusal(
                400, "an image generation model accepts text prompts only; media parts are refused",
                "unsupported_content_type");
            error.param = "messages";
            Refuse(c, error);
            return;
          }
        }
      }
    }
  }
  // The other pipeline routes too, before the request is queued (where it
  // would wait behind running work only to be refused) and before the
  // decision prompt is rendered for the context check below.
  if ((route == Route::kAudioSpeech && !model->speech) ||
      (route == Route::kAudioTranscription && !model->transcription) ||
      (route == Route::kSystemOne && !model->decision) ||
      (route == Route::kRerank && !model->rerank) ||
      (route == Route::kModeration && !model->moderation) ||
      (route == Route::kEmbeddings &&
       (!model->embedding ||
        (model->token_embeddings && embedding &&
         (embedding->ollama || embedding->protocol != TextProtocol::kOpenAI))))) {
    const std::string_view kind = [&]() -> std::string_view {
      if (route == Route::kAudioSpeech) return "speech synthesis";
      if (route == Route::kAudioTranscription) return "audio transcription";
      if (route == Route::kEmbeddings) return "embedding";
      if (route == Route::kRerank) return "reranking";
      if (route == Route::kModeration) return "moderation";
      return "schema decision";
    }();
    Error error = Refusal(400, std::format("The requested model is not a {} pipeline", kind),
                          "invalid_model_type");
    error.param = "model";
    Refuse(c, error);
    return;
  }
  if (embedding && !embedding->input_kinds.empty() && !model->vision) {
    auto error = Refusal(400, "model does not support image embeddings", "unsupported_modality");
    error.param = "input";
    Refuse(c, error);
    return;
  }
  if (audio_transcription) {
    const auto& req = *audio_transcription;
    if (req.translate && !model->translation) {
      auto error =
          Refusal(400, "The requested model does not support translation", "invalid_model_type");
      error.param = "model";
      Refuse(c, error);
      return;
    }
    if ((req.word_times && !model->word_times) || (req.segment_times && !model->segment_times)) {
      auto error = Refusal(400, "The requested model does not support this timestamp granularity",
                           "unsupported_parameter");
      error.param = "timestamp_granularities";
      Refuse(c, error);
      return;
    }
  }
  if (desc.requires_text_model && (!model->vision || !model->audio)) {
    // Media a model does not take: images without a vision encoder, audio
    // without an audio one (P4), video without a vision encoder (a vision
    // model whose encoder takes no video refuses it in its own intake, P5).
    for (const Message& m : parsed->messages) {
      if (const auto* parts = m.content.parts()) {
        for (const auto& p : *parts) {
          if ((std::holds_alternative<chat::ImagePart>(p) && !model->vision) ||
              (std::holds_alternative<chat::AudioPart>(p) && !model->audio) ||
              (std::holds_alternative<chat::VideoPart>(p) && !model->vision)) {
            const std::string_view kind = [&]() -> std::string_view {
              if (std::holds_alternative<chat::ImagePart>(p)) return "image";
              if (std::holds_alternative<chat::AudioPart>(p)) return "audio";
              return "video";
            }();
            Error error = Refusal(
                400,
                std::format("the conversation cannot be rendered: {} content requires a multimodal "
                            "renderer",
                            kind),
                "unsupported_content_type");
            error.param = "messages";
            Refuse(c, error);
            return;
          }
        }
      }
    }
  }
  if (literal && (literal->fim_required || literal->suffix.has_value()) && !model->fim) {
    Error error = Refusal(
        400, "This model's tokenizer does not support fill-in-the-middle (no FIM tokens found)",
        "unsupported_fim");
    error.param = "model";
    Refuse(c, error);
    return;
  }
  // A prompt that cannot fit the model's context is refused before it is
  // queued (D-102): text longer than any prompt that fits could render to
  // (the model checks the same before rendering), or more token IDs than
  // the context holds. It would otherwise hold the request memory while it
  // waits, only to be refused.
  std::uint64_t text = 0;
  for (const Message& m : parsed->messages) {
    text += m.content.PayloadBytes() + (m.reasoning ? m.reasoning->size() : 0);
  }
  if (literal && literal->prompt) {
    text += literal->prompt->size();
  }
  if (literal && literal->suffix) {
    text += literal->suffix->size();
  }
  if (literal) {
    for (const auto& f : literal->extra_files) {
      text += f.filename.size() + f.text.size();
    }
  }
  if (systemone) {
    text += RenderSystemOnePrompt(*systemone).text.size();
  }
  if ((desc.requires_text_model || systemone) &&
      ((model->render_bytes != 0 && text > model->render_bytes) ||
       (literal && model->context != 0 && literal->token_ids.size() > model->context))) {
    const std::string_view subject = [&]() -> std::string_view {
      if (systemone) return "state";
      return literal ? "prompt" : "messages";
    }();
    const std::string msg =
        (parse.route == Route::kMessages || parse.route == Route::kCountTokens)
            ? std::format(
                  "prompt is too long: this model's maximum context length is {} tokens; "
                  "reduce the length of the {}.",
                  model->context, subject)
            : std::format(
                  "This model's maximum context length is {} tokens. However, your {} "
                  "resulted in more than {} tokens. Please reduce the length of the {}.",
                  model->context, subject, model->context, subject);
    Error error = Refusal(400, msg, "context_length_exceeded");
    error.param = std::string(subject);
    Refuse(c, error);
    return;
  }
  std::vector<MemoryCharge> branch_charges;
  if (route != Route::kChat && (parsed->candidates > 1 || parsed->prediction)) {
    Refuse(c, Refusal(400, "prediction and multiple choices require a chat model"));
    return;
  }
  if (parsed->candidates > 1) {
    if (model->max_slots && parsed->candidates > model->max_slots) {
      Refuse(c, Refusal(400, "n exceeds the model slot count"));
      return;
    }
    parsed->prefix = std::make_shared<CandidatePrefix>();
    branch_charges.resize(parsed->candidates - 1);
    for (auto& charge : branch_charges) {
      if (!charge.Add(*memory_,
                      parse.request_charge.bytes() + sizeof(Pending) + sizeof(StreamEncoder))) {
        Refuse(c, Refusal(503, "insufficient request memory for candidates"));
        return;
      }
    }
    channel->candidates = std::make_unique<Channel::Candidates>();
    channel->candidates->choices.resize(parsed->candidates);
    channel->candidates->charges.resize(parsed->candidates);
    channel->candidates->encoders.resize(parsed->candidates);
  }
  // Copy the charged message trees before taking the shared I/O lock.
  std::vector<Pending> siblings(branch_charges.size());
  for (auto& sibling : siblings) sibling.request = *parsed;
  channel->keep_hint = parse.keep_seconds;
  channel->model = parsed->model;
  if (model != models_.end() && !model->artifact_id.empty()) {
    channel->artifact_id = model->artifact_id;
  }
  channel->stream = desc.allows_stream ? parsed->stream : false;
  if (route == Route::kCompletion && channel->stream) {
    channel->encoder = StreamEncoder(StreamRoute::kCompletions);
  }
  channel->queued_at = Clock::now();
  bool stopping = false;
  bool unhealthy = false;
  bool no_room = false;
  if (!desc.needs_dispatcher_slot) {
    {
      const std::scoped_lock lock(mutex_);
      stopping = stopping_;
      unhealthy = options_.stall_fails && !watchdog_.health().healthy;
    }
    if (!stopping && !unhealthy) {
      const auto started = parse.count_tokens_started != Clock::time_point{}
                               ? parse.count_tokens_started
                               : Clock::now();
      std::string body;
      std::string detail = "(token inspection)";
      if (route == Route::kInspect) {
        if (!parse.inspection) {
          Refuse(c, Refusal(503, "inspection unavailable", "server_busy"));
          return;
        }
        if (!*parse.inspection) {
          Refuse(c, parse.inspection->error());
          return;
        }
        body = std::move(**parse.inspection);
      } else {
        auto tokens =
            parse.count_tokens_result ? *parse.count_tokens_result : backend_.CountTokens(*parsed);
        if (!tokens) {
          Refuse(c, tokens.error());
          return;
        }
        detail = std::format("(count_tokens), {} tokens", *tokens);
        body = route == Route::kGeminiCountTokens
                   ? GeminiCountTokensJson(*tokens)
                   : std::format(R"({{"input_tokens":{}}})", *tokens);
      }
      MemoryCharge resp_charge = std::move(parse.inspection_charge);
      if (memory_ != nullptr && route != Route::kInspect) {
        resp_charge.Force(*memory_, body.capacity());
      }
      {
        const std::scoped_lock lock(mutex_);
        channel->PutHead(200, kJson, body.size());
        channel->body = std::move(body);
        channel->response = std::move(resp_charge);
        channel->PutEnd();
      }
      Log(std::format("request {}: {} 200 {}, {:.3f} s", channel->id, parsed->model, detail,
                      server_detail::Seconds(Clock::now() - started)));
      Flush(c);
      return;
    }
  }
  {
    const std::scoped_lock lock(mutex_);
    stopping = stopping_;
    // Unhealthy refuses only when the owner asked stalls to fail requests;
    // by default a stall is reported and requests still queue (D-102).
    unhealthy = options_.stall_fails && !watchdog_.health().healthy;
    // Queued requests hold at most all but a quarter of the request
    // memory's current grant (not what it could grow to: growth needs the
    // reclaim order to free room, and queued requests must not hold room
    // a running conversation's state may need), leaving the driver
    // headroom for the request it takes up (its rendering and tokenization
    // are charged then). The headroom is not a promise: growth beyond the
    // grant still needs the reclaim order.
    std::uint64_t queued = parse.request_charge.bytes();
    for (auto& charge : branch_charges) queued += charge.bytes();
    for (const Pending& p : queue_) {
      queued += p.charge.bytes();
    }
    // Queued video jobs keep their funded requests in the store.
    queued += video_jobs_.QueuedRequestBytes();
    const std::uint64_t grant = std::max(memory_->grant(), memory_->used());
    no_room = queued > grant - (grant / kQueueHeadroomShare);
    if (!stopping && !unhealthy && !no_room &&
        (!options_.max_queued || queue_.size() + parsed->candidates <= *options_.max_queued)) {
      if (route == Route::kVideoJob && video_job) {
        auto created = video_jobs_.CreateJob(
            std::move(*video_job), static_cast<std::int64_t>(std::time(nullptr)),
            options_.video_job_retention.count(), std::move(parse.request_charge));
        if (!created) {
          channel->PutError(created.error());
        } else {
          Pending pending;
          pending.route = Route::kVideoJob;
          pending.request.model = created->model;
          pending.video_job_id = created->id;
          // The queued entry itself (its model name and id) is charged too.
          if (memory_ != nullptr &&
              !pending.charge.Add(*memory_, sizeof(Pending) + pending.request.model.capacity() +
                                                pending.video_job_id.capacity())) {
            video_jobs_.DeleteJob(created->id);
            channel->PutError(Refusal(503,
                                      "the request memory cannot hold another queued video job",
                                      "request_memory_busy"));
          } else {
            std::string body = FormatVideoJobStatus(*created);
            MemoryCharge resp_charge;
            if (memory_ != nullptr) {
              resp_charge.Force(*memory_, body.capacity());
            }
            channel->PutHead(200, "application/json; charset=utf-8", body.size());
            channel->body = std::move(body);
            channel->response = std::move(resp_charge);
            channel->PutEnd();

            auto job_channel = std::make_shared<Channel>();
            job_channel->id = created->id;
            job_channel->model = created->model;
            job_channel->ended = false;
            job_channel->head_sent = true;
            job_channel->queued = true;
            pending.channel = job_channel;
            AdmitTierLocked(pending);
            queue_.push_back(std::move(pending));
            ++enqueued_;
            drained_.notify_all();
            ready_.Signal();
          }
        }
      } else {
        channel->queued = true;
        Pending pending;
        pending.channel = channel;
        pending.route = route;
        pending.request = std::move(*parsed);
        // Seed exactly once, before any stream yields or resumes.
        if (pending.request.continue_assistant) {
          const auto& prefix = pending.request.messages.back().content;
          if (const auto* parts = prefix.parts()) {
            for (const auto& part : *parts)
              if (const auto* piece = std::get_if<chat::TextPart>(&part))
                pending.reply.Text(piece->text);
          } else if (prefix.text()) {
            pending.reply.Text(*prefix.text());
          }
        }
        pending.literal = std::move(literal);
        AdmitTierLocked(pending);
        pending.systemone = std::move(systemone);
        pending.embedding = std::move(embedding);
        pending.rerank = std::move(parse.rerank);
        pending.moderation = std::move(parse.moderation);
        pending.image_gen = std::move(image_gen);
        pending.audio_speech = std::move(audio_speech);
        pending.audio_transcription = std::move(audio_transcription);
        pending.charge = std::move(parse.request_charge);
        pending.arrival = std::move(parse.arrival);  // tracked since it was received
        if (pending.request.candidates > 1) {
          const auto seed = pending.request.seed.value_or(
              static_cast<std::uint64_t>(Clock::now().time_since_epoch().count()));
          pending.request.seed = seed;
          for (std::uint32_t i = 0; i + 1 < pending.request.candidates; ++i) {
            auto& sibling = siblings[i];
            sibling.channel = channel;
            sibling.request.tier = pending.request.tier;
            sibling.request.choice = i;
            sibling.request.seed = seed + i;
            if (i == 0)
              sibling.arrival = std::move(pending.arrival);
            else
              sibling.request.context_compacted = false;
            sibling.charge = std::move(branch_charges[i]);
            sibling.reply = pending.reply;
            queue_.push_back(std::move(sibling));
            ++enqueued_;
          }
          pending.request.context_compacted = false;
          pending.request.choice = pending.request.candidates - 1;
          pending.request.seed = seed + pending.request.choice;
        }
        queue_.push_back(std::move(pending));
        ++enqueued_;
        // Release the in-flight speech/coop count under the same lock that made
        // the queued request visible, so a coalescing driver sees no gap.
        parse.speech_inflight.ReleaseLocked();
        parse.systemone_inflight.ReleaseLocked();
        parse.coop_inflight.ReleaseLocked();
        drained_.notify_all();  // a cohort waiting for its readers or coalesce may admit it
        ready_.Signal();
        return;
      }
    }
  }
  if (route == Route::kVideoJob && channel->ended) {
    Flush(c);
    return;
  }
  if (unhealthy && !stopping) {
    // The backend stalled and has not made progress since: nothing queued
    // now would run until it does (watchdog.h).
    Log(std::format("request {}: 503, the backend is not making progress", channel->id));
    Refuse(c, Unresponsive(), {}, false);
    return;
  }
  if (stopping) {
    Log(std::format("request {}: 503, the runtime is stopping", channel->id));
    {
      const std::scoped_lock lock(mutex_);
      channel->keep_alive = false;
    }
    Refuse(c, Refusal(503, "the runtime is stopping"), {}, false);
    return;
  }
  if (no_room) {
    Log(std::format("request {}: 503, the queued requests hold the request memory", channel->id));
    Refuse(c,
           Refusal(503,
                   "the queued requests hold all the request memory but the driver's headroom "
                   "([client] request_memory_bytes); retry",
                   "request_memory_busy"),
           {}, false);
    return;
  }
  const std::size_t most = options_.max_queued.value_or(0);
  Log(std::format("request {}: 429, {} requests queued", channel->id, most));
  Refuse(c,
         Refusal(429, std::format("{} requests are already waiting ([client] max_queued); retry "
                                  "later",
                                  most)),
         {}, false);
}

void Server::OnEvent(Connection& c, std::uint32_t events) {
  if ((events & platform::kError) != 0) {
    Drop(c);
    return;
  }
  if (c.tls && !c.tls->HandshakeDone()) {
    if ((events & (platform::kReadable | platform::kWritable)) != 0) {
      OnReadable(c);
    }
    if (c.dead) {
      return;
    }
    if (!c.tls->HandshakeDone()) {
      if ((events & (platform::kPeerClosed | platform::kHangUp)) != 0) {
        Drop(c);
      }
      return;
    }
    // Handshake completed and OnReadable already drained available input;
    // fall through to peer-close handling if needed.
  } else {
    const bool do_read =
        ((events & platform::kReadable) != 0 && !(c.tls && c.tls_read_want_write)) ||
        (c.tls && c.tls_read_want_write && (events & platform::kWritable) != 0);
    const bool do_write =
        ((events & platform::kWritable) != 0 && !(c.tls && c.tls_write_want_read)) ||
        (c.tls && c.tls_write_want_read && (events & platform::kReadable) != 0 &&
         c.pending_output());
    if (do_read) {
      OnReadable(c);
    }
    if (!c.dead && do_write) {
      Flush(c);
    }
  }
  if (!c.dead && (events & (platform::kPeerClosed | platform::kHangUp)) != 0) {
    // The peer closed its sending side. Reading states find that out from
    // recv (after taking what it sent): a request not yet whole is a
    // disconnect. A whole request's response goes on (InputClosed); a
    // connection closed both ways (a reset) ends it.
    if ((events & platform::kHangUp) != 0) {
      Drop(c);
    } else if (c.state == Connection::State::kBusy) {
      InputClosed(c);
    } else if ((c.interest & platform::kReadable) != 0 && (events & platform::kReadable) == 0) {
      OnReadable(c);
    }
  }
}

void Server::InputClosed(Connection& c) {
  if (c.ws) {
    Drop(c);
    return;
  }
  if (c.input_closed) {
    return;
  }
  c.input_closed = true;
  c.close_after = true;  // nothing more can arrive: the connection closes after this response
  if (c.channel) {
    {
      const std::scoped_lock lock(mutex_);
      Channel& ch = *c.channel;
      ch.keep_alive = false;
      // Whether the peer shut only its sending side or closed entirely looks
      // the same until something is sent: a closed socket answers with a
      // reset (an error event, a disconnect, which ends the generation). A
      // stream sends what any client parses: its start (as after `keepalive`
      // in the queue) or a comment. A non-streaming response has nothing to send
      // before its head but an interim response: a 102 on HTTP/1.1 (no 1xx
      // is safe for every client, docs/runtime-serving.md, but a client
      // that half-closes is rare). On HTTP/1.0 it runs to its end.
      if (!ch.ended && !ch.gone) {
        if (ch.stream && !ch.head_sent) {
          ch.PutStart();
        } else if (ch.stream) {
          ch.PutKeepalive();
        } else if (!ch.head_sent && !ch.http10) {
          ch.out.Append(kProcessing);
        }
      }
    }
    Flush(c);
    return;
  }
  Watch(c);
}

Clock::time_point Server::Sweep(Clock::time_point now) {
  using State = Connection::State;
  Clock::time_point next = now + std::chrono::seconds(1);
  const auto soon = [&](Clock::time_point t) { next = std::min(next, t); };
  // The backend: a stall ends the running request and refuses the queue.
  (void)video_jobs_.PruneExpired(static_cast<std::int64_t>(std::time(nullptr)));
  std::vector<std::uint64_t> expired;
  WatchBackend(now, expired);
  WatchHang(now);
  // The queue (D-102, D-042): a request that never started is refused once
  // it has waited its bound: the client's own (`llmp-max-queue-wait`), or,
  // for a non-streaming request, an owner's [client] queue_wait_seconds. By
  // default there is none and every request waits its turn, a stream held
  // by keepalives. Refused before its head, it gets a 429; a stream whose
  // head went out while it waited ends with its protocol's in-stream error.
  // No work is cancelled: the request never ran.
  std::vector<std::string> lines;  // logged once mutex_ is released
  // Each waiting stream's place, for the progress events of those that
  // asked: in the queue from 1, or 0 when set aside for another model.
  std::vector<std::pair<const Channel*, std::size_t>> places;
  {
    const std::scoped_lock lock(mutex_);
    if (const auto due = watchdog_.due()) {
      soon(*due);
    }
    std::erase_if(queue_, [&](const Pending& p) {
      Channel& ch = *p.channel;
      if (ch.interrupted) {
        ch.queued = false;
        ch.PutError(Refusal(499, "interrupted"));
        expired.push_back(ch.connection);
        return true;
      }
      if (p.started || (ch.candidates && ch.candidates->started) || p.route == Route::kVideoJob) {
        // A model-paused or reader-yielded request is already admitted.
        // Returning it to the FIFO cannot turn it into a new 429 refusal.
        return false;
      }
      std::optional<Clock::duration> wait = ch.max_queue_wait;
      const bool owner =
          !ch.stream && options_.queue_wait && (!wait || *options_.queue_wait < *wait);
      if (owner) {
        wait = *options_.queue_wait;
      }
      if (!wait) {
        return false;
      }
      if (now - ch.queued_at < *wait) {
        soon(ch.queued_at + *wait);
        return false;
      }
      ch.queued = false;
      const auto waited = std::chrono::duration_cast<std::chrono::seconds>(*wait).count();
      lines.push_back(std::format("request {}: 429 after waiting {} s in the queue ({})", ch.id,
                                  waited, owner ? "[client] queue_wait_seconds" : "its own bound"));
      ch.PutError(Refusal(
          429, owner ? "the request waited longer than [client] queue_wait_seconds behind "
                       "others; retry later"
                     : "the request waited longer than its llmp-max-queue-wait behind others; "
                       "retry later"));
      expired.push_back(ch.connection);
      return true;
    });
    OrderQueueLocked();
    for (std::size_t i = 0; i < queue_.size(); ++i) {
      if (queue_[i].channel->progress) {
        places.emplace_back(queue_[i].channel.get(), i + 1);
      }
    }
    for (const Channel* channel : suspended_) {  // set aside for another model's turn: place 0
      if (channel->progress) {
        places.emplace_back(channel, 0);
      }
    }
    std::ranges::sort(places);
  }
  for (const std::string& line : lines) {
    Log(line);
  }
  for (const std::uint64_t id : expired) {
    if (auto it = connections_.find(id); it != connections_.end()) {
      Flush(*it->second);
    }
  }
  for (auto& [id, owned] : connections_) {
    Connection& c = *owned;
    if (c.dead) {
      continue;
    }
    if (c.ws && c.memory_wait) {
      std::string tail;
      tail.swap(c.ws->deferred);
      c.idle_by = now + options_.idle_timeout;
      SocketInput(c, tail);
      c.memory_wait = !c.ws->deferred.empty();
      if (c.memory_wait) {
        soon(now + kMemoryRetry);
        continue;
      }
      if (c.dead) continue;
      Watch(c);
    }
    if (c.ws && !c.ws->closing && c.tls && c.tls->HasPending()) {
      OnReadable(c);
      if (c.dead) continue;
      soon(now);
      if (c.memory_wait) continue;
    }
    switch (c.state) {
      case State::kIdle:
        if (c.ws && !c.ws->ping_sent && now < c.idle_by) {
          auto ping_at = c.idle_by - options_.idle_timeout / 2;
          if (now >= ping_at) {
            c.ws->ping_sent = true;
            c.ws->reply = WebSocketFrame(9, {});
            Flush(c);
          } else
            soon(ping_at);
        }
        if (now >= c.idle_by) {
          if (c.ws)
            CloseSocket(c);
          else
            Drop(c);
        } else {
          soon(c.idle_by);
        }
        break;
      case State::kHead:
      case State::kBody: {
        if (c.memory_wait) {
          // Waiting for the request memory, not for the client: tried again
          // as the driver grows it (or refuses), never timed out meanwhile.
          RetryBody(c);
          soon(now + kMemoryRetry);
          break;
        }
        if (now >= c.inactive_by) {
          Refuse(c, Refusal(408, std::format("no byte of the request's {} arrived for {} s "
                                             "([client] request_inactivity_seconds)",
                                             c.state == State::kHead ? "head" : "body",
                                             std::chrono::duration_cast<std::chrono::seconds>(
                                                 options_.request_inactivity)
                                                 .count())));
        } else {
          soon(c.inactive_by);
        }
        break;
      }
      case State::kLinger:
        if (now >= c.linger_by) {
          Drop(c);
        } else {
          soon(c.linger_by);
        }
        break;
      case State::kBusy: {
        if (c.pending_output() && options_.write_inactivity) {
          // Only when configured (D-102): otherwise a client that stops
          // reading holds its own buffer, and a stream's request waits.
          if (now - c.progress_at >= *options_.write_inactivity) {
            Log("a client took no output for [client] write_inactivity_seconds; the connection "
                "is closed");
            Drop(c);
            break;
          }
          soon(c.progress_at + *options_.write_inactivity);
        }
        bool added = false;
        if (c.channel) {
          Channel& ch = *c.channel;
          const std::scoped_lock lock(mutex_);
          if (ch.stream && !ch.ended && !ch.gone) {
            if (!ch.head_sent && ch.queued) {
              // A stream that waits its turn starts now, so the client
              // sees it admitted; the wait goes on with keepalives.
              if (now >= ch.queued_at + options_.keepalive) {
                ch.PutStart();
                added = true;
                soon(now + options_.keepalive);  // its first keepalive
              } else {
                soon(ch.queued_at + options_.keepalive);
              }
            } else if (ch.head_sent) {
              // Pending bytes already keep the stream alive as soon as the
              // client reads. A paused reader must not accumulate comments
              // forever outside the generation's bounded output buffer.
              bool pending = c.pending_output() || !ch.out.empty();
              // Progress events (D-042), for a stream that asked: one at each
              // change of its state, under the keepalives' rule (none while
              // output awaits its reader; the latest state follows once it
              // reads), so their number is bounded by the queue it waited in
              // and the swaps it waited for. Looked at before the keepalive:
              // an event is traffic too, and a sweep woken by the keepalive's
              // deadline must not find the comment ahead of it every time.
              if (ch.progress && !pending) {
                // (Queued since `places` was taken: its place comes next sweep.)
                std::string state = R"({"state":"running"})";
                if (ch.queued) {
                  const auto at = std::ranges::lower_bound(
                      places, &ch, std::less<>{}, [](const auto& place) { return place.first; });
                  if (at == places.end() || at->first != &ch) {
                    state = ch.progress_sent;
                  } else if (at->second == 0) {
                    state = R"({"state":"paused"})";
                  } else {
                    state = std::format(R"({{"state":"queued","position":{}}})", at->second);
                  }
                } else if (watchdog_.health().phase == Phase::kSwap && loading_model_ == ch.model) {
                  // Its own model is being made resident (M6 P4: another
                  // model's load is not this stream's).
                  state = R"({"state":"loading"})";
                }
                if (!state.empty() && state != ch.progress_sent) {
                  ch.PutProgress(std::move(state));
                  added = true;
                  pending = true;
                }
              }
              if (!pending && now >= ch.last_out + options_.keepalive) {
                ch.PutKeepalive();
                added = true;
              }
              soon(pending ? now + options_.keepalive : ch.last_out + options_.keepalive);
            }
          }
        }
        if (added) {
          Flush(c);
        }
        break;
      }
    }
  }
  std::size_t held = 0;
  std::size_t output = 0;
  for (const auto& [id, c] : connections_) {
    if (!c->dead) {
      held +=
          c->in.capacity() + c->wbuf.capacity() + c->wchunks.capacity() + c->raw_wbuf.capacity();
      output += c->pending_output_bytes();
      const std::scoped_lock lock(mutex_);
      if (c->channel) {
        output += c->channel->out.size() + c->channel->body.size() + c->channel->raw_body.size() +
                  c->channel->audio.size();
      }
    }
  }
  held_bytes_.store(held, std::memory_order_relaxed);
  output_bytes_.store(output, std::memory_order_relaxed);
  return next;
}

void Server::Loop() {
  if (auto stack = platform::InstallThreadSignalStack(); !stack) {
    Log("the chat route's I/O thread has no signal stack: " + stack.error());
  }
  std::array<platform::ReadyEvent, 256> events{};
  Clock::time_point drain_by{};
  for (;;) {
    ApplyPendingDynamicOptions();
    ReapControlWorkers(/*all=*/false);
    const auto now = Clock::now();
    if (options_.tls &&
        (tls_reload_now_.exchange(false, std::memory_order_acq_rel) || now >= tls_reload_at_)) {
      (void)options_.tls->ReloadIfChanged();
      tls_reload_at_ = now + std::chrono::seconds(5);
    }
    if (accept_paused_until_ != Clock::time_point{} && now >= accept_paused_until_ && !draining_) {
      accept_paused_until_ = {};
      for (std::size_t i = 0; i < listeners_.size(); ++i) {
        std::ignore = loop_.Add(listeners_[i].get(), kListenerTag | i, platform::kReadable);
      }
    }
    if (!draining_) PumpBatch();
    // One bounded VAD batch globally per poll, round-robin across sockets.
    if (!draining_ && !vad_ready_.empty()) {
      auto id = vad_ready_.front();
      vad_ready_.pop_front();
      if (auto it = connections_.find(id); it != connections_.end()) {
        auto& c = *it->second;
        if (!c.dead && c.ws && !c.ws->closing && c.ws->realtime) {
          auto& rt = *c.ws->realtime;
          ProcessVad(c);
          if (!c.dead && !c.ws->closing) {
            rt.scheduled = !rt.incoming.empty() || !rt.backlog.empty();
            if (rt.scheduled) vad_ready_.push_back(id);
            Flush(c);
          }
        }
      }
    }
    Clock::time_point next = Sweep(now);
    if (!draining_ && !vad_ready_.empty()) next = now;
    if (!draining_ && !batch_pending_) next = std::min(next, batch_due_);
    if (accept_paused_until_ != Clock::time_point{}) {
      next = std::min(next, accept_paused_until_);
    }
    std::erase_if(connections_, [](const auto& entry) { return entry.second->dead; });
    if (draining_) {
      const bool busy = std::ranges::any_of(connections_, [](const auto& entry) {
        return entry.second->state == Connection::State::kBusy ||
               entry.second->state == Connection::State::kLinger;
      });
      if (!busy || now >= drain_by) {
        for (auto& [id, c] : connections_) {
          Drop(*c);
        }
        connections_.clear();
        return;
      }
      next = std::min(next, drain_by);
    }
    const auto wait = std::chrono::ceil<std::chrono::milliseconds>(next - Clock::now());
    const auto n = loop_.Wait(
        events, std::chrono::milliseconds(std::clamp<std::int64_t>(wait.count(), 0, 1000)));
    if (!n) {
      if (n.error() == std::errc::interrupted) {
        continue;
      }
      Log(std::format("the chat route's event loop failed: {}", n.error().value()));
      return;
    }
    for (std::size_t i = 0; i < *n; ++i) {
      const std::uint64_t tag = events[i].tag;
      const std::uint32_t flags = events[i].ready;
      if (tag == kStopTag) {
        stop_.Drain();
        if (!draining_) {
          draining_ = true;
          drain_by = Clock::now() + kDrain;
          for (const http::Fd& l : listeners_) {
            loop_.Remove(l.get());
          }
          for (auto& worker : advertisements_) worker.request_stop();
          advertisements_.clear();
          listeners_.clear();
          for (auto& [id, c] : connections_) {
            if (c->ws && c->state == Connection::State::kIdle)
              CloseSocket(*c);
            else if (c->state != Connection::State::kBusy) {
              Drop(*c);
            }
          }
        }
      } else if (tag == kWakeTag) {
        io_wake_.Drain();
        TakeParsed();
        std::vector<std::uint64_t> dirty;
        {
          const std::scoped_lock lock(mutex_);
          dirty.swap(dirty_);
          for (const std::uint64_t id : dirty) {
            if (auto it = connections_.find(id); it != connections_.end() && it->second->channel) {
              it->second->channel->dirty = false;
            }
          }
        }
        for (const std::uint64_t id : dirty) {
          if (auto it = connections_.find(id); it != connections_.end()) {
            Flush(*it->second);
          }
        }
      } else if ((tag & kListenerTag) != 0 && tag < kStopTag) {
        if (!draining_) {
          AcceptAll(static_cast<std::size_t>(tag & ~kListenerTag));
        }
      } else if (auto it = connections_.find(tag); it != connections_.end()) {
        OnEvent(*it->second, flags);
      }
    }
  }
}

}  // namespace llmp::runtime::api
