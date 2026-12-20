// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include <arpa/inet.h>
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

std::optional<std::string_view> ExtractBearerToken(const http::Request& request) {
  const std::string* auth = request.Find("authorization");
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

// Validates inference API-key credentials when configured (D-045).
// Constant-time comparison; never logs or echoes credentials.
std::optional<Error> ValidateInferenceAuth(const http::Request& request,
                                           std::span<const std::string> api_keys) {
  if (api_keys.empty()) return std::nullopt;
  const auto unauthorized = [](std::string msg) {
    return Error{.status = 401,
                 .type = "authentication_error",
                 .message = std::move(msg),
                 .param = {},
                 .code = "invalid_api_key"};
  };
  if (CountHeader(request, "authorization") > 1 || CountHeader(request, "x-api-key") > 1) {
    return unauthorized("duplicate authentication headers are not allowed");
  }
  const auto bearer = ExtractBearerToken(request);
  const auto x_key = ExtractXApiKey(request);
  if (!bearer && !x_key) {
    return unauthorized("missing API key");
  }
  if (bearer && x_key) {
    const bool bearer_ok = ConstantTimeKeyValid(*bearer, api_keys);
    const bool x_key_ok = ConstantTimeKeyValid(*x_key, api_keys);
    const base::Sha256Digest b_dig = base::Sha256().Update(*bearer).Finish();
    const base::Sha256Digest x_dig = base::Sha256().Update(*x_key).Finish();
    if (!bearer_ok || !x_key_ok || !ConstantTimeDigestEqual(b_dig, x_dig)) {
      return unauthorized("invalid or mismatched API credentials");
    }
    return std::nullopt;
  }
  const std::string_view presented = bearer ? *bearer : *x_key;
  if (!ConstantTimeKeyValid(presented, api_keys)) {
    return unauthorized("invalid API key");
  }
  return std::nullopt;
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

}  // namespace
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

void Server::Drop(Connection& c) {
  if (c.dead) {
    return;
  }
  c.head_reading.Reset();
  c.speech_inflight.Reset();
  c.systemone_inflight.Reset();
  c.coop_inflight.Reset();
  {
    const std::scoped_lock lock(mutex_);
    if (c.channel) {
      c.channel->gone = true;
      drained_.notify_all();  // a paused stream or coalescing speech batch no longer waits for it
      if (c.channel->queued) {
        c.channel->queued = false;
        std::erase_if(queue_, [&](const Pending& p) { return p.channel == c.channel; });
      }
      if (c.channel->parked) {
        c.channel->parked = false;
        std::erase_if(parked_, [&](const Pending& p) { return p.channel == c.channel; });
      }
      Release(c.channel->body);
      std::vector<std::byte>().swap(c.channel->raw_body);
      c.channel->shared_raw_body.reset();
      c.channel->response.Reset();
      c.channel->shared_response.reset();
      c.channel->out.Clear();
      c.channel->unread.Reset();
    }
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
      bool ended = false;
      bool gone = false;
      bool keep_alive = false;
      {
        const std::scoped_lock lock(mutex_);
        c.response.Reset();
        c.shared_response.reset();
        if (c.channel) {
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
      if (c.wbuf_size() == 0) {
        if (c.channel && ended && c.state == Connection::State::kBusy) {
          // The response is out.
          c.channel.reset();
          if (keep_alive && !c.close_after && !draining_) {
            c.state = Connection::State::kIdle;
            Release(c.in);
            c.body.Reset();  // a refused request's body, or one no route read
            c.head_end = 0;
            c.request = {};
            c.idle_by = Clock::now() + options_.idle_timeout;
            if (c.tls && c.tls->HasPending()) {
              OnReadable(c);
              return;
            }
          } else {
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
      auto request = http::ParseHead(std::string_view(c.in).substr(0, **end), limits);
      if (!request) {
        Refuse(c, Refusal(request.error().status, request.error().message));
        return;
      }
      c.head_end = **end;
      c.request = std::move(*request);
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
  if (request.path == "/" || request.path == "/healthz" || request.path == "/readyz") {
    if (request.method != "GET" && request.method != "HEAD") {
      return method_not_allowed("GET, HEAD");
    }
    return std::nullopt;
  }
  if (request.path == "/api/version" || request.path == "/llmp/v1/discovery") {
    if (request.method != "GET") {
      return method_not_allowed("GET");
    }
    return std::nullopt;
  }
  // Inference API-key auth (D-045, D-014): optional by default; enforced when
  // configured on all inference, catalog, and local control routes.
  if (auto auth_err = ValidateInferenceAuth(request, options_.api_keys)) {
    return refuse(std::move(*auth_err), {"WWW-Authenticate: Bearer"});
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
      request.path == "/api/tags") {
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
  if (request.path == "/sdapi/v1/sd-models") {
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
  if (request.path != "/v1/chat/completions" && request.path != "/v1/completions" &&
      request.path != "/v1/fim/completions" && request.path != "/infill" &&
      request.path != "/v1/messages" && request.path != "/v1/messages/count_tokens" &&
      request.path != "/v1/responses" && request.path != "/v1/systemone" &&
      request.path != "/v1/embeddings" && request.path != "/v1/images/generations" &&
      request.path != "/v1/images/edits" && request.path != "/v1/audio/speech" &&
      request.path != "/v1/audio/transcriptions" && request.path != "/sdapi/v1/txt2img" &&
      request.path != "/sdapi/v1/img2img" && request.path != "/v1/videos") {
    return refuse(Refusal(404,
                          "no such route; this runtime serves /v1/chat/completions, "
                          "/v1/completions, /v1/messages, /v1/responses, /v1/systemone, "
                          "/v1/embeddings, /v1/images/generations, "
                          "/v1/images/edits, /v1/audio/speech, /v1/audio/transcriptions, "
                          "/sdapi/v1/txt2img, /sdapi/v1/img2img, /v1/videos and /v1/models"));
  }
  if (request.method != "POST") {
    return method_not_allowed("POST");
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
  if (request.path == "/v1/audio/transcriptions") {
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
  if (std::optional<HeadRefusal> refused = Screen(c, request)) {
    Refuse(c, refused->error, std::move(refused->extra));
    return;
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
    constexpr std::string_view kRunning = "llmpalooza is running";
    {
      const std::scoped_lock lock(mutex_);
      channel->PutHead(200, "text/plain; charset=utf-8", kRunning.size());
      if (request.method != "HEAD") {
        channel->PutBody(kRunning);
      }
      channel->PutEnd();
    }
    Flush(c);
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
    const auto it = std::ranges::find(models_, name, &ModelInfo::name);
    if (it == models_.end()) {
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
  if (request.path == "/llmp/v1/discovery") {
    DiscoveryInfo info;
    info.product_version = base::GetBuildInfo().version;
    info.inference_version = surface::kInferenceVersion;
    info.reasoning_signature_version = surface::kReasoningSignatureVersion;
    info.auth_required = !options_.api_keys.empty();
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
    answer(anthropic_client ? AnthropicModelsJson(models_, created_, limit)
                            : ModelsJson(models_, created_));
    return;
  }
  if (request.path.starts_with("/v1/models/")) {
    const std::string_view id = std::string_view(request.path).substr(11);
    const auto it = std::ranges::find(models_, id, &ModelInfo::name);
    if (it == models_.end()) {
      Refuse(c, Refusal(404, "The model does not exist", "model_not_found"));
      return;
    }
    answer(anthropic_client ? AnthropicModelJson(*it, created_) : ModelJson(*it, created_));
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
  if (const auto gem = MatchGeminiPath(request.path)) {
    parse->gemini_model = std::string(gem->model);
  }
  if (const std::string* ct = request.Find("content-type")) {
    parse->content_type = *ct;
  }
  parse->principal_scope = PrincipalScope(request);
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
  parse->takes_images = [this](std::string_view name) {
    const auto it = std::ranges::find(models_, name, &ModelInfo::name);
    return it != models_.end() && it->vision;
  };
  // A PDF's extraction runs a child process for as long as the document
  // takes: off the I/O thread, whatever the body's size.
  // (JSON escapes can spell "pdf" differently, so a body with any \u escape
  // goes there too.) The rule is complete because IsPdfDocument decides from
  // the media type, filename and title alone and never sniffs "%PDF-" in the
  // decoded bytes, so every PDF part's text carries "pdf" or an escape.
  const bool may_hold_pdf =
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
  if (route != Route::kCountTokens && route != Route::kGeminiCountTokens && !may_hold_pdf &&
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
    large = large || parse->large;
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
    if ((p.route != Route::kCountTokens && p.route != Route::kGeminiCountTokens) || !p.parsed) {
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
    const auto model = std::ranges::find(models_, p.parsed->model, &ModelInfo::name);
    if (model == models_.end() || !model->chat) {
      return;
    }
    std::uint64_t text = 0;
    for (const Message& m : p.parsed->messages) {
      text += m.content.PayloadBytes() + (m.reasoning ? m.reasoning->size() : 0);
    }
    if (model->render_bytes != 0 && text > model->render_bytes) {
      return;
    }
    p.count_tokens_started = Clock::now();
    parse_pulse.Clear();
    parse_pulse.Beat();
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
      if (parse->content_type == "llmp/video-content") {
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
  const std::size_t whole = c.head_end + c.request.body_bytes;
  const std::size_t need = c.in.size() + more;
  std::size_t target = c.in.capacity();
  if (need > target) {
    target = std::min(whole, std::max({need, 2 * c.in.capacity(), kFirstBodyBytes}));
  }
  if (target > c.body.bytes() && !c.body.Add(*memory_, target - c.body.bytes())) {
    if (target > memory_->capacity() || !memory_->grows()) {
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
    Error error = Refusal(404, "The model does not exist or is not configured on this node",
                          "model_not_found");
    error.param = "model";
    Refuse(c, error);
    return;
  }
  const Route route = [&] {
    if (parse.route == Route::kChat && model->image) return Route::kChatImage;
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
      (route == Route::kEmbeddings && !model->embedding)) {
    const std::string_view kind = [&]() -> std::string_view {
      if (route == Route::kAudioSpeech) return "speech synthesis";
      if (route == Route::kAudioTranscription) return "audio transcription";
      if (route == Route::kEmbeddings) return "embedding";
      return "schema decision";
    }();
    Error error = Refusal(400, std::format("The requested model is not a {} pipeline", kind),
                          "invalid_model_type");
    error.param = "model";
    Refuse(c, error);
    return;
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
      auto tokens =
          parse.count_tokens_result ? *parse.count_tokens_result : backend_.CountTokens(*parsed);
      if (!tokens) {
        Refuse(c, tokens.error());
        return;
      }
      std::string body = route == Route::kGeminiCountTokens
                             ? GeminiCountTokensJson(*tokens)
                             : std::format(R"({{"input_tokens":{}}})", *tokens);
      MemoryCharge resp_charge;
      if (memory_ != nullptr) {
        resp_charge.Force(*memory_, body.capacity());
      }
      {
        const std::scoped_lock lock(mutex_);
        channel->PutHead(200, kJson, body.size());
        channel->body = std::move(body);
        channel->response = std::move(resp_charge);
        channel->PutEnd();
      }
      Log(std::format("request {}: {} 200 (count_tokens), {} tokens, {:.3f} s", channel->id,
                      parsed->model, *tokens, server_detail::Seconds(Clock::now() - started)));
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
    for (const Pending& p : queue_) {
      queued += p.charge.bytes();
    }
    // Queued video jobs keep their funded requests in the store.
    queued += video_jobs_.QueuedRequestBytes();
    const std::uint64_t grant = std::max(memory_->grant(), memory_->used());
    no_room = queued > grant - (grant / kQueueHeadroomShare);
    if (!stopping && !unhealthy && !no_room &&
        (!options_.max_queued || queue_.size() < *options_.max_queued)) {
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
        pending.literal = std::move(literal);
        pending.systemone = std::move(systemone);
        pending.embedding = std::move(embedding);
        pending.image_gen = std::move(image_gen);
        pending.audio_speech = std::move(audio_speech);
        pending.audio_transcription = std::move(audio_transcription);
        pending.charge = std::move(parse.request_charge);
        pending.arrival = std::move(parse.arrival);  // tracked since it was received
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
      if (p.started || p.route == Route::kVideoJob) {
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
    switch (c.state) {
      case State::kIdle:
        if (now >= c.idle_by) {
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
        output += c->channel->out.size() + c->channel->body.size() + c->channel->raw_body.size();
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
    const auto now = Clock::now();
    if (options_.tls && now >= tls_reload_at_) {
      (void)options_.tls->ReloadIfChanged();
      tls_reload_at_ = now + std::chrono::seconds(5);
    }
    if (accept_paused_until_ != Clock::time_point{} && now >= accept_paused_until_ && !draining_) {
      accept_paused_until_ = {};
      for (std::size_t i = 0; i < listeners_.size(); ++i) {
        std::ignore = loop_.Add(listeners_[i].get(), kListenerTag | i, platform::kReadable);
      }
    }
    Clock::time_point next = Sweep(now);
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
          listeners_.clear();
          for (auto& [id, c] : connections_) {
            if (c->state != Connection::State::kBusy) {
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
