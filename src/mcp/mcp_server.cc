// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "mcp/mcp_server.h"

#include <arpa/inet.h>
#include <curl/curl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

#include "base/json.h"
#include "platform/sockets.h"

namespace llmp::mcp {
namespace {

constexpr std::size_t kMaxHeaderBytes = std::size_t{64} << 10U;
constexpr std::size_t kMaxRequestBodyBytes = std::size_t{64} << 20U;
constexpr std::size_t kMaxUpstreamBodyBytes = std::size_t{64} << 20U;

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

std::string LowerAscii(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (char ch : s) {
    out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
  }
  return out;
}

bool HasControlChars(std::string_view s, bool allow_space = true) {
  return std::ranges::any_of(s, [allow_space](char ch) {
    const auto c = static_cast<unsigned char>(ch);
    return c < 0x20 || c == 0x7F || (!allow_space && c == ' ');
  });
}

bool IsLoopbackSockaddr(const sockaddr* sa) {
  if (sa == nullptr) return false;
  if (sa->sa_family == AF_INET) {
    const auto* sin = reinterpret_cast<const sockaddr_in*>(sa);
    return (ntohl(sin->sin_addr.s_addr) & 0xFF000000U) == 0x7F000000U;
  }
  if (sa->sa_family == AF_INET6) {
    const auto* sin6 = reinterpret_cast<const sockaddr_in6*>(sa);
    if (IN6_IS_ADDR_LOOPBACK(&sin6->sin6_addr)) return true;
    if (IN6_IS_ADDR_V4MAPPED(&sin6->sin6_addr)) {
      return sin6->sin6_addr.s6_addr[12] == 127;
    }
  }
  return false;
}

bool IsLoopbackHost(std::string_view host) {
  if (LowerAscii(host) == "localhost") return true;
  const std::string host_str(host);
  in_addr addr4{};
  if (::inet_pton(AF_INET, host_str.c_str(), &addr4) == 1) {
    return (ntohl(addr4.s_addr) & 0xFF000000U) == 0x7F000000U;
  }
  in6_addr addr6{};
  if (::inet_pton(AF_INET6, host_str.c_str(), &addr6) == 1) {
    if (IN6_IS_ADDR_LOOPBACK(&addr6)) return true;
    if (IN6_IS_ADDR_V4MAPPED(&addr6)) {
      return addr6.s6_addr[12] == 127;
    }
  }
  return false;
}

std::string MakeRandomToken(std::string_view prefix) {
  std::array<std::byte, 16> raw{};
  (void)platform::FillRandom(raw);
  static constexpr char kHex[] = "0123456789abcdef";
  std::string id(prefix);
  id.reserve(prefix.size() + 32);
  for (std::byte b : raw) {
    const auto v = static_cast<unsigned int>(b);
    id.push_back(kHex[(v >> 4U) & 0x0FU]);
    id.push_back(kHex[v & 0x0FU]);
  }
  return id;
}

struct CurlWriteState {
  std::string body;
  std::string sse_buf;
  bool stream_sse = false;
  bool overflow = false;
  const std::function<void(std::string_view)>* on_sse_line = nullptr;
};

std::size_t CurlWriteCallback(char* ptr, std::size_t size, std::size_t nmemb, void* userdata) {
  auto* st = static_cast<CurlWriteState*>(userdata);
  const std::size_t bytes = size * nmemb;
  if (st->body.size() + bytes > kMaxUpstreamBodyBytes) {
    st->overflow = true;
    return 0;
  }
  if (st->stream_sse && st->on_sse_line != nullptr && *st->on_sse_line) {
    st->sse_buf.append(ptr, bytes);
    std::size_t pos = 0;
    while (true) {
      const std::size_t nl = st->sse_buf.find('\n', pos);
      if (nl == std::string::npos) break;
      std::string_view line(st->sse_buf.data() + pos, nl - pos);
      if (line.ends_with('\r')) line.remove_suffix(1);
      if (line.starts_with("data:")) {
        std::string_view payload = line.substr(5);
        while (!payload.empty() && payload.front() == ' ') payload.remove_prefix(1);
        (*st->on_sse_line)(payload);
      }
      pos = nl + 1;
    }
    if (pos > 0) {
      st->sse_buf.erase(0, pos);
    }
  }
  st->body.append(ptr, bytes);
  return bytes;
}

std::size_t CurlHeaderCallback(char* buffer, std::size_t size, std::size_t nitems, void* userdata) {
  auto* headers = static_cast<std::unordered_map<std::string, std::string>*>(userdata);
  const std::size_t bytes = size * nitems;
  std::string_view line(buffer, bytes);
  const std::size_t colon = line.find(':');
  if (colon != std::string_view::npos) {
    const std::string name = LowerAscii(TrimOws(line.substr(0, colon)));
    const std::string value(TrimOws(line.substr(colon + 1)));
    if (!name.empty()) {
      (*headers)[name] = value;
    }
  }
  return bytes;
}

bool SendAll(int fd, std::string_view data) {
  std::size_t sent = 0;
  while (sent < data.size()) {
    const ssize_t n =
        platform::SendNoSignal(fd, data.data() + sent, data.size() - sent, /*wait=*/true);
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (n == 0) return false;
    sent += static_cast<std::size_t>(n);
  }
  return true;
}

struct ParsedHttpRequest {
  std::string method;
  std::string target;
  std::string path;
  std::unordered_map<std::string, std::string> headers;
  std::string body;

  std::string_view FindHeader(std::string_view lower_name) const {
    auto it = headers.find(std::string(lower_name));
    if (it == headers.end()) return {};
    return it->second;
  }
};

std::expected<std::optional<ParsedHttpRequest>, std::pair<int, std::string>> ReadHttpRequest(
    int fd) {
  std::string buf;
  buf.reserve(4096);
  std::array<char, 8192> chunk{};
  std::size_t head_end = std::string::npos;

  while (head_end == std::string::npos) {
    const ssize_t n = ::recv(fd, chunk.data(), chunk.size(), 0);
    if (n < 0) {
      if (errno == EINTR) continue;
      return std::unexpected(std::pair{400, std::string("socket read failed")});
    }
    if (n == 0) {
      return std::optional<ParsedHttpRequest>{std::nullopt};
    }
    buf.append(chunk.data(), static_cast<std::size_t>(n));
    head_end = buf.find("\r\n\r\n");
    if (head_end == std::string::npos && buf.size() > kMaxHeaderBytes) {
      return std::unexpected(std::pair{431, std::string("request headers too large")});
    }
  }

  std::string_view head(buf.data(), head_end);
  ParsedHttpRequest req;

  const std::size_t req_line_end = head.find("\r\n");
  const std::string_view req_line =
      req_line_end == std::string_view::npos ? head : head.substr(0, req_line_end);
  const std::size_t sp1 = req_line.find(' ');
  const std::size_t sp2 = sp1 == std::string_view::npos ? std::string_view::npos
                                                        : req_line.find(' ', sp1 + 1);
  if (sp1 == std::string_view::npos || sp2 == std::string_view::npos) {
    return std::unexpected(std::pair{400, std::string("malformed HTTP request line")});
  }
  req.method = std::string(req_line.substr(0, sp1));
  req.target = std::string(req_line.substr(sp1 + 1, sp2 - sp1 - 1));
  const std::size_t qpos = req.target.find_first_of("?#");
  req.path = qpos == std::string::npos ? req.target : req.target.substr(0, qpos);

  std::size_t pos = req_line_end == std::string_view::npos ? head.size() : req_line_end + 2;
  std::size_t content_length = 0;
  bool is_chunked = false;
  while (pos < head.size()) {
    const std::size_t nl = head.find("\r\n", pos);
    const std::string_view line =
        nl == std::string_view::npos ? head.substr(pos) : head.substr(pos, nl - pos);
    pos = nl == std::string_view::npos ? head.size() : nl + 2;
    if (line.empty()) continue;
    const std::size_t colon = line.find(':');
    if (colon == std::string_view::npos) {
      return std::unexpected(std::pair{400, std::string("malformed HTTP header")});
    }
    const std::string name = LowerAscii(TrimOws(line.substr(0, colon)));
    const std::string value(TrimOws(line.substr(colon + 1)));
    if (name == "content-length") {
      auto [ptr, ec] = std::from_chars(value.data(), value.data() + value.size(), content_length);
      if (ec != std::errc{} || ptr != value.data() + value.size()) {
        return std::unexpected(std::pair{400, std::string("invalid Content-Length")});
      }
      if (content_length > kMaxRequestBodyBytes) {
        return std::unexpected(std::pair{413, std::string("request body too large")});
      }
    } else if (name == "transfer-encoding") {
      if (LowerAscii(value).find("chunked") != std::string::npos) {
        is_chunked = true;
      }
    }
    req.headers[name] = value;
  }

  std::string body_raw = buf.substr(head_end + 4);
  if (is_chunked) {
    // Simple chunked reader for streaming clients.
    while (true) {
      std::string decoded;
      std::size_t bpos = 0;
      bool done = false;
      bool need_more = false;
      while (bpos < body_raw.size()) {
        const std::size_t nl = body_raw.find("\r\n", bpos);
        if (nl == std::string::npos) {
          need_more = true;
          break;
        }
        std::string_view sz_line = TrimOws(std::string_view(body_raw).substr(bpos, nl - bpos));
        if (auto semi = sz_line.find(';'); semi != std::string_view::npos) {
          sz_line = TrimOws(sz_line.substr(0, semi));
        }
        std::size_t csz = 0;
        auto [p, ec] = std::from_chars(sz_line.data(), sz_line.data() + sz_line.size(), csz, 16);
        if (ec != std::errc{} || p != sz_line.data() + sz_line.size()) {
          return std::unexpected(std::pair{400, std::string("invalid chunk size")});
        }
        bpos = nl + 2;
        if (csz == 0) {
          done = true;
          break;
        }
        if (csz > kMaxRequestBodyBytes || decoded.size() > kMaxRequestBodyBytes - csz) {
          return std::unexpected(std::pair{413, std::string("chunked request body too large")});
        }
        if (body_raw.size() - bpos < csz + 2) {
          need_more = true;
          break;
        }
        if (body_raw[bpos + csz] != '\r' || body_raw[bpos + csz + 1] != '\n') {
          return std::unexpected(std::pair{400, std::string("malformed chunk terminator")});
        }
        decoded.append(body_raw, bpos, csz);
        bpos += csz + 2;
      }
      if (done) {
        req.body = std::move(decoded);
        break;
      }
      if (need_more) {
        const ssize_t n = ::recv(fd, chunk.data(), chunk.size(), 0);
        if (n <= 0) {
          return std::unexpected(std::pair{400, std::string("truncated chunked request body")});
        }
        body_raw.append(chunk.data(), static_cast<std::size_t>(n));
        if (body_raw.size() > kMaxRequestBodyBytes + 65536) {
          return std::unexpected(std::pair{413, std::string("chunked request body too large")});
        }
      }
    }
  } else {
    while (body_raw.size() < content_length) {
      const ssize_t n = ::recv(fd, chunk.data(), chunk.size(), 0);
      if (n < 0) {
        if (errno == EINTR) continue;
        return std::unexpected(std::pair{400, std::string("socket read failed")});
      }
      if (n == 0) {
        return std::unexpected(std::pair{400, std::string("truncated request body")});
      }
      body_raw.append(chunk.data(), static_cast<std::size_t>(n));
    }
    if (body_raw.size() > content_length) {
      body_raw.resize(content_length);
    }
    req.body = std::move(body_raw);
  }
  return req;
}

void SendHttpResponse(int fd, int status, std::string_view reason, std::string_view content_type,
                      std::string_view body, std::string_view session_id = {}) {
  std::string hdr = std::format(
      "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n",
      status, reason, content_type, body.size());
  if (!session_id.empty()) {
    hdr += std::format("Mcp-Session-Id: {}\r\n", session_id);
  }
  hdr += "\r\n";
  (void)SendAll(fd, hdr);
  if (!body.empty()) {
    (void)SendAll(fd, body);
  }
}

void SendSseEvent(int fd, std::string_view json_payload) {
  const std::string frame = std::format("event: message\ndata: {}\n\n", json_payload);
  (void)SendAll(fd, frame);
}

std::string MakeProgressNotification(std::string_view token_json, double progress,
                                     std::optional<double> total, std::string_view message) {
  std::string out = std::format(
      R"({{"jsonrpc":"2.0","method":"notifications/progress","params":{{"progressToken":{},"progress":{:.2f})",
      token_json, progress);
  if (total.has_value()) {
    out += std::format(",\"total\":{:.2f}", *total);
  }
  if (!message.empty()) {
    out += ",\"message\":";
    base::json::AppendQuoted(message, out);
  }
  out += "}}";
  return out;
}

std::string ExtractProgressTokenRaw(std::string_view body) {
  auto doc = base::json::Parse(body);
  if (!doc || !doc->root().is_object()) return {};
  auto params = doc->root().find("params");
  if (!params || !params->is_object()) return {};
  auto meta = params->find("_meta");
  if (!meta || !meta->is_object()) return {};
  auto tok = meta->find("progressToken");
  if (!tok) return {};
  if (tok->is_string()) {
    std::string q;
    base::json::AppendQuoted(tok->string(), q);
    return q;
  }
  if (tok->is_number()) {
    return std::string(tok->number());
  }
  return {};
}

bool IsInitializeRequest(std::string_view body) {
  auto doc = base::json::Parse(body);
  if (!doc || !doc->root().is_object()) return false;
  auto m = doc->root().find("method");
  return m && m->is_string() && m->string() == "initialize";
}

}  // namespace

std::string_view TrimOws(std::string_view s) {
  while (!s.empty() &&
         (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) {
    s.remove_prefix(1);
  }
  while (!s.empty() &&
         (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
    s.remove_suffix(1);
  }
  return s;
}

std::expected<std::pair<std::string, std::uint16_t>, std::string> ParseListenAddress(
    std::string_view addr) {
  if (addr.empty()) {
    return std::unexpected("listen address must not be empty");
  }
  std::string host;
  std::string_view port_str;
  if (addr.starts_with('[')) {
    const std::size_t close = addr.find(']');
    if (close == std::string_view::npos || close + 1 >= addr.size() || addr[close + 1] != ':') {
      return std::unexpected("malformed IPv6 listen address; expected [host]:port");
    }
    host = std::string(addr.substr(1, close - 1));
    port_str = addr.substr(close + 2);
  } else {
    const std::size_t colon = addr.rfind(':');
    if (colon == std::string_view::npos) {
      return std::unexpected("malformed listen address; expected host:port");
    }
    host = std::string(addr.substr(0, colon));
    port_str = addr.substr(colon + 1);
  }
  if (host.empty() || port_str.empty()) {
    return std::unexpected("listen host and port must not be empty");
  }
  if (!IsLoopbackHost(host)) {
    return std::unexpected(
        "listen address must be a loopback address (e.g. 127.0.0.1, ::1, or localhost)");
  }
  std::uint32_t port = 0;
  auto [ptr, ec] = std::from_chars(port_str.data(), port_str.data() + port_str.size(), port);
  if (ec != std::errc{} || ptr != port_str.data() + port_str.size() || port > 65535) {
    return std::unexpected("listen port must be an integer between 0 and 65535");
  }
  return std::pair{std::move(host), static_cast<std::uint16_t>(port)};
}

std::expected<UpstreamResponse, std::string> CurlUpstreamTransport(
    const McpServerOptions& options, const UpstreamRequest& req) {
  EnsureCurlInit();
  if (HasControlChars(req.method, false) || HasControlChars(req.path, false) ||
      HasControlChars(options.upstream_url, false) || HasControlChars(req.content_type, true)) {
    return std::unexpected("upstream HTTP request contains control characters");
  }

  std::string base = options.upstream_url;
  while (base.size() > 1 && base.ends_with('/')) base.pop_back();
  std::string url = base;
  if (!req.path.starts_with('/')) url.push_back('/');
  url.append(req.path);

  CurlHandle curl(curl_easy_init());
  if (!curl) {
    return std::unexpected("curl_easy_init failed");
  }

  CurlSlist headers;
  if (!req.content_type.empty()) {
    const std::string h = std::format("Content-Type: {}", req.content_type);
    headers.reset(curl_slist_append(headers.release(), h.c_str()));
  }
  for (const auto& [name, value] : req.headers) {
    if (HasControlChars(name, false) || HasControlChars(value, true)) {
      return std::unexpected("upstream header contains control characters");
    }
    const std::string h = std::format("{}: {}", name, value);
    headers.reset(curl_slist_append(headers.release(), h.c_str()));
  }
  if (req.stream_sse) {
    headers.reset(curl_slist_append(headers.release(), "Accept: text/event-stream"));
  }

  CurlWriteState write_state;
  write_state.stream_sse = req.stream_sse;
  write_state.on_sse_line = &req.on_sse_line;
  std::unordered_map<std::string, std::string> resp_headers;
  std::array<char, CURL_ERROR_SIZE> errbuf{};

  curl_easy_setopt(curl.get(), CURLOPT_URL, url.c_str());
  curl_easy_setopt(curl.get(), CURLOPT_PROTOCOLS_STR, "http,https");
  curl_easy_setopt(curl.get(), CURLOPT_REDIR_PROTOCOLS_STR, "http,https");
  curl_easy_setopt(curl.get(), CURLOPT_CUSTOMREQUEST, req.method.c_str());
  if (!req.body.empty() || req.method == "POST" || req.method == "PUT") {
    curl_easy_setopt(curl.get(), CURLOPT_POSTFIELDS, req.body.data());
    curl_easy_setopt(curl.get(), CURLOPT_POSTFIELDSIZE_LARGE,
                     static_cast<curl_off_t>(req.body.size()));
  }
  if (headers) {
    curl_easy_setopt(curl.get(), CURLOPT_HTTPHEADER, headers.get());
  }
  curl_easy_setopt(curl.get(), CURLOPT_USERAGENT, "llmp-mcp/1");
  curl_easy_setopt(curl.get(), CURLOPT_NOSIGNAL, 1L);
  curl_easy_setopt(curl.get(), CURLOPT_CONNECTTIMEOUT, 15L);
  if (options.timeout_seconds > 0) {
    curl_easy_setopt(curl.get(), CURLOPT_TIMEOUT, static_cast<long>(options.timeout_seconds));
  }
  if (!options.ca_cert_path.empty()) {
    curl_easy_setopt(curl.get(), CURLOPT_CAINFO, options.ca_cert_path.c_str());
  }
  curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION, CurlWriteCallback);
  curl_easy_setopt(curl.get(), CURLOPT_WRITEDATA, &write_state);
  curl_easy_setopt(curl.get(), CURLOPT_HEADERFUNCTION, CurlHeaderCallback);
  curl_easy_setopt(curl.get(), CURLOPT_HEADERDATA, &resp_headers);
  curl_easy_setopt(curl.get(), CURLOPT_ERRORBUFFER, errbuf.data());

  const CURLcode rc = curl_easy_perform(curl.get());
  if (write_state.overflow) {
    return std::unexpected("upstream response exceeded size limit");
  }
  if (rc != CURLE_OK) {
    const std::string msg =
        errbuf[0] != '\0' ? std::string(errbuf.data()) : std::string(curl_easy_strerror(rc));
    return std::unexpected(msg);
  }
  long http_code = 0;
  curl_easy_getinfo(curl.get(), CURLINFO_RESPONSE_CODE, &http_code);
  return UpstreamResponse{
      .status = static_cast<int>(http_code),
      .body = std::move(write_state.body),
      .headers = std::move(resp_headers),
  };
}

McpServer::McpServer(McpServerOptions options)
    : options_(std::move(options)),
      artifacts_(ArtifactLimits{
          .max_total_bytes = options_.max_artifact_bytes,
          .max_entry_bytes = std::min(options_.max_entry_bytes, options_.max_artifact_bytes),
      }) {
  if (options_.public_base_url.empty()) {
    options_.public_base_url = options_.upstream_url;
  }
}

McpServer::~McpServer() { Stop(); }

std::string McpServer::CreateSessionId() {
  std::string id = MakeRandomToken("mcp_");
  std::scoped_lock lock(sessions_mu_);
  sessions_.insert(id);
  return id;
}

bool McpServer::HasSession(std::string_view session_id) {
  std::scoped_lock lock(sessions_mu_);
  return sessions_.contains(std::string(session_id));
}

bool McpServer::RemoveSession(std::string_view session_id) {
  std::scoped_lock lock(sessions_mu_);
  return sessions_.erase(std::string(session_id)) > 0;
}

std::expected<UpstreamResponse, std::string> McpServer::DispatchUpstream(
    const UpstreamRequest& req) const {
  if (options_.transport) {
    return options_.transport(req);
  }
  return CurlUpstreamTransport(options_, req);
}

std::expected<void, std::string> McpServer::Start() {
  if (running_.load(std::memory_order_acquire)) {
    return std::unexpected("MCP server is already running");
  }
  if (!IsLoopbackHost(options_.listen_host)) {
    return std::unexpected(std::format(
        "refusing to bind non-loopback listen host '{}'; use 127.0.0.1, ::1, or localhost",
        options_.listen_host));
  }

  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  addrinfo* res = nullptr;
  const std::string port_s = std::to_string(options_.listen_port);
  const int gai = ::getaddrinfo(options_.listen_host.c_str(), port_s.c_str(), &hints, &res);
  if (gai != 0 || res == nullptr) {
    return std::unexpected(
        std::format("failed to resolve listen host '{}': {}", options_.listen_host,
                    ::gai_strerror(gai)));
  }

  bool saw_non_loopback = false;
  int fd = -1;
  for (addrinfo* ai = res; ai != nullptr; ai = ai->ai_next) {
    if (!IsLoopbackSockaddr(ai->ai_addr)) {
      saw_non_loopback = true;
      continue;
    }
    fd = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
    if (fd < 0) continue;
    int reuse = 1;
    (void)::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
    if (::bind(fd, ai->ai_addr, ai->ai_addrlen) == 0 && ::listen(fd, 64) == 0) {
      sockaddr_storage ss{};
      socklen_t slen = sizeof(ss);
      if (::getsockname(fd, reinterpret_cast<sockaddr*>(&ss), &slen) == 0) {
        if (ss.ss_family == AF_INET) {
          bound_port_ = ntohs(reinterpret_cast<const sockaddr_in*>(&ss)->sin_port);
        } else if (ss.ss_family == AF_INET6) {
          bound_port_ = ntohs(reinterpret_cast<const sockaddr_in6*>(&ss)->sin6_port);
        }
      }
      break;
    }
    ::close(fd);
    fd = -1;
  }
  ::freeaddrinfo(res);
  if (fd < 0) {
    if (saw_non_loopback) {
      return std::unexpected(std::format(
          "refusing to bind non-loopback address resolved for '{}'", options_.listen_host));
    }
    return std::unexpected(std::format("failed to bind {}:{}", options_.listen_host,
                                       options_.listen_port));
  }

  listen_fd_.store(fd, std::memory_order_release);
  stop_requested_.store(false, std::memory_order_release);
  running_.store(true, std::memory_order_release);
  accept_thread_ = std::thread([this] { AcceptLoop(); });
  return {};
}

void McpServer::Stop() {
  stop_requested_.store(true, std::memory_order_release);
  const int fd = listen_fd_.load(std::memory_order_acquire);
  if (fd >= 0) {
    ::shutdown(fd, SHUT_RDWR);
  }
  if (accept_thread_.joinable()) {
    accept_thread_.join();
  }
  const int to_close = listen_fd_.exchange(-1, std::memory_order_acq_rel);
  if (to_close >= 0) {
    ::close(to_close);
  }
  std::vector<Worker> to_join;
  {
    std::scoped_lock lock(workers_mu_);
    to_join.swap(workers_);
  }
  for (auto& w : to_join) {
    if (w.thread.joinable()) w.thread.join();
  }
  running_.store(false, std::memory_order_release);
}

void McpServer::AcceptLoop() {
  while (!stop_requested_.load(std::memory_order_acquire)) {
    const int lfd = listen_fd_.load(std::memory_order_acquire);
    if (lfd < 0) break;
    pollfd pfd{.fd = lfd, .events = POLLIN, .revents = 0};
    const int pr = ::poll(&pfd, 1, 100);
    if (pr == 0) continue;
    if (pr < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (stop_requested_.load(std::memory_order_acquire)) break;
    const int client_fd = ::accept(lfd, nullptr, nullptr);
    if (client_fd < 0) {
      if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
      if (stop_requested_.load(std::memory_order_acquire)) break;
      continue;
    }
    if (active_requests_.load(std::memory_order_acquire) >= options_.max_concurrent_requests) {
      SendHttpResponse(client_fd, 503, "Service Unavailable", "application/json",
                       R"({"error":"too many concurrent MCP requests"})");
      ::close(client_fd);
      continue;
    }
    active_requests_.fetch_add(1, std::memory_order_acq_rel);
    auto done = std::make_shared<std::atomic<bool>>(false);
    std::scoped_lock lock(workers_mu_);
    for (auto it = workers_.begin(); it != workers_.end();) {
      if (it->done->load(std::memory_order_acquire)) {
        if (it->thread.joinable()) it->thread.join();
        it = workers_.erase(it);
      } else {
        ++it;
      }
    }
    workers_.push_back(Worker{
        .thread = std::thread([this, client_fd, done] {
          HandleConnection(client_fd);
          active_requests_.fetch_sub(1, std::memory_order_acq_rel);
          done->store(true, std::memory_order_release);
        }),
        .done = done,
    });
  }
}

void McpServer::HandleConnection(int client_fd) {
  struct FdCloser {
    int fd;
    ~FdCloser() {
      if (fd >= 0) ::close(fd);
    }
  } closer{client_fd};

  if (options_.timeout_seconds > 0) {
    timeval tv{};
    tv.tv_sec = options_.timeout_seconds;
    (void)::setsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)::setsockopt(client_fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
  }

  auto parsed = ReadHttpRequest(client_fd);
  if (!parsed) {
    std::string err_json = R"({"error":)";
    base::json::AppendQuoted(parsed.error().second, err_json);
    err_json += "}";
    SendHttpResponse(client_fd, parsed.error().first, "Error", "application/json", err_json);
    return;
  }
  if (!*parsed) return;
  const ParsedHttpRequest& req = **parsed;

  if (req.path == "/healthz" && req.method == "GET") {
    SendHttpResponse(client_fd, 200, "OK", "application/json", R"({"status":"ok"})");
    return;
  }

  if (req.path != "/mcp" && !req.path.starts_with("/mcp/")) {
    SendHttpResponse(client_fd, 404, "Not Found", "application/json",
                     R"({"error":"not found"})");
    return;
  }

  const AuthScope auth_scope = ParseAuthScope(req.FindHeader("x-llmp-auth-scope"));
  const std::string auth_header(req.FindHeader("authorization"));
  const std::string x_api_key(req.FindHeader("x-api-key"));
  std::string session_id(req.FindHeader("mcp-session-id"));
  if (!session_id.empty() && HasControlChars(session_id, /*allow_space=*/false)) {
    SendHttpResponse(client_fd, 400, "Bad Request", "application/json",
                     R"({"error":"invalid Mcp-Session-Id header"})");
    return;
  }

  if (req.method == "GET") {
    if (!session_id.empty() && !HasSession(session_id)) {
      SendHttpResponse(client_fd, 404, "Not Found", "application/json",
                       R"({"error":"unknown MCP session"})");
      return;
    }
    std::string hdr =
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\nConnection: close\r\n";
    if (!session_id.empty()) {
      hdr += std::format("Mcp-Session-Id: {}\r\n", session_id);
    }
    hdr += "\r\n: llmp-mcp ready\n\n";
    (void)SendAll(client_fd, hdr);
    return;
  }

  if (req.method == "DELETE") {
    if (session_id.empty()) {
      SendHttpResponse(client_fd, 400, "Bad Request", "application/json",
                       R"({"error":"Mcp-Session-Id header is required"})");
      return;
    }
    const bool existed = RemoveSession(session_id);
    if (!existed) {
      SendHttpResponse(client_fd, 404, "Not Found", "application/json",
                       R"({"error":"unknown MCP session"})");
      return;
    }
    const std::vector<std::string> handles = conversations_.CloseSession(session_id);
    for (const std::string& h : handles) {
      std::string close_body = R"({"handle":)";
      base::json::AppendQuoted(h, close_body);
      close_body += "}";
      UpstreamRequest close_req{
          .method = "POST",
          .path = "/llmp/v1/continuations/close",
          .content_type = "application/json",
          .body = std::move(close_body),
          .headers = {},
          .stream_sse = false,
          .on_sse_line = nullptr,
      };
      if (!auth_header.empty()) close_req.headers.emplace_back("Authorization", auth_header);
      if (!x_api_key.empty()) close_req.headers.emplace_back("X-Api-Key", x_api_key);
      (void)DispatchUpstream(close_req);
    }
    SendHttpResponse(client_fd, 204, "No Content", "application/json", "");
    return;
  }

  if (req.method != "POST") {
    SendHttpResponse(client_fd, 405, "Method Not Allowed", "application/json",
                     R"({"error":"method not allowed"})");
    return;
  }

  const bool accepts_sse =
      LowerAscii(req.FindHeader("accept")).find("text/event-stream") != std::string::npos;
  const bool is_init = IsInitializeRequest(req.body);
  std::string out_session_id = session_id;
  std::string effective_session_id = session_id;
  bool is_sessionless = false;
  if (is_init) {
    out_session_id = CreateSessionId();
    effective_session_id = out_session_id;
  } else if (!session_id.empty()) {
    if (!HasSession(session_id)) {
      SendHttpResponse(client_fd, 404, "Not Found", "application/json",
                       R"({"error":"unknown MCP session"})");
      return;
    }
  } else {
    // Isolate sessionless requests per-request rather than sharing one global
    // empty-session namespace across unrelated clients.
    effective_session_id = MakeRandomToken("stateless_");
    is_sessionless = true;
  }
  struct StatelessCleanup {
    ConversationState* conversations = nullptr;
    std::string session_id;
    ~StatelessCleanup() {
      if (conversations != nullptr && !session_id.empty()) {
        (void)conversations->CloseSession(session_id);
      }
    }
  } stateless_cleanup{is_sessionless ? &conversations_ : nullptr,
                      is_sessionless ? effective_session_id : std::string{}};
  const std::string progress_token = ExtractProgressTokenRaw(req.body);
  const bool stream_sse = accepts_sse && !progress_token.empty();
  bool sse_header_sent = false;

  McpToolContext ctx{
      .public_base_url = options_.public_base_url,
      .version = options_.version,
      .session_id = effective_session_id,
      .auth_scope = auth_scope,
      .authorization_header = auth_header,
      .x_api_key_header = x_api_key,
      .artifacts = &artifacts_,
      .conversations = &conversations_,
      .transport = [this](const UpstreamRequest& ureq) { return DispatchUpstream(ureq); },
      .progress = nullptr,
  };
  if (stream_sse) {
    ctx.progress = [&](double progress, std::optional<double> total, std::string_view message) {
      if (!sse_header_sent) {
        std::string hdr =
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\nConnection: close\r\n";
        if (!out_session_id.empty()) {
          hdr += std::format("Mcp-Session-Id: {}\r\n", out_session_id);
        }
        hdr += "\r\n";
        (void)SendAll(client_fd, hdr);
        sse_header_sent = true;
      }
      SendSseEvent(client_fd, MakeProgressNotification(progress_token, progress, total, message));
    };
  }

  // Handle JSON-RPC batch arrays or single message.
  auto doc = base::json::Parse(req.body);
  if (doc && doc->root().is_array()) {
    std::string responses = "[";
    bool any = false;
    for (std::size_t i = 0; i < doc->root().size(); ++i) {
      std::string item;
      base::json::AppendValue(doc->root().at(i), item);
      auto resp = HandleMcpMessage(item, ctx);
      if (resp) {
        if (any) responses += ",";
        responses += *resp;
        any = true;
      }
    }
    responses += "]";
    if (!any) {
      SendHttpResponse(client_fd, 202, "Accepted", "application/json", "", out_session_id);
      return;
    }
    if (sse_header_sent) {
      SendSseEvent(client_fd, responses);
      return;
    }
    SendHttpResponse(client_fd, 200, "OK", "application/json", responses, out_session_id);
    return;
  }

  auto resp = HandleMcpMessage(req.body, ctx);
  if (!resp) {
    SendHttpResponse(client_fd, 202, "Accepted", "application/json", "", out_session_id);
    return;
  }
  if (sse_header_sent) {
    SendSseEvent(client_fd, *resp);
    return;
  }
  if (accepts_sse && stream_sse) {
    std::string hdr =
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\nConnection: close\r\n";
    if (!out_session_id.empty()) {
      hdr += std::format("Mcp-Session-Id: {}\r\n", out_session_id);
    }
    hdr += "\r\n";
    (void)SendAll(client_fd, hdr);
    SendSseEvent(client_fd, *resp);
    return;
  }
  SendHttpResponse(client_fd, 200, "OK", "application/json", *resp, out_session_id);
}

}  // namespace llmp::mcp
