// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "management/server.h"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <format>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "base/json.h"
#include "management/trace.h"
#include "platform/files.h"
#include "platform/sockets.h"

namespace llmp::management {
namespace {

constexpr std::size_t kMaxRequestHeadBytes = 16384;
constexpr std::size_t kMaxRequestBodyBytes = 1 << 20U;  // 1 MiB

std::string LowerAscii(std::string_view s) {
  std::string out(s);
  for (char& c : out) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return out;
}

std::string_view TrimOws(std::string_view s) {
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
  return s;
}

std::string JsonEscape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 2);
  out.push_back('"');
  for (const char ch : s) {
    const auto c = static_cast<unsigned char>(ch);
    switch (c) {
      case '"':
        out.append("\\\"");
        break;
      case '\\':
        out.append("\\\\");
        break;
      case '\n':
        out.append("\\n");
        break;
      case '\r':
        out.append("\\r");
        break;
      case '\t':
        out.append("\\t");
        break;
      default:
        if (c < 0x20) {
          out.append(std::format("\\u{:04x}", static_cast<unsigned>(c)));
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  out.push_back('"');
  return out;
}

bool ConstantTimeEquals(std::string_view a, std::string_view b) {
  if (a.size() != b.size()) return false;
  volatile unsigned char diff = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    diff = static_cast<unsigned char>(
        diff | (static_cast<unsigned char>(a[i]) ^ static_cast<unsigned char>(b[i])));
  }
  return diff == 0;
}

bool IsValidJobId(std::string_view id) {
  if (id.empty() || id.size() > 64) return false;
  return std::ranges::all_of(id, [](char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' ||
           c == '_';
  });
}

bool IsValidPortString(std::string_view pstr) {
  if (pstr.empty() || pstr.size() > 5) return false;
  unsigned long p = 0;
  for (char c : pstr) {
    if (c < '0' || c > '9') return false;
    p = p * 10 + static_cast<unsigned long>(c - '0');
  }
  return p >= 1 && p <= 65535;
}

bool HasControlOrNul(std::string_view s) {
  for (const char ch : s) {
    const auto c = static_cast<unsigned char>(ch);
    if (c < 0x20 || c == 0x7F) return true;
  }
  return false;
}

bool IsValidArtifactId(std::string_view id) {
  if (id.size() != 64) return false;
  return std::ranges::all_of(
      id, [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
}

bool IsLoopbackAddress(std::string_view addr) { return addr == "127.0.0.1" || addr == "::1"; }

std::string_view StatusReason(int status) {
  switch (status) {
    case 200:
      return "OK";
    case 202:
      return "Accepted";
    case 400:
      return "Bad Request";
    case 401:
      return "Unauthorized";
    case 403:
      return "Forbidden";
    case 404:
      return "Not Found";
    case 405:
      return "Method Not Allowed";
    case 409:
      return "Conflict";
    case 413:
      return "Content Too Large";
    case 415:
      return "Unsupported Media Type";
    case 501:
      return "Not Implemented";
    case 503:
      return "Service Unavailable";
    case 507:
      return "Insufficient Storage";
    default:
      return "Internal Server Error";
  }
}

void SendResponse(int fd, int status, std::string_view json_body) {
  const std::string resp = std::format(
      "HTTP/1.1 {} {}\r\n"
      "Content-Type: application/json\r\n"
      "Content-Length: {}\r\n"
      "Cache-Control: no-store\r\n"
      "X-Content-Type-Options: nosniff\r\n"
      "Connection: close\r\n"
      "\r\n{}",
      status, StatusReason(status), json_body.size(), json_body);
  std::size_t off = 0;
  while (off < resp.size()) {
    const ssize_t n = platform::SendNoSignal(fd, resp.data() + off, resp.size() - off, true);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      break;
    }
    off += static_cast<std::size_t>(n);
  }
}

void SendError(int fd, int status, std::string_view message) {
  const std::string body = std::format("{{\"error\":{}}}\n", JsonEscape(message));
  SendResponse(fd, status, body);
}

std::uint64_t DirectoryBytes(const std::filesystem::path& dir) {
  std::uint64_t total = 0;
  std::error_code ec;
  for (const auto& entry : std::filesystem::recursive_directory_iterator(dir, ec)) {
    if (ec) break;
    if (entry.is_regular_file(ec) && !ec) {
      const auto sz = entry.file_size(ec);
      if (!ec) total += sz;
    }
  }
  return total;
}

struct ParsedHttpRequest {
  std::string method;
  std::string path;
  std::multimap<std::string, std::string, std::less<>> headers;
  std::string body;
};

std::expected<ParsedHttpRequest, std::pair<int, std::string>> ReadHttpRequest(int fd) {
  constexpr auto kTotalReadTimeout = std::chrono::seconds(10);
  const auto deadline = std::chrono::steady_clock::now() + kTotalReadTimeout;
  auto remaining_ms = [&]() -> int {
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) return 0;
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
    return static_cast<int>(std::min<long long>(ms, 5000));
  };

  std::string buf;
  buf.reserve(4096);
  std::array<char, 4096> chunk{};
  std::size_t head_end = std::string::npos;

  while (head_end == std::string::npos) {
    const int timeout_ms = remaining_ms();
    if (timeout_ms <= 0) {
      return std::unexpected(std::pair{400, std::string("request read timed out")});
    }
    struct pollfd pfd{.fd = fd, .events = POLLIN, .revents = 0};
    const int pr = ::poll(&pfd, 1, timeout_ms);
    if (pr <= 0) {
      return std::unexpected(std::pair{400, std::string("request read timed out")});
    }
    const ssize_t n = ::recv(fd, chunk.data(), chunk.size(), 0);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return std::unexpected(std::pair{400, std::string("connection closed before request head")});
    }
    buf.append(chunk.data(), static_cast<std::size_t>(n));
    head_end = buf.find("\r\n\r\n");
    if (head_end == std::string::npos && buf.size() > kMaxRequestHeadBytes) {
      return std::unexpected(std::pair{413, std::string("request headers too large")});
    }
  }
  if (head_end > kMaxRequestHeadBytes) {
    return std::unexpected(std::pair{413, std::string("request headers too large")});
  }

  const std::string_view head(buf.data(), head_end);
  const std::size_t line_end = head.find("\r\n");
  const std::string_view req_line =
      line_end == std::string_view::npos ? head : head.substr(0, line_end);
  if (HasControlOrNul(req_line)) {
    return std::unexpected(
        std::pair{400, std::string("invalid control character in request line")});
  }
  const std::size_t sp1 = req_line.find(' ');
  const std::size_t sp2 =
      sp1 == std::string_view::npos ? std::string_view::npos : req_line.find(' ', sp1 + 1);
  if (sp1 == std::string_view::npos || sp2 == std::string_view::npos) {
    return std::unexpected(std::pair{400, std::string("malformed HTTP request line")});
  }

  ParsedHttpRequest req;
  req.method = std::string(req_line.substr(0, sp1));
  std::string_view target = req_line.substr(sp1 + 1, sp2 - (sp1 + 1));
  const std::size_t q = target.find('?');
  req.path = std::string(q == std::string_view::npos ? target : target.substr(0, q));

  std::size_t pos = line_end == std::string_view::npos ? head.size() : line_end + 2;
  std::size_t content_length = 0;
  bool seen_content_length = false;
  while (pos < head.size()) {
    const std::size_t next = head.find("\r\n", pos);
    const std::string_view line =
        next == std::string_view::npos ? head.substr(pos) : head.substr(pos, next - pos);
    if (HasControlOrNul(line)) {
      return std::unexpected(std::pair{400, std::string("invalid control character in header")});
    }
    const std::size_t colon = line.find(':');
    if (colon == std::string_view::npos) {
      return std::unexpected(std::pair{400, std::string("malformed HTTP header")});
    }
    const std::string name = LowerAscii(TrimOws(line.substr(0, colon)));
    const std::string val = std::string(TrimOws(line.substr(colon + 1)));
    if (name.empty()) {
      return std::unexpected(std::pair{400, std::string("empty HTTP header name")});
    }
    if (name == "transfer-encoding") {
      return std::unexpected(
          std::pair{400, std::string("Transfer-Encoding is not supported on management API")});
    }
    if (name == "content-length") {
      if (seen_content_length) {
        return std::unexpected(std::pair{400, std::string("duplicate Content-Length header")});
      }
      seen_content_length = true;
      if (val.empty()) {
        return std::unexpected(std::pair{400, std::string("invalid Content-Length")});
      }
      std::size_t parsed_len = 0;
      for (char c : val) {
        if (c < '0' || c > '9') {
          return std::unexpected(std::pair{400, std::string("invalid Content-Length")});
        }
        parsed_len = parsed_len * 10 + static_cast<std::size_t>(c - '0');
        if (parsed_len > kMaxRequestBodyBytes) {
          return std::unexpected(std::pair{413, std::string("request body too large")});
        }
      }
      content_length = parsed_len;
    }
    req.headers.emplace(name, val);
    if (next == std::string_view::npos) break;
    pos = next + 2;
  }

  req.body = buf.substr(head_end + 4);
  while (req.body.size() < content_length) {
    const int timeout_ms = remaining_ms();
    if (timeout_ms <= 0) {
      return std::unexpected(std::pair{400, std::string("request body timed out")});
    }
    struct pollfd pfd{.fd = fd, .events = POLLIN, .revents = 0};
    const int pr = ::poll(&pfd, 1, timeout_ms);
    if (pr <= 0) {
      return std::unexpected(std::pair{400, std::string("request body timed out")});
    }
    const ssize_t n = ::recv(fd, chunk.data(), chunk.size(), 0);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return std::unexpected(std::pair{400, std::string("unexpected EOF reading request body")});
    }
    req.body.append(chunk.data(), static_cast<std::size_t>(n));
    if (req.body.size() > kMaxRequestBodyBytes) {
      return std::unexpected(std::pair{413, std::string("request body too large")});
    }
  }
  if (req.body.size() > content_length) {
    req.body.resize(content_length);
  }
  return req;
}

}  // namespace

ManagementServer::ManagementServer(ManagementServerConfig config, JobManager& jobs,
                                   ArtifactLeaseTracker& leases)
    : config_(std::move(config)), jobs_(jobs), leases_(leases) {}

ManagementServer::~ManagementServer() { Stop(); }

std::expected<void, std::string> ManagementServer::Start() {
  std::vector<config::ClientEndpoint> endpoints = config_.endpoints;
  if (endpoints.empty()) {
    endpoints.push_back(config::ClientEndpoint{
        .address = config_.bind_address,
        .ipv6 = config_.bind_address.find(':') != std::string::npos,
        .port = config_.port,
    });
  }

  for (const auto& ep : endpoints) {
    if (!IsLoopbackAddress(ep.address) &&
        (!config_.bearer_token || config_.bearer_token->empty())) {
      return std::unexpected(
          "non-loopback management bind requires bearer token authentication (D-014, D-064)");
    }
  }

  std::vector<int> opened_fds;
  std::vector<std::uint16_t> opened_ports;
  opened_fds.reserve(endpoints.size());
  opened_ports.reserve(endpoints.size());

  auto cleanup = [&]() {
    for (int fd : opened_fds) {
      ::close(fd);
    }
    opened_fds.clear();
    opened_ports.clear();
  };

  for (const auto& ep : endpoints) {
    const bool is_v6 = ep.ipv6 || ep.address.find(':') != std::string::npos;
    const int fd = ::socket(is_v6 ? AF_INET6 : AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
      const int err = errno;
      cleanup();
      return std::unexpected(std::format("socket() failed: {}", std::strerror(err)));
    }
    (void)::fcntl(fd, F_SETFD, FD_CLOEXEC);
    int reuse = 1;
    (void)::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

    std::uint16_t port_out = ep.port;
    if (is_v6) {
      int v6only = 1;
      (void)::setsockopt(fd, IPPROTO_IPV6, IPV6_V6ONLY, &v6only, sizeof(v6only));
      sockaddr_in6 addr{};
      addr.sin6_family = AF_INET6;
      addr.sin6_port = htons(ep.port);
      if (::inet_pton(AF_INET6, ep.address.c_str(), &addr.sin6_addr) != 1) {
        ::close(fd);
        cleanup();
        return std::unexpected(std::format("invalid IPv6 bind address '{}'", ep.address));
      }
      if (::bind(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
        const int err = errno;
        ::close(fd);
        cleanup();
        return std::unexpected(
            std::format("bind([{}]:{}) failed: {}", ep.address, ep.port, std::strerror(err)));
      }
      socklen_t len = sizeof(addr);
      if (::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) == 0) {
        port_out = ntohs(addr.sin6_port);
      }
    } else {
      sockaddr_in addr{};
      addr.sin_family = AF_INET;
      addr.sin_port = htons(ep.port);
      if (::inet_pton(AF_INET, ep.address.c_str(), &addr.sin_addr) != 1) {
        ::close(fd);
        cleanup();
        return std::unexpected(std::format("invalid IPv4 bind address '{}'", ep.address));
      }
      if (::bind(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
        const int err = errno;
        ::close(fd);
        cleanup();
        return std::unexpected(
            std::format("bind({}:{}) failed: {}", ep.address, ep.port, std::strerror(err)));
      }
      socklen_t len = sizeof(addr);
      if (::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) == 0) {
        port_out = ntohs(addr.sin_port);
      }
    }

    if (::listen(fd, 64) != 0) {
      const int err = errno;
      ::close(fd);
      cleanup();
      return std::unexpected(std::format("listen() failed: {}", std::strerror(err)));
    }
    opened_fds.push_back(fd);
    opened_ports.push_back(port_out);
  }

  listen_fds_ = std::move(opened_fds);
  bound_ports_ = std::move(opened_ports);
  bound_port_ = bound_ports_.empty() ? 0 : bound_ports_.front();
  stop_.store(false);
  accept_thread_ = std::thread([this]() { AcceptLoop(); });
  return {};
}

void ManagementServer::Stop() {
  stop_.store(true);
  // Wake poll()/accept4() without mutating listen_fds_ or closing fds while
  // accept_thread_ is still reading them.
  for (int fd : listen_fds_) {
    if (fd >= 0) {
      ::shutdown(fd, SHUT_RDWR);
    }
  }
  if (accept_thread_.joinable()) {
    accept_thread_.join();
  }
  // Each ends once the runtime answers (a refusal once it stops).
  ReapNodeWorkers(/*all=*/true);
  for (int fd : listen_fds_) {
    if (fd >= 0) {
      ::close(fd);
    }
  }
  listen_fds_.clear();
}

void ManagementServer::AcceptLoop() {
  std::vector<struct pollfd> pfds;
  while (!stop_.load()) {
    pfds.clear();
    pfds.reserve(listen_fds_.size());
    for (int fd : listen_fds_) {
      if (fd >= 0) {
        pfds.push_back(pollfd{.fd = fd, .events = POLLIN, .revents = 0});
      }
    }
    if (pfds.empty()) break;
    const int pr = ::poll(pfds.data(), pfds.size(), 100);
    if (pr <= 0) continue;
    for (const auto& pfd : pfds) {
      if (stop_.load()) break;
      if (!(pfd.revents & POLLIN)) continue;
      const int cfd = ::accept(pfd.fd, nullptr, nullptr);
      if (cfd < 0) continue;
      (void)::fcntl(cfd, F_SETFD, FD_CLOEXEC);
      timeval snd_tv{.tv_sec = 5, .tv_usec = 0};
      (void)::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &snd_tv, sizeof(snd_tv));
      ReapNodeWorkers(/*all=*/false);
      if (HandleConnection(cfd)) ::close(cfd);
    }
  }
}

void ManagementServer::ReapNodeWorkers(bool all) {
  std::erase_if(node_workers_, [all](NodeWorker& worker) {
    if (!all && !worker.done->load()) return false;
    if (worker.thread.joinable()) worker.thread.join();
    return true;
  });
}

bool ManagementServer::CheckHostAllowed(std::string_view host_header) const {
  if (host_header.empty()) return false;
  std::string host = LowerAscii(host_header);
  // Strip and validate optional port (preserving bracketed IPv6).
  if (host.starts_with('[')) {
    const std::size_t rb = host.find(']');
    if (rb == std::string::npos) return false;
    if (rb + 1 < host.size()) {
      if (host[rb + 1] != ':' || !IsValidPortString(std::string_view(host).substr(rb + 2))) {
        return false;
      }
    }
    host = host.substr(0, rb + 1);
  } else {
    const std::size_t colon = host.find(':');
    if (colon != std::string::npos) {
      if (!IsValidPortString(std::string_view(host).substr(colon + 1))) {
        return false;
      }
      host = host.substr(0, colon);
    }
  }
  if (host == "127.0.0.1" || host == "localhost" || host == "[::1]") {
    return true;
  }
  for (const std::string& allowed : config_.allowed_hosts) {
    const std::string low = LowerAscii(allowed);
    if (host == low || host == "[" + low + "]") return true;
  }
  for (const auto& ep : config_.endpoints) {
    if (ep.address == "0.0.0.0" || ep.address == "::") continue;
    const std::string low = LowerAscii(ep.address);
    if (host == low || host == "[" + low + "]") return true;
  }
  return false;
}

bool ManagementServer::CheckBearerAuth(std::string_view auth_header) const {
  if (!config_.bearer_token || config_.bearer_token->empty()) {
    return true;
  }
  constexpr std::string_view kPrefix = "Bearer ";
  if (!auth_header.starts_with(kPrefix)) return false;
  return ConstantTimeEquals(auth_header.substr(kPrefix.size()), *config_.bearer_token);
}

bool ManagementServer::HandleConnection(int client_fd) {
  auto parsed = ReadHttpRequest(client_fd);
  if (!parsed) {
    SendError(client_fd, parsed.error().first, parsed.error().second);
    return true;
  }
  const ParsedHttpRequest& req = *parsed;

  // --- D-064 Browser Guards (applied to every request before doing any work) ---
  // 1. Host header DNS-rebinding guard.
  if (req.headers.count("host") != 1) {
    SendError(client_fd, 403, "missing or duplicate Host header");
    return true;
  }
  const std::string& host_val = req.headers.find("host")->second;
  if (!CheckHostAllowed(host_val)) {
    SendError(client_fd, 403, "Host header rejected by loopback DNS-rebinding guard (D-064)");
    return true;
  }

  // 2. Reject any Origin header (including `null`). No CORS, no preflight.
  if (req.headers.contains("origin")) {
    SendError(client_fd, 403, "browser Origin header rejected on management API (D-064)");
    return true;
  }

  // 3. Reject cross-site or duplicate Sec-Fetch-Site.
  if (const std::size_t sfs_count = req.headers.count("sec-fetch-site"); sfs_count > 1) {
    SendError(client_fd, 403, "duplicate Sec-Fetch-Site header rejected (D-064)");
    return true;
  } else if (sfs_count == 1) {
    const std::string v = LowerAscii(req.headers.find("sec-fetch-site")->second);
    if (v != "none" && v != "same-origin") {
      SendError(client_fd, 403, "Sec-Fetch-Site rejected on management API (D-064)");
      return true;
    }
  }

  // 4. Optional bearer token authentication (reject missing or duplicate Authorization).
  if (config_.bearer_token && !config_.bearer_token->empty()) {
    if (req.headers.count("authorization") != 1 ||
        !CheckBearerAuth(req.headers.find("authorization")->second)) {
      SendError(client_fd, 401, "management API authentication required");
      return true;
    }
  }

  // 5. Mutating methods must carry a single Content-Type: application/json (even without a body).
  const bool is_mutating = req.method == "POST" || req.method == "DELETE" || req.method == "PUT" ||
                           req.method == "PATCH";
  if (is_mutating) {
    if (req.headers.count("content-type") != 1) {
      SendError(client_fd, 415,
                "mutating management requests require a single Content-Type: application/json "
                "(D-064)");
      return true;
    }
    const auto ct = req.headers.find("content-type");
    std::string media = LowerAscii(ct->second);
    if (const std::size_t semi = media.find(';'); semi != std::string::npos) {
      media = std::string(TrimOws(std::string_view(media).substr(0, semi)));
    }
    if (media != "application/json") {
      SendError(client_fd, 415,
                "mutating management requests require Content-Type: application/json (D-064)");
      return true;
    }
  }

  // --- Route Dispatch (/llmp/v1/...) ---

  // GET /llmp/v1/health
  if (req.path == "/llmp/v1/health") {
    if (req.method != "GET") {
      SendError(client_fd, 405, "method not allowed");
      return true;
    }
    std::size_t installed_count = 0;
    std::error_code ec;
    if (std::filesystem::is_directory(config_.installed_dir, ec) && !ec) {
      for (const auto& e : std::filesystem::directory_iterator(config_.installed_dir, ec)) {
        if (ec) break;
        if (e.is_directory(ec) && !ec && IsValidArtifactId(e.path().filename().string())) {
          ++installed_count;
        }
      }
    }
    std::size_t active_jobs = 0;
    for (const auto& j : jobs_.ListJobs()) {
      if (j.status == JobStatus::kQueued || j.status == JobStatus::kRunning) {
        ++active_jobs;
      }
    }
    const ManagementHealth health =
        config_.health_provider ? config_.health_provider() : ManagementHealth{};
    const int status_code = health.healthy ? 200 : 503;
    const std::string_view status_str = health.healthy ? "ok" : "degraded";
    const std::string body = std::format(
        "{{\"api_version\":\"v1\",\"healthy\":{},\"jobs_active\":{},\"models_failed\":{},"
        "\"models_installed\":{},\"models_pending\":{},\"models_registered\":{},"
        "\"models_served\":{},\"phase\":{},\"status\":{}}}\n",
        health.healthy ? "true" : "false", active_jobs, health.models_failed, installed_count,
        health.models_pending, health.models_registered, health.models_served,
        JsonEscape(health.phase), JsonEscape(status_str));
    SendResponse(client_fd, status_code, body);
    return true;
  }

  // GET /llmp/v1/models
  if (req.path == "/llmp/v1/models") {
    if (req.method != "GET") {
      SendError(client_fd, 405, "method not allowed");
      return true;
    }
    std::vector<std::string> ids;
    std::error_code ec;
    if (std::filesystem::is_directory(config_.installed_dir, ec) && !ec) {
      for (const auto& e : std::filesystem::directory_iterator(config_.installed_dir, ec)) {
        if (ec) break;
        if (e.is_directory(ec) && !ec && IsValidArtifactId(e.path().filename().string())) {
          ids.push_back(e.path().filename().string());
        }
      }
    }
    std::ranges::sort(ids);
    std::ostringstream out;
    out << "{\"models\":[";
    for (std::size_t i = 0; i < ids.size(); ++i) {
      if (i > 0) out << ',';
      const std::filesystem::path dir = config_.installed_dir / ids[i];
      const std::uint64_t bytes = DirectoryBytes(dir);
      const bool is_comp = std::filesystem::is_regular_file(dir / "composition.json", ec);
      out << "{\"active_leases\":" << leases_.ActiveLeases(ids[i]) << ",\"bytes\":" << bytes
          << ",\"id\":" << JsonEscape(ids[i])
          << ",\"kind\":" << (is_comp ? "\"composition\"" : "\"artifact\"") << "}";
    }
    out << "]}\n";
    SendResponse(client_fd, 200, out.str());
    return true;
  }

  // POST /llmp/v1/models/import
  if (req.path == "/llmp/v1/models/import") {
    if (req.method != "POST") {
      SendError(client_fd, 405, "method not allowed");
      return true;
    }
    auto doc = base::json::Parse(req.body);
    if (!doc || !doc->root().is_object()) {
      SendError(client_fd, 400, "import request body must be a JSON object");
      return true;
    }
    const auto src = doc->root().find("source");
    if (!src || !src->is_string() || src->string().empty()) {
      SendError(client_fd, 400, "import request requires non-empty string 'source'");
      return true;
    }
    std::string conflict_key;
    if (const auto ck = doc->root().find("conflict_key"); ck && ck->is_string()) {
      conflict_key = std::string(ck->string());
    }
    auto submitted = jobs_.SubmitImportJob(std::filesystem::path(src->string()), conflict_key);
    if (!submitted) {
      const int code = submitted.error().find("outside") != std::string::npos ? 403 : 400;
      SendError(client_fd, code, submitted.error());
      return true;
    }
    SendResponse(client_fd, 202, SerializeJobRecord(*submitted));
    return true;
  }

  // POST /llmp/v1/models/install
  if (req.path == "/llmp/v1/models/install") {
    if (req.method != "POST") {
      SendError(client_fd, 405, "method not allowed");
      return true;
    }
    auto doc = base::json::Parse(req.body);
    if (!doc || !doc->root().is_object()) {
      SendError(client_fd, 400, "install request body must be a JSON object");
      return true;
    }
    const base::json::Value& root = doc->root();
    for (std::size_t i = 0; i < root.size(); ++i) {
      const std::string_view key = root.key(i);
      if (key != "repo" && key != "quant" && key != "endpoint" && key != "conflict_key" &&
          key != "archive" && key != "config") {
        SendError(client_fd, 400, std::format("unknown field '{}' in install request", key));
        return true;
      }
    }
    const auto repo = root.find("repo");
    if (!repo || !repo->is_string() || repo->string().empty()) {
      SendError(client_fd, 400, "install request requires non-empty string 'repo'");
      return true;
    }
    InstallJobRequest install_req;
    install_req.repo_spec = std::string(repo->string());
    if (const auto q = root.find("quant"); q && !q->is_null()) {
      if (!q->is_string()) {
        SendError(client_fd, 400, "install 'quant' must be a string");
        return true;
      }
      install_req.quant = std::string(q->string());
    }
    if (const auto ep = root.find("endpoint"); ep && !ep->is_null()) {
      if (!ep->is_string()) {
        SendError(client_fd, 400, "install 'endpoint' must be a string");
        return true;
      }
      install_req.endpoint = std::string(ep->string());
    }
    if (const auto ck = root.find("conflict_key"); ck && !ck->is_null()) {
      if (!ck->is_string()) {
        SendError(client_fd, 400, "install 'conflict_key' must be a string");
        return true;
      }
      install_req.conflict_key = std::string(ck->string());
    }
    if (const auto ar = root.find("archive"); ar && !ar->is_null()) {
      if (!ar->is_string()) {
        SendError(client_fd, 400, "install 'archive' must be a string");
        return true;
      }
      install_req.archive_dir = std::filesystem::path(ar->string());
    }
    if (const auto cf = root.find("config"); cf && !cf->is_null()) {
      if (!cf->is_string()) {
        SendError(client_fd, 400, "install 'config' must be a string");
        return true;
      }
      install_req.config_path = std::filesystem::path(cf->string());
    }
    auto submitted = jobs_.SubmitInstallJob(install_req);
    if (!submitted) {
      SendError(client_fd, 400, submitted.error());
      return true;
    }
    SendResponse(client_fd, 202, SerializeJobRecord(*submitted));
    return true;
  }

  // POST /llmp/v1/reload
  if (req.path == "/llmp/v1/reload") {
    if (req.method != "POST") {
      SendError(client_fd, 405, "method not allowed");
      return true;
    }
    if (!config_.reload_provider) {
      SendError(client_fd, 501, "live reload is not configured on this management server");
      return true;
    }
    const NodeReply reply = config_.reload_provider();
    if (!reply) {
      SendError(client_fd, reply.error().status, reply.error().message);
      return true;
    }
    SendResponse(client_fd, 200, *reply);
    return true;
  }

  // GET or DELETE /llmp/v1/models/{id}
  constexpr std::string_view kModelsPrefix = "/llmp/v1/models/";
  if (req.path.starts_with(kModelsPrefix)) {
    const std::string_view id = std::string_view(req.path).substr(kModelsPrefix.size());
    if (id.find('/') != std::string_view::npos || !IsValidArtifactId(id)) {
      SendError(client_fd, 400, "invalid artifact ID");
      return true;
    }
    if (req.method == "GET") {
      const std::filesystem::path dir = config_.installed_dir / id;
      std::error_code ec;
      if (!std::filesystem::is_directory(dir, ec) || ec) {
        SendError(client_fd, 404, "artifact not found");
        return true;
      }
      const std::uint64_t bytes = DirectoryBytes(dir);
      const bool is_comp = std::filesystem::is_regular_file(dir / "composition.json", ec);
      const std::filesystem::path manifest_file =
          dir / (is_comp ? "composition.json" : "manifest.json");
      std::string manifest_raw = "null";
      if (auto text = platform::ReadSmallFile(manifest_file, std::size_t{4} << 20U)) {
        if (auto parsed_m = base::json::Parse(*text)) {
          manifest_raw = *text;
        }
      }
      const auto dep = FindDependentArtifact(config_.installed_dir, id);
      const std::string dep_json = (dep && *dep) ? JsonEscape(**dep) : std::string("null");
      const std::string body = std::format(
          "{{\"active_leases\":{},\"bytes\":{},\"dependent\":{},\"id\":{},\"kind\":{},"
          "\"manifest\":{}}}\n",
          leases_.ActiveLeases(id), bytes, dep_json, JsonEscape(id),
          is_comp ? "\"composition\"" : "\"artifact\"", manifest_raw);
      SendResponse(client_fd, 200, body);
      return true;
    }
    if (req.method == "DELETE") {
      auto removed =
          RemoveArtifactQuiesced(config_.installed_dir, id, leases_, config_.quiescence_timeout);
      if (!removed) {
        const int status = removed.error().ends_with("not found in store") ? 404 : 409;
        SendError(client_fd, status, removed.error());
        return true;
      }
      SendResponse(client_fd, 200, std::format("{{\"removed\":{}}}\n", JsonEscape(id)));
      return true;
    }
    SendError(client_fd, 405, "method not allowed");
    return true;
  }

  // GET /llmp/v1/jobs
  if (req.path == "/llmp/v1/jobs") {
    if (req.method != "GET") {
      SendError(client_fd, 405, "method not allowed");
      return true;
    }
    const auto all = jobs_.ListJobs();
    std::ostringstream out;
    out << "{\"jobs\":[";
    for (std::size_t i = 0; i < all.size(); ++i) {
      if (i > 0) out << ',';
      std::string s = SerializeJobRecord(all[i]);
      if (!s.empty() && s.back() == '\n') s.pop_back();
      out << s;
    }
    out << "]}\n";
    SendResponse(client_fd, 200, out.str());
    return true;
  }

  // /llmp/v1/jobs/{id}, /llmp/v1/jobs/{id}/cancel, /llmp/v1/jobs/{id}/retry
  constexpr std::string_view kJobsPrefix = "/llmp/v1/jobs/";
  if (req.path.starts_with(kJobsPrefix)) {
    const std::string_view rest = std::string_view(req.path).substr(kJobsPrefix.size());
    const std::size_t slash = rest.find('/');
    const std::string_view job_id = slash == std::string_view::npos ? rest : rest.substr(0, slash);
    const bool has_slash = slash != std::string_view::npos;
    const std::string_view action = has_slash ? rest.substr(slash + 1) : std::string_view{};

    if (!IsValidJobId(job_id)) {
      SendError(client_fd, 400, "invalid job ID");
      return true;
    }
    if (!has_slash) {
      if (req.method != "GET") {
        SendError(client_fd, 405, "method not allowed");
        return true;
      }
      auto job = jobs_.GetJob(job_id);
      if (!job) {
        SendError(client_fd, 404, "job not found");
        return true;
      }
      SendResponse(client_fd, 200, SerializeJobRecord(*job));
      return true;
    }
    if (action == "cancel") {
      if (req.method != "POST") {
        SendError(client_fd, 405, "method not allowed");
        return true;
      }
      auto cancelled = jobs_.CancelJob(job_id);
      if (!cancelled) {
        const int code = cancelled.error().find("not found") != std::string::npos ? 404 : 409;
        SendError(client_fd, code, cancelled.error());
        return true;
      }
      const int code = cancelled->status == JobStatus::kRunning ? 202 : 200;
      SendResponse(client_fd, code, SerializeJobRecord(*cancelled));
      return true;
    }
    if (action == "retry") {
      if (req.method != "POST") {
        SendError(client_fd, 405, "method not allowed");
        return true;
      }
      auto retried = jobs_.RetryJob(job_id);
      if (!retried) {
        const int code = retried.error().find("not found") != std::string::npos ? 404 : 409;
        SendError(client_fd, code, retried.error());
        return true;
      }
      SendResponse(client_fd, 202, SerializeJobRecord(*retried));
      return true;
    }
  }

  // The node's diagnostics and controls (M6 D1, D-150), answered by the
  // runtime's driver between units: GET status and evictions, POST
  // what-if, priority and memory (JSON bodies, D-064's guards above).
  constexpr std::string_view kNode = "/llmp/v1/node/";
  if (config_.node && req.path.starts_with(kNode)) {
    const std::string_view route = std::string_view(req.path).substr(kNode.size());
    constexpr std::array<std::pair<std::string_view, std::string_view>, 5> kRoutes = {{
        {"status", "GET"},
        {"evictions", "GET"},
        {"what-if", "POST"},
        {"priority", "POST"},
        {"memory", "POST"},
    }};
    // The driver's query: the route's name, or for explicit warm jobs
    // (D-041, M6 W2) by method: POST warm submits, GET warm lists, GET
    // warm/{id} reads one, POST warm/{id}/cancel and warm/{id}/retry.
    std::string query;
    constexpr std::string_view kWarm = "warm";
    if (route == kWarm) {
      if (req.method != "GET" && req.method != "POST") {
        SendError(client_fd, 405, "method not allowed");
        return true;
      }
      query = req.method == "POST" ? "warm" : "warm-jobs";
    } else if (route.starts_with("warm/")) {
      const std::string_view rest = route.substr(kWarm.size() + 1);
      const std::size_t slash = rest.find('/');
      const std::string_view id = rest.substr(0, slash);
      const std::string_view action =
          slash == std::string_view::npos ? std::string_view{} : rest.substr(slash + 1);
      if (!IsValidJobId(id)) {
        SendError(client_fd, 400, "invalid job ID");
        return true;
      }
      if (slash == std::string_view::npos) {
        if (req.method != "GET") {
          SendError(client_fd, 405, "method not allowed");
          return true;
        }
        query = std::format("warm-jobs/{}", id);
      } else if (action == "cancel" || action == "retry") {
        if (req.method != "POST") {
          SendError(client_fd, 405, "method not allowed");
          return true;
        }
        query = std::format("warm-jobs/{}/{}", id, action);
      } else {
        SendError(client_fd, 404, "management route not found");
        return true;
      }
    } else {
      const auto* const found =
          std::ranges::find(kRoutes, route, &std::pair<std::string_view, std::string_view>::first);
      if (found == kRoutes.end()) {
        SendError(client_fd, 404, "management route not found");
        return true;
      }
      if (req.method != found->second) {
        SendError(client_fd, 405, "method not allowed");
        return true;
      }
      query = std::string(route);
    }
    // The driver answers at its next unit boundary, however long the unit
    // runs (D-102): on a worker of its own, so the other routes stay
    // answered meanwhile.
    if (node_workers_.size() >= kMaxNodeWorkers) {
      SendError(client_fd, 503, "node queries are waiting for the driver: retry");
      return true;
    }
    auto done = std::make_shared<std::atomic<bool>>(false);
    node_workers_.push_back(
        {.thread = std::thread([this, client_fd, done, name = std::move(query), body = req.body]() {
           const NodeReply reply = config_.node(name, body);
           if (reply) {
             SendResponse(client_fd, 200, *reply);
           } else {
             SendError(client_fd, reply.error().status, reply.error().message);
           }
           ::close(client_fd);
           done->store(true);
         }),
         .done = done});
    return false;
  }

  // The trace capture (D-147): GET /llmp/v1/trace, POST /llmp/v1/trace/start
  // and /llmp/v1/trace/stop, GET and DELETE /llmp/v1/trace/files/{name}.
  constexpr std::string_view kTrace = "/llmp/v1/trace";
  constexpr std::string_view kTraceFiles = "/llmp/v1/trace/files/";
  const bool status_route = req.path == kTrace;
  const bool start_route = req.path == "/llmp/v1/trace/start";
  const bool stop_route = req.path == "/llmp/v1/trace/stop";
  const bool file_route = req.path.starts_with(kTraceFiles);
  if (!config_.trace_dir.empty() && (status_route || start_route || stop_route || file_route)) {
    const bool deleting = file_route && req.method == "DELETE";
    if (!deleting && req.method != (start_route || stop_route ? "POST" : "GET")) {
      SendError(client_fd, 405, "method not allowed");
      return true;
    }
    const std::string_view file =
        std::string_view(req.path).substr(file_route ? kTraceFiles.size() : req.path.size());
    TraceReply reply;
    if (status_route) {
      reply = TraceStatus(config_.trace_dir);
    } else if (start_route) {
      reply = StartTrace(req.body);
    } else if (stop_route) {
      reply = StopTrace(config_.trace_dir);
    } else if (deleting) {
      reply = DeleteTrace(config_.trace_dir, file);
    } else {
      reply = ReadTrace(config_.trace_dir, file);
    }
    if (reply) {
      SendResponse(client_fd, 200, *reply);
    } else {
      SendError(client_fd, reply.error().status, reply.error().message);
    }
    return true;
  }

  SendError(client_fd, 404, "management route not found");
  return true;
}

}  // namespace llmp::management
