// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "cli/management.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "cli/cli.h"
#include "platform/sockets.h"

namespace llmp::cli {
namespace {

bool WriteText(std::FILE* stream, std::string_view text) {
  return std::fwrite(text.data(), 1, text.size(), stream) == text.size() &&
         std::fflush(stream) == 0;
}

struct Endpoint {
  std::string host = "127.0.0.1";
  std::uint16_t port = 8115;
};

std::expected<Endpoint, std::string> ParseEndpoint(std::string_view url) {
  if (url.starts_with("http://")) {
    url.remove_prefix(7);
  }
  if (const std::size_t slash = url.find('/'); slash != std::string_view::npos) {
    url = url.substr(0, slash);
  }
  Endpoint ep;
  if (url.starts_with('[')) {
    const std::size_t rb = url.find(']');
    if (rb == std::string_view::npos) return std::unexpected("invalid bracketed IPv6 endpoint");
    ep.host = std::string(url.substr(1, rb - 1));
    if (rb + 1 < url.size() && url[rb + 1] == ':') {
      const std::string_view pstr = url.substr(rb + 2);
      unsigned long p = 0;
      for (char c : pstr) {
        if (c < '0' || c > '9') return std::unexpected("invalid port");
        p = p * 10 + static_cast<unsigned long>(c - '0');
        if (p > 65535) return std::unexpected("port out of range");
      }
      if (p == 0) return std::unexpected("port must be 1-65535");
      ep.port = static_cast<std::uint16_t>(p);
    }
    return ep;
  }
  const std::size_t colon = url.find(':');
  if (colon == std::string_view::npos) {
    ep.host = std::string(url);
    return ep;
  }
  ep.host = std::string(url.substr(0, colon));
  const std::string_view pstr = url.substr(colon + 1);
  if (pstr.empty()) return std::unexpected("empty port");
  unsigned long p = 0;
  for (char c : pstr) {
    if (c < '0' || c > '9') return std::unexpected("invalid port");
    p = p * 10 + static_cast<unsigned long>(c - '0');
    if (p > 65535) return std::unexpected("port out of range");
  }
  if (p == 0) return std::unexpected("port must be 1-65535");
  ep.port = static_cast<std::uint16_t>(p);
  return ep;
}

struct HttpResponse {
  int status = 0;
  std::string body;
};

std::expected<HttpResponse, std::string> CallManagementApi(const Endpoint& ep,
                                                           std::string_view method,
                                                           std::string_view path,
                                                           std::string_view body = {}) {
  const std::string connect_ip = ep.host == "localhost" ? "127.0.0.1" : ep.host;
  const bool is_v6 = connect_ip.find(':') != std::string::npos;
  const int fd = ::socket(is_v6 ? AF_INET6 : AF_INET, SOCK_STREAM, 0);
  if (fd < 0) {
    return std::unexpected(std::format("socket() failed: {}", std::strerror(errno)));
  }
  struct FdGuard {
    int fd;
    ~FdGuard() {
      if (fd >= 0) ::close(fd);
    }
  } guard{fd};

  if (is_v6) {
    sockaddr_in6 addr{};
    addr.sin6_family = AF_INET6;
    addr.sin6_port = htons(ep.port);
    if (::inet_pton(AF_INET6, connect_ip.c_str(), &addr.sin6_addr) != 1) {
      return std::unexpected(std::format("invalid IPv6 address '{}'", connect_ip));
    }
    if (::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
      return std::unexpected(std::format("cannot connect to management API [{}]:{}: {}", connect_ip,
                                         ep.port, std::strerror(errno)));
    }
  } else {
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(ep.port);
    if (::inet_pton(AF_INET, connect_ip.c_str(), &addr.sin_addr) != 1) {
      return std::unexpected(std::format("invalid IPv4 address '{}'", connect_ip));
    }
    if (::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
      return std::unexpected(std::format("cannot connect to management API {}:{}: {}", connect_ip,
                                         ep.port, std::strerror(errno)));
    }
  }

  const std::string host_hdr =
      is_v6 ? std::format("[{}]:{}", ep.host, ep.port) : std::format("{}:{}", ep.host, ep.port);
  std::string req =
      std::format("{} {} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n", method, path, host_hdr);
  if (method == "POST" || method == "DELETE" || method == "PUT" || method == "PATCH") {
    req += "Content-Type: application/json\r\n";
    req += std::format("Content-Length: {}\r\n", body.size());
  }
  req += "\r\n";
  req.append(body);

  std::size_t off = 0;
  while (off < req.size()) {
    const ssize_t n = platform::SendNoSignal(fd, req.data() + off, req.size() - off, true);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return std::unexpected(std::format("send() failed: {}", std::strerror(errno)));
    }
    off += static_cast<std::size_t>(n);
  }

  std::string raw;
  std::array<char, 4096> buf{};
  while (true) {
    const ssize_t n = ::recv(fd, buf.data(), buf.size(), 0);
    if (n < 0) {
      if (errno == EINTR) continue;
      return std::unexpected(std::format("recv() failed: {}", std::strerror(errno)));
    }
    if (n == 0) break;
    raw.append(buf.data(), static_cast<std::size_t>(n));
  }

  const std::size_t sep = raw.find("\r\n\r\n");
  if (sep == std::string::npos) {
    return std::unexpected("malformed HTTP response from management API");
  }
  const std::string_view head(raw.data(), sep);
  const std::size_t sp1 = head.find(' ');
  if (sp1 == std::string_view::npos || sp1 + 4 > head.size()) {
    return std::unexpected("malformed HTTP status line from management API");
  }
  int status = 0;
  for (std::size_t i = 0; i < 3; ++i) {
    const char c = head[sp1 + 1 + i];
    if (c < '0' || c > '9') return std::unexpected("invalid HTTP status code");
    status = status * 10 + (c - '0');
  }
  return HttpResponse{.status = status, .body = raw.substr(sep + 4)};
}

std::expected<Endpoint, std::string> ExtractEndpoint(std::span<const std::string_view> args,
                                                     std::vector<std::string_view>& positional) {
  std::string url = "http://127.0.0.1:8115";
  if (const char* env = std::getenv("LLMP_MANAGEMENT_URL"); env != nullptr && env[0] != '\0') {
    url = env;
  }
  for (std::size_t i = 0; i < args.size(); ++i) {
    if (args[i] == "--management-url") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        return std::unexpected("--management-url requires a URL");
      }
      url = std::string(args[++i]);
    } else {
      positional.push_back(args[i]);
    }
  }
  return ParseEndpoint(url);
}

int EmitApiResult(const std::expected<HttpResponse, std::string>& res, std::string_view cmd,
                  std::FILE* out, std::FILE* err) {
  if (!res) {
    WriteText(err, std::format("llmp {}: {}\n", cmd, res.error()));
    return kExitFailure;
  }
  if (res->status >= 200 && res->status < 300) {
    WriteText(out, res->body);
    return kExitOk;
  }
  WriteText(err, std::format("llmp {}: HTTP {}: {}", cmd, res->status, res->body));
  return kExitFailure;
}

}  // namespace

int Health(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  std::vector<std::string_view> pos;
  auto ep = ExtractEndpoint(args, pos);
  if (!ep) {
    WriteText(err, std::format("llmp health: {}\n", ep.error()));
    return kExitUsage;
  }
  if (!pos.empty()) {
    WriteText(err, std::format("llmp health: unexpected argument '{}'\n", pos.front()));
    return kExitUsage;
  }
  return EmitApiResult(CallManagementApi(*ep, "GET", "/llmp/v1/health"), "health", out, err);
}

int Models(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  std::vector<std::string_view> pos;
  auto ep = ExtractEndpoint(args, pos);
  if (!ep) {
    WriteText(err, std::format("llmp models: {}\n", ep.error()));
    return kExitUsage;
  }
  if (pos.empty()) {
    return EmitApiResult(CallManagementApi(*ep, "GET", "/llmp/v1/models"), "models", out, err);
  }
  if (pos.size() == 1) {
    return EmitApiResult(CallManagementApi(*ep, "GET", std::format("/llmp/v1/models/{}", pos[0])),
                         "models", out, err);
  }
  WriteText(err, "Usage: llmp models [ARTIFACT_ID] [--management-url URL]\n");
  return kExitUsage;
}

int Jobs(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  std::vector<std::string_view> pos;
  auto ep = ExtractEndpoint(args, pos);
  if (!ep) {
    WriteText(err, std::format("llmp jobs: {}\n", ep.error()));
    return kExitUsage;
  }
  if (pos.empty()) {
    return EmitApiResult(CallManagementApi(*ep, "GET", "/llmp/v1/jobs"), "jobs", out, err);
  }
  if (pos.size() == 1) {
    return EmitApiResult(CallManagementApi(*ep, "GET", std::format("/llmp/v1/jobs/{}", pos[0])),
                         "jobs", out, err);
  }
  if (pos.size() == 2 && (pos[0] == "cancel" || pos[0] == "retry")) {
    return EmitApiResult(
        CallManagementApi(*ep, "POST", std::format("/llmp/v1/jobs/{}/{}", pos[1], pos[0])), "jobs",
        out, err);
  }
  WriteText(err,
            "Usage: llmp jobs [JOB_ID | cancel JOB_ID | retry JOB_ID] [--management-url URL]\n");
  return kExitUsage;
}

int Remove(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  std::vector<std::string_view> pos;
  auto ep = ExtractEndpoint(args, pos);
  if (!ep) {
    WriteText(err, std::format("llmp rm: {}\n", ep.error()));
    return kExitUsage;
  }
  if (pos.size() != 1) {
    WriteText(err, "Usage: llmp rm <ARTIFACT_ID> [--management-url URL]\n");
    return kExitUsage;
  }
  return EmitApiResult(CallManagementApi(*ep, "DELETE", std::format("/llmp/v1/models/{}", pos[0])),
                       "rm", out, err);
}

}  // namespace llmp::cli
