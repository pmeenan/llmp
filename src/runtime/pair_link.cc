// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/pair_link.h"

#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <climits>

#include "platform/sockets.h"
namespace llmp::runtime::pair {
namespace {
bool Wait(int fd, short events, Deadline end, int stop_fd = -1) {
  while (fd >= 0) {
    auto left = std::chrono::ceil<std::chrono::milliseconds>(end - Clock::now()).count();
    if (left <= 0) return false;
    pollfd p[] = {{fd, events, 0}, {stop_fd, POLLIN, 0}};
    int rc = ::poll(p, 2, static_cast<int>(std::min<std::int64_t>(left, INT_MAX)));
    if (rc > 0) return !p[1].revents && (p[0].revents & (events | POLLERR | POLLHUP)) != 0;
    if (rc < 0 && errno != EINTR) return false;
  }
  return false;
}
bool Option(int fd, int level, int option) {
  int yes = 1;
  return ::setsockopt(fd, level, option, &yes, sizeof(yes)) == 0;
}
struct Address {
  sockaddr_storage storage{};
  socklen_t size = 0;
  const sockaddr* Get() const { return reinterpret_cast<const sockaddr*>(&storage); }
  explicit Address(const config::ClientEndpoint& ep) {
    if (ep.ipv6) {
      auto& ip = reinterpret_cast<sockaddr_in6&>(storage);
      ip.sin6_family = AF_INET6;
      ip.sin6_port = htons(ep.port);
      ::inet_pton(AF_INET6, ep.address.c_str(), &ip.sin6_addr);
      size = sizeof(ip);
    } else {
      auto& ip = reinterpret_cast<sockaddr_in&>(storage);
      ip.sin_family = AF_INET;
      ip.sin_port = htons(ep.port);
      ::inet_pton(AF_INET, ep.address.c_str(), &ip.sin_addr);
      size = sizeof(ip);
    }
  }
};
bool Retry() { return errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK; }
}  // namespace
std::unique_ptr<TcpPairLink> TcpPairLink::Open(const config::DevPair& cfg, Deadline end,
                                               bool listener, int stop_fd) {
  auto local = config::ParseBindEntry(cfg.listen), remote = config::ParseBindEntry(cfg.peer);
  auto valid = [](const auto& entry) {
    return entry && entry->kind == config::BindEntry::Kind::kAddress && entry->endpoint.port &&
           entry->endpoint.address != "::" && entry->endpoint.address != "0.0.0.0";
  };
  if (!cfg.enabled || cfg.world_size != 2 || cfg.rank != (listener ? 0U : 1U) || !valid(local) ||
      !valid(remote) || local->endpoint.ipv6 != remote->endpoint.ipv6)
    return {};
  // Rank 1 binds the direct interface with an ephemeral source port.
  if (!listener) local->endpoint.port = 0;
  Address here(local->endpoint), there(remote->endpoint);
  int fd = platform::OpenStreamSocket(here.storage.ss_family);
  if (fd < 0) return {};
  auto link = std::unique_ptr<TcpPairLink>(new TcpPairLink(fd));
  link->stop_fd_ = stop_fd;
  if (!Option(fd, SOL_SOCKET, SO_REUSEADDR) || ::bind(fd, here.Get(), here.size) != 0) return {};
  if (listener) {
    if (::listen(fd, 1) != 0) return {};
    link->expected_ip_ = remote->endpoint.address;
  } else {
    if (::connect(fd, there.Get(), there.size) != 0 &&
        (errno != EINPROGRESS || !Wait(fd, POLLOUT, end, stop_fd)))
      return {};
    int err = 0;
    socklen_t size = sizeof(err);
    if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &size) != 0 || err ||
        !Option(fd, IPPROTO_TCP, TCP_NODELAY))
      return {};
  }
  return link;
}
std::unique_ptr<TcpPairLink> TcpPairLink::Listen(const config::DevPair& cfg) {
  return Open(cfg, {}, true);
}
std::unique_ptr<TcpPairLink> TcpPairLink::Connect(const config::DevPair& cfg, Deadline end,
                                                  int stop_fd) {
  return Open(cfg, end, false, stop_fd);
}
std::unique_ptr<TcpPairLink> TcpPairLink::Accept(Deadline end) {
  sockaddr_storage peer{};
  while (Wait(fd_, POLLIN, end)) {
    int fd = platform::AcceptConnection(fd_, peer);
    if (fd < 0) {
      if (Retry()) continue;
      return {};
    }
    auto link = std::unique_ptr<TcpPairLink>(new TcpPairLink(fd));
    char ip[INET6_ADDRSTRLEN]{};
    const void* addr =
        peer.ss_family == AF_INET
            ? static_cast<const void*>(&reinterpret_cast<sockaddr_in&>(peer).sin_addr)
            : static_cast<const void*>(&reinterpret_cast<sockaddr_in6&>(peer).sin6_addr);
    if (::inet_ntop(peer.ss_family, addr, ip, sizeof(ip)) && expected_ip_ == ip &&
        Option(fd, IPPROTO_TCP, TCP_NODELAY))
      return link;
  }
  return {};
}
TcpPairLink::~TcpPairLink() { Close(); }
void TcpPairLink::Close() {
  if (fd_ >= 0) {
    ::shutdown(fd_, SHUT_RDWR);
    ::close(fd_);
    fd_ = -1;
  }
}
bool TcpPairLink::Readable(Deadline end) { return Wait(fd_, POLLIN, end); }
bool TcpPairLink::Send(const Message& m, Deadline end) {
  auto frame = EncodeMessage(m);
  if (!frame) return false;
  std::span<const std::uint8_t> tail(*frame);
  while (!tail.empty()) {
    if (!Wait(fd_, POLLOUT, end, stop_fd_)) {
      Close();
      return false;
    }
    auto n = platform::SendNoSignal(fd_, tail.data(), tail.size(), false);
    if (n < 0 && Retry()) continue;
    if (n <= 0) {
      Close();
      return false;
    }
    tail = tail.subspan(static_cast<std::size_t>(n));
  }
  return true;
}
std::optional<Message> TcpPairLink::Receive(Deadline end) {
  Bytes frame(4);
  std::size_t pos = 0;
  while (pos < frame.size()) {
    if (!Wait(fd_, POLLIN, end, stop_fd_)) {
      if (pos) Close();
      return {};
    }
    auto n = ::recv(fd_, frame.data() + pos, frame.size() - pos, 0);
    if (n < 0 && Retry()) continue;
    if (n <= 0) {
      Close();
      return {};
    }
    pos += static_cast<std::size_t>(n);
    if (pos == 4) {
      auto size = PayloadSize(frame);
      if (!size) {
        Close();
        return {};
      }
      frame.resize(4 + *size);
    }
  }
  auto message = DecodeMessage(frame);
  if (!message) Close();
  return message;
}
}  // namespace llmp::runtime::pair
