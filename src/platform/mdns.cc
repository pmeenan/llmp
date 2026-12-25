// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "platform/mdns.h"

#include <arpa/inet.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <format>
#include <optional>
#include <system_error>

namespace llmp::platform {
namespace {
constexpr std::array<std::string_view, 2> kServices{"_llmp._tcp.local", "_openai._tcp.local"};
constexpr std::string_view kBrowse = "_services._dns-sd._udp.local";
using Bytes = std::vector<std::uint8_t>;

void Word(Bytes& out, std::size_t value) {
  out.push_back(static_cast<std::uint8_t>(value >> 8));
  out.push_back(static_cast<std::uint8_t>(value));
}

void Label(Bytes& out, std::string_view s) {
  out.push_back(static_cast<std::uint8_t>(s.size()));
  out.insert(out.end(), s.begin(), s.end());
}

void Name(Bytes& out, std::string_view s) {
  while (!s.empty()) {
    const auto dot = s.find('.');
    Label(out, s.substr(0, dot));
    if (dot == std::string_view::npos) break;
    s.remove_prefix(dot + 1);
  }
  out.push_back(0);
}

// Compression pointers refer to prior labels. Bound both expanded length
// and traversal so even a pointer back into this name cannot loop.
std::optional<std::string> ReadName(std::span<const std::uint8_t> packet, std::size_t& offset) {
  std::string result;
  auto i = offset;
  bool jumped = false;
  for (int step = 0; step < 128 && i < packet.size(); ++step) {
    const auto length = packet[i++];
    if ((length & 0xc0U) == 0xc0U) {
      if (i == packet.size()) return {};
      const std::size_t target = ((length & 63U) << 8) | packet[i];
      if (target < 12 || target >= i - 1) return {};
      if (!jumped) offset = i + 1;
      jumped = true;
      i = target;
      continue;
    }
    if (!length) {
      if (!jumped) offset = i;
      return result;
    }
    if (length > 63 || i + length > packet.size()) return {};
    if (!result.empty()) result += '.';
    for (unsigned j = 0; j < length; ++j) {
      const char c = static_cast<char>(packet[i++]);
      if (c == '.') return {};
      result += static_cast<char>(c >= 'A' && c <= 'Z' ? c + 32 : c);
    }
    if (result.size() > 253) return {};
  }
  return {};
}
}  // namespace

std::string MdnsService::Host() const {
  const auto& b = address.bytes;
  return std::format("llmp-{}-{}-{}-{}.local", b[0], b[1], b[2], b[3]);
}

Bytes MdnsService::Packet(bool goodbye, std::span<const std::uint8_t> legacy) const {
  if (!port || version.size() > 247) return {};
  Bytes out{0, 0, 0x84, 0, 0, 0, 0, 9, 0, 0, 0, 0};
  if (!legacy.empty()) {
    if (legacy.size() < 12 || legacy.size() > 9000) return {};
    out[0] = legacy[0];
    out[1] = legacy[1];
    out[4] = legacy[4];
    out[5] = legacy[5];
    out.insert(out.end(), legacy.begin() + 12, legacy.end());
  }
  const auto record = [&](std::uint16_t type, const auto& write) {
    Word(out, type);
    Word(out, !legacy.empty() || type == 12 ? 1 : 0x8001);
    Word(out, 0);
    const std::size_t ttl = legacy.empty() ? 120 : 10;
    Word(out, goodbye ? 0 : ttl);
    const auto pos = out.size();
    Word(out, 0);
    write();
    const auto size = out.size() - pos - 2;
    out[pos] = static_cast<std::uint8_t>(size >> 8);
    out[pos + 1] = static_cast<std::uint8_t>(size);
  };
  for (auto service : kServices) {
    const auto owner = out.size();
    Name(out, service);
    std::size_t instance = 0;
    record(12, [&] {
      instance = out.size();
      Label(out, Host().substr(0, Host().find('.')) + "-" + std::to_string(port));
      Word(out, 0xc000U | owner);
    });
    Word(out, 0xc000U | instance);
    record(33, [&] {
      Word(out, 0);
      Word(out, 0);
      Word(out, port);
      Name(out, Host());
    });
    Word(out, 0xc000U | instance);
    record(16, [&] {
      Label(out, "path=/v1");
      Label(out, "version=" + version);
      Label(out, tls ? "scheme=https" : "scheme=http");
    });
  }
  Name(out, Host());
  record(1, [&] { out.insert(out.end(), address.bytes.begin(), address.bytes.begin() + 4); });
  for (auto service : kServices) {
    Name(out, kBrowse);
    record(12, [&] { Name(out, service); });
  }
  return out;
}

Bytes MdnsService::Reply(std::span<const std::uint8_t> query, std::uint16_t source_port) const {
  if (query.size() < 12 || (query[2] & 0xf8U)) return {};
  bool matched = false;
  const int count = (query[4] * 256) + query[5];
  std::size_t pos = 12;
  for (int n = 0; n < count; ++n) {
    auto name = ReadName(query, pos);
    if (!name || pos + 4 > query.size()) return {};
    const int type = (query[pos] * 256) + query[pos + 1];
    const int cls = ((query[pos + 2] & 127) * 256) + query[pos + 3];
    pos += 4;
    if (cls != 1 && cls != 255) continue;
    if (*name == kBrowse && (type == 12 || type == 255)) matched = true;
    if (*name == Host() && (type == 1 || type == 255)) matched = true;
    for (auto service : kServices) {
      if (*name == service && (type == 12 || type == 255)) matched = true;
      if ((type == 33 || type == 16 || type == 255) &&
          *name == std::format("{}-{}.{}", Host().substr(0, Host().find('.')), port, service))
        matched = true;
    }
  }
  if (!matched) return {};
  return source_port == 5353 ? Packet(false) : Packet(false, query.first(pos));
}

std::expected<std::jthread, std::string> Advertise(MdnsService service) {
  const auto& a = service.address;
  if (!a.up || a.loopback || a.ipv6 || a.bytes[0] == 127 || !a.bytes[0] ||
      service.Packet(false).empty())
    return std::unexpected(
        "mDNS requires a non-loopback IPv4 interface and a valid port and version");
  const int fd = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
  if (fd < 0) return std::unexpected(std::generic_category().message(errno));
  sockaddr_in group{};
  group.sin_family = AF_INET;
  group.sin_port = htons(5353);
  group.sin_addr.s_addr = htonl(0xe00000fbU);
  ip_mreq membership{};
  membership.imr_multiaddr = group.sin_addr;
  std::memcpy(&membership.imr_interface, a.bytes.data(), 4);
  const int yes = 1;
  const int no = 0;
  const int ttl = 255;
  const auto set = [&](int level, int key, const auto& value) {
    return setsockopt(fd, level, key, &value, sizeof(value)) == 0;
  };
  const auto send_packet = [fd](const Bytes& bytes, const sockaddr_in& destination) {
    return sendto(fd, bytes.data(), bytes.size(), 0,
                  reinterpret_cast<const sockaddr*>(&destination), sizeof(destination)) >= 0;
  };
  if (!set(SOL_SOCKET, SO_REUSEADDR, yes) ||
      bind(fd, reinterpret_cast<const sockaddr*>(&group), sizeof(group)) != 0 ||
      !set(IPPROTO_IP, IP_MULTICAST_ALL, no) ||
      !set(IPPROTO_IP, IP_MULTICAST_IF, membership.imr_interface) ||
      !set(IPPROTO_IP, IP_MULTICAST_TTL, ttl) || !set(IPPROTO_IP, IP_ADD_MEMBERSHIP, membership) ||
      !send_packet(service.Packet(false), group)) {
    const std::string error = std::generic_category().message(errno);
    close(fd);
    return std::unexpected(error);
  }
  return std::jthread(
      [fd, group, service = std::move(service), send_packet](const std::stop_token& stop) {
        using namespace std::chrono_literals;
        using Clock = std::chrono::steady_clock;
        const auto packet = service.Packet(false);
        auto next = Clock::now() + 1s;
        auto allowed = next;
        std::array<std::uint8_t, 9000> buf{};
        pollfd p{fd, POLLIN, 0};
        while (!stop.stop_requested()) {
          const int ready = poll(&p, 1, 100);
          if (ready < 0) {
            if (errno == EINTR) continue;
            break;
          }
          if (p.revents & (POLLNVAL | POLLERR | POLLHUP)) break;
          if (p.revents & POLLIN) {
            sockaddr_in peer{};
            socklen_t length = sizeof(peer);
            const auto size = recvfrom(fd, buf.data(), buf.size(), MSG_TRUNC,
                                       reinterpret_cast<sockaddr*>(&peer), &length);
            if (size > 0 && static_cast<std::size_t>(size) <= buf.size()) {
              const auto reply = service.Reply(std::span(buf).first(static_cast<std::size_t>(size)),
                                               ntohs(peer.sin_port));
              if (!reply.empty()) {
                if (peer.sin_port != group.sin_port)
                  send_packet(reply, peer);
                else
                  next = allowed;
              }
            }
          }
          if (Clock::now() >= next) {
            send_packet(packet, group);
            allowed = Clock::now() + 1s;
            next = Clock::now() + 60s;
          }
        }
        send_packet(service.Packet(true), group);
        close(fd);
      });
}
}  // namespace llmp::platform
