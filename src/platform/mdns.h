// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_PLATFORM_MDNS_H_
#define LLMP_PLATFORM_MDNS_H_

#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "platform/interfaces.h"

namespace llmp::platform {

struct MdnsService {
  InterfaceAddress address;
  std::uint16_t port;
  std::string version;
  bool tls;

  std::string Host() const;
  std::vector<std::uint8_t> Packet(bool goodbye, std::span<const std::uint8_t> legacy = {}) const;
  std::vector<std::uint8_t> Reply(std::span<const std::uint8_t> query,
                                  std::uint16_t source_port) const;
};

// One IPv4 multicast membership per listening interface. Stopping the
// returned worker withdraws its service records and closes the socket.
std::expected<std::jthread, std::string> Advertise(MdnsService service);

}  // namespace llmp::platform
#endif  // LLMP_PLATFORM_MDNS_H_
