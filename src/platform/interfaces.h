// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The node's network identity for its listeners (D-097): the addresses its
// interfaces hold (getifaddrs, which reads them over netlink), its host
// name, the name its resolver gives an address, and the open-file limit a
// server of many connections needs. No external command is run: in
// particular, the tailnet is found from its interface, not the tailscale
// CLI.

#ifndef LLMP_PLATFORM_INTERFACES_H_
#define LLMP_PLATFORM_INTERFACES_H_

#include <array>
#include <chrono>
#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <vector>

namespace llmp::platform {

struct InterfaceAddress {
  std::string interface;  // "lo", "tailscale0", ...
  bool ipv6 = false;
  // Network byte order; IPv4 in the first four bytes.
  std::array<std::uint8_t, 16> bytes{};
  bool up = false;        // IFF_UP
  bool loopback = false;  // IFF_LOOPBACK

  // As inet_ntop writes it.
  std::string Text() const;
};

// Every IPv4 and IPv6 address on the node's interfaces.
std::expected<std::vector<InterfaceAddress>, std::string> ReadInterfaceAddresses();

// The name the node's resolver gives an address (a reverse lookup,
// getnameinfo with NI_NAMEREQD), lower case without a trailing dot, or
// none: none too once `limit` has passed. The resolver has no timeout of
// ours (glibc's is 5 s a try, two tries a server), so the lookup runs on a
// thread of its own, detached, whose late answer is dropped: a resolver
// that does not answer holds startup at most `limit`.
std::optional<std::string> ReverseName(const InterfaceAddress& address,
                                       std::chrono::milliseconds limit);

// gethostname's, lower case; empty if it fails.
std::string HostName();

// Complete discovered network identity for listeners, local CA SANs, and
// RFC 5280 NameConstraints (D-065, D-097). All DNS names are normalized
// (lowercase, no trailing dot) and deduplicated; all IPs are canonicalized
// (inet_ntop) and deduplicated.
struct NodeIdentity {
  std::string short_hostname;
  std::string canonical_fqdn;
  std::vector<std::string> ptr_fqdns;
  std::vector<std::string> search_domain_fqdns;
  std::vector<std::string> non_loopback_ips;
  std::vector<std::string> tailscale_ips;
  std::vector<std::string> tailscale_dns_names;
};

// Discovers the node's short hostname, canonical FQDN (getaddrinfo
// AI_CANONNAME / /etc/hosts), reverse-DNS PTR FQDNs for non-loopback
// interfaces, search-domain FQDNs from /etc/resolv.conf that resolve to one of
// this node's concrete local interface IPs, and all non-loopback IPv4/IPv6
// interface addresses (excluding IPv6 link-local fe80::/10 and unspecified
// addresses). Bounded by `lookup_budget`.
NodeIdentity DiscoverNodeIdentity(
    std::chrono::milliseconds lookup_budget = std::chrono::milliseconds(2000));

// Raises the soft open-file limit (RLIMIT_NOFILE) toward `want`, as far as
// the hard limit allows; the soft limit afterwards.
std::uint64_t RaiseOpenFileLimit(std::uint64_t want);
// The soft open-file limit now (unlimited, or unreadable: the largest value).
std::uint64_t OpenFileLimit();

}  // namespace llmp::platform

#endif  // LLMP_PLATFORM_INTERFACES_H_
