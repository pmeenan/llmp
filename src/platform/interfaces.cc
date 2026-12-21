// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "platform/interfaces.h"

#include <arpa/inet.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <expected>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "platform/files.h"

namespace llmp::platform {
namespace {

std::string Errno(int error) { return std::strerror(error); }  // NOLINT(concurrency-mt-unsafe)

std::string Lower(std::string text) {
  for (char& c : text) {
    if (c >= 'A' && c <= 'Z') {
      c = static_cast<char>(c - 'A' + 'a');
    }
  }
  return text;
}

}  // namespace

std::string InterfaceAddress::Text() const {
  std::array<char, INET6_ADDRSTRLEN> text{};
  (void)::inet_ntop(ipv6 ? AF_INET6 : AF_INET, bytes.data(), text.data(), text.size());
  return text.data();
}

std::expected<std::vector<InterfaceAddress>, std::string> ReadInterfaceAddresses() {
  ifaddrs* list = nullptr;
  if (::getifaddrs(&list) != 0) {
    return std::unexpected("getifaddrs: " + Errno(errno));
  }
  std::vector<InterfaceAddress> out;
  for (const ifaddrs* a = list; a != nullptr; a = a->ifa_next) {
    if (a->ifa_addr == nullptr || a->ifa_name == nullptr) {
      continue;
    }
    InterfaceAddress address;
    address.interface = a->ifa_name;
    address.up = (a->ifa_flags & IFF_UP) != 0;
    address.loopback = (a->ifa_flags & IFF_LOOPBACK) != 0;
    if (a->ifa_addr->sa_family == AF_INET) {
      sockaddr_in four{};
      std::memcpy(&four, a->ifa_addr, sizeof four);
      std::memcpy(address.bytes.data(), &four.sin_addr, 4);
    } else if (a->ifa_addr->sa_family == AF_INET6) {
      sockaddr_in6 six{};
      std::memcpy(&six, a->ifa_addr, sizeof six);
      std::memcpy(address.bytes.data(), &six.sin6_addr, 16);
      address.ipv6 = true;
    } else {
      continue;
    }
    out.push_back(std::move(address));
  }
  ::freeifaddrs(list);
  return out;
}

namespace {

std::optional<std::string> LookUp(const InterfaceAddress& address) {
  sockaddr_storage storage{};
  socklen_t size = 0;
  if (address.ipv6) {
    sockaddr_in6 six{};
    six.sin6_family = AF_INET6;
    std::memcpy(&six.sin6_addr, address.bytes.data(), 16);
    std::memcpy(&storage, &six, sizeof six);
    size = sizeof six;
  } else {
    sockaddr_in four{};
    four.sin_family = AF_INET;
    std::memcpy(&four.sin_addr, address.bytes.data(), 4);
    std::memcpy(&storage, &four, sizeof four);
    size = sizeof four;
  }
  std::array<char, NI_MAXHOST> host{};
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): the sockets API
  if (::getnameinfo(reinterpret_cast<const sockaddr*>(&storage), size, host.data(), host.size(),
                    nullptr, 0, NI_NAMEREQD) != 0) {
    return std::nullopt;
  }
  std::string name = Lower(host.data());
  while (name.ends_with('.')) {
    name.pop_back();
  }
  if (name.empty()) {
    return std::nullopt;
  }
  return name;
}

}  // namespace

std::optional<std::string> ReverseName(const InterfaceAddress& address,
                                       std::chrono::milliseconds limit) {
  // Shared with the lookup's thread, which may outlive this call.
  struct Lookup {
    std::mutex mutex;
    std::condition_variable done_cv;
    bool done = false;
    std::optional<std::string> name;
  };
  auto lookup = std::make_shared<Lookup>();
  std::thread([lookup, address] {
    std::optional<std::string> name = LookUp(address);
    const std::scoped_lock lock(lookup->mutex);
    lookup->name = std::move(name);
    lookup->done = true;
    lookup->done_cv.notify_all();
  }).detach();  // owns what it touches; a late answer is dropped with it
  std::unique_lock lock(lookup->mutex);
  if (!lookup->done_cv.wait_for(lock, limit, [&] { return lookup->done; })) {
    return std::nullopt;
  }
  return lookup->name;
}

std::string HostName() {
  std::array<char, 256> name{};
  if (::gethostname(name.data(), name.size() - 1) != 0) {
    return {};
  }
  return Lower(name.data());
}

namespace {

std::string NormalizeDns(std::string_view raw) {
  while (!raw.empty() && (raw.front() == ' ' || raw.front() == '\t' || raw.front() == '\r' ||
                          raw.front() == '\n')) {
    raw.remove_prefix(1);
  }
  while (!raw.empty() && (raw.back() == ' ' || raw.back() == '\t' || raw.back() == '\r' ||
                          raw.back() == '\n')) {
    raw.remove_suffix(1);
  }
  std::string out = Lower(std::string(raw));
  while (out.ends_with('.')) {
    out.pop_back();
  }
  return out;
}

bool IsIpLiteral(std::string_view text) {
  const std::string s(text);
  struct in_addr v4{};
  struct in6_addr v6{};
  return ::inet_pton(AF_INET, s.c_str(), &v4) == 1 || ::inet_pton(AF_INET6, s.c_str(), &v6) == 1;
}

bool IsLocalhostName(std::string_view name) {
  return name == "localhost" || name == "localhost.localdomain" || name == "ip6-localhost" ||
         name == "ip6-loopback";
}

bool IsUsableNonLoopback(const InterfaceAddress& a) {
  if (!a.up || a.loopback) {
    return false;
  }
  if (!a.ipv6) {
    if (a.bytes[0] == 0 && a.bytes[1] == 0 && a.bytes[2] == 0 && a.bytes[3] == 0) {
      return false;  // 0.0.0.0
    }
    if (a.bytes[0] == 127) {
      return false;  // 127.0.0.0/8
    }
    return true;
  }
  const bool all_zero = std::all_of(a.bytes.begin(), a.bytes.end(),
                                    [](std::uint8_t b) { return b == 0; });
  if (all_zero) {
    return false;  // ::
  }
  const bool is_v6_loopback =
      std::all_of(a.bytes.begin(), a.bytes.begin() + 15, [](std::uint8_t b) { return b == 0; }) &&
      a.bytes[15] == 1;
  if (is_v6_loopback) {
    return false;  // ::1
  }
  if (a.bytes[0] == 0xFE && (a.bytes[1] & 0xC0U) == 0x80U) {
    return false;  // fe80::/10 link-local
  }
  return true;
}

bool IsTailscaleAddress(const InterfaceAddress& a) {
  if (!a.ipv6) {
    return a.interface.starts_with("tailscale") && a.bytes[0] == 100 &&
           (a.bytes[1] & 0xC0U) == 64U;
  }
  const bool in_ts_v6 = a.bytes[0] == 0xFD && a.bytes[1] == 0x7A && a.bytes[2] == 0x11 &&
                        a.bytes[3] == 0x5C && a.bytes[4] == 0xA1 && a.bytes[5] == 0xE0;
  return a.interface.starts_with("tailscale") || in_ts_v6;
}

struct CanonicalResolution {
  std::string canon_name;
  std::vector<std::string> ips;
};

std::optional<CanonicalResolution> ResolveHostBounded(std::string_view name,
                                                      std::chrono::milliseconds limit) {
  if (name.empty() || limit.count() <= 0) {
    return std::nullopt;
  }
  struct Lookup {
    std::mutex mutex;
    std::condition_variable done_cv;
    bool done = false;
    std::optional<CanonicalResolution> result;
  };
  auto lookup = std::make_shared<Lookup>();
  std::string query(name);
  std::thread([lookup, query = std::move(query)] {
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_CANONNAME;
    addrinfo* res = nullptr;
    std::optional<CanonicalResolution> out;
    if (::getaddrinfo(query.c_str(), nullptr, &hints, &res) == 0 && res != nullptr) {
      CanonicalResolution r;
      if (res->ai_canonname != nullptr) {
        const std::string c = NormalizeDns(res->ai_canonname);
        if (!c.empty() && !IsIpLiteral(c) && !IsLocalhostName(c)) {
          r.canon_name = c;
        }
      }
      for (const addrinfo* p = res; p != nullptr; p = p->ai_next) {
        if (p->ai_addr == nullptr) {
          continue;
        }
        std::array<char, INET6_ADDRSTRLEN> buf{};
        if (p->ai_family == AF_INET) {
          sockaddr_in four{};
          std::memcpy(&four, p->ai_addr, sizeof four);
          if (::inet_ntop(AF_INET, &four.sin_addr, buf.data(), buf.size()) != nullptr) {
            r.ips.emplace_back(buf.data());
          }
        } else if (p->ai_family == AF_INET6) {
          sockaddr_in6 six{};
          std::memcpy(&six, p->ai_addr, sizeof six);
          if (::inet_ntop(AF_INET6, &six.sin6_addr, buf.data(), buf.size()) != nullptr) {
            r.ips.emplace_back(buf.data());
          }
        }
      }
      ::freeaddrinfo(res);
      out = std::move(r);
    }
    const std::scoped_lock lock(lookup->mutex);
    lookup->result = std::move(out);
    lookup->done = true;
    lookup->done_cv.notify_all();
  }).detach();
  std::unique_lock lock(lookup->mutex);
  if (!lookup->done_cv.wait_for(lock, limit, [&] { return lookup->done; })) {
    return std::nullopt;
  }
  return lookup->result;
}

std::vector<std::string> ReadSearchDomains() {
  const auto text = ReadSmallFile("/etc/resolv.conf");
  if (!text) {
    return {};
  }
  std::set<std::string> seen;
  std::vector<std::string> out;
  std::istringstream iss(*text);
  std::string line;
  while (std::getline(iss, line)) {
    const std::size_t hash = line.find_first_of("#;");
    if (hash != std::string::npos) {
      line.resize(hash);
    }
    std::istringstream ls(line);
    std::string directive;
    if (!(ls >> directive)) {
      continue;
    }
    if (directive != "search" && directive != "domain") {
      continue;
    }
    std::string domain;
    while (ls >> domain) {
      std::string norm = NormalizeDns(domain);
      while (norm.starts_with('.')) {
        norm.erase(norm.begin());
      }
      if (!norm.empty() && !IsIpLiteral(norm) && !IsLocalhostName(norm) &&
          seen.insert(norm).second) {
        out.push_back(std::move(norm));
      }
      if (directive == "domain") {
        break;
      }
    }
  }
  return out;
}

std::string CanonicalFqdnFromEtcHosts(std::string_view short_host,
                                      const std::set<std::string>& local_ips) {
  const auto text = ReadSmallFile("/etc/hosts");
  if (!text) {
    return {};
  }
  std::istringstream iss(*text);
  std::string line;
  while (std::getline(iss, line)) {
    const std::size_t hash = line.find('#');
    if (hash != std::string::npos) {
      line.resize(hash);
    }
    std::istringstream ls(line);
    std::string ip_raw;
    if (!(ls >> ip_raw)) {
      continue;
    }
    // Canonicalize the IP token so IPv6 formatting matches inet_ntop.
    std::string ip_canon;
    {
      struct in_addr v4{};
      struct in6_addr v6{};
      std::array<char, INET6_ADDRSTRLEN> buf{};
      if (::inet_pton(AF_INET, ip_raw.c_str(), &v4) == 1 &&
          ::inet_ntop(AF_INET, &v4, buf.data(), buf.size()) != nullptr) {
        ip_canon = buf.data();
      } else if (::inet_pton(AF_INET6, ip_raw.c_str(), &v6) == 1 &&
                 ::inet_ntop(AF_INET6, &v6, buf.data(), buf.size()) != nullptr) {
        ip_canon = buf.data();
      } else {
        continue;
      }
    }
    const bool matches_local_ip = local_ips.contains(ip_canon);
    const bool is_loopback_entry = ip_canon == "127.0.1.1" || ip_canon == "127.0.0.1" ||
                                   ip_canon == "::1";
    if (!matches_local_ip && !is_loopback_entry) {
      continue;
    }
    std::vector<std::string> aliases;
    std::string tok;
    while (ls >> tok) {
      const std::string norm = NormalizeDns(tok);
      if (!norm.empty() && !IsIpLiteral(norm) && !IsLocalhostName(norm)) {
        aliases.push_back(norm);
      }
    }
    bool matches_host = matches_local_ip;
    if (!matches_host && !short_host.empty()) {
      for (const std::string& a : aliases) {
        if (a == short_host || a.starts_with(std::string(short_host) + ".")) {
          matches_host = true;
          break;
        }
      }
    }
    if (!matches_host) {
      continue;
    }
    for (const std::string& a : aliases) {
      if (a.find('.') != std::string::npos) {
        return a;
      }
    }
  }
  return {};
}

}  // namespace

NodeIdentity DiscoverNodeIdentity(std::chrono::milliseconds lookup_budget) {
  NodeIdentity id;
  const std::string raw_host = NormalizeDns(HostName());
  if (!raw_host.empty() && !IsIpLiteral(raw_host)) {
    const std::size_t dot = raw_host.find('.');
    id.short_hostname = (dot == std::string::npos) ? raw_host : raw_host.substr(0, dot);
    if (dot != std::string::npos && !IsLocalhostName(raw_host)) {
      id.canonical_fqdn = raw_host;
    }
  }

  std::set<std::string> non_loopback_set;
  std::set<std::string> tailscale_ip_set;
  std::vector<InterfaceAddress> usable_addrs;
  if (auto addrs = ReadInterfaceAddresses(); addrs.has_value()) {
    for (const InterfaceAddress& a : *addrs) {
      if (!IsUsableNonLoopback(a)) {
        continue;
      }
      const std::string text = a.Text();
      if (text.empty()) {
        continue;
      }
      if (non_loopback_set.insert(text).second) {
        usable_addrs.push_back(a);
      }
      if (IsTailscaleAddress(a)) {
        tailscale_ip_set.insert(text);
      }
    }
  }
  id.non_loopback_ips.assign(non_loopback_set.begin(), non_loopback_set.end());
  id.tailscale_ips.assign(tailscale_ip_set.begin(), tailscale_ip_set.end());

  const auto deadline = std::chrono::steady_clock::now() + lookup_budget;
  const auto remaining = [deadline] {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        deadline - std::chrono::steady_clock::now());
  };

  // Canonical FQDN via getaddrinfo(AI_CANONNAME), falling back to /etc/hosts.
  if (id.canonical_fqdn.empty() && !raw_host.empty()) {
    if (const auto res = ResolveHostBounded(raw_host, remaining()); res.has_value() &&
        !res->canon_name.empty() && res->canon_name.find('.') != std::string::npos) {
      id.canonical_fqdn = res->canon_name;
    }
  }
  if (id.canonical_fqdn.empty()) {
    id.canonical_fqdn = CanonicalFqdnFromEtcHosts(id.short_hostname, non_loopback_set);
  }

  // Reverse-DNS PTR names for all concrete non-loopback interface addresses.
  std::set<std::string> ptr_set;
  std::set<std::string> ts_dns_set;
  for (const InterfaceAddress& a : usable_addrs) {
    const auto left = remaining();
    if (left.count() <= 0) {
      break;
    }
    const auto ptr = ReverseName(a, left);
    if (!ptr.has_value()) {
      continue;
    }
    const std::string norm = NormalizeDns(*ptr);
    if (norm.empty() || IsIpLiteral(norm) || IsLocalhostName(norm)) {
      continue;
    }
    if (norm.ends_with(".ts.net") && !IsTailscaleAddress(a)) {
      continue;
    }
    ptr_set.insert(norm);
    if (IsTailscaleAddress(a) && norm.ends_with(".ts.net")) {
      ts_dns_set.insert(norm);
    }
  }
  id.ptr_fqdns.assign(ptr_set.begin(), ptr_set.end());
  id.tailscale_dns_names.assign(ts_dns_set.begin(), ts_dns_set.end());

  // Search-domain FQDNs from /etc/resolv.conf, included ONLY when they resolve
  // to one of this node's concrete non-loopback local interface IPs.
  if (!id.short_hostname.empty() && !non_loopback_set.empty()) {
    std::set<std::string> search_set;
    for (const std::string& domain : ReadSearchDomains()) {
      const auto left = remaining();
      if (left.count() <= 0) {
        break;
      }
      const std::string candidate = id.short_hostname + "." + domain;
      if (candidate == id.canonical_fqdn || ptr_set.contains(candidate)) {
        // Still record in search_domain_fqdns if it resolves to a local IP.
      }
      const auto res = ResolveHostBounded(candidate, left);
      if (!res.has_value()) {
        continue;
      }
      const bool hits_local = std::any_of(
          res->ips.begin(), res->ips.end(),
          [&](const std::string& resolved_ip) { return non_loopback_set.contains(resolved_ip); });
      if (hits_local) {
        search_set.insert(candidate);
      }
    }
    id.search_domain_fqdns.assign(search_set.begin(), search_set.end());
  }

  return id;
}

std::uint64_t OpenFileLimit() {
  rlimit limit{};
  if (::getrlimit(RLIMIT_NOFILE, &limit) != 0 || limit.rlim_cur == RLIM_INFINITY) {
    return std::numeric_limits<std::uint64_t>::max();
  }
  return static_cast<std::uint64_t>(limit.rlim_cur);
}

std::uint64_t RaiseOpenFileLimit(std::uint64_t want) {
  rlimit limit{};
  if (::getrlimit(RLIMIT_NOFILE, &limit) != 0) {
    return 0;
  }
  if (limit.rlim_cur != RLIM_INFINITY && limit.rlim_cur < want) {
    const rlim_t raised =
        limit.rlim_max == RLIM_INFINITY ? want : std::min<rlim_t>(limit.rlim_max, want);
    if (raised > limit.rlim_cur) {
      rlimit next = limit;
      next.rlim_cur = raised;
      if (::setrlimit(RLIMIT_NOFILE, &next) == 0) {
        limit = next;
      }
    }
  }
  return limit.rlim_cur == RLIM_INFINITY ? std::numeric_limits<std::uint64_t>::max()
                                         : static_cast<std::uint64_t>(limit.rlim_cur);
}

}  // namespace llmp::platform
