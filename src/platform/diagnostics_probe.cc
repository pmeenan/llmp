// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "platform/diagnostics_probe.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <termios.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "platform/files.h"
#include "platform/process.h"

namespace llmp::platform {
namespace {

constexpr std::size_t kMaxCommandOutput = std::size_t{256} * 1024;
constexpr std::size_t kMaxSecretBytes = std::size_t{64} * 1024;
constexpr auto kCommandTimeout = std::chrono::milliseconds(2000);

std::string ErrnoStr(int error) { return std::strerror(error); }  // NOLINT(concurrency-mt-unsafe)

class UniqueFd {
 public:
  explicit UniqueFd(int fd = -1) noexcept : fd_(fd) {}
  UniqueFd(const UniqueFd&) = delete;
  UniqueFd& operator=(const UniqueFd&) = delete;
  UniqueFd(UniqueFd&& other) noexcept : fd_(std::exchange(other.fd_, -1)) {}
  UniqueFd& operator=(UniqueFd&& other) noexcept {
    if (this != &other) {
      Reset();
      fd_ = std::exchange(other.fd_, -1);
    }
    return *this;
  }
  ~UniqueFd() { Reset(); }

  int get() const noexcept { return fd_; }
  void Reset(int fd = -1) noexcept {
    if (fd_ >= 0) {
      (void)::close(fd_);
    }
    fd_ = fd;
  }

 private:
  int fd_ = -1;
};

std::string LowerAscii(std::string_view sv) {
  std::string out(sv);
  for (char& c : out) {
    if (c >= 'A' && c <= 'Z') {
      c = static_cast<char>(c - 'A' + 'a');
    }
  }
  return out;
}

std::string TrimAscii(std::string_view sv) {
  while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front())) != 0) {
    sv.remove_prefix(1);
  }
  while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back())) != 0) {
    sv.remove_suffix(1);
  }
  return std::string(sv);
}

std::optional<std::filesystem::path> FindExecutable(
    std::string_view name, std::initializer_list<std::string_view> fallbacks) {
  if (name.empty() || name.find('/') != std::string_view::npos) {
    return std::nullopt;
  }
  auto is_exec = [](const std::filesystem::path& p) {
    struct stat st{};
    return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode) && ::access(p.c_str(), X_OK) == 0;
  };
  for (const std::string_view dir : fallbacks) {
    std::filesystem::path p = std::filesystem::path(dir) / name;
    if (is_exec(p)) {
      return p;
    }
  }
  if (const char* path_env = std::getenv("PATH"); path_env != nullptr && path_env[0] != '\0') {
    std::string_view rest(path_env);
    while (!rest.empty()) {
      const std::size_t sep = rest.find(':');
      const std::string_view entry = (sep == std::string_view::npos) ? rest : rest.substr(0, sep);
      if (!entry.empty()) {
        std::filesystem::path p = std::filesystem::path(entry) / name;
        if (is_exec(p)) {
          return p;
        }
      }
      if (sep == std::string_view::npos) {
        break;
      }
      rest.remove_prefix(sep + 1);
    }
  }
  return std::nullopt;
}

std::expected<CapturedProcess, std::string> RunBounded(const std::filesystem::path& program,
                                                       std::initializer_list<std::string> args,
                                                       std::chrono::milliseconds timeout) {
  const std::vector<std::string> argv(args.begin(), args.end());
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  return RunCapturing(program, argv, "", kMaxCommandOutput,
                      [deadline] { return std::chrono::steady_clock::now() >= deadline; });
}

std::optional<std::uint64_t> FindListeningSocketInode(const char* proc_path, std::uint16_t port) {
  const auto content = ReadSmallFile(proc_path, std::size_t{4} << 20);
  if (!content) {
    return std::nullopt;
  }
  std::istringstream iss(*content);
  std::string line;
  // Skip header line.
  if (!std::getline(iss, line)) {
    return std::nullopt;
  }
  while (std::getline(iss, line)) {
    std::istringstream ls(line);
    std::string sl;
    std::string local_addr;
    std::string rem_addr;
    std::string state;
    std::string tx_rx;
    std::string tr_tm;
    std::string retrnsmt;
    std::string uid;
    std::string timeout;
    std::uint64_t inode = 0;
    if (!(ls >> sl >> local_addr >> rem_addr >> state >> tx_rx >> tr_tm >> retrnsmt >> uid >>
          timeout >> inode)) {
      continue;
    }
    if (state != "0A") {  // TCP_LISTEN
      continue;
    }
    const std::size_t colon = local_addr.rfind(':');
    if (colon == std::string::npos) {
      continue;
    }
    unsigned int parsed_port = 0;
    const std::string port_hex = local_addr.substr(colon + 1);
    if (std::sscanf(port_hex.c_str(), "%x", &parsed_port) != 1 ||
        parsed_port != static_cast<unsigned int>(port)) {
      continue;
    }
    if (inode != 0) {
      return inode;
    }
  }
  return std::nullopt;
}

std::string LookupSocketOwnerSummary(std::uint16_t port) {
  std::optional<std::uint64_t> inode = FindListeningSocketInode("/proc/net/tcp", port);
  if (!inode) {
    inode = FindListeningSocketInode("/proc/net/tcp6", port);
  }
  if (!inode) {
    return {};
  }
  const std::string target = std::format("socket:[{}]", *inode);
  const auto proc_entries = ListDirectory("/proc");
  if (proc_entries) {
    for (const std::string& entry : *proc_entries) {
      if (entry.empty() ||
          !std::all_of(entry.begin(), entry.end(),
                       [](unsigned char c) { return std::isdigit(c) != 0; })) {
        continue;
      }
      const std::filesystem::path fd_dir = std::filesystem::path("/proc") / entry / "fd";
      std::error_code ec;
      if (!std::filesystem::is_directory(fd_dir, ec)) {
        continue;
      }
      std::filesystem::directory_iterator it(fd_dir, ec);
      const std::filesystem::directory_iterator end;
      for (; !ec && it != end; it.increment(ec)) {
        std::error_code link_ec;
        const auto link = std::filesystem::read_symlink(it->path(), link_ec);
        if (!link_ec && link.string() == target) {
          const auto comm = ReadFirstLine(std::filesystem::path("/proc") / entry / "comm");
          if (comm && !comm->empty()) {
            return std::format("{} (pid {})", *comm, entry);
          }
          return std::format("pid {}", entry);
        }
      }
    }
  }
  return std::format("in use (socket inode {}; owner unreadable without privileges)", *inode);
}

PortProbeResult TryBindSingle(const sockaddr* addr, socklen_t len, int family,
                              std::uint16_t port) {
  UniqueFd fd(::socket(family, SOCK_STREAM | SOCK_CLOEXEC, 0));
  if (fd.get() < 0) {
    return {.state = PortState::kError, .owner_summary = {}, .error = ErrnoStr(errno)};
  }
  int reuse = 1;
  (void)::setsockopt(fd.get(), SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
  if (family == AF_INET6) {
    int v6only = 1;
    (void)::setsockopt(fd.get(), IPPROTO_IPV6, IPV6_V6ONLY, &v6only, sizeof(v6only));
  }
  if (::bind(fd.get(), addr, len) == 0) {
    return {.state = PortState::kFree, .owner_summary = {}, .error = {}};
  }
  const int err = errno;
  if (err == EADDRINUSE) {
    return {.state = PortState::kListening,
            .owner_summary = LookupSocketOwnerSummary(port),
            .error = {}};
  }
  if (err == EACCES) {
    // Unprivileged callers cannot bind <1024; still report kListening if a
    // listener exists in /proc/net/tcp*.
    if (FindListeningSocketInode("/proc/net/tcp", port).has_value() ||
        FindListeningSocketInode("/proc/net/tcp6", port).has_value()) {
      return {.state = PortState::kListening,
              .owner_summary = LookupSocketOwnerSummary(port),
              .error = {}};
    }
  }
  return {.state = PortState::kError, .owner_summary = {}, .error = ErrnoStr(err)};
}

// Minimal, bounded recursive-descent JSON parser for `tailscale status --json`
// and `tailscale serve status --json` so src/platform stays dependency-free.
struct JsonVal {
  using Array = std::vector<JsonVal>;
  using Object = std::map<std::string, JsonVal>;
  std::variant<std::nullptr_t, bool, double, std::string, Array, Object> data = nullptr;

  const Object* AsObject() const { return std::get_if<Object>(&data); }
  const Array* AsArray() const { return std::get_if<Array>(&data); }
  const std::string* AsString() const { return std::get_if<std::string>(&data); }
  const bool* AsBool() const { return std::get_if<bool>(&data); }

  const JsonVal* Get(const std::string& key) const {
    const Object* obj = AsObject();
    if (obj == nullptr) {
      return nullptr;
    }
    const auto it = obj->find(key);
    return it == obj->end() ? nullptr : &it->second;
  }
};

class MiniJsonParser {
 public:
  explicit MiniJsonParser(std::string_view input) : s_(input) {}

  std::optional<JsonVal> Parse() {
    SkipWs();
    auto val = ParseValue(0);
    if (!val) {
      return std::nullopt;
    }
    SkipWs();
    if (pos_ != s_.size()) {
      return std::nullopt;
    }
    return val;
  }

 private:
  static constexpr int kMaxDepth = 32;

  void SkipWs() {
    while (pos_ < s_.size() &&
           (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) {
      ++pos_;
    }
  }

  bool Consume(std::string_view lit) {
    if (s_.substr(pos_, lit.size()) == lit) {
      pos_ += lit.size();
      return true;
    }
    return false;
  }

  std::optional<std::string> ParseString() {
    if (pos_ >= s_.size() || s_[pos_] != '"') {
      return std::nullopt;
    }
    ++pos_;
    std::string out;
    while (pos_ < s_.size()) {
      const char c = s_[pos_++];
      if (c == '"') {
        return out;
      }
      if (c == '\\') {
        if (pos_ >= s_.size()) {
          return std::nullopt;
        }
        const char esc = s_[pos_++];
        switch (esc) {
          case '"':
          case '\\':
          case '/':
            out.push_back(esc);
            break;
          case 'b':
            out.push_back('\b');
            break;
          case 'f':
            out.push_back('\f');
            break;
          case 'n':
            out.push_back('\n');
            break;
          case 'r':
            out.push_back('\r');
            break;
          case 't':
            out.push_back('\t');
            break;
          case 'u': {
            if (pos_ + 4 > s_.size()) {
              return std::nullopt;
            }
            unsigned int code = 0;
            for (int i = 0; i < 4; ++i) {
              const char h = s_[pos_++];
              code <<= 4;
              if (h >= '0' && h <= '9') {
                code |= static_cast<unsigned int>(h - '0');
              } else if (h >= 'a' && h <= 'f') {
                code |= static_cast<unsigned int>(h - 'a' + 10);
              } else if (h >= 'A' && h <= 'F') {
                code |= static_cast<unsigned int>(h - 'A' + 10);
              } else {
                return std::nullopt;
              }
            }
            if (code < 0x80) {
              out.push_back(static_cast<char>(code));
            } else if (code < 0x800) {
              out.push_back(static_cast<char>(0xC0 | (code >> 6)));
              out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
            } else {
              out.push_back(static_cast<char>(0xE0 | (code >> 12)));
              out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
              out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
            }
            break;
          }
          default:
            return std::nullopt;
        }
      } else {
        out.push_back(c);
      }
    }
    return std::nullopt;
  }

  std::optional<JsonVal> ParseNumber() {
    const std::size_t start = pos_;
    if (pos_ < s_.size() && s_[pos_] == '-') {
      ++pos_;
    }
    if (pos_ >= s_.size() || std::isdigit(static_cast<unsigned char>(s_[pos_])) == 0) {
      return std::nullopt;
    }
    while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_])) != 0) {
      ++pos_;
    }
    if (pos_ < s_.size() && s_[pos_] == '.') {
      ++pos_;
      while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_])) != 0) {
        ++pos_;
      }
    }
    if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
      ++pos_;
      if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) {
        ++pos_;
      }
      while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_])) != 0) {
        ++pos_;
      }
    }
    const std::string tok(s_.substr(start, pos_ - start));
    char* end = nullptr;
    const double v = std::strtod(tok.c_str(), &end);
    if (end != tok.c_str() + tok.size()) {
      return std::nullopt;
    }
    return JsonVal{.data = v};
  }

  std::optional<JsonVal> ParseValue(int depth) {
    if (depth > kMaxDepth) {
      return std::nullopt;
    }
    SkipWs();
    if (pos_ >= s_.size()) {
      return std::nullopt;
    }
    const char c = s_[pos_];
    if (c == '{') {
      ++pos_;
      JsonVal::Object obj;
      SkipWs();
      if (pos_ < s_.size() && s_[pos_] == '}') {
        ++pos_;
        return JsonVal{.data = std::move(obj)};
      }
      while (true) {
        SkipWs();
        auto key = ParseString();
        if (!key) {
          return std::nullopt;
        }
        SkipWs();
        if (pos_ >= s_.size() || s_[pos_] != ':') {
          return std::nullopt;
        }
        ++pos_;
        auto val = ParseValue(depth + 1);
        if (!val) {
          return std::nullopt;
        }
        obj.insert_or_assign(std::move(*key), std::move(*val));
        SkipWs();
        if (pos_ < s_.size() && s_[pos_] == ',') {
          ++pos_;
          continue;
        }
        if (pos_ < s_.size() && s_[pos_] == '}') {
          ++pos_;
          return JsonVal{.data = std::move(obj)};
        }
        return std::nullopt;
      }
    }
    if (c == '[') {
      ++pos_;
      JsonVal::Array arr;
      SkipWs();
      if (pos_ < s_.size() && s_[pos_] == ']') {
        ++pos_;
        return JsonVal{.data = std::move(arr)};
      }
      while (true) {
        auto val = ParseValue(depth + 1);
        if (!val) {
          return std::nullopt;
        }
        arr.push_back(std::move(*val));
        SkipWs();
        if (pos_ < s_.size() && s_[pos_] == ',') {
          ++pos_;
          continue;
        }
        if (pos_ < s_.size() && s_[pos_] == ']') {
          ++pos_;
          return JsonVal{.data = std::move(arr)};
        }
        return std::nullopt;
      }
    }
    if (c == '"') {
      auto str = ParseString();
      if (!str) {
        return std::nullopt;
      }
      return JsonVal{.data = std::move(*str)};
    }
    if (Consume("true")) {
      return JsonVal{.data = true};
    }
    if (Consume("false")) {
      return JsonVal{.data = false};
    }
    if (Consume("null")) {
      return JsonVal{.data = nullptr};
    }
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c)) != 0) {
      return ParseNumber();
    }
    return std::nullopt;
  }

  std::string_view s_;
  std::size_t pos_ = 0;
};

bool ParseHostPort(std::string_view host_port, std::string& host_out, std::uint16_t& port_out) {
  const std::size_t colon = host_port.rfind(':');
  if (colon == std::string_view::npos || colon + 1 >= host_port.size()) {
    return false;
  }
  const std::string port_str(host_port.substr(colon + 1));
  char* end = nullptr;
  const long port = std::strtol(port_str.c_str(), &end, 10);
  if (end != port_str.c_str() + port_str.size() || port <= 0 || port > 65535) {
    return false;
  }
  host_out = LowerAscii(host_port.substr(0, colon));
  while (host_out.ends_with('.')) {
    host_out.pop_back();
  }
  port_out = static_cast<std::uint16_t>(port);
  return true;
}

bool ContainsAsciiCaseInsensitive(std::string_view haystack, std::string_view needle) {
  const std::string h = LowerAscii(haystack);
  const std::string n = LowerAscii(needle);
  return h.find(n) != std::string::npos;
}

std::string ReadLineBounded(int fd, std::size_t max_bytes) {
  std::string out;
  char ch = '\0';
  while (out.size() < max_bytes) {
    const ssize_t n = ::read(fd, &ch, 1);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      break;
    }
    if (n == 0) {
      break;
    }
    if (ch == '\n') {
      break;
    }
    out.push_back(ch);
  }
  while (!out.empty() && (out.back() == '\r' || out.back() == '\n')) {
    out.pop_back();
  }
  return out;
}

}  // namespace

PortProbeResult ProbePort(std::string_view host, std::uint16_t port) {
  if (port == 0) {
    return {.state = PortState::kError, .owner_summary = {}, .error = "port must be non-zero"};
  }
  const std::string h = LowerAscii(TrimAscii(host));
  if (h.empty() || h == "*" || h == "0.0.0.0") {
    sockaddr_in v4{};
    v4.sin_family = AF_INET;
    v4.sin_addr.s_addr = htonl(INADDR_ANY);
    v4.sin_port = htons(port);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): sockets API
    auto r4 = TryBindSingle(reinterpret_cast<const sockaddr*>(&v4), sizeof(v4), AF_INET, port);
    if (r4.state == PortState::kListening || r4.state == PortState::kError) {
      return r4;
    }
    if (h.empty() || h == "*") {
      sockaddr_in6 v6{};
      v6.sin6_family = AF_INET6;
      v6.sin6_addr = in6addr_any;
      v6.sin6_port = htons(port);
      // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): sockets API
      auto r6 = TryBindSingle(reinterpret_cast<const sockaddr*>(&v6), sizeof(v6), AF_INET6, port);
      if (r6.state == PortState::kListening) {
        return r6;
      }
    }
    return r4;
  }
  if (h == "::") {
    sockaddr_in6 v6{};
    v6.sin6_family = AF_INET6;
    v6.sin6_addr = in6addr_any;
    v6.sin6_port = htons(port);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): sockets API
    return TryBindSingle(reinterpret_cast<const sockaddr*>(&v6), sizeof(v6), AF_INET6, port);
  }
  if (h == "localhost") {
    sockaddr_in v4{};
    v4.sin_family = AF_INET;
    v4.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    v4.sin_port = htons(port);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): sockets API
    auto r4 = TryBindSingle(reinterpret_cast<const sockaddr*>(&v4), sizeof(v4), AF_INET, port);
    if (r4.state == PortState::kListening || r4.state == PortState::kError) {
      return r4;
    }
    sockaddr_in6 v6{};
    v6.sin6_family = AF_INET6;
    v6.sin6_addr = in6addr_loopback;
    v6.sin6_port = htons(port);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): sockets API
    auto r6 = TryBindSingle(reinterpret_cast<const sockaddr*>(&v6), sizeof(v6), AF_INET6, port);
    if (r6.state == PortState::kListening) {
      return r6;
    }
    return r4;
  }
  struct in_addr v4_addr{};
  if (::inet_pton(AF_INET, h.c_str(), &v4_addr) == 1) {
    sockaddr_in v4{};
    v4.sin_family = AF_INET;
    v4.sin_addr = v4_addr;
    v4.sin_port = htons(port);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): sockets API
    return TryBindSingle(reinterpret_cast<const sockaddr*>(&v4), sizeof(v4), AF_INET, port);
  }
  struct in6_addr v6_addr{};
  if (::inet_pton(AF_INET6, h.c_str(), &v6_addr) == 1) {
    sockaddr_in6 v6{};
    v6.sin6_family = AF_INET6;
    v6.sin6_addr = v6_addr;
    v6.sin6_port = htons(port);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): sockets API
    return TryBindSingle(reinterpret_cast<const sockaddr*>(&v6), sizeof(v6), AF_INET6, port);
  }
  return {.state = PortState::kError,
          .owner_summary = {},
          .error = std::format("unsupported host literal \"{}\"", host)};
}

FirewallStatus ProbeFirewall(std::uint16_t port) {
  FirewallStatus status;

  // 1. Check ufw via /etc/ufw/ufw.conf (no sudo required).
  const auto ufw_bin = FindExecutable("ufw", {"/usr/sbin", "/sbin"});
  if (const auto conf = ReadSmallFile("/etc/ufw/ufw.conf"); conf.has_value()) {
    std::istringstream iss(*conf);
    std::string line;
    bool ufw_enabled = false;
    while (std::getline(iss, line)) {
      const std::string t = TrimAscii(line);
      if (t.starts_with('#') || t.empty()) {
        continue;
      }
      if (LowerAscii(t) == "enabled=yes") {
        ufw_enabled = true;
        break;
      }
    }
    status.kind = FirewallKind::kUfw;
    status.active = ufw_enabled;
    if (ufw_enabled) {
      status.summary = "ufw is enabled (/etc/ufw/ufw.conf)";
      if (port > 0) {
        status.allow_hint = std::format("sudo ufw allow {}/tcp", port);
      }
      return status;
    }
    status.summary = "ufw is installed but disabled";
    return status;
  }
  if (ufw_bin.has_value()) {
    if (const auto systemctl = FindExecutable("systemctl", {"/bin", "/usr/bin"});
        systemctl.has_value()) {
      const auto res = RunBounded(*systemctl, {"is-active", "ufw"}, kCommandTimeout);
      if (res && !res->cancelled && TrimAscii(res->out) == "active") {
        status.kind = FirewallKind::kUfw;
        status.active = true;
        status.summary = "ufw service is active";
        if (port > 0) {
          status.allow_hint = std::format("sudo ufw allow {}/tcp", port);
        }
        return status;
      }
    }
  }

  // 2. Check firewalld via systemctl / pid file (no sudo required).
  const auto fwd_bin = FindExecutable("firewall-cmd", {"/usr/bin", "/bin", "/usr/sbin"});
  if (fwd_bin.has_value()) {
    bool active = false;
    std::error_code ec;
    if (std::filesystem::exists("/run/firewalld.pid", ec)) {
      active = true;
    } else if (const auto systemctl = FindExecutable("systemctl", {"/bin", "/usr/bin"});
               systemctl.has_value()) {
      const auto res = RunBounded(*systemctl, {"is-active", "firewalld"}, kCommandTimeout);
      if (res && !res->cancelled && TrimAscii(res->out) == "active") {
        active = true;
      }
    }
    status.kind = FirewallKind::kFirewalld;
    status.active = active;
    if (active) {
      status.summary = "firewalld is active";
      if (port > 0) {
        status.allow_hint = std::format(
            "sudo firewall-cmd --permanent --add-port={}/tcp && sudo firewall-cmd --reload", port);
      }
      return status;
    }
    status.summary = "firewalld is installed but inactive";
    return status;
  }

  status.kind = FirewallKind::kNoneDetected;
  status.active = false;
  status.summary = "no active ufw or firewalld detected";
  return status;
}

SystemdServiceStatus ProbeSystemdService(std::string_view unit_name, bool user_mode) {
  SystemdServiceStatus status;
  std::error_code ec;
  status.cgroup_v2 = std::filesystem::exists("/sys/fs/cgroup/cgroup.controllers", ec);
  if (unit_name.empty() || unit_name.front() == '-' ||
      unit_name.find_first_of(std::string_view("\r\n\0", 3)) != std::string_view::npos) {
    status.summary = "invalid systemd unit name";
    return status;
  }

  if (status.cgroup_v2 && user_mode) {
    if (const auto cg = ReadSmallFile("/proc/self/cgroup"); cg.has_value()) {
      std::istringstream iss(*cg);
      std::string line;
      while (std::getline(iss, line)) {
        if (line.starts_with("0::")) {
          const std::string rel = TrimAscii(line.substr(3));
          const std::filesystem::path sc =
              std::filesystem::path("/sys/fs/cgroup") /
              (rel.starts_with('/') ? rel.substr(1) : rel) / "cgroup.subtree_control";
          if (::access(sc.c_str(), W_OK) == 0) {
            status.cgroup_delegated = true;
          }
          break;
        }
      }
    }
  }

  const auto systemctl = FindExecutable("systemctl", {"/bin", "/usr/bin"});
  if (!systemctl.has_value()) {
    status.summary = "systemctl not found";
    return status;
  }
  status.systemd_available = std::filesystem::exists("/run/systemd/system", ec);

  const std::string unit(unit_name);
  std::expected<CapturedProcess, std::string> res;
  if (user_mode) {
    res = RunBounded(*systemctl,
                     {"--user", "show", unit,
                      "--property=LoadState,ActiveState,UnitFileState,Delegate"},
                     kCommandTimeout);
  } else {
    res = RunBounded(*systemctl,
                     {"show", unit, "--property=LoadState,ActiveState,UnitFileState,Delegate"},
                     kCommandTimeout);
  }
  if (!res) {
    status.summary = "failed to run systemctl: " + res.error();
    return status;
  }
  if (res->cancelled) {
    status.summary = "systemctl timed out";
    return status;
  }
  if (res->exit_code != 0) {
    const std::string err = TrimAscii(res->err);
    status.summary = err.empty() ? std::format("systemctl exited {}", res->exit_code) : err;
    return status;
  }

  std::string load_state;
  std::istringstream iss(res->out);
  std::string line;
  while (std::getline(iss, line)) {
    const std::size_t eq = line.find('=');
    if (eq == std::string::npos) {
      continue;
    }
    const std::string key = line.substr(0, eq);
    const std::string val = TrimAscii(line.substr(eq + 1));
    if (key == "LoadState") {
      load_state = val;
    } else if (key == "ActiveState") {
      status.active_state = val;
    } else if (key == "UnitFileState") {
      status.enabled_state = val;
    } else if (key == "Delegate" && LowerAscii(val) == "yes") {
      status.cgroup_delegated = true;
    }
  }
  status.exists = (load_state == "loaded");
  status.active = (status.active_state == "active");
  status.failed = (status.active_state == "failed");
  status.enabled = (status.enabled_state == "enabled" || status.enabled_state == "enabled-runtime");
  status.summary = std::format("{} (load={}, active={}, enabled={}, cgroup_v2={}, delegated={})",
                               unit, load_state.empty() ? "unknown" : load_state,
                               status.active_state.empty() ? "unknown" : status.active_state,
                               status.enabled_state.empty() ? "unknown" : status.enabled_state,
                               status.cgroup_v2 ? "yes" : "no",
                               status.cgroup_delegated ? "yes" : "no");
  return status;
}

TailscaleStatus ProbeTailscale() {
  TailscaleStatus status;
  const auto ts = FindExecutable("tailscale", {"/usr/bin", "/usr/local/bin", "/bin"});
  if (!ts.has_value()) {
    status.binary_found = false;
    return status;
  }
  status.binary_found = true;

  const auto st_res = RunBounded(*ts, {"status", "--peers=false", "--json"}, kCommandTimeout);
  if (!st_res) {
    status.error = "failed to run tailscale status: " + st_res.error();
    return status;
  }
  if (st_res->cancelled) {
    status.error = "tailscale status timed out";
    return status;
  }
  if (st_res->exit_code != 0) {
    const std::string err = TrimAscii(st_res->err.empty() ? st_res->out : st_res->err);
    status.error = err.empty() ? std::format("tailscale exited {}", st_res->exit_code) : err;
    return status;
  }

  const auto parsed = MiniJsonParser(st_res->out).Parse();
  if (!parsed) {
    status.error = "could not parse tailscale status --json";
    return status;
  }
  status.daemon_running = true;
  if (const JsonVal* bs = parsed->Get("BackendState"); bs != nullptr && bs->AsString() != nullptr) {
    status.backend_state = *bs->AsString();
  }
  if (const JsonVal* self = parsed->Get("Self"); self != nullptr && self->AsObject() != nullptr) {
    if (const JsonVal* dns = self->Get("DNSName"); dns != nullptr && dns->AsString() != nullptr) {
      status.magic_dns_name = LowerAscii(*dns->AsString());
      while (status.magic_dns_name.ends_with('.')) {
        status.magic_dns_name.pop_back();
      }
    }
    if (const JsonVal* ips = self->Get("TailscaleIPs"); ips != nullptr && ips->AsArray() != nullptr) {
      for (const JsonVal& item : *ips->AsArray()) {
        if (const std::string* s = item.AsString(); s != nullptr && !s->empty()) {
          status.tailnet_ips.push_back(*s);
          if (s->find(':') == std::string::npos && status.tailnet_ipv4.empty()) {
            status.tailnet_ipv4 = *s;
          } else if (s->find(':') != std::string::npos && status.tailnet_ipv6.empty()) {
            status.tailnet_ipv6 = *s;
          }
        }
      }
    }
  }
  if (const JsonVal* certs = parsed->Get("CertDomains");
      certs != nullptr && certs->AsArray() != nullptr && !certs->AsArray()->empty()) {
    status.service_status = "https_available";
  }

  if (status.backend_state != "Running") {
    return status;
  }

  const auto serve_res = RunBounded(*ts, {"serve", "status", "--json"}, kCommandTimeout);
  if (!serve_res || serve_res->cancelled) {
    return status;
  }
  const std::string combined = serve_res->out + "\n" + serve_res->err;
  if (ContainsAsciiCaseInsensitive(combined, "needs approval") ||
      ContainsAsciiCaseInsensitive(combined, "not approved") ||
      ContainsAsciiCaseInsensitive(combined, "pending approval")) {
    status.service_status = "needs_approval";
  }
  if (serve_res->exit_code != 0) {
    if (status.service_status.empty()) {
      status.service_status = "unavailable";
    }
    return status;
  }
  status.serve_available = true;
  if (status.service_status.empty()) {
    status.service_status = "available";
  }
  const auto serve_json = MiniJsonParser(serve_res->out).Parse();
  if (!serve_json) {
    return status;
  }
  if (const JsonVal* web = serve_json->Get("Web"); web != nullptr && web->AsObject() != nullptr) {
    for (const auto& [host_port, web_cfg] : *web->AsObject()) {
      std::string host;
      std::uint16_t port = 0;
      if (!ParseHostPort(host_port, host, port)) {
        continue;
      }
      std::string target;
      if (const JsonVal* handlers = web_cfg.Get("Handlers");
          handlers != nullptr && handlers->AsObject() != nullptr) {
        for (const auto& [path, h] : *handlers->AsObject()) {
          if (const JsonVal* proxy = h.Get("Proxy");
              proxy != nullptr && proxy->AsString() != nullptr && !proxy->AsString()->empty()) {
            target = *proxy->AsString();
            if (path == "/") {
              break;
            }
          }
        }
      }
      status.serve_routes.push_back(
          {.host = std::move(host), .port = port, .target = std::move(target)});
    }
  }
  if (const JsonVal* tcp = serve_json->Get("TCP"); tcp != nullptr && tcp->AsObject() != nullptr) {
    for (const auto& [port_key, tcp_cfg] : *tcp->AsObject()) {
      char* end = nullptr;
      const long port = std::strtol(port_key.c_str(), &end, 10);
      if (end != port_key.c_str() + port_key.size() || port <= 0 || port > 65535) {
        continue;
      }
      std::string target;
      if (const JsonVal* fwd = tcp_cfg.Get("TCPForward");
          fwd != nullptr && fwd->AsString() != nullptr) {
        target = *fwd->AsString();
      } else if (const JsonVal* https = tcp_cfg.Get("HTTPS");
                 https != nullptr && https->AsBool() != nullptr && *https->AsBool()) {
        target = "https";
      }
      if (!target.empty()) {
        status.serve_routes.push_back({.host = status.magic_dns_name,
                                       .port = static_cast<std::uint16_t>(port),
                                       .target = std::move(target)});
      }
    }
  }
  return status;
}

bool IsRunningInContainer() {
  std::error_code ec;
  if (std::filesystem::exists("/.dockerenv", ec) ||
      std::filesystem::exists("/run/.containerenv", ec)) {
    return true;
  }
  if (const auto cg = ReadSmallFile("/proc/1/cgroup"); cg.has_value()) {
    const std::string lower = LowerAscii(*cg);
    for (const std::string_view marker :
         {"docker", "containerd", "kubepods", "lxc", "libpod", "podman"}) {
      if (lower.find(marker) != std::string::npos) {
        return true;
      }
    }
  }
  return false;
}

std::expected<std::string, std::string> ReadSecretLine(std::string_view prompt, bool from_stdin) {
  if (from_stdin || ::isatty(STDIN_FILENO) == 0) {
    std::string line = ReadLineBounded(STDIN_FILENO, kMaxSecretBytes);
    if (line.empty()) {
      return std::unexpected("no secret input received on stdin");
    }
    return line;
  }
  if (!prompt.empty()) {
    (void)std::fwrite(prompt.data(), 1, prompt.size(), stderr);
    (void)std::fflush(stderr);
  }
  termios old_tio{};
  if (::tcgetattr(STDIN_FILENO, &old_tio) != 0) {
    return std::unexpected("tcgetattr failed: " + ErrnoStr(errno));
  }
  termios new_tio = old_tio;
  new_tio.c_lflag &= ~static_cast<tcflag_t>(ECHO);
  if (::tcsetattr(STDIN_FILENO, TCSAFLUSH, &new_tio) != 0) {
    return std::unexpected("tcsetattr failed: " + ErrnoStr(errno));
  }
  struct EchoRestore {
    termios saved;
    ~EchoRestore() {
      (void)::tcsetattr(STDIN_FILENO, TCSAFLUSH, &saved);
      (void)std::fputc('\n', stderr);
      (void)std::fflush(stderr);
    }
  } restore{old_tio};

  return ReadLineBounded(STDIN_FILENO, kMaxSecretBytes);
}

TerminalDimensions TerminalSize(int fd) {
  const int target_fd = fd < 0 ? STDOUT_FILENO : fd;
  TerminalDimensions dims;
  dims.is_tty = (::isatty(target_fd) != 0);
  winsize ws{};
  if (::ioctl(target_fd, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0 && ws.ws_row > 0) {
    dims.cols = ws.ws_col;
    dims.rows = ws.ws_row;
  }
  return dims;
}

struct RawTerminalGuard::SavedState {
  termios tio{};
};

RawTerminalGuard::RawTerminalGuard(int fd) : fd_(fd < 0 ? STDIN_FILENO : fd) {
  if (::isatty(fd_) == 0) {
    return;
  }
  auto saved = std::make_unique<SavedState>();
  if (::tcgetattr(fd_, &saved->tio) != 0) {
    return;
  }
  termios raw = saved->tio;
  raw.c_lflag &= ~static_cast<tcflag_t>(ICANON | ECHO);
  raw.c_iflag &= ~static_cast<tcflag_t>(IXON);
  raw.c_cc[VMIN] = 0;
  raw.c_cc[VTIME] = 1;  // 100 ms read timeout for responsive polling
  if (::tcsetattr(fd_, TCSANOW, &raw) != 0) {
    return;
  }
  saved_ = std::move(saved);
  active_ = true;
}

RawTerminalGuard::RawTerminalGuard(RawTerminalGuard&& other) noexcept
    : fd_(std::exchange(other.fd_, -1)),
      active_(std::exchange(other.active_, false)),
      saved_(std::move(other.saved_)) {}

RawTerminalGuard& RawTerminalGuard::operator=(RawTerminalGuard&& other) noexcept {
  if (this != &other) {
    Restore();
    fd_ = std::exchange(other.fd_, -1);
    active_ = std::exchange(other.active_, false);
    saved_ = std::move(other.saved_);
  }
  return *this;
}

RawTerminalGuard::~RawTerminalGuard() { Restore(); }

void RawTerminalGuard::Restore() noexcept {
  if (active_ && saved_ != nullptr && fd_ >= 0) {
    (void)::tcsetattr(fd_, TCSANOW, &saved_->tio);
  }
  active_ = false;
  saved_.reset();
}

}  // namespace llmp::platform
