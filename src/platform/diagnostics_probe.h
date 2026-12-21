// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Portable OS diagnostic and terminal probes implemented in src/platform/ so
// Linux-specific headers/syscalls/proc/sys/termios stay out of CLI and runtime
// modules (tools/llmp_boundaries.py).

#ifndef LLMP_PLATFORM_DIAGNOSTICS_PROBE_H_
#define LLMP_PLATFORM_DIAGNOSTICS_PROBE_H_

#include <cstdint>
#include <expected>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace llmp::platform {

enum class PortState : std::uint8_t {
  kFree,
  kListening,
  kError,
};

struct PortProbeResult {
  PortState state = PortState::kFree;
  std::string owner_summary;
  std::string error;
};

// Probes whether TCP `(host, port)` is free or already listening. Uses a
// bounded bind probe with SO_REUSEADDR (never leaking sockets) and best-effort
// unprivileged /proc/net/tcp* owner lookup when listening.
PortProbeResult ProbePort(std::string_view host, std::uint16_t port);

enum class FirewallKind : std::uint8_t {
  kNoneDetected,
  kUfw,
  kFirewalld,
  kUnknown,
};

struct FirewallStatus {
  FirewallKind kind = FirewallKind::kNoneDetected;
  bool active = false;
  bool port_allowed = false;
  std::string summary;
  std::string allow_hint;
};

// Detects active `ufw` or `firewalld` without invoking sudo and with bounded
// timeouts. When `port` is non-zero, populates a copy/paste `allow_hint`.
FirewallStatus ProbeFirewall(std::uint16_t port = 0);

struct SystemdServiceStatus {
  bool systemd_available = false;
  bool exists = false;
  bool active = false;
  bool failed = false;
  bool enabled = false;
  bool cgroup_v2 = false;
  bool cgroup_delegated = false;
  std::string active_state;
  std::string enabled_state;
  std::string summary;
};

// Queries a systemd unit's active/enabled/failed state and cgroup v2
// delegation status with bounded timeouts.
SystemdServiceStatus ProbeSystemdService(std::string_view unit_name, bool user_mode = false);

struct TailscaleServeRoute {
  std::string host;
  std::uint16_t port = 0;
  std::string target;
};

struct TailscaleStatus {
  bool binary_found = false;
  bool daemon_running = false;
  std::string backend_state;
  std::string magic_dns_name;
  std::string tailnet_ipv4;
  std::string tailnet_ipv6;
  std::vector<std::string> tailnet_ips;
  std::vector<TailscaleServeRoute> serve_routes;
  bool serve_available = false;
  std::string service_status;
  std::string error;
};

// Probes the `tailscale` CLI and `tailscaled` status with short timeouts
// (never hanging when Tailscale is absent or stopped).
TailscaleStatus ProbeTailscale();

// Returns true when running inside a Linux container (/.dockerenv,
// /run/.containerenv, or container markers in /proc/1/cgroup).
bool IsRunningInContainer();

// Reads a single secret line from stdin (when `from_stdin` is true or stdin is
// not a TTY) or from the controlling TTY with echo disabled (restored on scope
// exit). Trims trailing CR/LF.
std::expected<std::string, std::string> ReadSecretLine(std::string_view prompt,
                                                       bool from_stdin = false);

struct TerminalDimensions {
  std::uint16_t cols = 80;
  std::uint16_t rows = 24;
  bool is_tty = false;
};

// Queries terminal dimensions via ioctl(TIOCGWINSZ); `fd < 0` uses stdout.
TerminalDimensions TerminalSize(int fd = -1);

// RAII guard enabling non-canonical, no-echo terminal mode for interactive
// viewers (`llmp top`) and restoring original termios state on destruction.
class RawTerminalGuard {
 public:
  explicit RawTerminalGuard(int fd = -1);  // fd < 0 uses stdin
  RawTerminalGuard(const RawTerminalGuard&) = delete;
  RawTerminalGuard& operator=(const RawTerminalGuard&) = delete;
  RawTerminalGuard(RawTerminalGuard&& other) noexcept;
  RawTerminalGuard& operator=(RawTerminalGuard&& other) noexcept;
  ~RawTerminalGuard();

  bool active() const noexcept { return active_; }
  void Restore() noexcept;

 private:
  struct SavedState;
  int fd_ = -1;
  bool active_ = false;
  std::unique_ptr<SavedState> saved_;
};

}  // namespace llmp::platform

#endif  // LLMP_PLATFORM_DIAGNOSTICS_PROBE_H_
