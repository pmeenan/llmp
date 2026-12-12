// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Local Management HTTP API server (D-064; slice M5-09):
// - Binds strictly to loopback (default 127.0.0.1:8115) unless auth is configured
// - Enforces D-064 browser guards on every request (Host rebinding guard,
//   no Origin header, Sec-Fetch-Site none/same-origin only, no CORS headers,
//   mutating requests require Content-Type: application/json)
// - Routes: /llmp/v1/health, /llmp/v1/models, /llmp/v1/models/{id},
//   POST /llmp/v1/models/import, DELETE /llmp/v1/models/{id},
//   /llmp/v1/jobs, /llmp/v1/jobs/{id}, /llmp/v1/jobs/{id}/cancel,
//   /llmp/v1/jobs/{id}/retry

#ifndef LLMP_MANAGEMENT_SERVER_H_
#define LLMP_MANAGEMENT_SERVER_H_

#include <atomic>
#include <chrono>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "management/jobs.h"

namespace llmp::management {

struct ManagementServerConfig {
  std::string bind_address = "127.0.0.1";
  std::uint16_t port = 8115;  // 0 picks an ephemeral loopback port
  std::filesystem::path installed_dir;
  std::optional<std::string> bearer_token;  // optional; required for non-loopback
  std::vector<std::string> allowed_hosts;
  std::chrono::milliseconds quiescence_timeout{std::chrono::seconds(5)};
};

class ManagementServer {
 public:
  ManagementServer(ManagementServerConfig config, JobManager& jobs, ArtifactLeaseTracker& leases);
  ~ManagementServer();

  ManagementServer(const ManagementServer&) = delete;
  ManagementServer& operator=(const ManagementServer&) = delete;

  std::expected<void, std::string> Start();
  void Stop();

  std::uint16_t port() const { return bound_port_; }
  const std::string& bind_address() const { return config_.bind_address; }

 private:
  void AcceptLoop();
  void HandleConnection(int client_fd);
  bool CheckHostAllowed(std::string_view host_header) const;
  bool CheckBearerAuth(std::string_view auth_header) const;

  ManagementServerConfig config_;
  JobManager& jobs_;
  ArtifactLeaseTracker& leases_;
  int listen_fd_ = -1;
  std::uint16_t bound_port_ = 0;
  std::atomic<bool> stop_{false};
  std::thread accept_thread_;
};

}  // namespace llmp::management

#endif  // LLMP_MANAGEMENT_SERVER_H_
