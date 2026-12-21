// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Local Management HTTP API server (D-064; slice M5-09):
// - Binds strictly to loopback (default 127.0.0.1:8115) unless auth is configured
// - Enforces D-064 browser guards on every request (Host rebinding guard,
//   no Origin header, Sec-Fetch-Site none/same-origin only, no CORS headers,
//   mutating requests require Content-Type: application/json)
// - Routes: /llmp/v1/health, /llmp/v1/models, /llmp/v1/models/{id},
//   POST /llmp/v1/models/import, POST /llmp/v1/models/install,
//   DELETE /llmp/v1/models/{id}, POST /llmp/v1/reload,
//   /llmp/v1/jobs, /llmp/v1/jobs/{id}, /llmp/v1/jobs/{id}/cancel,
//   /llmp/v1/jobs/{id}/retry; with a trace directory, the trace capture
//   (management/trace.h): GET /llmp/v1/trace, POST /llmp/v1/trace/start,
//   POST /llmp/v1/trace/stop, GET and DELETE /llmp/v1/trace/files/{name};
//   with a node, its diagnostics and controls (M6 D1, D-150):
//   GET /llmp/v1/node/status, GET /llmp/v1/node/evictions,
//   POST /llmp/v1/node/what-if, POST /llmp/v1/node/priority,
//   POST /llmp/v1/node/memory; and explicit warm jobs (M6 W2, D-041):
//   POST and GET /llmp/v1/node/warm, GET /llmp/v1/node/warm/{id},
//   POST /llmp/v1/node/warm/{id}/cancel and /llmp/v1/node/warm/{id}/retry

#ifndef LLMP_MANAGEMENT_SERVER_H_
#define LLMP_MANAGEMENT_SERVER_H_

#include <atomic>
#include <chrono>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "config/node_config.h"
#include "management/jobs.h"

namespace llmp::management {

// Live runtime health reported on GET /llmp/v1/health.
struct ManagementHealth {
  bool healthy = true;
  std::string phase = "idle";
  std::size_t models_served = 0;
  std::size_t models_registered = 0;
  std::size_t models_pending = 0;
  std::size_t models_failed = 0;
};

// A node route's refusal: its status and message.
struct NodeRefusal {
  int status = 500;
  std::string message;
};
using NodeReply = std::expected<std::string, NodeRefusal>;
// Asks the runtime's driver (api::Server::AskNode) with the route's name
// ("status", "evictions", "what-if", "priority", "memory"; a warm job's
// "warm" to submit, "warm-jobs" to list, "warm-jobs/{id}" to read one and
// "warm-jobs/{id}/cancel" or "/retry") and the request's body; the JSON body of a 200, or the
// refusal. It may wait for the driver's next unit boundary (no time cap, D-102), so it runs on a
// worker of its own, off the accept loop, and is called from several at
// once; it must answer (a refusal) once the runtime stops, or Stop() waits.
using NodeProvider = std::function<NodeReply(std::string_view route, std::string_view body)>;

struct ManagementServerConfig {
  std::string bind_address = "127.0.0.1";
  std::uint16_t port = 8115;  // 0 picks an ephemeral loopback port
  // Optional resolved multi-bind endpoints (D-064). When non-empty, overrides
  // bind_address/port and listens on every endpoint.
  std::vector<config::ClientEndpoint> endpoints;
  std::filesystem::path installed_dir;
  // Where trace captures are written (the state role's traces/); empty: no
  // trace routes.
  std::filesystem::path trace_dir;
  std::optional<std::string> bearer_token;  // optional; required for non-loopback
  std::vector<std::string> allowed_hosts;
  std::chrono::milliseconds quiescence_timeout{std::chrono::seconds(5)};
  // Optional live health provider wired to runtime::Server / watchdog Health.
  std::function<ManagementHealth()> health_provider;
  // Optional live config/TLS/key reload callback wired to POST /llmp/v1/reload.
  // Returns a JSON object body on success or a NodeRefusal on failure.
  // NOLINTNEXTLINE(readability-redundant-member-init): designated initializers omit it
  std::function<NodeReply()> reload_provider{};
  // The node's diagnostics and controls (M6 D1); empty: no node routes.
  // NOLINTNEXTLINE(readability-redundant-member-init): designated initializers omit it
  NodeProvider node{};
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
  const std::vector<std::uint16_t>& ports() const { return bound_ports_; }
  const std::string& bind_address() const { return config_.bind_address; }

 private:
  // The node routes' answers in flight at once (the runtime's queue bound,
  // api::Server::kMaxNodeQueries); past it a node route answers 503.
  static constexpr std::size_t kMaxNodeWorkers = 16;

  void AcceptLoop();
  // False when the connection went to a node worker, which closes it.
  bool HandleConnection(int client_fd);
  // Joins the node workers that are done (all of them with `all`).
  void ReapNodeWorkers(bool all);
  bool CheckHostAllowed(std::string_view host_header) const;
  bool CheckBearerAuth(std::string_view auth_header) const;

  ManagementServerConfig config_;
  JobManager& jobs_;
  ArtifactLeaseTracker& leases_;
  std::vector<int> listen_fds_;
  std::vector<std::uint16_t> bound_ports_;
  std::uint16_t bound_port_ = 0;
  std::atomic<bool> stop_{false};
  std::thread accept_thread_;
  // The accept loop's (and Stop()'s, once it is joined).
  struct NodeWorker {
    std::thread thread;
    std::shared_ptr<std::atomic<bool>> done;
  };
  std::vector<NodeWorker> node_workers_;
};

}  // namespace llmp::management

#endif  // LLMP_MANAGEMENT_SERVER_H_
