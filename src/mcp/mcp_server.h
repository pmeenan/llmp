// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Separate-process Streamable HTTP `/mcp` server (D-005; M3.11 Step 7).
// Listens on loopback behind `llmp-runtime`'s front-door `/mcp` proxy,
// forwards caller Authorization / X-Api-Key headers to `--upstream`, and
// honors `X-Llmp-Auth-Scope` (anonymous | inference | admin).

#ifndef LLMP_MCP_MCP_SERVER_H_
#define LLMP_MCP_MCP_SERVER_H_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

#include "mcp/artifact_handles.h"
#include "mcp/mcp_tools.h"

namespace llmp::mcp {

struct McpServerOptions {
  std::string listen_host = "127.0.0.1";
  std::uint16_t listen_port = 8116;
  std::string upstream_url = "http://127.0.0.1:8114";
  std::string public_base_url;  // optional; defaults to upstream_url
  std::string ca_cert_path;     // optional PEM CA bundle for https:// upstream
  std::string version = "0.1.0";
  int timeout_seconds = 300;
  std::size_t max_artifact_bytes = std::size_t{64} << 20U;
  std::size_t max_entry_bytes = std::size_t{32} << 20U;
  std::size_t max_concurrent_requests = 64;
  // Optional override transport (used by unit tests).
  UpstreamTransportFn transport;
};

// Trims HTTP optional whitespace (SP, HTAB) and trailing/leading CR/LF.
std::string_view TrimOws(std::string_view s);

// Parses "host:port" or "[ipv6]:port" and enforces a loopback host.
std::expected<std::pair<std::string, std::uint16_t>, std::string> ParseListenAddress(
    std::string_view addr);

// Default libcurl HTTP/HTTPS transport supporting optional CA cert and SSE streaming.
std::expected<UpstreamResponse, std::string> CurlUpstreamTransport(
    const McpServerOptions& options, const UpstreamRequest& req);

class McpServer {
 public:
  explicit McpServer(McpServerOptions options);
  ~McpServer();

  McpServer(const McpServer&) = delete;
  McpServer& operator=(const McpServer&) = delete;

  // Binds the listening socket and starts the accept loop thread.
  std::expected<void, std::string> Start();

  // Signals stop and joins the accept loop and active connection workers.
  void Stop();

  // Actual bound port (useful when listen_port == 0 in tests).
  std::uint16_t bound_port() const noexcept { return bound_port_; }

  bool running() const noexcept { return running_.load(std::memory_order_acquire); }

  ArtifactStore& artifacts() noexcept { return artifacts_; }

 private:
  void AcceptLoop();
  void HandleConnection(int client_fd);
  std::string CreateSessionId();
  bool HasSession(std::string_view session_id);
  bool RemoveSession(std::string_view session_id);
  std::expected<UpstreamResponse, std::string> DispatchUpstream(const UpstreamRequest& req) const;

  McpServerOptions options_;
  ArtifactStore artifacts_;
  ConversationState conversations_;
  std::atomic<int> listen_fd_{-1};
  std::uint16_t bound_port_ = 0;
  std::atomic<bool> running_{false};
  std::atomic<bool> stop_requested_{false};
  std::thread accept_thread_;

  std::mutex sessions_mu_;
  std::unordered_set<std::string> sessions_;

  struct Worker {
    std::thread thread;
    std::shared_ptr<std::atomic<bool>> done;
  };
  std::mutex workers_mu_;
  std::vector<Worker> workers_;
  std::atomic<std::size_t> active_requests_{0};
};

}  // namespace llmp::mcp

#endif  // LLMP_MCP_MCP_SERVER_H_
