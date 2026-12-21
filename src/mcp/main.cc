// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Separate-process Streamable HTTP `/mcp` server entry point (`llmp-mcp`, D-005).

#include <charconv>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <string>
#include <string_view>
#include <thread>

#include "base/build_info.h"
#include "mcp/mcp_server.h"

namespace {

volatile std::sig_atomic_t g_stop = 0;

void OnSignal(int) { g_stop = 1; }

constexpr std::string_view kHelp =
    "Usage: llmp-mcp [options]\n"
    "\n"
    "Run the separate-process Streamable HTTP /mcp server for llmpalooza.\n"
    "\n"
    "Options:\n"
    "  --listen HOST:PORT         Loopback bind address (default 127.0.0.1:8116)\n"
    "  --upstream URL             llmp-runtime HTTP/HTTPS URL (default http://127.0.0.1:8114)\n"
    "  --public-url URL           Public base URL advertised in guides (default --upstream)\n"
    "  --ca-cert PATH             Optional PEM CA bundle for HTTPS upstream verification\n"
    "  --timeout SECONDS          Upstream/request timeout in seconds (default 300)\n"
    "  --max-artifact-bytes N     Max total in-memory artifact handle bytes (default 67108864)\n"
    "  --version                  Print version and exit\n"
    "  --help, -h                 Print this help and exit\n";

}  // namespace

int main(int argc, char** argv) {
  llmp::mcp::McpServerOptions options;
  const auto& info = llmp::base::GetBuildInfo();
  options.version = info.version.empty() ? "0.1.0" : std::string(info.version);

  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  if (const char* env_up = std::getenv("LLMP_UPSTREAM"); env_up && *env_up) {
    options.upstream_url = env_up;
  }
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  if (const char* env_pub = std::getenv("LLMP_PUBLIC_URL"); env_pub && *env_pub) {
    options.public_base_url = env_pub;
  }

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "--help" || arg == "-h") {
      (void)std::fwrite(kHelp.data(), 1, kHelp.size(), stdout);
      return 0;
    }
    if (arg == "--version") {
      const std::string line = std::format("llmp-mcp {}\n", options.version);
      (void)std::fwrite(line.data(), 1, line.size(), stdout);
      return 0;
    }
    if (i + 1 >= argc) {
      const std::string msg = std::format("llmp-mcp: option '{}' requires a value\n", arg);
      (void)std::fwrite(msg.data(), 1, msg.size(), stderr);
      return 2;
    }
    const std::string_view val(argv[++i]);
    if (arg == "--listen") {
      auto parsed = llmp::mcp::ParseListenAddress(val);
      if (!parsed) {
        const std::string msg = std::format("llmp-mcp: {}\n", parsed.error());
        (void)std::fwrite(msg.data(), 1, msg.size(), stderr);
        return 2;
      }
      options.listen_host = std::move(parsed->first);
      options.listen_port = parsed->second;
    } else if (arg == "--upstream") {
      options.upstream_url = std::string(val);
    } else if (arg == "--public-url") {
      options.public_base_url = std::string(val);
    } else if (arg == "--ca-cert") {
      options.ca_cert_path = std::string(val);
    } else if (arg == "--timeout") {
      int t = 0;
      auto [ptr, ec] = std::from_chars(val.data(), val.data() + val.size(), t);
      if (ec != std::errc{} || ptr != val.data() + val.size() || t < 0) {
        (void)std::fputs("llmp-mcp: --timeout must be a non-negative integer\n", stderr);
        return 2;
      }
      options.timeout_seconds = t;
    } else if (arg == "--max-artifact-bytes") {
      std::size_t bytes = 0;
      auto [ptr, ec] = std::from_chars(val.data(), val.data() + val.size(), bytes);
      if (ec != std::errc{} || ptr != val.data() + val.size() || bytes == 0) {
        (void)std::fputs("llmp-mcp: --max-artifact-bytes must be a positive integer\n", stderr);
        return 2;
      }
      options.max_artifact_bytes = bytes;
    } else {
      const std::string msg = std::format("llmp-mcp: unknown option '{}'\n", arg);
      (void)std::fwrite(msg.data(), 1, msg.size(), stderr);
      return 2;
    }
  }

  std::signal(SIGINT, OnSignal);
  std::signal(SIGTERM, OnSignal);

  llmp::mcp::McpServer server(options);
  auto started = server.Start();
  if (!started) {
    const std::string msg = std::format("llmp-mcp: {}\n", started.error());
    (void)std::fwrite(msg.data(), 1, msg.size(), stderr);
    return 1;
  }

  const std::string banner =
      std::format("llmp-mcp listening on http://{}:{}/mcp -> {}\n", options.listen_host,
                  server.bound_port(), options.upstream_url);
  (void)std::fwrite(banner.data(), 1, banner.size(), stderr);
  (void)std::fflush(stderr);

  while (!g_stop) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  server.Stop();
  return 0;
}
