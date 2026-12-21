// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Full-capability stdio CLI MCP server (`llmp mcp`) reusing `llmp_mcp_lib`
// (`src/mcp/mcp_tools.{h,cc}` and `artifact_handles.{h,cc}`), with
// daemon-first auto-routing and exclusive FileLock standalone fallback.

#ifndef LLMP_CLI_MCP_CMD_H_
#define LLMP_CLI_MCP_CMD_H_

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "mcp/mcp_tools.h"

namespace llmp::cli {

struct McpCliOptions {
  std::optional<std::string> endpoint;
  std::string api_key;
  std::string ca_cert_path;
  bool standalone = false;
  bool admin = false;
  int timeout_seconds = 0;
  std::optional<std::filesystem::path> config_file;
  std::optional<std::filesystem::path> runtime_bin;
  std::filesystem::path lock_path;
  std::chrono::milliseconds lock_timeout{0};
};

// Runs the stdio JSON-RPC 2.0 MCP loop against an injected upstream transport
// (used by unit tests and RunMcp).
int RunMcpStdioWithTransport(const McpCliOptions& options, std::FILE* in, std::FILE* out,
                             std::FILE* err, mcp::UpstreamTransportFn transport);

// Entrypoint for `llmp mcp [OPTIONS]`.
int RunMcp(std::span<const std::string_view> args, std::FILE* in, std::FILE* out, std::FILE* err);

}  // namespace llmp::cli

#endif  // LLMP_CLI_MCP_CMD_H_
