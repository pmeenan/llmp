// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_CLI_MCP_MEDIA_H_
#define LLMP_CLI_MCP_MEDIA_H_

#include <cstdio>
#include <expected>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace llmp::cli {

struct McpMediaOptions {
  std::string endpoint = "http://127.0.0.1:8114";
  std::string api_key;
  std::string ca_cert_path;
  int timeout_seconds = 0;
};

// Transport function for HTTP/HTTPS calls:
// Signature: (method, path, content_type, body) -> expected<pair<status_code, body>, error_string>
using HttpPostFn = std::function<std::expected<std::pair<int, std::string>, std::string>(
    std::string_view method, std::string_view path, std::string_view content_type,
    std::string_view body)>;

// Default HTTP/HTTPS transport using libcurl (supports http:// and https:// with
// system trust or options.ca_cert_path).
std::expected<std::pair<int, std::string>, std::string> DefaultHttpTransport(
    const McpMediaOptions& options, std::string_view method, std::string_view path,
    std::string_view content_type, std::string_view body);

// Processes a single JSON-RPC 2.0 line and returns the response JSON string
// (or std::nullopt for notifications such as "notifications/initialized").
std::optional<std::string> HandleMcpMediaMessage(std::string_view line,
                                                 const McpMediaOptions& options,
                                                 const HttpPostFn& transport = nullptr);

// Runs the stdio JSON-RPC 2.0 loop reading lines from `in` and writing responses to `out`.
int RunMcpMedia(std::span<const std::string_view> args, std::FILE* in, std::FILE* out,
                std::FILE* err);

}  // namespace llmp::cli

#endif  // LLMP_CLI_MCP_MEDIA_H_
