// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// CLI prompting, batch NDJSON, keepalive, and standalone serverless execution
// (`llmp run`) with daemon-first auto-routing and exclusive FileLock GPU
// serialization.

#ifndef LLMP_CLI_RUN_CMD_H_
#define LLMP_CLI_RUN_CMD_H_

#include <sys/types.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <expected>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "platform/file_lock.h"

namespace llmp::cli {

struct RunHttpResponse {
  int status = 0;
  std::string content_type;
  std::string body;
};

using RunTransportFn = std::function<std::expected<RunHttpResponse, std::string>(
    std::string_view method, std::string_view path, std::string_view content_type,
    std::string_view body)>;

struct NdjsonRequestFrame {
  std::string id;
  std::string op;      // "chat", "responses", "messages", "embed", "decide",
                       // "image", "image-edit", "speech", "transcribe", "video", "raw"
  std::string path;    // HTTP path starting with '/'
  std::string method;  // HTTP method (empty inherits CLI --method, default "POST")
  std::string model;
  std::string prompt;
  std::string system;
  std::string body_json;        // explicit JSON payload object if provided
  std::string output_dir;       // optional directory to save binary media
  std::string json_schema_json; // optional JSON schema object text
  std::string decision_layout;
  std::string input_path;
  std::string voice;
  std::optional<std::int64_t> max_tokens;
  std::optional<double> temperature;
};

struct ArtifactRecord {
  std::string path;
  std::string mime;
  std::string sha256;
  std::uint64_t bytes = 0;
};

struct NdjsonResponseFrame {
  std::string id;
  bool ok = false;
  int status = 0;
  std::string body_json;  // valid JSON value text (or "null")
  std::vector<ArtifactRecord> artifacts;
  double elapsed_ms = 0.0;
  std::string error;
};

struct RunDefaults {
  std::string default_model = "default";
  std::string default_op = "chat";
  std::string default_system;
  std::string default_output_dir;
  std::string default_json_schema_json;
  std::string default_decision_layout;
  std::string default_input_path;
  std::string default_voice;
  std::optional<std::int64_t> default_max_tokens;
  std::optional<double> default_temperature;
};

// Maps a CLI `--op` name to its HTTP endpoint path, or std::nullopt for `"raw"`
// or unknown operations.
std::optional<std::string_view> ResolveOpPath(std::string_view op);

// Parses one NDJSON request line into a validated NdjsonRequestFrame.
std::expected<NdjsonRequestFrame, std::string> ParseNdjsonRequestFrame(std::string_view line);

// Formats a single-line JSON response envelope (without trailing newline).
std::string FormatNdjsonResponseFrame(const NdjsonResponseFrame& frame);

// Resolves a request frame + CLI defaults into a complete JSON request body.
std::expected<std::string, std::string> BuildRequestBody(const NdjsonRequestFrame& frame,
                                                         const RunDefaults& defaults);

// Extracts raw binary or JSON base64 media payloads and writes them under
// `output_dir`, computing SHA-256 digests and returning ArtifactRecords.
// When JSON base64 media is written to disk, `out_body_json` receives a compact
// copy with the saved base64 field replaced by "[saved to artifact]".
std::expected<std::vector<ArtifactRecord>, std::string> WriteMediaArtifacts(
    std::string_view output_dir, std::string_view request_id, std::string_view op,
    std::string_view content_type, std::string_view body, std::string& out_body_json);

// Maps an HTTP status code to CLI exit status (401/403->5, 404->4, 2xx->0, else 1).
int HttpStatusToExitCode(int status);

// Probes `GET <endpoint>/healthz` with a short timeout.
bool ProbeDaemonHealthy(std::string_view endpoint, std::string_view api_key = {},
                        std::string_view ca_cert_path = {});

// Probes `GET <endpoint>/readyz` with a short timeout (returns true on 200 OK).
bool ProbeDaemonReady(std::string_view endpoint, std::string_view api_key = {},
                      std::string_view ca_cert_path = {});

// Returns the signal number (SIGINT/SIGTERM) received while a standalone
// runtime guard is active, or 0 if none.
int StandaloneSignalReceived() noexcept;

// Strips client/management bind & port keys and all [tls]/[[tls.*]]/tls.*
// entries from TOML text while preserving multi-line arrays and unrelated
// [[...]] tables.
std::string StripLoopbackOverrideKeys(const std::string& toml_text);

// Rewrites node config TOML for an ephemeral loopback-only standalone runtime
// with `[tls] local_ca = false`.
std::string RewriteConfigForLoopback(const std::string& base_toml, std::uint16_t client_port,
                                     std::uint16_t mgmt_port);

// Locates `llmp-runtime` (explicit path, sibling of running binary, libexec).
std::optional<std::filesystem::path> FindRuntimeBinary(
    const std::optional<std::filesystem::path>& explicit_path = std::nullopt);

// Holds the GPU FileLock, ephemeral temp config directory, and spawned
// loopback `llmp-runtime` child process for standalone serverless mode.
class StandaloneRuntimeGuard {
 public:
  StandaloneRuntimeGuard() = default;
  StandaloneRuntimeGuard(const StandaloneRuntimeGuard&) = delete;
  StandaloneRuntimeGuard& operator=(const StandaloneRuntimeGuard&) = delete;
  StandaloneRuntimeGuard(StandaloneRuntimeGuard&& other) noexcept;
  StandaloneRuntimeGuard& operator=(StandaloneRuntimeGuard&& other) noexcept;
  ~StandaloneRuntimeGuard();

  // Acquires `FileLock`, writes an ephemeral loopback config (with copied
  // drop-ins, `[tls]` disabled, and a temp `--anchor`), spawns `llmp-runtime`,
  // and waits for `GET /readyz` to return 200 OK.
  static std::expected<StandaloneRuntimeGuard, std::pair<int, std::string>> Start(
      const std::optional<std::filesystem::path>& config_file,
      const std::optional<std::filesystem::path>& runtime_bin,
      const std::filesystem::path& lock_path, std::chrono::milliseconds lock_timeout,
      std::chrono::milliseconds ready_timeout = std::chrono::seconds(30));

  const std::string& endpoint() const noexcept { return endpoint_; }
  void Stop() noexcept;

 private:
  std::optional<platform::FileLock> lock_;
  pid_t pid_ = -1;
  std::uint16_t port_ = 0;
  std::string endpoint_;
  std::filesystem::path temp_dir_;
};

// Executes `llmp run` with an injected HTTP transport (used by unit tests).
int RunPromptWithTransport(std::span<const std::string_view> args, std::FILE* in, std::FILE* out,
                           std::FILE* err, const RunTransportFn& transport_override);

// Entrypoint for `llmp run [OPTIONS] [PROMPT]`.
int RunPrompt(std::span<const std::string_view> args, std::FILE* in, std::FILE* out,
              std::FILE* err);

}  // namespace llmp::cli

#endif  // LLMP_CLI_RUN_CMD_H_
