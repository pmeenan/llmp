// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// `llmp service`: systemd lifecycle management and idle-only auto-updates
// (M3.11 Steps 1 & 4; D-005). Wraps systemctl/journalctl via RunCapturing
// with explicit argument vectors (never shell interpolation).

#ifndef LLMP_CLI_SERVICE_H_
#define LLMP_CLI_SERVICE_H_

#include <cstdint>
#include <cstdio>
#include <expected>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace llmp::cli {

enum class InstallMethod : std::uint8_t {
  kUnknown,
  kApt,
  kTarball,
  kContainer,
};

std::string_view ToString(InstallMethod method);

// Persisted in `<state>/update-status.json`, read by `llmp service status`
// and `llmp doctor`.
struct UpdateStatusRecord {
  std::string checked_at;      // ISO-8601 UTC timestamp
  std::string status;          // up_to_date, update_available, updated,
                               // deferred_busy, disabled, skipped_container,
                               // rolled_back, error
  std::string channel;         // beta | stable
  std::string install_method;  // apt | tarball | container | unknown
  std::string current_version;
  std::string target_version;
  std::string message;
};

struct IdleCheckResult {
  bool idle = false;
  std::string reason;
};

// Detects the active installation method (container, apt package, install.sh
// tarball marker, or unknown dev/source build).
InstallMethod DetectInstallMethod(const std::filesystem::path& marker_root = {});

// Evaluates JSON responses from `/llmp/v1/node/status` (or `/llmp/v1/status`)
// and `/llmp/v1/jobs` to decide whether an automatic upgrade may run. Any
// malformed or missing payload is treated conservatively as busy.
IdleCheckResult EvaluateUpdateIdle(std::string_view status_json, std::string_view jobs_json);

// Renders a systemd unit file for `llmp.service` (system or `--user` mode).
std::string RenderServiceUnit(bool user_mode, const std::filesystem::path& runtime_binary,
                              const std::optional<std::filesystem::path>& config_file);

// Atomically writes / reads `<state_dir>/update-status.json`.
std::filesystem::path UpdateStatusPath(const std::filesystem::path& state_dir);
std::expected<void, std::string> WriteUpdateStatus(const std::filesystem::path& state_dir,
                                                   const UpdateStatusRecord& record);
std::optional<UpdateStatusRecord> ReadUpdateStatus(const std::filesystem::path& state_dir);
std::string UpdateStatusToJson(const UpdateStatusRecord& record);

// Verifies a file's SHA-256 against a `SHA256SUMS.txt` payload (standard
// `<64-hex>  <filename>` or `<64-hex> *<filename>` format).
std::expected<std::string, std::string> LookupSha256Sum(std::string_view sums_text,
                                                        std::string_view filename);

int Service(std::span<const std::string_view> args, std::FILE* out, std::FILE* err);

}  // namespace llmp::cli

#endif  // LLMP_CLI_SERVICE_H_
