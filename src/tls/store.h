// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Certificate file store (D-065): strict file-safety checks (no symlinks,
// credential permissions), cert/key/chain/expiry validation, expiry warnings,
// and atomic-rename hot-reload without dropping active connections.
#ifndef LLMP_TLS_STORE_H_
#define LLMP_TLS_STORE_H_

#include <chrono>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "config/node_config.h"
#include "tls/local_ca.h"

namespace llmp::tls {

enum class LogSeverity : std::uint8_t { kInfo, kWarn, kError };
using LogCallback = std::function<void(LogSeverity, std::string_view)>;

struct FileStamp {
  std::uint64_t dev = 0;
  std::uint64_t ino = 0;
  std::int64_t size = 0;
  std::int64_t mtime_sec = 0;
  std::int64_t mtime_nsec = 0;

  bool operator==(const FileStamp&) const = default;
};

struct LoadedPair {
  std::shared_ptr<SslCtxHolder> ssl_ctx;
  std::chrono::system_clock::time_point not_after;
  std::optional<FileStamp> primary_stamp;
  std::optional<FileStamp> secondary_stamp;
};

struct ReloadReport {
  std::size_t reloaded = 0;
  std::size_t failed = 0;
  std::size_t expiry_warnings = 0;
};

// Loads and validates a single certificate slot (either combined `pem` or
// separate `cert` + `key`) enforcing D-063/D-065 file safety and expiry rules.
std::expected<LoadedPair, std::string> LoadCertificatePair(
    const config::TlsCertificateConfig& cfg);

class CertificateStore {
 public:
  CertificateStore(const config::TlsConfig& config, LogCallback log = {});

  // Initial load of all configured certificates. Errors on individual entries
  // are logged and do not abort loading other entries (D-065).
  ReloadReport LoadAll();

  // Checks all configured certificate files for changes (including atomic
  // rename via inode/mtime/size) and reloads any modified entry. Keeps the
  // existing valid SSL_CTX if a reload fails.
  ReloadReport ReloadIfChanged();

  // Looks up the active valid, non-expired SSL_CTX for `name` (normalized DNS
  // name or IP literal). Returns nullptr if `name` has no configured entry or
  // if its configured certificate is currently invalid/expired.
  std::shared_ptr<SslCtxHolder> FindValid(std::string_view name) const;

  // Returns true if `name` is explicitly assigned in `[[tls.certificate]]`
  // (even if its certificate is currently invalid or expired).
  bool IsAssigned(std::string_view name) const;

  // Returns all assigned names whose certificate is currently missing,
  // invalid, or expired.
  std::vector<std::string> InvalidOrExpiredNames() const;

 private:
  struct Slot {
    config::TlsCertificateConfig config;
    std::shared_ptr<SslCtxHolder> ssl_ctx;
    std::chrono::system_clock::time_point not_after{};
    std::optional<FileStamp> primary_stamp;
    std::optional<FileStamp> secondary_stamp;
    std::string last_error;
  };

  void EmitLog(LogSeverity sev, std::string_view msg) const;
  bool CheckExpiryWarning(const Slot& slot, std::chrono::system_clock::time_point now) const;

  std::uint32_t expiry_warning_days_ = config::kDefaultTlsExpiryWarningDays;
  LogCallback log_;
  mutable std::mutex mu_;
  std::vector<Slot> slots_;
  std::unordered_map<std::string, std::size_t> name_to_slot_;
};

}  // namespace llmp::tls

#endif  // LLMP_TLS_STORE_H_
