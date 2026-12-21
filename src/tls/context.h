// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Server TLS context (SNI selection, local CA fallback, hot-reload) and
// non-blocking per-connection TLS session for the epoll HTTP loop (D-065).
#ifndef LLMP_TLS_CONTEXT_H_
#define LLMP_TLS_CONTEXT_H_

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "config/node_config.h"
#include "tls/local_ca.h"
#include "tls/store.h"

struct ssl_st;

namespace llmp::tls {

enum class IoStatus : std::uint8_t {
  kOk,
  kWantRead,
  kWantWrite,
  kClosed,
  kError,
};

struct IoResult {
  IoStatus status = IoStatus::kError;
  std::size_t bytes = 0;
  std::string error;
};

// Non-blocking TLS server session attached to an already-accepted non-blocking
// socket fd. Does not own the fd; must be destroyed before closing the fd.
class Session {
 public:
  explicit Session(ssl_st* ssl) noexcept;
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;
  Session(Session&& other) noexcept;
  Session& operator=(Session&& other) noexcept;
  ~Session();

  bool HandshakeDone() const noexcept { return handshake_done_; }
  bool HasPending() const noexcept;
  IoResult Handshake();
  IoResult Read(std::span<char> out);
  IoResult Write(std::string_view data);
  void Shutdown();
  std::string PeerSni() const;

 private:
  IoResult ClassifyError(int ret, bool for_write = false);

  ssl_st* ssl_ = nullptr;
  bool handshake_done_ = false;
};

// Node-wide TLS server context owning the certificate store, optional local CA,
// and OpenSSL SNI dispatcher.
class ServerContext {
 public:
  static std::expected<std::unique_ptr<ServerContext>, std::string> Create(
      const config::TlsConfig& tls_config, const std::filesystem::path& state_dir,
      std::span<const std::string> local_ca_dns, std::span<const std::string> local_ca_ips,
      LogCallback log = {});

  ServerContext(const ServerContext&) = delete;
  ServerContext& operator=(const ServerContext&) = delete;
  ~ServerContext();

  // Checks certificate files for changes (including atomic rename) and reloads
  // modified entries without dropping active connections.
  ReloadReport ReloadIfChanged();

  // Creates a non-blocking server TLS session for an accepted socket fd.
  std::expected<std::unique_ptr<Session>, std::string> CreateSession(int fd) const;

  // Returns the public local CA certificate PEM if local_ca was initialized
  // (for GET /.well-known/llmp-ca.pem; never returns the private key).
  std::string LocalCaPem() const;

  // Returns the public local CA certificate path if local_ca was initialized
  // (never returns the private key path).
  std::filesystem::path LocalCaCertPath() const;

  // Returns true if the local CA was initialized.
  bool HasLocalCa() const;

 private:
  ServerContext(const config::TlsConfig& tls_config, std::filesystem::path state_dir,
                LogCallback log);
  std::shared_ptr<SslCtxHolder> GetOrCreateLocalCaLeaf(std::string* err_out = nullptr);
  int OnSni(ssl_st* ssl);
  static int SniCallback(ssl_st* ssl, int* alert, void* arg);

  bool local_ca_enabled_ = true;
  std::filesystem::path state_dir_;
  std::vector<std::string> local_ca_all_dns_;
  std::vector<std::string> local_ca_all_ips_;
  LogCallback log_;
  CertificateStore store_;
  std::shared_ptr<SslCtxHolder> dispatcher_ctx_;
  mutable std::mutex ca_mu_;
  std::shared_ptr<SslCtxHolder> local_ca_leaf_;
  std::chrono::system_clock::time_point local_ca_leaf_not_after_{};
  std::string local_ca_pem_;
  std::filesystem::path local_ca_cert_path_;
};

}  // namespace llmp::tls

#endif  // LLMP_TLS_CONTEXT_H_
