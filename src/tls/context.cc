// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "tls/context.h"

#include <arpa/inet.h>
#include <netinet/in.h>

#include <cerrno>
#include <cstddef>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "tls/openssl_util.h"

namespace llmp::tls {
namespace {

bool IsIpLiteral(std::string_view text) {
  const std::string s(text);
  struct in_addr v4{};
  struct in6_addr v6{};
  return ::inet_pton(AF_INET, s.c_str(), &v4) == 1 || ::inet_pton(AF_INET6, s.c_str(), &v6) == 1;
}

std::string CleanToken(std::string_view text) {
  while (!text.empty() && (text.front() == ' ' || text.front() == '\t' || text.front() == '\r' ||
                           text.front() == '\n')) {
    text.remove_prefix(1);
  }
  while (!text.empty() && (text.back() == ' ' || text.back() == '\t' || text.back() == '\r' ||
                           text.back() == '\n')) {
    text.remove_suffix(1);
  }
  return std::string(text);
}

std::string CleanDns(std::string_view text) {
  std::string norm = detail::NormalizeName(CleanToken(text));
  while (norm.ends_with('.')) {
    norm.pop_back();
  }
  return norm;
}

}  // namespace

Session::Session(ssl_st* ssl) noexcept : ssl_(ssl) {}

Session::Session(Session&& other) noexcept
    : ssl_(std::exchange(other.ssl_, nullptr)),
      handshake_done_(std::exchange(other.handshake_done_, false)) {}

Session& Session::operator=(Session&& other) noexcept {
  if (this != &other) {
    if (ssl_ != nullptr) {
      SSL_free(ssl_);
    }
    ssl_ = std::exchange(other.ssl_, nullptr);
    handshake_done_ = std::exchange(other.handshake_done_, false);
  }
  return *this;
}

Session::~Session() {
  if (ssl_ != nullptr) {
    SSL_free(ssl_);
  }
}

bool Session::HasPending() const noexcept { return ssl_ != nullptr && SSL_pending(ssl_) > 0; }

IoResult Session::ClassifyError(int ret, bool for_write) {
  const int err = SSL_get_error(ssl_, ret);
  switch (err) {
    case SSL_ERROR_WANT_READ:
      return {.status = IoStatus::kWantRead, .bytes = 0, .error = {}};
    case SSL_ERROR_WANT_WRITE:
      return {.status = IoStatus::kWantWrite, .bytes = 0, .error = {}};
    case SSL_ERROR_ZERO_RETURN:
      return {.status = IoStatus::kClosed, .bytes = 0, .error = {}};
    case SSL_ERROR_SYSCALL: {
      if (errno == EAGAIN || errno == EWOULDBLOCK) {
        return {.status = for_write ? IoStatus::kWantWrite : IoStatus::kWantRead,
                .bytes = 0,
                .error = {}};
      }
      if (errno == 0) {
        return {.status = IoStatus::kClosed, .bytes = 0, .error = {}};
      }
      return {.status = IoStatus::kError,
              .bytes = 0,
              .error = std::strerror(errno)};  // NOLINT(concurrency-mt-unsafe)
    }
    default:
      return {.status = IoStatus::kError, .bytes = 0, .error = detail::LastOpenSslError()};
  }
}

IoResult Session::Handshake() {
  if (ssl_ == nullptr) {
    return {.status = IoStatus::kError, .bytes = 0, .error = "null TLS session"};
  }
  if (handshake_done_) {
    return {.status = IoStatus::kOk, .bytes = 0, .error = {}};
  }
  ERR_clear_error();
  const int ret = SSL_accept(ssl_);
  if (ret == 1) {
    handshake_done_ = true;
    return {.status = IoStatus::kOk, .bytes = 0, .error = {}};
  }
  return ClassifyError(ret);
}

IoResult Session::Read(std::span<char> out) {
  if (!handshake_done_) {
    auto hs = Handshake();
    if (hs.status != IoStatus::kOk) {
      return hs;
    }
  }
  if (out.empty()) {
    return {.status = IoStatus::kOk, .bytes = 0, .error = {}};
  }
  const int want = static_cast<int>(
      std::min<std::size_t>(out.size(), static_cast<std::size_t>(std::numeric_limits<int>::max())));
  ERR_clear_error();
  const int ret = SSL_read(ssl_, out.data(), want);
  if (ret > 0) {
    return {.status = IoStatus::kOk, .bytes = static_cast<std::size_t>(ret), .error = {}};
  }
  return ClassifyError(ret);
}

IoResult Session::Write(std::string_view data) {
  if (!handshake_done_) {
    auto hs = Handshake();
    if (hs.status != IoStatus::kOk) {
      return hs;
    }
  }
  if (data.empty()) {
    return {.status = IoStatus::kOk, .bytes = 0, .error = {}};
  }
  const int want = static_cast<int>(std::min<std::size_t>(
      data.size(), static_cast<std::size_t>(std::numeric_limits<int>::max())));
  ERR_clear_error();
  const int ret = SSL_write(ssl_, data.data(), want);
  if (ret > 0) {
    return {.status = IoStatus::kOk, .bytes = static_cast<std::size_t>(ret), .error = {}};
  }
  return ClassifyError(ret, /*for_write=*/true);
}

void Session::Shutdown() {
  if (ssl_ != nullptr && handshake_done_) {
    ERR_clear_error();
    SSL_shutdown(ssl_);
  }
}

std::string Session::PeerSni() const {
  if (ssl_ == nullptr) {
    return {};
  }
  const char* name = SSL_get_servername(ssl_, TLSEXT_NAMETYPE_host_name);
  return name != nullptr ? std::string(name) : std::string{};
}

ServerContext::ServerContext(const config::TlsConfig& tls_config, std::filesystem::path state_dir,
                             LogCallback log)
    : local_ca_enabled_(tls_config.local_ca),
      state_dir_(std::move(state_dir)),
      log_(std::move(log)),
      store_(tls_config, log_) {}

ServerContext::~ServerContext() = default;

std::shared_ptr<SslCtxHolder> ServerContext::GetOrCreateLocalCaLeaf(std::string* err_out) {
  if (!local_ca_enabled_ || (local_ca_all_dns_.empty() && local_ca_all_ips_.empty())) {
    return nullptr;
  }
  const auto now = std::chrono::system_clock::now();
  constexpr auto kLeafRenewMargin = std::chrono::hours(24);
  std::lock_guard<std::mutex> lock(ca_mu_);
  if (local_ca_leaf_ != nullptr && (local_ca_leaf_not_after_ - now) > kLeafRenewMargin) {
    return local_ca_leaf_;
  }
  LocalCa ca(state_dir_);
  auto ca_info = ca.Ensure(local_ca_all_dns_, local_ca_all_ips_);
  if (!ca_info) {
    if (err_out != nullptr) {
      *err_out = "failed to initialize local CA: " + ca_info.error();
    } else if (log_) {
      log_(LogSeverity::kError, "failed to initialize local CA: " + ca_info.error());
    }
    return local_ca_leaf_;
  }
  auto leaf = ca.IssueLeaf(local_ca_all_dns_, local_ca_all_ips_);
  if (!leaf) {
    if (err_out != nullptr) {
      *err_out = "failed to issue local CA leaf certificate: " + leaf.error();
    } else if (log_) {
      log_(LogSeverity::kError, "failed to issue local CA leaf certificate: " + leaf.error());
    }
    return local_ca_leaf_;
  }
  local_ca_leaf_ = std::move(leaf->ssl_ctx);
  local_ca_leaf_not_after_ = leaf->not_after;
  local_ca_pem_ = std::move(leaf->ca_pem);
  local_ca_cert_path_ = ca_info->ca_cert_path;
  if (ca_info->reissued && log_) {
    log_(LogSeverity::kInfo,
         std::format("issued local name-constrained CA at {}", ca_info->ca_cert_path.string()));
  }
  return local_ca_leaf_;
}

std::expected<std::unique_ptr<ServerContext>, std::string> ServerContext::Create(
    const config::TlsConfig& tls_config, const std::filesystem::path& state_dir,
    std::span<const std::string> local_ca_dns, std::span<const std::string> local_ca_ips,
    LogCallback log) {
  auto ctx =
      std::unique_ptr<ServerContext>(new ServerContext(tls_config, state_dir, std::move(log)));
  ctx->store_.LoadAll();

  detail::SslCtxPtr dispatcher(SSL_CTX_new(TLS_server_method()));
  if (!dispatcher || !detail::ConfigureHardenedServerCtx(dispatcher.get())) {
    return std::unexpected("failed to create TLS dispatcher SSL_CTX: " +
                           detail::LastOpenSslError());
  }
  SSL_CTX_set_tlsext_servername_callback(dispatcher.get(), &ServerContext::SniCallback);
  SSL_CTX_set_tlsext_servername_arg(dispatcher.get(), ctx.get());
  ctx->dispatcher_ctx_ = std::make_shared<SslCtxHolder>(dispatcher.release());

  if (tls_config.local_ca) {
    // Collect all DNS names and IP addresses this node may need the local CA
    // to cover (explicitly provided node names/IPs plus assigned names so the
    // local CA can take over if an assigned cert is invalid or lapses, D-065).
    std::set<std::string> all_dns;
    std::set<std::string> all_ips;
    for (const std::string& d : local_ca_dns) {
      const std::string clean = CleanDns(d);
      if (clean.empty()) {
        continue;
      }
      if (IsIpLiteral(clean)) {
        all_ips.insert(clean);
      } else {
        all_dns.insert(clean);
      }
    }
    for (const std::string& ip : local_ca_ips) {
      const std::string clean = CleanToken(ip);
      if (!clean.empty()) {
        all_ips.insert(clean);
      }
    }
    for (const config::TlsCertificateConfig& entry : tls_config.certificates) {
      for (const std::string& n : entry.names) {
        const std::string clean = CleanDns(n);
        if (clean.empty()) {
          continue;
        }
        if (IsIpLiteral(clean)) {
          all_ips.insert(clean);
        } else {
          all_dns.insert(clean);
        }
      }
    }
    ctx->local_ca_all_dns_.assign(all_dns.begin(), all_dns.end());
    ctx->local_ca_all_ips_.assign(all_ips.begin(), all_ips.end());

    // Check if local CA is actually needed at startup (uncovered names/IPs or
    // failed assigned certificates). If all assigned certs are valid now, the
    // CA stays uncreated until an assigned cert lapses at runtime (D-065).
    const auto invalid_assigned = ctx->store_.InvalidOrExpiredNames();
    bool has_uncovered = false;
    for (const std::string& d : local_ca_dns) {
      const std::string clean = CleanDns(d);
      if (!clean.empty() && !ctx->store_.IsAssigned(clean)) {
        has_uncovered = true;
        break;
      }
    }
    if (!has_uncovered) {
      for (const std::string& ip : local_ca_ips) {
        const std::string clean = CleanToken(ip);
        if (!clean.empty() && !ctx->store_.IsAssigned(clean)) {
          has_uncovered = true;
          break;
        }
      }
    }

    if ((has_uncovered || !invalid_assigned.empty()) &&
        (!ctx->local_ca_all_dns_.empty() || !ctx->local_ca_all_ips_.empty())) {
      std::string err;
      if (!ctx->GetOrCreateLocalCaLeaf(&err)) {
        return std::unexpected(err);
      }
      if (ctx->log_) {
        for (const std::string& name : invalid_assigned) {
          ctx->log_(LogSeverity::kWarn,
                    std::format("assigned TLS certificate for \"{}\" is missing, invalid, or "
                                "expired at startup; local CA is taking over (D-065)",
                                name));
        }
      }
    }
  } else {
    const auto invalid_assigned = ctx->store_.InvalidOrExpiredNames();
    if (ctx->log_) {
      for (const std::string& name : invalid_assigned) {
        ctx->log_(LogSeverity::kError,
                  std::format("assigned TLS certificate for \"{}\" is missing, invalid, or "
                              "expired and tls.local_ca = false; TLS handshakes for this name "
                              "will fail (D-065)",
                              name));
      }
    }
  }

  return ctx;
}

ReloadReport ServerContext::ReloadIfChanged() { return store_.ReloadIfChanged(); }

std::expected<std::unique_ptr<Session>, std::string> ServerContext::CreateSession(int fd) const {
  if (!dispatcher_ctx_ || dispatcher_ctx_->ctx == nullptr) {
    return std::unexpected("TLS dispatcher context is not initialized");
  }
  detail::SslPtr ssl(SSL_new(dispatcher_ctx_->ctx));
  if (!ssl) {
    return std::unexpected("SSL_new failed: " + detail::LastOpenSslError());
  }
  if (SSL_set_fd(ssl.get(), fd) != 1) {
    return std::unexpected("SSL_set_fd failed: " + detail::LastOpenSslError());
  }
  SSL_set_accept_state(ssl.get());
  return std::make_unique<Session>(ssl.release());
}

std::string ServerContext::LocalCaPem() const {
  std::lock_guard<std::mutex> lock(ca_mu_);
  return local_ca_pem_;
}

std::filesystem::path ServerContext::LocalCaCertPath() const {
  std::lock_guard<std::mutex> lock(ca_mu_);
  return local_ca_cert_path_;
}

bool ServerContext::HasLocalCa() const {
  std::lock_guard<std::mutex> lock(ca_mu_);
  return local_ca_leaf_ != nullptr;
}

int ServerContext::SniCallback(ssl_st* ssl, int* /*alert*/, void* arg) {
  auto* self = static_cast<ServerContext*>(arg);
  if (self == nullptr) {
    return SSL_TLSEXT_ERR_ALERT_FATAL;
  }
  return self->OnSni(ssl);
}

int ServerContext::OnSni(ssl_st* ssl) {
  const char* raw_sni = SSL_get_servername(ssl, TLSEXT_NAMETYPE_host_name);
  if (raw_sni != nullptr && raw_sni[0] != '\0') {
    const std::string name = detail::NormalizeName(raw_sni);
    if (auto valid = store_.FindValid(name); valid && valid->ctx != nullptr) {
      SSL_set_SSL_CTX(ssl, valid->ctx);
      return SSL_TLSEXT_ERR_OK;
    }
    if (local_ca_enabled_) {
      auto ca_leaf = GetOrCreateLocalCaLeaf();
      if (ca_leaf && ca_leaf->ctx != nullptr) {
        if (store_.IsAssigned(name) && log_) {
          log_(LogSeverity::kWarn,
               std::format("TLS certificate for \"{}\" is invalid or lapsed; serving local CA "
                           "fallback (D-065)",
                           name));
        }
        SSL_set_SSL_CTX(ssl, ca_leaf->ctx);
        return SSL_TLSEXT_ERR_OK;
      }
    }
    return SSL_TLSEXT_ERR_ALERT_FATAL;
  }

  // No SNI sent (e.g., direct IP connection): use local CA leaf if available.
  if (local_ca_enabled_) {
    auto ca_leaf = GetOrCreateLocalCaLeaf();
    if (ca_leaf && ca_leaf->ctx != nullptr) {
      SSL_set_SSL_CTX(ssl, ca_leaf->ctx);
      return SSL_TLSEXT_ERR_OK;
    }
  }
  return SSL_TLSEXT_ERR_ALERT_FATAL;
}

}  // namespace llmp::tls
