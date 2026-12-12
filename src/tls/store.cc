// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "tls/store.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "tls/openssl_util.h"

namespace llmp::tls {
namespace {

constexpr std::size_t kMaxCredFileBytes = std::size_t{1} << 20;  // 1 MiB

std::string ErrnoStr(int err) { return std::strerror(err); }  // NOLINT(concurrency-mt-unsafe)

FileStamp StampFromStat(const struct stat& st) {
  return FileStamp{
      .dev = static_cast<std::uint64_t>(st.st_dev),
      .ino = static_cast<std::uint64_t>(st.st_ino),
      .size = static_cast<std::int64_t>(st.st_size),
      .mtime_sec = static_cast<std::int64_t>(st.st_mtim.tv_sec),
      .mtime_nsec = static_cast<std::int64_t>(st.st_mtim.tv_nsec),
  };
}

std::expected<FileStamp, std::string> StatNoFollow(const std::filesystem::path& path) {
  struct stat st{};
  if (::lstat(path.c_str(), &st) != 0) {
    return std::unexpected(std::format("lstat {} failed: {}", path.string(), ErrnoStr(errno)));
  }
  if (S_ISLNK(st.st_mode)) {
    return std::unexpected(std::format("{} is a symlink (rejected by D-065)", path.string()));
  }
  if (!S_ISREG(st.st_mode)) {
    return std::unexpected(std::format("{} is not a regular file", path.string()));
  }
  return StampFromStat(st);
}

struct ReadFileResult {
  std::string bytes;
  FileStamp stamp;
};

// Opens a regular file with O_NOFOLLOW (rejecting symlinks), checks D-063/D-065
// ownership & permissions, and reads its contents.
std::expected<ReadFileResult, std::string> ReadCredentialFile(const std::filesystem::path& path,
                                                              bool contains_private_key) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
  if (fd < 0) {
    if (errno == ELOOP) {
      return std::unexpected(std::format("{} is a symlink (rejected by D-065)", path.string()));
    }
    return std::unexpected(std::format("cannot open {}: {}", path.string(), ErrnoStr(errno)));
  }

  struct stat st{};
  if (::fstat(fd, &st) != 0) {
    const int err = errno;
    ::close(fd);
    return std::unexpected(std::format("fstat {} failed: {}", path.string(), ErrnoStr(err)));
  }
  if (!S_ISREG(st.st_mode)) {
    ::close(fd);
    return std::unexpected(std::format("{} is not a regular file", path.string()));
  }

  const uid_t euid = ::geteuid();
  if (st.st_uid != 0 && st.st_uid != euid) {
    ::close(fd);
    return std::unexpected(
        std::format("{} is owned by uid {} (must be root or current user {})", path.string(),
                    static_cast<unsigned>(st.st_uid), static_cast<unsigned>(euid)));
  }

  const mode_t mode = st.st_mode & 07777;
  if (contains_private_key) {
    if ((mode & 0007) != 0) {
      ::close(fd);
      return std::unexpected(std::format(
          "{} has world-accessible permissions {:04o} (private keys must not be readable by "
          "others; D-063/D-065)",
          path.string(), static_cast<unsigned>(mode)));
    }
    if ((mode & 0020) != 0) {
      ::close(fd);
      return std::unexpected(
          std::format("{} is group-writable ({:04o}; rejected by D-063/D-065)", path.string(),
                      static_cast<unsigned>(mode)));
    }
  } else {
    if ((mode & 0022) != 0) {
      ::close(fd);
      return std::unexpected(
          std::format("{} is group- or world-writable ({:04o}; rejected by D-063/D-065)",
                      path.string(), static_cast<unsigned>(mode)));
    }
  }

  if (st.st_size < 0 || static_cast<std::size_t>(st.st_size) > kMaxCredFileBytes) {
    ::close(fd);
    return std::unexpected(std::format("{} exceeds maximum size ({} bytes)", path.string(),
                                       kMaxCredFileBytes));
  }

  std::string bytes(static_cast<std::size_t>(st.st_size), '\0');
  std::size_t total = 0;
  while (total < bytes.size()) {
    const ssize_t n = ::read(fd, bytes.data() + total, bytes.size() - total);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      const int err = errno;
      ::close(fd);
      return std::unexpected(std::format("read {} failed: {}", path.string(), ErrnoStr(err)));
    }
    if (n == 0) {
      break;
    }
    total += static_cast<std::size_t>(n);
  }
  ::close(fd);
  bytes.resize(total);
  return ReadFileResult{.bytes = std::move(bytes), .stamp = StampFromStat(st)};
}

std::expected<std::vector<detail::X509Ptr>, std::string> ParseCertChain(std::string_view pem) {
  detail::BioPtr bio(BIO_new_mem_buf(pem.data(), static_cast<int>(pem.size())));
  if (!bio) {
    return std::unexpected("BIO_new_mem_buf failed");
  }
  std::vector<detail::X509Ptr> chain;
  ERR_clear_error();
  while (true) {
    X509* raw = PEM_read_bio_X509(bio.get(), nullptr, nullptr, nullptr);
    if (raw == nullptr) {
      const unsigned long err = ERR_peek_last_error();
      if (!chain.empty() && ERR_GET_LIB(err) == ERR_LIB_PEM &&
          ERR_GET_REASON(err) == PEM_R_NO_START_LINE) {
        ERR_clear_error();
        break;
      }
      return std::unexpected("failed to parse X.509 certificate PEM: " +
                             detail::LastOpenSslError());
    }
    chain.emplace_back(raw);
  }
  if (chain.empty()) {
    return std::unexpected("no X.509 certificate found in PEM");
  }
  return chain;
}

std::expected<detail::EvpPkeyPtr, std::string> ParsePrivateKey(std::string_view pem) {
  detail::BioPtr bio(BIO_new_mem_buf(pem.data(), static_cast<int>(pem.size())));
  if (!bio) {
    return std::unexpected("BIO_new_mem_buf failed");
  }
  ERR_clear_error();
  detail::EvpPkeyPtr key(PEM_read_bio_PrivateKey(bio.get(), nullptr, nullptr, nullptr));
  if (!key) {
    return std::unexpected("failed to parse private key PEM: " + detail::LastOpenSslError());
  }
  return key;
}

}  // namespace

std::expected<LoadedPair, std::string> LoadCertificatePair(
    const config::TlsCertificateConfig& cfg) {
  std::string cert_pem;
  std::string key_pem;
  std::optional<FileStamp> primary_stamp;
  std::optional<FileStamp> secondary_stamp;

  if (cfg.pem) {
    auto f = ReadCredentialFile(*cfg.pem, /*contains_private_key=*/true);
    if (!f) {
      return std::unexpected(f.error());
    }
    cert_pem = f->bytes;
    key_pem = std::move(f->bytes);
    primary_stamp = f->stamp;
  } else if (cfg.cert && cfg.key) {
    auto cf = ReadCredentialFile(*cfg.cert, /*contains_private_key=*/false);
    if (!cf) {
      return std::unexpected(cf.error());
    }
    auto kf = ReadCredentialFile(*cfg.key, /*contains_private_key=*/true);
    if (!kf) {
      return std::unexpected(kf.error());
    }
    cert_pem = std::move(cf->bytes);
    key_pem = std::move(kf->bytes);
    primary_stamp = cf->stamp;
    secondary_stamp = kf->stamp;
  } else {
    return std::unexpected("certificate entry has neither pem nor cert+key");
  }

  auto chain = ParseCertChain(cert_pem);
  if (!chain) {
    return std::unexpected(chain.error());
  }
  auto key = ParsePrivateKey(key_pem);
  if (!key) {
    return std::unexpected(key.error());
  }

  X509* leaf = chain->front().get();
  if (X509_cmp_current_time(X509_get0_notBefore(leaf)) >= 0) {
    return std::unexpected("leaf certificate is not yet valid or has invalid notBefore");
  }
  if (X509_cmp_current_time(X509_get0_notAfter(leaf)) <= 0) {
    return std::unexpected("leaf certificate is expired or has invalid notAfter");
  }
  const auto not_after = detail::Asn1TimeToTimePoint(X509_get0_notAfter(leaf));
  if (!not_after) {
    return std::unexpected("leaf certificate has invalid notAfter timestamp");
  }

  // Validate intermediate chain certificates are also currently valid.
  for (std::size_t i = 1; i < chain->size(); ++i) {
    X509* inter = (*chain)[i].get();
    if (X509_cmp_current_time(X509_get0_notBefore(inter)) >= 0) {
      return std::unexpected(
          std::format("intermediate chain certificate [{}] is not yet valid", i));
    }
    if (X509_cmp_current_time(X509_get0_notAfter(inter)) <= 0) {
      return std::unexpected(std::format("intermediate chain certificate [{}] is expired", i));
    }
  }

  detail::SslCtxPtr ctx(SSL_CTX_new(TLS_server_method()));
  if (!ctx || !detail::ConfigureHardenedServerCtx(ctx.get())) {
    return std::unexpected("SSL_CTX_new failed: " + detail::LastOpenSslError());
  }
  if (SSL_CTX_use_certificate(ctx.get(), leaf) != 1) {
    return std::unexpected("SSL_CTX_use_certificate failed: " + detail::LastOpenSslError());
  }
  for (std::size_t i = 1; i < chain->size(); ++i) {
    // SSL_CTX_add_extra_chain_cert takes ownership of the X509*.
    if (SSL_CTX_add_extra_chain_cert(ctx.get(), (*chain)[i].get()) != 1) {
      return std::unexpected("SSL_CTX_add_extra_chain_cert failed: " + detail::LastOpenSslError());
    }
    (*chain)[i].release();
  }
  if (SSL_CTX_use_PrivateKey(ctx.get(), key->get()) != 1) {
    return std::unexpected("SSL_CTX_use_PrivateKey failed: " + detail::LastOpenSslError());
  }
  if (SSL_CTX_check_private_key(ctx.get()) != 1) {
    return std::unexpected("private key does not match certificate: " +
                           detail::LastOpenSslError());
  }

  return LoadedPair{
      .ssl_ctx = std::make_shared<SslCtxHolder>(ctx.release()),
      .not_after = *not_after,
      .primary_stamp = primary_stamp,
      .secondary_stamp = secondary_stamp,
  };
}

CertificateStore::CertificateStore(const config::TlsConfig& config, LogCallback log)
    : expiry_warning_days_(config.expiry_warning_days), log_(std::move(log)) {
  slots_.reserve(config.certificates.size());
  for (const config::TlsCertificateConfig& entry : config.certificates) {
    const std::size_t idx = slots_.size();
    Slot slot;
    slot.config = entry;
    for (const std::string& name : entry.names) {
      name_to_slot_[detail::NormalizeName(name)] = idx;
    }
    slots_.push_back(std::move(slot));
  }
}

void CertificateStore::EmitLog(LogSeverity sev, std::string_view msg) const {
  if (log_) {
    log_(sev, msg);
  }
}

bool CertificateStore::CheckExpiryWarning(const Slot& slot,
                                          std::chrono::system_clock::time_point now) const {
  if (!slot.ssl_ctx) {
    return false;
  }
  const auto remaining = slot.not_after - now;
  const auto threshold = std::chrono::hours(24LL * static_cast<long long>(expiry_warning_days_));
  if (remaining <= threshold) {
    const auto hours_left =
        std::chrono::duration_cast<std::chrono::hours>(remaining).count();
    const std::string primary_name =
        slot.config.names.empty() ? "<unnamed>" : slot.config.names.front();
    EmitLog(LogSeverity::kWarn,
            std::format("TLS certificate for {} expires in {} hours (threshold {} days)",
                        primary_name, hours_left, expiry_warning_days_));
    return true;
  }
  return false;
}

ReloadReport CertificateStore::LoadAll() {
  ReloadReport report;
  const auto now = std::chrono::system_clock::now();
  std::lock_guard<std::mutex> lock(mu_);
  for (Slot& slot : slots_) {
    auto loaded = LoadCertificatePair(slot.config);
    if (!loaded) {
      slot.last_error = loaded.error();
      ++report.failed;
      const std::string primary_name =
          slot.config.names.empty() ? "<unnamed>" : slot.config.names.front();
      EmitLog(LogSeverity::kError,
              std::format("failed to load TLS certificate for {}: {}", primary_name,
                          loaded.error()));
      continue;
    }
    slot.ssl_ctx = std::move(loaded->ssl_ctx);
    slot.not_after = loaded->not_after;
    slot.primary_stamp = loaded->primary_stamp;
    slot.secondary_stamp = loaded->secondary_stamp;
    slot.last_error.clear();
    ++report.reloaded;
    if (CheckExpiryWarning(slot, now)) {
      ++report.expiry_warnings;
    }
  }
  return report;
}

ReloadReport CertificateStore::ReloadIfChanged() {
  ReloadReport report;
  const auto now = std::chrono::system_clock::now();
  std::lock_guard<std::mutex> lock(mu_);
  for (Slot& slot : slots_) {
    bool changed = !slot.ssl_ctx;
    std::string stat_err;
    if (slot.config.pem) {
      auto st = StatNoFollow(*slot.config.pem);
      if (!st) {
        stat_err = st.error();
      } else if (!slot.primary_stamp || *st != *slot.primary_stamp) {
        changed = true;
      }
    } else if (slot.config.cert && slot.config.key) {
      auto st1 = StatNoFollow(*slot.config.cert);
      auto st2 = StatNoFollow(*slot.config.key);
      if (!st1) {
        stat_err = st1.error();
      } else if (!st2) {
        stat_err = st2.error();
      } else if (!slot.primary_stamp || !slot.secondary_stamp || *st1 != *slot.primary_stamp ||
                 *st2 != *slot.secondary_stamp) {
        changed = true;
      }
    }

    if (!stat_err.empty()) {
      ++report.failed;
      slot.last_error = stat_err;
      const std::string primary_name =
          slot.config.names.empty() ? "<unnamed>" : slot.config.names.front();
      EmitLog(LogSeverity::kWarn,
              std::format("TLS certificate reload check failed for {} (keeping existing pair): {}",
                          primary_name, stat_err));
      continue;
    }

    if (!changed) {
      if (CheckExpiryWarning(slot, now)) {
        ++report.expiry_warnings;
      }
      continue;
    }

    auto loaded = LoadCertificatePair(slot.config);
    if (!loaded) {
      ++report.failed;
      slot.last_error = loaded.error();
      const std::string primary_name =
          slot.config.names.empty() ? "<unnamed>" : slot.config.names.front();
      EmitLog(LogSeverity::kWarn,
              std::format("TLS certificate reload failed for {} (keeping existing valid pair): {}",
                          primary_name, loaded.error()));
      continue;
    }
    slot.ssl_ctx = std::move(loaded->ssl_ctx);
    slot.not_after = loaded->not_after;
    slot.primary_stamp = loaded->primary_stamp;
    slot.secondary_stamp = loaded->secondary_stamp;
    slot.last_error.clear();
    ++report.reloaded;
    const std::string primary_name =
        slot.config.names.empty() ? "<unnamed>" : slot.config.names.front();
    EmitLog(LogSeverity::kInfo, std::format("reloaded TLS certificate for {}", primary_name));
    if (CheckExpiryWarning(slot, now)) {
      ++report.expiry_warnings;
    }
  }
  return report;
}

std::shared_ptr<SslCtxHolder> CertificateStore::FindValid(std::string_view name) const {
  const std::string norm = detail::NormalizeName(name);
  const auto now = std::chrono::system_clock::now();
  std::lock_guard<std::mutex> lock(mu_);
  const auto it = name_to_slot_.find(norm);
  if (it == name_to_slot_.end()) {
    return nullptr;
  }
  const Slot& slot = slots_[it->second];
  if (!slot.ssl_ctx || slot.not_after <= now) {
    return nullptr;
  }
  return slot.ssl_ctx;
}

bool CertificateStore::IsAssigned(std::string_view name) const {
  const std::string norm = detail::NormalizeName(name);
  std::lock_guard<std::mutex> lock(mu_);
  return name_to_slot_.contains(norm);
}

std::vector<std::string> CertificateStore::InvalidOrExpiredNames() const {
  const auto now = std::chrono::system_clock::now();
  std::lock_guard<std::mutex> lock(mu_);
  std::vector<std::string> out;
  for (const Slot& slot : slots_) {
    if (!slot.ssl_ctx || slot.not_after <= now) {
      for (const std::string& name : slot.config.names) {
        out.push_back(name);
      }
    }
  }
  return out;
}

}  // namespace llmp::tls
