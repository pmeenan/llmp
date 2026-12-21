// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Node-local name-constrained CA (D-065): lazily created in `<state>/tls/`
// (0700 dir, 0600 key) with an RFC 5280 critical Name Constraints extension
// covering only the node's configured names and IP addresses.
#ifndef LLMP_TLS_LOCAL_CA_H_
#define LLMP_TLS_LOCAL_CA_H_

#include <chrono>
#include <expected>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

struct ssl_ctx_st;

namespace llmp::tls {

// SHA-256 fingerprint of a DER-encoded X.509 certificate.
struct CertFingerprint {
  std::string hex_lower;    // 64 lowercase hex characters
  std::string colon_upper;  // "AA:BB:...:FF" uppercase colon-separated
};

// Computes the SHA-256 fingerprint of the DER-encoded X.509 certificate given
// either PEM contents directly or a path to a PEM certificate file.
std::expected<CertFingerprint, std::string> CertSha256FingerprintHex(std::string_view pem_or_path);

struct SslCtxHolder {
  ssl_ctx_st* ctx = nullptr;
  explicit SslCtxHolder(ssl_ctx_st* c) noexcept : ctx(c) {}
  SslCtxHolder(const SslCtxHolder&) = delete;
  SslCtxHolder& operator=(const SslCtxHolder&) = delete;
  ~SslCtxHolder();
};

struct LocalCaInfo {
  std::filesystem::path ca_cert_path;
  std::filesystem::path ca_key_path;
  bool reissued = false;
  std::vector<std::string> permitted_dns;
  std::vector<std::string> permitted_ips;
};

struct LeafCert {
  std::string cert_pem;
  std::string key_pem;
  std::string ca_pem;
  std::chrono::system_clock::time_point not_after;
  std::shared_ptr<SslCtxHolder> ssl_ctx;
};

class LocalCa {
 public:
  explicit LocalCa(std::filesystem::path state_dir);

  // Directory `<state_dir>/tls`.
  std::filesystem::path Dir() const { return state_dir_ / "tls"; }
  std::filesystem::path CertPath() const { return Dir() / "ca.crt"; }
  std::filesystem::path KeyPath() const { return Dir() / "ca.key"; }

  // Ensures the local CA exists and its critical Name Constraints match
  // `dns_names` and `ip_addresses`. Creates `<state_dir>/tls` (0700) and
  // `ca.key` (0600) lazily; re-issues `ca.crt` if the covered set changed.
  std::expected<LocalCaInfo, std::string> Ensure(std::span<const std::string> dns_names,
                                                 std::span<const std::string> ip_addresses);

  // Issues an in-memory leaf certificate signed by this CA with all
  // `dns_names` and `ip_addresses` in its SAN extension (never CN-only).
  std::expected<LeafCert, std::string> IssueLeaf(std::span<const std::string> dns_names,
                                                 std::span<const std::string> ip_addresses) const;

  // Reads the persisted CA certificate PEM from `<state_dir>/tls/ca.crt`.
  static std::expected<std::string, std::string> ReadCaCertPem(
      const std::filesystem::path& state_dir);

  // Public CA certificate path for `<state_dir>/tls/ca.crt` (never ca.key).
  static std::filesystem::path CertPathFor(const std::filesystem::path& state_dir) {
    return state_dir / "tls" / "ca.crt";
  }

  // Returns the in-memory public CA certificate PEM (never the private key).
  const std::string& CaCertPem() const { return ca_cert_pem_; }

 private:
  std::filesystem::path state_dir_;
  std::string ca_cert_pem_;
  std::string ca_key_pem_;
};

}  // namespace llmp::tls

#endif  // LLMP_TLS_LOCAL_CA_H_
