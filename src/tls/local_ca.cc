// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "tls/local_ca.h"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <memory>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "tls/openssl_util.h"

namespace llmp::tls {

SslCtxHolder::~SslCtxHolder() {
  if (ctx != nullptr) {
    SSL_CTX_free(ctx);
  }
}

namespace {

constexpr std::size_t kMaxPemBytes = std::size_t{1} << 20;
constexpr long kCaValiditySeconds = 10L * 365L * 24L * 3600L;  // 10 years
constexpr long kLeafValiditySeconds = 90L * 24L * 3600L;       // 90 days
constexpr long kCaRenewMarginSeconds = 30L * 24L * 3600L;      // 30 days

std::string ErrnoStr(int err) { return std::strerror(err); }  // NOLINT(concurrency-mt-unsafe)

struct ParsedIp {
  bool ipv6 = false;
  std::array<unsigned char, 16> bytes{};
  std::string canonical;
};

std::expected<ParsedIp, std::string> ParseIp(std::string_view text) {
  ParsedIp out;
  struct in_addr v4{};
  struct in6_addr v6{};
  const std::string s(text);
  if (::inet_pton(AF_INET, s.c_str(), &v4) == 1) {
    out.ipv6 = false;
    std::memcpy(out.bytes.data(), &v4, 4);
    char buf[INET_ADDRSTRLEN]{};
    ::inet_ntop(AF_INET, &v4, buf, sizeof(buf));
    out.canonical = buf;
    return out;
  }
  if (::inet_pton(AF_INET6, s.c_str(), &v6) == 1) {
    out.ipv6 = true;
    std::memcpy(out.bytes.data(), &v6, 16);
    char buf[INET6_ADDRSTRLEN]{};
    ::inet_ntop(AF_INET6, &v6, buf, sizeof(buf));
    out.canonical = buf;
    return out;
  }
  return std::unexpected(std::format("invalid IP address \"{}\"", text));
}

std::expected<std::string, std::string> ReadRegularFileNoFollow(const std::filesystem::path& path,
                                                                bool require_private_mode) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
  if (fd < 0) {
    return std::unexpected(std::format("cannot open {}: {}", path.string(), ErrnoStr(errno)));
  }
  struct stat st{};
  if (::fstat(fd, &st) != 0) {
    const int err = errno;
    ::close(fd);
    return std::unexpected(std::format("cannot stat {}: {}", path.string(), ErrnoStr(err)));
  }
  if (!S_ISREG(st.st_mode)) {
    ::close(fd);
    return std::unexpected(std::format("{} is not a regular file", path.string()));
  }
  if (require_private_mode && (st.st_mode & 0077) != 0) {
    ::close(fd);
    return std::unexpected(std::format("{} has overly permissive mode {:04o} (expected 0600)",
                                       path.string(), static_cast<unsigned>(st.st_mode & 07777)));
  }
  if (st.st_size < 0 || static_cast<std::size_t>(st.st_size) > kMaxPemBytes) {
    ::close(fd);
    return std::unexpected(std::format("{} exceeds maximum PEM size", path.string()));
  }
  std::string content(static_cast<std::size_t>(st.st_size), '\0');
  std::size_t total = 0;
  while (total < content.size()) {
    const ssize_t n = ::read(fd, content.data() + total, content.size() - total);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      const int err = errno;
      ::close(fd);
      return std::unexpected(std::format("cannot read {}: {}", path.string(), ErrnoStr(err)));
    }
    if (n == 0) {
      break;
    }
    total += static_cast<std::size_t>(n);
  }
  ::close(fd);
  content.resize(total);
  return content;
}

std::expected<void, std::string> WriteFileAtomic(const std::filesystem::path& path,
                                                 std::string_view data, mode_t mode) {
  unsigned char rnd[8]{};
  if (RAND_bytes(rnd, sizeof(rnd)) != 1) {
    return std::unexpected("RAND_bytes failed: " + detail::LastOpenSslError());
  }
  std::string suffix;
  for (const unsigned char b : rnd) {
    suffix += std::format("{:02x}", b);
  }
  const std::filesystem::path tmp =
      path.parent_path() / (path.filename().string() + ".tmp." + suffix);
  const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, mode);
  if (fd < 0) {
    return std::unexpected(
        std::format("cannot create temp file {}: {}", tmp.string(), ErrnoStr(errno)));
  }
  if (::fchmod(fd, mode) != 0) {
    const int err = errno;
    ::close(fd);
    ::unlink(tmp.c_str());
    return std::unexpected(std::format("cannot chmod {}: {}", tmp.string(), ErrnoStr(err)));
  }
  std::size_t written = 0;
  while (written < data.size()) {
    const ssize_t n = ::write(fd, data.data() + written, data.size() - written);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      const int err = errno;
      ::close(fd);
      ::unlink(tmp.c_str());
      return std::unexpected(std::format("cannot write {}: {}", tmp.string(), ErrnoStr(err)));
    }
    written += static_cast<std::size_t>(n);
  }
  if (::fsync(fd) != 0) {
    const int err = errno;
    ::close(fd);
    ::unlink(tmp.c_str());
    return std::unexpected(std::format("cannot fsync {}: {}", tmp.string(), ErrnoStr(err)));
  }
  if (::close(fd) != 0) {
    const int err = errno;
    ::unlink(tmp.c_str());
    return std::unexpected(std::format("cannot close {}: {}", tmp.string(), ErrnoStr(err)));
  }
  if (::rename(tmp.c_str(), path.c_str()) != 0) {
    const int err = errno;
    ::unlink(tmp.c_str());
    return std::unexpected(
        std::format("cannot rename {} to {}: {}", tmp.string(), path.string(), ErrnoStr(err)));
  }
  return {};
}

std::expected<void, std::string> EnsureSecureDir(const std::filesystem::path& dir) {
  std::error_code ec;
  if (!std::filesystem::exists(dir, ec)) {
    std::filesystem::create_directories(dir.parent_path(), ec);
    if (::mkdir(dir.c_str(), 0700) != 0 && errno != EEXIST) {
      return std::unexpected(std::format("cannot create {}: {}", dir.string(), ErrnoStr(errno)));
    }
  }
  struct stat st{};
  if (::lstat(dir.c_str(), &st) != 0) {
    return std::unexpected(std::format("cannot stat {}: {}", dir.string(), ErrnoStr(errno)));
  }
  if (!S_ISDIR(st.st_mode)) {
    return std::unexpected(std::format("{} is not a directory", dir.string()));
  }
  if ((st.st_mode & 0777) != 0700) {
    if (::chmod(dir.c_str(), 0700) != 0) {
      return std::unexpected(
          std::format("cannot set 0700 on {}: {}", dir.string(), ErrnoStr(errno)));
    }
  }
  return {};
}

std::expected<detail::EvpPkeyPtr, std::string> GenerateEcP256Key() {
  detail::EvpPkeyPtr key(EVP_EC_gen("P-256"));
  if (!key) {
    return std::unexpected("EVP_EC_gen(P-256) failed: " + detail::LastOpenSslError());
  }
  return key;
}

std::expected<std::string, std::string> PrivateKeyToPem(EVP_PKEY* key) {
  detail::BioPtr bio(BIO_new(BIO_s_mem()));
  if (!bio ||
      PEM_write_bio_PrivateKey(bio.get(), key, nullptr, nullptr, 0, nullptr, nullptr) != 1) {
    return std::unexpected("PEM_write_bio_PrivateKey failed: " + detail::LastOpenSslError());
  }
  BUF_MEM* mem = nullptr;
  BIO_get_mem_ptr(bio.get(), &mem);
  return std::string(mem->data, mem->length);
}

std::expected<std::string, std::string> CertToPem(X509* cert) {
  detail::BioPtr bio(BIO_new(BIO_s_mem()));
  if (!bio || PEM_write_bio_X509(bio.get(), cert) != 1) {
    return std::unexpected("PEM_write_bio_X509 failed: " + detail::LastOpenSslError());
  }
  BUF_MEM* mem = nullptr;
  BIO_get_mem_ptr(bio.get(), &mem);
  return std::string(mem->data, mem->length);
}

std::expected<detail::EvpPkeyPtr, std::string> PemToPrivateKey(std::string_view pem) {
  detail::BioPtr bio(BIO_new_mem_buf(pem.data(), static_cast<int>(pem.size())));
  if (!bio) {
    return std::unexpected("BIO_new_mem_buf failed");
  }
  detail::EvpPkeyPtr key(PEM_read_bio_PrivateKey(bio.get(), nullptr, nullptr, nullptr));
  if (!key) {
    return std::unexpected("PEM_read_bio_PrivateKey failed: " + detail::LastOpenSslError());
  }
  return key;
}

std::expected<detail::X509Ptr, std::string> PemToCert(std::string_view pem) {
  detail::BioPtr bio(BIO_new_mem_buf(pem.data(), static_cast<int>(pem.size())));
  if (!bio) {
    return std::unexpected("BIO_new_mem_buf failed");
  }
  detail::X509Ptr cert(PEM_read_bio_X509(bio.get(), nullptr, nullptr, nullptr));
  if (!cert) {
    return std::unexpected("PEM_read_bio_X509 failed: " + detail::LastOpenSslError());
  }
  return cert;
}

bool SetRandomSerial(X509* cert) {
  unsigned char bytes[16]{};
  if (RAND_bytes(bytes, sizeof(bytes)) != 1) {
    return false;
  }
  bytes[0] &= 0x7F;  // positive ASN.1 integer
  bytes[0] |= 0x01;  // non-zero
  detail::BnPtr bn(BN_bin2bn(bytes, sizeof(bytes), nullptr));
  if (!bn) {
    return false;
  }
  detail::Asn1IntegerPtr serial(BN_to_ASN1_INTEGER(bn.get(), nullptr));
  if (!serial) {
    return false;
  }
  return X509_set_serialNumber(cert, serial.get()) == 1;
}

bool AddV3Ext(X509* cert, X509* issuer, int nid, const char* value) {
  X509V3_CTX ctx{};
  X509V3_set_ctx_nodb(&ctx);
  X509V3_set_ctx(&ctx, issuer, cert, nullptr, nullptr, 0);
  detail::X509ExtPtr ext(X509V3_EXT_conf_nid(nullptr, &ctx, nid, value));
  if (!ext) {
    return false;
  }
  return X509_add_ext(cert, ext.get(), -1) == 1;
}

std::string DnsConstraintName(std::string_view dns) {
  if (dns.starts_with("*.")) {
    dns.remove_prefix(2);
  }
  return std::string(dns);
}

// Builds RFC 5280 critical Name Constraints extension:
// - Permitted DNS names: each entry in `dns_names`.
// - Permitted IPs: exact /32 (IPv4) or /128 (IPv6) for each entry in `ips`.
// - If `dns_names` is empty: explicitly exclude zero-length DNS name ("").
// - If `ips` is empty: explicitly exclude IPv4 0.0.0.0/0 and IPv6 ::/0.
std::expected<void, std::string> AddCriticalNameConstraints(
    X509* cert, const std::vector<std::string>& dns_names, const std::vector<ParsedIp>& ips) {
  detail::NameConstraintsPtr nc(NAME_CONSTRAINTS_new());
  if (!nc) {
    return std::unexpected("NAME_CONSTRAINTS_new failed");
  }

  auto push_subtree = [](STACK_OF(GENERAL_SUBTREE) * *stack,
                         detail::GeneralSubtreePtr sub) -> bool {
    if (*stack == nullptr) {
      *stack = sk_GENERAL_SUBTREE_new_null();
      if (*stack == nullptr) {
        return false;
      }
    }
    if (sk_GENERAL_SUBTREE_push(*stack, sub.get()) == 0) {
      return false;
    }
    sub.release();
    return true;
  };

  auto make_dns_subtree = [](std::string_view dns) -> detail::GeneralSubtreePtr {
    detail::GeneralSubtreePtr sub(GENERAL_SUBTREE_new());
    if (!sub) {
      return nullptr;
    }
    ASN1_IA5STRING* ia5 = ASN1_IA5STRING_new();
    if (ia5 == nullptr || ASN1_STRING_set(ia5, dns.data(), static_cast<int>(dns.size())) != 1) {
      ASN1_IA5STRING_free(ia5);
      return nullptr;
    }
    sub->base->type = GEN_DNS;
    sub->base->d.dNSName = ia5;
    return sub;
  };

  auto make_ip_subtree = [](const unsigned char* data, int len) -> detail::GeneralSubtreePtr {
    detail::GeneralSubtreePtr sub(GENERAL_SUBTREE_new());
    if (!sub) {
      return nullptr;
    }
    ASN1_OCTET_STRING* oct = ASN1_OCTET_STRING_new();
    if (oct == nullptr || ASN1_OCTET_STRING_set(oct, data, len) != 1) {
      ASN1_OCTET_STRING_free(oct);
      return nullptr;
    }
    sub->base->type = GEN_IPADD;
    sub->base->d.iPAddress = oct;
    return sub;
  };

  std::set<std::string> constraint_dns;
  for (const std::string& dns : dns_names) {
    std::string nc_dns = DnsConstraintName(dns);
    if (!nc_dns.empty()) {
      constraint_dns.insert(std::move(nc_dns));
    }
  }
  for (const std::string& dns : constraint_dns) {
    auto sub = make_dns_subtree(dns);
    if (!sub || !push_subtree(&nc->permittedSubtrees, std::move(sub))) {
      return std::unexpected("failed to add permitted DNS Name Constraint");
    }
  }
  for (const ParsedIp& ip : ips) {
    if (!ip.ipv6) {
      unsigned char buf[8]{};
      std::memcpy(buf, ip.bytes.data(), 4);
      std::memset(buf + 4, 0xFF, 4);
      auto sub = make_ip_subtree(buf, 8);
      if (!sub || !push_subtree(&nc->permittedSubtrees, std::move(sub))) {
        return std::unexpected("failed to add permitted IPv4 Name Constraint");
      }
    } else {
      unsigned char buf[32]{};
      std::memcpy(buf, ip.bytes.data(), 16);
      std::memset(buf + 16, 0xFF, 16);
      auto sub = make_ip_subtree(buf, 32);
      if (!sub || !push_subtree(&nc->permittedSubtrees, std::move(sub))) {
        return std::unexpected("failed to add permitted IPv6 Name Constraint");
      }
    }
  }

  // RFC 5280: a name type with no permitted subtree is unconstrained unless
  // explicitly excluded.
  if (constraint_dns.empty()) {
    auto sub = make_dns_subtree("");
    if (!sub || !push_subtree(&nc->excludedSubtrees, std::move(sub))) {
      return std::unexpected("failed to add excluded zero-length DNS Name Constraint");
    }
  }
  if (ips.empty()) {
    const unsigned char v4_all[8]{};
    const unsigned char v6_all[32]{};
    auto sub4 = make_ip_subtree(v4_all, 8);
    auto sub6 = make_ip_subtree(v6_all, 32);
    if (!sub4 || !push_subtree(&nc->excludedSubtrees, std::move(sub4)) || !sub6 ||
        !push_subtree(&nc->excludedSubtrees, std::move(sub6))) {
      return std::unexpected("failed to add excluded IPv4/IPv6 Name Constraints");
    }
  }

  detail::X509ExtPtr ext(X509V3_EXT_i2d(NID_name_constraints, /*crit=*/1, nc.get()));
  if (!ext || X509_add_ext(cert, ext.get(), -1) != 1) {
    return std::unexpected("failed to attach critical Name Constraints extension: " +
                           detail::LastOpenSslError());
  }
  return {};
}

// Checks whether an existing CA cert has critical Name Constraints matching
// the exact requested DNS names and IP addresses (including explicit
// exclusions when either set is empty).
bool CaMatchesConstraints(X509* cert, const std::vector<std::string>& want_dns,
                          const std::vector<ParsedIp>& want_ips) {
  int crit = 0;
  detail::NameConstraintsPtr nc(
      static_cast<NAME_CONSTRAINTS*>(X509_get_ext_d2i(cert, NID_name_constraints, &crit, nullptr)));
  if (!nc || crit != 1) {
    return false;
  }

  std::set<std::string> got_dns;
  std::set<std::string> got_ips;
  if (nc->permittedSubtrees != nullptr) {
    const int n = sk_GENERAL_SUBTREE_num(nc->permittedSubtrees);
    for (int i = 0; i < n; ++i) {
      const GENERAL_SUBTREE* sub = sk_GENERAL_SUBTREE_value(nc->permittedSubtrees, i);
      if (sub == nullptr || sub->base == nullptr) {
        return false;
      }
      if (sub->base->type == GEN_DNS) {
        const ASN1_IA5STRING* ia5 = sub->base->d.dNSName;
        got_dns.emplace(reinterpret_cast<const char*>(ASN1_STRING_get0_data(ia5)),
                        static_cast<std::size_t>(ASN1_STRING_length(ia5)));
      } else if (sub->base->type == GEN_IPADD) {
        const ASN1_OCTET_STRING* oct = sub->base->d.iPAddress;
        const int len = ASN1_STRING_length(oct);
        const unsigned char* data = ASN1_STRING_get0_data(oct);
        const auto all_ff = [](const unsigned char* p, int k) {
          for (int j = 0; j < k; ++j) {
            if (p[j] != 0xFF) {
              return false;
            }
          }
          return true;
        };
        if (len == 8) {
          if (!all_ff(data + 4, 4)) {
            return false;
          }
          char buf[INET_ADDRSTRLEN]{};
          ::inet_ntop(AF_INET, data, buf, sizeof(buf));
          got_ips.emplace(buf);
        } else if (len == 32) {
          if (!all_ff(data + 16, 16)) {
            return false;
          }
          char buf[INET6_ADDRSTRLEN]{};
          ::inet_ntop(AF_INET6, data, buf, sizeof(buf));
          got_ips.emplace(buf);
        } else {
          return false;
        }
      } else {
        return false;
      }
    }
  }

  std::set<std::string> exp_dns;
  for (const std::string& dns : want_dns) {
    std::string nc_dns = DnsConstraintName(dns);
    if (!nc_dns.empty()) {
      exp_dns.insert(std::move(nc_dns));
    }
  }
  std::set<std::string> exp_ips;
  for (const ParsedIp& ip : want_ips) {
    exp_ips.insert(ip.canonical);
  }
  if (got_dns != exp_dns || got_ips != exp_ips) {
    return false;
  }

  bool has_excl_dns_empty = false;
  bool has_excl_v4_all = false;
  bool has_excl_v6_all = false;
  if (nc->excludedSubtrees != nullptr) {
    const int n = sk_GENERAL_SUBTREE_num(nc->excludedSubtrees);
    for (int i = 0; i < n; ++i) {
      const GENERAL_SUBTREE* sub = sk_GENERAL_SUBTREE_value(nc->excludedSubtrees, i);
      if (sub == nullptr || sub->base == nullptr) {
        return false;
      }
      if (sub->base->type == GEN_DNS && ASN1_STRING_length(sub->base->d.dNSName) == 0) {
        has_excl_dns_empty = true;
      } else if (sub->base->type == GEN_IPADD) {
        const int len = ASN1_STRING_length(sub->base->d.iPAddress);
        const unsigned char* data = ASN1_STRING_get0_data(sub->base->d.iPAddress);
        const auto all_zero = [](const unsigned char* p, int k) {
          for (int j = 0; j < k; ++j) {
            if (p[j] != 0) {
              return false;
            }
          }
          return true;
        };
        if (len == 8 && all_zero(data, 8)) {
          has_excl_v4_all = true;
        } else if (len == 32 && all_zero(data, 32)) {
          has_excl_v6_all = true;
        } else {
          return false;
        }
      } else {
        return false;
      }
    }
  }
  if (has_excl_dns_empty != exp_dns.empty()) {
    return false;
  }
  if (has_excl_v4_all != want_ips.empty() || has_excl_v6_all != want_ips.empty()) {
    return false;
  }
  return true;
}

std::expected<detail::X509Ptr, std::string> BuildCaCert(EVP_PKEY* ca_key,
                                                        const std::vector<std::string>& dns_names,
                                                        const std::vector<ParsedIp>& ips) {
  detail::X509Ptr cert(X509_new());
  if (!cert) {
    return std::unexpected("X509_new failed");
  }
  if (X509_set_version(cert.get(), 2) != 1 || !SetRandomSerial(cert.get())) {
    return std::unexpected("failed to set CA version/serial");
  }
  X509_gmtime_adj(X509_getm_notBefore(cert.get()), -300);
  X509_gmtime_adj(X509_getm_notAfter(cert.get()), kCaValiditySeconds);
  if (X509_set_pubkey(cert.get(), ca_key) != 1) {
    return std::unexpected("X509_set_pubkey failed");
  }
  X509_NAME* name = X509_get_subject_name(cert.get());
  X509_NAME_add_entry_by_txt(name, "O", MBSTRING_ASC,
                             reinterpret_cast<const unsigned char*>("llmpalooza"), -1, -1, 0);
  X509_NAME_add_entry_by_txt(name, "CN", MBSTRING_ASC,
                             reinterpret_cast<const unsigned char*>("llmpalooza Local CA"), -1, -1,
                             0);
  if (X509_set_issuer_name(cert.get(), name) != 1) {
    return std::unexpected("X509_set_issuer_name failed");
  }
  if (!AddV3Ext(cert.get(), cert.get(), NID_basic_constraints, "critical,CA:TRUE,pathlen:0") ||
      !AddV3Ext(cert.get(), cert.get(), NID_key_usage, "critical,keyCertSign,cRLSign") ||
      !AddV3Ext(cert.get(), cert.get(), NID_subject_key_identifier, "hash")) {
    return std::unexpected("failed to add CA v3 extensions: " + detail::LastOpenSslError());
  }
  if (auto nc_res = AddCriticalNameConstraints(cert.get(), dns_names, ips); !nc_res) {
    return std::unexpected(nc_res.error());
  }
  if (X509_sign(cert.get(), ca_key, EVP_sha256()) == 0) {
    return std::unexpected("X509_sign(CA) failed: " + detail::LastOpenSslError());
  }
  return cert;
}

std::string TrimWhitespace(std::string_view text) {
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

std::string CleanDnsToken(std::string_view raw) {
  std::string norm = detail::NormalizeName(TrimWhitespace(raw));
  while (norm.ends_with('.')) {
    norm.pop_back();
  }
  return norm;
}

// Normalizes, deduplicates, and sorts DNS names and IP addresses. Empty or
// whitespace-only entries are ignored; IP literals passed in `dns_names` are
// classified into `clean_ips`.
std::expected<void, std::string> CleanDnsAndIpLists(std::span<const std::string> dns_names,
                                                    std::span<const std::string> ip_addresses,
                                                    std::vector<std::string>& clean_dns,
                                                    std::vector<ParsedIp>& clean_ips) {
  std::set<std::string> sorted_dns;
  std::set<std::string> seen_ips;
  clean_ips.clear();

  for (const std::string& d : dns_names) {
    const std::string norm = CleanDnsToken(d);
    if (norm.empty()) {
      continue;
    }
    if (auto parsed_ip = ParseIp(norm); parsed_ip.has_value()) {
      if (seen_ips.insert(parsed_ip->canonical).second) {
        clean_ips.push_back(std::move(*parsed_ip));
      }
      continue;
    }
    sorted_dns.insert(norm);
  }

  for (const std::string& ip_text : ip_addresses) {
    const std::string trimmed = TrimWhitespace(ip_text);
    if (trimmed.empty()) {
      continue;
    }
    auto parsed = ParseIp(trimmed);
    if (!parsed) {
      return std::unexpected(parsed.error());
    }
    if (seen_ips.insert(parsed->canonical).second) {
      clean_ips.push_back(std::move(*parsed));
    }
  }

  clean_dns.assign(sorted_dns.begin(), sorted_dns.end());
  std::ranges::sort(clean_ips,
                    [](const ParsedIp& a, const ParsedIp& b) { return a.canonical < b.canonical; });
  return {};
}

}  // namespace

std::expected<CertFingerprint, std::string> CertSha256FingerprintHex(
    std::string_view pem_or_path) {
  std::string pem_storage;
  std::string_view pem = pem_or_path;
  if (pem_or_path.find("-----BEGIN ") == std::string_view::npos) {
    const std::string trimmed = TrimWhitespace(pem_or_path);
    if (trimmed.empty()) {
      return std::unexpected("certificate PEM or path is empty");
    }
    auto file_pem = ReadRegularFileNoFollow(trimmed, /*require_private_mode=*/false);
    if (!file_pem) {
      return std::unexpected(file_pem.error());
    }
    pem_storage = std::move(*file_pem);
    pem = pem_storage;
  }
  auto cert = PemToCert(pem);
  if (!cert) {
    return std::unexpected(cert.error());
  }
  unsigned char md[EVP_MAX_MD_SIZE]{};
  unsigned int md_len = 0;
  if (X509_digest(cert->get(), EVP_sha256(), md, &md_len) != 1 || md_len != 32) {
    return std::unexpected("X509_digest(SHA-256) failed: " + detail::LastOpenSslError());
  }
  CertFingerprint out;
  out.hex_lower.reserve(64);
  out.colon_upper.reserve(95);
  for (unsigned int i = 0; i < md_len; ++i) {
    out.hex_lower += std::format("{:02x}", md[i]);
    if (i > 0) {
      out.colon_upper.push_back(':');
    }
    out.colon_upper += std::format("{:02X}", md[i]);
  }
  return out;
}

LocalCa::LocalCa(std::filesystem::path state_dir) : state_dir_(std::move(state_dir)) {}

std::expected<LocalCaInfo, std::string> LocalCa::Ensure(std::span<const std::string> dns_names,
                                                        std::span<const std::string> ip_addresses) {
  std::vector<std::string> clean_dns;
  std::vector<ParsedIp> clean_ips;
  if (auto cleaned = CleanDnsAndIpLists(dns_names, ip_addresses, clean_dns, clean_ips); !cleaned) {
    return std::unexpected(cleaned.error());
  }

  if (auto dir_res = EnsureSecureDir(Dir()); !dir_res) {
    return std::unexpected(dir_res.error());
  }

  const std::filesystem::path cert_path = CertPath();
  const std::filesystem::path key_path = KeyPath();

  detail::EvpPkeyPtr ca_key;
  bool key_loaded = false;
  if (auto key_pem = ReadRegularFileNoFollow(key_path, /*require_private_mode=*/true); key_pem) {
    if (auto k = PemToPrivateKey(*key_pem); k) {
      ca_key = std::move(*k);
      ca_key_pem_ = std::move(*key_pem);
      key_loaded = true;
    }
  }

  if (key_loaded) {
    if (auto cert_pem = ReadRegularFileNoFollow(cert_path, /*require_private_mode=*/false);
        cert_pem) {
      if (auto cert = PemToCert(*cert_pem); cert) {
        const bool key_matches = X509_check_private_key(cert->get(), ca_key.get()) == 1;
        const auto not_after = detail::Asn1TimeToTimePoint(X509_get0_notAfter(cert->get()));
        const auto now = std::chrono::system_clock::now();
        const bool valid_time = X509_cmp_current_time(X509_get0_notBefore(cert->get())) < 0 &&
                                not_after.has_value() &&
                                (*not_after - now) > std::chrono::seconds(kCaRenewMarginSeconds);
        if (key_matches && valid_time && CaMatchesConstraints(cert->get(), clean_dns, clean_ips)) {
          ca_cert_pem_ = std::move(*cert_pem);
          LocalCaInfo info;
          info.ca_cert_path = cert_path;
          info.ca_key_path = key_path;
          info.reissued = false;
          info.permitted_dns = clean_dns;
          for (const ParsedIp& ip : clean_ips) {
            info.permitted_ips.push_back(ip.canonical);
          }
          return info;
        }
      }
    }
  }

  if (!key_loaded) {
    auto gen = GenerateEcP256Key();
    if (!gen) {
      return std::unexpected(gen.error());
    }
    ca_key = std::move(*gen);
    auto pem = PrivateKeyToPem(ca_key.get());
    if (!pem) {
      return std::unexpected(pem.error());
    }
    if (auto w = WriteFileAtomic(key_path, *pem, 0600); !w) {
      return std::unexpected(w.error());
    }
    ca_key_pem_ = std::move(*pem);
  }

  auto cert = BuildCaCert(ca_key.get(), clean_dns, clean_ips);
  if (!cert) {
    return std::unexpected(cert.error());
  }
  auto cert_pem = CertToPem(cert->get());
  if (!cert_pem) {
    return std::unexpected(cert_pem.error());
  }
  if (auto w = WriteFileAtomic(cert_path, *cert_pem, 0644); !w) {
    return std::unexpected(w.error());
  }
  ca_cert_pem_ = std::move(*cert_pem);

  LocalCaInfo info;
  info.ca_cert_path = cert_path;
  info.ca_key_path = key_path;
  info.reissued = true;
  info.permitted_dns = clean_dns;
  for (const ParsedIp& ip : clean_ips) {
    info.permitted_ips.push_back(ip.canonical);
  }
  return info;
}

std::expected<LeafCert, std::string> LocalCa::IssueLeaf(
    std::span<const std::string> dns_names, std::span<const std::string> ip_addresses) const {
  if (ca_cert_pem_.empty() || ca_key_pem_.empty()) {
    return std::unexpected("LocalCa::Ensure must be called before IssueLeaf");
  }
  auto ca_cert = PemToCert(ca_cert_pem_);
  if (!ca_cert) {
    return std::unexpected(ca_cert.error());
  }
  auto ca_key = PemToPrivateKey(ca_key_pem_);
  if (!ca_key) {
    return std::unexpected(ca_key.error());
  }
  auto leaf_key = GenerateEcP256Key();
  if (!leaf_key) {
    return std::unexpected(leaf_key.error());
  }

  detail::X509Ptr leaf(X509_new());
  if (!leaf) {
    return std::unexpected("X509_new(leaf) failed");
  }
  if (X509_set_version(leaf.get(), 2) != 1 || !SetRandomSerial(leaf.get())) {
    return std::unexpected("failed to set leaf version/serial");
  }
  X509_gmtime_adj(X509_getm_notBefore(leaf.get()), -300);
  X509_gmtime_adj(X509_getm_notAfter(leaf.get()), kLeafValiditySeconds);
  if (X509_set_pubkey(leaf.get(), leaf_key->get()) != 1) {
    return std::unexpected("X509_set_pubkey(leaf) failed");
  }

  std::vector<std::string> clean_dns;
  std::vector<ParsedIp> clean_ips;
  if (auto cleaned = CleanDnsAndIpLists(dns_names, ip_addresses, clean_dns, clean_ips); !cleaned) {
    return std::unexpected(cleaned.error());
  }

  std::string cn = "llmpalooza";
  if (!clean_dns.empty()) {
    cn = clean_dns.front();
  } else if (!clean_ips.empty()) {
    cn = clean_ips.front().canonical;
  }
  X509_NAME* subj = X509_get_subject_name(leaf.get());
  X509_NAME_add_entry_by_txt(subj, "CN", MBSTRING_ASC,
                             reinterpret_cast<const unsigned char*>(cn.c_str()),
                             static_cast<int>(cn.size()), -1, 0);
  if (X509_set_issuer_name(leaf.get(), X509_get_subject_name(ca_cert->get())) != 1) {
    return std::unexpected("X509_set_issuer_name(leaf) failed");
  }

  if (!AddV3Ext(leaf.get(), ca_cert->get(), NID_basic_constraints, "critical,CA:FALSE") ||
      !AddV3Ext(leaf.get(), ca_cert->get(), NID_key_usage, "critical,digitalSignature") ||
      !AddV3Ext(leaf.get(), ca_cert->get(), NID_ext_key_usage, "serverAuth") ||
      !AddV3Ext(leaf.get(), ca_cert->get(), NID_subject_key_identifier, "hash") ||
      !AddV3Ext(leaf.get(), ca_cert->get(), NID_authority_key_identifier, "keyid:always")) {
    return std::unexpected("failed to add leaf v3 extensions: " + detail::LastOpenSslError());
  }

  // Always list every DNS name and IP address in SAN (D-065, never CN-only).
  detail::GeneralNamesPtr sans(GENERAL_NAMES_new());
  if (!sans) {
    return std::unexpected("GENERAL_NAMES_new failed");
  }
  for (const std::string& norm : clean_dns) {
    detail::GeneralNamePtr gn(GENERAL_NAME_new());
    ASN1_IA5STRING* ia5 = ASN1_IA5STRING_new();
    if (!gn || ia5 == nullptr ||
        ASN1_STRING_set(ia5, norm.data(), static_cast<int>(norm.size())) != 1) {
      ASN1_IA5STRING_free(ia5);
      return std::unexpected("failed to encode DNS SAN");
    }
    gn->type = GEN_DNS;
    gn->d.dNSName = ia5;
    if (sk_GENERAL_NAME_push(sans.get(), gn.get()) == 0) {
      return std::unexpected("sk_GENERAL_NAME_push failed");
    }
    gn.release();
  }
  for (const ParsedIp& parsed : clean_ips) {
    detail::GeneralNamePtr gn(GENERAL_NAME_new());
    ASN1_OCTET_STRING* oct = ASN1_OCTET_STRING_new();
    const int len = parsed.ipv6 ? 16 : 4;
    if (!gn || oct == nullptr || ASN1_OCTET_STRING_set(oct, parsed.bytes.data(), len) != 1) {
      ASN1_OCTET_STRING_free(oct);
      return std::unexpected("failed to encode IP SAN");
    }
    gn->type = GEN_IPADD;
    gn->d.iPAddress = oct;
    if (sk_GENERAL_NAME_push(sans.get(), gn.get()) == 0) {
      return std::unexpected("sk_GENERAL_NAME_push failed");
    }
    gn.release();
  }
  if (sk_GENERAL_NAME_num(sans.get()) == 0) {
    return std::unexpected("leaf certificate requires at least one DNS name or IP address in SAN");
  }
  detail::X509ExtPtr san_ext(X509V3_EXT_i2d(NID_subject_alt_name, /*crit=*/0, sans.get()));
  if (!san_ext || X509_add_ext(leaf.get(), san_ext.get(), -1) != 1) {
    return std::unexpected("failed to attach SAN extension: " + detail::LastOpenSslError());
  }

  if (X509_sign(leaf.get(), ca_key->get(), EVP_sha256()) == 0) {
    return std::unexpected("X509_sign(leaf) failed: " + detail::LastOpenSslError());
  }

  auto cert_pem = CertToPem(leaf.get());
  if (!cert_pem) {
    return std::unexpected(cert_pem.error());
  }
  auto key_pem = PrivateKeyToPem(leaf_key->get());
  if (!key_pem) {
    return std::unexpected(key_pem.error());
  }

  detail::SslCtxPtr ctx(SSL_CTX_new(TLS_server_method()));
  if (!ctx || !detail::ConfigureHardenedServerCtx(ctx.get())) {
    return std::unexpected("SSL_CTX_new(leaf) failed: " + detail::LastOpenSslError());
  }
  if (SSL_CTX_use_certificate(ctx.get(), leaf.get()) != 1 ||
      SSL_CTX_use_PrivateKey(ctx.get(), leaf_key->get()) != 1 ||
      SSL_CTX_check_private_key(ctx.get()) != 1) {
    return std::unexpected("SSL_CTX_use(leaf) failed: " + detail::LastOpenSslError());
  }
  // Include CA cert in chain (SSL_CTX_add_extra_chain_cert takes ownership).
  X509* ca_dup = X509_dup(ca_cert->get());
  if (ca_dup == nullptr || SSL_CTX_add_extra_chain_cert(ctx.get(), ca_dup) != 1) {
    X509_free(ca_dup);
    return std::unexpected("SSL_CTX_add_extra_chain_cert failed");
  }

  LeafCert out;
  out.cert_pem = std::move(*cert_pem);
  out.key_pem = std::move(*key_pem);
  out.ca_pem = ca_cert_pem_;
  out.not_after = detail::Asn1TimeToTimePoint(X509_get0_notAfter(leaf.get()))
                      .value_or(std::chrono::system_clock::now());
  out.ssl_ctx = std::make_shared<SslCtxHolder>(ctx.release());
  return out;
}

std::expected<std::string, std::string> LocalCa::ReadCaCertPem(
    const std::filesystem::path& state_dir) {
  return ReadRegularFileNoFollow(state_dir / "tls" / "ca.crt", /*require_private_mode=*/false);
}

}  // namespace llmp::tls
