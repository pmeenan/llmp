// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Internal OpenSSL 3.5 RAII wrappers and shared helpers for src/tls/.
#ifndef LLMP_TLS_OPENSSL_UTIL_H_
#define LLMP_TLS_OPENSSL_UTIL_H_

#include <openssl/asn1.h>
#include <openssl/bio.h>
#include <openssl/bn.h>
#include <openssl/err.h>
#include <openssl/evp.h>
#include <openssl/pem.h>
#include <openssl/rand.h>
#include <openssl/ssl.h>
#include <openssl/x509.h>
#include <openssl/x509v3.h>

#include <chrono>
#include <cstdint>
#include <ctime>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace llmp::tls::detail {

struct BioDeleter {
  void operator()(BIO* p) const noexcept { BIO_free_all(p); }
};
struct EvpPkeyDeleter {
  void operator()(EVP_PKEY* p) const noexcept { EVP_PKEY_free(p); }
};
struct X509Deleter {
  void operator()(X509* p) const noexcept { X509_free(p); }
};
struct X509ExtDeleter {
  void operator()(X509_EXTENSION* p) const noexcept { X509_EXTENSION_free(p); }
};
struct BnDeleter {
  void operator()(BIGNUM* p) const noexcept { BN_free(p); }
};
struct Asn1IntegerDeleter {
  void operator()(ASN1_INTEGER* p) const noexcept { ASN1_INTEGER_free(p); }
};
struct NameConstraintsDeleter {
  void operator()(NAME_CONSTRAINTS* p) const noexcept { NAME_CONSTRAINTS_free(p); }
};
struct GeneralSubtreeDeleter {
  void operator()(GENERAL_SUBTREE* p) const noexcept { GENERAL_SUBTREE_free(p); }
};
struct GeneralNamesDeleter {
  void operator()(GENERAL_NAMES* p) const noexcept { GENERAL_NAMES_free(p); }
};
struct GeneralNameDeleter {
  void operator()(GENERAL_NAME* p) const noexcept { GENERAL_NAME_free(p); }
};
struct SslCtxDeleter {
  void operator()(SSL_CTX* p) const noexcept { SSL_CTX_free(p); }
};
struct SslDeleter {
  void operator()(SSL* p) const noexcept { SSL_free(p); }
};

using BioPtr = std::unique_ptr<BIO, BioDeleter>;
using EvpPkeyPtr = std::unique_ptr<EVP_PKEY, EvpPkeyDeleter>;
using X509Ptr = std::unique_ptr<X509, X509Deleter>;
using X509ExtPtr = std::unique_ptr<X509_EXTENSION, X509ExtDeleter>;
using BnPtr = std::unique_ptr<BIGNUM, BnDeleter>;
using Asn1IntegerPtr = std::unique_ptr<ASN1_INTEGER, Asn1IntegerDeleter>;
using NameConstraintsPtr = std::unique_ptr<NAME_CONSTRAINTS, NameConstraintsDeleter>;
using GeneralSubtreePtr = std::unique_ptr<GENERAL_SUBTREE, GeneralSubtreeDeleter>;
using GeneralNamesPtr = std::unique_ptr<GENERAL_NAMES, GeneralNamesDeleter>;
using GeneralNamePtr = std::unique_ptr<GENERAL_NAME, GeneralNameDeleter>;
using SslCtxPtr = std::unique_ptr<SSL_CTX, SslCtxDeleter>;
using SslPtr = std::unique_ptr<SSL, SslDeleter>;

// Drains the OpenSSL error queue into a human-readable string.
inline std::string LastOpenSslError() {
  std::string out;
  unsigned long code = 0;
  while ((code = ERR_get_error()) != 0) {
    char buf[256]{};
    ERR_error_string_n(code, buf, sizeof(buf));
    if (!out.empty()) {
      out += "; ";
    }
    out += buf;
  }
  return out.empty() ? "unknown OpenSSL error" : out;
}

// Converts an ASN1_TIME to std::chrono::system_clock::time_point.
inline std::optional<std::chrono::system_clock::time_point> Asn1TimeToTimePoint(
    const ASN1_TIME* t) {
  if (t == nullptr) {
    return std::nullopt;
  }
  std::tm tm_val{};
  if (ASN1_TIME_to_tm(t, &tm_val) != 1) {
    return std::nullopt;
  }
  const std::time_t epoch = ::timegm(&tm_val);
  if (epoch == static_cast<std::time_t>(-1)) {
    return std::nullopt;
  }
  return std::chrono::system_clock::from_time_t(epoch);
}

// Normalizes a DNS name to lowercase without trailing dot.
inline std::string NormalizeName(std::string_view name) {
  std::string out;
  out.reserve(name.size());
  for (const char c : name) {
    out.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c);
  }
  if (!out.empty() && out.back() == '.') {
    out.pop_back();
  }
  return out;
}

// Configures an SSL_CTX with hardened TLS 1.2+ server defaults.
inline bool ConfigureHardenedServerCtx(SSL_CTX* ctx) {
  if (ctx == nullptr) {
    return false;
  }
  if (SSL_CTX_set_min_proto_version(ctx, TLS1_2_VERSION) != 1) {
    return false;
  }
  SSL_CTX_set_options(ctx, SSL_OP_NO_COMPRESSION | SSL_OP_CIPHER_SERVER_PREFERENCE |
                               SSL_OP_SINGLE_ECDH_USE | SSL_OP_NO_RENEGOTIATION);
  // Modern AEAD ciphers for TLS 1.2; TLS 1.3 defaults are already AEAD-only.
  if (SSL_CTX_set_cipher_list(ctx,
                              "ECDHE-ECDSA-AES256-GCM-SHA384:ECDHE-RSA-AES256-GCM-SHA384:"
                              "ECDHE-ECDSA-CHACHA20-POLY1305:ECDHE-RSA-CHACHA20-POLY1305:"
                              "ECDHE-ECDSA-AES128-GCM-SHA256:ECDHE-RSA-AES128-GCM-SHA256") != 1) {
    return false;
  }
  return true;
}

}  // namespace llmp::tls::detail

#endif  // LLMP_TLS_OPENSSL_UTIL_H_
