// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <arpa/inet.h>
#include <fcntl.h>
#include <gtest/gtest.h>
#include <netinet/in.h>
#include <openssl/bio.h>
#include <openssl/bn.h>
#include <openssl/evp.h>
#include <openssl/pem.h>
#include <openssl/ssl.h>
#include <openssl/x509.h>
#include <openssl/x509v3.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "cli/cli.h"
#include "config/node_config.h"
#include "platform/diagnostics_probe.h"
#include "platform/interfaces.h"
#include "providers/device_probe.h"
#include "runtime/api_server.h"
#include "tls/context.h"
#include "tls/local_ca.h"
#include "tls/store.h"

namespace llmp::tls {
namespace {

namespace fs = std::filesystem;

class TempDir {
 public:
  explicit TempDir(std::string_view tag) {
    const char* scratch = std::getenv("LLMP_TEST_SCRATCH");
    fs::path base =
        (scratch != nullptr && scratch[0] != '\0') ? fs::path(scratch) : fs::temp_directory_path();
    std::error_code ec;
    fs::create_directories(base, ec);
    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    path_ = base / std::format("tls_test_{}_{}_{}", tag, ::getpid(), now);
    fs::create_directories(path_, ec);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path_, ec);
  }
  const fs::path& path() const { return path_; }

 private:
  fs::path path_;
};

void WriteFile(const fs::path& p, std::string_view data, mode_t mode) {
  std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
  ofs.write(data.data(), static_cast<std::streamsize>(data.size()));
  ofs.close();
  ASSERT_EQ(::chmod(p.c_str(), mode), 0);
}

std::string ReadFile(const fs::path& p) {
  std::ifstream ifs(p, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

struct GeneratedCert {
  std::string cert_pem;
  std::string key_pem;
  std::string combined_pem;
};

GeneratedCert MakeSelfSigned(std::string_view cn, std::string_view san_dns, long not_before_offset,
                             long not_after_offset) {
  EVP_PKEY* key = EVP_EC_gen("P-256");
  EXPECT_NE(key, nullptr);
  X509* cert = X509_new();
  EXPECT_NE(cert, nullptr);
  X509_set_version(cert, 2);
  ASN1_INTEGER_set(X509_get_serialNumber(cert), 1);
  X509_gmtime_adj(X509_getm_notBefore(cert), not_before_offset);
  X509_gmtime_adj(X509_getm_notAfter(cert), not_after_offset);
  X509_set_pubkey(cert, key);

  X509_NAME* name = X509_get_subject_name(cert);
  X509_NAME_add_entry_by_txt(name, "CN", MBSTRING_ASC,
                             reinterpret_cast<const unsigned char*>(cn.data()),
                             static_cast<int>(cn.size()), -1, 0);
  X509_set_issuer_name(cert, name);

  if (!san_dns.empty()) {
    X509V3_CTX ctx{};
    X509V3_set_ctx_nodb(&ctx);
    X509V3_set_ctx(&ctx, cert, cert, nullptr, nullptr, 0);
    const std::string val = "DNS:" + std::string(san_dns);
    X509_EXTENSION* ext = X509V3_EXT_conf_nid(nullptr, &ctx, NID_subject_alt_name, val.c_str());
    EXPECT_NE(ext, nullptr);
    if (ext != nullptr) {
      X509_add_ext(cert, ext, -1);
      X509_EXTENSION_free(ext);
    }
  }
  EXPECT_GT(X509_sign(cert, key, EVP_sha256()), 0);

  BIO* cbio = BIO_new(BIO_s_mem());
  PEM_write_bio_X509(cbio, cert);
  BUF_MEM* cmem = nullptr;
  BIO_get_mem_ptr(cbio, &cmem);
  std::string cert_pem(cmem->data, cmem->length);
  BIO_free(cbio);

  BIO* kbio = BIO_new(BIO_s_mem());
  PEM_write_bio_PrivateKey(kbio, key, nullptr, nullptr, 0, nullptr, nullptr);
  BUF_MEM* kmem = nullptr;
  BIO_get_mem_ptr(kbio, &kmem);
  std::string key_pem(kmem->data, kmem->length);
  BIO_free(kbio);

  X509_free(cert);
  EVP_PKEY_free(key);
  return {.cert_pem = cert_pem, .key_pem = key_pem, .combined_pem = key_pem + cert_pem};
}

X509* ParsePemX509(std::string_view pem) {
  BIO* bio = BIO_new_mem_buf(pem.data(), static_cast<int>(pem.size()));
  if (bio == nullptr) return nullptr;
  X509* cert = PEM_read_bio_X509(bio, nullptr, nullptr, nullptr);
  BIO_free(bio);
  return cert;
}

std::string GetCommonName(X509* cert) {
  char buf[256]{};
  X509_NAME_get_text_by_NID(X509_get_subject_name(cert), NID_commonName, buf, sizeof(buf));
  return std::string(buf);
}

// Performs a TLS client handshake over a socketpair with a non-blocking server
// tls::Session and returns the server certificate's CN (or empty on failure).
struct ClientHandshakeResult {
  bool ok = false;
  std::string server_cn;
  std::string response;
};

ClientHandshakeResult RunLoopbackHandshake(const ServerContext& server_ctx, std::string_view sni,
                                           std::string_view http_request = {}) {
  (void)std::signal(SIGPIPE, SIG_IGN);
  int fds[2]{-1, -1};
  if (::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) {
    return {};
  }
  const int flags0 = ::fcntl(fds[0], F_GETFL, 0);
  ::fcntl(fds[0], F_SETFL, flags0 | O_NONBLOCK);

  auto sess = server_ctx.CreateSession(fds[0]);
  if (!sess) {
    ::close(fds[0]);
    ::close(fds[1]);
    return {};
  }

  std::jthread server_thread([&, server_fd = fds[0]] {
    while (!(*sess)->HandshakeDone()) {
      auto r = (*sess)->Handshake();
      if (r.status == IoStatus::kOk) break;
      if (r.status == IoStatus::kWantRead || r.status == IoStatus::kWantWrite) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        continue;
      }
      sess->reset();
      ::close(server_fd);
      return;
    }
    if (!http_request.empty()) {
      std::string got;
      char buf[512]{};
      while (got.find("\r\n\r\n") == std::string::npos) {
        auto r = (*sess)->Read(buf);
        if (r.status == IoStatus::kOk) {
          got.append(buf, r.bytes);
        } else if (r.status == IoStatus::kWantRead || r.status == IoStatus::kWantWrite) {
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        } else {
          break;
        }
      }
      const std::string reply =
          "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok";
      std::size_t off = 0;
      while (off < reply.size()) {
        auto w = (*sess)->Write(std::string_view(reply).substr(off));
        if (w.status == IoStatus::kOk) {
          off += w.bytes;
        } else if (w.status == IoStatus::kWantRead || w.status == IoStatus::kWantWrite) {
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        } else {
          break;
        }
      }
    }
    (*sess)->Shutdown();
    sess->reset();
    ::close(server_fd);
  });

  ClientHandshakeResult res;
  SSL_CTX* cctx = SSL_CTX_new(TLS_client_method());
  SSL* ssl = SSL_new(cctx);
  SSL_set_fd(ssl, fds[1]);
  if (!sni.empty()) {
    SSL_set_tlsext_host_name(ssl, std::string(sni).c_str());
  }
  if (SSL_connect(ssl) == 1) {
    res.ok = true;
    X509* peer = SSL_get1_peer_certificate(ssl);
    if (peer != nullptr) {
      res.server_cn = GetCommonName(peer);
      X509_free(peer);
    }
    if (!http_request.empty()) {
      SSL_write(ssl, http_request.data(), static_cast<int>(http_request.size()));
      char buf[512]{};
      int n = 0;
      while ((n = SSL_read(ssl, buf, sizeof(buf))) > 0) {
        res.response.append(buf, static_cast<std::size_t>(n));
      }
    }
    SSL_shutdown(ssl);
  }
  SSL_free(ssl);
  SSL_CTX_free(cctx);
  ::close(fds[1]);
  server_thread.join();
  return res;
}

TEST(TlsConfigTest, ParsesValidSchemaAndRejectsDuplicateNames) {
  const std::string good_toml = R"(
schema_version = 2

[tls]
local_ca = false
expiry_warning_days = 21

[[tls.certificate]]
names = ["Alpha.Example.Test", "192.168.1.10"]
pem = "/etc/llmp/tls/alpha.pem"

[[tls.certificate]]
names = ["beta.example.test"]
cert = "/etc/llmp/tls/beta.crt"
key = "/etc/llmp/tls/beta.key"
)";
  const std::vector<config::SourceText> good_src = {{.name = "llmp.toml", .text = good_toml}};
  auto cfg = config::ParseNodeConfig(good_src, "/var/lib/llmp/enrollment");
  ASSERT_TRUE(cfg.has_value());
  EXPECT_FALSE(cfg->tls.local_ca);
  EXPECT_EQ(cfg->tls.expiry_warning_days, 21U);
  ASSERT_EQ(cfg->tls.certificates.size(), 2U);
  EXPECT_EQ(cfg->tls.certificates[0].names[0], "alpha.example.test");
  EXPECT_EQ(cfg->tls.certificates[0].names[1], "192.168.1.10");
  ASSERT_TRUE(cfg->tls.certificates[0].pem.has_value());
  EXPECT_EQ(*cfg->tls.certificates[0].pem, "/etc/llmp/tls/alpha.pem");
  ASSERT_TRUE(cfg->tls.certificates[1].cert.has_value());
  ASSERT_TRUE(cfg->tls.certificates[1].key.has_value());

  // Duplicate DNS name across entries (case-insensitive) must be rejected.
  const std::string dup_toml = R"(
schema_version = 2

[[tls.certificate]]
names = ["dup.example.test"]
pem = "/etc/llmp/tls/one.pem"

[[tls.certificate]]
names = ["DUP.example.test."]
pem = "/etc/llmp/tls/two.pem"
)";
  const std::vector<config::SourceText> dup_src = {{.name = "llmp.toml", .text = dup_toml}};
  auto dup_cfg = config::ParseNodeConfig(dup_src, "/var/lib/llmp/enrollment");
  ASSERT_FALSE(dup_cfg.has_value());

  // Both pem and cert/key set must be rejected.
  const std::string both_toml = R"(
schema_version = 2

[[tls.certificate]]
names = ["both.example.test"]
pem = "/etc/llmp/tls/a.pem"
cert = "/etc/llmp/tls/a.crt"
key = "/etc/llmp/tls/a.key"
)";
  const std::vector<config::SourceText> both_src = {{.name = "llmp.toml", .text = both_toml}};
  EXPECT_FALSE(config::ParseNodeConfig(both_src, "/var/lib/llmp/enrollment").has_value());
}

TEST(LocalCaTest, CriticalNameConstraintsDnsOnlyIpOnlyMixedAndReissue) {
  // 1. DNS-only: must have critical Name Constraints with permitted DNS and
  //    explicit excluded IPv4 0.0.0.0/0 and IPv6 ::/0.
  {
    TempDir tmp("ca_dns");
    LocalCa ca(tmp.path());
    const std::vector<std::string> dns = {"spark.example.test"};
    const std::vector<std::string> ips = {};
    auto info = ca.Ensure(dns, ips);
    ASSERT_TRUE(info.has_value()) << info.error();
    EXPECT_TRUE(info->reissued);

    struct stat dst{};
    ASSERT_EQ(::stat(ca.Dir().c_str(), &dst), 0);
    EXPECT_EQ(dst.st_mode & 0777, 0700U);
    struct stat kst{};
    ASSERT_EQ(::stat(ca.KeyPath().c_str(), &kst), 0);
    EXPECT_EQ(kst.st_mode & 0777, 0600U);

    auto pem = LocalCa::ReadCaCertPem(tmp.path());
    ASSERT_TRUE(pem.has_value());
    X509* cert = ParsePemX509(*pem);
    ASSERT_NE(cert, nullptr);

    int crit = 0;
    auto* nc = static_cast<NAME_CONSTRAINTS*>(
        X509_get_ext_d2i(cert, NID_name_constraints, &crit, nullptr));
    ASSERT_NE(nc, nullptr);
    EXPECT_EQ(crit, 1);  // RFC 5280 critical!
    ASSERT_NE(nc->permittedSubtrees, nullptr);
    EXPECT_EQ(sk_GENERAL_SUBTREE_num(nc->permittedSubtrees), 1);
    ASSERT_NE(nc->excludedSubtrees, nullptr);
    EXPECT_EQ(sk_GENERAL_SUBTREE_num(nc->excludedSubtrees), 2);  // IPv4 0/0 + IPv6 ::/0
    bool saw_v4_excl = false;
    bool saw_v6_excl = false;
    for (int i = 0; i < sk_GENERAL_SUBTREE_num(nc->excludedSubtrees); ++i) {
      const GENERAL_SUBTREE* sub = sk_GENERAL_SUBTREE_value(nc->excludedSubtrees, i);
      ASSERT_EQ(sub->base->type, GEN_IPADD);
      const int len = ASN1_STRING_length(sub->base->d.iPAddress);
      if (len == 8) saw_v4_excl = true;
      if (len == 32) saw_v6_excl = true;
    }
    EXPECT_TRUE(saw_v4_excl);
    EXPECT_TRUE(saw_v6_excl);
    NAME_CONSTRAINTS_free(nc);
    X509_free(cert);

    // Calling Ensure again with identical set must NOT reissue.
    auto info2 = ca.Ensure(dns, ips);
    ASSERT_TRUE(info2.has_value());
    EXPECT_FALSE(info2->reissued);

    // Adding a second DNS name MUST reissue the CA certificate.
    const std::vector<std::string> dns2 = {"spark.example.test", "spark2.example.test"};
    auto info3 = ca.Ensure(dns2, ips);
    ASSERT_TRUE(info3.has_value());
    EXPECT_TRUE(info3->reissued);
  }

  // 2. IP-only: must have critical Name Constraints with permitted IPs and
  //    explicit excluded zero-length DNS name ("").
  {
    TempDir tmp("ca_ip");
    LocalCa ca(tmp.path());
    const std::vector<std::string> dns = {};
    const std::vector<std::string> ips = {"100.64.0.42", "fd7a:115c:a1e0::42"};
    auto info = ca.Ensure(dns, ips);
    ASSERT_TRUE(info.has_value()) << info.error();
    auto pem = LocalCa::ReadCaCertPem(tmp.path());
    ASSERT_TRUE(pem.has_value());
    X509* cert = ParsePemX509(*pem);
    ASSERT_NE(cert, nullptr);

    int crit = 0;
    auto* nc = static_cast<NAME_CONSTRAINTS*>(
        X509_get_ext_d2i(cert, NID_name_constraints, &crit, nullptr));
    ASSERT_NE(nc, nullptr);
    EXPECT_EQ(crit, 1);
    ASSERT_NE(nc->permittedSubtrees, nullptr);
    EXPECT_EQ(sk_GENERAL_SUBTREE_num(nc->permittedSubtrees), 2);
    ASSERT_NE(nc->excludedSubtrees, nullptr);
    ASSERT_EQ(sk_GENERAL_SUBTREE_num(nc->excludedSubtrees), 1);
    const GENERAL_SUBTREE* excl = sk_GENERAL_SUBTREE_value(nc->excludedSubtrees, 0);
    EXPECT_EQ(excl->base->type, GEN_DNS);
    EXPECT_EQ(ASN1_STRING_length(excl->base->d.dNSName), 0);
    NAME_CONSTRAINTS_free(nc);
    X509_free(cert);
  }

  // 3. Mixed DNS + IP: leaf must include all names & IPs in SAN and verify
  //    against the name-constrained CA.
  {
    TempDir tmp("ca_mixed");
    LocalCa ca(tmp.path());
    const std::vector<std::string> dns = {"spark.ts.net", "spark.local"};
    const std::vector<std::string> ips = {"100.64.0.9"};
    ASSERT_TRUE(ca.Ensure(dns, ips).has_value());
    auto leaf = ca.IssueLeaf(dns, ips);
    ASSERT_TRUE(leaf.has_value()) << leaf.error();

    X509* leaf_x509 = ParsePemX509(leaf->cert_pem);
    X509* ca_x509 = ParsePemX509(leaf->ca_pem);
    ASSERT_NE(leaf_x509, nullptr);
    ASSERT_NE(ca_x509, nullptr);

    auto* sans = static_cast<GENERAL_NAMES*>(
        X509_get_ext_d2i(leaf_x509, NID_subject_alt_name, nullptr, nullptr));
    ASSERT_NE(sans, nullptr);
    EXPECT_EQ(sk_GENERAL_NAME_num(sans), 3);  // 2 DNS + 1 IP
    GENERAL_NAMES_free(sans);

    X509_STORE* store = X509_STORE_new();
    X509_STORE_add_cert(store, ca_x509);
    X509_STORE_CTX* vctx = X509_STORE_CTX_new();
    X509_STORE_CTX_init(vctx, store, leaf_x509, nullptr);
    EXPECT_EQ(X509_verify_cert(vctx), 1)
        << X509_verify_cert_error_string(X509_STORE_CTX_get_error(vctx));
    X509_STORE_CTX_free(vctx);
    X509_STORE_free(store);
    X509_free(leaf_x509);
    X509_free(ca_x509);
  }
}

TEST(TlsStoreTest, ValidationSymlinkRejectionKeyMismatchAndHotReload) {
  TempDir tmp("store");
  const GeneratedCert pair_a =
      MakeSelfSigned("alpha.example.test", "alpha.example.test", -300, 86400L * 60);
  const GeneratedCert pair_b =
      MakeSelfSigned("beta.example.test", "beta.example.test", -300, 86400L * 60);
  const GeneratedCert expired = MakeSelfSigned("old.example.test", "old.example.test", -7200, -60);
  const GeneratedCert soon =
      MakeSelfSigned("soon.example.test", "soon.example.test", -300, 86400L * 3);

  // Symlink rejection.
  const fs::path real_pem = tmp.path() / "real.pem";
  const fs::path link_pem = tmp.path() / "link.pem";
  WriteFile(real_pem, pair_a.combined_pem, 0640);
  fs::create_symlink(real_pem, link_pem);
  {
    config::TlsCertificateConfig cfg{.names = {"alpha.example.test"},
                                     .pem = link_pem,
                                     .cert = std::nullopt,
                                     .key = std::nullopt};
    auto r = LoadCertificatePair(cfg);
    EXPECT_FALSE(r.has_value());
  }

  // World-readable key rejected (0644).
  const fs::path world_pem = tmp.path() / "world.pem";
  WriteFile(world_pem, pair_a.combined_pem, 0644);
  {
    config::TlsCertificateConfig cfg{.names = {"alpha.example.test"},
                                     .pem = world_pem,
                                     .cert = std::nullopt,
                                     .key = std::nullopt};
    auto r = LoadCertificatePair(cfg);
    EXPECT_FALSE(r.has_value());
  }

  // Key-mismatch rejected.
  const fs::path cert_a = tmp.path() / "a.crt";
  const fs::path key_b = tmp.path() / "b.key";
  WriteFile(cert_a, pair_a.cert_pem, 0644);
  WriteFile(key_b, pair_b.key_pem, 0600);
  {
    config::TlsCertificateConfig cfg{
        .names = {"alpha.example.test"}, .pem = std::nullopt, .cert = cert_a, .key = key_b};
    auto r = LoadCertificatePair(cfg);
    EXPECT_FALSE(r.has_value());
  }

  // Expired certificate rejected.
  const fs::path exp_pem = tmp.path() / "expired.pem";
  WriteFile(exp_pem, expired.combined_pem, 0640);
  {
    config::TlsCertificateConfig cfg{
        .names = {"old.example.test"}, .pem = exp_pem, .cert = std::nullopt, .key = std::nullopt};
    auto r = LoadCertificatePair(cfg);
    EXPECT_FALSE(r.has_value());
  }

  // Hot-reload via atomic rename + retention of old valid cert on corrupted reload.
  const fs::path live_pem = tmp.path() / "live.pem";
  WriteFile(live_pem, soon.combined_pem, 0640);
  config::TlsConfig tls_cfg;
  tls_cfg.local_ca = false;
  tls_cfg.expiry_warning_days = 14;
  tls_cfg.certificates.push_back(
      {.names = {"live.example.test"}, .pem = live_pem, .cert = std::nullopt, .key = std::nullopt});

  std::vector<std::string> logs;
  CertificateStore store(tls_cfg, [&](LogSeverity, std::string_view m) { logs.emplace_back(m); });
  auto r1 = store.LoadAll();
  EXPECT_EQ(r1.reloaded, 1U);
  EXPECT_EQ(r1.expiry_warnings, 1U);  // 3 days < 14 days
  auto ctx1 = store.FindValid("live.example.test");
  ASSERT_NE(ctx1, nullptr);

  // Atomic rename to a fresh valid cert -> reloads and swaps SSL_CTX.
  const fs::path staging = tmp.path() / "live.pem.new";
  WriteFile(staging, pair_b.combined_pem, 0640);
  ASSERT_EQ(::rename(staging.c_str(), live_pem.c_str()), 0);
  auto r2 = store.ReloadIfChanged();
  EXPECT_EQ(r2.reloaded, 1U);
  EXPECT_EQ(r2.failed, 0U);
  auto ctx2 = store.FindValid("live.example.test");
  ASSERT_NE(ctx2, nullptr);
  EXPECT_NE(ctx2.get(), ctx1.get());

  // Atomic rename to corrupted PEM -> reload fails, old valid ctx2 retained!
  WriteFile(staging, "NOT A VALID PEM", 0640);
  ASSERT_EQ(::rename(staging.c_str(), live_pem.c_str()), 0);
  auto r3 = store.ReloadIfChanged();
  EXPECT_EQ(r3.reloaded, 0U);
  EXPECT_EQ(r3.failed, 1U);
  auto ctx3 = store.FindValid("live.example.test");
  ASSERT_EQ(ctx3.get(), ctx2.get());
}

TEST(TlsContextTest, SniSelectionAndNonBlockingHttpOverTls) {
  TempDir tmp("sni");
  const GeneratedCert pair_a =
      MakeSelfSigned("alpha.example.test", "alpha.example.test", -300, 86400L * 60);
  const GeneratedCert pair_b =
      MakeSelfSigned("beta.example.test", "beta.example.test", -300, 86400L * 60);
  const fs::path a_pem = tmp.path() / "alpha.pem";
  const fs::path b_pem = tmp.path() / "beta.pem";
  WriteFile(a_pem, pair_a.combined_pem, 0640);
  WriteFile(b_pem, pair_b.combined_pem, 0640);

  config::TlsConfig tls_cfg;
  tls_cfg.local_ca = false;
  tls_cfg.certificates.push_back(
      {.names = {"alpha.example.test"}, .pem = a_pem, .cert = std::nullopt, .key = std::nullopt});
  tls_cfg.certificates.push_back(
      {.names = {"beta.example.test"}, .pem = b_pem, .cert = std::nullopt, .key = std::nullopt});

  auto ctx = ServerContext::Create(tls_cfg, tmp.path() / "state", {}, {});
  ASSERT_TRUE(ctx.has_value()) << ctx.error();
  EXPECT_FALSE((*ctx)->HasLocalCa());

  // SNI alpha -> alpha cert + full non-blocking HTTP request/response over TLS.
  auto res_a = RunLoopbackHandshake(
      **ctx, "alpha.example.test",
      "GET /v1/models HTTP/1.1\r\nHost: alpha.example.test\r\nConnection: close\r\n\r\n");
  EXPECT_TRUE(res_a.ok);
  EXPECT_EQ(res_a.server_cn, "alpha.example.test");
  EXPECT_NE(res_a.response.find("200 OK"), std::string::npos);

  // SNI beta -> beta cert.
  auto res_b = RunLoopbackHandshake(**ctx, "beta.example.test");
  EXPECT_TRUE(res_b.ok);
  EXPECT_EQ(res_b.server_cn, "beta.example.test");

  // Unknown SNI with local_ca = false -> TLS handshake fails cleanly.
  auto res_unknown = RunLoopbackHandshake(**ctx, "unknown.example.test");
  EXPECT_FALSE(res_unknown.ok);
}

TEST(TlsContextTest, LazyLocalCaTakeoverWhenAssignedCertLapses) {
  TempDir tmp("late_lapse");
  // Short-lived valid cert (expires in 2 seconds): valid at startup so local
  // CA stays uncreated, then lapses at runtime so local CA must lazily take over.
  const GeneratedCert short_lived =
      MakeSelfSigned("lapsing.example.test", "lapsing.example.test", -300, 2);
  const fs::path pem_path = tmp.path() / "lapsing.pem";
  WriteFile(pem_path, short_lived.combined_pem, 0640);

  config::TlsConfig tls_cfg;
  tls_cfg.local_ca = true;
  tls_cfg.certificates.push_back({.names = {"lapsing.example.test"},
                                  .pem = pem_path,
                                  .cert = std::nullopt,
                                  .key = std::nullopt});

  const std::vector<std::string> dns = {"lapsing.example.test"};
  auto ctx = ServerContext::Create(tls_cfg, tmp.path() / "state", dns, {});
  ASSERT_TRUE(ctx.has_value()) << ctx.error();
  // Local CA must NOT be created eagerly when all assigned certs are valid.
  EXPECT_FALSE((*ctx)->HasLocalCa());

  auto res_before = RunLoopbackHandshake(**ctx, "lapsing.example.test");
  EXPECT_TRUE(res_before.ok);
  EXPECT_FALSE((*ctx)->HasLocalCa());

  // Wait for the assigned cert to lapse.
  std::this_thread::sleep_for(std::chrono::seconds(3));

  auto res_after = RunLoopbackHandshake(**ctx, "lapsing.example.test");
  EXPECT_TRUE(res_after.ok);
  EXPECT_TRUE((*ctx)->HasLocalCa());
  EXPECT_FALSE((*ctx)->LocalCaPem().empty());
}

TEST(TlsCliTest, ExportCaWritesLocalCaPem) {
  TempDir tmp("cli_export");
  const fs::path state_dir = tmp.path() / "state";
  LocalCa ca(state_dir);
  const std::vector<std::string> dns = {"node.example.test"};
  ASSERT_TRUE(ca.Ensure(dns, {}).has_value());

  const fs::path cfg_path = tmp.path() / "llmp.toml";
  WriteFile(cfg_path,
            std::format("schema_version = 2\n[storage]\ndata_dir = \"{}\"\nstate = \"{}\"\n",
                        tmp.path().string(), state_dir.string()),
            0644);
  const fs::path out_pem = tmp.path() / "exported-ca.pem";

  const std::string cfg_s = cfg_path.string();
  const std::string out_s = out_pem.string();
  const std::vector<std::string_view> args = {"tls", "export-ca", "--config",
                                              cfg_s, "--out",     out_s};
  std::FILE* devnull = std::fopen("/dev/null", "wb");
  ASSERT_NE(devnull, nullptr);
  const int rc = cli::Run(args, devnull, devnull);
  std::fclose(devnull);
  EXPECT_EQ(rc, cli::kExitOk);
  EXPECT_EQ(ReadFile(out_pem), ReadFile(ca.CertPath()));
}

int RunHook(const std::string& lineage_env, const fs::path& live_dir, const fs::path& out_dir) {
  const pid_t pid = ::fork();
  if (pid == 0) {
    ::setenv("RENEWED_LINEAGE", lineage_env.c_str(), 1);
    const int devnull = ::open("/dev/null", O_WRONLY);
    if (devnull >= 0) {
      ::dup2(devnull, STDOUT_FILENO);
      ::dup2(devnull, STDERR_FILENO);
      ::close(devnull);
    }
    const std::string hook = LLMP_TEST_CERTBOT_HOOK;
    const std::string live = live_dir.string();
    const std::string out = out_dir.string();
    ::execl("/bin/bash", "bash", hook.c_str(), "--live-dir", live.c_str(), "--out-dir", out.c_str(),
            "--no-chown", static_cast<char*>(nullptr));
    ::_exit(127);
  }
  int status = 0;
  ::waitpid(pid, &status, 0);
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

TEST(CertbotDeployHookTest, RejectsTraversalAndWritesAtomic0640CombinedPem) {
  TempDir tmp("certbot_hook");
  const fs::path live_dir = tmp.path() / "live";
  const fs::path archive_dir = tmp.path() / "archive" / "spark.example.test";
  const fs::path out_dir = tmp.path() / "tls";
  fs::create_directories(live_dir / "spark.example.test");
  fs::create_directories(archive_dir);
  fs::create_directories(out_dir);

  const GeneratedCert cert =
      MakeSelfSigned("spark.example.test", "spark.example.test", -300, 86400L * 60);
  WriteFile(archive_dir / "privkey1.pem", cert.key_pem, 0600);
  WriteFile(archive_dir / "fullchain1.pem", cert.cert_pem, 0644);
  // Mimic certbot's live/ symlinks into archive/.
  fs::create_symlink(archive_dir / "privkey1.pem", live_dir / "spark.example.test" / "privkey.pem");
  fs::create_symlink(archive_dir / "fullchain1.pem",
                     live_dir / "spark.example.test" / "fullchain.pem");

  // Path traversal & invalid lineage attempts MUST fail.
  EXPECT_NE(RunHook((live_dir / "..").string(), live_dir, out_dir), 0);
  EXPECT_NE(RunHook((live_dir / "../etc").string(), live_dir, out_dir), 0);
  EXPECT_NE(RunHook((live_dir / "a/b").string(), live_dir, out_dir), 0);
  EXPECT_NE(RunHook((live_dir / ".hidden").string(), live_dir, out_dir), 0);
  EXPECT_NE(RunHook("/etc/other/lineage", live_dir, out_dir), 0);

  // Symlinked lineage directory escaping live_dir MUST fail.
  fs::create_symlink(archive_dir, live_dir / "escape");
  EXPECT_NE(RunHook((live_dir / "escape").string(), live_dir, out_dir), 0);

  // Valid lineage succeeds and writes 0640 combined PEM atomically.
  EXPECT_EQ(RunHook((live_dir / "spark.example.test").string(), live_dir, out_dir), 0);
  const fs::path target = out_dir / "certbot-spark.example.test.pem";
  ASSERT_TRUE(fs::exists(target));
  EXPECT_FALSE(fs::is_symlink(target));
  struct stat st{};
  ASSERT_EQ(::lstat(target.c_str(), &st), 0);
  EXPECT_EQ(st.st_mode & 0777, 0640U);
  EXPECT_EQ(ReadFile(target), cert.key_pem + cert.cert_pem);

  // Privkey without trailing newline must still produce a parseable combined PEM.
  std::string key_no_nl = cert.key_pem;
  while (!key_no_nl.empty() && (key_no_nl.back() == '\n' || key_no_nl.back() == '\r')) {
    key_no_nl.pop_back();
  }
  WriteFile(archive_dir / "privkey1.pem", key_no_nl, 0600);
  EXPECT_EQ(RunHook((live_dir / "spark.example.test").string(), live_dir, out_dir), 0);
  config::TlsCertificateConfig loaded_cfg{
      .names = {"spark.example.test"}, .pem = target, .cert = std::nullopt, .key = std::nullopt};
  auto parsed = LoadCertificatePair(loaded_cfg);
  EXPECT_TRUE(parsed.has_value()) << parsed.error();
}

TEST(LocalCaTest, CertSha256FingerprintMatchesOpenSslAndSupportsPemOrPath) {
  TempDir tmp("ca_fp");
  LocalCa ca(tmp.path());
  const std::vector<std::string> dns = {"spark", "spark.meenan.us"};
  const std::vector<std::string> ips = {"192.168.1.50"};
  auto info = ca.Ensure(dns, ips);
  ASSERT_TRUE(info.has_value()) << info.error();

  auto fp_path = CertSha256FingerprintHex(info->ca_cert_path.string());
  ASSERT_TRUE(fp_path.has_value()) << fp_path.error();
  auto fp_pem = CertSha256FingerprintHex(ca.CaCertPem());
  ASSERT_TRUE(fp_pem.has_value()) << fp_pem.error();

  EXPECT_EQ(fp_path->hex_lower, fp_pem->hex_lower);
  EXPECT_EQ(fp_path->colon_upper, fp_pem->colon_upper);
  EXPECT_EQ(fp_path->hex_lower.size(), 64U);
  EXPECT_EQ(fp_path->colon_upper.size(), 95U);

  X509* x = ParsePemX509(ca.CaCertPem());
  ASSERT_NE(x, nullptr);
  unsigned char md[EVP_MAX_MD_SIZE]{};
  unsigned int md_len = 0;
  ASSERT_EQ(X509_digest(x, EVP_sha256(), md, &md_len), 1);
  ASSERT_EQ(md_len, 32U);
  X509_free(x);
  std::string expect_lower;
  std::string expect_upper;
  for (unsigned int i = 0; i < md_len; ++i) {
    expect_lower += std::format("{:02x}", md[i]);
    if (i > 0) expect_upper.push_back(':');
    expect_upper += std::format("{:02X}", md[i]);
  }
  EXPECT_EQ(fp_path->hex_lower, expect_lower);
  EXPECT_EQ(fp_path->colon_upper, expect_upper);

  EXPECT_FALSE(CertSha256FingerprintHex("").has_value());
  EXPECT_FALSE(CertSha256FingerprintHex((tmp.path() / "missing.crt").string()).has_value());
  EXPECT_FALSE(CertSha256FingerprintHex("-----BEGIN CERTIFICATE-----\nbad\n").has_value());
}

TEST(LocalCaTest, MultiSanSearchDomainAndDeduplicatedNameConstraints) {
  TempDir tmp("ca_multi_san");
  LocalCa ca(tmp.path());
  const std::vector<std::string> dns = {
      "spark",
      "SPARK.",
      "  spark.meenan.us.. ",
      "spark.tail1234.ts.net",
      "extra.local",
      "192.168.1.42",  // IP literal accidentally placed in dns list
      "",
      "   ",
  };
  const std::vector<std::string> ips = {
      "192.168.1.42",
      "100.64.0.42",
      "fd7a:115c:a1e0::42",
      "fd7a:115c:a1e0:0:0:0:0:42",
      "",
      "  ",
  };
  auto info = ca.Ensure(dns, ips);
  ASSERT_TRUE(info.has_value()) << info.error();
  EXPECT_TRUE(info->reissued);
  EXPECT_EQ(info->permitted_dns,
            (std::vector<std::string>{"extra.local", "spark", "spark.meenan.us",
                                      "spark.tail1234.ts.net"}));
  EXPECT_EQ(info->permitted_ips,
            (std::vector<std::string>{"100.64.0.42", "192.168.1.42", "fd7a:115c:a1e0::42"}));

  // Re-running with equivalent normalized set must NOT reissue.
  const std::vector<std::string> dns_clean = {"spark", "spark.meenan.us", "spark.tail1234.ts.net",
                                              "extra.local"};
  const std::vector<std::string> ips_clean = {"100.64.0.42", "192.168.1.42", "fd7a:115c:a1e0::42"};
  auto info2 = ca.Ensure(dns_clean, ips_clean);
  ASSERT_TRUE(info2.has_value()) << info2.error();
  EXPECT_FALSE(info2->reissued);

  // Issue leaf with dirty duplicates/empties and verify SANs + CA chain.
  auto leaf = ca.IssueLeaf(dns, ips);
  ASSERT_TRUE(leaf.has_value()) << leaf.error();
  EXPECT_EQ(ca.CaCertPem(), leaf->ca_pem);
  EXPECT_EQ(LocalCa::CertPathFor(tmp.path()), ca.CertPath());

  X509* leaf_x509 = ParsePemX509(leaf->cert_pem);
  X509* ca_x509 = ParsePemX509(leaf->ca_pem);
  ASSERT_NE(leaf_x509, nullptr);
  ASSERT_NE(ca_x509, nullptr);

  auto* sans = static_cast<GENERAL_NAMES*>(
      X509_get_ext_d2i(leaf_x509, NID_subject_alt_name, nullptr, nullptr));
  ASSERT_NE(sans, nullptr);
  EXPECT_EQ(sk_GENERAL_NAME_num(sans), 7);  // 4 unique DNS + 3 unique IP
  GENERAL_NAMES_free(sans);

  X509_STORE* store = X509_STORE_new();
  X509_STORE_add_cert(store, ca_x509);
  X509_STORE_CTX* vctx = X509_STORE_CTX_new();
  X509_STORE_CTX_init(vctx, store, leaf_x509, nullptr);
  EXPECT_EQ(X509_verify_cert(vctx), 1)
      << X509_verify_cert_error_string(X509_STORE_CTX_get_error(vctx));
  X509_STORE_CTX_free(vctx);
  X509_STORE_free(store);
  X509_free(leaf_x509);
  X509_free(ca_x509);

  // ServerContext exposes public CA PEM and path (never ca.key).
  config::TlsConfig tls_cfg;
  tls_cfg.local_ca = true;
  auto ctx = ServerContext::Create(tls_cfg, tmp.path(), dns_clean, ips_clean);
  ASSERT_TRUE(ctx.has_value()) << ctx.error();
  EXPECT_TRUE((*ctx)->HasLocalCa());
  EXPECT_EQ((*ctx)->LocalCaCertPath(), ca.CertPath());
  EXPECT_NE((*ctx)->LocalCaCertPath().filename(), "ca.key");
  EXPECT_EQ((*ctx)->LocalCaPem(), ca.CaCertPem());
}

TEST(PlatformProbesTest, DiscoverNodeIdentityAndDiagnosticsSmoke) {
  const platform::NodeIdentity id =
      platform::DiscoverNodeIdentity(std::chrono::milliseconds(1500));
  if (!id.short_hostname.empty()) {
    EXPECT_EQ(id.short_hostname.find('.'), std::string::npos);
    EXPECT_EQ(id.short_hostname.find(' '), std::string::npos);
  }
  const std::set<std::string> unique_ips(id.non_loopback_ips.begin(), id.non_loopback_ips.end());
  EXPECT_EQ(unique_ips.size(), id.non_loopback_ips.size());
  for (const std::string& ip : id.non_loopback_ips) {
    EXPECT_NE(ip, "127.0.0.1");
    EXPECT_NE(ip, "::1");
    EXPECT_NE(ip, "0.0.0.0");
    EXPECT_NE(ip, "::");
    EXPECT_FALSE(ip.starts_with("fe80:"));
  }
  for (const std::string& fqdn : id.search_domain_fqdns) {
    EXPECT_FALSE(fqdn.ends_with('.'));
    EXPECT_NE(fqdn.find('.'), std::string::npos);
  }

  // Container probe & terminal helpers must run cleanly without crashing.
  (void)platform::IsRunningInContainer();
  const auto dims = platform::TerminalSize();
  EXPECT_GT(dims.cols, 0U);
  EXPECT_GT(dims.rows, 0U);

  // ProbePort detects a live listening socket accurately and never leaks fds.
  const int listen_fd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
  ASSERT_GE(listen_fd, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  ASSERT_EQ(::bind(listen_fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)), 0);
  ASSERT_EQ(::listen(listen_fd, 1), 0);
  socklen_t len = sizeof(addr);
  ASSERT_EQ(::getsockname(listen_fd, reinterpret_cast<sockaddr*>(&addr), &len), 0);
  const std::uint16_t bound_port = ntohs(addr.sin_port);
  EXPECT_EQ(platform::ProbePort("127.0.0.1", bound_port).state, platform::PortState::kListening);
  ::close(listen_fd);
  EXPECT_EQ(platform::ProbePort("127.0.0.1", bound_port).state, platform::PortState::kFree);
}

TEST(DeviceTelemetryTest, ProbeDeviceTelemetrySmoke) {
  const auto telemetry = providers::ProbeDeviceTelemetry();
  for (const providers::DeviceTelemetry& d : telemetry) {
    if (d.gpu_utilization_pct) {
      EXPECT_GE(*d.gpu_utilization_pct, 0.0);
      EXPECT_LE(*d.gpu_utilization_pct, 100.0);
    }
    if (d.mem_utilization_pct) {
      EXPECT_GE(*d.mem_utilization_pct, 0.0);
      EXPECT_LE(*d.mem_utilization_pct, 100.0);
    }
    if (d.mem_used_bytes && d.mem_total_bytes) {
      EXPECT_LE(*d.mem_used_bytes, *d.mem_total_bytes);
    }
  }
}

TEST(LocalCaTest, WildcardDnsStripsLeadingStarDotInNameConstraints) {
  TempDir tmp("ca_wildcard_nc");
  LocalCa ca(tmp.path());
  const std::vector<std::string> dns = {"*.spark.local", "spark.local"};
  const std::vector<std::string> ips = {};
  auto info = ca.Ensure(dns, ips);
  ASSERT_TRUE(info.has_value()) << info.error();
  EXPECT_TRUE(info->reissued);

  X509* ca_x509 = ParsePemX509(ca.CaCertPem());
  ASSERT_NE(ca_x509, nullptr);
  int crit = 0;
  auto* nc = static_cast<NAME_CONSTRAINTS*>(
      X509_get_ext_d2i(ca_x509, NID_name_constraints, &crit, nullptr));
  ASSERT_NE(nc, nullptr);
  EXPECT_EQ(crit, 1);
  ASSERT_NE(nc->permittedSubtrees, nullptr);
  EXPECT_EQ(sk_GENERAL_SUBTREE_num(nc->permittedSubtrees), 1);
  const GENERAL_SUBTREE* sub = sk_GENERAL_SUBTREE_value(nc->permittedSubtrees, 0);
  ASSERT_NE(sub, nullptr);
  ASSERT_EQ(sub->base->type, GEN_DNS);
  const std::string nc_dns(reinterpret_cast<const char*>(ASN1_STRING_get0_data(sub->base->d.dNSName)),
                           static_cast<std::size_t>(ASN1_STRING_length(sub->base->d.dNSName)));
  EXPECT_EQ(nc_dns, "spark.local");
  NAME_CONSTRAINTS_free(nc);
  X509_free(ca_x509);

  // Re-running with the same wildcard input must NOT reissue.
  auto info2 = ca.Ensure(dns, ips);
  ASSERT_TRUE(info2.has_value()) << info2.error();
  EXPECT_FALSE(info2->reissued);
}

}  // namespace
}  // namespace llmp::tls
