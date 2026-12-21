// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <arpa/inet.h>
#include <fcntl.h>
#include <gtest/gtest.h>
#include <netinet/in.h>
#include <openssl/evp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "artifact/composition.h"
#include "base/json.h"
#include "base/sha256.h"
#include "base/trace.h"
#include "cli/cli.h"
#include "config/node_config.h"
#include "import/archive_input.h"
#include "import/writer.h"
#include "install/archive_writer.h"
#include "install/hf_client.h"
#include "install/token.h"
#include "management/jobs.h"
#include "management/server.h"
#include "platform/files.h"
#include "platform/host_probe.h"
#include "platform/job.h"
#include "platform/lock_file.h"
#include "platform/process.h"

namespace {

namespace fs = std::filesystem;

struct TempDir {
  fs::path path;
  explicit TempDir(std::string_view tag) {
    const fs::path base = fs::temp_directory_path() /
                          std::format("llmp-m5-09-{}-{}", tag, static_cast<long>(::getpid()));
    std::error_code ec;
    fs::remove_all(base, ec);
    fs::create_directories(base, ec);
    path = base;
  }
  ~TempDir() {
    // The host-local writer mutex of the test's archive (`archive` here, unused
    // once the test ends) lives outside it: remove it too (F71).
    const fs::path mutex = llmp::install::ArchiveWriterMutexPath(path / "archive");
    std::error_code ec;
    fs::remove_all(path, ec);
    fs::remove(mutex, ec);
  }
};

std::string Sha256Hex(std::string_view data) {
  llmp::base::Sha256 h;
  h.Update(data);
  return llmp::base::ToHex(h.Finish());
}

std::string GitBlobOidHex(std::string_view data) {
  EVP_MD_CTX* ctx = EVP_MD_CTX_new();
  EXPECT_NE(ctx, nullptr);
  EXPECT_EQ(EVP_DigestInit_ex(ctx, EVP_sha1(), nullptr), 1);
  const std::string hdr = std::format("blob {}", data.size());
  EXPECT_EQ(EVP_DigestUpdate(ctx, hdr.data(), hdr.size()), 1);
  EXPECT_EQ(EVP_DigestUpdate(ctx, "\0", 1), 1);
  EXPECT_EQ(EVP_DigestUpdate(ctx, data.data(), data.size()), 1);
  unsigned char md[EVP_MAX_MD_SIZE];
  unsigned int len = 0;
  EXPECT_EQ(EVP_DigestFinal_ex(ctx, md, &len), 1);
  EVP_MD_CTX_free(ctx);
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  for (unsigned int i = 0; i < len; ++i) {
    out.push_back(kHex[(md[i] >> 4U) & 0xFU]);
    out.push_back(kHex[md[i] & 0xFU]);
  }
  return out;
}

void WriteFile(const fs::path& p, std::string_view data) {
  std::error_code ec;
  fs::create_directories(p.parent_path(), ec);
  std::ofstream out(p, std::ios::binary | std::ios::trunc);
  out.write(data.data(), static_cast<std::streamsize>(data.size()));
}

std::string ReadFile(const fs::path& p) {
  std::ifstream in(p, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

std::string RawHttpExchange(std::uint16_t port, std::string_view request) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  EXPECT_GE(fd, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  EXPECT_EQ(::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)), 0);
  std::size_t off = 0;
  while (off < request.size()) {
    const ssize_t n = ::send(fd, request.data() + off, request.size() - off, 0);
    if (n <= 0) break;
    off += static_cast<std::size_t>(n);
  }
  std::string resp;
  char buf[4096];
  while (true) {
    const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) break;
    resp.append(buf, static_cast<std::size_t>(n));
  }
  ::close(fd);
  return resp;
}

int ParseStatusCode(std::string_view resp) {
  const std::size_t sp = resp.find(' ');
  if (sp == std::string_view::npos || sp + 4 > resp.size()) return 0;
  return (resp[sp + 1] - '0') * 100 + (resp[sp + 2] - '0') * 10 + (resp[sp + 3] - '0');
}

// Minimal loopback mock Hugging Face Hub HTTP server for libcurl integration tests.
class MockHubServer {
 public:
  struct FileSpec {
    std::string content;
    bool lfs = false;
    std::string advertised_sha256;  // override to test mismatch
    bool send_corrupt_body = false;
    int fail_503_once = 0;      // return HTTP 503 with HTML body on first N requests
    bool ignore_range = false;  // return 200 OK full body even if Range sent
  };

  MockHubServer(std::string repo, std::string commit, std::map<std::string, FileSpec> files)
      : repo_(std::move(repo)), commit_(std::move(commit)), files_(std::move(files)) {}

  ~MockHubServer() { Stop(); }

  std::uint16_t Start() {
    fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    EXPECT_GE(fd_, 0);
    int reuse = 1;
    (void)::setsockopt(fd_, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(0);
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    EXPECT_EQ(::bind(fd_, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)), 0);
    socklen_t len = sizeof(addr);
    EXPECT_EQ(::getsockname(fd_, reinterpret_cast<sockaddr*>(&addr), &len), 0);
    port_ = ntohs(addr.sin_port);
    EXPECT_EQ(::listen(fd_, 16), 0);
    stop_.store(false);
    thread_ = std::thread([this]() { Serve(); });
    return port_;
  }

  void Stop() {
    stop_.store(true);
    if (fd_ >= 0) {
      ::shutdown(fd_, SHUT_RDWR);
      ::close(fd_);
      fd_ = -1;
    }
    if (thread_.joinable()) thread_.join();
  }

  std::vector<std::string> seen_auth_headers() const {
    std::lock_guard<std::mutex> l(mu_);
    return auth_headers_;
  }
  std::vector<std::string> seen_range_headers() const {
    std::lock_guard<std::mutex> l(mu_);
    return range_headers_;
  }

 private:
  void Serve() {
    while (!stop_.load()) {
      struct pollfd pfd{.fd = fd_, .events = POLLIN, .revents = 0};
      if (::poll(&pfd, 1, 50) <= 0) continue;
      const int cfd = ::accept(fd_, nullptr, nullptr);
      if (cfd < 0) continue;
      HandleClient(cfd);
      ::close(cfd);
    }
  }

  void HandleClient(int cfd) {
    std::string req;
    char buf[4096];
    while (req.find("\r\n\r\n") == std::string::npos) {
      const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
      if (n <= 0) return;
      req.append(buf, static_cast<std::size_t>(n));
    }
    const std::size_t eol = req.find("\r\n");
    const std::string_view req_line(req.data(), eol);
    const std::size_t sp1 = req_line.find(' ');
    const std::size_t sp2 = req_line.find(' ', sp1 + 1);
    const std::string target(req_line.substr(sp1 + 1, sp2 - (sp1 + 1)));

    std::string range_hdr;
    std::size_t pos = eol + 2;
    while (pos < req.size()) {
      const std::size_t next = req.find("\r\n", pos);
      if (next == std::string::npos || next == pos) break;
      const std::string_view line(req.data() + pos, next - pos);
      if (line.starts_with("Authorization:") || line.starts_with("authorization:")) {
        std::lock_guard<std::mutex> l(mu_);
        auth_headers_.emplace_back(line);
      } else if (line.starts_with("Range:") || line.starts_with("range:")) {
        range_hdr = std::string(line);
        std::lock_guard<std::mutex> l(mu_);
        range_headers_.emplace_back(line);
      }
      pos = next + 2;
    }

    auto send_all = [&](std::string_view data) {
      std::size_t off = 0;
      while (off < data.size()) {
        const ssize_t n = ::send(cfd, data.data() + off, data.size() - off, 0);
        if (n <= 0) break;
        off += static_cast<std::size_t>(n);
      }
    };

    const std::string api_prefix = "/api/models/" + repo_ + "/revision/";
    if (target.starts_with(api_prefix)) {
      std::string json = std::format(
          "{{\"id\":\"{}\",\"sha\":\"{}\",\"gated\":false,\"private\":false,"
          "\"lastModified\":\"2026-12-12T00:00:00Z\",\"siblings\":[",
          repo_, commit_);
      bool first = true;
      for (const auto& [name, spec] : files_) {
        if (!first) json += ',';
        first = false;
        const std::string oid = GitBlobOidHex(spec.content);
        if (spec.lfs) {
          const std::string sha =
              spec.advertised_sha256.empty() ? Sha256Hex(spec.content) : spec.advertised_sha256;
          json += std::format(
              "{{\"rfilename\":\"{}\",\"size\":{},\"blobId\":\"{}\","
              "\"lfs\":{{\"sha256\":\"{}\",\"size\":{}}}}}",
              name, spec.content.size(), oid, sha, spec.content.size());
        } else {
          json += std::format("{{\"rfilename\":\"{}\",\"size\":{},\"blobId\":\"{}\"}}", name,
                              spec.content.size(), oid);
        }
      }
      json += "]}";
      const std::string resp = std::format(
          "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n"
          "Connection: close\r\n\r\n{}",
          json.size(), json);
      send_all(resp);
      return;
    }

    const std::string resolve_prefix = "/" + repo_ + "/resolve/" + commit_ + "/";
    if (target.starts_with(resolve_prefix)) {
      const std::string rel = target.substr(resolve_prefix.size());
      const auto it = files_.find(rel);
      if (it == files_.end()) {
        send_all("HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        return;
      }
      if (it->second.fail_503_once > 0) {
        --it->second.fail_503_once;
        const std::string body = "<html><body>503 Service Unavailable</body></html>";
        const std::string resp = std::format(
            "HTTP/1.1 503 Service Unavailable\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.size(), body);
        send_all(resp);
        return;
      }
      std::string payload = it->second.content;
      if (it->second.send_corrupt_body && !payload.empty()) {
        payload[0] ^= 0x55;
      }
      if (!range_hdr.empty() && !it->second.ignore_range) {
        const std::size_t eq = range_hdr.find("bytes=");
        if (eq != std::string::npos) {
          const std::size_t dash = range_hdr.find('-', eq + 6);
          const std::size_t start =
              static_cast<std::size_t>(std::stoull(range_hdr.substr(eq + 6, dash - (eq + 6))));
          if (start < payload.size()) {
            const std::string slice = payload.substr(start);
            const std::string resp = std::format(
                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {}-{}/{}\r\n"
                "Content-Length: {}\r\nConnection: close\r\n\r\n{}",
                start, payload.size() - 1, payload.size(), slice.size(), slice);
            send_all(resp);
            return;
          }
        }
      }
      const std::string resp =
          std::format("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                      payload.size(), payload);
      send_all(resp);
      return;
    }

    send_all("HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
  }

  std::string repo_;
  std::string commit_;
  std::map<std::string, FileSpec> files_;
  int fd_ = -1;
  std::uint16_t port_ = 0;
  std::atomic<bool> stop_{false};
  std::thread thread_;
  mutable std::mutex mu_;
  std::vector<std::string> auth_headers_;
  std::vector<std::string> range_headers_;
};

// -----------------------------------------------------------------------------
// 1. NodeConfig [management] and [hub] validation tests
// -----------------------------------------------------------------------------

TEST(ManagementConfigTest, DefaultsAndNonLoopbackAuthRequirement) {
  auto def = llmp::config::ParseNodeConfig({}, "/var/lib/llmp/enrollment");
  ASSERT_TRUE(def.has_value());
  ASSERT_EQ(def->management.bind.size(), 1U);
  EXPECT_EQ(def->management.bind[0].endpoint.address, "127.0.0.1");
  EXPECT_EQ(def->management.bind[0].endpoint.port, 8115);
  EXPECT_EQ(def->hub.endpoint, "https://huggingface.co");

  // Non-loopback management bind without auth_token_file MUST fail closed.
  const llmp::config::SourceText bad_cfg{
      .name = "bad.toml",
      .text = "schema_version = 2\n[management]\nbind = [\"0.0.0.0:8115\"]\n",
  };
  auto bad = llmp::config::ParseNodeConfig(std::span(&bad_cfg, 1), "/var/lib/llmp/enrollment");
  EXPECT_FALSE(bad.has_value());

  // Non-loopback management bind WITH auth_token_file + [hub] config succeeds.
  const llmp::config::SourceText good_cfg{
      .name = "good.toml",
      .text =
          "schema_version = 2\n"
          "[management]\n"
          "bind = [\"0.0.0.0:8115\"]\n"
          "auth_token_file = \"/etc/llmp/mgmt.token\"\n"
          "allowed_hosts = [\"spark.local\"]\n"
          "[hub]\n"
          "token_file = \"/etc/llmp/hf.token\"\n"
          "endpoint = \"http://127.0.0.1:9999\"\n",
  };
  auto good = llmp::config::ParseNodeConfig(std::span(&good_cfg, 1), "/var/lib/llmp/enrollment");
  ASSERT_TRUE(good.has_value());
  ASSERT_TRUE(good->management.auth_token_file.has_value());
  EXPECT_EQ(*good->management.auth_token_file, "/etc/llmp/mgmt.token");
  ASSERT_TRUE(good->hub.token_file.has_value());
  EXPECT_EQ(*good->hub.token_file, "/etc/llmp/hf.token");
  EXPECT_EQ(good->hub.endpoint, "http://127.0.0.1:9999");
}

// -----------------------------------------------------------------------------
// 2. Durable Job Runner: conflict queuing, cancel, retry, crash recovery
// -----------------------------------------------------------------------------

TEST(JobManagerTest, ConflictQueuingCancelRetryAndCrashRecovery) {
  TempDir tmp("jobs");
  const fs::path state_dir = tmp.path / "state";
  const fs::path installed_dir = tmp.path / "installed";
  const fs::path ckpt_dir = tmp.path / "checkpoints";
  fs::create_directories(ckpt_dir / "model-a");

  // Pre-seed a crashed running job record on disk before startup.
  const fs::path crashed_path = state_dir / "jobs" / "job-crashed0001.json";
  llmp::management::JobRecord crashed;
  crashed.id = "job-crashed0001";
  crashed.kind = "import";
  crashed.status = llmp::management::JobStatus::kRunning;
  crashed.target = (ckpt_dir / "model-a").string();
  crashed.conflict_key = "model-a";
  crashed.install_generation = 41;
  crashed.lock_file = (state_dir / "jobs" / "job-crashed0001.lock").string();
  WriteFile(crashed_path, llmp::management::SerializeJobRecord(crashed));

  std::atomic<bool> gate{false};
  std::atomic<int> fail_once{1};
  llmp::management::JobRunnerConfig cfg{
      .state_dir = state_dir,
      .installed_dir = installed_dir,
      .checkpoints_dir = ckpt_dir,
      .long_term_dir = std::nullopt,
      .jobs_cgroup_root = std::nullopt,
      .enforce_source_confinement = true,
  };

  llmp::management::JobManager mgr(
      cfg,
      [&](llmp::management::JobExecutionContext& ctx)
          -> std::expected<llmp::management::JobExecutionResult, std::string> {
        while (!gate.load() && !ctx.cancel_requested.load()) {
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (ctx.cancel_requested.load()) {
          return std::unexpected("cancelled");
        }
        if (ctx.record.conflict_key == "flaky" && fail_once.exchange(0) == 1) {
          return std::unexpected("transient failure");
        }
        return llmp::management::JobExecutionResult{.result_artifact_id = std::string(64, 'a')};
      });

  // 1. Startup crash recovery settles the crashed job to failed.
  auto settled = mgr.RecoverOnStartup();
  ASSERT_TRUE(settled.has_value());
  EXPECT_EQ(*settled, 1U);
  auto rec_crashed = mgr.GetJob("job-crashed0001");
  ASSERT_TRUE(rec_crashed.has_value());
  EXPECT_EQ(rec_crashed->status, llmp::management::JobStatus::kFailed);

  // 2. Source confinement refuses paths outside checkpoints/long_term.
  auto unconfined = mgr.SubmitImportJob("/etc/passwd", "evil");
  EXPECT_FALSE(unconfined.has_value());

  // 3. Conflict queuing: job1 runs, job2 with same conflict_key queues.
  auto j1 = mgr.SubmitImportJob(ckpt_dir / "model-a", "same-model");
  ASSERT_TRUE(j1.has_value());
  EXPECT_EQ(j1->status, llmp::management::JobStatus::kRunning);
  EXPECT_GT(j1->install_generation, 41U);

  auto j2 = mgr.SubmitImportJob(ckpt_dir / "model-a", "same-model");
  ASSERT_TRUE(j2.has_value());
  EXPECT_EQ(j2->status, llmp::management::JobStatus::kQueued);
  EXPECT_GT(j2->install_generation, j1->install_generation);

  // Cancel j1 -> j2 gets promoted once j1 exits.
  auto cancelled = mgr.CancelJob(j1->id);
  ASSERT_TRUE(cancelled.has_value());
  EXPECT_EQ(cancelled->status, llmp::management::JobStatus::kCancelled);

  gate.store(true);
  mgr.WaitAll();

  auto j2_done = mgr.GetJob(j2->id);
  ASSERT_TRUE(j2_done.has_value());
  EXPECT_EQ(j2_done->status, llmp::management::JobStatus::kSucceeded);

  // 4. Retry a failed job.
  auto flaky = mgr.SubmitImportJob(ckpt_dir / "model-a", "flaky");
  ASSERT_TRUE(flaky.has_value());
  mgr.WaitAll();
  auto flaky_failed = mgr.GetJob(flaky->id);
  ASSERT_TRUE(flaky_failed.has_value());
  EXPECT_EQ(flaky_failed->status, llmp::management::JobStatus::kFailed);

  auto retried = mgr.RetryJob(flaky->id);
  ASSERT_TRUE(retried.has_value());
  EXPECT_EQ(retried->retries, 1U);
  mgr.WaitAll();
  auto flaky_ok = mgr.GetJob(flaky->id);
  ASSERT_TRUE(flaky_ok.has_value());
  EXPECT_EQ(flaky_ok->status, llmp::management::JobStatus::kSucceeded);
}

// -----------------------------------------------------------------------------
// 3. Quiescence-gated artifact removal & dependency check tests
// -----------------------------------------------------------------------------

TEST(QuiescenceRemovalTest, RefusesDependentWaitsForLeaseAndDeletesCleanly) {
  TempDir tmp("quiesce");
  const fs::path store = tmp.path / "installed";
  const std::string target_id(64, '1');
  const std::string dep_id(64, '2');

  WriteFile(store / target_id / "manifest.json",
            std::format("{{\"id\":\"{}\",\"format_version\":1}}", target_id));
  WriteFile(
      store / dep_id / "composition.json",
      std::format("{{\"id\":\"{}\",\"stages\":[{{\"artifact\":\"{}\"}}]}}", dep_id, target_id));

  llmp::management::ArtifactLeaseTracker leases;

  // 1. Refused while another artifact references target_id.
  auto blocked_dep = llmp::management::RemoveArtifactQuiesced(store, target_id, leases,
                                                              std::chrono::milliseconds(50));
  ASSERT_FALSE(blocked_dep.has_value());
  EXPECT_NE(blocked_dep.error().find(dep_id), std::string::npos);
  EXPECT_TRUE(fs::exists(store / target_id));

  // Remove the dependent composition first.
  auto rm_dep = llmp::management::RemoveArtifactQuiesced(store, dep_id, leases,
                                                         std::chrono::milliseconds(50));
  ASSERT_TRUE(rm_dep.has_value()) << rm_dep.error();
  EXPECT_FALSE(fs::exists(store / dep_id));

  // Verify nested "id" field in composition.json is NOT skipped (only root "id").
  const std::string nested_comp_id(64, '3');
  WriteFile(store / nested_comp_id / "composition.json",
            std::format("{{\"id\":\"{}\",\"components\":[{{\"id\":\"{}\",\"role\":\"lm\"}}]}}",
                        nested_comp_id, target_id));
  auto blocked_nested = llmp::management::FindDependentArtifact(store, target_id);
  ASSERT_TRUE(blocked_nested.has_value()) << blocked_nested.error();
  ASSERT_TRUE(blocked_nested->has_value());
  EXPECT_EQ(**blocked_nested, nested_comp_id);
  fs::remove_all(store / nested_comp_id);

  // 2. Active lease held longer than timeout -> refuses without deleting.
  auto lease = leases.Acquire(target_id);
  ASSERT_TRUE(lease.has_value());
  auto timed_out = llmp::management::RemoveArtifactQuiesced(store, target_id, leases,
                                                            std::chrono::milliseconds(40));
  ASSERT_FALSE(timed_out.has_value());
  EXPECT_TRUE(fs::exists(store / target_id));

  // 3. Release lease asynchronously while removal waits for quiescence -> succeeds!
  std::thread releaser([&]() {
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    lease->Release();
  });
  auto ok =
      llmp::management::RemoveArtifactQuiesced(store, target_id, leases, std::chrono::seconds(2));
  releaser.join();
  ASSERT_TRUE(ok.has_value()) << ok.error();
  EXPECT_FALSE(fs::exists(store / target_id));
}

// -----------------------------------------------------------------------------
// 4. Local Management HTTP API (D-064 browser guards + full route lifecycle + CLI)
// -----------------------------------------------------------------------------

TEST(ManagementServerTest, BrowserGuardsRoutesAndCliWrappers) {
  TempDir tmp("mgmt-http");
  const fs::path state_dir = tmp.path / "state";
  const fs::path installed_dir = tmp.path / "installed";
  const fs::path ckpt_dir = tmp.path / "checkpoints";
  fs::create_directories(ckpt_dir / "src-model");

  const std::string art_id(64, 'b');
  WriteFile(installed_dir / art_id / "manifest.json",
            std::format("{{\"id\":\"{}\",\"format_version\":1}}", art_id));

  llmp::management::JobManager jobs(
      {.state_dir = state_dir,
       .installed_dir = installed_dir,
       .checkpoints_dir = ckpt_dir,
       .long_term_dir = std::nullopt,
       .jobs_cgroup_root = std::nullopt,
       .enforce_source_confinement = true},
      [](llmp::management::JobExecutionContext&) {
        return llmp::management::JobExecutionResult{.result_artifact_id = std::string(64, 'c')};
      });
  llmp::management::ArtifactLeaseTracker leases;
  llmp::management::ManagementServer server({.bind_address = "127.0.0.1",
                                             .port = 0,
                                             .endpoints = {},
                                             .installed_dir = installed_dir,
                                             .trace_dir = {},
                                             .bearer_token = std::nullopt,
                                             .allowed_hosts = {},
                                             .quiescence_timeout = std::chrono::seconds(1),
                                             .health_provider = {}},
                                            jobs, leases);
  ASSERT_TRUE(server.Start().has_value());
  const std::uint16_t port = server.port();
  ASSERT_GT(port, 0);

  // D-064 Browser guards:
  // 1. DNS-rebinding Host rejected.
  EXPECT_EQ(ParseStatusCode(RawHttpExchange(
                port, "GET /llmp/v1/health HTTP/1.1\r\nHost: evil.example:8115\r\n\r\n")),
            403);
  // 2. Origin header (including null) rejected, no CORS headers.
  const std::string origin_resp = RawHttpExchange(
      port,
      std::format("GET /llmp/v1/health HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nOrigin: null\r\n\r\n",
                  port));
  EXPECT_EQ(ParseStatusCode(origin_resp), 403);
  EXPECT_EQ(origin_resp.find("Access-Control-Allow-Origin"), std::string::npos);
  // 3. Cross-site Sec-Fetch-Site rejected.
  EXPECT_EQ(ParseStatusCode(RawHttpExchange(
                port, std::format("GET /llmp/v1/health HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n"
                                  "Sec-Fetch-Site: cross-site\r\n\r\n",
                                  port))),
            403);
  // 4. Mutating DELETE without Content-Type: application/json rejected (415).
  EXPECT_EQ(
      ParseStatusCode(RawHttpExchange(
          port, std::format("DELETE /llmp/v1/models/{} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n\r\n",
                            art_id, port))),
      415);
  // 5. Adversarial browser/HTTP smuggling guards:
  //    - Bracketed IPv6 Host with trailing domain rejected
  EXPECT_EQ(ParseStatusCode(RawHttpExchange(
                port, "GET /llmp/v1/health HTTP/1.1\r\nHost: [::1]evil.com\r\n\r\n")),
            403);
  //    - Duplicate Sec-Fetch-Site rejected
  EXPECT_EQ(ParseStatusCode(RawHttpExchange(
                port, std::format("GET /llmp/v1/health HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n"
                                  "Sec-Fetch-Site: none\r\nSec-Fetch-Site: cross-site\r\n\r\n",
                                  port))),
            403);
  //    - Duplicate Content-Length rejected
  EXPECT_EQ(ParseStatusCode(RawHttpExchange(
                port, std::format("GET /llmp/v1/health HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n"
                                  "Content-Length: 0\r\nContent-Length: 0\r\n\r\n",
                                  port))),
            400);
  //    - Transfer-Encoding rejected
  EXPECT_EQ(ParseStatusCode(RawHttpExchange(
                port, std::format("GET /llmp/v1/health HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n"
                                  "Transfer-Encoding: chunked\r\n\r\n",
                                  port))),
            400);
  //    - Path traversal on /llmp/v1/jobs/.. rejected with 400
  EXPECT_EQ(
      ParseStatusCode(RawHttpExchange(
          port, std::format("GET /llmp/v1/jobs/.. HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n\r\n", port))),
      400);

  // Valid routes:
  const std::string health = RawHttpExchange(
      port, std::format("GET /llmp/v1/health HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n\r\n", port));
  EXPECT_EQ(ParseStatusCode(health), 200);
  EXPECT_NE(health.find("\"status\":\"ok\""), std::string::npos);

  const std::string list = RawHttpExchange(
      port, std::format("GET /llmp/v1/models HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n\r\n", port));
  EXPECT_EQ(ParseStatusCode(list), 200);
  EXPECT_NE(list.find(art_id), std::string::npos);

  const std::string inspect = RawHttpExchange(
      port,
      std::format("GET /llmp/v1/models/{} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n\r\n", art_id, port));
  EXPECT_EQ(ParseStatusCode(inspect), 200);
  EXPECT_NE(inspect.find("\"format_version\":1"), std::string::npos);

  // POST /llmp/v1/models/import
  const std::string import_body =
      std::format("{{\"source\":\"{}\"}}", (ckpt_dir / "src-model").string());
  const std::string imp_resp = RawHttpExchange(
      port, std::format("POST /llmp/v1/models/import HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n"
                        "Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                        port, import_body.size(), import_body));
  EXPECT_EQ(ParseStatusCode(imp_resp), 202);
  jobs.WaitAll();

  // CLI wrappers pass D-064 guards end-to-end.
  const std::string mgmt_url = std::format("http://127.0.0.1:{}", port);
  auto run_cli = [&](std::vector<std::string_view> argv) {
    std::FILE* out = std::tmpfile();
    std::FILE* err = std::tmpfile();
    const int rc = llmp::cli::Run(argv, out, err);
    std::fclose(out);
    std::fclose(err);
    return rc;
  };
  EXPECT_EQ(run_cli({"health", "--management-url", mgmt_url}), 0);
  EXPECT_EQ(run_cli({"models", "--management-url", mgmt_url}), 0);
  EXPECT_EQ(run_cli({"jobs", "--management-url", mgmt_url}), 0);
  EXPECT_EQ(run_cli({"rm", art_id, "--management-url", mgmt_url}), 0);
  EXPECT_FALSE(fs::exists(installed_dir / art_id));

  server.Stop();
}

// -----------------------------------------------------------------------------
// The archive writer's host-local mutex is one file per archive root (F71):
// writers of different archives never contend, the same archive excludes
// through any symlinked path, and recovery needs the same mutex.
// -----------------------------------------------------------------------------

TEST(ArchiveWriterLockTest, MutexIsOneFilePerCanonicalArchiveRoot) {
  // tools/llmp_archive.py's writer_mutex() names the same file (test_archive.py).
  EXPECT_EQ(llmp::install::ArchiveWriterMutexPath("/nonexistent-llmp-f71/archive"),
            fs::path(std::format("/tmp/llmp-archive-writer-{}-b61009f4a67d2ba3.lock",
                                 static_cast<unsigned>(::getuid()))));
  TempDir tmp("writer-mutex");
  const fs::path a = tmp.path / "nas-a";
  const fs::path b = tmp.path / "nas-b";
  fs::create_directories(a);
  fs::create_directories(b);
  fs::create_directory_symlink(a, tmp.path / "link-a");
  EXPECT_EQ(llmp::install::ArchiveWriterMutexPath(tmp.path / "link-a"),
            llmp::install::ArchiveWriterMutexPath(a));
  EXPECT_EQ(llmp::install::ArchiveWriterMutexPath(tmp.path / "nas-a" / ".." / "nas-a"),
            llmp::install::ArchiveWriterMutexPath(a));
  EXPECT_NE(llmp::install::ArchiveWriterMutexPath(a), llmp::install::ArchiveWriterMutexPath(b));

  auto held = llmp::install::ArchiveWriterLock::Acquire(a);
  ASSERT_TRUE(held) << held.error();
  {
    // Another archive's writer is independent of the held one.
    auto other = llmp::install::ArchiveWriterLock::Acquire(b);
    ASSERT_TRUE(other) << other.error();
  }
  // The same archive, directly or through a symlink, is refused by the local mutex.
  for (const fs::path& same : {a, tmp.path / "link-a"}) {
    auto again = llmp::install::ArchiveWriterLock::Acquire(same);
    ASSERT_FALSE(again) << same;
    EXPECT_NE(again.error().find("another local archive writer"), std::string::npos)
        << again.error();
  }
  held->Release();
  auto after = llmp::install::ArchiveWriterLock::Acquire(tmp.path / "link-a");
  EXPECT_TRUE(after) << after.error();
  after->Release();
  std::error_code ec;
  fs::remove(llmp::install::ArchiveWriterMutexPath(a), ec);
  fs::remove(llmp::install::ArchiveWriterMutexPath(b), ec);
}

TEST(ArchiveWriterLockTest, DeadOwnerIsRecoveredOnlyUnderTheSameMutex) {
  TempDir tmp("writer-recovery");
  const fs::path root = tmp.path / "nas";
  fs::create_directories(root / ".llmp-writer");
  // A PID that is certainly gone: a reaped child's.
  const pid_t child = ::fork();
  ASSERT_GE(child, 0);
  if (child == 0) ::_exit(0);
  ASSERT_EQ(::waitpid(child, nullptr, 0), child);
  std::array<char, 256> host{};
  ASSERT_EQ(::gethostname(host.data(), host.size() - 1), 0);
  const fs::path mutex_path = llmp::install::ArchiveWriterMutexPath(root);
  {
    const int fd = ::open(mutex_path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    ASSERT_GE(fd, 0);
    ::close(fd);
  }
  struct stat info{};
  ASSERT_EQ(::stat(mutex_path.c_str(), &info), 0);
  const auto owner = [&](std::uint64_t dev, std::uint64_t ino) {
    WriteFile(root / ".llmp-writer" / "owner.json",
              std::format("{{\"format\":\"llmp-archive-writer\",\"format_version\":2,"
                          "\"host\":\"{}\",\"local_mutex\":[{},{}],\"pid\":{}}}\n",
                          host.data(), dev, ino, static_cast<long>(child)));
  };
  // A dead owner that held another mutex (another path's or a rebooted host's) stays.
  owner(0, 0);
  EXPECT_FALSE(llmp::install::ArchiveWriterLock::Acquire(root));
  EXPECT_TRUE(fs::exists(root / ".llmp-writer" / "owner.json"));
  // Under the same mutex it is recovered.
  owner(static_cast<std::uint64_t>(info.st_dev), static_cast<std::uint64_t>(info.st_ino));
  auto lock = llmp::install::ArchiveWriterLock::Acquire(root);
  ASSERT_TRUE(lock) << lock.error();
  lock->Release();
  EXPECT_FALSE(fs::exists(root / ".llmp-writer"));
  std::error_code ec;
  fs::remove(mutex_path, ec);
}

// -----------------------------------------------------------------------------
// 5. Native libcurl HF Hub downloader: full, Range resume, SHA-256 mismatch,
//    token handling/redaction, and space pre-check refusal
// -----------------------------------------------------------------------------

TEST(HfInstallTest, DownloadResumeMismatchTokenAndSpaceCheck) {
  TempDir tmp("hf-install");
  const fs::path archive_root = tmp.path / "archive";
  const fs::path installed_dir = tmp.path / "installed";
  fs::create_directories(archive_root);
  fs::create_directories(installed_dir);

  // Seed an installed artifact so space-check refusal lists it as a removal candidate.
  const std::string existing_art(64, 'f');
  WriteFile(installed_dir / existing_art / "manifest.json",
            std::format("{{\"id\":\"{}\",\"format_version\":1}}", existing_art));
  WriteFile(installed_dir / existing_art / "weights.bin", std::string(4096, 'X'));

  // Test token loading, 0644 permission warning, and redaction.
  const fs::path tok_file = tmp.path / "hf.token";
  const std::string secret = "hf_super_secret_test_token_12345";
  WriteFile(tok_file, secret + "\n");
  ::chmod(tok_file.c_str(), 0644);
  auto loaded_tok = llmp::install::LoadHfToken(tok_file);
  ASSERT_TRUE(loaded_tok.has_value());
  ASSERT_TRUE(loaded_tok->token.has_value());
  EXPECT_EQ(*loaded_tok->token, secret);
  EXPECT_FALSE(loaded_tok->warning.empty());
  EXPECT_EQ(loaded_tok->warning.find(secret), std::string::npos);
  EXPECT_EQ(llmp::install::RedactToken("error with " + secret + " inside", secret),
            "error with <token> inside");

  const std::string repo = "org/demo-model";
  const std::string commit(40, 'a');
  const std::string cfg_bytes = "{\"model_type\":\"demo\"}\n";
  const std::string gguf_bytes(16384, 'Z');

  // 1. Full download + Range resume from existing partial + token sent in Authorization header.
  {
    MockHubServer hub(repo, commit,
                      {{"config.json",
                        {.content = cfg_bytes,
                         .lfs = false,
                         .advertised_sha256 = {},
                         .send_corrupt_body = false}},
                       {"demo-Q4_K_M.gguf",
                        {.content = gguf_bytes,
                         .lfs = true,
                         .advertised_sha256 = {},
                         .send_corrupt_body = false}}});
    const std::uint16_t port = hub.Start();

    // Pre-create an orphaned partial holding the first 4096 bytes of demo-Q4_K_M.gguf.
    const fs::path rev_dir = archive_root / "hf" / (repo + "@" + commit);
    WriteFile(rev_dir / "demo-Q4_K_M.gguf.llmp-partial.oldhost.99.deadbeef",
              gguf_bytes.substr(0, 4096));

    llmp::install::ArchiveInstallRequest req;
    req.repo = repo;
    req.revision = "main";
    req.archive_root = archive_root;
    req.installed_store = installed_dir;
    req.init_root = true;
    req.client_options.endpoint = std::format("http://127.0.0.1:{}", port);
    req.client_options.token = secret;

    auto res = llmp::install::InstallToArchive(req);
    ASSERT_TRUE(res.has_value()) << res.error();
    EXPECT_EQ(res->files_downloaded, 2U);
    EXPECT_EQ(ReadFile(rev_dir / "config.json"), cfg_bytes);
    EXPECT_EQ(ReadFile(rev_dir / "demo-Q4_K_M.gguf"), gguf_bytes);
    EXPECT_TRUE(fs::is_regular_file(rev_dir / "llmp-archive.json"));
    // Archive writer lock released cleanly.
    EXPECT_FALSE(fs::exists(archive_root / ".llmp-writer"));

    // Verify Authorization header carried the token and Range header resumed from byte 4096.
    const auto auths = hub.seen_auth_headers();
    ASSERT_FALSE(auths.empty());
    EXPECT_NE(auths[0].find("Bearer " + secret), std::string::npos);
    const auto ranges = hub.seen_range_headers();
    ASSERT_FALSE(ranges.empty());
    EXPECT_NE(ranges[0].find("bytes=4096-"), std::string::npos);

    // Verify revision catalog event was written.
    std::size_t event_count = 0;
    for (const auto& e : fs::directory_iterator(archive_root / "catalog" / "events")) {
      if (e.path().extension() == ".json") ++event_count;
    }
    EXPECT_GE(event_count, 1U);
    hub.Stop();
  }

  // 2. Space pre-check refusal names deficit and removable candidate artifact.
  {
    auto space = llmp::install::CheckArchiveSpace(archive_root, installed_dir,
                                                  /*required_bytes=*/100000,
                                                  /*reserve_bytes=*/1000,
                                                  /*available_override=*/5000);
    ASSERT_FALSE(space.has_value());
    EXPECT_NE(space.error().find("insufficient disk space"), std::string::npos);
    EXPECT_NE(space.error().find(existing_art), std::string::npos);
  }

  // 3. SHA-256 mismatch rejection deletes partial and never publishes final file.
  {
    const std::string bad_commit(40, 'b');
    MockHubServer hub(repo, bad_commit,
                      {{"corrupt.gguf",
                        {.content = gguf_bytes,
                         .lfs = true,
                         .advertised_sha256 = {},
                         .send_corrupt_body = true}}});
    const std::uint16_t port = hub.Start();

    llmp::install::ArchiveInstallRequest req;
    req.repo = repo;
    req.revision = "main";
    req.archive_root = archive_root;
    req.installed_store = installed_dir;
    req.client_options.endpoint = std::format("http://127.0.0.1:{}", port);

    auto res = llmp::install::InstallToArchive(req);
    ASSERT_FALSE(res.has_value());
    EXPECT_NE(res.error().find("SHA-256 mismatch"), std::string::npos);
    const fs::path bad_rev_dir = archive_root / "hf" / (repo + "@" + bad_commit);
    EXPECT_FALSE(fs::exists(bad_rev_dir / "corrupt.gguf"));
    EXPECT_FALSE(fs::exists(bad_rev_dir / "llmp-archive.json"));
    hub.Stop();
  }

  // 4. Transient 503 HTML body during Range resume does NOT corrupt partial, and
  //    200 OK fallback on Range request truncates and restarts cleanly.
  {
    const std::string retry_commit(40, 'c');
    MockHubServer hub(repo, retry_commit,
                      {{"resume-503.gguf",
                        {.content = gguf_bytes,
                         .lfs = true,
                         .advertised_sha256 = {},
                         .send_corrupt_body = false,
                         .fail_503_once = 1,
                         .ignore_range = false}},
                       {"ignore-range.gguf",
                        {.content = gguf_bytes,
                         .lfs = true,
                         .advertised_sha256 = {},
                         .send_corrupt_body = false,
                         .fail_503_once = 0,
                         .ignore_range = true}}});
    const std::uint16_t port = hub.Start();

    const fs::path retry_rev_dir = archive_root / "hf" / (repo + "@" + retry_commit);
    WriteFile(retry_rev_dir / "resume-503.gguf.llmp-partial.old.1.11111111",
              gguf_bytes.substr(0, 4096));
    WriteFile(retry_rev_dir / "ignore-range.gguf.llmp-partial.old.1.22222222",
              gguf_bytes.substr(0, 4096));

    llmp::install::ArchiveInstallRequest req;
    req.repo = repo;
    req.revision = "main";
    req.archive_root = archive_root;
    req.installed_store = installed_dir;
    req.client_options.endpoint = std::format("http://127.0.0.1:{}", port);

    auto res = llmp::install::InstallToArchive(req);
    ASSERT_TRUE(res.has_value()) << res.error();
    EXPECT_EQ(ReadFile(retry_rev_dir / "resume-503.gguf"), gguf_bytes);
    EXPECT_EQ(ReadFile(retry_rev_dir / "ignore-range.gguf"), gguf_bytes);
    hub.Stop();
  }

  // 5. LFS file missing sha256 is refused (cannot bypass hash check via git_oid).
  {
    llmp::install::HfClientOptions opts;
    opts.endpoint = "http://127.0.0.1:1";
    llmp::install::HfClient client(std::move(opts));
    llmp::install::HfRevisionInfo rev;
    rev.repo = repo;
    rev.commit = std::string(40, 'd');
    llmp::install::HfFileEntry lfs_no_sha;
    lfs_no_sha.path = "weights.gguf";
    lfs_no_sha.size = 16;
    lfs_no_sha.git_oid = std::string(40, 'e');
    lfs_no_sha.lfs = true;
    lfs_no_sha.sha256 = std::nullopt;
    auto res = client.DownloadFile(rev, lfs_no_sha, tmp.path / "p.part", tmp.path / "p.final");
    ASSERT_FALSE(res.has_value());
    EXPECT_NE(res.error().find("SHA-256"), std::string::npos);
  }
}

TEST(ManagementInstallTest, CliResolutionAndPublishedIdParsing) {
  TempDir tmp("cli-resolve");
  const fs::path fake_cli = tmp.path / "fake-llmp";
  WriteFile(fake_cli, "#!/bin/sh\necho ok\n");
  ASSERT_EQ(::chmod(fake_cli.c_str(), 0755), 0);

  // Scoped env helper for LLMP_CLI_PROGRAM.
  struct EnvGuard {
    std::optional<std::string> prev;
    explicit EnvGuard(const char* val) {
      if (const char* old = std::getenv("LLMP_CLI_PROGRAM")) prev = old;
      if (val) {
        ::setenv("LLMP_CLI_PROGRAM", val, 1);
      } else {
        ::unsetenv("LLMP_CLI_PROGRAM");
      }
    }
    ~EnvGuard() {
      if (prev) {
        ::setenv("LLMP_CLI_PROGRAM", prev->c_str(), 1);
      } else {
        ::unsetenv("LLMP_CLI_PROGRAM");
      }
    }
  };

  {
    EnvGuard g(fake_cli.c_str());
    auto resolved = llmp::management::ResolveCliExecutable();
    ASSERT_TRUE(resolved.has_value()) << resolved.error();
    EXPECT_EQ(*resolved, fs::weakly_canonical(fake_cli));
  }
  {
    const fs::path missing = tmp.path / "does-not-exist";
    EnvGuard g(missing.c_str());
    auto resolved = llmp::management::ResolveCliExecutable();
    EXPECT_FALSE(resolved.has_value());
  }
  {
    // Auto-discovery must never return llmp-runtime.
    EnvGuard g(nullptr);
    auto resolved = llmp::management::ResolveCliExecutable();
    if (resolved) {
      EXPECT_NE(resolved->filename().string(), "llmp-runtime");
    }
  }

  // Parse `published <64-hex>` and `verified <64-hex>`.
  const std::string art_a(64, 'a');
  const std::string art_b(64, 'b');
  EXPECT_EQ(llmp::management::ParsePublishedArtifactId(
                std::format("llmp import: warning\npublished {}\n", art_a)),
            art_a);
  EXPECT_EQ(llmp::management::ParsePublishedArtifactId(std::format("verified {}\r\n", art_b)),
            art_b);
  EXPECT_EQ(llmp::management::ParsePublishedArtifactId("published not-64-hex\n"), std::nullopt);
  EXPECT_EQ(llmp::management::ParsePublishedArtifactId("no match here\n"), std::nullopt);
}

TEST(ManagementInstallTest, ScopedChildClaimPreventsReapExitedStealing) {
  // Spawn a child that exits immediately with status 42. Claim it before
  // ReapExited() runs so waitpid() does not fail with ECHILD.
  std::array<int, 2> gate{-1, -1};
  ASSERT_EQ(::pipe(gate.data()), 0);
  const pid_t pid = ::fork();
  ASSERT_GE(pid, 0);
  if (pid == 0) {
    ::close(gate[1]);
    char b = 0;
    (void)::read(gate[0], &b, 1);
    ::close(gate[0]);
    ::_exit(42);
  }
  ::close(gate[0]);
  llmp::platform::ScopedChildClaim claim(pid);
  ASSERT_TRUE(claim.active());
  // Unblock child so it exits and becomes a zombie.
  const char go = 'x';
  ASSERT_EQ(::write(gate[1], &go, 1), 1);
  ::close(gate[1]);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  // ReapExited() must NOT steal the claimed child.
  EXPECT_EQ(llmp::platform::ReapExited(), 0);
  EXPECT_EQ(llmp::platform::ReapExited(), 0);

  // Our own waitpid() must still observe exit status 42.
  int wstatus = 0;
  const pid_t wr = ::waitpid(pid, &wstatus, 0);
  EXPECT_EQ(wr, pid);
  ASSERT_TRUE(WIFEXITED(wstatus));
  EXPECT_EQ(WEXITSTATUS(wstatus), 42);
  claim.Release();
  EXPECT_FALSE(claim.active());
}

TEST(ManagementInstallTest, NonCgroupConfinedImportFallbackCapturesPublishedId) {
  TempDir tmp("non-cgroup-import");
  const fs::path state_dir = tmp.path / "state";
  const fs::path installed_dir = tmp.path / "installed";
  const fs::path checkpoints_dir = tmp.path / "checkpoints";
  fs::create_directories(state_dir);
  fs::create_directories(installed_dir);
  fs::create_directories(checkpoints_dir);

  const fs::path src = checkpoints_dir / "model.gguf";
  WriteFile(src, "fake-gguf");

  const std::string expected_id(64, 'c');
  const fs::path helper = tmp.path / "mock-llmp";
  WriteFile(helper, std::format("#!/bin/sh\necho \"published {}\"\nexit 0\n", expected_id));
  ASSERT_EQ(::chmod(helper.c_str(), 0755), 0);

  std::optional<std::string> prev_env;
  if (const char* old = std::getenv("LLMP_CLI_PROGRAM")) prev_env = old;
  ::setenv("LLMP_CLI_PROGRAM", helper.c_str(), 1);
  struct RestoreEnv {
    std::optional<std::string> prev;
    ~RestoreEnv() {
      if (prev) {
        ::setenv("LLMP_CLI_PROGRAM", prev->c_str(), 1);
      } else {
        ::unsetenv("LLMP_CLI_PROGRAM");
      }
    }
  } restore{prev_env};

  llmp::management::JobRunnerConfig cfg;
  cfg.state_dir = state_dir;
  cfg.installed_dir = installed_dir;
  cfg.checkpoints_dir = checkpoints_dir;
  cfg.jobs_cgroup_root = std::nullopt;  // non-systemd run -> Landlock+seccomp fallback

  llmp::management::JobManager mgr(cfg);  // default executor (nullptr)
  auto submitted = mgr.SubmitImportJob(src);
  ASSERT_TRUE(submitted.has_value()) << submitted.error();
  mgr.WaitAll();

  auto done = mgr.GetJob(submitted->id);
  ASSERT_TRUE(done.has_value());
  EXPECT_EQ(done->status, llmp::management::JobStatus::kSucceeded) << done->error;
  EXPECT_EQ(done->result_artifact_id, expected_id);
}

TEST(ManagementInstallTest, LiveHealthCallbackAndMultiBindEndpoints) {
  TempDir tmp("live-health");
  const fs::path state_dir = tmp.path / "state";
  const fs::path installed_dir = tmp.path / "installed";
  fs::create_directories(state_dir);
  fs::create_directories(installed_dir);

  llmp::management::JobRunnerConfig jcfg;
  jcfg.state_dir = state_dir;
  jcfg.installed_dir = installed_dir;
  jcfg.checkpoints_dir = tmp.path / "checkpoints";
  llmp::management::JobManager mgr(jcfg);
  llmp::management::ArtifactLeaseTracker leases;

  std::atomic<bool> is_healthy{true};
  llmp::management::ManagementServerConfig scfg;
  scfg.endpoints = {
      {.address = "127.0.0.1", .ipv6 = false, .port = 0},
      {.address = "127.0.0.1", .ipv6 = false, .port = 0},
  };
  scfg.installed_dir = installed_dir;
  scfg.health_provider = [&]() {
    if (is_healthy.load()) {
      return llmp::management::ManagementHealth{
          .healthy = true,
          .phase = "idle",
          .models_served = 3,
          .models_registered = 4,
          .models_pending = 0,
          .models_failed = 0,
      };
    }
    return llmp::management::ManagementHealth{
        .healthy = false,
        .phase = "prefill",
        .models_served = 3,
        .models_registered = 2,
        .models_pending = 2,
        .models_failed = 1,
    };
  };

  llmp::management::ManagementServer server(std::move(scfg), mgr, leases);
  ASSERT_TRUE(server.Start().has_value());
  ASSERT_EQ(server.ports().size(), 2U);
  const std::uint16_t p1 = server.ports()[0];
  const std::uint16_t p2 = server.ports()[1];
  EXPECT_NE(p1, p2);

  // Healthy state on first listener -> 200 OK with live metrics.
  {
    const std::string resp = RawHttpExchange(
        p1, std::format("GET /llmp/v1/health HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n\r\n", p1));
    EXPECT_EQ(ParseStatusCode(resp), 200);
    EXPECT_NE(resp.find("\"healthy\":true"), std::string::npos);
    EXPECT_NE(resp.find("\"status\":\"ok\""), std::string::npos);
    EXPECT_NE(resp.find("\"models_served\":3"), std::string::npos);
    EXPECT_NE(resp.find("\"models_registered\":4"), std::string::npos);
  }

  // Degraded state on second listener -> 503 Service Unavailable with degraded JSON.
  is_healthy.store(false);
  {
    const std::string resp = RawHttpExchange(
        p2, std::format("GET /llmp/v1/health HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n\r\n", p2));
    EXPECT_EQ(ParseStatusCode(resp), 503);
    EXPECT_NE(resp.find("\"healthy\":false"), std::string::npos);
    EXPECT_NE(resp.find("\"status\":\"degraded\""), std::string::npos);
    EXPECT_NE(resp.find("\"phase\":\"prefill\""), std::string::npos);
    EXPECT_NE(resp.find("\"models_pending\":2"), std::string::npos);
    EXPECT_NE(resp.find("\"models_failed\":1"), std::string::npos);
  }

  server.Stop();
}

// The trace capture's routes (D-147): status, start, stop, the file written
// 0600 beneath a 0700 directory, and read back by name.
TEST(ManagementServerTest, TraceCaptureStartStopWriteAndRead) {
  TempDir tmp("trace");
  const fs::path state_dir = tmp.path / "state";
  const fs::path installed_dir = tmp.path / "installed";
  fs::create_directories(state_dir);
  fs::create_directories(installed_dir);
  llmp::management::JobRunnerConfig jcfg;
  jcfg.state_dir = state_dir;
  jcfg.installed_dir = installed_dir;
  jcfg.checkpoints_dir = tmp.path / "checkpoints";
  llmp::management::JobManager mgr(jcfg);
  llmp::management::ArtifactLeaseTracker leases;
  llmp::management::ManagementServerConfig scfg;
  scfg.endpoints = {{.address = "127.0.0.1", .ipv6 = false, .port = 0}};
  scfg.installed_dir = installed_dir;
  scfg.trace_dir = state_dir / "traces";
  llmp::management::ManagementServer server(std::move(scfg), mgr, leases);
  ASSERT_TRUE(server.Start().has_value());
  const std::uint16_t port = server.port();
  const auto get = [&](std::string_view path) {
    return RawHttpExchange(
        port, std::format("GET {} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n\r\n", path, port));
  };
  const auto post = [&](std::string_view path, std::string_view body) {
    return RawHttpExchange(port,
                           std::format("POST {} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: "
                                       "application/json\r\nContent-Length: {}\r\n\r\n{}",
                                       path, port, body.size(), body));
  };
  const auto body_of = [](const std::string& resp) {
    const std::size_t at = resp.find("\r\n\r\n");
    return at == std::string::npos ? std::string() : resp.substr(at + 4);
  };

  std::string resp = get("/llmp/v1/trace");
  EXPECT_EQ(ParseStatusCode(resp), 200);
  EXPECT_NE(resp.find("\"recording\":false"), std::string::npos);
  EXPECT_NE(resp.find("\"files\":[]"), std::string::npos);
  // A fetch or a delete before any capture is a 404 that makes no directory.
  EXPECT_EQ(ParseStatusCode(get("/llmp/v1/trace/files/trace-a.json")), 404);
  EXPECT_EQ(ParseStatusCode(RawHttpExchange(
                port, std::format("DELETE /llmp/v1/trace/files/trace-a.json HTTP/1.1\r\nHost: "
                                  "127.0.0.1:{}\r\nContent-Type: application/json\r\n"
                                  "Content-Length: 0\r\n\r\n",
                                  port))),
            404);
  EXPECT_FALSE(fs::exists(state_dir / "traces"));
  EXPECT_EQ(ParseStatusCode(post("/llmp/v1/trace/stop", "{}")), 409);
  EXPECT_EQ(ParseStatusCode(post("/llmp/v1/trace/start", "{\"max_bytes\":1}")), 400);
  EXPECT_EQ(ParseStatusCode(post("/llmp/v1/trace/start", "[]")), 400);
  EXPECT_EQ(ParseStatusCode(get("/llmp/v1/trace/start")), 405);

  resp = post("/llmp/v1/trace/start", "");
  ASSERT_EQ(ParseStatusCode(resp), 200) << resp;
  EXPECT_NE(resp.find("\"recording\":true"), std::string::npos);
  EXPECT_EQ(ParseStatusCode(post("/llmp/v1/trace/start", "{}")), 409);
  {
    namespace trace = llmp::base::trace;
    const std::uint64_t now = trace::Now();
    trace::RecordSpan(trace::Track::kUnit, "decode", "model-a", now - 1000, now,
                      {{.key = "members", .value = 2}});
  }
  EXPECT_NE(get("/llmp/v1/trace").find("\"events\":1"), std::string::npos);

  resp = post("/llmp/v1/trace/stop", "{}");
  ASSERT_EQ(ParseStatusCode(resp), 200) << resp;
  auto stopped = llmp::base::json::Parse(body_of(resp));
  ASSERT_TRUE(stopped.has_value());
  const std::string file(stopped->root().find("file")->string());
  EXPECT_EQ(stopped->root().find("events")->uint64(), 1U);
  const fs::path written = state_dir / "traces" / file;
  EXPECT_EQ(stopped->root().find("path")->string(), written.string());
  EXPECT_EQ(fs::status(written).permissions() & fs::perms::all,
            fs::perms::owner_read | fs::perms::owner_write);
  EXPECT_EQ(fs::status(state_dir / "traces").permissions() & fs::perms::all, fs::perms::owner_all);
  EXPECT_NE(get("/llmp/v1/trace").find("\"recording\":false"), std::string::npos);

  resp = get(std::format("/llmp/v1/trace/files/{}", file));
  ASSERT_EQ(ParseStatusCode(resp), 200);
  const std::string trace_json = body_of(resp);
  EXPECT_EQ(trace_json, ReadFile(written));
  auto doc = llmp::base::json::Parse(trace_json);
  ASSERT_TRUE(doc.has_value());
  EXPECT_NE(trace_json.find("\"name\":\"decode\""), std::string::npos);
  EXPECT_NE(trace_json.find("\"units: model-a\""), std::string::npos);
  EXPECT_EQ(ParseStatusCode(get("/llmp/v1/trace/files/..")), 400);
  EXPECT_EQ(ParseStatusCode(get("/llmp/v1/trace/files/trace-missing.json")), 404);
  EXPECT_EQ(ParseStatusCode(post(std::format("/llmp/v1/trace/files/{}", file), "{}")), 405);

  // The bound leaves room for the stop's export (as large as the events'
  // bytes again, or about twice): a third of the memory available is refused.
  const auto available = llmp::platform::AvailableMemoryBytes();
  ASSERT_TRUE(available.has_value());
  resp = post("/llmp/v1/trace/start", std::format("{{\"max_bytes\":{}}}", *available / 3));
  EXPECT_EQ(ParseStatusCode(resp), 400) << resp;
  EXPECT_NE(get("/llmp/v1/trace").find("\"recording\":false"), std::string::npos);

  // A stop never overwrites an earlier capture whose name its clock gives
  // again (the same millisecond, or a clock stepped back): every name of
  // the next two seconds is taken, and each keeps its bytes.
  {
    const auto from =
        std::chrono::floor<std::chrono::milliseconds>(std::chrono::system_clock::now());
    for (int ms = 1; ms <= 2000; ++ms) {
      const auto at = from + std::chrono::milliseconds(ms);
      std::ofstream(state_dir / "traces" / std::format("trace-{:%Y%m%dT%H%M%S}Z.json", at))
          << "earlier";
    }
    ASSERT_EQ(ParseStatusCode(post("/llmp/v1/trace/start", "{}")), 200);
    resp = post("/llmp/v1/trace/stop", "{}");
    ASSERT_EQ(ParseStatusCode(resp), 200) << resp;
    auto again = llmp::base::json::Parse(body_of(resp));
    ASSERT_TRUE(again.has_value());
    const std::string second(again->root().find("file")->string());
    EXPECT_NE(ReadFile(state_dir / "traces" / second), "earlier");
    EXPECT_EQ(ParseStatusCode(get(std::format("/llmp/v1/trace/files/{}", second))), 200);
    std::size_t earlier = 0;
    for (const auto& entry : fs::directory_iterator(state_dir / "traces")) {
      if (entry.path().filename() != second && entry.path().filename() != file) {
        EXPECT_EQ(ReadFile(entry.path()), "earlier") << entry.path();
        ++earlier;
      }
    }
    EXPECT_EQ(earlier, 2000U);

    // The status lists every capture written (name, bytes, mtime), oldest
    // first by mtime (the last stop's last, whatever its `-2` name); a name
    // that is not a capture's is not listed.
    std::ofstream(state_dir / "traces" / "notes.txt") << "kept";
    resp = get("/llmp/v1/trace");
    ASSERT_EQ(ParseStatusCode(resp), 200) << resp;
    auto listed = llmp::base::json::Parse(body_of(resp));
    ASSERT_TRUE(listed.has_value());
    const auto files = listed->root().find("files");
    ASSERT_TRUE(files && files->is_array());
    ASSERT_EQ(files->size(), 2002U);
    EXPECT_EQ(files->at(0).find("name")->string(), file);
    EXPECT_EQ(files->at(files->size() - 1).find("name")->string(), second);
    bool second_listed = false;
    for (std::size_t i = 0; i < files->size(); ++i) {
      const auto f = files->at(i);
      if (i > 0) {
        EXPECT_LE(files->at(i - 1).find("mtime")->uint64(), f.find("mtime")->uint64());
      }
      EXPECT_EQ(f.find("bytes")->uint64(),
                fs::file_size(state_dir / "traces" / std::string(f.find("name")->string())));
      EXPECT_GT(f.find("mtime")->uint64().value_or(0), 0U);
      second_listed = second_listed || f.find("name")->string() == second;
    }
    EXPECT_TRUE(second_listed);

    // Delete: a capture by name (then 404), never a path or another file.
    const auto del = [&](std::string_view path) {
      return RawHttpExchange(
          port, std::format("DELETE {} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: "
                            "application/json\r\nContent-Length: 0\r\n\r\n",
                            path, port));
    };
    resp = del(std::format("/llmp/v1/trace/files/{}", second));
    ASSERT_EQ(ParseStatusCode(resp), 200) << resp;
    EXPECT_FALSE(fs::exists(state_dir / "traces" / second));
    EXPECT_EQ(ParseStatusCode(del(std::format("/llmp/v1/trace/files/{}", second))), 404);
    EXPECT_EQ(ParseStatusCode(get(std::format("/llmp/v1/trace/files/{}", second))), 404);
    EXPECT_EQ(ParseStatusCode(del("/llmp/v1/trace/files/notes.txt")), 400);
    EXPECT_EQ(ParseStatusCode(del("/llmp/v1/trace/files/..")), 400);
    EXPECT_EQ(ParseStatusCode(del("/llmp/v1/trace/files/trace-x/../../x.json")), 400);
    EXPECT_EQ(ParseStatusCode(del("/llmp/v1/trace/files/trace-%2e%2e%2fx.json")), 400);
    fs::create_directory(state_dir / "traces" / "trace-dir.json");
    EXPECT_EQ(ParseStatusCode(del("/llmp/v1/trace/files/trace-dir.json")), 409);
    EXPECT_TRUE(fs::is_directory(state_dir / "traces" / "trace-dir.json"));
    EXPECT_TRUE(fs::exists(state_dir / "traces" / "notes.txt"));
    // A delete is a mutating request: the D-064 guards apply.
    EXPECT_EQ(ParseStatusCode(RawHttpExchange(
                  port, std::format("DELETE /llmp/v1/trace/files/{} HTTP/1.1\r\nHost: "
                                    "127.0.0.1:{}\r\n\r\n",
                                    file, port))),
              415);
    EXPECT_EQ(ParseStatusCode(RawHttpExchange(
                  port, std::format("DELETE /llmp/v1/trace/files/{} HTTP/1.1\r\nHost: "
                                    "127.0.0.1:{}\r\nOrigin: http://evil.example\r\nContent-Type: "
                                    "application/json\r\nContent-Length: 0\r\n\r\n",
                                    file, port))),
              403);
    EXPECT_TRUE(fs::exists(state_dir / "traces" / file));
  }
  server.Stop();
}

// The node's routes (M6 D1, D-150): each forwarded to the runtime's driver
// by name with its body, its method checked first; the driver's refusals
// pass through; mutations keep D-064's JSON guard; no node, no routes.
TEST(ManagementServerTest, NodeRoutesForwardToTheDriverByName) {
  TempDir tmp("node");
  const fs::path installed_dir = tmp.path / "installed";
  fs::create_directories(installed_dir);
  llmp::management::JobRunnerConfig jcfg;
  jcfg.state_dir = tmp.path / "state";
  jcfg.installed_dir = installed_dir;
  jcfg.checkpoints_dir = tmp.path / "checkpoints";
  llmp::management::JobManager mgr(jcfg);
  llmp::management::ArtifactLeaseTracker leases;
  std::mutex asked_mutex;  // node routes are answered on workers
  std::vector<std::pair<std::string, std::string>> asked;
  // "status" waits for `release` once `hold` is set: the driver busy in a unit.
  std::mutex hold_mutex;
  std::condition_variable held;
  bool hold = false;
  bool holding = false;
  bool release = false;
  const auto start = [&](bool with_node) {
    llmp::management::ManagementServerConfig scfg;
    scfg.endpoints = {{.address = "127.0.0.1", .ipv6 = false, .port = 0}};
    scfg.installed_dir = installed_dir;
    if (with_node) {
      scfg.node = [&](std::string_view route,
                      std::string_view body) -> llmp::management::NodeReply {
        {
          const std::scoped_lock lock(asked_mutex);
          asked.emplace_back(route, body);
        }
        if (route == "status") {
          std::unique_lock lock(hold_mutex);
          if (hold) {
            holding = true;
            held.notify_all();
            held.wait(lock, [&] { return release; });
          }
        }
        if (route == "memory") {
          return std::unexpected(llmp::management::NodeRefusal{.status = 400, .message = "bad"});
        }
        return std::format("{{\"route\":\"{}\"}}\n", route);
      };
    }
    return std::make_unique<llmp::management::ManagementServer>(std::move(scfg), mgr, leases);
  };
  auto server = start(true);
  ASSERT_TRUE(server->Start().has_value());
  const std::uint16_t port = server->port();
  const auto get = [&](std::string_view path) {
    return RawHttpExchange(
        port, std::format("GET {} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n\r\n", path, port));
  };
  const auto post = [&](std::string_view path, std::string_view body) {
    return RawHttpExchange(port,
                           std::format("POST {} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: "
                                       "application/json\r\nContent-Length: {}\r\n\r\n{}",
                                       path, port, body.size(), body));
  };
  std::string resp = get("/llmp/v1/node/status");
  ASSERT_EQ(ParseStatusCode(resp), 200) << resp;
  EXPECT_NE(resp.find("{\"route\":\"status\"}"), std::string::npos);
  EXPECT_EQ(ParseStatusCode(get("/llmp/v1/node/evictions")), 200);
  resp = post("/llmp/v1/node/what-if", R"({"model":"a"})");
  EXPECT_EQ(ParseStatusCode(resp), 200) << resp;
  EXPECT_EQ(ParseStatusCode(post("/llmp/v1/node/priority", R"({"model":"a"})")), 200);
  // The driver's refusal, as it gave it.
  resp = post("/llmp/v1/node/memory", "{}");
  EXPECT_EQ(ParseStatusCode(resp), 400);
  EXPECT_NE(resp.find("bad"), std::string::npos);
  ASSERT_EQ(asked.size(), 5U);
  EXPECT_EQ(asked[2], (std::pair<std::string, std::string>("what-if", R"({"model":"a"})")));
  EXPECT_EQ(asked[4].first, "memory");
  // The method first, then nothing is asked.
  EXPECT_EQ(ParseStatusCode(post("/llmp/v1/node/status", "{}")), 405);
  EXPECT_EQ(ParseStatusCode(get("/llmp/v1/node/what-if")), 405);
  EXPECT_EQ(ParseStatusCode(get("/llmp/v1/node/priority")), 405);
  EXPECT_EQ(ParseStatusCode(get("/llmp/v1/node/nothing")), 404);
  EXPECT_EQ(ParseStatusCode(get("/llmp/v1/node/")), 404);
  // A mutation without D-064's JSON content type does no work.
  EXPECT_EQ(ParseStatusCode(RawHttpExchange(
                port, std::format("POST /llmp/v1/node/priority HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n"
                                  "Content-Length: 2\r\n\r\n{{}}",
                                  port))),
            415);
  EXPECT_EQ(ParseStatusCode(RawHttpExchange(
                port, std::format("GET /llmp/v1/node/status HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n"
                                  "Origin: http://example.com\r\n\r\n",
                                  port))),
            403);
  EXPECT_EQ(asked.size(), 5U);
  // Explicit warm jobs (M6 W2): the driver's queries by method and path.
  EXPECT_EQ(ParseStatusCode(post("/llmp/v1/node/warm", R"({"model":"a"})")), 200);
  EXPECT_EQ(ParseStatusCode(get("/llmp/v1/node/warm")), 200);
  EXPECT_EQ(ParseStatusCode(get("/llmp/v1/node/warm/warm-1")), 200);
  EXPECT_EQ(ParseStatusCode(post("/llmp/v1/node/warm/warm-1/cancel", "{}")), 200);
  EXPECT_EQ(ParseStatusCode(post("/llmp/v1/node/warm/warm-1/retry", "{}")), 200);
  ASSERT_EQ(asked.size(), 10U);
  EXPECT_EQ(asked[5], (std::pair<std::string, std::string>("warm", R"({"model":"a"})")));
  EXPECT_EQ(asked[6].first, "warm-jobs");
  EXPECT_EQ(asked[7].first, "warm-jobs/warm-1");
  EXPECT_EQ(asked[8].first, "warm-jobs/warm-1/cancel");
  EXPECT_EQ(asked[9].first, "warm-jobs/warm-1/retry");
  // Wrong methods, actions and ids ask nothing.
  EXPECT_EQ(ParseStatusCode(post("/llmp/v1/node/warm/warm-1", "{}")), 405);
  EXPECT_EQ(ParseStatusCode(get("/llmp/v1/node/warm/warm-1/cancel")), 405);
  EXPECT_EQ(ParseStatusCode(post("/llmp/v1/node/warm/warm-1/pause", "{}")), 404);
  EXPECT_EQ(ParseStatusCode(get("/llmp/v1/node/warm/")), 400);
  EXPECT_EQ(ParseStatusCode(get("/llmp/v1/node/warm/a%2Fb")), 400);
  EXPECT_EQ(ParseStatusCode(RawHttpExchange(
                port, std::format("DELETE /llmp/v1/node/warm HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n"
                                  "Content-Type: application/json\r\nContent-Length: 0\r\n\r\n",
                                  port))),
            405);
  EXPECT_EQ(asked.size(), 10U);
  // A query waiting for the driver holds up no other route: it runs on a
  // worker of its own, answered when the driver is.
  {
    const std::scoped_lock lock(hold_mutex);
    hold = true;
  }
  std::string waited;
  std::thread waiting([&] { waited = get("/llmp/v1/node/status"); });
  {
    std::unique_lock lock(hold_mutex);
    held.wait(lock, [&] { return holding; });
  }
  EXPECT_EQ(ParseStatusCode(get("/llmp/v1/node/evictions")), 200);
  EXPECT_EQ(ParseStatusCode(get("/llmp/v1/node/nothing")), 404);
  {
    const std::scoped_lock lock(hold_mutex);
    release = true;
  }
  held.notify_all();
  waiting.join();
  EXPECT_EQ(ParseStatusCode(waited), 200) << waited;
  server->Stop();
  server.reset();

  // No node (a runtime without the chat route's driver): no node routes.
  server = start(false);
  ASSERT_TRUE(server->Start().has_value());
  const std::uint16_t bare = server->port();
  EXPECT_EQ(ParseStatusCode(RawHttpExchange(
                bare, std::format("GET /llmp/v1/node/status HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n\r\n",
                                  bare))),
            404);
  server->Stop();
}

TEST(ManagementInstallTest, ConfiguredArtifactLeasesBlockRemoval) {
  TempDir tmp("configured-leases");
  const fs::path installed_dir = tmp.path / "installed";
  const std::string target_id(64, '1');
  const std::string drafter_id(64, '2');
  const std::string encoder_id(64, '3');
  const std::string comp_id(64, '4');

  for (const auto& id : {target_id, drafter_id, encoder_id, comp_id}) {
    WriteFile(installed_dir / id / "manifest.json", std::format("{{\"id\":\"{}\"}}", id));
  }

  llmp::config::ModelEntry m1;
  m1.name = "chat-model";
  m1.artifact = target_id;
  m1.drafter = drafter_id;
  m1.encoders = {encoder_id};

  llmp::config::ModelEntry m2;
  m2.name = "image-model";
  m2.composition = comp_id;

  std::vector<llmp::config::ModelEntry> models = {m1, m2};
  llmp::management::ArtifactLeaseTracker leases;
  auto held = llmp::management::AcquireConfiguredArtifactLeases(models, leases);
  ASSERT_TRUE(held.has_value()) << held.error();
  EXPECT_EQ(held->size(), 4U);

  for (const auto& id : {target_id, drafter_id, encoder_id, comp_id}) {
    EXPECT_EQ(leases.ActiveLeases(id), 1U);
    auto removed = llmp::management::RemoveArtifactQuiesced(installed_dir, id, leases,
                                                            std::chrono::milliseconds(50));
    EXPECT_FALSE(removed.has_value());
    EXPECT_NE(removed.error().find("quiescence"), std::string::npos);
    EXPECT_TRUE(fs::is_directory(installed_dir / id));
  }

  // Releasing leases unblocks removal.
  held->clear();
  for (const auto& id : {target_id, drafter_id, encoder_id, comp_id}) {
    EXPECT_EQ(leases.ActiveLeases(id), 0U);
    auto removed = llmp::management::RemoveArtifactQuiesced(installed_dir, id, leases,
                                                            std::chrono::milliseconds(50));
    EXPECT_TRUE(removed.has_value()) << removed.error();
    EXPECT_FALSE(fs::exists(installed_dir / id));
  }
}

// -----------------------------------------------------------------------------
// 6. External Review Regressions (#1, #2, #3, #9, #10, #11, #12)
// -----------------------------------------------------------------------------

TEST(QuiescenceRemovalTest, DependencyScanSurvivesInterveningArtifactsAndRefusesCorruptManifest) {
  TempDir tmp("dep-scan-r1");
  const fs::path store = tmp.path / "installed";
  const std::string target_id(64, '1');
  const std::string comp_id(64, '9');

  WriteFile(store / target_id / "manifest.json",
            std::format("{{\"id\":\"{}\",\"format_version\":1}}", target_id));
  // Create several unrelated ordinary artifacts (manifest.json only, no composition.json)
  // so regardless of directory iteration order, ENOENT on composition.json is encountered
  // before the dependent composition.
  for (char ch : {'2', '3', '4', '5', 'a', 'b', 'c', 'd'}) {
    const std::string unrelated_id(64, ch);
    WriteFile(store / unrelated_id / "manifest.json",
              std::format("{{\"id\":\"{}\",\"format_version\":1}}", unrelated_id));
  }
  WriteFile(store / comp_id / "manifest.json",
            std::format("{{\"id\":\"{}\",\"format\":\"llmp-composition\","
                        "\"components\":[{{\"role\":\"lm\",\"artifact\":\"{}\"}}]}}",
                        comp_id, target_id));

  llmp::management::ArtifactLeaseTracker leases;
  auto blocked = llmp::management::RemoveArtifactQuiesced(store, target_id, leases,
                                                          std::chrono::milliseconds(50));
  ASSERT_FALSE(blocked.has_value());
  EXPECT_NE(blocked.error().find(comp_id), std::string::npos);
  EXPECT_TRUE(fs::is_directory(store / target_id));

  // Remove the composition, then corrupt one unrelated manifest: deletion must
  // still be refused because dependency verification cannot complete.
  ASSERT_TRUE(llmp::management::RemoveArtifactQuiesced(store, comp_id, leases,
                                                       std::chrono::milliseconds(50))
                  .has_value());
  const std::string corrupt_id(64, 'e');
  WriteFile(store / corrupt_id / "manifest.json", "{not valid json");
  auto refused_corrupt = llmp::management::RemoveArtifactQuiesced(store, target_id, leases,
                                                                  std::chrono::milliseconds(50));
  ASSERT_FALSE(refused_corrupt.has_value());
  EXPECT_NE(refused_corrupt.error().find("corrupt"), std::string::npos);
  EXPECT_TRUE(fs::is_directory(store / target_id));
  fs::remove_all(store / corrupt_id);

  // A symlinked store entry must also fail closed rather than being skipped.
  const std::string link_id(64, 'f');
  const fs::path external_comp = tmp.path / "external-comp";
  WriteFile(
      external_comp / "manifest.json",
      std::format("{{\"id\":\"{}\",\"components\":[{{\"role\":\"lm\",\"artifact\":\"{}\"}}]}}",
                  link_id, target_id));
  fs::create_directory_symlink(external_comp, store / link_id);
  auto refused_symlink = llmp::management::RemoveArtifactQuiesced(store, target_id, leases,
                                                                  std::chrono::milliseconds(50));
  ASSERT_FALSE(refused_symlink.has_value());
  EXPECT_NE(refused_symlink.error().find("symlink"), std::string::npos);
  EXPECT_TRUE(fs::is_directory(store / target_id));
}

TEST(ManagementInstallTest, ConfiguredCompositionLeasesComponentArtifacts) {
  TempDir tmp("comp-leases-r1");
  const fs::path installed_dir = tmp.path / "installed";
  const std::string comp_id(64, 'a');
  const std::string part_a(64, 'b');
  const std::string part_b(64, 'c');

  WriteFile(installed_dir / part_a / "manifest.json",
            std::format("{{\"id\":\"{}\",\"format_version\":1}}", part_a));
  WriteFile(installed_dir / part_b / "manifest.json",
            std::format("{{\"id\":\"{}\",\"format_version\":1}}", part_b));
  WriteFile(installed_dir / comp_id / "manifest.json",
            std::format("{{\"id\":\"{}\",\"format\":\"llmp-composition\","
                        "\"components\":[{{\"role\":\"lm\",\"artifact\":\"{}\"}},"
                        "{{\"role\":\"vae\",\"artifact\":\"{}\"}}]}}",
                        comp_id, part_a, part_b));

  llmp::config::ModelEntry m;
  m.name = "composed-model";
  m.composition = comp_id;
  std::vector<llmp::config::ModelEntry> models = {m};

  llmp::management::ArtifactLeaseTracker leases;
  auto held = llmp::management::AcquireConfiguredArtifactLeases(models, leases, installed_dir);
  ASSERT_TRUE(held.has_value()) << held.error();
  EXPECT_EQ(leases.ActiveLeases(comp_id), 1U);
  EXPECT_EQ(leases.ActiveLeases(part_a), 1U);
  EXPECT_EQ(leases.ActiveLeases(part_b), 1U);

  auto rm_a = llmp::management::RemoveArtifactQuiesced(installed_dir, part_a, leases,
                                                       std::chrono::milliseconds(40));
  ASSERT_FALSE(rm_a.has_value());
  EXPECT_TRUE(fs::is_directory(installed_dir / part_a));
}

TEST(JobManagerTest, PersistFailureWithFinishedWorkerDoesNotTerminate) {
  TempDir tmp("persist-fail-r1");
  const fs::path state_dir = tmp.path / "state";
  const fs::path installed_dir = tmp.path / "installed";
  const fs::path ckpt_dir = tmp.path / "checkpoints";
  fs::create_directories(ckpt_dir / "model-a");

  llmp::management::JobManager mgr(
      {.state_dir = state_dir,
       .installed_dir = installed_dir,
       .checkpoints_dir = ckpt_dir,
       .long_term_dir = std::nullopt,
       .jobs_cgroup_root = std::nullopt,
       .enforce_source_confinement = true},
      [](llmp::management::JobExecutionContext&) {
        return llmp::management::JobExecutionResult{.result_artifact_id = std::string(64, 'a')};
      });

  // Finish job 1 so its worker thread sits joinable in finished_workers_
  // (do not call WaitAll, which drains finished_workers_).
  auto j1 = mgr.SubmitImportJob(ckpt_dir / "model-a", "m1");
  ASSERT_TRUE(j1.has_value()) << j1.error();
  for (int i = 0; i < 100; ++i) {
    auto rec = mgr.GetJob(j1->id);
    if (rec && rec->status == llmp::management::JobStatus::kSucceeded) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  // Brief pause so RunWorker moves its thread into finished_workers_.
  std::this_thread::sleep_for(std::chrono::milliseconds(30));

  // Replace state/jobs with a regular file so the next PersistLocked fails.
  const fs::path jobs_dir = state_dir / "jobs";
  fs::remove_all(jobs_dir);
  WriteFile(jobs_dir, "not-a-directory");

  // Must return an error cleanly rather than calling std::terminate.
  auto j2 = mgr.SubmitImportJob(ckpt_dir / "model-a", "m2");
  EXPECT_FALSE(j2.has_value());
}

TEST(JobManagerTest, PublicationGrantSerializesCancelAndDelete) {
  TempDir tmp("grant-barrier-r1");
  const fs::path state_dir = tmp.path / "state";
  const fs::path installed_dir = tmp.path / "installed";
  const fs::path ckpt_dir = tmp.path / "checkpoints";
  fs::create_directories(ckpt_dir / "src");

  const std::string art_before(64, '1');
  const std::string art_after(64, '2');
  const std::string art_del(64, '3');

  llmp::management::ArtifactLeaseTracker leases;
  std::atomic<bool> worker_at_barrier{false};
  std::atomic<bool> release_barrier{false};
  std::atomic<bool> second_grant_succeeded{false};

  llmp::management::JobManager mgr(
      {.state_dir = state_dir,
       .installed_dir = installed_dir,
       .checkpoints_dir = ckpt_dir,
       .long_term_dir = std::nullopt,
       .jobs_cgroup_root = std::nullopt,
       .enforce_source_confinement = true,
       .leases = &leases},
      [&](llmp::management::JobExecutionContext& ctx)
          -> std::expected<llmp::management::JobExecutionResult, std::string> {
        if (ctx.record.conflict_key == "cancel-before-grant") {
          worker_at_barrier.store(true);
          while (!release_barrier.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
          }
          auto granted = ctx.request_publish_grant(art_before, {});
          if (!granted) {
            return std::unexpected(granted.error());
          }
          WriteFile(installed_dir / art_before / "manifest.json",
                    std::format("{{\"id\":\"{}\"}}", art_before));
          return llmp::management::JobExecutionResult{.result_artifact_id = art_before};
        }
        if (ctx.record.conflict_key == "cancel-after-grant") {
          auto granted = ctx.request_publish_grant(art_after, {});
          if (!granted) return std::unexpected(granted.error());
          // Multi-component jobs may acquire additional grants within the same job.
          auto second = ctx.request_publish_grant(art_after, {});
          second_grant_succeeded.store(second.has_value());
          worker_at_barrier.store(true);
          while (!release_barrier.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
          }
          WriteFile(installed_dir / art_after / "manifest.json",
                    std::format("{{\"id\":\"{}\"}}", art_after));
          return llmp::management::JobExecutionResult{.result_artifact_id = art_after};
        }
        if (ctx.record.conflict_key == "delete-race") {
          auto granted = ctx.request_publish_grant(art_del, {});
          if (!granted) return std::unexpected(granted.error());
          worker_at_barrier.store(true);
          while (!release_barrier.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
          }
          WriteFile(installed_dir / art_del / "manifest.json",
                    std::format("{{\"id\":\"{}\"}}", art_del));
          return llmp::management::JobExecutionResult{.result_artifact_id = art_del};
        }
        return std::unexpected("unexpected key");
      });

  // 1. Cancel BEFORE grant -> grant denied, job cancelled, no artifact published.
  {
    worker_at_barrier.store(false);
    release_barrier.store(false);
    auto j = mgr.SubmitImportJob(ckpt_dir / "src", "cancel-before-grant");
    ASSERT_TRUE(j.has_value());
    while (!worker_at_barrier.load()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    auto cancelled = mgr.CancelJob(j->id);
    ASSERT_TRUE(cancelled.has_value());
    EXPECT_EQ(cancelled->status, llmp::management::JobStatus::kCancelled);
    release_barrier.store(true);
    mgr.WaitAll();
    auto final_rec = mgr.GetJob(j->id);
    ASSERT_TRUE(final_rec.has_value());
    EXPECT_EQ(final_rec->status, llmp::management::JobStatus::kCancelled);
    EXPECT_FALSE(fs::exists(installed_dir / art_before));
  }

  // 2. Cancel AFTER grant -> CancelJob returns immediately without blocking
  //    (phase `cancelling`) and the worker settles to `succeeded` once its
  //    already-granted final artifact finishes without needing further grants.
  {
    worker_at_barrier.store(false);
    release_barrier.store(false);
    second_grant_succeeded.store(false);
    auto j = mgr.SubmitImportJob(ckpt_dir / "src", "cancel-after-grant");
    ASSERT_TRUE(j.has_value());
    while (!worker_at_barrier.load()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    EXPECT_TRUE(second_grant_succeeded.load());

    auto cancel_result = mgr.CancelJob(j->id);
    ASSERT_TRUE(cancel_result.has_value()) << cancel_result.error();
    EXPECT_EQ(cancel_result->status, llmp::management::JobStatus::kRunning);
    EXPECT_EQ(cancel_result->progress.phase, "cancelling");

    release_barrier.store(true);
    mgr.WaitAll();

    auto final_rec = mgr.GetJob(j->id);
    ASSERT_TRUE(final_rec.has_value());
    EXPECT_EQ(final_rec->status, llmp::management::JobStatus::kSucceeded);
    EXPECT_EQ(final_rec->result_artifact_id, art_after);
    EXPECT_TRUE(fs::is_directory(installed_dir / art_after));
  }

  // 3. DELETE cannot race with an in-flight publish of the same ID, and an
  //    in-progress DELETE blocks a new publication grant for that ID.
  {
    WriteFile(installed_dir / art_del / "manifest.json", std::format("{{\"id\":\"{}\"}}", art_del));
    worker_at_barrier.store(false);
    release_barrier.store(false);
    auto j = mgr.SubmitImportJob(ckpt_dir / "src", "delete-race");
    ASSERT_TRUE(j.has_value());
    while (!worker_at_barrier.load()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    // While publish is in flight after grant, DELETE must time out waiting on the publish lease.
    auto rm_during = llmp::management::RemoveArtifactQuiesced(installed_dir, art_del, leases,
                                                              std::chrono::milliseconds(40));
    EXPECT_FALSE(rm_during.has_value());
    release_barrier.store(true);
    mgr.WaitAll();

    // Conversely, while removal holds the draining gate, a new import grant for art_del is denied.
    ASSERT_TRUE(
        leases.BeginRemovalAndWaitQuiescence(art_del, std::chrono::milliseconds(50)).has_value());
    auto j2 = mgr.SubmitImportJob(ckpt_dir / "src", "delete-race");
    ASSERT_TRUE(j2.has_value());
    mgr.WaitAll();
    auto j2_done = mgr.GetJob(j2->id);
    ASSERT_TRUE(j2_done.has_value());
    EXPECT_EQ(j2_done->status, llmp::management::JobStatus::kFailed);
    leases.FinishRemoval(art_del);
  }
}

TEST(HfInstallTest, MultiQuantGgufInstallSelectsConcreteFile) {
  TempDir tmp("multi-quant-r1");
  const fs::path archive_root = tmp.path / "archive";
  const fs::path installed_dir = tmp.path / "installed";
  fs::create_directories(archive_root);
  fs::create_directories(installed_dir);

  const std::string repo = "org/multi-quant";
  const std::string commit(40, 'a');
  const std::string cfg_bytes = "{\"model_type\":\"demo\"}\n";
  const std::string q4_bytes(4096, '4');
  const std::string q8_bytes(4096, '8');

  MockHubServer hub(
      repo, commit,
      {{"config.json",
        {.content = cfg_bytes, .lfs = false, .advertised_sha256 = {}, .send_corrupt_body = false}},
       {"demo-Q4_K_M.gguf",
        {.content = q4_bytes, .lfs = true, .advertised_sha256 = {}, .send_corrupt_body = false}},
       {"demo-Q8_0.gguf",
        {.content = q8_bytes, .lfs = true, .advertised_sha256 = {}, .send_corrupt_body = false}}});
  const std::uint16_t port = hub.Start();

  // 1. --quant Q4_K_M when Q8_0 is absent: resolves to demo-Q4_K_M.gguf.
  llmp::install::ArchiveInstallRequest req;
  req.repo = repo;
  req.revision = "main";
  req.archive_root = archive_root;
  req.installed_store = installed_dir;
  req.quant_filter = "Q4_K_M";
  req.init_root = true;
  req.client_options.endpoint = std::format("http://127.0.0.1:{}", port);

  auto res1 = llmp::install::InstallToArchive(req);
  ASSERT_TRUE(res1.has_value()) << res1.error();
  EXPECT_EQ(res1->import_source, res1->revision_dir / "demo-Q4_K_M.gguf");
  auto arch1 = llmp::import::FindArchiveInput(res1->import_source);
  ASSERT_TRUE(arch1.has_value() && arch1->has_value());
  auto sel1 = llmp::import::SelectArchiveSource(**arch1, res1->import_source);
  ASSERT_TRUE(sel1.has_value()) << sel1.error().ToString();
  EXPECT_EQ(*sel1, res1->revision_dir / "demo-Q4_K_M.gguf");

  // 2. Also download Q8_0 so BOTH variants are cached on disk, then re-run --quant Q4_K_M.
  req.quant_filter = "Q8_0";
  auto res_q8 = llmp::install::InstallToArchive(req);
  ASSERT_TRUE(res_q8.has_value()) << res_q8.error();
  EXPECT_EQ(res_q8->import_source, res_q8->revision_dir / "demo-Q8_0.gguf");

  req.quant_filter = "Q4_K_M";
  auto res2 = llmp::install::InstallToArchive(req);
  ASSERT_TRUE(res2.has_value()) << res2.error();
  EXPECT_EQ(res2->files_downloaded, 0U);
  EXPECT_GE(res2->files_reused, 1U);
  EXPECT_EQ(res2->import_source, res2->revision_dir / "demo-Q4_K_M.gguf");
  auto arch2 = llmp::import::FindArchiveInput(res2->import_source);
  ASSERT_TRUE(arch2.has_value() && arch2->has_value());
  auto sel2 = llmp::import::SelectArchiveSource(**arch2, res2->import_source);
  ASSERT_TRUE(sel2.has_value()) << sel2.error().ToString();
  EXPECT_EQ(*sel2, res2->revision_dir / "demo-Q4_K_M.gguf");

  hub.Stop();
}

TEST(HfInstallTest, ArchiveOnlyRerunPreservesProvenanceMetadata) {
  TempDir tmp("provenance-r1");
  const fs::path archive_root = tmp.path / "archive";
  const fs::path installed_dir = tmp.path / "installed";
  fs::create_directories(archive_root);
  fs::create_directories(installed_dir);

  const std::string repo = "org/prov-model";
  const std::string commit(40, 'd');
  const std::string gguf_bytes(2048, 'P');
  const std::string gguf_sha = Sha256Hex(gguf_bytes);

  MockHubServer hub(repo, commit,
                    {{"prov-Q4_K_M.gguf",
                      {.content = gguf_bytes,
                       .lfs = true,
                       .advertised_sha256 = gguf_sha,
                       .send_corrupt_body = false}}});
  const std::uint16_t port = hub.Start();

  // Seed archive root, downloaded file, and populated manifest with prior fetch
  // host, hub.base_models, and variants[].detected.
  WriteFile(archive_root / "llmp-archive-root.json",
            "{\"format\":\"llmp-archive-root\",\"format_version\":1}\n");
  const fs::path rev_dir = archive_root / "hf" / (repo + "@" + commit);
  WriteFile(rev_dir / "prov-Q4_K_M.gguf", gguf_bytes);
  const std::string seeded_manifest = std::format(
      "{{\"archived\":\"2026-01-01T00:00:00Z\",\"commit\":\"{}\","
      "\"files\":[{{\"fetched\":{{\"host\":\"original-host\",\"time\":\"2026-01-01T00:00:00Z\","
      "\"tool\":\"llmp-archive/0\",\"via\":\"hub\"}},\"git_oid\":\"{}\",\"lfs\":true,"
      "\"path\":\"prov-Q4_K_M.gguf\",\"present\":true,\"sha256\":\"{}\",\"size\":{}}}],"
      "\"format\":\"llmp-archive-checkpoint\",\"format_version\":1,"
      "\"hub\":{{\"base_models\":[\"meta-llama/Llama-3-8B\"],\"gated\":false,"
      "\"last_modified\":null,\"library_name\":null,\"license\":null,\"pipeline_tag\":null,"
      "\"private\":false,\"requested\":\"main\",\"tags\":[]}},"
      "\"origin\":\"hf\",\"repo\":\"{}\",\"updated\":\"2026-01-01T00:00:00Z\","
      "\"variants\":[{{\"bytes\":{},\"detected\":{{\"arch\":\"llama\",\"quant\":\"Q4_K_M\"}},"
      "\"files\":[\"prov-Q4_K_M.gguf\"],\"id\":\"prov-Q4_K_M\",\"present\":true,"
      "\"role\":\"weights\"}}]}}\n",
      commit, gguf_sha, gguf_sha, gguf_bytes.size(), repo, gguf_bytes.size());
  WriteFile(rev_dir / "llmp-archive.json", seeded_manifest);

  llmp::install::ArchiveInstallRequest req;
  req.repo = repo;
  req.revision = "main";
  req.archive_root = archive_root;
  req.installed_store = installed_dir;
  req.client_options.endpoint = std::format("http://127.0.0.1:{}", port);

  auto res = llmp::install::InstallToArchive(req);
  ASSERT_TRUE(res.has_value()) << res.error();
  EXPECT_EQ(res->files_downloaded, 0U);
  EXPECT_EQ(res->files_reused, 1U);

  const std::string updated = ReadFile(rev_dir / "llmp-archive.json");
  auto doc = llmp::base::json::Parse(updated);
  ASSERT_TRUE(doc.has_value());
  const auto files = doc->root().find("files");
  ASSERT_TRUE(files && files->is_array() && files->size() == 1);
  const auto fetched = files->at(0).find("fetched");
  ASSERT_TRUE(fetched && fetched->is_object());
  ASSERT_TRUE(fetched->find("host") && fetched->find("host")->string() == "original-host");
  ASSERT_TRUE(fetched->find("time") && fetched->find("time")->string() == "2026-01-01T00:00:00Z");

  const auto hub_obj = doc->root().find("hub");
  ASSERT_TRUE(hub_obj && hub_obj->is_object());
  const auto bm = hub_obj->find("base_models");
  ASSERT_TRUE(bm && bm->is_array() && bm->size() == 1);
  EXPECT_EQ(bm->at(0).string(), "meta-llama/Llama-3-8B");

  const auto vars = doc->root().find("variants");
  ASSERT_TRUE(vars && vars->is_array() && vars->size() == 1);
  const auto det = vars->at(0).find("detected");
  ASSERT_TRUE(det && det->is_object());
  ASSERT_TRUE(det->find("arch") && det->find("arch")->string() == "llama");
  ASSERT_TRUE(det->find("quant") && det->find("quant")->string() == "Q4_K_M");

  hub.Stop();
}

TEST(JobManagerTest, RetryUsesDistinctCgroupAttemptNamesAndRemovesDrainedCgroup) {
  EXPECT_EQ(llmp::management::CgroupAttemptName("job-abcd1234", 0), "job-abcd1234-a1");
  EXPECT_EQ(llmp::management::CgroupAttemptName("job-abcd1234", 1), "job-abcd1234-a2");
  EXPECT_NE(llmp::management::CgroupAttemptName("job-abcd1234", 0),
            llmp::management::CgroupAttemptName("job-abcd1234", 1));

  TempDir tmp("cgroup-cleanup-r1");
  const fs::path populated_cg = tmp.path / "job-1-a1";
  WriteFile(populated_cg / "cgroup.events", "populated 1\nfrozen 0\n");
  auto rm_pop = llmp::platform::RemoveCgroup(populated_cg);
  EXPECT_FALSE(rm_pop.has_value());
  EXPECT_TRUE(fs::is_directory(populated_cg));

  const fs::path drained_cg = tmp.path / "job-1-a2";
  fs::create_directories(drained_cg);
  auto rm_drained = llmp::platform::RemoveCgroup(drained_cg);
  EXPECT_TRUE(rm_drained.has_value()) << rm_drained.error();
  EXPECT_FALSE(fs::exists(drained_cg));
}

TEST(ManagementInstallTest, NonSystemdArchiveImportPassesNoArchiveEventAndPreservesSuccess) {
  TempDir tmp("ro-archive-r1");
  const fs::path state_dir = tmp.path / "state";
  const fs::path installed_dir = tmp.path / "installed";
  const fs::path archive_root = tmp.path / "archive";
  fs::create_directories(state_dir);
  fs::create_directories(installed_dir);
  fs::create_directories(archive_root);

  WriteFile(archive_root / "llmp-archive-root.json",
            "{\"format\":\"llmp-archive-root\",\"format_version\":1}\n");
  const std::string commit(40, 'e');
  const fs::path rev_dir = archive_root / "hf" / ("org/demo@" + commit);
  const fs::path gguf_path = rev_dir / "demo-Q4_K_M.gguf";
  const std::string gguf_bytes = "not-a-real-gguf";
  WriteFile(gguf_path, gguf_bytes);
  WriteFile(
      rev_dir / "llmp-archive.json",
      std::format("{{\"archived\":\"2026-01-01T00:00:00Z\",\"commit\":\"{}\","
                  "\"files\":[{{\"git_oid\":\"{}\",\"lfs\":true,\"path\":\"demo-Q4_K_M.gguf\","
                  "\"present\":true,\"sha256\":\"{}\",\"size\":{}}}],"
                  "\"format\":\"llmp-archive-checkpoint\",\"format_version\":1,"
                  "\"hub\":{{\"base_models\":[],\"gated\":false,\"last_modified\":null,"
                  "\"library_name\":null,\"license\":null,\"pipeline_tag\":null,"
                  "\"private\":false,\"requested\":\"main\",\"tags\":[]}},"
                  "\"origin\":\"hf\",\"repo\":\"org/demo\",\"updated\":\"2026-01-01T00:00:00Z\","
                  "\"variants\":[{{\"bytes\":{},\"files\":[\"demo-Q4_K_M.gguf\"],"
                  "\"id\":\"demo-Q4_K_M\",\"present\":true,\"role\":\"weights\"}}]}}\n",
                  commit, std::string(40, 'f'), Sha256Hex(gguf_bytes), gguf_bytes.size(),
                  gguf_bytes.size()));

  const std::string expected_id(64, '7');
  const fs::path helper = tmp.path / "mock-llmp-archive";
  // Verify --no-archive-event is passed and request publication grant over inherited pipes.
  WriteFile(
      helper,
      std::format(
          "#!/bin/sh\n"
          "case \" $* \" in\n"
          "  *\" --no-archive-event \"*) ;;\n"
          "  *) echo \"missing --no-archive-event\" >&2; exit 2 ;;\n"
          "esac\n"
          "if [ -n \"$LLMP_PUBLISH_GRANT_REQ_FD\" ] && [ -n \"$LLMP_PUBLISH_GRANT_REP_FD\" ]; "
          "then\n"
          "  printf 'GRANT {}\\n' >&\"$LLMP_PUBLISH_GRANT_REQ_FD\"\n"
          "  IFS= read -r reply <&\"$LLMP_PUBLISH_GRANT_REP_FD\"\n"
          "  if [ \"$reply\" != \"OK\" ]; then echo \"grant denied: $reply\" >&2; exit 3; fi\n"
          "fi\n"
          "echo \"published {}\"\n"
          "exit 0\n",
          expected_id, expected_id));
  ASSERT_EQ(::chmod(helper.c_str(), 0755), 0);

  std::optional<std::string> prev_env;
  if (const char* old = std::getenv("LLMP_CLI_PROGRAM")) prev_env = old;
  ::setenv("LLMP_CLI_PROGRAM", helper.c_str(), 1);
  struct RestoreEnv {
    std::optional<std::string> prev;
    ~RestoreEnv() {
      if (prev) {
        ::setenv("LLMP_CLI_PROGRAM", prev->c_str(), 1);
      } else {
        ::unsetenv("LLMP_CLI_PROGRAM");
      }
    }
  } restore{prev_env};

  // Make archive_root read-only so parent catalog event recording fails, and
  // verify JobManager still preserves kSucceeded and result_artifact_id.
  ASSERT_EQ(::chmod(archive_root.c_str(), 0555), 0);
  struct RestoreMode {
    fs::path p;
    ~RestoreMode() { (void)::chmod(p.c_str(), 0755); }
  } restore_mode{archive_root};

  llmp::management::ArtifactLeaseTracker leases;
  llmp::management::JobRunnerConfig cfg;
  cfg.state_dir = state_dir;
  cfg.installed_dir = installed_dir;
  cfg.checkpoints_dir = archive_root;
  cfg.jobs_cgroup_root = std::nullopt;
  cfg.leases = &leases;

  llmp::management::JobManager mgr(cfg);
  auto submitted = mgr.SubmitImportJob(gguf_path);
  ASSERT_TRUE(submitted.has_value()) << submitted.error();
  mgr.WaitAll();

  auto done = mgr.GetJob(submitted->id);
  ASSERT_TRUE(done.has_value());
  EXPECT_EQ(done->status, llmp::management::JobStatus::kSucceeded) << done->error;
  EXPECT_EQ(done->result_artifact_id, expected_id);
  EXPECT_TRUE(done->publication_granted);
}

// -----------------------------------------------------------------------------
// 7. Re-Review Regressions (#2, #3, #6, #7)
// -----------------------------------------------------------------------------

TEST(JobManagerTest, MultiComponentGrantFirstInstallAndReuse) {
  TempDir tmp("multi-grant-r4");
  const fs::path state_dir = tmp.path / "state";
  const fs::path installed_dir = tmp.path / "installed";
  const fs::path ckpt_dir = tmp.path / "checkpoints";
  fs::create_directories(ckpt_dir / "src");

  const std::string comp1_id(64, '1');
  const std::string comp2_id(64, '2');

  llmp::management::ArtifactLeaseTracker leases;
  std::atomic<bool> comp1_granted{false};
  std::atomic<bool> release_comp2{false};
  std::atomic<int> reuse_grant_calls{0};
  std::string first_comp_id;

  llmp::management::JobManager mgr(
      {.state_dir = state_dir,
       .installed_dir = installed_dir,
       .checkpoints_dir = ckpt_dir,
       .long_term_dir = std::nullopt,
       .jobs_cgroup_root = std::nullopt,
       .enforce_source_confinement = true,
       .leases = &leases},
      [&](llmp::management::JobExecutionContext& ctx)
          -> std::expected<llmp::management::JobExecutionResult, std::string> {
        if (ctx.record.conflict_key == "first-install") {
          // 1. Grant + publish component 1.
          if (auto g1 = ctx.request_publish_grant(comp1_id, {}); !g1) {
            return std::unexpected(g1.error());
          }
          WriteFile(installed_dir / comp1_id / "manifest.json",
                    std::format("{{\"id\":\"{}\",\"format_version\":1}}", comp1_id));
          comp1_granted.store(true);
          while (!release_comp2.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
          }

          // 2. Grant + publish component 2 in the SAME job.
          if (auto g2 = ctx.request_publish_grant(comp2_id, {}); !g2) {
            return std::unexpected(g2.error());
          }
          WriteFile(installed_dir / comp2_id / "manifest.json",
                    std::format("{{\"id\":\"{}\",\"format_version\":1}}", comp2_id));

          // 3. Publish final composition via WriteComposition with the job's grant hook.
          auto comp = llmp::import::WriteComposition({
              .store = installed_dir,
              .lock = nullptr,
              .build = "test",
              .architecture = "DemoPipeline",
              .components = {{.role = "decoder", .artifact = comp2_id, .architecture = "Dec"},
                             {.role = "encoder", .artifact = comp1_id, .architecture = "Enc"}},
              .files = {},
              .expected = {},
              .spec = std::nullopt,
              .variant = "",
              .publish_grant = [&](std::string_view id, std::span<const std::string> refs)
                  -> std::expected<void, llmp::import::Error> {
                if (auto g = ctx.request_publish_grant(id, refs); !g) {
                  return std::unexpected(
                      llmp::import::Error{.rule = llmp::import::Rule::kIo, .reason = g.error()});
                }
                return {};
              },
          });
          if (!comp) return std::unexpected(comp.error().ToString());
          first_comp_id = comp->id;
          return llmp::management::JobExecutionResult{.result_artifact_id = comp->id};
        }

        // Reuse run: WriteComposition should detect identical existing composition
        // and reuse it without invoking publish_grant.
        auto comp = llmp::import::WriteComposition({
            .store = installed_dir,
            .lock = nullptr,
            .build = "test",
            .architecture = "DemoPipeline",
            .components = {{.role = "decoder", .artifact = comp2_id, .architecture = "Dec"},
                           {.role = "encoder", .artifact = comp1_id, .architecture = "Enc"}},
            .files = {},
            .expected = {},
            .spec = std::nullopt,
            .variant = "",
            .publish_grant = [&](std::string_view, std::span<const std::string>)
                -> std::expected<void, llmp::import::Error> {
              reuse_grant_calls.fetch_add(1);
              return {};
            },
        });
        if (!comp) return std::unexpected(comp.error().ToString());
        EXPECT_TRUE(comp->reused);
        return llmp::management::JobExecutionResult{.result_artifact_id = comp->id};
      });

  auto j1 = mgr.SubmitImportJob(ckpt_dir / "src", "first-install");
  ASSERT_TRUE(j1.has_value()) << j1.error();
  while (!comp1_granted.load()) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  // Component 1's publish lease MUST stay held until the whole job finishes,
  // blocking any concurrent DELETE while the composition is still being built.
  EXPECT_EQ(leases.ActiveLeases(comp1_id), 1U);
  auto rm_blocked = llmp::management::RemoveArtifactQuiesced(installed_dir, comp1_id, leases,
                                                             std::chrono::milliseconds(40));
  EXPECT_FALSE(rm_blocked.has_value());
  EXPECT_TRUE(fs::is_directory(installed_dir / comp1_id));

  release_comp2.store(true);
  mgr.WaitAll();

  auto j1_done = mgr.GetJob(j1->id);
  ASSERT_TRUE(j1_done.has_value());
  EXPECT_EQ(j1_done->status, llmp::management::JobStatus::kSucceeded) << j1_done->error;
  EXPECT_FALSE(first_comp_id.empty());
  EXPECT_EQ(j1_done->result_artifact_id, first_comp_id);
  ASSERT_EQ(j1_done->granted_artifact_ids.size(), 3U);
  EXPECT_EQ(j1_done->granted_artifact_ids[0], comp1_id);
  EXPECT_EQ(j1_done->granted_artifact_ids[1], comp2_id);
  EXPECT_EQ(j1_done->granted_artifact_ids[2], first_comp_id);
  // Leases released once job completes.
  EXPECT_EQ(leases.ActiveLeases(comp1_id), 0U);
  EXPECT_EQ(leases.ActiveLeases(comp2_id), 0U);
  EXPECT_EQ(leases.ActiveLeases(first_comp_id), 0U);

  // Verify durable persistence of granted_artifact_ids + submit_generation.
  const std::string saved_json = ReadFile(state_dir / "jobs" / (j1->id + ".json"));
  auto parsed = llmp::management::ParseJobRecord(saved_json);
  ASSERT_TRUE(parsed.has_value()) << parsed.error();
  EXPECT_EQ(parsed->granted_artifact_ids, j1_done->granted_artifact_ids);
  EXPECT_EQ(parsed->submit_generation, j1_done->submit_generation);

  // Reuse run skips requesting a publication grant.
  auto j2 = mgr.SubmitImportJob(ckpt_dir / "src", "reuse-install");
  ASSERT_TRUE(j2.has_value()) << j2.error();
  mgr.WaitAll();
  auto j2_done = mgr.GetJob(j2->id);
  ASSERT_TRUE(j2_done.has_value());
  EXPECT_EQ(j2_done->status, llmp::management::JobStatus::kSucceeded) << j2_done->error;
  EXPECT_EQ(j2_done->result_artifact_id, first_comp_id);
  EXPECT_EQ(reuse_grant_calls.load(), 0);
}

TEST(JobManagerTest, StaleDeleteGenerationAndMissingDependencyDenied) {
  TempDir tmp("stale-del-r4");
  const fs::path state_dir = tmp.path / "state";
  const fs::path installed_dir = tmp.path / "installed";
  const fs::path ckpt_dir = tmp.path / "checkpoints";
  fs::create_directories(ckpt_dir / "src");

  const std::string art_target(64, 'a');
  const std::string comp_dep(64, 'b');
  const std::string comp_out(64, 'c');

  llmp::management::ArtifactLeaseTracker leases;
  std::atomic<bool> at_barrier{false};
  std::atomic<bool> release_barrier{false};

  llmp::management::JobManager mgr(
      {.state_dir = state_dir,
       .installed_dir = installed_dir,
       .checkpoints_dir = ckpt_dir,
       .long_term_dir = std::nullopt,
       .jobs_cgroup_root = std::nullopt,
       .enforce_source_confinement = true,
       .leases = &leases},
      [&](llmp::management::JobExecutionContext& ctx)
          -> std::expected<llmp::management::JobExecutionResult, std::string> {
        if (ctx.record.conflict_key == "reimport-vs-delete") {
          at_barrier.store(true);
          while (!release_barrier.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
          }
          auto g = ctx.request_publish_grant(art_target, {});
          if (!g) return std::unexpected(g.error());
          WriteFile(installed_dir / art_target / "manifest.json",
                    std::format("{{\"id\":\"{}\",\"format_version\":1}}", art_target));
          return llmp::management::JobExecutionResult{.result_artifact_id = art_target};
        }
        if (ctx.record.conflict_key == "comp-vs-delete-dep") {
          at_barrier.store(true);
          while (!release_barrier.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
          }
          const std::vector<std::string> refs = {comp_dep};
          auto g = ctx.request_publish_grant(comp_out, refs);
          if (!g) return std::unexpected(g.error());
          WriteFile(installed_dir / comp_out / "composition.json",
                    std::format("{{\"id\":\"{}\"}}", comp_out));
          return llmp::management::JobExecutionResult{.result_artifact_id = comp_out};
        }
        return std::unexpected("unexpected key");
      });

  // (a) DELETE completes after job submission/staging and before grant ->
  //     grant MUST be DENIED and artifact MUST NOT reappear.
  WriteFile(installed_dir / art_target / "manifest.json",
            std::format("{{\"id\":\"{}\",\"format_version\":1}}", art_target));
  at_barrier.store(false);
  release_barrier.store(false);
  auto j1 = mgr.SubmitImportJob(ckpt_dir / "src", "reimport-vs-delete");
  ASSERT_TRUE(j1.has_value()) << j1.error();
  while (!at_barrier.load()) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  auto rm1 = llmp::management::RemoveArtifactQuiesced(installed_dir, art_target, leases,
                                                      std::chrono::seconds(1));
  ASSERT_TRUE(rm1.has_value()) << rm1.error();
  EXPECT_FALSE(fs::exists(installed_dir / art_target));

  release_barrier.store(true);
  mgr.WaitAll();

  auto j1_done = mgr.GetJob(j1->id);
  ASSERT_TRUE(j1_done.has_value());
  EXPECT_EQ(j1_done->status, llmp::management::JobStatus::kFailed);
  EXPECT_NE(j1_done->error.find("removed"), std::string::npos);
  EXPECT_FALSE(fs::exists(installed_dir / art_target));

  // A subsequent retry (fresh submit_generation > removal_generation) succeeds.
  release_barrier.store(true);
  auto j1_retry = mgr.RetryJob(j1->id);
  ASSERT_TRUE(j1_retry.has_value()) << j1_retry.error();
  mgr.WaitAll();
  auto j1_retry_done = mgr.GetJob(j1->id);
  ASSERT_TRUE(j1_retry_done.has_value());
  EXPECT_EQ(j1_retry_done->status, llmp::management::JobStatus::kSucceeded) << j1_retry_done->error;
  EXPECT_TRUE(fs::is_directory(installed_dir / art_target));

  // (b) DELETE component completes before composition grant ->
  //     composition grant MUST be DENIED.
  WriteFile(installed_dir / comp_dep / "manifest.json",
            std::format("{{\"id\":\"{}\",\"format_version\":1}}", comp_dep));
  at_barrier.store(false);
  release_barrier.store(false);
  auto j2 = mgr.SubmitImportJob(ckpt_dir / "src", "comp-vs-delete-dep");
  ASSERT_TRUE(j2.has_value()) << j2.error();
  while (!at_barrier.load()) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  auto rm2 = llmp::management::RemoveArtifactQuiesced(installed_dir, comp_dep, leases,
                                                      std::chrono::seconds(1));
  ASSERT_TRUE(rm2.has_value()) << rm2.error();
  EXPECT_FALSE(fs::exists(installed_dir / comp_dep));

  release_barrier.store(true);
  mgr.WaitAll();

  auto j2_done = mgr.GetJob(j2->id);
  ASSERT_TRUE(j2_done.has_value());
  EXPECT_EQ(j2_done->status, llmp::management::JobStatus::kFailed);
  EXPECT_NE(j2_done->error.find("does not exist"), std::string::npos);
  EXPECT_FALSE(fs::exists(installed_dir / comp_out));
}

TEST(HfInstallTest, DiffusersArchiveOnlyRerunPreservesSingleStarVariant) {
  TempDir tmp("diffusers-prov-r4");
  const fs::path archive_root = tmp.path / "archive";
  const fs::path installed_dir = tmp.path / "installed";
  fs::create_directories(archive_root);
  fs::create_directories(installed_dir);

  const std::string repo = "org/qwen-image-demo";
  const std::string commit(40, 'd');
  const std::string idx_bytes = "{\"_class_name\":\"QwenImagePipeline\"}\n";
  const std::string te_bytes(512, 'T');
  const std::string tr_bytes(1024, 'M');
  const std::string vae_bytes(256, 'V');

  MockHubServer hub(repo, commit,
                    {{"model_index.json",
                      {.content = idx_bytes,
                       .lfs = false,
                       .advertised_sha256 = {},
                       .send_corrupt_body = false,
                       .fail_503_once = 0,
                       .ignore_range = false}},
                     {"text_encoder/model.safetensors",
                      {.content = te_bytes,
                       .lfs = true,
                       .advertised_sha256 = {},
                       .send_corrupt_body = false,
                       .fail_503_once = 0,
                       .ignore_range = false}},
                     {"transformer/model.safetensors",
                      {.content = tr_bytes,
                       .lfs = true,
                       .advertised_sha256 = {},
                       .send_corrupt_body = false,
                       .fail_503_once = 0,
                       .ignore_range = false}},
                     {"vae/model.safetensors",
                      {.content = vae_bytes,
                       .lfs = true,
                       .advertised_sha256 = {},
                       .send_corrupt_body = false,
                       .fail_503_once = 0,
                       .ignore_range = false}}});
  const std::uint16_t port = hub.Start();

  WriteFile(archive_root / "llmp-archive-root.json",
            "{\"format\":\"llmp-archive-root\",\"format_version\":1}\n");
  const fs::path rev_dir = archive_root / "hf" / (repo + "@" + commit);
  WriteFile(rev_dir / "model_index.json", idx_bytes);
  WriteFile(rev_dir / "text_encoder/model.safetensors", te_bytes);
  WriteFile(rev_dir / "transformer/model.safetensors", tr_bytes);
  WriteFile(rev_dir / "vae/model.safetensors", vae_bytes);

  const std::uint64_t total_wt = te_bytes.size() + tr_bytes.size() + vae_bytes.size();
  const std::string seeded_manifest = std::format(
      "{{\"archived\":\"2026-01-01T00:00:00Z\",\"commit\":\"{}\","
      "\"files\":["
      "{{\"git_oid\":\"{}\",\"lfs\":false,\"path\":\"model_index.json\",\"present\":true,"
      "\"sha256\":\"{}\",\"size\":{}}},"
      "{{\"git_oid\":\"{}\",\"lfs\":true,\"path\":\"text_encoder/model.safetensors\","
      "\"present\":true,\"sha256\":\"{}\",\"size\":{}}},"
      "{{\"git_oid\":\"{}\",\"lfs\":true,\"path\":\"transformer/model.safetensors\","
      "\"present\":true,\"sha256\":\"{}\",\"size\":{}}},"
      "{{\"git_oid\":\"{}\",\"lfs\":true,\"path\":\"vae/model.safetensors\","
      "\"present\":true,\"sha256\":\"{}\",\"size\":{}}}"
      "],"
      "\"format\":\"llmp-archive-checkpoint\",\"format_version\":1,"
      "\"hub\":{{\"base_models\":[],\"gated\":false,\"last_modified\":null,"
      "\"library_name\":\"diffusers\",\"license\":null,\"pipeline_tag\":null,"
      "\"private\":false,\"requested\":\"main\",\"tags\":[]}},"
      "\"origin\":\"hf\",\"repo\":\"{}\",\"updated\":\"2026-01-01T00:00:00Z\","
      "\"variants\":[{{\"bytes\":{},\"detected\":{{\"arch\":\"qwen_image\",\"kind\":\"diffusers\"}}"
      ","
      "\"files\":[\"text_encoder/model.safetensors\",\"transformer/model.safetensors\","
      "\"vae/model.safetensors\"],\"id\":\"*\",\"present\":true,\"role\":\"weights\"}}]}}\n",
      commit, GitBlobOidHex(idx_bytes), Sha256Hex(idx_bytes), idx_bytes.size(),
      GitBlobOidHex(te_bytes), Sha256Hex(te_bytes), te_bytes.size(), GitBlobOidHex(tr_bytes),
      Sha256Hex(tr_bytes), tr_bytes.size(), GitBlobOidHex(vae_bytes), Sha256Hex(vae_bytes),
      vae_bytes.size(), repo, total_wt);
  WriteFile(rev_dir / "llmp-archive.json", seeded_manifest);

  llmp::install::ArchiveInstallRequest req;
  req.repo = repo;
  req.revision = "main";
  req.archive_root = archive_root;
  req.installed_store = installed_dir;
  req.client_options.endpoint = std::format("http://127.0.0.1:{}", port);

  auto res = llmp::install::InstallToArchive(req);
  ASSERT_TRUE(res.has_value()) << res.error();
  EXPECT_EQ(res->files_downloaded, 0U);
  EXPECT_EQ(res->files_reused, 4U);

  const std::string updated = ReadFile(rev_dir / "llmp-archive.json");
  auto doc = llmp::base::json::Parse(updated);
  ASSERT_TRUE(doc.has_value());
  const auto vars = doc->root().find("variants");
  ASSERT_TRUE(vars && vars->is_array());
  ASSERT_EQ(vars->size(), 1U);
  ASSERT_TRUE(vars->at(0).find("id") && vars->at(0).find("id")->string() == "*");
  const auto files = vars->at(0).find("files");
  ASSERT_TRUE(files && files->is_array() && files->size() == 3U);
  const auto det = vars->at(0).find("detected");
  ASSERT_TRUE(det && det->is_object());
  ASSERT_TRUE(det->find("arch") && det->find("arch")->string() == "qwen_image");
  ASSERT_TRUE(det->find("kind") && det->find("kind")->string() == "diffusers");

  // Importer must still cleanly select the Diffusers revision directory.
  auto arch = llmp::import::FindArchiveInput(rev_dir);
  ASSERT_TRUE(arch.has_value() && arch->has_value());
  auto sel = llmp::import::SelectArchiveSource(**arch, rev_dir);
  ASSERT_TRUE(sel.has_value()) << sel.error().ToString();
  EXPECT_EQ(*sel, rev_dir);

  hub.Stop();
}

TEST(ManagementInstallTest, ConfinedManagedWhisperArchiveImportEndToEnd) {
  // Locate the real `llmp` CLI binary in the build tree.
  auto self = llmp::platform::RunningExecutablePath();
  ASSERT_TRUE(self.has_value());
  std::error_code ec;
  const fs::path real_cli =
      fs::weakly_canonical(self->parent_path() / ".." / ".." / "src" / "cli" / "llmp", ec);
  if (ec || !fs::is_regular_file(real_cli, ec) || ::access(real_cli.c_str(), X_OK) != 0) {
    GTEST_SKIP() << "llmp CLI binary not built at " << real_cli;
  }

  TempDir tmp("confined-whisper-r4");
  const fs::path state_dir = tmp.path / "state";
  const fs::path installed_dir = tmp.path / "installed";
  const fs::path archive_root = tmp.path / "archive";
  const std::string commit(40, 'a');
  const fs::path rev_dir = archive_root / "hf" / ("owner/whisper@" + commit);
  fs::create_directories(state_dir);
  fs::create_directories(installed_dir);
  fs::create_directories(rev_dir);

  // Build a minimal valid Whisper safetensors checkpoint.
  constexpr std::uint64_t kMel = 4;
  constexpr std::uint64_t kD = 8;
  constexpr std::uint64_t kFfn = 16;
  constexpr std::uint64_t kVocab = 16;
  constexpr std::uint64_t kMaxSrc = 4;
  constexpr std::uint64_t kMaxTgt = 20;
  const std::string cfg = std::format(
      R"({{"model_type":"whisper","architectures":["WhisperForConditionalGeneration"],"activation_function":"gelu","scale_embedding":false,"d_model":{},"encoder_layers":1,"decoder_layers":1,"encoder_attention_heads":2,"decoder_attention_heads":2,"encoder_ffn_dim":{},"decoder_ffn_dim":{},"num_mel_bins":{},"max_source_positions":{},"max_target_positions":{},"vocab_size":{},"is_encoder_decoder":true}})",
      kD, kFfn, kFfn, kMel, kMaxSrc, kMaxTgt, kVocab);

  struct TensorSpec {
    std::string name;
    std::vector<std::uint64_t> shape;
  };
  const std::vector<TensorSpec> tensors = {
      {"model.encoder.conv1.weight", {kD, kMel, 3}},
      {"model.encoder.conv1.bias", {kD}},
      {"model.encoder.conv2.weight", {kD, kD, 3}},
      {"model.encoder.conv2.bias", {kD}},
      {"model.encoder.embed_positions.weight", {kMaxSrc, kD}},
      {"model.encoder.layers.0.self_attn_layer_norm.weight", {kD}},
      {"model.encoder.layers.0.self_attn_layer_norm.bias", {kD}},
      {"model.encoder.layers.0.self_attn.q_proj.weight", {kD, kD}},
      {"model.encoder.layers.0.self_attn.q_proj.bias", {kD}},
      {"model.encoder.layers.0.self_attn.k_proj.weight", {kD, kD}},
      {"model.encoder.layers.0.self_attn.v_proj.weight", {kD, kD}},
      {"model.encoder.layers.0.self_attn.v_proj.bias", {kD}},
      {"model.encoder.layers.0.self_attn.out_proj.weight", {kD, kD}},
      {"model.encoder.layers.0.self_attn.out_proj.bias", {kD}},
      {"model.encoder.layers.0.final_layer_norm.weight", {kD}},
      {"model.encoder.layers.0.final_layer_norm.bias", {kD}},
      {"model.encoder.layers.0.fc1.weight", {kFfn, kD}},
      {"model.encoder.layers.0.fc1.bias", {kFfn}},
      {"model.encoder.layers.0.fc2.weight", {kD, kFfn}},
      {"model.encoder.layers.0.fc2.bias", {kD}},
      {"model.encoder.layer_norm.weight", {kD}},
      {"model.encoder.layer_norm.bias", {kD}},
      {"model.decoder.embed_tokens.weight", {kVocab, kD}},
      {"model.decoder.embed_positions.weight", {kMaxTgt, kD}},
      {"model.decoder.layers.0.self_attn_layer_norm.weight", {kD}},
      {"model.decoder.layers.0.self_attn_layer_norm.bias", {kD}},
      {"model.decoder.layers.0.self_attn.q_proj.weight", {kD, kD}},
      {"model.decoder.layers.0.self_attn.q_proj.bias", {kD}},
      {"model.decoder.layers.0.self_attn.k_proj.weight", {kD, kD}},
      {"model.decoder.layers.0.self_attn.v_proj.weight", {kD, kD}},
      {"model.decoder.layers.0.self_attn.v_proj.bias", {kD}},
      {"model.decoder.layers.0.self_attn.out_proj.weight", {kD, kD}},
      {"model.decoder.layers.0.self_attn.out_proj.bias", {kD}},
      {"model.decoder.layers.0.encoder_attn_layer_norm.weight", {kD}},
      {"model.decoder.layers.0.encoder_attn_layer_norm.bias", {kD}},
      {"model.decoder.layers.0.encoder_attn.q_proj.weight", {kD, kD}},
      {"model.decoder.layers.0.encoder_attn.q_proj.bias", {kD}},
      {"model.decoder.layers.0.encoder_attn.k_proj.weight", {kD, kD}},
      {"model.decoder.layers.0.encoder_attn.v_proj.weight", {kD, kD}},
      {"model.decoder.layers.0.encoder_attn.v_proj.bias", {kD}},
      {"model.decoder.layers.0.encoder_attn.out_proj.weight", {kD, kD}},
      {"model.decoder.layers.0.encoder_attn.out_proj.bias", {kD}},
      {"model.decoder.layers.0.final_layer_norm.weight", {kD}},
      {"model.decoder.layers.0.final_layer_norm.bias", {kD}},
      {"model.decoder.layers.0.fc1.weight", {kFfn, kD}},
      {"model.decoder.layers.0.fc1.bias", {kFfn}},
      {"model.decoder.layers.0.fc2.weight", {kD, kFfn}},
      {"model.decoder.layers.0.fc2.bias", {kD}},
      {"model.decoder.layer_norm.weight", {kD}},
      {"model.decoder.layer_norm.bias", {kD}},
  };
  std::string header = "{";
  std::uint64_t offset = 0;
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    if (i > 0) header += ',';
    std::uint64_t elems = 1;
    std::string shape_json = "[";
    for (std::size_t j = 0; j < tensors[i].shape.size(); ++j) {
      if (j > 0) shape_json += ',';
      shape_json += std::to_string(tensors[i].shape[j]);
      elems *= tensors[i].shape[j];
    }
    shape_json += ']';
    const std::uint64_t bytes = elems * 4U;
    header += std::format(R"("{}":{{"dtype":"F32","shape":{},"data_offsets":[{},{}]}})",
                          tensors[i].name, shape_json, offset, offset + bytes);
    offset += bytes;
  }
  header += '}';
  std::string shard;
  const std::uint64_t hlen = header.size();
  shard.resize(8U);
  std::memcpy(shard.data(), &hlen, 8U);
  shard += header;
  shard.append(static_cast<std::size_t>(offset), '\0');

  WriteFile(archive_root / "llmp-archive-root.json",
            "{\"format\":\"llmp-archive-root\",\"format_version\":1}\n");
  WriteFile(rev_dir / "config.json", cfg);
  WriteFile(rev_dir / "model.safetensors", shard);
  WriteFile(
      rev_dir / "llmp-archive.json",
      std::format(
          R"({{"format":"llmp-archive-checkpoint","format_version":1,"origin":"hf","repo":"owner/whisper","commit":"{}","hub":{{}},"files":[{{"path":"config.json","size":{},"git_oid":null,"lfs":false,"sha256":"{}","present":true}},{{"path":"model.safetensors","size":{},"git_oid":null,"lfs":true,"sha256":"{}","present":true}}],"variants":[{{"id":"*","files":["model.safetensors"]}}]}})",
          commit, cfg.size(), Sha256Hex(cfg), shard.size(), Sha256Hex(shard)));

  std::optional<std::string> prev_env;
  if (const char* old = std::getenv("LLMP_CLI_PROGRAM")) prev_env = old;
  ::setenv("LLMP_CLI_PROGRAM", real_cli.c_str(), 1);
  struct RestoreEnv {
    std::optional<std::string> prev;
    ~RestoreEnv() {
      if (prev) {
        ::setenv("LLMP_CLI_PROGRAM", prev->c_str(), 1);
      } else {
        ::unsetenv("LLMP_CLI_PROGRAM");
      }
    }
  } restore{prev_env};

  llmp::management::ArtifactLeaseTracker leases;
  llmp::management::JobRunnerConfig cfg_runner;
  cfg_runner.state_dir = state_dir;
  cfg_runner.installed_dir = installed_dir;
  cfg_runner.checkpoints_dir = archive_root;
  cfg_runner.jobs_cgroup_root = std::nullopt;  // non-systemd Landlock + seccomp confinement
  cfg_runner.leases = &leases;

  llmp::management::JobManager mgr(cfg_runner);  // real `llmp import` child

  // 1. First install under confinement: publishes 3 components + composition
  //    through real grant pipes and records parent-side archive catalog event.
  auto j1 = mgr.SubmitImportJob(rev_dir, "whisper-1");
  ASSERT_TRUE(j1.has_value()) << j1.error();
  mgr.WaitAll();

  auto j1_done = mgr.GetJob(j1->id);
  ASSERT_TRUE(j1_done.has_value());
  EXPECT_EQ(j1_done->status, llmp::management::JobStatus::kSucceeded) << j1_done->error;
  EXPECT_EQ(j1_done->result_artifact_id.size(), 64U);
  EXPECT_EQ(j1_done->granted_artifact_ids.size(), 4U);  // encoder, cross_kv, decoder, composition

  auto opened_comp = llmp::artifact::OpenComposition(installed_dir / j1_done->result_artifact_id);
  ASSERT_TRUE(opened_comp.has_value()) << opened_comp.error().ToString();
  EXPECT_EQ(opened_comp->components().size(), 3U);

  // Verify parent-side archive catalog `import` event was written cleanly.
  const fs::path events_dir = archive_root / "catalog" / "events";
  ASSERT_TRUE(fs::is_directory(events_dir));
  std::size_t import_events = 0;
  for (const auto& entry : fs::directory_iterator(events_dir)) {
    if (entry.path().extension() != ".json") continue;
    const std::string body = ReadFile(entry.path());
    if (body.find(j1_done->result_artifact_id) != std::string::npos) {
      ++import_events;
    }
  }
  EXPECT_EQ(import_events, 1U);

  // 2. Second install (reuse of all existing components + composition) under confinement.
  auto j2 = mgr.SubmitImportJob(rev_dir, "whisper-2");
  ASSERT_TRUE(j2.has_value()) << j2.error();
  mgr.WaitAll();

  auto j2_done = mgr.GetJob(j2->id);
  ASSERT_TRUE(j2_done.has_value());
  EXPECT_EQ(j2_done->status, llmp::management::JobStatus::kSucceeded) << j2_done->error;
  EXPECT_EQ(j2_done->result_artifact_id, j1_done->result_artifact_id);
  EXPECT_TRUE(j2_done->granted_artifact_ids.empty());
}

// -----------------------------------------------------------------------------
// 8. Round-3 Regressions (#3 non-blocking post-grant cancel, #7 CLI install ID)
// -----------------------------------------------------------------------------

TEST(ManagementServerTest, CancelBetweenComponentGrantsDoesNotBlockHttpAndDeniesNextGrant) {
  TempDir tmp("cancel-between-grants-r9");
  const fs::path state_dir = tmp.path / "state";
  const fs::path installed_dir = tmp.path / "installed";
  const fs::path ckpt_dir = tmp.path / "checkpoints";
  fs::create_directories(state_dir);
  fs::create_directories(installed_dir);
  fs::create_directories(ckpt_dir / "src");

  const std::string comp1_id(64, '1');
  const std::string comp2_id(64, '2');

  llmp::management::ArtifactLeaseTracker leases;
  std::atomic<bool> paused_after_first_grant{false};
  std::atomic<bool> release_executor{false};
  std::atomic<bool> second_grant_attempted{false};
  std::atomic<bool> second_grant_succeeded{true};

  llmp::management::JobManager jobs(
      {.state_dir = state_dir,
       .installed_dir = installed_dir,
       .checkpoints_dir = ckpt_dir,
       .long_term_dir = std::nullopt,
       .jobs_cgroup_root = std::nullopt,
       .enforce_source_confinement = true,
       .leases = &leases},
      [&](llmp::management::JobExecutionContext& ctx)
          -> std::expected<llmp::management::JobExecutionResult, std::string> {
        if (auto g1 = ctx.request_publish_grant(comp1_id, {}); !g1) {
          return std::unexpected(g1.error());
        }
        WriteFile(installed_dir / comp1_id / "manifest.json",
                  std::format("{{\"id\":\"{}\",\"format_version\":1}}", comp1_id));
        paused_after_first_grant.store(true);
        while (!release_executor.load()) {
          std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        second_grant_attempted.store(true);
        auto g2 = ctx.request_publish_grant(comp2_id, {});
        second_grant_succeeded.store(g2.has_value());
        if (!g2) {
          return std::unexpected(g2.error());
        }
        WriteFile(installed_dir / comp2_id / "manifest.json",
                  std::format("{{\"id\":\"{}\",\"format_version\":1}}", comp2_id));
        return llmp::management::JobExecutionResult{.result_artifact_id = comp2_id};
      });

  llmp::management::ManagementServer server({.bind_address = "127.0.0.1",
                                             .port = 0,
                                             .endpoints = {},
                                             .installed_dir = installed_dir,
                                             .trace_dir = {},
                                             .bearer_token = std::nullopt,
                                             .allowed_hosts = {},
                                             .quiescence_timeout = std::chrono::seconds(1),
                                             .health_provider = {}},
                                            jobs, leases);
  ASSERT_TRUE(server.Start().has_value());
  const std::uint16_t port = server.port();
  ASSERT_GT(port, 0);

  auto submitted = jobs.SubmitImportJob(ckpt_dir / "src", "multi-comp-cancel");
  ASSERT_TRUE(submitted.has_value()) << submitted.error();
  while (!paused_after_first_grant.load()) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }

  // Send cancellation over loopback HTTP while the executor is paused after its
  // first component grant. Must return immediately without blocking the server.
  const std::string cancel_resp = RawHttpExchange(
      port, std::format("POST /llmp/v1/jobs/{}/cancel HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n"
                        "Content-Type: application/json\r\nContent-Length: 2\r\n\r\n{{}}",
                        submitted->id, port));
  EXPECT_EQ(ParseStatusCode(cancel_resp), 202) << cancel_resp;
  EXPECT_NE(cancel_resp.find("\"status\":\"running\""), std::string::npos) << cancel_resp;
  EXPECT_NE(cancel_resp.find("\"phase\":\"cancelling\""), std::string::npos) << cancel_resp;
  EXPECT_NE(cancel_resp.find(comp1_id), std::string::npos) << cancel_resp;

  // Immediately query /llmp/v1/health while the executor is STILL paused.
  const std::string health_resp = RawHttpExchange(
      port, std::format("GET /llmp/v1/health HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n\r\n", port));
  EXPECT_EQ(ParseStatusCode(health_resp), 200) << health_resp;
  EXPECT_NE(health_resp.find("\"status\":\"ok\""), std::string::npos) << health_resp;

  // Idempotent second cancel while cancelling must also return 202 and preserve
  // active publication leases until the worker exits.
  const std::string cancel_resp_2 = RawHttpExchange(
      port, std::format("POST /llmp/v1/jobs/{}/cancel HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n"
                        "Content-Type: application/json\r\nContent-Length: 2\r\n\r\n{{}}",
                        submitted->id, port));
  EXPECT_EQ(ParseStatusCode(cancel_resp_2), 202) << cancel_resp_2;
  EXPECT_GT(leases.ActiveLeases(comp1_id), 0U);

  // Release the executor and verify the second grant is denied, the first
  // published component is preserved, and the job settles to cancelled.
  release_executor.store(true);
  jobs.WaitAll();
  EXPECT_EQ(leases.ActiveLeases(comp1_id), 0U);

  EXPECT_TRUE(second_grant_attempted.load());
  EXPECT_FALSE(second_grant_succeeded.load());
  EXPECT_TRUE(fs::is_directory(installed_dir / comp1_id));
  EXPECT_FALSE(fs::exists(installed_dir / comp2_id));

  auto final_rec = jobs.GetJob(submitted->id);
  ASSERT_TRUE(final_rec.has_value());
  EXPECT_EQ(final_rec->status, llmp::management::JobStatus::kCancelled);
  EXPECT_TRUE(final_rec->result_artifact_id.empty());
  ASSERT_EQ(final_rec->granted_artifact_ids.size(), 1U);
  EXPECT_EQ(final_rec->granted_artifact_ids[0], comp1_id);

  server.Stop();
}

TEST(ManagementInstallTest, CliInstallWhisperRecordsCompositionIdOnFirstAndReuse) {
  TempDir tmp("cli-install-whisper-r9");
  const fs::path archive_root = tmp.path / "archive";
  const fs::path installed_dir = tmp.path / "installed";
  fs::create_directories(archive_root);
  fs::create_directories(installed_dir);

  // Build a minimal valid Whisper safetensors checkpoint.
  constexpr std::uint64_t kMel = 4;
  constexpr std::uint64_t kD = 8;
  constexpr std::uint64_t kFfn = 16;
  constexpr std::uint64_t kVocab = 16;
  constexpr std::uint64_t kMaxSrc = 4;
  constexpr std::uint64_t kMaxTgt = 20;
  const std::string cfg = std::format(
      R"({{"model_type":"whisper","architectures":["WhisperForConditionalGeneration"],"activation_function":"gelu","scale_embedding":false,"d_model":{},"encoder_layers":1,"decoder_layers":1,"encoder_attention_heads":2,"decoder_attention_heads":2,"encoder_ffn_dim":{},"decoder_ffn_dim":{},"num_mel_bins":{},"max_source_positions":{},"max_target_positions":{},"vocab_size":{},"is_encoder_decoder":true}})",
      kD, kFfn, kFfn, kMel, kMaxSrc, kMaxTgt, kVocab);

  struct TensorSpec {
    std::string name;
    std::vector<std::uint64_t> shape;
  };
  const std::vector<TensorSpec> tensors = {
      {"model.encoder.conv1.weight", {kD, kMel, 3}},
      {"model.encoder.conv1.bias", {kD}},
      {"model.encoder.conv2.weight", {kD, kD, 3}},
      {"model.encoder.conv2.bias", {kD}},
      {"model.encoder.embed_positions.weight", {kMaxSrc, kD}},
      {"model.encoder.layers.0.self_attn_layer_norm.weight", {kD}},
      {"model.encoder.layers.0.self_attn_layer_norm.bias", {kD}},
      {"model.encoder.layers.0.self_attn.q_proj.weight", {kD, kD}},
      {"model.encoder.layers.0.self_attn.q_proj.bias", {kD}},
      {"model.encoder.layers.0.self_attn.k_proj.weight", {kD, kD}},
      {"model.encoder.layers.0.self_attn.v_proj.weight", {kD, kD}},
      {"model.encoder.layers.0.self_attn.v_proj.bias", {kD}},
      {"model.encoder.layers.0.self_attn.out_proj.weight", {kD, kD}},
      {"model.encoder.layers.0.self_attn.out_proj.bias", {kD}},
      {"model.encoder.layers.0.final_layer_norm.weight", {kD}},
      {"model.encoder.layers.0.final_layer_norm.bias", {kD}},
      {"model.encoder.layers.0.fc1.weight", {kFfn, kD}},
      {"model.encoder.layers.0.fc1.bias", {kFfn}},
      {"model.encoder.layers.0.fc2.weight", {kD, kFfn}},
      {"model.encoder.layers.0.fc2.bias", {kD}},
      {"model.encoder.layer_norm.weight", {kD}},
      {"model.encoder.layer_norm.bias", {kD}},
      {"model.decoder.embed_tokens.weight", {kVocab, kD}},
      {"model.decoder.embed_positions.weight", {kMaxTgt, kD}},
      {"model.decoder.layers.0.self_attn_layer_norm.weight", {kD}},
      {"model.decoder.layers.0.self_attn_layer_norm.bias", {kD}},
      {"model.decoder.layers.0.self_attn.q_proj.weight", {kD, kD}},
      {"model.decoder.layers.0.self_attn.q_proj.bias", {kD}},
      {"model.decoder.layers.0.self_attn.k_proj.weight", {kD, kD}},
      {"model.decoder.layers.0.self_attn.v_proj.weight", {kD, kD}},
      {"model.decoder.layers.0.self_attn.v_proj.bias", {kD}},
      {"model.decoder.layers.0.self_attn.out_proj.weight", {kD, kD}},
      {"model.decoder.layers.0.self_attn.out_proj.bias", {kD}},
      {"model.decoder.layers.0.encoder_attn_layer_norm.weight", {kD}},
      {"model.decoder.layers.0.encoder_attn_layer_norm.bias", {kD}},
      {"model.decoder.layers.0.encoder_attn.q_proj.weight", {kD, kD}},
      {"model.decoder.layers.0.encoder_attn.q_proj.bias", {kD}},
      {"model.decoder.layers.0.encoder_attn.k_proj.weight", {kD, kD}},
      {"model.decoder.layers.0.encoder_attn.v_proj.weight", {kD, kD}},
      {"model.decoder.layers.0.encoder_attn.v_proj.bias", {kD}},
      {"model.decoder.layers.0.encoder_attn.out_proj.weight", {kD, kD}},
      {"model.decoder.layers.0.encoder_attn.out_proj.bias", {kD}},
      {"model.decoder.layers.0.final_layer_norm.weight", {kD}},
      {"model.decoder.layers.0.final_layer_norm.bias", {kD}},
      {"model.decoder.layers.0.fc1.weight", {kFfn, kD}},
      {"model.decoder.layers.0.fc1.bias", {kFfn}},
      {"model.decoder.layers.0.fc2.weight", {kD, kFfn}},
      {"model.decoder.layers.0.fc2.bias", {kD}},
      {"model.decoder.layer_norm.weight", {kD}},
      {"model.decoder.layer_norm.bias", {kD}},
  };
  std::string header = "{";
  std::uint64_t offset = 0;
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    if (i > 0) header += ',';
    std::uint64_t elems = 1;
    std::string shape_json = "[";
    for (std::size_t j = 0; j < tensors[i].shape.size(); ++j) {
      if (j > 0) shape_json += ',';
      shape_json += std::to_string(tensors[i].shape[j]);
      elems *= tensors[i].shape[j];
    }
    shape_json += ']';
    const std::uint64_t bytes = elems * 4U;
    header += std::format(R"("{}":{{"dtype":"F32","shape":{},"data_offsets":[{},{}]}})",
                          tensors[i].name, shape_json, offset, offset + bytes);
    offset += bytes;
  }
  header += '}';
  std::string shard;
  const std::uint64_t hlen = header.size();
  shard.resize(8U);
  std::memcpy(shard.data(), &hlen, 8U);
  shard += header;
  shard.append(static_cast<std::size_t>(offset), '\0');

  const std::string repo = "owner/whisper-cli-test";
  const std::string commit(40, 'a');
  MockHubServer hub(
      repo, commit,
      {{"config.json",
        {.content = cfg, .lfs = false, .advertised_sha256 = {}, .send_corrupt_body = false}},
       {"model.safetensors",
        {.content = shard, .lfs = true, .advertised_sha256 = {}, .send_corrupt_body = false}}});
  const std::uint16_t port = hub.Start();

  const std::string endpoint = std::format("http://127.0.0.1:{}", port);
  const std::string store_str = installed_dir.string();
  const std::string archive_str = archive_root.string();

  auto run_install = [&]() {
    std::FILE* out = std::tmpfile();
    std::FILE* err = std::tmpfile();
    const std::vector<std::string_view> argv = {"install",    repo,        "--store",
                                                store_str,    "--archive", archive_str,
                                                "--endpoint", endpoint,    "--init-root"};
    const int rc = llmp::cli::Run(argv, out, err);
    std::rewind(err);
    std::string err_text;
    char buf[512];
    while (const std::size_t n = std::fread(buf, 1, sizeof(buf), err)) {
      err_text.append(buf, n);
    }
    std::fclose(out);
    std::fclose(err);
    EXPECT_EQ(rc, llmp::cli::kExitOk) << err_text;
  };

  auto collect_install_event_ids = [&]() {
    std::vector<std::string> ids;
    const fs::path events_dir = archive_root / "catalog" / "events";
    for (const auto& entry : fs::directory_iterator(events_dir)) {
      if (entry.path().extension() != ".json") continue;
      auto doc = llmp::base::json::Parse(ReadFile(entry.path()));
      if (!doc) continue;
      const auto kind = doc->root().find("kind");
      if (!kind || kind->string() != "install") continue;
      const auto body = doc->root().find("body");
      if (!body || !body->is_object()) continue;
      const auto art = body->find("artifact_id");
      if (art && art->is_string()) {
        ids.emplace_back(art->string());
      }
    }
    return ids;
  };

  // 1. First install: must record the Whisper composition ID (not encoder).
  run_install();
  const auto first_ids = collect_install_event_ids();
  ASSERT_EQ(first_ids.size(), 1U);
  const std::string comp_id = first_ids[0];
  ASSERT_EQ(comp_id.size(), 64U);
  auto opened_comp = llmp::artifact::OpenComposition(installed_dir / comp_id);
  ASSERT_TRUE(opened_comp.has_value()) << opened_comp.error().ToString();
  ASSERT_EQ(opened_comp->components().size(), 3U);
  for (const auto& component : opened_comp->components()) {
    EXPECT_NE(comp_id, component.artifact);
  }

  // 2. Archive reuse install: must again record the same composition ID.
  run_install();
  const auto second_ids = collect_install_event_ids();
  ASSERT_EQ(second_ids.size(), 2U);
  EXPECT_EQ(second_ids[0], comp_id);
  EXPECT_EQ(second_ids[1], comp_id);

  hub.Stop();
}

// -----------------------------------------------------------------------------
// 9. Round-4 Regressions (#5 recovered running job monitor & cancellation)
// -----------------------------------------------------------------------------

TEST(ManagementInstallTest, RecoveredRunningJobCancelSettlesOnLockReleaseAndAllowsRetry) {
  TempDir tmp("recovered-cancel-r12");
  const fs::path state_dir = tmp.path / "state";
  const fs::path jobs_dir = state_dir / "jobs";
  const fs::path installed_dir = tmp.path / "installed";
  const fs::path ckpt_dir = tmp.path / "checkpoints";
  fs::create_directories(jobs_dir);
  fs::create_directories(installed_dir);
  fs::create_directories(ckpt_dir / "src");

  const std::string art_id(64, 'c');
  const fs::path lock_path = jobs_dir / "job-recovered01.lock";
  auto acquired_lock = llmp::platform::LockFile::Acquire(lock_path);
  ASSERT_TRUE(acquired_lock.has_value());
  std::optional<llmp::platform::LockFile> held_lock(std::move(*acquired_lock));

  llmp::management::JobRecord persisted;
  persisted.id = "job-recovered01";
  persisted.kind = "import";
  persisted.status = llmp::management::JobStatus::kRunning;
  persisted.target = (ckpt_dir / "src").string();
  persisted.conflict_key = "recovered-model";
  persisted.submit_generation = 10;
  persisted.install_generation = 11;
  persisted.progress = {.bytes_done = 0, .bytes_total = 0, .phase = "publishing"};
  persisted.created_at = "2026-12-12T00:00:00Z";
  persisted.updated_at = "2026-12-12T00:00:01Z";
  persisted.result_artifact_id = art_id;
  persisted.granted_artifact_ids = {art_id};
  persisted.publication_granted = true;
  persisted.lock_file = lock_path.string();
  WriteFile(jobs_dir / (persisted.id + ".json"), llmp::management::SerializeJobRecord(persisted));

  llmp::management::ArtifactLeaseTracker leases;
  std::atomic<int> retry_runs{0};
  llmp::management::JobManager mgr(
      {.state_dir = state_dir,
       .installed_dir = installed_dir,
       .checkpoints_dir = ckpt_dir,
       .long_term_dir = std::nullopt,
       .jobs_cgroup_root = std::nullopt,
       .enforce_source_confinement = true,
       .leases = &leases},
      [&](llmp::management::JobExecutionContext& ctx)
          -> std::expected<llmp::management::JobExecutionResult, std::string> {
        retry_runs.fetch_add(1);
        if (auto g = ctx.request_publish_grant(art_id, {}); !g) {
          return std::unexpected(g.error());
        }
        return llmp::management::JobExecutionResult{.result_artifact_id = art_id};
      });

  // Startup recovery must detect the held lock, leave the job running, and
  // spawn a monitor thread that holds the granted artifact's lease.
  auto settled = mgr.RecoverOnStartup();
  ASSERT_TRUE(settled.has_value()) << settled.error();
  EXPECT_EQ(*settled, 0U);

  auto recovered = mgr.GetJob(persisted.id);
  ASSERT_TRUE(recovered.has_value());
  EXPECT_EQ(recovered->status, llmp::management::JobStatus::kRunning);
  EXPECT_GT(leases.ActiveLeases(art_id), 0U);

  // Request cancellation while the external process still holds the lock.
  auto cancelled = mgr.CancelJob(persisted.id);
  ASSERT_TRUE(cancelled.has_value()) << cancelled.error();
  EXPECT_EQ(cancelled->status, llmp::management::JobStatus::kRunning);
  EXPECT_EQ(cancelled->progress.phase, "cancelling");

  // Retry must be refused while the recovered process still holds its lock.
  EXPECT_FALSE(mgr.RetryJob(persisted.id).has_value());

  // Release the external lock (simulating external process exit) and wait.
  held_lock.reset();
  mgr.WaitAll();

  // Monitor must settle the job to terminal `cancelled` and release its lease.
  auto settled_rec = mgr.GetJob(persisted.id);
  ASSERT_TRUE(settled_rec.has_value());
  EXPECT_EQ(settled_rec->status, llmp::management::JobStatus::kCancelled);
  EXPECT_EQ(settled_rec->progress.phase, "cancelled");
  EXPECT_TRUE(settled_rec->result_artifact_id.empty());
  EXPECT_EQ(leases.ActiveLeases(art_id), 0U);

  // Retry must now succeed without restarting JobManager.
  auto retried = mgr.RetryJob(persisted.id);
  ASSERT_TRUE(retried.has_value()) << retried.error();
  EXPECT_EQ(retried->retries, 1U);
  mgr.WaitAll();

  auto retried_done = mgr.GetJob(persisted.id);
  ASSERT_TRUE(retried_done.has_value());
  EXPECT_EQ(retried_done->status, llmp::management::JobStatus::kSucceeded) << retried_done->error;
  EXPECT_EQ(retried_done->result_artifact_id, art_id);
  EXPECT_EQ(retry_runs.load(), 1);
}

TEST(ManagementInstallTest, RecoveredRunningJobDestructorDoesNotHangWhileLockHeld) {
  TempDir tmp("recovered-dtor-r12");
  const fs::path state_dir = tmp.path / "state";
  const fs::path jobs_dir = state_dir / "jobs";
  const fs::path installed_dir = tmp.path / "installed";
  const fs::path ckpt_dir = tmp.path / "checkpoints";
  fs::create_directories(jobs_dir);
  fs::create_directories(installed_dir);
  fs::create_directories(ckpt_dir / "src");

  const fs::path lock_path = jobs_dir / "job-recovered02.lock";
  auto held_lock = llmp::platform::LockFile::Acquire(lock_path);
  ASSERT_TRUE(held_lock.has_value());

  llmp::management::JobRecord persisted;
  persisted.id = "job-recovered02";
  persisted.kind = "import";
  persisted.status = llmp::management::JobStatus::kRunning;
  persisted.target = (ckpt_dir / "src").string();
  persisted.conflict_key = "recovered-dtor";
  persisted.submit_generation = 5;
  persisted.install_generation = 5;
  persisted.progress = {.bytes_done = 0, .bytes_total = 0, .phase = "running"};
  persisted.created_at = "2026-12-12T00:00:00Z";
  persisted.updated_at = "2026-12-12T00:00:01Z";
  persisted.lock_file = lock_path.string();
  WriteFile(jobs_dir / (persisted.id + ".json"), llmp::management::SerializeJobRecord(persisted));

  {
    llmp::management::JobManager mgr({.state_dir = state_dir,
                                      .installed_dir = installed_dir,
                                      .checkpoints_dir = ckpt_dir,
                                      .long_term_dir = std::nullopt,
                                      .jobs_cgroup_root = std::nullopt,
                                      .enforce_source_confinement = true,
                                      .leases = nullptr});
    auto settled = mgr.RecoverOnStartup();
    ASSERT_TRUE(settled.has_value()) << settled.error();
    EXPECT_EQ(*settled, 0U);
    // Destroy `mgr` while `held_lock` is STILL held; must return promptly and
    // leave the persisted record untouched as `running`.
  }

  auto after = llmp::management::ParseJobRecord(ReadFile(jobs_dir / (persisted.id + ".json")));
  ASSERT_TRUE(after.has_value()) << after.error();
  EXPECT_EQ(after->status, llmp::management::JobStatus::kRunning);
}

TEST(ManagementInstallTest, DeletedModelDoesNotReappearFromRetiredOrStaleBackup) {
  TempDir tmp("retired-backup-r13");
  const fs::path store = tmp.path / "installed";
  const fs::path staging = store / ".staging";
  const std::string art_id(64, '7');

  // Install a live artifact directory plus:
  // 1) a retired backup still held open by a reader, and
  // 2) a stale replace-backup from an earlier crash right after rename.
  WriteFile(store / art_id / "manifest.json",
            std::format("{{\"id\":\"{}\",\"format_version\":1}}", art_id));
  const fs::path retired_backup = staging / ("retired-backup-" + art_id + "-job-r13a");
  WriteFile(retired_backup / "manifest.json",
            std::format("{{\"id\":\"{}\",\"format_version\":1,\"version\":\"old1\"}}", art_id));
  const fs::path stale_backup = staging / ("replace-backup-" + art_id + "-job-r13b");
  WriteFile(stale_backup / "manifest.json",
            std::format("{{\"id\":\"{}\",\"format_version\":1,\"version\":\"old2\"}}", art_id));

  const int reader_fd = ::open((retired_backup / "manifest.json").c_str(), O_RDONLY | O_CLOEXEC);
  ASSERT_GE(reader_fd, 0);

  llmp::management::ArtifactLeaseTracker leases;
  auto removed = llmp::management::RemoveArtifactQuiesced(store, art_id, leases);
  ASSERT_TRUE(removed.has_value()) << removed.error();
  EXPECT_FALSE(fs::exists(store / art_id));

  {
    auto lock = llmp::import::StoreLock::Acquire(store);
    ASSERT_TRUE(lock.has_value()) << lock.error().ToString();
    // Deleted model must NOT reappear, stale backup is retired and swept, and
    // held retired backup stays until the reader closes.
    EXPECT_FALSE(fs::exists(store / art_id));
    EXPECT_FALSE(fs::exists(stale_backup));
    EXPECT_TRUE(fs::is_directory(retired_backup));
  }

  ::close(reader_fd);

  {
    auto lock = llmp::import::StoreLock::Acquire(store);
    ASSERT_TRUE(lock.has_value()) << lock.error().ToString();
    EXPECT_FALSE(fs::exists(store / art_id));
    EXPECT_FALSE(fs::exists(retired_backup));
  }
}

TEST(ManagementInstallTest, RecoveredImportHoldsLeasesOnReusedCompositionDependencies) {
  TempDir tmp("recovered-leased-deps-r13");
  const fs::path state_dir = tmp.path / "state";
  const fs::path jobs_dir = state_dir / "jobs";
  const fs::path installed_dir = tmp.path / "installed";
  const fs::path ckpt_dir = tmp.path / "checkpoints";
  fs::create_directories(jobs_dir);
  fs::create_directories(installed_dir);
  fs::create_directories(ckpt_dir / "src");

  const std::string reused_comp_id(64, 'd');
  const std::string composition_id(64, 'e');
  WriteFile(installed_dir / reused_comp_id / "manifest.json",
            std::format("{{\"id\":\"{}\",\"format_version\":1}}", reused_comp_id));

  // 1. Verify RequestPublishGrant persists both artifact_id and referenced
  //    depends_on IDs into `leased_artifact_ids` on disk.
  {
    llmp::management::ArtifactLeaseTracker live_leases;
    llmp::management::JobManager live_mgr(
        {.state_dir = state_dir,
         .installed_dir = installed_dir,
         .checkpoints_dir = ckpt_dir,
         .long_term_dir = std::nullopt,
         .jobs_cgroup_root = std::nullopt,
         .enforce_source_confinement = true,
         .leases = &live_leases},
        [&](llmp::management::JobExecutionContext& ctx)
            -> std::expected<llmp::management::JobExecutionResult, std::string> {
          const std::vector<std::string> deps = {reused_comp_id};
          if (auto g = ctx.request_publish_grant(composition_id, deps); !g) {
            return std::unexpected(g.error());
          }
          return llmp::management::JobExecutionResult{.result_artifact_id = composition_id};
        });
    auto submitted = live_mgr.SubmitImportJob(ckpt_dir / "src", "comp-grant-persist");
    ASSERT_TRUE(submitted.has_value()) << submitted.error();
    live_mgr.WaitAll();
    auto parsed = llmp::management::ParseJobRecord(ReadFile(jobs_dir / (submitted->id + ".json")));
    ASSERT_TRUE(parsed.has_value()) << parsed.error();
    EXPECT_EQ(parsed->granted_artifact_ids, std::vector<std::string>{composition_id});
    EXPECT_EQ(parsed->leased_artifact_ids.size(), 2U);
    EXPECT_NE(std::ranges::find(parsed->leased_artifact_ids, composition_id),
              parsed->leased_artifact_ids.end());
    EXPECT_NE(std::ranges::find(parsed->leased_artifact_ids, reused_comp_id),
              parsed->leased_artifact_ids.end());
  }

  // 2. Simulate a restart while an external importer still holds its lock after
  //    receiving a publish grant for `composition_id` referencing `reused_comp_id`.
  const fs::path lock_path = jobs_dir / "job-recovered-deps.lock";
  auto acquired_lock = llmp::platform::LockFile::Acquire(lock_path);
  ASSERT_TRUE(acquired_lock.has_value());
  std::optional<llmp::platform::LockFile> held_lock(std::move(*acquired_lock));

  llmp::management::JobRecord persisted;
  persisted.id = "job-recovered-deps";
  persisted.kind = "import";
  persisted.status = llmp::management::JobStatus::kRunning;
  persisted.target = (ckpt_dir / "src").string();
  persisted.conflict_key = "recovered-comp";
  persisted.submit_generation = 20;
  persisted.install_generation = 21;
  persisted.progress = {.bytes_done = 0, .bytes_total = 0, .phase = "publishing"};
  persisted.created_at = "2026-12-12T00:00:00Z";
  persisted.updated_at = "2026-12-12T00:00:01Z";
  persisted.result_artifact_id = composition_id;
  persisted.granted_artifact_ids = {composition_id};
  persisted.leased_artifact_ids = {composition_id, reused_comp_id};
  persisted.publication_granted = true;
  persisted.lock_file = lock_path.string();
  WriteFile(jobs_dir / (persisted.id + ".json"), llmp::management::SerializeJobRecord(persisted));

  llmp::management::ArtifactLeaseTracker leases;
  llmp::management::JobManager mgr({.state_dir = state_dir,
                                    .installed_dir = installed_dir,
                                    .checkpoints_dir = ckpt_dir,
                                    .long_term_dir = std::nullopt,
                                    .jobs_cgroup_root = std::nullopt,
                                    .enforce_source_confinement = true,
                                    .leases = &leases});
  auto settled = mgr.RecoverOnStartup();
  ASSERT_TRUE(settled.has_value()) << settled.error();
  EXPECT_EQ(*settled, 0U);

  // Both the composition and its reused component must have active leases,
  // blocking RemoveArtifactQuiesced on the reused component.
  EXPECT_GT(leases.ActiveLeases(composition_id), 0U);
  EXPECT_GT(leases.ActiveLeases(reused_comp_id), 0U);
  auto blocked = llmp::management::RemoveArtifactQuiesced(installed_dir, reused_comp_id, leases,
                                                          std::chrono::milliseconds(50));
  EXPECT_FALSE(blocked.has_value());
  EXPECT_TRUE(fs::is_directory(installed_dir / reused_comp_id));

  // Once the recovered importer releases its lock and settles, both leases
  // must be released and removal of the unused component can proceed.
  held_lock.reset();
  mgr.WaitAll();

  EXPECT_EQ(leases.ActiveLeases(composition_id), 0U);
  EXPECT_EQ(leases.ActiveLeases(reused_comp_id), 0U);
  auto removed = llmp::management::RemoveArtifactQuiesced(installed_dir, reused_comp_id, leases,
                                                          std::chrono::milliseconds(50));
  ASSERT_TRUE(removed.has_value()) << removed.error();
  EXPECT_FALSE(fs::exists(installed_dir / reused_comp_id));
}

TEST(ManagementInstallTest, GracefulShutdownDrainsQueuedJobsWithoutLosingWork) {
  TempDir tmp("graceful-shutdown-drain-r13");
  const fs::path state_dir = tmp.path / "state";
  const fs::path jobs_dir = state_dir / "jobs";
  const fs::path installed_dir = tmp.path / "installed";
  const fs::path ckpt_dir = tmp.path / "checkpoints";
  fs::create_directories(jobs_dir);
  fs::create_directories(installed_dir);
  fs::create_directories(ckpt_dir / "src");

  std::atomic<int> runs_completed{0};
  std::atomic<bool> first_started{false};
  std::atomic<bool> second_submitted{false};
  std::string j1_id;
  std::string j2_id;

  {
    llmp::management::JobManager mgr(
        {.state_dir = state_dir,
         .installed_dir = installed_dir,
         .checkpoints_dir = ckpt_dir,
         .long_term_dir = std::nullopt,
         .jobs_cgroup_root = std::nullopt,
         .enforce_source_confinement = true,
         .leases = nullptr},
        [&](llmp::management::JobExecutionContext&)
            -> std::expected<llmp::management::JobExecutionResult, std::string> {
          if (!first_started.exchange(true)) {
            while (!second_submitted.load()) {
              std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            // Hold the first job briefly so ~JobManager() begins while j1 is
            // still running and j2 is queued.
            std::this_thread::sleep_for(std::chrono::milliseconds(60));
          }
          runs_completed.fetch_add(1);
          return llmp::management::JobExecutionResult{.result_artifact_id = std::string(64, 'f')};
        });

    auto j1 = mgr.SubmitImportJob(ckpt_dir / "src", "same-key");
    ASSERT_TRUE(j1.has_value()) << j1.error();
    EXPECT_EQ(j1->status, llmp::management::JobStatus::kRunning);
    j1_id = j1->id;

    while (!first_started.load()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }

    auto j2 = mgr.SubmitImportJob(ckpt_dir / "src", "same-key");
    ASSERT_TRUE(j2.has_value()) << j2.error();
    EXPECT_EQ(j2->status, llmp::management::JobStatus::kQueued);
    j2_id = j2->id;

    second_submitted.store(true);
    // Destroy `mgr` immediately while j1 is running and j2 is queued.
  }

  // Both jobs must have run to completion during graceful shutdown.
  EXPECT_EQ(runs_completed.load(), 2);

  auto j1_disk = llmp::management::ParseJobRecord(ReadFile(jobs_dir / (j1_id + ".json")));
  ASSERT_TRUE(j1_disk.has_value()) << j1_disk.error();
  EXPECT_EQ(j1_disk->status, llmp::management::JobStatus::kSucceeded);

  auto j2_disk = llmp::management::ParseJobRecord(ReadFile(jobs_dir / (j2_id + ".json")));
  ASSERT_TRUE(j2_disk.has_value()) << j2_disk.error();
  EXPECT_EQ(j2_disk->status, llmp::management::JobStatus::kSucceeded);

  // Restarting and running RecoverOnStartup must not fail either job.
  llmp::management::JobManager restarted({.state_dir = state_dir,
                                          .installed_dir = installed_dir,
                                          .checkpoints_dir = ckpt_dir,
                                          .long_term_dir = std::nullopt,
                                          .jobs_cgroup_root = std::nullopt,
                                          .enforce_source_confinement = true,
                                          .leases = nullptr});
  auto settled = restarted.RecoverOnStartup();
  ASSERT_TRUE(settled.has_value()) << settled.error();
  EXPECT_EQ(*settled, 0U);
  EXPECT_EQ(restarted.GetJob(j1_id)->status, llmp::management::JobStatus::kSucceeded);
  EXPECT_EQ(restarted.GetJob(j2_id)->status, llmp::management::JobStatus::kSucceeded);
}

TEST(ManagementInstallTest, PersistedRemovalGenerationBlocksStaleQueuedImportAfterRestart) {
  TempDir tmp("persisted-removal-gen-r15");
  const fs::path state_dir = tmp.path / "state";
  const fs::path jobs_dir = state_dir / "jobs";
  const fs::path installed_dir = tmp.path / "installed";
  const fs::path ckpt_dir = tmp.path / "checkpoints";
  fs::create_directories(jobs_dir);
  fs::create_directories(installed_dir);
  fs::create_directories(ckpt_dir / "src");

  const std::string art_id(64, '5');
  WriteFile(installed_dir / art_id / "manifest.json",
            std::format("{{\"id\":\"{}\",\"format_version\":1}}", art_id));

  std::string j2_id;
  std::uint64_t j2_submit_gen = 0;
  std::string j2_queued_json;

  // Phase 1: submit j1 (running) and j2 (queued at gen N), then DELETE art_id
  // at gen N+1 before a simulated crash/restart.
  {
    std::atomic<bool> j1_started{false};
    std::atomic<bool> release_j1{false};
    llmp::management::ArtifactLeaseTracker leases1;
    llmp::management::JobManager mgr1(
        {.state_dir = state_dir,
         .installed_dir = installed_dir,
         .checkpoints_dir = ckpt_dir,
         .long_term_dir = std::nullopt,
         .jobs_cgroup_root = std::nullopt,
         .enforce_source_confinement = true,
         .leases = &leases1},
        [&](llmp::management::JobExecutionContext& ctx)
            -> std::expected<llmp::management::JobExecutionResult, std::string> {
          if (!j1_started.exchange(true)) {
            while (!release_j1.load()) {
              std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            return std::unexpected("simulated crash before completion");
          }
          if (auto g = ctx.request_publish_grant(art_id, {}); !g) {
            return std::unexpected(g.error());
          }
          WriteFile(installed_dir / art_id / "manifest.json",
                    std::format("{{\"id\":\"{}\",\"format_version\":1}}", art_id));
          return llmp::management::JobExecutionResult{.result_artifact_id = art_id};
        });

    auto j1 = mgr1.SubmitImportJob(ckpt_dir / "src", "same-key");
    ASSERT_TRUE(j1.has_value()) << j1.error();
    while (!j1_started.load()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }

    auto j2 = mgr1.SubmitImportJob(ckpt_dir / "src", "same-key");
    ASSERT_TRUE(j2.has_value()) << j2.error();
    EXPECT_EQ(j2->status, llmp::management::JobStatus::kQueued);
    j2_id = j2->id;
    j2_submit_gen = j2->submit_generation;
    j2_queued_json = ReadFile(jobs_dir / (j2_id + ".json"));

    auto rm = llmp::management::RemoveArtifactQuiesced(installed_dir, art_id, leases1,
                                                       std::chrono::seconds(1));
    ASSERT_TRUE(rm.has_value()) << rm.error();
    EXPECT_FALSE(fs::exists(installed_dir / art_id));
    EXPECT_GT(leases1.RemovalGeneration(art_id), j2_submit_gen);
    EXPECT_TRUE(fs::is_regular_file(jobs_dir / "removal_generations.json"));

    release_j1.store(true);
    mgr1.WaitAll();
  }

  // Restore j2's persisted `kQueued` record on disk to simulate a hard crash
  // right after DELETE succeeded (before j2 ever ran).
  WriteFile(jobs_dir / (j2_id + ".json"), j2_queued_json);

  // Phase 2: recover into a fresh ArtifactLeaseTracker + JobManager. The stale
  // queued import must be denied its publication grant and cannot undo DELETE.
  llmp::management::ArtifactLeaseTracker leases2;
  llmp::management::JobManager mgr2(
      {.state_dir = state_dir,
       .installed_dir = installed_dir,
       .checkpoints_dir = ckpt_dir,
       .long_term_dir = std::nullopt,
       .jobs_cgroup_root = std::nullopt,
       .enforce_source_confinement = true,
       .leases = &leases2},
      [&](llmp::management::JobExecutionContext& ctx)
          -> std::expected<llmp::management::JobExecutionResult, std::string> {
        if (auto g = ctx.request_publish_grant(art_id, {}); !g) {
          return std::unexpected(g.error());
        }
        WriteFile(installed_dir / art_id / "manifest.json",
                  std::format("{{\"id\":\"{}\",\"format_version\":1}}", art_id));
        return llmp::management::JobExecutionResult{.result_artifact_id = art_id};
      });

  auto settled = mgr2.RecoverOnStartup();
  ASSERT_TRUE(settled.has_value()) << settled.error();
  mgr2.WaitAll();

  EXPECT_GT(leases2.RemovalGeneration(art_id), j2_submit_gen);
  auto j2_after = mgr2.GetJob(j2_id);
  ASSERT_TRUE(j2_after.has_value());
  EXPECT_EQ(j2_after->status, llmp::management::JobStatus::kFailed);
  EXPECT_NE(j2_after->error.find("removed"), std::string::npos);
  EXPECT_FALSE(fs::exists(installed_dir / art_id));

  // Phase 3: a fresh explicit retry gets a generation > removal_generation and succeeds.
  auto retried = mgr2.RetryJob(j2_id);
  ASSERT_TRUE(retried.has_value()) << retried.error();
  EXPECT_GT(retried->submit_generation, leases2.RemovalGeneration(art_id));
  mgr2.WaitAll();

  auto j2_retried = mgr2.GetJob(j2_id);
  ASSERT_TRUE(j2_retried.has_value());
  EXPECT_EQ(j2_retried->status, llmp::management::JobStatus::kSucceeded) << j2_retried->error;
  EXPECT_TRUE(fs::is_directory(installed_dir / art_id));
}

TEST(ManagementInstallTest, InterruptedReplacementReconciledBeforeDeleteAndBeforeLeaseRelease) {
  TempDir tmp("reconcile-replace-backup-r15");
  const fs::path state_dir = tmp.path / "state";
  const fs::path installed_dir = tmp.path / "installed";
  const fs::path staging = installed_dir / ".staging";
  const fs::path ckpt_dir = tmp.path / "checkpoints";
  fs::create_directories(installed_dir);
  fs::create_directories(ckpt_dir / "src");

  // Part A: RemoveArtifactQuiesced reconciles an orphaned replace-backup-*
  // composition before checking dependents, refusing to delete its component.
  const std::string dep_a(64, 'a');
  const std::string comp_a(64, 'b');
  WriteFile(installed_dir / dep_a / "manifest.json",
            std::format("{{\"id\":\"{}\",\"format_version\":1}}", dep_a));
  WriteFile(
      staging / ("replace-backup-" + comp_a + "-job-r15a") / "composition.json",
      std::format("{{\"id\":\"{}\",\"components\":[{{\"role\":\"lm\",\"artifact\":\"{}\"}}]}}",
                  comp_a, dep_a));
  ASSERT_FALSE(fs::exists(installed_dir / comp_a));

  llmp::management::ArtifactLeaseTracker leases;
  auto blocked_a = llmp::management::RemoveArtifactQuiesced(installed_dir, dep_a, leases,
                                                            std::chrono::milliseconds(50));
  ASSERT_FALSE(blocked_a.has_value());
  EXPECT_NE(blocked_a.error().find(comp_a), std::string::npos);
  EXPECT_TRUE(fs::is_directory(installed_dir / comp_a));
  EXPECT_TRUE(fs::is_directory(installed_dir / dep_a));

  // Part B: A granted job that fails/cancels mid-replacement reconciles
  // `replace-backup-*` BEFORE releasing its dependency leases.
  const std::string dep_b(64, 'c');
  const std::string comp_b(64, 'd');
  WriteFile(installed_dir / dep_b / "manifest.json",
            std::format("{{\"id\":\"{}\",\"format_version\":1}}", dep_b));

  llmp::management::JobManager mgr(
      {.state_dir = state_dir,
       .installed_dir = installed_dir,
       .checkpoints_dir = ckpt_dir,
       .long_term_dir = std::nullopt,
       .jobs_cgroup_root = std::nullopt,
       .enforce_source_confinement = true,
       .leases = &leases},
      [&](llmp::management::JobExecutionContext& ctx)
          -> std::expected<llmp::management::JobExecutionResult, std::string> {
        const std::vector<std::string> deps = {dep_b};
        if (auto g = ctx.request_publish_grant(comp_b, deps); !g) {
          return std::unexpected(g.error());
        }
        // Simulate fallback replacement crash: old composition moved into
        // `.staging/replace-backup-<comp_b>-*`, `store/<comp_b>` absent.
        WriteFile(staging / ("replace-backup-" + comp_b + "-job-r15b") / "composition.json",
                  std::format(
                      "{{\"id\":\"{}\",\"components\":[{{\"role\":\"lm\",\"artifact\":\"{}\"}}]}}",
                      comp_b, dep_b));
        return std::unexpected("interrupted mid-replacement");
      });

  auto job = mgr.SubmitImportJob(ckpt_dir / "src", "interrupted-comp");
  ASSERT_TRUE(job.has_value()) << job.error();
  mgr.WaitAll();

  // The interrupted replacement must already be restored on disk before leases
  // were released, and DELETE on the referenced component must be refused.
  EXPECT_TRUE(fs::is_directory(installed_dir / comp_b));
  EXPECT_EQ(leases.ActiveLeases(dep_b), 0U);
  auto blocked_b = llmp::management::RemoveArtifactQuiesced(installed_dir, dep_b, leases,
                                                            std::chrono::milliseconds(50));
  ASSERT_FALSE(blocked_b.has_value());
  EXPECT_NE(blocked_b.error().find(comp_b), std::string::npos);
  EXPECT_TRUE(fs::is_directory(installed_dir / dep_b));

  // Part C: Deleting an artifact whose own `replace-backup-<id>-*` is sitting
  // in `.staging` (with `store/<id>` absent) reconciles and deletes it cleanly
  // rather than returning not-found and leaving it to resurrect later.
  const std::string target_c(64, 'e');
  const fs::path backup_c = staging / ("replace-backup-" + target_c + "-job-r15c");
  WriteFile(backup_c / "manifest.json",
            std::format("{{\"id\":\"{}\",\"format_version\":1}}", target_c));
  ASSERT_FALSE(fs::exists(installed_dir / target_c));
  auto deleted_c = llmp::management::RemoveArtifactQuiesced(installed_dir, target_c, leases,
                                                            std::chrono::milliseconds(50));
  ASSERT_TRUE(deleted_c.has_value()) << deleted_c.error();
  EXPECT_FALSE(fs::exists(installed_dir / target_c));
  EXPECT_FALSE(fs::exists(backup_c));
}

TEST(ManagementServerTest, StartupRecoveryReconcilesInterruptedReplacementForHttpGetAndDelete) {
  TempDir tmp("startup-reconcile-http-r17");
  const fs::path state_dir = tmp.path / "state";
  const fs::path jobs_dir = state_dir / "jobs";
  const fs::path installed_dir = tmp.path / "installed";
  const fs::path staging = installed_dir / ".staging";
  const fs::path ckpt_dir = tmp.path / "checkpoints";
  fs::create_directories(jobs_dir);
  fs::create_directories(installed_dir);
  fs::create_directories(ckpt_dir);

  const std::string dep_id(64, '1');
  const std::string comp_id(64, '2');
  const std::string late_id(64, '3');
  const std::string missing_id(64, '4');

  WriteFile(installed_dir / dep_id / "manifest.json",
            std::format("{{\"id\":\"{}\",\"format_version\":1}}", dep_id));
  WriteFile(
      staging / ("replace-backup-" + comp_id + "-job-r17") / "composition.json",
      std::format("{{\"id\":\"{}\",\"components\":[{{\"role\":\"lm\",\"artifact\":\"{}\"}}]}}",
                  comp_id, dep_id));
  ASSERT_FALSE(fs::exists(installed_dir / comp_id));

  // Seed a crashed running job whose lock is already free.
  const fs::path free_lock = tmp.path / "crashed-job.lock";
  WriteFile(free_lock, "");
  llmp::management::JobRecord crashed;
  crashed.id = "job-r17crash01";
  crashed.kind = "import";
  crashed.status = llmp::management::JobStatus::kRunning;
  crashed.target = (ckpt_dir / "src").string();
  crashed.conflict_key = crashed.target;
  crashed.submit_generation = 1;
  crashed.install_generation = 1;
  crashed.publication_granted = true;
  crashed.lock_file = free_lock.string();
  WriteFile(jobs_dir / (crashed.id + ".json"), llmp::management::SerializeJobRecord(crashed));

  llmp::management::ArtifactLeaseTracker leases;
  llmp::management::JobManager jobs({.state_dir = state_dir,
                                     .installed_dir = installed_dir,
                                     .checkpoints_dir = ckpt_dir,
                                     .long_term_dir = std::nullopt,
                                     .jobs_cgroup_root = std::nullopt,
                                     .enforce_source_confinement = true,
                                     .leases = &leases});
  auto settled = jobs.RecoverOnStartup();
  ASSERT_TRUE(settled.has_value()) << settled.error();
  EXPECT_EQ(*settled, 1U);
  EXPECT_TRUE(fs::is_directory(installed_dir / comp_id));

  llmp::management::ManagementServer server({.bind_address = "127.0.0.1",
                                             .port = 0,
                                             .endpoints = {},
                                             .installed_dir = installed_dir,
                                             .trace_dir = {},
                                             .bearer_token = std::nullopt,
                                             .allowed_hosts = {},
                                             .quiescence_timeout = std::chrono::seconds(1),
                                             .health_provider = {}},
                                            jobs, leases);
  ASSERT_TRUE(server.Start().has_value());
  const std::uint16_t port = server.port();

  // GET sees the restored composition (200, not 404).
  const std::string get_comp = RawHttpExchange(
      port,
      std::format("GET /llmp/v1/models/{} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n\r\n", comp_id, port));
  EXPECT_EQ(ParseStatusCode(get_comp), 200) << get_comp;

  // DELETE on the referenced component is refused with 409 because the restored
  // composition depends on it.
  const std::string del_dep = RawHttpExchange(
      port, std::format("DELETE /llmp/v1/models/{} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n"
                        "Content-Type: application/json\r\nContent-Length: 0\r\n\r\n",
                        dep_id, port));
  EXPECT_EQ(ParseStatusCode(del_dep), 409) << del_dep;
  EXPECT_TRUE(fs::is_directory(installed_dir / dep_id));

  // DELETE on the restored composition succeeds (200, not 404).
  const std::string del_comp = RawHttpExchange(
      port, std::format("DELETE /llmp/v1/models/{} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n"
                        "Content-Type: application/json\r\nContent-Length: 0\r\n\r\n",
                        comp_id, port));
  EXPECT_EQ(ParseStatusCode(del_comp), 200) << del_comp;
  EXPECT_FALSE(fs::exists(installed_dir / comp_id));

  // Even without another startup recovery, HTTP DELETE reconciles an
  // interrupted replace-backup-* instead of short-circuiting to 404.
  WriteFile(staging / ("replace-backup-" + late_id + "-job-r17b") / "manifest.json",
            std::format("{{\"id\":\"{}\",\"format_version\":1}}", late_id));
  ASSERT_FALSE(fs::exists(installed_dir / late_id));
  const std::string del_late = RawHttpExchange(
      port, std::format("DELETE /llmp/v1/models/{} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n"
                        "Content-Type: application/json\r\nContent-Length: 0\r\n\r\n",
                        late_id, port));
  EXPECT_EQ(ParseStatusCode(del_late), 200) << del_late;
  EXPECT_FALSE(fs::exists(installed_dir / late_id));

  // Genuinely absent artifact still returns 404.
  const std::string del_missing = RawHttpExchange(
      port, std::format("DELETE /llmp/v1/models/{} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n"
                        "Content-Type: application/json\r\nContent-Length: 0\r\n\r\n",
                        missing_id, port));
  EXPECT_EQ(ParseStatusCode(del_missing), 404) << del_missing;

  server.Stop();
}

TEST(QuiescenceRemovalTest, RefusesWhenStoreLockHeldDuringRestoration) {
  TempDir tmp("store-lock-busy-r17");
  const fs::path installed_dir = tmp.path / "installed";
  const fs::path staging = installed_dir / ".staging";
  fs::create_directories(installed_dir);

  const std::string dep_id(64, 'a');
  const std::string comp_id(64, 'b');
  WriteFile(installed_dir / dep_id / "manifest.json",
            std::format("{{\"id\":\"{}\",\"format_version\":1}}", dep_id));

  // Acquire StoreLock to simulate an active importer currently holding the
  // store lock while its composition is temporarily in `.staging/replace-backup-*`.
  {
    auto held_lock = llmp::import::StoreLock::Acquire(installed_dir);
    ASSERT_TRUE(held_lock.has_value()) << held_lock.error().ToString();
    WriteFile(
        staging / ("replace-backup-" + comp_id + "-job-r17") / "composition.json",
        std::format("{{\"id\":\"{}\",\"components\":[{{\"role\":\"lm\",\"artifact\":\"{}\"}}]}}",
                    comp_id, dep_id));
    ASSERT_FALSE(fs::exists(installed_dir / comp_id));

    llmp::management::ArtifactLeaseTracker leases;
    auto blocked = llmp::management::RemoveArtifactQuiesced(installed_dir, dep_id, leases,
                                                            std::chrono::milliseconds(50));
    ASSERT_FALSE(blocked.has_value());
    EXPECT_NE(blocked.error().find("store is busy"), std::string::npos) << blocked.error();
    EXPECT_TRUE(fs::is_directory(installed_dir / dep_id));
  }

  // Once StoreLock is released, RemoveArtifactQuiesced reconciles the backup
  // under StoreLock and refuses deletion because comp_id references dep_id.
  llmp::management::ArtifactLeaseTracker leases;
  auto blocked_after = llmp::management::RemoveArtifactQuiesced(installed_dir, dep_id, leases,
                                                                std::chrono::milliseconds(50));
  ASSERT_FALSE(blocked_after.has_value());
  EXPECT_NE(blocked_after.error().find(comp_id), std::string::npos) << blocked_after.error();
  EXPECT_TRUE(fs::is_directory(installed_dir / comp_id));
  EXPECT_TRUE(fs::is_directory(installed_dir / dep_id));
}

TEST(QuiescenceRemovalTest, FailedRemovalGenerationPersistRollsBackMoveAndMemory) {
  TempDir tmp("removal-gen-rollback-r17");
  const fs::path state_dir = tmp.path / "state";
  const fs::path jobs_dir = state_dir / "jobs";
  const fs::path installed_dir = tmp.path / "installed";
  fs::create_directories(jobs_dir);
  fs::create_directories(installed_dir);

  const std::string art_id(64, '6');
  const std::string manifest_body = std::format("{{\"id\":\"{}\",\"format_version\":1}}\n", art_id);
  WriteFile(installed_dir / art_id / "manifest.json", manifest_body);

  llmp::management::ArtifactLeaseTracker leases;
  const fs::path gen_file = jobs_dir / "removal_generations.json";
  ASSERT_TRUE(leases.AttachRemovalGenerationFile(gen_file).has_value());
  EXPECT_EQ(leases.RemovalGeneration(art_id), 0U);

  // Obstruct `removal_generations.json` with a directory so AtomicWriteFile's
  // rename fails with EISDIR.
  fs::create_directories(gen_file);

  auto failed_rm = llmp::management::RemoveArtifactQuiesced(installed_dir, art_id, leases,
                                                            std::chrono::milliseconds(50));
  ASSERT_FALSE(failed_rm.has_value());
  EXPECT_TRUE(fs::is_directory(installed_dir / art_id));
  EXPECT_EQ(ReadFile(installed_dir / art_id / "manifest.json"), manifest_body);
  EXPECT_EQ(leases.RemovalGeneration(art_id), 0U);

  // Verify no stranded `removed-*` directory remains in `.staging`.
  const fs::path staging = installed_dir / ".staging";
  if (fs::is_directory(staging)) {
    for (const auto& entry : fs::directory_iterator(staging)) {
      const std::string name = entry.path().filename().string();
      EXPECT_FALSE(name.starts_with("removed-")) << "stranded tombstone: " << name;
    }
  }

  // Remove the obstruction and verify DELETE now succeeds cleanly.
  fs::remove_all(gen_file);
  auto ok_rm = llmp::management::RemoveArtifactQuiesced(installed_dir, art_id, leases,
                                                        std::chrono::milliseconds(50));
  ASSERT_TRUE(ok_rm.has_value()) << ok_rm.error();
  EXPECT_FALSE(fs::exists(installed_dir / art_id));
  EXPECT_GT(leases.RemovalGeneration(art_id), 0U);

  // Also test rollback when an artifact ALREADY had a prior removal generation.
  const std::uint64_t prev_gen = leases.RemovalGeneration(art_id);
  WriteFile(installed_dir / art_id / "manifest.json", manifest_body);
  fs::remove(gen_file);
  fs::create_directories(gen_file);

  auto failed_rm2 = llmp::management::RemoveArtifactQuiesced(installed_dir, art_id, leases,
                                                             std::chrono::milliseconds(50));
  ASSERT_FALSE(failed_rm2.has_value());
  EXPECT_TRUE(fs::is_directory(installed_dir / art_id));
  EXPECT_EQ(leases.RemovalGeneration(art_id), prev_gen);

  // Verify an orphaned `.staging/removed-*` tombstone (e.g. from a crash after
  // RecordRemovalDurable succeeded and before remove_all finished) is swept by
  // StoreLock::Acquire without resurrecting the deleted artifact.
  const std::string swept_id(64, '7');
  const fs::path orphan_tomb = staging / ("removed-" + swept_id + "-deadbeefcafe");
  WriteFile(orphan_tomb / "manifest.json",
            std::format("{{\"id\":\"{}\",\"format_version\":1}}\n", swept_id));
  ASSERT_TRUE(fs::is_directory(orphan_tomb));
  {
    auto lock = llmp::import::StoreLock::Acquire(installed_dir);
    ASSERT_TRUE(lock.has_value()) << lock.error().ToString();
  }
  EXPECT_FALSE(fs::exists(orphan_tomb));
  EXPECT_FALSE(fs::exists(installed_dir / swept_id));
}

TEST(JobManagerTest, QueuedSuccessorNeverSeesBusyStoreLockFromPredecessorCleanup) {
  TempDir tmp("queued-store-lock-order-r17");
  const fs::path state_dir = tmp.path / "state";
  const fs::path installed_dir = tmp.path / "installed";
  const fs::path staging = installed_dir / ".staging";
  const fs::path ckpt_dir = tmp.path / "checkpoints";
  fs::create_directories(installed_dir);
  fs::create_directories(ckpt_dir / "src");

  llmp::management::ArtifactLeaseTracker leases;
  for (int iter = 0; iter < 10; ++iter) {
    const char hex_digit = static_cast<char>('0' + (iter % 10));
    const std::string art_id(64, hex_digit);
    std::atomic<bool> j1_started{false};
    std::atomic<bool> release_j1{false};
    std::atomic<int> call_count{0};

    llmp::management::JobManager mgr(
        {.state_dir = state_dir,
         .installed_dir = installed_dir,
         .checkpoints_dir = ckpt_dir,
         .long_term_dir = std::nullopt,
         .jobs_cgroup_root = std::nullopt,
         .enforce_source_confinement = true,
         .leases = &leases},
        [&](llmp::management::JobExecutionContext& ctx)
            -> std::expected<llmp::management::JobExecutionResult, std::string> {
          const int which = call_count.fetch_add(1);
          if (which == 0) {
            j1_started.store(true);
            while (!release_j1.load()) {
              std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            if (auto g = ctx.request_publish_grant(art_id, {}); !g) {
              return std::unexpected(g.error());
            }
            // Leave a replace-backup-* so j1's cleanup actually acquires
            // StoreLock and performs reconciliation.
            WriteFile(staging / ("replace-backup-" + art_id + "-job-r17") / "manifest.json",
                      std::format("{{\"id\":\"{}\",\"format_version\":1}}", art_id));
            return std::unexpected("simulated interrupted replacement");
          }
          // Successor job immediately acquires StoreLock as its very first action.
          auto lock = llmp::import::StoreLock::Acquire(installed_dir);
          if (!lock) {
            return std::unexpected(
                std::format("successor hit busy StoreLock: {}", lock.error().ToString()));
          }
          if (!fs::is_directory(installed_dir / art_id)) {
            return std::unexpected("predecessor backup was not reconciled before successor ran");
          }
          return llmp::management::JobExecutionResult{.result_artifact_id = art_id};
        });

    auto j1 = mgr.SubmitImportJob(ckpt_dir / "src", "same-key-r17");
    ASSERT_TRUE(j1.has_value()) << j1.error();
    while (!j1_started.load()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    auto j2 = mgr.SubmitImportJob(ckpt_dir / "src", "same-key-r17");
    ASSERT_TRUE(j2.has_value()) << j2.error();
    EXPECT_EQ(j2->status, llmp::management::JobStatus::kQueued);

    release_j1.store(true);
    mgr.WaitAll();

    auto j2_done = mgr.GetJob(j2->id);
    ASSERT_TRUE(j2_done.has_value());
    EXPECT_EQ(j2_done->status, llmp::management::JobStatus::kSucceeded)
        << "iter " << iter << ": " << j2_done->error;
    std::error_code ec;
    fs::remove_all(installed_dir / art_id, ec);
  }
}

TEST(JobManagerTest, ReconcileStoreBeforeStartupRestoresInterruptedBackupBeforeOpeningModels) {
  TempDir tmp("startup-reconcile-r18");
  const fs::path installed_dir = tmp.path / "installed";
  const fs::path staging = installed_dir / ".staging";
  fs::create_directories(installed_dir);

  // When `.staging` does not exist, startup reconciliation is a clean no-op
  // and does not create `.staging`.
  ASSERT_TRUE(llmp::management::ReconcileStoreBeforeStartup(installed_dir).has_value());
  EXPECT_FALSE(fs::exists(staging));

  // Simulate a configured composition whose only copy is in
  // `.staging/replace-backup-<comp_id>-interrupted` referencing `dep_id`.
  const std::string dep_id(64, 'a');
  const std::string comp_id(64, 'b');
  WriteFile(installed_dir / dep_id / "manifest.json",
            std::format("{{\"id\":\"{}\",\"format_version\":1}}\n", dep_id));
  const fs::path backup_dir = staging / ("replace-backup-" + comp_id + "-interrupted");
  WriteFile(
      backup_dir / "composition.json",
      std::format("{{\"id\":\"{}\",\"components\":[{{\"artifact\":\"{}\"}}]}}\n", comp_id, dep_id));

  ASSERT_FALSE(fs::exists(installed_dir / comp_id));
  ASSERT_TRUE(fs::is_directory(backup_dir));

  // Reconciling before opening configured models restores `comp_id` in place
  // without starting any JobManager or queued jobs.
  auto reconciled = llmp::management::ReconcileStoreBeforeStartup(installed_dir);
  ASSERT_TRUE(reconciled.has_value()) << reconciled.error();
  EXPECT_TRUE(fs::is_directory(installed_dir / comp_id));
  EXPECT_FALSE(fs::exists(backup_dir));

  // Configured model lease acquisition now sees the restored composition and
  // its referenced component.
  llmp::config::ModelEntry model;
  model.name = "restored-comp";
  model.composition = comp_id;
  std::vector<llmp::config::ModelEntry> models = {model};
  llmp::management::ArtifactLeaseTracker leases;
  auto acquired = llmp::management::AcquireConfiguredArtifactLeases(models, leases, installed_dir);
  ASSERT_TRUE(acquired.has_value()) << acquired.error();
  EXPECT_EQ(leases.ActiveLeases(comp_id), 1U);
  EXPECT_EQ(leases.ActiveLeases(dep_id), 1U);
}

TEST(QuiescenceRemovalTest, FailedBackupRecoveryBlocksStoreLockAndComponentDelete) {
  if (::geteuid() == 0) {
    GTEST_SKIP() << "chmod 0555 does not block rename when running as root";
  }
  TempDir tmp("backup-recovery-error-r18");
  const fs::path installed_dir = tmp.path / "installed";
  const fs::path staging = installed_dir / ".staging";
  fs::create_directories(staging);

  const std::string dep_id(64, 'c');
  const std::string comp_id(64, 'd');
  WriteFile(installed_dir / dep_id / "manifest.json",
            std::format("{{\"id\":\"{}\",\"format_version\":1}}\n", dep_id));
  const fs::path backup_dir = staging / ("replace-backup-" + comp_id + "-interrupted");
  WriteFile(
      backup_dir / "composition.json",
      std::format("{{\"id\":\"{}\",\"components\":[{{\"artifact\":\"{}\"}}]}}\n", comp_id, dep_id));

  struct ChmodGuard {
    fs::path path;
    ~ChmodGuard() { ::chmod(path.c_str(), 0755); }
  } guard{installed_dir};

  // Make `installed_dir` read-only while keeping `.staging` writable so
  // `LockFile::Acquire` succeeds but `RecoverInterruptedReplacements`'s
  // `RenameNoReplace(backup, installed_dir / comp_id)` fails with EACCES.
  ASSERT_EQ(::chmod(installed_dir.c_str(), 0555), 0);

  auto lock_fail = llmp::import::StoreLock::Acquire(installed_dir);
  EXPECT_FALSE(lock_fail.has_value());

  llmp::management::ArtifactLeaseTracker leases;
  auto rm_fail = llmp::management::RemoveArtifactQuiesced(installed_dir, dep_id, leases,
                                                          std::chrono::milliseconds(50));
  ASSERT_FALSE(rm_fail.has_value());
  EXPECT_TRUE(fs::is_directory(installed_dir / dep_id));
  EXPECT_TRUE(fs::is_directory(backup_dir));

  // Restore write permission and verify StoreLock restores the composition
  // and keeps the referenced component protected from DELETE.
  ASSERT_EQ(::chmod(installed_dir.c_str(), 0755), 0);
  {
    auto lock_ok = llmp::import::StoreLock::Acquire(installed_dir);
    ASSERT_TRUE(lock_ok.has_value()) << lock_ok.error().ToString();
  }
  EXPECT_TRUE(fs::is_directory(installed_dir / comp_id));
  EXPECT_TRUE(fs::is_directory(installed_dir / dep_id));
  EXPECT_FALSE(fs::exists(backup_dir));

  auto rm_blocked = llmp::management::RemoveArtifactQuiesced(installed_dir, dep_id, leases,
                                                             std::chrono::milliseconds(50));
  ASSERT_FALSE(rm_blocked.has_value());
  EXPECT_NE(rm_blocked.error().find(comp_id), std::string::npos) << rm_blocked.error();
  EXPECT_TRUE(fs::is_directory(installed_dir / dep_id));
}

TEST(QuiescenceRemovalTest, UncommittedRemovalFailureNeverMovesTargetOrLeavesTombstone) {
  TempDir tmp("uncommitted-remove-r18");
  const fs::path state_dir = tmp.path / "state";
  const fs::path jobs_dir = state_dir / "jobs";
  const fs::path installed_dir = tmp.path / "installed";
  const fs::path staging = installed_dir / ".staging";
  fs::create_directories(jobs_dir);
  fs::create_directories(staging);

  const std::string art_id(64, 'e');
  const std::string manifest_body = std::format("{{\"id\":\"{}\",\"format_version\":1}}\n", art_id);
  WriteFile(installed_dir / art_id / "manifest.json", manifest_body);

  llmp::management::ArtifactLeaseTracker leases;
  const fs::path gen_file = jobs_dir / "removal_generations.json";
  ASSERT_TRUE(leases.AttachRemovalGenerationFile(gen_file).has_value());

  // Obstruct `removal_generations.json` so RecordRemovalDurable fails.
  fs::create_directories(gen_file);

  // Even if `installed_dir` is read-only (making any rollback rename
  // impossible), RecordRemovalDurable runs before moving `target`, so the
  // artifact stays untouched at `store/<id>` with zero tombstones in staging.
  struct ChmodGuard {
    fs::path path;
    ~ChmodGuard() { ::chmod(path.c_str(), 0755); }
  } guard{installed_dir};
  if (::geteuid() != 0) {
    ASSERT_EQ(::chmod(installed_dir.c_str(), 0555), 0);
  }

  auto failed_rm = llmp::management::RemoveArtifactQuiesced(installed_dir, art_id, leases,
                                                            std::chrono::milliseconds(50));
  ASSERT_FALSE(failed_rm.has_value());
  EXPECT_TRUE(fs::is_directory(installed_dir / art_id));
  EXPECT_EQ(ReadFile(installed_dir / art_id / "manifest.json"), manifest_body);
  EXPECT_EQ(leases.RemovalGeneration(art_id), 0U);
  for (const auto& entry : fs::directory_iterator(staging)) {
    const std::string name = entry.path().filename().string();
    EXPECT_FALSE(name.starts_with("removed-")) << "unexpected tombstone: " << name;
  }

  // Restore permissions and remove the obstruction: DELETE succeeds cleanly.
  ASSERT_EQ(::chmod(installed_dir.c_str(), 0755), 0);
  fs::remove_all(gen_file);
  auto ok_rm = llmp::management::RemoveArtifactQuiesced(installed_dir, art_id, leases,
                                                        std::chrono::milliseconds(50));
  ASSERT_TRUE(ok_rm.has_value()) << ok_rm.error();
  EXPECT_FALSE(fs::exists(installed_dir / art_id));
  const std::uint64_t gen1 = leases.RemovalGeneration(art_id);
  EXPECT_GT(gen1, 0U);

  // Reinstall the same ID with a leftover committed `removed-*` tombstone in
  // `.staging`, then DELETE again: succeeds cleanly and sweeps the tombstone.
  WriteFile(installed_dir / art_id / "manifest.json", manifest_body);
  const fs::path stale_tomb = staging / ("removed-" + art_id + "-stale1234567");
  WriteFile(stale_tomb / "manifest.json", manifest_body);
  ASSERT_TRUE(fs::is_directory(stale_tomb));

  auto ok_rm2 = llmp::management::RemoveArtifactQuiesced(installed_dir, art_id, leases,
                                                         std::chrono::milliseconds(50));
  ASSERT_TRUE(ok_rm2.has_value()) << ok_rm2.error();
  EXPECT_FALSE(fs::exists(installed_dir / art_id));
  EXPECT_FALSE(fs::exists(stale_tomb));
  EXPECT_GT(leases.RemovalGeneration(art_id), gen1);
}

TEST(QuiescenceRemovalTest, BrokenSymlinkAtDestinationBlocksRecoveryAndPreservesBackup) {
  TempDir tmp("broken-symlink-recovery-r18");
  const fs::path installed_dir = tmp.path / "installed";
  const fs::path staging = installed_dir / ".staging";
  fs::create_directories(staging);

  const std::string art_id(64, 'f');
  const fs::path backup_dir = staging / ("replace-backup-" + art_id + "-interrupted");
  WriteFile(backup_dir / "manifest.json",
            std::format("{{\"id\":\"{}\",\"format_version\":1}}\n", art_id));

  // Obstruct `store/<art_id>` with a broken symlink: `StoreLock::Acquire` must
  // fail rather than treating the symlink as a valid published directory and
  // sweeping the backup.
  fs::create_symlink(tmp.path / "nonexistent-target", installed_dir / art_id);

  auto lock_fail = llmp::import::StoreLock::Acquire(installed_dir);
  EXPECT_FALSE(lock_fail.has_value());
  EXPECT_TRUE(fs::is_directory(backup_dir));

  // Removing the obstruction allows `StoreLock::Acquire` to restore the backup.
  fs::remove(installed_dir / art_id);
  {
    auto lock_ok = llmp::import::StoreLock::Acquire(installed_dir);
    ASSERT_TRUE(lock_ok.has_value()) << lock_ok.error().ToString();
  }
  EXPECT_TRUE(fs::is_directory(installed_dir / art_id));
  EXPECT_FALSE(fs::exists(backup_dir));
}

TEST(QuiescenceRemovalTest, FailedDeleteMoveRollsBackRemovalGenerationForQueuedReplacement) {
  if (::geteuid() == 0) {
    GTEST_SKIP() << "chmod 0555 does not block rename when running as root";
  }
  TempDir tmp("failed-move-rollback-r19");
  const fs::path state_dir = tmp.path / "state";
  const fs::path jobs_dir = state_dir / "jobs";
  const fs::path installed_dir = tmp.path / "installed";
  const fs::path staging = installed_dir / ".staging";
  const fs::path ckpt_dir = tmp.path / "checkpoints";
  fs::create_directories(jobs_dir);
  fs::create_directories(staging);
  fs::create_directories(ckpt_dir / "src");

  const std::string art_id(64, 'a');
  const std::string manifest_body = std::format("{{\"id\":\"{}\",\"format_version\":1}}\n", art_id);
  WriteFile(installed_dir / art_id / "manifest.json", manifest_body);

  llmp::management::ArtifactLeaseTracker leases1;
  const fs::path gen_file = jobs_dir / "removal_generations.json";
  ASSERT_TRUE(leases1.AttachRemovalGenerationFile(gen_file).has_value());

  // Queue a replacement job at generation N before the failed DELETE.
  const std::uint64_t queued_gen = leases1.NextGeneration();
  llmp::management::JobRecord queued_job;
  queued_job.id = "job-r19queued01";
  queued_job.kind = "import";
  queued_job.status = llmp::management::JobStatus::kQueued;
  queued_job.target = (ckpt_dir / "src").string();
  queued_job.conflict_key = "replace-r19";
  queued_job.submit_generation = queued_gen;
  queued_job.install_generation = queued_gen;
  queued_job.lock_file = (jobs_dir / "job-r19queued01.lock").string();
  WriteFile(jobs_dir / (queued_job.id + ".json"), llmp::management::SerializeJobRecord(queued_job));

  struct ChmodGuard {
    fs::path path;
    ~ChmodGuard() { ::chmod(path.c_str(), 0755); }
  } guard{installed_dir};

  // Temporarily make `installed_dir` read-only while keeping `jobs_dir` and
  // `.staging` writable so `RecordRemovalDurable` succeeds but
  // `RenameNoReplace(target, tomb)` fails with EACCES.
  ASSERT_EQ(::chmod(installed_dir.c_str(), 0555), 0);

  auto failed_rm = llmp::management::RemoveArtifactQuiesced(installed_dir, art_id, leases1,
                                                            std::chrono::milliseconds(50));
  ASSERT_FALSE(failed_rm.has_value());
  EXPECT_NE(failed_rm.error().find("cannot move artifact"), std::string::npos) << failed_rm.error();
  EXPECT_TRUE(fs::is_directory(installed_dir / art_id));
  EXPECT_EQ(leases1.RemovalGeneration(art_id), 0U);

  ASSERT_EQ(::chmod(installed_dir.c_str(), 0755), 0);

  // Recover into a fresh ArtifactLeaseTracker + JobManager: the queued
  // replacement at gen N must NOT be rejected as stale across restarts.
  llmp::management::ArtifactLeaseTracker leases2;
  llmp::management::JobManager mgr2(
      {.state_dir = state_dir,
       .installed_dir = installed_dir,
       .checkpoints_dir = ckpt_dir,
       .long_term_dir = std::nullopt,
       .jobs_cgroup_root = std::nullopt,
       .enforce_source_confinement = true,
       .leases = &leases2},
      [&](llmp::management::JobExecutionContext& ctx)
          -> std::expected<llmp::management::JobExecutionResult, std::string> {
        if (auto g = ctx.request_publish_grant(art_id, {}); !g) {
          return std::unexpected(g.error());
        }
        return llmp::management::JobExecutionResult{.result_artifact_id = art_id};
      });
  auto recovered2 = mgr2.RecoverOnStartup();
  ASSERT_TRUE(recovered2.has_value()) << recovered2.error();
  mgr2.WaitAll();

  EXPECT_EQ(leases2.RemovalGeneration(art_id), 0U);
  auto done_job = mgr2.GetJob(queued_job.id);
  ASSERT_TRUE(done_job.has_value());
  EXPECT_EQ(done_job->status, llmp::management::JobStatus::kSucceeded) << done_job->error;

  // Verify that a subsequent SUCCESSFUL DELETE DOES block an earlier-queued job
  // across restart.
  const std::uint64_t stale_gen = leases2.NextGeneration();
  llmp::management::JobRecord stale_job;
  stale_job.id = "job-r19stale02";
  stale_job.kind = "import";
  stale_job.status = llmp::management::JobStatus::kQueued;
  stale_job.target = (ckpt_dir / "src").string();
  stale_job.conflict_key = "replace-r19-stale";
  stale_job.submit_generation = stale_gen;
  stale_job.install_generation = stale_gen;
  stale_job.lock_file = (jobs_dir / "job-r19stale02.lock").string();
  WriteFile(jobs_dir / (stale_job.id + ".json"), llmp::management::SerializeJobRecord(stale_job));

  auto ok_rm = llmp::management::RemoveArtifactQuiesced(installed_dir, art_id, leases2,
                                                        std::chrono::milliseconds(50));
  ASSERT_TRUE(ok_rm.has_value()) << ok_rm.error();
  EXPECT_FALSE(fs::exists(installed_dir / art_id));
  EXPECT_GT(leases2.RemovalGeneration(art_id), stale_gen);

  llmp::management::ArtifactLeaseTracker leases3;
  llmp::management::JobManager mgr3(
      {.state_dir = state_dir,
       .installed_dir = installed_dir,
       .checkpoints_dir = ckpt_dir,
       .long_term_dir = std::nullopt,
       .jobs_cgroup_root = std::nullopt,
       .enforce_source_confinement = true,
       .leases = &leases3},
      [&](llmp::management::JobExecutionContext& ctx)
          -> std::expected<llmp::management::JobExecutionResult, std::string> {
        if (auto g = ctx.request_publish_grant(art_id, {}); !g) {
          return std::unexpected(g.error());
        }
        return llmp::management::JobExecutionResult{.result_artifact_id = art_id};
      });
  auto recovered3 = mgr3.RecoverOnStartup();
  ASSERT_TRUE(recovered3.has_value()) << recovered3.error();
  mgr3.WaitAll();

  auto stale_done = mgr3.GetJob(stale_job.id);
  ASSERT_TRUE(stale_done.has_value());
  EXPECT_EQ(stale_done->status, llmp::management::JobStatus::kFailed);
  EXPECT_NE(stale_done->error.find("was removed after job"), std::string::npos)
      << stale_done->error;
}

TEST(QuiescenceRemovalTest, DirectorySyncFailuresFailClosedAndPreserveTombstone) {
  TempDir tmp("dir-sync-failures-r19");
  const fs::path state_dir = tmp.path / "state";
  const fs::path jobs_dir = state_dir / "jobs";
  const fs::path installed_dir = tmp.path / "installed";
  const fs::path staging = installed_dir / ".staging";
  const fs::path ckpt_dir = tmp.path / "checkpoints";
  fs::create_directories(jobs_dir);
  fs::create_directories(staging);
  fs::create_directories(ckpt_dir);

  auto count_tombstones = [&](std::string_view art_id) -> std::size_t {
    std::size_t count = 0;
    const std::string prefix = "removed-" + std::string(art_id) + "-";
    if (!fs::is_directory(staging)) return 0;
    for (const auto& entry : fs::directory_iterator(staging)) {
      if (entry.path().filename().string().starts_with(prefix)) ++count;
    }
    return count;
  };

  llmp::management::ArtifactLeaseTracker leases;
  const fs::path gen_file = jobs_dir / "removal_generations.json";
  ASSERT_TRUE(leases.AttachRemovalGenerationFile(gen_file).has_value());

  // 1. State-directory (`jobs_dir`) sync failure during RecordRemovalDurable:
  //    returns error, rolls back in-memory generation, leaves target untouched,
  //    and leaves zero tombstones.
  const std::string art_state(64, '1');
  WriteFile(installed_dir / art_state / "manifest.json",
            std::format("{{\"id\":\"{}\",\"format_version\":1}}\n", art_state));
  {
    llmp::management::detail::ScopedDirSyncHookForTesting hook(
        [&](const fs::path& dir) -> std::optional<std::string> {
          if (dir == jobs_dir) return std::string("injected EIO on state dir");
          return std::nullopt;
        });
    auto res = llmp::management::RemoveArtifactQuiesced(installed_dir, art_state, leases,
                                                        std::chrono::milliseconds(50));
    ASSERT_FALSE(res.has_value());
    EXPECT_NE(res.error().find("injected EIO on state dir"), std::string::npos) << res.error();
    EXPECT_TRUE(fs::is_directory(installed_dir / art_state));
    EXPECT_EQ(leases.RemovalGeneration(art_state), 0U);
    EXPECT_EQ(count_tombstones(art_state), 0U);
  }

  // 2. Installed-store sync failure after RenameNoReplace(target, tomb):
  //    HTTP DELETE returns 409 (not 200), tombstone is preserved in `.staging`,
  //    and removal generation is NOT rolled back.
  llmp::management::JobManager jobs({.state_dir = state_dir,
                                     .installed_dir = installed_dir,
                                     .checkpoints_dir = ckpt_dir,
                                     .long_term_dir = std::nullopt,
                                     .jobs_cgroup_root = std::nullopt,
                                     .enforce_source_confinement = true,
                                     .leases = &leases});
  llmp::management::ManagementServer server({.bind_address = "127.0.0.1",
                                             .port = 0,
                                             .endpoints = {},
                                             .installed_dir = installed_dir,
                                             .trace_dir = {},
                                             .bearer_token = std::nullopt,
                                             .allowed_hosts = {},
                                             .quiescence_timeout = std::chrono::seconds(1),
                                             .health_provider = {}},
                                            jobs, leases);
  ASSERT_TRUE(server.Start().has_value());
  const std::uint16_t port = server.port();

  const std::string art_store(64, '2');
  WriteFile(installed_dir / art_store / "manifest.json",
            std::format("{{\"id\":\"{}\",\"format_version\":1}}\n", art_store));
  {
    llmp::management::detail::ScopedDirSyncHookForTesting hook(
        [&](const fs::path& dir) -> std::optional<std::string> {
          if (dir == installed_dir) return std::string("injected EIO on installed store");
          return std::nullopt;
        });
    const std::string resp = RawHttpExchange(
        port, std::format("DELETE /llmp/v1/models/{} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n"
                          "Content-Type: application/json\r\nContent-Length: 0\r\n\r\n",
                          art_store, port));
    EXPECT_EQ(ParseStatusCode(resp), 409) << resp;
    EXPECT_NE(resp.find("injected EIO on installed store"), std::string::npos) << resp;
    EXPECT_FALSE(fs::exists(installed_dir / art_store));
    EXPECT_EQ(count_tombstones(art_store), 1U);
    EXPECT_GT(leases.RemovalGeneration(art_store), 0U);
  }

  // 3. `.staging` sync failure after RenameNoReplace(target, tomb):
  //    HTTP DELETE returns 409 (not 200), tombstone is preserved in `.staging`,
  //    and removal generation is NOT rolled back.
  const std::string art_staging(64, '3');
  WriteFile(installed_dir / art_staging / "manifest.json",
            std::format("{{\"id\":\"{}\",\"format_version\":1}}\n", art_staging));
  {
    llmp::management::detail::ScopedDirSyncHookForTesting hook(
        [&](const fs::path& dir) -> std::optional<std::string> {
          if (dir == staging) return std::string("injected EIO on staging dir");
          return std::nullopt;
        });
    const std::string resp = RawHttpExchange(
        port, std::format("DELETE /llmp/v1/models/{} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n"
                          "Content-Type: application/json\r\nContent-Length: 0\r\n\r\n",
                          art_staging, port));
    EXPECT_EQ(ParseStatusCode(resp), 409) << resp;
    EXPECT_NE(resp.find("injected EIO on staging dir"), std::string::npos) << resp;
    EXPECT_FALSE(fs::exists(installed_dir / art_staging));
    EXPECT_EQ(count_tombstones(art_staging), 1U);
    EXPECT_GT(leases.RemovalGeneration(art_staging), 0U);
  }

  server.Stop();
}

TEST(JobManagerTest, FailedSubmitAndRetryPersistLeaveNoQueuedJobOrMutatedRecord) {
  TempDir tmp("failed-submit-retry-persist-r20");
  const fs::path state_dir = tmp.path / "state";
  const fs::path jobs_dir = state_dir / "jobs";
  const fs::path installed_dir = tmp.path / "installed";
  const fs::path ckpt_dir = tmp.path / "checkpoints";
  fs::create_directories(jobs_dir);
  fs::create_directories(installed_dir);
  fs::create_directories(ckpt_dir / "src");

  std::atomic<int> exec_calls{0};
  llmp::management::JobManager mgr(
      {.state_dir = state_dir,
       .installed_dir = installed_dir,
       .checkpoints_dir = ckpt_dir,
       .long_term_dir = std::nullopt,
       .jobs_cgroup_root = std::nullopt,
       .enforce_source_confinement = true},
      [&](llmp::management::JobExecutionContext&)
          -> std::expected<llmp::management::JobExecutionResult, std::string> {
        ++exec_calls;
        return std::unexpected("intentional failure");
      });

  // 1. Submit fails on parent-dir sync after rename: rejected SubmitImportJob
  //    must unlink the brand-new job file so restart recovery does not run it.
  {
    llmp::management::detail::ScopedDirSyncHookForTesting hook(
        [&](const fs::path& dir) -> std::optional<std::string> {
          if (dir == jobs_dir) return std::string("injected EIO on jobs_dir");
          return std::nullopt;
        });
    auto sub = mgr.SubmitImportJob(ckpt_dir / "src", "conflict-a");
    ASSERT_FALSE(sub.has_value());
    EXPECT_TRUE(mgr.ListJobs().empty());
  }
  for (const auto& entry : fs::directory_iterator(jobs_dir)) {
    EXPECT_NE(entry.path().extension(), ".json")
        << "unexpected leftover job file: " << entry.path();
  }

  // 2. Submit a real failing job, then inject a sync failure on RetryJob:
  //    both the live record and on-disk record must stay kFailed.
  auto failed_job = mgr.SubmitImportJob(ckpt_dir / "src", "conflict-b");
  ASSERT_TRUE(failed_job.has_value()) << failed_job.error();
  mgr.WaitAll();
  ASSERT_EQ(exec_calls.load(), 1);
  auto before_retry = mgr.GetJob(failed_job->id);
  ASSERT_TRUE(before_retry.has_value());
  ASSERT_EQ(before_retry->status, llmp::management::JobStatus::kFailed);

  {
    llmp::management::detail::ScopedDirSyncHookForTesting hook(
        [&](const fs::path& dir) -> std::optional<std::string> {
          if (dir == jobs_dir) return std::string("injected EIO on jobs_dir");
          return std::nullopt;
        });
    auto retried = mgr.RetryJob(failed_job->id);
    ASSERT_FALSE(retried.has_value());
  }
  auto after_failed_retry = mgr.GetJob(failed_job->id);
  ASSERT_TRUE(after_failed_retry.has_value());
  EXPECT_EQ(after_failed_retry->status, llmp::management::JobStatus::kFailed);
  EXPECT_EQ(after_failed_retry->retries, before_retry->retries);

  // Restart into a fresh JobManager: neither the rejected submit nor the
  // rejected retry should run on startup recovery.
  llmp::management::JobManager mgr2(
      {.state_dir = state_dir,
       .installed_dir = installed_dir,
       .checkpoints_dir = ckpt_dir,
       .long_term_dir = std::nullopt,
       .jobs_cgroup_root = std::nullopt,
       .enforce_source_confinement = true},
      [&](llmp::management::JobExecutionContext&)
          -> std::expected<llmp::management::JobExecutionResult, std::string> {
        ++exec_calls;
        return llmp::management::JobExecutionResult{.result_artifact_id = std::string(64, 'b')};
      });
  ASSERT_TRUE(mgr2.RecoverOnStartup().has_value());
  mgr2.WaitAll();
  EXPECT_EQ(exec_calls.load(), 1);
  EXPECT_EQ(mgr2.ListJobs().size(), 1U);
  auto recovered = mgr2.GetJob(failed_job->id);
  ASSERT_TRUE(recovered.has_value());
  EXPECT_EQ(recovered->status, llmp::management::JobStatus::kFailed);
}

TEST(ManagementServerTest, InstallJobAndReloadRoutes) {
  TempDir tmp("mgmt-install-reload");
  const fs::path state_dir = tmp.path / "state";
  const fs::path installed_dir = tmp.path / "installed";
  const fs::path ckpt_dir = tmp.path / "checkpoints";
  fs::create_directories(state_dir);
  fs::create_directories(installed_dir);
  fs::create_directories(ckpt_dir);

  std::string seen_target;
  std::vector<std::string> seen_args;
  llmp::management::JobManager jobs(
      {.state_dir = state_dir,
       .installed_dir = installed_dir,
       .checkpoints_dir = ckpt_dir,
       .long_term_dir = std::nullopt,
       .jobs_cgroup_root = std::nullopt,
       .enforce_source_confinement = true},
      [&](llmp::management::JobExecutionContext& ctx)
          -> std::expected<llmp::management::JobExecutionResult, std::string> {
        seen_target = ctx.record.target;
        seen_args = ctx.record.args;
        return llmp::management::JobExecutionResult{.result_artifact_id = std::string(64, 'd')};
      });

  // Direct JobManager::SubmitInstallJob validation rejects option injection & bad specs.
  auto make_install = [](std::string repo, std::optional<std::string> quant = std::nullopt,
                         std::optional<std::string> endpoint = std::nullopt) {
    llmp::management::InstallJobRequest r;
    r.repo_spec = std::move(repo);
    r.quant = std::move(quant);
    r.endpoint = std::move(endpoint);
    return r;
  };
  EXPECT_FALSE(jobs.SubmitInstallJob(make_install("--evil")).has_value());
  EXPECT_FALSE(jobs.SubmitInstallJob(make_install("no-slash")).has_value());
  EXPECT_FALSE(jobs.SubmitInstallJob(make_install("org/repo@../escape")).has_value());
  EXPECT_FALSE(jobs.SubmitInstallJob(make_install("org/repo", "--bad")).has_value());
  EXPECT_FALSE(
      jobs.SubmitInstallJob(make_install("org/repo", std::nullopt, "file:///etc/passwd"))
          .has_value());

  // Round-trip serialization preserves `args`.
  llmp::management::JobRecord sample;
  sample.id = "job-install0001";
  sample.kind = "install";
  sample.status = llmp::management::JobStatus::kQueued;
  sample.target = "org/model@main";
  sample.args = {"--quant", "Q4_K_M"};
  auto reparsed = llmp::management::ParseJobRecord(llmp::management::SerializeJobRecord(sample));
  ASSERT_TRUE(reparsed.has_value());
  EXPECT_EQ(reparsed->args, sample.args);

  int reload_calls = 0;
  llmp::management::ArtifactLeaseTracker leases;
  llmp::management::ManagementServer server(
      {.bind_address = "127.0.0.1",
       .port = 0,
       .endpoints = {},
       .installed_dir = installed_dir,
       .trace_dir = {},
       .bearer_token = std::nullopt,
       .allowed_hosts = {},
       .quiescence_timeout = std::chrono::seconds(1),
       .health_provider = {},
       .reload_provider =
           [&]() -> llmp::management::NodeReply {
         ++reload_calls;
         return std::string(R"({"status":"reloaded"})");
       }},
      jobs, leases);
  ASSERT_TRUE(server.Start().has_value());
  const std::uint16_t port = server.port();

  // POST /llmp/v1/models/install submits job and returns 202.
  const std::string body =
      R"({"repo":"acme/test-model@main","quant":"Q4_K_M","endpoint":"https://example.com"})";
  const std::string resp = RawHttpExchange(
      port, std::format("POST /llmp/v1/models/install HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n"
                        "Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                        port, body.size(), body));
  EXPECT_EQ(ParseStatusCode(resp), 202);
  EXPECT_NE(resp.find(R"("kind":"install")"), std::string::npos);
  jobs.WaitAll();
  EXPECT_EQ(seen_target, "acme/test-model@main");
  ASSERT_EQ(seen_args.size(), 4U);
  EXPECT_EQ(seen_args[0], "--quant");
  EXPECT_EQ(seen_args[1], "Q4_K_M");
  EXPECT_EQ(seen_args[2], "--endpoint");
  EXPECT_EQ(seen_args[3], "https://example.com");

  // Unknown field rejected with 400.
  const std::string bad_body = R"({"repo":"acme/test","bogus":true})";
  EXPECT_EQ(ParseStatusCode(RawHttpExchange(
                port, std::format("POST /llmp/v1/models/install HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n"
                                  "Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                                  port, bad_body.size(), bad_body))),
            400);

  // POST /llmp/v1/reload triggers reload_provider.
  const std::string reload_resp = RawHttpExchange(
      port, std::format("POST /llmp/v1/reload HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n"
                        "Content-Type: application/json\r\nContent-Length: 2\r\n\r\n{{}}",
                        port));
  EXPECT_EQ(ParseStatusCode(reload_resp), 200);
  EXPECT_NE(reload_resp.find(R"("status":"reloaded")"), std::string::npos);
  EXPECT_EQ(reload_calls, 1);

  server.Stop();
}

}  // namespace
