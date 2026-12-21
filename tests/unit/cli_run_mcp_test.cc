// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Unit tests for M3.11 Wave 5 Lane B:
// - platform::FileLock mutual exclusion & timeout -> exit code 3
// - llmp run NDJSON framing, --dry-run, --op, --json-schema, --output-dir,
//   --batch continue-on-error vs --fail-fast, --keepalive, mock loopback HTTP
// - llmp mcp stdio JSON-RPC loop (initialize, tools/list +/- --admin,
//   resources/read, ask_model, decide)
// - llmp describe [--json], llmp skill [cli|http], catalog/ls/info HF URLs.

#include <arpa/inet.h>
#include <fcntl.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "base/json.h"
#include "base/media.h"
#include "base/sha256.h"
#include "cli/cli.h"
#include "cli/mcp_cmd.h"
#include "cli/run_cmd.h"
#include "platform/file_lock.h"

namespace {

using ::testing::HasSubstr;
using ::testing::Not;

class ScratchDir {
 public:
  ScratchDir() {
    std::string tmpl = "/tmp/llmp-w5b-test-XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    char* res = ::mkdtemp(buf.data());
    path_ = res != nullptr ? std::filesystem::path(res) : std::filesystem::temp_directory_path();
  }
  ScratchDir(const ScratchDir&) = delete;
  ScratchDir& operator=(const ScratchDir&) = delete;
  ~ScratchDir() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }
  const std::filesystem::path& path() const { return path_; }

 private:
  std::filesystem::path path_;
};

class MemCapture {
 public:
  MemCapture() : stream_(open_memstream(&buf_, &size_)) {}
  MemCapture(const MemCapture&) = delete;
  MemCapture& operator=(const MemCapture&) = delete;
  ~MemCapture() {
    if (stream_ != nullptr) (void)std::fclose(stream_);
    std::free(buf_);
  }
  std::FILE* stream() const { return stream_; }
  std::string text() {
    EXPECT_EQ(std::fflush(stream_), 0);
    return {buf_, size_};
  }

 private:
  char* buf_ = nullptr;
  std::size_t size_ = 0;
  std::FILE* stream_ = nullptr;
};

struct CliResult {
  int code = -1;
  std::string out;
  std::string err;
};

CliResult InvokeCli(std::vector<std::string_view> args) {
  MemCapture out;
  MemCapture err;
  const int code = llmp::cli::Run(args, out.stream(), err.stream());
  return {.code = code, .out = out.text(), .err = err.text()};
}

std::string FileSha256Hex(const std::filesystem::path& p) {
  std::ifstream in(p, std::ios::binary);
  std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  llmp::base::Sha256 h;
  h.Update(bytes);
  return llmp::base::ToHex(h.Finish());
}

std::vector<std::string> SplitLines(std::string_view s) {
  std::vector<std::string> lines;
  std::size_t pos = 0;
  while (pos < s.size()) {
    const std::size_t nl = s.find('\n', pos);
    if (nl == std::string_view::npos) {
      if (pos < s.size()) lines.emplace_back(s.substr(pos));
      break;
    }
    if (nl > pos) lines.emplace_back(s.substr(pos, nl - pos));
    pos = nl + 1;
  }
  return lines;
}

// Minimal loopback HTTP/1.1 mock server for end-to-end CLI and MCP tests.
struct MockRequest {
  std::string method;
  std::string path;
  std::string body;
};

struct MockResponse {
  int status = 200;
  std::string content_type = "application/json";
  std::string body = "{}";
};

class LoopbackMockServer {
 public:
  using Handler = std::function<MockResponse(const MockRequest&)>;

  explicit LoopbackMockServer(Handler handler) : handler_(std::move(handler)) {
    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    EXPECT_GE(listen_fd_, 0);
    int opt = 1;
    (void)::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    EXPECT_EQ(::bind(listen_fd_, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)), 0);
    socklen_t len = sizeof(addr);
    EXPECT_EQ(::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &len), 0);
    port_ = ntohs(addr.sin_port);
    EXPECT_EQ(::listen(listen_fd_, 16), 0);
    url_ = std::format("http://127.0.0.1:{}", port_);
    thread_ = std::thread([this]() { Serve(); });
  }

  ~LoopbackMockServer() {
    stop_.store(true);
    if (listen_fd_ >= 0) {
      (void)::shutdown(listen_fd_, SHUT_RDWR);
      (void)::close(listen_fd_);
      listen_fd_ = -1;
    }
    if (thread_.joinable()) thread_.join();
  }

  const std::string& url() const { return url_; }

  std::vector<MockRequest> requests() const {
    std::lock_guard<std::mutex> lock(mu_);
    return requests_;
  }

 private:
  void Serve() {
    while (!stop_.load()) {
      const int cfd = ::accept(listen_fd_, nullptr, nullptr);
      if (cfd < 0) {
        if (stop_.load()) break;
        continue;
      }
      HandleClient(cfd);
      (void)::close(cfd);
    }
  }

  void HandleClient(int fd) {
    std::string raw;
    char buf[4096];
    std::size_t head_end = std::string::npos;
    std::size_t content_len = 0;
    while (head_end == std::string::npos) {
      const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
      if (n <= 0) return;
      raw.append(buf, static_cast<std::size_t>(n));
      head_end = raw.find("\r\n\r\n");
    }
    const std::string_view head(raw.data(), head_end);
    const std::size_t line_end = head.find("\r\n");
    const std::string_view req_line =
        line_end == std::string_view::npos ? head : head.substr(0, line_end);
    const std::size_t sp1 = req_line.find(' ');
    const std::size_t sp2 =
        sp1 == std::string_view::npos ? std::string_view::npos : req_line.find(' ', sp1 + 1);
    if (sp1 == std::string_view::npos || sp2 == std::string_view::npos) return;

    MockRequest req;
    req.method = std::string(req_line.substr(0, sp1));
    req.path = std::string(req_line.substr(sp1 + 1, sp2 - sp1 - 1));

    // Extract Content-Length (case-insensitive).
    std::size_t pos = line_end == std::string_view::npos ? head.size() : line_end + 2;
    while (pos < head.size()) {
      const std::size_t nl = head.find("\r\n", pos);
      const std::string_view hdr =
          nl == std::string_view::npos ? head.substr(pos) : head.substr(pos, nl - pos);
      const std::size_t colon = hdr.find(':');
      if (colon != std::string_view::npos) {
        std::string key(hdr.substr(0, colon));
        for (char& c : key) {
          c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
        if (key == "content-length") {
          std::string_view val = hdr.substr(colon + 1);
          while (!val.empty() && val.front() == ' ') val.remove_prefix(1);
          content_len = static_cast<std::size_t>(std::strtoull(std::string(val).c_str(), nullptr, 10));
        }
      }
      if (nl == std::string_view::npos) break;
      pos = nl + 2;
    }

    const std::size_t body_start = head_end + 4;
    while (raw.size() < body_start + content_len) {
      const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
      if (n <= 0) break;
      raw.append(buf, static_cast<std::size_t>(n));
    }
    req.body = raw.substr(body_start, content_len);
    {
      std::lock_guard<std::mutex> lock(mu_);
      requests_.push_back(req);
    }

    const MockResponse resp = handler_(req);
    const std::string wire = std::format(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        resp.status, resp.status == 200 ? "OK" : "ERR", resp.content_type, resp.body.size());
    (void)::send(fd, wire.data(), wire.size(), 0);
    if (!resp.body.empty()) {
      (void)::send(fd, resp.body.data(), resp.body.size(), 0);
    }
  }

  Handler handler_;
  int listen_fd_ = -1;
  std::uint16_t port_ = 0;
  std::string url_;
  std::atomic<bool> stop_{false};
  std::thread thread_;
  mutable std::mutex mu_;
  std::vector<MockRequest> requests_;
};

TEST(FileLockTest, MutualExclusionAndTimeout) {
  const ScratchDir dir;
  const std::filesystem::path lock_path = dir.path() / "gpu.lock";
  EXPECT_TRUE(llmp::platform::FileLock::DefaultGpuLockPath().string().ends_with(".lock"));

  {
    auto first = llmp::platform::FileLock::Acquire(lock_path, std::chrono::milliseconds(0));
    ASSERT_TRUE(first.has_value()) << first.error().message;

    // Immediate non-blocking second acquire returns kTimeout.
    auto second = llmp::platform::FileLock::Acquire(lock_path, std::chrono::milliseconds(0));
    ASSERT_FALSE(second.has_value());
    EXPECT_EQ(second.error().error, llmp::platform::LockError::kTimeout);

    // Bounded wait also times out with kTimeout.
    const auto t0 = std::chrono::steady_clock::now();
    auto third = llmp::platform::FileLock::Acquire(lock_path, std::chrono::milliseconds(60));
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0)
            .count();
    ASSERT_FALSE(third.has_value());
    EXPECT_EQ(third.error().error, llmp::platform::LockError::kTimeout);
    EXPECT_GE(elapsed_ms, 45);
  }

  // Releasing first lock allows immediate re-acquisition.
  auto fourth = llmp::platform::FileLock::Acquire(lock_path, std::chrono::milliseconds(0));
  ASSERT_TRUE(fourth.has_value()) << fourth.error().message;
}

TEST(RunCmdTest, OpResolutionAndNdjsonFraming) {
  EXPECT_EQ(llmp::cli::ResolveOpPath("chat"), "/v1/chat/completions");
  EXPECT_EQ(llmp::cli::ResolveOpPath("responses"), "/v1/responses");
  EXPECT_EQ(llmp::cli::ResolveOpPath("messages"), "/v1/messages");
  EXPECT_EQ(llmp::cli::ResolveOpPath("embed"), "/v1/embeddings");
  EXPECT_EQ(llmp::cli::ResolveOpPath("decide"), "/v1/systemone");
  EXPECT_EQ(llmp::cli::ResolveOpPath("image"), "/v1/images/generations");
  EXPECT_EQ(llmp::cli::ResolveOpPath("image-edit"), "/v1/images/edits");
  EXPECT_EQ(llmp::cli::ResolveOpPath("speech"), "/v1/audio/speech");
  EXPECT_EQ(llmp::cli::ResolveOpPath("transcribe"), "/v1/audio/transcriptions");
  EXPECT_EQ(llmp::cli::ResolveOpPath("video"), "/v1/videos");
  EXPECT_FALSE(llmp::cli::ResolveOpPath("raw").has_value());
  EXPECT_FALSE(llmp::cli::ResolveOpPath("unknown-op").has_value());

  auto parsed = llmp::cli::ParseNdjsonRequestFrame(
      R"({"id":"r1","op":"decide","model":"default","body":{"state":"ok","questions":[{"id":"q1","type":"noul","prompt":"ok?"}]},"decision_layout":"state_sees_own_question","json_schema":{"type":"object"}})");
  ASSERT_TRUE(parsed.has_value()) << parsed.error();
  EXPECT_EQ(parsed->id, "r1");
  EXPECT_EQ(parsed->op, "decide");
  EXPECT_EQ(parsed->path, "/v1/systemone");
  EXPECT_EQ(parsed->decision_layout, "state_sees_own_question");
  EXPECT_EQ(parsed->json_schema_json, R"({"type":"object"})");

  EXPECT_FALSE(llmp::cli::ParseNdjsonRequestFrame("not-json").has_value());
  EXPECT_FALSE(llmp::cli::ParseNdjsonRequestFrame("[1,2,3]").has_value());
  EXPECT_FALSE(llmp::cli::ParseNdjsonRequestFrame(R"({"op":"raw"})").has_value());
  EXPECT_FALSE(
      llmp::cli::ParseNdjsonRequestFrame(R"({"op":"raw","path":"no-slash"})").has_value());

  llmp::cli::NdjsonResponseFrame resp;
  resp.id = "r1";
  resp.ok = true;
  resp.status = 200;
  resp.body_json = R"({"answer":"yes"})";
  resp.artifacts.push_back({.path = "/tmp/a.png", .mime = "image/png", .sha256 = "abc", .bytes = 7});
  resp.elapsed_ms = 12.5;
  const std::string line = llmp::cli::FormatNdjsonResponseFrame(resp);
  EXPECT_EQ(line.find('\n'), std::string::npos);
  auto doc = llmp::base::json::Parse(line);
  ASSERT_TRUE(doc.has_value()) << line;
  EXPECT_EQ(doc->root().find("id")->string(), "r1");
  EXPECT_TRUE(doc->root().find("ok")->boolean());
  EXPECT_EQ(doc->root().find("artifacts")->size(), 1U);
}

TEST(RunCmdTest, DryRunFilePromptAndJsonSchema) {
  const ScratchDir dir;
  const std::filesystem::path prompt_file = dir.path() / "p.txt";
  const std::filesystem::path schema_file = dir.path() / "s.json";
  std::ofstream(prompt_file) << "Return JSON";
  std::ofstream(schema_file) << R"({"type":"object","properties":{"ok":{"type":"boolean"}}})";

  const std::string at_prompt = "@" + prompt_file.string();
  const std::string at_schema = "@" + schema_file.string();
  MemCapture out;
  MemCapture err;
  const std::vector<std::string_view> args = {
      "--dry-run", "--model", "default", "--json-schema", at_schema, at_prompt};
  const int code = llmp::cli::RunPromptWithTransport(args, stdin, out.stream(), err.stream(), nullptr);
  ASSERT_EQ(code, llmp::cli::kExitOk) << err.text();
  auto doc = llmp::base::json::Parse(out.text());
  ASSERT_TRUE(doc.has_value()) << out.text();
  EXPECT_TRUE(doc->root().find("ok")->boolean());
  const auto req = doc->root().find("body")->find("request");
  ASSERT_TRUE(req.has_value());
  EXPECT_EQ(req->find("model")->string(), "default");
  EXPECT_TRUE(req->find("response_format").has_value());
  EXPECT_THAT(out.text(), HasSubstr("Return JSON"));
}

TEST(RunCmdTest, StandaloneExits3WhenLockBusy) {
  const ScratchDir dir;
  const std::filesystem::path lock_path = dir.path() / "busy.lock";
  auto held = llmp::platform::FileLock::Acquire(lock_path, std::chrono::milliseconds(0));
  ASSERT_TRUE(held.has_value());

  MemCapture out;
  MemCapture err;
  const std::string lock_str = lock_path.string();
  const std::vector<std::string_view> args = {
      "--standalone", "--lock-file", lock_str, "--lock-timeout", "0.05", "hello"};
  const int code = llmp::cli::RunPrompt(args, stdin, out.stream(), err.stream());
  EXPECT_EQ(code, llmp::cli::kExitLockBusy) << err.text();
}

TEST(RunCmdTest, MockLoopbackChatDecideEmbedMediaAndExitCodes) {
  const ScratchDir dir;
  const std::vector<std::uint8_t> fake_png = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A, 1, 2, 3};
  const std::vector<std::uint8_t> fake_wav = {'R', 'I', 'F', 'F', 4, 0, 0, 0, 'W', 'A', 'V', 'E'};
  const std::string fake_png_b64 = llmp::base::Base64Encode(fake_png);

  LoopbackMockServer server([&](const MockRequest& req) -> MockResponse {
    if (req.path == "/v1/chat/completions") {
      return {200, "application/json",
              R"({"id":"c1","choices":[{"message":{"role":"assistant","content":"hi"}}]})"};
    }
    if (req.path == "/v1/systemone") {
      return {200, "application/json", R"({"decision":"yes","confidence":0.95})"};
    }
    if (req.path == "/v1/embeddings") {
      return {200, "application/json", R"({"data":[{"embedding":[0.1,0.2]}]})"};
    }
    if (req.path == "/v1/images/generations") {
      return {200, "application/json",
              std::format(R"({{"data":[{{"b64_json":"{}"}}]}})", fake_png_b64)};
    }
    if (req.path == "/v1/audio/speech") {
      return {200, "audio/wav",
              std::string(reinterpret_cast<const char*>(fake_wav.data()), fake_wav.size())};
    }
    if (req.path == "/v1/auth-fail") {
      return {401, "application/json", R"({"error":"unauthorized"})"};
    }
    return {404, "application/json", R"({"error":"not found"})"};
  });

  const std::string out_dir = (dir.path() / "media").string();
  // Image -> base64 PNG written to disk with SHA-256.
  {
    const CliResult r = InvokeCli(
        {"run", "--endpoint", server.url(), "--op", "image", "--output-dir", out_dir, "a cat"});
    ASSERT_EQ(r.code, llmp::cli::kExitOk) << r.err;
    auto doc = llmp::base::json::Parse(r.out);
    ASSERT_TRUE(doc.has_value()) << r.out;
    const auto arts = doc->root().find("artifacts");
    ASSERT_TRUE(arts && arts->is_array() && arts->size() == 1U);
    const std::string saved_path(arts->at(0).find("path")->string());
    EXPECT_EQ(arts->at(0).find("mime")->string(), "image/png");
    EXPECT_EQ(*arts->at(0).find("bytes")->uint64(), fake_png.size());
    EXPECT_EQ(arts->at(0).find("sha256")->string(), FileSha256Hex(saved_path));
  }

  // Speech -> binary WAV written to disk with SHA-256.
  {
    const CliResult r = InvokeCli(
        {"run", "--endpoint", server.url(), "--op", "speech", "--output-dir", out_dir, "hello"});
    ASSERT_EQ(r.code, llmp::cli::kExitOk) << r.err;
    auto doc = llmp::base::json::Parse(r.out);
    ASSERT_TRUE(doc.has_value()) << r.out;
    const auto arts = doc->root().find("artifacts");
    ASSERT_TRUE(arts && arts->is_array() && arts->size() == 1U);
    const std::string saved_path(arts->at(0).find("path")->string());
    EXPECT_EQ(arts->at(0).find("mime")->string(), "audio/wav");
    EXPECT_EQ(arts->at(0).find("sha256")->string(), FileSha256Hex(saved_path));
  }

  // Auth failure -> exit code 5, missing -> exit code 4.
  EXPECT_EQ(InvokeCli({"run", "--endpoint", server.url(), "--op", "raw", "--endpoint-path",
                       "/v1/auth-fail"})
                .code,
            llmp::cli::kExitAuth);
  EXPECT_EQ(InvokeCli({"run", "--endpoint", server.url(), "--op", "raw", "--endpoint-path",
                       "/v1/missing"})
                .code,
            llmp::cli::kExitNotFound);

  // Batch continue-on-error vs --fail-fast.
  const std::filesystem::path batch_file = dir.path() / "jobs.ndjson";
  std::ofstream(batch_file)
      << R"({"id":"b1","op":"chat","model":"default","prompt":"hi"})" << "\n"
      << R"({"id":"b2","op":"raw","path":"/v1/missing"})" << "\n"
      << R"({"id":"b3","op":"decide","body":{"state":"ok","questions":[{"id":"q1","type":"noul","prompt":"ok?"}]},"decision_layout":"state_sees_own_question"})" << "\n"
      << R"({"id":"b4","op":"embed","prompt":"abc"})" << "\n";

  const std::string batch_str = batch_file.string();
  {
    const CliResult r = InvokeCli({"run", "--endpoint", server.url(), "--batch", batch_str});
    EXPECT_NE(r.code, llmp::cli::kExitOk);
    const auto lines = SplitLines(r.out);
    ASSERT_EQ(lines.size(), 4U) << r.out;
    EXPECT_THAT(lines[0], HasSubstr(R"("id":"b1","ok":true)"));
    EXPECT_THAT(lines[1], HasSubstr(R"("id":"b2","ok":false)"));
    EXPECT_THAT(lines[2], HasSubstr(R"("id":"b3","ok":true)"));
    EXPECT_THAT(lines[3], HasSubstr(R"("id":"b4","ok":true)"));
  }
  {
    const CliResult r =
        InvokeCli({"run", "--endpoint", server.url(), "--batch", batch_str, "--fail-fast"});
    EXPECT_NE(r.code, llmp::cli::kExitOk);
    const auto lines = SplitLines(r.out);
    ASSERT_EQ(lines.size(), 2U) << r.out;
    EXPECT_THAT(lines[1], HasSubstr(R"("id":"b2","ok":false)"));
  }
}

TEST(McpCmdTest, StdioJsonRpcLoopWithAndWithoutAdmin) {
  std::string requests_seen;
  auto transport = [&](const llmp::mcp::UpstreamRequest& req)
      -> std::expected<llmp::mcp::UpstreamResponse, std::string> {
    requests_seen += req.method + " " + req.path + "\n";
    if (req.path == "/v1/models") {
      return llmp::mcp::UpstreamResponse{
          .status = 200,
          .body = R"({"data":[{"id":"demo-chat","modalities":["text"]},{"id":"demo-decide","modalities":["decision"]}]})",
          .headers = {}};
    }
    if (req.path == "/v1/chat/completions") {
      return llmp::mcp::UpstreamResponse{
          .status = 200,
          .body = R"({"id":"c1","choices":[{"message":{"role":"assistant","content":"pong"}}]})",
          .headers = {}};
    }
    if (req.path == "/v1/systemone") {
      return llmp::mcp::UpstreamResponse{
          .status = 200,
          .body = R"({"decision":"approve","score":0.99})",
          .headers = {}};
    }
    if (req.path == "/llmp/v1/models/demo-chat") {
      return llmp::mcp::UpstreamResponse{
          .status = 200,
          .body = R"({"id":"demo-chat","huggingface_url":"https://huggingface.co/org/demo-chat"})",
          .headers = {}};
    }
    if (req.path == "/llmp/v1/archive") {
      return llmp::mcp::UpstreamResponse{
          .status = 200,
          .body = R"({"models":[{"repo":"org/demo-chat","commit":"abc123","imported":true}]})",
          .headers = {}};
    }
    if (req.path == "/llmp/v1/archive/org/demo-chat") {
      return llmp::mcp::UpstreamResponse{
          .status = 200,
          .body = R"({"repo":"org/demo-chat","commit":"abc123","files":[{"path":"config.json","size":42}]})",
          .headers = {}};
    }
    return llmp::mcp::UpstreamResponse{
        .status = 404, .body = R"({"error":"not found"})", .headers = {}};
  };

  const std::string input =
      R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"test","version":"1"}}})" "\n"
      R"({"jsonrpc":"2.0","method":"notifications/initialized"})" "\n"
      R"({"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}})" "\n"
      R"({"jsonrpc":"2.0","id":3,"method":"resources/read","params":{"uri":"llmp://models"}})" "\n"
      R"({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"ask_model","arguments":{"model":"demo-chat","prompt":"ping"}}})" "\n"
      R"({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"decide","arguments":{"model":"demo-decide","prompt":"ship it?"}}})" "\n"
      R"({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"get_model_info","arguments":{"model":"demo-chat"}}})" "\n"
      R"({"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"list_archive","arguments":{}}})" "\n"
      R"({"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"get_archive_info","arguments":{"repo":"org/demo-chat"}}})" "\n";

  // Non-admin hides remove_model.
  {
    std::string mutable_in = input;
    std::unique_ptr<std::FILE, decltype(&std::fclose)> in(
        ::fmemopen(mutable_in.data(), mutable_in.size(), "r"), &std::fclose);
    MemCapture out;
    MemCapture err;
    llmp::cli::McpCliOptions opts;
    opts.endpoint = "http://127.0.0.1:8114";
    opts.admin = false;
    const int rc = llmp::cli::RunMcpStdioWithTransport(opts, in.get(), out.stream(), err.stream(),
                                                       transport);
    ASSERT_EQ(rc, llmp::cli::kExitOk) << err.text();
    const auto lines = SplitLines(out.text());
    ASSERT_EQ(lines.size(), 8U) << out.text();
    EXPECT_THAT(lines[0], HasSubstr("instructions"));
    EXPECT_THAT(lines[1], HasSubstr("ask_model"));
    EXPECT_THAT(lines[1], HasSubstr("decide"));
    EXPECT_THAT(lines[1], HasSubstr("get_model_info"));
    EXPECT_THAT(lines[1], HasSubstr("list_archive"));
    EXPECT_THAT(lines[1], HasSubstr("get_archive_info"));
    EXPECT_THAT(lines[1], Not(HasSubstr("remove_model")));
    EXPECT_THAT(lines[2], HasSubstr("demo-chat"));
    EXPECT_THAT(lines[3], HasSubstr("pong"));
    EXPECT_THAT(lines[4], HasSubstr("approve"));
    EXPECT_THAT(lines[5], HasSubstr("https://huggingface.co/org/demo-chat"));
    EXPECT_THAT(lines[6], HasSubstr("org/demo-chat"));
    EXPECT_THAT(lines[7], HasSubstr("config.json"));
  }

  // Admin exposes remove_model.
  {
    std::string admin_in = R"({"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}})" "\n";
    std::unique_ptr<std::FILE, decltype(&std::fclose)> in(
        ::fmemopen(admin_in.data(), admin_in.size(), "r"), &std::fclose);
    MemCapture out;
    MemCapture err;
    llmp::cli::McpCliOptions opts;
    opts.endpoint = "http://127.0.0.1:8114";
    opts.admin = true;
    const int rc = llmp::cli::RunMcpStdioWithTransport(opts, in.get(), out.stream(), err.stream(),
                                                       transport);
    ASSERT_EQ(rc, llmp::cli::kExitOk);
    EXPECT_THAT(out.text(), HasSubstr("remove_model"));
  }
}

TEST(DescribeAndCatalogTest, DescribeSkillAndHuggingFaceLinks) {
  const CliResult desc_json = InvokeCli({"describe", "--json"});
  ASSERT_EQ(desc_json.code, llmp::cli::kExitOk) << desc_json.err;
  auto ddoc = llmp::base::json::Parse(desc_json.out);
  ASSERT_TRUE(ddoc.has_value()) << desc_json.out;
  EXPECT_EQ(ddoc->root().find("exit_codes")->size(), 6U);
  EXPECT_THAT(desc_json.out, HasSubstr("https://huggingface.co/"));
  EXPECT_THAT(desc_json.out, HasSubstr("\"lock_busy\""));
  EXPECT_THAT(desc_json.out, HasSubstr("\"ndjson_schema\""));

  const CliResult desc_md = InvokeCli({"describe"});
  ASSERT_EQ(desc_md.code, llmp::cli::kExitOk);
  EXPECT_THAT(desc_md.out, HasSubstr("## Exit Codes"));
  EXPECT_THAT(desc_md.out, HasSubstr("https://huggingface.co/"));

  const CliResult skill_cli = InvokeCli({"skill", "cli"});
  ASSERT_EQ(skill_cli.code, llmp::cli::kExitOk);
  EXPECT_THAT(skill_cli.out, HasSubstr("name: llmp-cli"));
  EXPECT_THAT(skill_cli.out, HasSubstr("llmp run"));
  EXPECT_THAT(skill_cli.out, HasSubstr("--keepalive"));
  EXPECT_THAT(skill_cli.out, HasSubstr("llmp mcp"));

  const CliResult skill_default = InvokeCli({"skill"});
  EXPECT_EQ(skill_default.out, skill_cli.out);

  const CliResult skill_http = InvokeCli({"skill", "http", "--url", "http://127.0.0.1:8114"});
  ASSERT_EQ(skill_http.code, llmp::cli::kExitOk);
  EXPECT_NE(skill_http.out, skill_cli.out);
  EXPECT_THAT(skill_http.out, HasSubstr("/v1/chat/completions"));

  const CliResult cat = InvokeCli({"catalog", "--all", "--json"});
  ASSERT_EQ(cat.code, llmp::cli::kExitOk);
  auto cdoc = llmp::base::json::Parse(cat.out);
  ASSERT_TRUE(cdoc.has_value());
  const auto models = cdoc->root().find("models");
  ASSERT_TRUE(models && models->size() > 0U);
  EXPECT_THAT(std::string(models->at(0).find("huggingface_url")->string()),
              HasSubstr("https://huggingface.co/"));
  EXPECT_TRUE(models->at(0).find("modalities")->is_array());
  EXPECT_TRUE(models->at(0).find("supported_parameters")->is_array());
  EXPECT_TRUE(models->at(0).find("default")->is_bool());

  // Offline ls/info include huggingface_url, modalities, supported_parameters.
  const ScratchDir dir;
  const std::filesystem::path store = dir.path() / "models";
  const std::string id(64, '5');
  std::filesystem::create_directories(store / id);
  std::ofstream(store / id / "spec.json")
      << R"({"format":"nvfp4","repo":"RadixArk/Qwen4-35B-A3B-NVFP4","modality":"chat"})";
  const std::filesystem::path cfg = dir.path() / "llmp.toml";
  std::ofstream(cfg) << std::format(
      "schema_version = 2\n[storage]\ndata_dir = \"{}\"\n[client]\ndefault_model = \"main\"\n"
      "[models.main]\nartifact = \"{}\"\n",
      dir.path().string(), id);

  const CliResult ls =
      InvokeCli({"ls", "--store", store.c_str(), "--config", cfg.c_str(), "--json"});
  ASSERT_EQ(ls.code, llmp::cli::kExitOk) << ls.err;
  EXPECT_THAT(ls.out, HasSubstr("https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4"));
  EXPECT_THAT(ls.out, HasSubstr("\"modalities\":[\"text\"]"));
  EXPECT_THAT(ls.out, HasSubstr("\"supported_parameters\":["));

  const CliResult info =
      InvokeCli({"info", "main", "--store", store.c_str(), "--config", cfg.c_str(), "--json"});
  ASSERT_EQ(info.code, llmp::cli::kExitOk) << info.err;
  EXPECT_THAT(info.out, HasSubstr("https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4"));
  EXPECT_THAT(info.out, HasSubstr("\"default\":true"));
  EXPECT_THAT(info.out, HasSubstr("\"imported\":true"));
  EXPECT_THAT(info.out, HasSubstr("\"active\":true"));

  // Archive discovery (`llmp archive ls|info`) against a synthetic llmp-archive.json.
  const std::filesystem::path arch_root = dir.path() / "archive";
  const std::filesystem::path arch_rev =
      arch_root / "hf" / "RadixArk" / "Qwen4-35B-A3B-NVFP4@b5e5f103";
  std::filesystem::create_directories(arch_rev);
  std::ofstream(arch_rev / "llmp-archive.json") << R"({
    "format": "llmp-archive-checkpoint",
    "format_version": 1,
    "repo": "RadixArk/Qwen4-35B-A3B-NVFP4",
    "commit": "b5e5f103",
    "files": [{"path": "model.safetensors", "size": 1024, "present": true}],
    "variants": [{"id": "nvfp4", "role": "weights", "bytes": 1024, "present": true, "files": ["model.safetensors"]}],
    "hub": {"pipeline_tag": "text-generation"}
  })";

  const CliResult arch_ls =
      InvokeCli({"archive", "ls", "--archive", arch_root.c_str(), "--store", store.c_str(),
                 "--config", cfg.c_str(), "--json"});
  ASSERT_EQ(arch_ls.code, llmp::cli::kExitOk) << arch_ls.err;
  EXPECT_THAT(arch_ls.out, HasSubstr("RadixArk/Qwen4-35B-A3B-NVFP4@b5e5f103"));
  EXPECT_THAT(arch_ls.out, HasSubstr("https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4"));
  EXPECT_THAT(arch_ls.out, HasSubstr("\"imported\":true"));
  EXPECT_THAT(arch_ls.out, HasSubstr("\"NVFP4\""));

  const CliResult arch_info =
      InvokeCli({"archive", "info", "RadixArk/Qwen4-35B-A3B-NVFP4", "--archive", arch_root.c_str(),
                 "--store", store.c_str(), "--config", cfg.c_str(), "--json"});
  ASSERT_EQ(arch_info.code, llmp::cli::kExitOk) << arch_info.err;
  EXPECT_THAT(arch_info.out, HasSubstr("model.safetensors"));
  EXPECT_THAT(arch_info.out, HasSubstr("\"variants\":["));

  const CliResult arch_missing =
      InvokeCli({"archive", "info", "org/does-not-exist", "--archive", arch_root.c_str(),
                 "--json"});
  EXPECT_EQ(arch_missing.code, llmp::cli::kExitNotFound);
}

TEST(RunCmdTest, DecisionPayloadRoundTripAndOverrides) {
  const ScratchDir dir;
  const std::filesystem::path state_file = dir.path() / "state.json";
  std::ofstream(state_file)
      << R"({"state":"PR touches auth","questions":[{"id":"approve","type":"noul","prompt":"Approve?"}]})";

  std::string captured_body;
  std::string captured_path;
  auto transport = [&](std::string_view /*method*/, std::string_view path,
                       std::string_view /*ct*/, std::string_view body)
      -> std::expected<llmp::cli::RunHttpResponse, std::string> {
    captured_path = std::string(path);
    captured_body = std::string(body);
    return llmp::cli::RunHttpResponse{
        .status = 200, .content_type = "application/json", .body = R"({"answers":{}})"};
  };

  const std::string state_str = state_file.string();
  MemCapture out;
  MemCapture err;
  const std::vector<std::string_view> args = {
      "--op", "decide", "--model", "dec-1", "--decision-layout", "state_sees_no_questions",
      "--input", state_str};
  ASSERT_EQ(llmp::cli::RunPromptWithTransport(args, stdin, out.stream(), err.stream(), transport),
            llmp::cli::kExitOk)
      << err.text();
  EXPECT_EQ(captured_path, "/v1/systemone");
  auto doc = llmp::base::json::Parse(captured_body);
  ASSERT_TRUE(doc.has_value()) << captured_body;
  EXPECT_EQ(doc->root().find("model")->string(), "dec-1");
  EXPECT_EQ(doc->root().find("state")->string(), "PR touches auth");
  EXPECT_TRUE(doc->root().find("questions")->is_array());
  EXPECT_EQ(doc->root().find("decision_attention_layout")->string(), "state_sees_no_questions");

  // Plain --prompt without JSON state/questions is refused with exit 2.
  MemCapture out2;
  MemCapture err2;
  const std::vector<std::string_view> bad_args = {"--op", "decide", "ship it?"};
  EXPECT_EQ(
      llmp::cli::RunPromptWithTransport(bad_args, stdin, out2.stream(), err2.stream(), transport),
      llmp::cli::kExitUsage);

  // Invalid layout value is refused with exit 2.
  MemCapture out3;
  MemCapture err3;
  const std::vector<std::string_view> bad_layout = {
      "--op", "decide", "--decision-layout", "bogus", "--input", state_str};
  EXPECT_EQ(
      llmp::cli::RunPromptWithTransport(bad_layout, stdin, out3.stream(), err3.stream(), transport),
      llmp::cli::kExitUsage);
}

TEST(RunCmdTest, ChatPdfAudioAndVideoAttachments) {
  const ScratchDir dir;
  const std::filesystem::path pdf = dir.path() / "doc.pdf";
  const std::filesystem::path wav = dir.path() / "clip.wav";
  const std::filesystem::path mp4 = dir.path() / "clip.mp4";
  {
    std::ofstream f(pdf, std::ios::binary);
    f << "%PDF-1.4\nhello";
  }
  {
    std::ofstream f(wav, std::ios::binary);
    const char bytes[] = {'R', 'I', 'F', 'F', 4, 0, 0, 0, 'W', 'A', 'V', 'E'};
    f.write(bytes, sizeof(bytes));
  }
  {
    std::ofstream f(mp4, std::ios::binary);
    const char bytes[] = {0, 0, 0, 0x18, 'f', 't', 'y', 'p', 'i', 's', 'o', 'm'};
    f.write(bytes, sizeof(bytes));
  }

  llmp::cli::RunDefaults defaults;
  {
    llmp::cli::NdjsonRequestFrame f;
    f.op = "chat";
    f.prompt = "read this";
    f.input_path = pdf.string();
    auto body = llmp::cli::BuildRequestBody(f, defaults);
    ASSERT_TRUE(body.has_value()) << body.error();
    auto doc = llmp::base::json::Parse(*body);
    ASSERT_TRUE(doc.has_value()) << *body;
    const auto content = doc->root().find("messages")->at(0).find("content");
    ASSERT_TRUE(content && content->size() == 2U);
    EXPECT_EQ(content->at(1).find("type")->string(), "file");
    const auto file_obj = content->at(1).find("file");
    ASSERT_TRUE(file_obj && file_obj->is_object());
    EXPECT_THAT(std::string(file_obj->find("file_data")->string()),
                HasSubstr("data:application/pdf;base64,"));
  }
  {
    llmp::cli::NdjsonRequestFrame f;
    f.op = "chat";
    f.prompt = "listen";
    f.input_path = wav.string();
    auto body = llmp::cli::BuildRequestBody(f, defaults);
    ASSERT_TRUE(body.has_value()) << body.error();
    auto doc = llmp::base::json::Parse(*body);
    ASSERT_TRUE(doc.has_value()) << *body;
    const auto content = doc->root().find("messages")->at(0).find("content");
    ASSERT_TRUE(content && content->size() == 2U);
    EXPECT_EQ(content->at(1).find("type")->string(), "input_audio");
    const auto aud_obj = content->at(1).find("input_audio");
    ASSERT_TRUE(aud_obj && aud_obj->is_object());
    EXPECT_EQ(aud_obj->find("format")->string(), "wav");
    EXPECT_THAT(std::string(aud_obj->find("data")->string()),
                HasSubstr("data:audio/wav;base64,"));
  }
  {
    llmp::cli::NdjsonRequestFrame f;
    f.op = "chat";
    f.prompt = "watch";
    f.input_path = mp4.string();
    auto body = llmp::cli::BuildRequestBody(f, defaults);
    ASSERT_TRUE(body.has_value()) << body.error();
    auto doc = llmp::base::json::Parse(*body);
    ASSERT_TRUE(doc.has_value()) << *body;
    const auto content = doc->root().find("messages")->at(0).find("content");
    ASSERT_TRUE(content && content->size() == 2U);
    EXPECT_EQ(content->at(1).find("type")->string(), "video_url");
    const auto vid_obj = content->at(1).find("video_url");
    ASSERT_TRUE(vid_obj && vid_obj->is_object());
    EXPECT_THAT(std::string(vid_obj->find("url")->string()),
                HasSubstr("data:video/mp4;base64,"));
  }
}

TEST(RunCmdTest, BatchDefaultsSpeechOutputValidationOrderAndEndpointNoFallback) {
  const ScratchDir dir;
  const std::filesystem::path batch_file = dir.path() / "embed.ndjson";
  std::ofstream(batch_file) << R"({"id":"e1","prompt":"hello world"})";  // no trailing newline

  std::string seen_path;
  std::string seen_body;
  auto transport = [&](std::string_view /*method*/, std::string_view path,
                       std::string_view /*ct*/, std::string_view body)
      -> std::expected<llmp::cli::RunHttpResponse, std::string> {
    seen_path = std::string(path);
    seen_body = std::string(body);
    return llmp::cli::RunHttpResponse{
        .status = 200, .content_type = "application/json", .body = R"({"data":[]})"};
  };

  // Command-level --op embed and --model emb-m propagate to batch frames omitting them,
  // and trailing non-newline frame is processed.
  const std::string batch_str = batch_file.string();
  MemCapture out;
  MemCapture err;
  const std::vector<std::string_view> args = {
      "--op", "embed", "--model", "emb-m", "--batch", batch_str};
  ASSERT_EQ(llmp::cli::RunPromptWithTransport(args, stdin, out.stream(), err.stream(), transport),
            llmp::cli::kExitOk)
      << err.text();
  EXPECT_EQ(seen_path, "/v1/embeddings");
  auto bdoc = llmp::base::json::Parse(seen_body);
  ASSERT_TRUE(bdoc.has_value()) << seen_body;
  EXPECT_EQ(bdoc->root().find("model")->string(), "emb-m");
  EXPECT_EQ(bdoc->root().find("input")->string(), "hello world");

  // --op speech without --output-dir is refused (exit 2).
  EXPECT_EQ(InvokeCli({"run", "--op", "speech", "--endpoint", "http://127.0.0.1:1", "hi"}).code,
            llmp::cli::kExitUsage);

  // Validation happens before acquiring busy GPU lock: invalid --body returns exit 2, not 3.
  const std::filesystem::path lock_path = dir.path() / "busy.lock";
  auto held = llmp::platform::FileLock::Acquire(lock_path, std::chrono::milliseconds(0));
  ASSERT_TRUE(held.has_value());
  const std::string lock_str = lock_path.string();
  EXPECT_EQ(InvokeCli({"run", "--standalone", "--lock-file", lock_str, "--body", "{bad"}).code,
            llmp::cli::kExitUsage);
  EXPECT_EQ(InvokeCli({"run", "--standalone", "--lock-file", lock_str, "--batch",
                       "/nonexistent/w5b-batch.ndjson"})
                .code,
            llmp::cli::kExitNotFound);

  // Explicit --endpoint never falls back to standalone even when dead.
  const CliResult dead_ep =
      InvokeCli({"run", "--endpoint", "http://127.0.0.1:1", "--lock-file", lock_str, "hi"});
  EXPECT_EQ(dead_ep.code, llmp::cli::kExitFailure);
  EXPECT_NE(dead_ep.code, llmp::cli::kExitLockBusy);

  // Overflow/NaN/negative flags rejected cleanly with exit 2.
  EXPECT_EQ(InvokeCli({"run", "--keepalive=999999999999", "--dry-run", "hi"}).code,
            llmp::cli::kExitUsage);
  EXPECT_EQ(InvokeCli({"run", "--timeout", "999999999999", "--dry-run", "hi"}).code,
            llmp::cli::kExitUsage);
  EXPECT_EQ(InvokeCli({"run", "--lock-timeout", "nan", "--dry-run", "hi"}).code,
            llmp::cli::kExitUsage);
}

TEST(RunCmdTest, ArtifactNonOverwriteAndVideoPolling) {
  const ScratchDir dir;
  const std::filesystem::path media_dir = dir.path() / "out";
  const std::string out_dir_str = media_dir.string();
  const std::vector<std::uint8_t> bytes1 = {'R', 'I', 'F', 'F', 1, 0, 0, 0, 'W', 'A', 'V', 'E'};
  const std::vector<std::uint8_t> bytes2 = {'R', 'I', 'F', 'F', 2, 0, 0, 0, 'W', 'A', 'V', 'E'};

  std::string out_json1;
  std::string out_json2;
  auto a1 = llmp::cli::WriteMediaArtifacts(
      out_dir_str, "req-1", "speech", "audio/wav",
      std::string_view(reinterpret_cast<const char*>(bytes1.data()), bytes1.size()), out_json1);
  auto a2 = llmp::cli::WriteMediaArtifacts(
      out_dir_str, "req-1", "speech", "audio/wav",
      std::string_view(reinterpret_cast<const char*>(bytes2.data()), bytes2.size()), out_json2);
  ASSERT_TRUE(a1.has_value()) << a1.error();
  ASSERT_TRUE(a2.has_value()) << a2.error();
  ASSERT_EQ(a1->size(), 1U);
  ASSERT_EQ(a2->size(), 1U);
  EXPECT_NE((*a1)[0].path, (*a2)[0].path);
  EXPECT_EQ((*a1)[0].sha256, FileSha256Hex((*a1)[0].path));
  EXPECT_EQ((*a2)[0].sha256, FileSha256Hex((*a2)[0].path));

  // Video polling: POST returns queued, GET polls queued -> completed, GET /content saves MP4.
  int poll_count = 0;
  const std::string fake_mp4("\x00\x00\x00\x18" "ftypisom", 12);
  auto video_transport = [&](std::string_view method, std::string_view path,
                             std::string_view /*ct*/, std::string_view /*body*/)
      -> std::expected<llmp::cli::RunHttpResponse, std::string> {
    if (method == "POST" && path == "/v1/videos") {
      return llmp::cli::RunHttpResponse{
          .status = 200, .content_type = "application/json", .body = R"({"id":"vid-1","status":"queued"})"};
    }
    if (method == "GET" && path == "/v1/videos/vid-1") {
      ++poll_count;
      return llmp::cli::RunHttpResponse{
          .status = 200,
          .content_type = "application/json",
          .body = poll_count >= 2 ? R"({"id":"vid-1","status":"completed"})"
                                  : R"({"id":"vid-1","status":"running"})"};
    }
    if (method == "GET" && path == "/v1/videos/vid-1/content") {
      return llmp::cli::RunHttpResponse{
          .status = 200, .content_type = "video/mp4", .body = std::string(fake_mp4.data(), 12)};
    }
    return llmp::cli::RunHttpResponse{.status = 404, .content_type = "application/json", .body = "{}"};
  };
  MemCapture out;
  MemCapture err;
  const std::vector<std::string_view> vargs = {"--op", "video", "--output-dir", out_dir_str, "waves"};
  ASSERT_EQ(
      llmp::cli::RunPromptWithTransport(vargs, stdin, out.stream(), err.stream(), video_transport),
      llmp::cli::kExitOk)
      << err.text();
  EXPECT_GE(poll_count, 2);
  auto vdoc = llmp::base::json::Parse(out.text());
  ASSERT_TRUE(vdoc.has_value()) << out.text();
  ASSERT_EQ(vdoc->root().find("artifacts")->size(), 1U);
  EXPECT_EQ(vdoc->root().find("artifacts")->at(0).find("mime")->string(), "video/mp4");
}

TEST(RunCmdTest, StandaloneConfigRewritePreservesDropInsMultilineAndDisablesTls) {
  const std::string input =
      "schema_version = 2\n"
      "[storage]\n"
      "data_dir = \"/var/lib/llmp\"\n"
      "[client]\n"
      "bind = [\n"
      "  \"127.0.0.1\",\n"
      "  \"100.64.0.1\",\n"
      "]\n"
      "port = 8114\n"
      "default_model = \"main\"\n"
      "[management]\n"
      "bind = [\"127.0.0.1:8115\"]\n"
      "port = 8115\n"
      "[tls]\n"
      "local_ca = true\n"
      "[[tls.certificate]]\n"
      "names = [\"spark.local\"]\n"
      "pem = \"/etc/llmp/cert.pem\"\n"
      "[[models.main.extra]]\n"
      "name = \"keep-me\"\n";

  const std::string rewritten = llmp::cli::RewriteConfigForLoopback(input, 41001, 41002);
  EXPECT_THAT(rewritten, HasSubstr("bind = [\"127.0.0.1:41001\"]"));
  EXPECT_THAT(rewritten, HasSubstr("port = 41001"));
  EXPECT_THAT(rewritten, HasSubstr("bind = [\"127.0.0.1:41002\"]"));
  EXPECT_THAT(rewritten, HasSubstr("port = 41002"));
  EXPECT_THAT(rewritten, HasSubstr("default_model = \"main\""));
  EXPECT_THAT(rewritten, HasSubstr("[[models.main.extra]]"));
  EXPECT_THAT(rewritten, HasSubstr("name = \"keep-me\""));
  EXPECT_THAT(rewritten, HasSubstr("local_ca = false"));
  EXPECT_THAT(rewritten, Not(HasSubstr("100.64.0.1")));
  EXPECT_THAT(rewritten, Not(HasSubstr("[[tls.certificate]]")));
  EXPECT_THAT(rewritten, Not(HasSubstr("local_ca = true")));
}

TEST(RunCmdTest, StandaloneChildLifecycleAnchorReadyzAndSigterm) {
  const ScratchDir dir;
  const std::filesystem::path cfg = dir.path() / "custom.toml";
  const std::filesystem::path dropin_dir = dir.path() / "custom.d";
  std::filesystem::create_directories(dropin_dir);
  std::ofstream(cfg) << "schema_version = 2\n"
                        "[client]\n"
                        "bind = [\n"
                        "  \"127.0.0.1\",\n"
                        "]\n"
                        "port = 8114\n"
                        "[tls]\n"
                        "local_ca = true\n";
  std::ofstream(dropin_dir / "10-extra.toml") << "schema_version = 2\n"
                                                 "[client]\n"
                                                 "bind = [\"100.64.0.1\"]\n"
                                                 "default_model = \"from-dropin\"\n";

  const std::filesystem::path record_file = dir.path() / "record.txt";
  const std::filesystem::path fake_bin = dir.path() / "fake-llmp-runtime.py";
  {
    std::ofstream f(fake_bin);
    f << "#!/usr/bin/env python3\n"
         "import http.server, os, re, signal, sys, threading, time\n"
         "args = sys.argv[1:]\n"
         "cfg = args[args.index('--config') + 1]\n"
         "anchor = args[args.index('--anchor') + 1]\n"
         "txt = open(cfg).read()\n"
         "dropin = os.path.join(os.path.dirname(cfg), 'llmp.d', '10-extra.toml')\n"
         "has_dropin = os.path.isfile(dropin)\n"
         "m = re.search(r'127\\.0\\.0\\.1:(\\d+)', txt)\n"
         "port = int(m.group(1))\n"
         "with open('" << record_file.string() << "', 'w') as rf:\n"
         "    rf.write(f'{os.getpid()}|{anchor}|{os.path.dirname(cfg)}|{int(has_dropin)}|\\n')\n"
         "    rf.write(txt)\n"
         "ready = {'ok': False}\n"
         "class H(http.server.BaseHTTPRequestHandler):\n"
         "    def do_GET(self):\n"
         "        if self.path == '/readyz':\n"
         "            code = 200 if ready['ok'] else 503\n"
         "            ready['ok'] = True\n"
         "            self.send_response(code); self.end_headers(); self.wfile.write(b'{}')\n"
         "        else:\n"
         "            self.send_response(200); self.end_headers(); self.wfile.write(b'{}')\n"
         "    def log_message(self, *a): pass\n"
         "srv = http.server.HTTPServer(('127.0.0.1', port), H)\n"
         "signal.signal(signal.SIGTERM, lambda *a: os._exit(0))\n"
         "srv.serve_forever()\n";
  }
  ASSERT_EQ(::chmod(fake_bin.c_str(), 0755), 0);

  const std::filesystem::path lock_path = dir.path() / "gpu.lock";
  std::string temp_dir_used;
  std::string anchor_used;
  pid_t child_pid = -1;
  {
    auto started = llmp::cli::StandaloneRuntimeGuard::Start(
        cfg, fake_bin, lock_path, std::chrono::milliseconds(1000), std::chrono::seconds(5));
    ASSERT_TRUE(started.has_value()) << started.error().second;

    std::ifstream rf(record_file);
    std::string header;
    ASSERT_TRUE(std::getline(rf, header));
    const std::size_t p1 = header.find('|');
    const std::size_t p2 = header.find('|', p1 + 1);
    const std::size_t p3 = header.find('|', p2 + 1);
    const std::size_t p4 = header.find('|', p3 + 1);
    ASSERT_NE(p4, std::string::npos) << header;
    child_pid = static_cast<pid_t>(std::stoi(header.substr(0, p1)));
    anchor_used = header.substr(p1 + 1, p2 - p1 - 1);
    temp_dir_used = header.substr(p2 + 1, p3 - p2 - 1);
    const std::string has_dropin = header.substr(p3 + 1, p4 - p3 - 1);
    EXPECT_EQ(has_dropin, "1");
    EXPECT_TRUE(anchor_used.starts_with(temp_dir_used + "/"));
    EXPECT_TRUE(std::filesystem::exists(temp_dir_used));
  }
  // Guard stopped: child reaped and temp_dir cleaned up.
  EXPECT_FALSE(std::filesystem::exists(temp_dir_used));
  EXPECT_NE(::kill(child_pid, 0), 0);

  // Explicit missing --config fails instead of silently writing empty config.
  auto missing = llmp::cli::StandaloneRuntimeGuard::Start(
      dir.path() / "nope.toml", fake_bin, lock_path, std::chrono::milliseconds(1000),
      std::chrono::seconds(2));
  ASSERT_FALSE(missing.has_value());
  EXPECT_EQ(missing.error().first, llmp::cli::kExitNotFound);

  // SIGTERM delivered to parent `llmp run --standalone` cleans up child & temp dir.
  std::error_code rm_ec;
  std::filesystem::remove(record_file, rm_ec);
  const pid_t parent_pid = ::fork();
  ASSERT_GE(parent_pid, 0);
  if (parent_pid == 0) {
    const int devnull_fd = ::open("/dev/null", O_WRONLY);
    if (devnull_fd >= 0) {
      (void)::dup2(devnull_fd, STDOUT_FILENO);
      (void)::dup2(devnull_fd, STDERR_FILENO);
      (void)::close(devnull_fd);
    }
    int pipe_fds[2]{-1, -1};
    (void)::pipe(pipe_fds);
    (void)::dup2(pipe_fds[0], STDIN_FILENO);
    const std::string cfg_s = cfg.string();
    const std::string bin_s = fake_bin.string();
    const std::string lock_s = lock_path.string();
    const std::vector<std::string_view> rargs = {
        "--standalone", "--config", cfg_s, "--runtime-bin", bin_s, "--lock-file", lock_s,
        "--keepalive=30"};
    const int rc = llmp::cli::RunPrompt(rargs, stdin, stdout, stderr);
    _exit(rc);
  }
  bool recorded = false;
  for (int i = 0; i < 100; ++i) {
    if (std::filesystem::exists(record_file)) {
      recorded = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  ASSERT_TRUE(recorded) << "fake runtime did not start";
  std::string sig_header;
  {
    std::ifstream rf(record_file);
    ASSERT_TRUE(std::getline(rf, sig_header));
  }
  const std::size_t s1 = sig_header.find('|');
  const std::size_t s2 = sig_header.find('|', s1 + 1);
  const std::size_t s3 = sig_header.find('|', s2 + 1);
  ASSERT_NE(s3, std::string::npos) << sig_header;
  const pid_t grandchild_pid = static_cast<pid_t>(std::stoi(sig_header.substr(0, s1)));
  const std::string sig_temp_dir = sig_header.substr(s2 + 1, s3 - s2 - 1);
  ASSERT_TRUE(std::filesystem::exists(sig_temp_dir));

  ASSERT_EQ(::kill(parent_pid, SIGTERM), 0);
  int parent_status = 0;
  ASSERT_EQ(::waitpid(parent_pid, &parent_status, 0), parent_pid);
  EXPECT_FALSE(std::filesystem::exists(sig_temp_dir));
  // Child should be killed/reaped (give tiny grace in case PID reuse check races).
  bool grandchild_gone = false;
  for (int i = 0; i < 40; ++i) {
    if (::kill(grandchild_pid, 0) != 0) {
      grandchild_gone = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
  }
  EXPECT_TRUE(grandchild_gone);
}

TEST(McpCmdTest, CompactFramingBearerOnlyAuthAndAliasSchemas) {
  bool saw_bearer = false;
  bool saw_x_api_key = false;
  auto transport = [&](const llmp::mcp::UpstreamRequest& req)
      -> std::expected<llmp::mcp::UpstreamResponse, std::string> {
    for (const auto& [k, v] : req.headers) {
      std::string lk = k;
      for (char& c : lk) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
      if (lk == "authorization" && v == "Bearer secret-tok") saw_bearer = true;
      if (lk == "x-api-key") saw_x_api_key = true;
    }
    if (req.path == "/v1/models") {
      // Pretty-printed multiline upstream JSON must be compacted to one stdio line.
      return llmp::mcp::UpstreamResponse{
          .status = 200,
          .body = "{\n  \"data\": [\n    {\"id\": \"img-1\", \"modalities\": [\"image_generation\"]}\n  ]\n}",
          .headers = {}};
    }
    return llmp::mcp::UpstreamResponse{.status = 404, .body = "{}", .headers = {}};
  };

  std::string input =
      R"({"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}})" "\n"
      R"({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"list_media_models","arguments":{}}})" "\n";
  std::unique_ptr<std::FILE, decltype(&std::fclose)> in(
      ::fmemopen(input.data(), input.size(), "r"), &std::fclose);
  MemCapture out;
  MemCapture err;
  llmp::cli::McpCliOptions opts;
  opts.endpoint = "http://127.0.0.1:8114";
  opts.api_key = "secret-tok";
  const int rc =
      llmp::cli::RunMcpStdioWithTransport(opts, in.get(), out.stream(), err.stream(), transport);
  ASSERT_EQ(rc, llmp::cli::kExitOk) << err.text();
  EXPECT_TRUE(saw_bearer);
  EXPECT_FALSE(saw_x_api_key);

  const auto lines = SplitLines(out.text());
  ASSERT_EQ(lines.size(), 2U) << out.text();
  EXPECT_THAT(lines[1], HasSubstr("img-1"));

  // get_model_info and get_archive_info schemas allow `id` alias (no strict required:["model"/"repo"]).
  auto list_doc = llmp::base::json::Parse(lines[0]);
  ASSERT_TRUE(list_doc.has_value()) << lines[0];
  const auto tools = list_doc->root().find("result")->find("tools");
  ASSERT_TRUE(tools && tools->is_array());
  bool checked_model_info = false;
  bool checked_archive_info = false;
  for (std::size_t i = 0; i < tools->size(); ++i) {
    const auto t = tools->at(i);
    const std::string_view name = t.find("name")->string();
    if (name == "get_model_info") {
      checked_model_info = true;
      EXPECT_FALSE(t.find("inputSchema")->find("required").has_value());
    }
    if (name == "get_archive_info") {
      checked_archive_info = true;
      EXPECT_FALSE(t.find("inputSchema")->find("required").has_value());
    }
  }
  EXPECT_TRUE(checked_model_info);
  EXPECT_TRUE(checked_archive_info);
}

}  // namespace
