// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "cli/mcp_media.h"

#include <arpa/inet.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "base/build_info.h"
#include "base/json.h"
#include "cli/cli.h"

namespace {

using ::testing::HasSubstr;
using ::testing::Not;
using ::testing::StartsWith;

class Capture {
 public:
  Capture() : stream_(open_memstream(&buffer_, &size_)) {}
  Capture(const Capture&) = delete;
  Capture& operator=(const Capture&) = delete;
  Capture(Capture&&) = delete;
  Capture& operator=(Capture&&) = delete;
  ~Capture() {
    if (stream_ != nullptr) {
      (void)std::fclose(stream_);
    }
    std::free(buffer_);
  }

  std::FILE* stream() const { return stream_; }

  std::string text() {
    EXPECT_EQ(std::fflush(stream_), 0);
    return {buffer_, size_};
  }

 private:
  char* buffer_ = nullptr;
  std::size_t size_ = 0;
  std::FILE* stream_ = nullptr;
};

TEST(McpMedia, OptionsDefaults) {
  llmp::cli::McpMediaOptions options;
  EXPECT_EQ(options.endpoint, "http://127.0.0.1:8114");
  EXPECT_EQ(options.timeout_seconds, 0);
}

TEST(McpMedia, VideoDurationSecondsArgumentEmitsSeconds) {
  llmp::cli::McpMediaOptions options;
  bool video_called = false;
  std::string received_body;
  llmp::cli::HttpPostFn transport =
      [&](std::string_view method, std::string_view path, std::string_view content_type,
          std::string_view body) -> std::expected<std::pair<int, std::string>, std::string> {
    (void)content_type;
    video_called = true;
    EXPECT_EQ(method, "POST");
    EXPECT_EQ(path, "/v1/videos");
    received_body = std::string(body);
    return std::pair<int, std::string>{
        200, R"({"id":"video_dur_test","status":"queued","content_available":false})"};
  };

  const std::string video_req =
      R"({"jsonrpc":"2.0","id":42,"method":"tools/call","params":{"name":"generate_video","arguments":{"prompt":"timelapse nebula","duration_seconds":4.5}}})";
  auto res = llmp::cli::HandleMcpMediaMessage(video_req, options, transport);
  ASSERT_TRUE(res.has_value());
  EXPECT_TRUE(video_called);
  EXPECT_THAT(received_body, HasSubstr(R"("seconds":4.500)"));
}

TEST(McpMedia, InitializeAndPing) {
  llmp::cli::McpMediaOptions options;

  // initialize with custom protocolVersion
  const std::string init_req =
      R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05"}})";
  auto init_resp = llmp::cli::HandleMcpMediaMessage(init_req, options);
  ASSERT_TRUE(init_resp.has_value());
  auto doc = llmp::base::json::Parse(*init_resp);
  ASSERT_TRUE(doc.has_value()) << *init_resp;
  EXPECT_EQ(doc->root().find("id")->int64(), 1);
  auto result = doc->root().find("result");
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->find("protocolVersion")->string(), "2024-11-05");
  auto server_info = result->find("serverInfo");
  ASSERT_TRUE(server_info.has_value());
  EXPECT_EQ(server_info->find("name")->string(), "llmp-mcp-media");
  auto caps = result->find("capabilities");
  ASSERT_TRUE(caps.has_value());

  // ping
  const std::string ping_req = R"({"jsonrpc":"2.0","id":"msg-42","method":"ping"})";
  auto ping_resp = llmp::cli::HandleMcpMediaMessage(ping_req, options);
  ASSERT_TRUE(ping_resp.has_value());
  auto ping_doc = llmp::base::json::Parse(*ping_resp);
  ASSERT_TRUE(ping_doc.has_value());
  EXPECT_EQ(ping_doc->root().find("id")->string(), "msg-42");
  EXPECT_TRUE(ping_doc->root().find("result")->is_object());

  // notifications/initialized returns nullopt
  const std::string notif = R"({"jsonrpc":"2.0","method":"notifications/initialized"})";
  EXPECT_FALSE(llmp::cli::HandleMcpMediaMessage(notif, options).has_value());

  // general notification without id returns nullopt
  const std::string notif_other = R"({"jsonrpc":"2.0","method":"notifications/custom"})";
  EXPECT_FALSE(llmp::cli::HandleMcpMediaMessage(notif_other, options).has_value());
}

TEST(McpMedia, ProtocolErrors) {
  llmp::cli::McpMediaOptions options;

  // Parse error (-32700)
  auto parse_err = llmp::cli::HandleMcpMediaMessage("{broken json", options);
  ASSERT_TRUE(parse_err.has_value());
  EXPECT_THAT(*parse_err, HasSubstr(R"("code":-32700)"));

  // Method not found (-32601)
  auto method_err =
      llmp::cli::HandleMcpMediaMessage(R"({"jsonrpc":"2.0","id":99,"method":"foo/bar"})", options);
  ASSERT_TRUE(method_err.has_value());
  EXPECT_THAT(*method_err, HasSubstr(R"("code":-32601)"));

  // Missing method (-32600)
  auto invalid_req = llmp::cli::HandleMcpMediaMessage(R"({"jsonrpc":"2.0","id":100})", options);
  ASSERT_TRUE(invalid_req.has_value());
  EXPECT_THAT(*invalid_req, HasSubstr(R"("code":-32600)"));

  // Unknown tool call returns isError: true
  auto tool_err = llmp::cli::HandleMcpMediaMessage(
      R"({"jsonrpc":"2.0","id":101,"method":"tools/call","params":{"name":"unknown_tool","arguments":{}}})",
      options);
  ASSERT_TRUE(tool_err.has_value());
  EXPECT_THAT(*tool_err, HasSubstr(R"("isError":true)"));
  EXPECT_THAT(*tool_err, HasSubstr("unknown tool"));
}

TEST(McpMedia, ToolsListCompleteness) {
  llmp::cli::McpMediaOptions options;
  const std::string list_req = R"({"jsonrpc":"2.0","id":2,"method":"tools/list"})";
  auto resp = llmp::cli::HandleMcpMediaMessage(list_req, options);
  ASSERT_TRUE(resp.has_value());

  auto doc = llmp::base::json::Parse(*resp);
  ASSERT_TRUE(doc.has_value()) << *resp;
  auto result = doc->root().find("result");
  ASSERT_TRUE(result.has_value());
  auto tools = result->find("tools");
  ASSERT_TRUE(tools.has_value() && tools->is_array());
  EXPECT_EQ(tools->size(), 8U);

  std::vector<std::string> names;
  for (std::size_t i = 0; i < tools->size(); ++i) {
    auto t = tools->at(i);
    names.push_back(std::string(t.find("name")->string()));
    auto schema = t.find("inputSchema");
    ASSERT_TRUE(schema.has_value());
    EXPECT_EQ(schema->find("type")->string(), "object");
    EXPECT_TRUE(schema->find("properties")->is_object());
  }

  EXPECT_THAT(names, ::testing::UnorderedElementsAre("list_media_models", "generate_image",
                                                     "edit_image", "generate_speech",
                                                     "transcribe_audio", "generate_video",
                                                     "get_video_status", "cancel_video"));
}

TEST(McpMedia, ToolsCallWithCustomTransport) {
  llmp::cli::McpMediaOptions options{
      .endpoint = "http://127.0.0.1:8080", .api_key = "secret_key", .ca_cert_path = {}};

  // 1. generate_image
  bool image_called = false;
  llmp::cli::HttpPostFn image_transport =
      [&](std::string_view method, std::string_view path, std::string_view content_type,
          std::string_view body) -> std::expected<std::pair<int, std::string>, std::string> {
    image_called = true;
    EXPECT_EQ(method, "POST");
    EXPECT_EQ(path, "/v1/images/generations");
    EXPECT_EQ(content_type, "application/json");
    EXPECT_THAT(body, HasSubstr(R"("prompt":"a mountain sunset")"));
    EXPECT_THAT(body, HasSubstr(R"("response_format":"b64_json")"));
    return std::pair<int, std::string>{
        200, R"({"created":123,"data":[{"b64_json":"fake_png_base64_data"}]})"};
  };

  const std::string gen_img_req =
      R"({"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"generate_image","arguments":{"prompt":"a mountain sunset","size":"512x512"}}})";
  auto img_res = llmp::cli::HandleMcpMediaMessage(gen_img_req, options, image_transport);
  ASSERT_TRUE(img_res.has_value());
  EXPECT_TRUE(image_called);
  EXPECT_THAT(*img_res, HasSubstr(R"("isError":false)"));
  EXPECT_THAT(*img_res, HasSubstr(R"("type":"image")"));
  EXPECT_THAT(*img_res, HasSubstr(R"("mimeType":"image/png")"));
  EXPECT_THAT(*img_res, HasSubstr(R"("data":"fake_png_base64_data")"));

  // 2. edit_image
  bool edit_called = false;
  llmp::cli::HttpPostFn edit_transport =
      [&](std::string_view method, std::string_view path, std::string_view content_type,
          std::string_view body) -> std::expected<std::pair<int, std::string>, std::string> {
    (void)content_type;
    edit_called = true;
    EXPECT_EQ(method, "POST");
    EXPECT_EQ(path, "/v1/images/edits");
    EXPECT_THAT(body, HasSubstr(R"("image":"orig_b64")"));
    EXPECT_THAT(body, HasSubstr(R"("prompt":"make it snowy")"));
    return std::pair<int, std::string>{
        200, R"({"created":124,"data":[{"b64_json":"edited_png_base64"}]})"};
  };

  const std::string edit_img_req =
      R"({"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"edit_image","arguments":{"image":"orig_b64","prompt":"make it snowy"}}})";
  auto edit_res = llmp::cli::HandleMcpMediaMessage(edit_img_req, options, edit_transport);
  ASSERT_TRUE(edit_res.has_value());
  EXPECT_TRUE(edit_called);
  EXPECT_THAT(*edit_res, HasSubstr(R"("data":"edited_png_base64")"));

  // 3. generate_speech
  bool speech_called = false;
  llmp::cli::HttpPostFn speech_transport =
      [&](std::string_view method, std::string_view path, std::string_view content_type,
          std::string_view body) -> std::expected<std::pair<int, std::string>, std::string> {
    (void)content_type;
    speech_called = true;
    EXPECT_EQ(method, "POST");
    EXPECT_EQ(path, "/v1/audio/speech");
    EXPECT_THAT(body, HasSubstr(R"("input":"Hello world")"));
    std::string fake_wav = "RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00data\x00\x00\x00\x00";
    return std::pair<int, std::string>{200, fake_wav};
  };

  const std::string speech_req =
      R"({"jsonrpc":"2.0","id":12,"method":"tools/call","params":{"name":"generate_speech","arguments":{"input":"Hello world","voice":"alloy"}}})";
  auto speech_res = llmp::cli::HandleMcpMediaMessage(speech_req, options, speech_transport);
  ASSERT_TRUE(speech_res.has_value());
  EXPECT_TRUE(speech_called);
  EXPECT_THAT(*speech_res, HasSubstr(R"("type":"audio")"));
  EXPECT_THAT(*speech_res, HasSubstr(R"("mimeType":"audio/wav")"));

  // A voice-cloning reference is forwarded as given, or refused as a tool
  // error when it is not a string; null is absent (C7).
  speech_called = false;
  std::string forwarded;
  llmp::cli::HttpPostFn reference_transport =
      [&](std::string_view, std::string_view, std::string_view,
          std::string_view body) -> std::expected<std::pair<int, std::string>, std::string> {
    speech_called = true;
    forwarded = std::string(body);
    return std::pair<int, std::string>{400, R"({"error":{"message":"refused"}})"};
  };
  auto with_reference = llmp::cli::HandleMcpMediaMessage(
      R"({"jsonrpc":"2.0","id":13,"method":"tools/call","params":{"name":"generate_speech","arguments":{"input":"Hi","reference_audio":"UklGRg==","reference_text":"words"}}})",
      options, reference_transport);
  ASSERT_TRUE(with_reference.has_value());
  EXPECT_TRUE(speech_called);
  EXPECT_THAT(forwarded, HasSubstr(R"("reference_audio":"UklGRg==")"));
  EXPECT_THAT(forwarded, HasSubstr(R"("reference_text":"words")"));
  for (const std::string_view bad : {R"("reference_audio":7)", R"("reference_text":{})"}) {
    speech_called = false;
    auto refused = llmp::cli::HandleMcpMediaMessage(
        std::format(
            R"({{"jsonrpc":"2.0","id":14,"method":"tools/call","params":{{"name":"generate_speech","arguments":{{"input":"Hi",{}}}}}}})",
            bad),
        options, reference_transport);
    ASSERT_TRUE(refused.has_value()) << bad;
    EXPECT_FALSE(speech_called) << bad;
    EXPECT_THAT(*refused, HasSubstr(R"("isError":true)")) << bad;
    EXPECT_THAT(*refused, HasSubstr("must be a string")) << bad;
  }
  speech_called = false;
  auto null_reference = llmp::cli::HandleMcpMediaMessage(
      R"({"jsonrpc":"2.0","id":15,"method":"tools/call","params":{"name":"generate_speech","arguments":{"input":"Hi","reference_audio":null}}})",
      options, reference_transport);
  ASSERT_TRUE(null_reference.has_value());
  EXPECT_TRUE(speech_called);
  EXPECT_THAT(forwarded, Not(HasSubstr("reference_audio")));

  // 4. transcribe_audio
  bool trsc_called = false;
  llmp::cli::HttpPostFn trsc_transport =
      [&](std::string_view method, std::string_view path, std::string_view content_type,
          std::string_view body) -> std::expected<std::pair<int, std::string>, std::string> {
    (void)content_type;
    trsc_called = true;
    EXPECT_EQ(method, "POST");
    EXPECT_EQ(path, "/v1/audio/transcriptions");
    EXPECT_THAT(body, HasSubstr(R"("file":"audio_b64")"));
    return std::pair<int, std::string>{200, R"({"text":"Recognized speech transcript"})"};
  };

  const std::string trsc_req =
      R"({"jsonrpc":"2.0","id":13,"method":"tools/call","params":{"name":"transcribe_audio","arguments":{"file":"audio_b64","model":"whisper"}}})";
  auto trsc_res = llmp::cli::HandleMcpMediaMessage(trsc_req, options, trsc_transport);
  ASSERT_TRUE(trsc_res.has_value());
  EXPECT_TRUE(trsc_called);
  EXPECT_THAT(*trsc_res, HasSubstr("Recognized speech transcript"));

  // 5. generate_video
  bool video_gen_called = false;
  llmp::cli::HttpPostFn video_transport =
      [&](std::string_view method, std::string_view path, std::string_view content_type,
          std::string_view body) -> std::expected<std::pair<int, std::string>, std::string> {
    (void)content_type;
    video_gen_called = true;
    EXPECT_EQ(method, "POST");
    EXPECT_EQ(path, "/v1/videos");
    EXPECT_THAT(body, HasSubstr(R"("prompt":"a flowing river")"));
    return std::pair<int, std::string>{
        200, R"({"id":"video_12345","status":"queued","content_available":false})"};
  };

  const std::string video_req =
      R"({"jsonrpc":"2.0","id":14,"method":"tools/call","params":{"name":"generate_video","arguments":{"prompt":"a flowing river"}}})";
  auto video_res = llmp::cli::HandleMcpMediaMessage(video_req, options, video_transport);
  ASSERT_TRUE(video_res.has_value());
  EXPECT_TRUE(video_gen_called);
  EXPECT_THAT(*video_res, HasSubstr("video_12345"));

  // 6. get_video_status (fetches content if completed)
  unsigned video_status_calls = 0;
  llmp::cli::HttpPostFn video_status_transport =
      [&](std::string_view method, std::string_view path, std::string_view content_type,
          std::string_view body) -> std::expected<std::pair<int, std::string>, std::string> {
    (void)content_type;
    (void)body;
    ++video_status_calls;
    EXPECT_EQ(method, "GET");
    if (path == "/v1/videos/video_12345") {
      return std::pair<int, std::string>{
          200, R"({"id":"video_12345","status":"completed","content_available":true})"};
    }
    if (path == "/v1/videos/video_12345/content") {
      return std::pair<int, std::string>{200, std::string("\x00\x00\x00\x18"
                                                          "ftypmp42",
                                                          12)};
    }
    return std::unexpected(std::string("not found"));
  };

  const std::string status_req =
      R"({"jsonrpc":"2.0","id":15,"method":"tools/call","params":{"name":"get_video_status","arguments":{"id":"video_12345","include_content":true}}})";
  auto status_res = llmp::cli::HandleMcpMediaMessage(status_req, options, video_status_transport);
  ASSERT_TRUE(status_res.has_value());
  EXPECT_EQ(video_status_calls, 2U);
  EXPECT_THAT(*status_res, HasSubstr(R"("type":"resource")"));
  EXPECT_THAT(*status_res, HasSubstr(R"("mimeType":"video/mp4")"));
  EXPECT_THAT(*status_res, HasSubstr(R"("uri":"video://video_12345")"));

  // HTTP error propagation (isError: true)
  llmp::cli::HttpPostFn fail_transport =
      [&](std::string_view, std::string_view, std::string_view,
          std::string_view) -> std::expected<std::pair<int, std::string>, std::string> {
    return std::pair<int, std::string>{
        400, R"({"error":{"message":"invalid image dimensions","code":"bad_size"}})"};
  };

  auto fail_res = llmp::cli::HandleMcpMediaMessage(gen_img_req, options, fail_transport);
  ASSERT_TRUE(fail_res.has_value());
  EXPECT_THAT(*fail_res, HasSubstr(R"("isError":true)"));
  EXPECT_THAT(*fail_res, HasSubstr("HTTP 400: invalid image dimensions"));

  // Verify upstream JSON error message is surfaced across speech, transcription, and video tools
  // (A11)
  auto speech_fail = llmp::cli::HandleMcpMediaMessage(speech_req, options, fail_transport);
  ASSERT_TRUE(speech_fail.has_value());
  EXPECT_THAT(*speech_fail, HasSubstr("HTTP 400: invalid image dimensions"));

  auto trsc_fail = llmp::cli::HandleMcpMediaMessage(trsc_req, options, fail_transport);
  ASSERT_TRUE(trsc_fail.has_value());
  EXPECT_THAT(*trsc_fail, HasSubstr("HTTP 400: invalid image dimensions"));

  auto vid_fail = llmp::cli::HandleMcpMediaMessage(video_req, options, fail_transport);
  ASSERT_TRUE(vid_fail.has_value());
  EXPECT_THAT(*vid_fail, HasSubstr("HTTP 400: invalid image dimensions"));

  auto status_fail = llmp::cli::HandleMcpMediaMessage(status_req, options, fail_transport);
  ASSERT_TRUE(status_fail.has_value());
  EXPECT_THAT(*status_fail, HasSubstr("HTTP 400: invalid image dimensions"));
}

TEST(McpMedia, LiveLoopbackChunkedTransferEncoding) {
  int server_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(server_fd, 0);

  struct sockaddr_in sin{};
  sin.sin_family = AF_INET;
  sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  sin.sin_port = 0;
  ASSERT_EQ(::bind(server_fd, reinterpret_cast<struct sockaddr*>(&sin), sizeof(sin)), 0);
  ASSERT_EQ(::listen(server_fd, 1), 0);

  socklen_t sin_len = sizeof(sin);
  ASSERT_EQ(::getsockname(server_fd, reinterpret_cast<struct sockaddr*>(&sin), &sin_len), 0);
  const int port = ntohs(sin.sin_port);

  std::thread server_thread([server_fd]() {
    int client_fd = ::accept(server_fd, nullptr, nullptr);
    if (client_fd >= 0) {
      char buf[2048];
      (void)::recv(client_fd, buf, sizeof(buf), 0);
      const std::string part1 = R"({"data":[{"b64_json":")";
      const std::string part2 = R"(chunked_png_payload"}]})";
      std::string resp = std::format(
          "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
          "Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
          "{:x}\r\n{}\r\n{:x};ext=1\r\n{}\r\n0\r\n\r\n",
          part1.size(), part1, part2.size(), part2);
      (void)::send(client_fd, resp.data(), resp.size(), 0);
      ::close(client_fd);
    }
    ::close(server_fd);
  });

  llmp::cli::McpMediaOptions options;
  options.endpoint = std::format("http://127.0.0.1:{}", port);
  const std::string req =
      R"({"jsonrpc":"2.0","id":78,"method":"tools/call","params":{"name":"generate_image","arguments":{"prompt":"chunked cat"}}})";
  auto res = llmp::cli::HandleMcpMediaMessage(req, options, nullptr);
  ASSERT_TRUE(res.has_value());
  EXPECT_THAT(*res, HasSubstr(R"("isError":false)"));
  EXPECT_THAT(*res, HasSubstr(R"("data":"chunked_png_payload")"));
  server_thread.join();
}

TEST(McpMedia, LiveLoopbackSocketTransport) {
  // Bind standard loopback TCP server to ephemeral port 127.0.0.1:0
  int server_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(server_fd, 0);

  struct sockaddr_in sin{};
  sin.sin_family = AF_INET;
  sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  sin.sin_port = 0;
  ASSERT_EQ(::bind(server_fd, reinterpret_cast<struct sockaddr*>(&sin), sizeof(sin)), 0);
  ASSERT_EQ(::listen(server_fd, 1), 0);

  socklen_t sin_len = sizeof(sin);
  ASSERT_EQ(::getsockname(server_fd, reinterpret_cast<struct sockaddr*>(&sin), &sin_len), 0);
  const int port = ntohs(sin.sin_port);

  std::atomic<bool> thread_done{false};
  std::thread server_thread([server_fd, &thread_done]() {
    int client_fd = ::accept(server_fd, nullptr, nullptr);
    if (client_fd >= 0) {
      char buf[2048];
      ssize_t n = ::recv(client_fd, buf, sizeof(buf), 0);
      if (n > 0) {
        std::string_view req(buf, static_cast<std::size_t>(n));
        EXPECT_THAT(req, StartsWith("POST /v1/images/generations HTTP/1.1\r\n"));
        EXPECT_THAT(req, HasSubstr("Authorization: Bearer test_auth_token\r\n"));
        EXPECT_THAT(req, HasSubstr("User-Agent: llmp-mcp-media\r\n"));

        std::string body = R"({"data":[{"b64_json":"live_socket_image_data"}]})";
        std::string resp = std::format(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
            "{}\r\nConnection: close\r\n\r\n{}",
            body.size(), body);
        (void)::send(client_fd, resp.data(), resp.size(), 0);
      }
      ::close(client_fd);
    }
    ::close(server_fd);
    thread_done.store(true);
  });

  llmp::cli::McpMediaOptions options{
      .endpoint = std::format("http://127.0.0.1:{}", port),
      .api_key = "test_auth_token",
      .ca_cert_path = {},
  };

  const std::string req =
      R"({"jsonrpc":"2.0","id":77,"method":"tools/call","params":{"name":"generate_image","arguments":{"prompt":"a socket cat"}}})";

  // Use nullptr transport so it executes DefaultHttpTransport over the real socket!
  auto res = llmp::cli::HandleMcpMediaMessage(req, options, nullptr);
  ASSERT_TRUE(res.has_value());
  EXPECT_THAT(*res, HasSubstr(R"("isError":false)"));
  EXPECT_THAT(*res, HasSubstr(R"("data":"live_socket_image_data")"));

  server_thread.join();
  EXPECT_TRUE(thread_done.load());
}

TEST(McpMedia, RunMcpMediaStdioLoop) {
  // Feed input with initialize, notifications/initialized, ping
  std::string input_data =
      R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05"}})"
      "\n"
      R"({"jsonrpc":"2.0","method":"notifications/initialized"})"
      "\n"
      R"({"jsonrpc":"2.0","id":2,"method":"ping"})"
      "\n";

  std::FILE* in = fmemopen(input_data.data(), input_data.size(), "r");
  ASSERT_NE(in, nullptr);

  char* out_buf = nullptr;
  std::size_t out_size = 0;
  std::FILE* out = open_memstream(&out_buf, &out_size);
  ASSERT_NE(out, nullptr);

  char* err_buf = nullptr;
  std::size_t err_size = 0;
  std::FILE* err = open_memstream(&err_buf, &err_size);
  ASSERT_NE(err, nullptr);

  const std::vector<std::string_view> args = {"--endpoint", "http://127.0.0.1:9090", "--api-key",
                                              "k123"};
  int status = llmp::cli::RunMcpMedia(args, in, out, err);
  EXPECT_EQ(status, llmp::cli::kExitOk);

  (void)std::fclose(in);
  (void)std::fclose(out);
  (void)std::fclose(err);

  std::string out_str(out_buf, out_size);
  std::free(out_buf);
  std::free(err_buf);

  // Exactly two JSON-RPC responses (initialize and ping; no response for notifications/initialized)
  EXPECT_THAT(out_str, HasSubstr(R"("protocolVersion":"2024-11-05")"));
  EXPECT_THAT(out_str, HasSubstr(R"("id":2,"result":{})"));
}

struct Result {
  int status;
  std::string out;
  std::string err;
};

Result RunWith(std::vector<std::string_view> args) {
  Capture out;
  Capture err;
  const int status = llmp::cli::Run(args, out.stream(), err.stream());
  return {.status = status, .out = out.text(), .err = err.text()};
}

TEST(Cli, McpMediaArgumentHandling) {
  // --help
  const Result help_res = RunWith({"mcp-media", "--help"});
  EXPECT_EQ(help_res.status, llmp::cli::kExitOk);
  EXPECT_THAT(
      help_res.out,
      HasSubstr("llmp mcp-media [--endpoint URL] [--api-key KEY] [--ca-cert PATH] [--timeout SECONDS]"));
  EXPECT_THAT(help_res.out, HasSubstr("8114"));

  // Missing argument to --endpoint
  const Result ep_res = RunWith({"mcp-media", "--endpoint"});
  EXPECT_EQ(ep_res.status, llmp::cli::kExitUsage);
  EXPECT_THAT(ep_res.err, HasSubstr("--endpoint needs a URL"));

  // Missing argument to --api-key
  const Result key_res = RunWith({"mcp-media", "--api-key"});
  EXPECT_EQ(key_res.status, llmp::cli::kExitUsage);
  EXPECT_THAT(key_res.err, HasSubstr("--api-key needs a KEY"));

  // Missing or invalid argument to --timeout
  const Result timeout_miss = RunWith({"mcp-media", "--timeout"});
  EXPECT_EQ(timeout_miss.status, llmp::cli::kExitUsage);
  EXPECT_THAT(timeout_miss.err, HasSubstr("--timeout needs a non-negative integer"));

  // --timeout 0 is accepted as unlimited timeout (--help exits after parsing --timeout 0 without
  // reading std::cin)
  const Result timeout_zero = RunWith({"mcp-media", "--timeout", "0", "--help"});
  EXPECT_EQ(timeout_zero.status, llmp::cli::kExitOk);

  const Result timeout_neg = RunWith({"mcp-media", "--timeout", "-10"});
  EXPECT_EQ(timeout_neg.status, llmp::cli::kExitUsage);
  EXPECT_THAT(timeout_neg.err, HasSubstr("--timeout needs a non-negative integer"));

  const Result timeout_nan = RunWith({"mcp-media", "--timeout", "xyz"});
  EXPECT_EQ(timeout_nan.status, llmp::cli::kExitUsage);
  EXPECT_THAT(timeout_nan.err, HasSubstr("--timeout needs a non-negative integer"));

  // Unexpected argument
  const Result bogus_res = RunWith({"mcp-media", "--bogus"});
  EXPECT_EQ(bogus_res.status, llmp::cli::kExitUsage);
  EXPECT_THAT(bogus_res.err, HasSubstr("unexpected argument '--bogus'"));
}

TEST(McpMedia, Unsigned64BitSeedsAboveInt64MaxPreserved) {
  constexpr std::uint64_t kHighSeed = (std::uint64_t{1} << 63U) + 1U;
  constexpr std::uint64_t kMaxSeed = std::numeric_limits<std::uint64_t>::max();
  llmp::cli::McpMediaOptions options;

  // 1. generate_image preserves 2^63 + 1
  {
    std::string captured_body;
    llmp::cli::HttpPostFn mock =
        [&](std::string_view, std::string_view, std::string_view,
            std::string_view body) -> std::expected<std::pair<int, std::string>, std::string> {
      captured_body = std::string(body);
      return std::pair{200, std::string(R"({"data":[{"b64_json":"AA=="}]})")};
    };
    const std::string req = std::format(
        R"({{"jsonrpc":"2.0","id":101,"method":"tools/call","params":{{"name":"generate_image","arguments":{{"prompt":"p","seed":{}}}}}}})",
        kHighSeed);
    auto res = llmp::cli::HandleMcpMediaMessage(req, options, mock);
    ASSERT_TRUE(res.has_value());
    EXPECT_THAT(*res, HasSubstr(R"("isError":false)"));
    EXPECT_THAT(captured_body, HasSubstr(std::format(R"("seed":{})", kHighSeed)));
  }

  // 2. edit_image preserves UINT64_MAX
  {
    std::string captured_body;
    llmp::cli::HttpPostFn mock =
        [&](std::string_view, std::string_view, std::string_view,
            std::string_view body) -> std::expected<std::pair<int, std::string>, std::string> {
      captured_body = std::string(body);
      return std::pair{200, std::string(R"({"data":[{"b64_json":"BB=="}]})")};
    };
    const std::string req = std::format(
        R"({{"jsonrpc":"2.0","id":102,"method":"tools/call","params":{{"name":"edit_image","arguments":{{"image":"AA==","prompt":"p","seed":{}}}}}}})",
        kMaxSeed);
    auto res = llmp::cli::HandleMcpMediaMessage(req, options, mock);
    ASSERT_TRUE(res.has_value());
    EXPECT_THAT(*res, HasSubstr(R"("isError":false)"));
    EXPECT_THAT(captured_body, HasSubstr(std::format(R"("seed":{})", kMaxSeed)));
  }

  // 3. generate_video preserves 2^63 + 1
  {
    std::string captured_body;
    llmp::cli::HttpPostFn mock =
        [&](std::string_view, std::string_view, std::string_view,
            std::string_view body) -> std::expected<std::pair<int, std::string>, std::string> {
      captured_body = std::string(body);
      return std::pair{200, std::string(R"({"id":"video_1","status":"queued"})")};
    };
    const std::string req = std::format(
        R"({{"jsonrpc":"2.0","id":103,"method":"tools/call","params":{{"name":"generate_video","arguments":{{"prompt":"p","seed":{}}}}}}})",
        kHighSeed);
    auto res = llmp::cli::HandleMcpMediaMessage(req, options, mock);
    ASSERT_TRUE(res.has_value());
    EXPECT_THAT(*res, HasSubstr(R"("isError":false)"));
    EXPECT_THAT(captured_body, HasSubstr(std::format(R"("seed":{})", kHighSeed)));
  }

  // 4. Negative seed is rejected with an error instead of silently turning into 0
  {
    llmp::cli::HttpPostFn mock =
        [&](std::string_view, std::string_view, std::string_view,
            std::string_view) -> std::expected<std::pair<int, std::string>, std::string> {
      return std::pair{200, std::string(R"({"data":[{"b64_json":"AA=="}]})")};
    };
    const std::string req =
        R"({"jsonrpc":"2.0","id":104,"method":"tools/call","params":{"name":"generate_image","arguments":{"prompt":"p","seed":-1}}})";
    auto res = llmp::cli::HandleMcpMediaMessage(req, options, mock);
    ASSERT_TRUE(res.has_value());
    EXPECT_THAT(*res, HasSubstr(R"("isError":true)"));
    EXPECT_THAT(*res, HasSubstr("unsigned 64-bit integer"));
  }
}

TEST(McpMedia, TruncatedHttpBodyOnPrematureEofReturnsError) {
  int server_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(server_fd, 0);

  struct sockaddr_in sin{};
  sin.sin_family = AF_INET;
  sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  sin.sin_port = 0;
  ASSERT_EQ(::bind(server_fd, reinterpret_cast<struct sockaddr*>(&sin), sizeof(sin)), 0);
  ASSERT_EQ(::listen(server_fd, 1), 0);

  socklen_t sin_len = sizeof(sin);
  ASSERT_EQ(::getsockname(server_fd, reinterpret_cast<struct sockaddr*>(&sin), &sin_len), 0);
  const int port = ntohs(sin.sin_port);

  std::thread server_thread([server_fd]() {
    int client_fd = ::accept(server_fd, nullptr, nullptr);
    if (client_fd >= 0) {
      char buf[2048];
      (void)::recv(client_fd, buf, sizeof(buf), 0);
      // Advertise Content-Length: 1000, send only 10 bytes, then close prematurely.
      const std::string resp =
          "HTTP/1.1 200 OK\r\nContent-Type: audio/wav\r\nContent-Length: 1000\r\n"
          "Connection: close\r\n\r\n0123456789";
      (void)::send(client_fd, resp.data(), resp.size(), 0);
      ::close(client_fd);
    }
    ::close(server_fd);
  });

  llmp::cli::McpMediaOptions options;
  options.endpoint = std::format("http://127.0.0.1:{}", port);

  const std::string req =
      R"({"jsonrpc":"2.0","id":88,"method":"tools/call","params":{"name":"generate_speech","arguments":{"input":"hello"}}})";
  auto res = llmp::cli::HandleMcpMediaMessage(req, options, nullptr);
  ASSERT_TRUE(res.has_value());
  EXPECT_THAT(*res, HasSubstr(R"("isError":true)"));
  EXPECT_THAT(*res, HasSubstr("HTTP request failed:"));

  server_thread.join();
}

TEST(McpMedia, RejectsSymlinkInputAndOutputPaths) {
  const auto base =
      std::filesystem::temp_directory_path() / std::format("llmp-mcp-symlink-test-{}", ::getpid());
  std::filesystem::create_directories(base);
  const auto target = base / "real.bin";
  std::ofstream(target) << "secret";
  const auto link_in = base / "in_link.bin";
  const auto link_out = base / "out_link.bin";
  std::filesystem::create_symlink(target, link_in);
  std::filesystem::create_symlink(target, link_out);

  llmp::cli::McpMediaOptions options;
  llmp::cli::HttpPostFn mock =
      [](std::string_view, std::string_view, std::string_view,
         std::string_view) -> std::expected<std::pair<int, std::string>, std::string> {
    return std::pair{200, std::string(R"({"data":[{"b64_json":"AA=="}]})")};
  };

  // Symlink input must be rejected.
  const std::string read_req = std::format(
      R"({{"jsonrpc":"2.0","id":201,"method":"tools/call","params":{{"name":"edit_image","arguments":{{"prompt":"p","image_path":"{}"}}}}}})",
      link_in.string());
  auto read_res = llmp::cli::HandleMcpMediaMessage(read_req, options, mock);
  ASSERT_TRUE(read_res.has_value());
  EXPECT_THAT(*read_res, HasSubstr(R"("isError":true)"));

  // Symlink output must be rejected without overwriting target.
  const std::string write_req = std::format(
      R"({{"jsonrpc":"2.0","id":202,"method":"tools/call","params":{{"name":"generate_image","arguments":{{"prompt":"p","output_path":"{}"}}}}}})",
      link_out.string());
  auto write_res = llmp::cli::HandleMcpMediaMessage(write_req, options, mock);
  ASSERT_TRUE(write_res.has_value());
  EXPECT_THAT(*write_res, HasSubstr(R"("isError":true)"));
  EXPECT_THAT(*write_res, HasSubstr("symlink"));

  std::ifstream check(target);
  std::string contents;
  check >> contents;
  EXPECT_EQ(contents, "secret");

  std::filesystem::remove_all(base);
}

}  // namespace
