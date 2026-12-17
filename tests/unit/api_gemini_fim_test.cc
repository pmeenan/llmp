// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Unit and loopback-HTTP integration tests for Slice M5-06:
// - Google Gemini `v1beta` API (`GET /v1beta/models`, `GET /v1beta/models/{model}`,
//   `POST /v1beta/models/{model}:generateContent`, `:streamGenerateContent?alt=sse`,
//   `:countTokens`, function calling, image `inlineData` in and out, error shapes)
// - Fill-in-the-middle (FIM) tokenizer detection, prompt formatting, and all three
//   HTTP surfaces (`POST /v1/completions` `suffix`, `POST /v1/fim/completions`,
//   `POST /infill`, refusal on non-FIM models).

#include <arpa/inet.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <netinet/in.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <expected>
#include <format>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "base/json.h"
#include "chat/fim.h"
#include "config/node_config.h"
#include "runtime/api.h"
#include "runtime/api_fim.h"
#include "runtime/api_gemini.h"
#include "runtime/api_server.h"
#include "runtime/binding.h"
#include "runtime/completion_tokens.h"
#include "runtime/http.h"
#include "tokenizer/tokenizer.h"

namespace {

namespace api = llmp::runtime::api;
namespace chat = llmp::chat;
namespace http = llmp::runtime::http;
namespace json = llmp::base::json;
namespace tok = llmp::tokenizer;
using ::testing::HasSubstr;

// Minimal valid 1x1 PNG (base64-encoded).
constexpr std::string_view kTinyPngB64 =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";

// Builds a minimal byte-level BPE Tokenizer containing all 256 single-byte
// tokens plus optional extra control tokens.
tok::Tokenizer MakeTokenizer(std::initializer_list<std::string_view> control_tokens) {
  tok::TokenizerSpec spec;
  // GPT-2 byte alphabet: 256 byte tokens.
  for (int b = 0; b < 256; ++b) {
    // Use raw UTF-8 BPE with <0xNN> byte fallbacks for simplicity and compactness.
    spec.tokens.push_back(std::format("<0x{:02X}>", b));
    spec.kinds.push_back(tok::TokenKind::kByte);
  }
  spec.tokens.emplace_back("\xe2\x96\x81");
  spec.kinds.push_back(tok::TokenKind::kNormal);
  spec.pre_tokenizer = tok::PreTokenizer::kRawBpe;
  spec.split_expressions.clear();
  for (std::string_view t : control_tokens) {
    spec.tokens.emplace_back(t);
    spec.kinds.push_back(tok::TokenKind::kControl);
  }
  auto created = tok::Tokenizer::Create(std::move(spec));
  EXPECT_TRUE(created.has_value()) << (created ? "" : created.error().ToString());
  return std::move(*created);
}

// ---------------------------------------------------------------- FIM Tokenizer & Prompt Tests

TEST(FimTokenizerTest, DetectsAllStandardFamiliesAndRefusesNonFim) {
  {
    auto t = MakeTokenizer({"<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>", "<|file_sep|>"});
    auto fim = chat::DetectFimTokens(t);
    ASSERT_TRUE(fim.has_value());
    EXPECT_EQ(fim->family, chat::FimFamily::kQwen);
    EXPECT_EQ(fim->prefix, "<|fim_prefix|>");
    EXPECT_EQ(fim->suffix, "<|fim_suffix|>");
    EXPECT_EQ(fim->middle, "<|fim_middle|>");
    EXPECT_EQ(fim->file_sep, "<|file_sep|>");
    EXPECT_FALSE(fim->suffix_first);
    EXPECT_EQ(chat::FormatFimPrompt(*fim, "int x = ", ";\n"),
              "<|fim_prefix|>int x = <|fim_suffix|>;\n<|fim_middle|>");
  }
  {
    auto t = MakeTokenizer(
        {"<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>", "<|file_separator|>"});
    auto fim = chat::DetectFimTokens(t);
    ASSERT_TRUE(fim.has_value());
    EXPECT_EQ(fim->family, chat::FimFamily::kGemma);
    EXPECT_EQ(fim->file_sep, "<|file_separator|>");
  }
  {
    auto t = MakeTokenizer({"<\xef\xbd\x9c" "fim\xe2\x96\x81" "begin\xef\xbd\x9c>",
                            "<\xef\xbd\x9c" "fim\xe2\x96\x81" "hole\xef\xbd\x9c>",
                            "<\xef\xbd\x9c" "fim\xe2\x96\x81" "end\xef\xbd\x9c>"});
    auto fim = chat::DetectFimTokens(t);
    ASSERT_TRUE(fim.has_value());
    EXPECT_EQ(fim->family, chat::FimFamily::kDeepSeek);
    EXPECT_FALSE(fim->suffix_first);
  }
  {
    auto t = MakeTokenizer({"[PREFIX]", "[SUFFIX]"});
    auto fim = chat::DetectFimTokens(t);
    ASSERT_TRUE(fim.has_value());
    EXPECT_EQ(fim->family, chat::FimFamily::kMistral);
    EXPECT_TRUE(fim->suffix_first);
    EXPECT_EQ(chat::FormatFimPrompt(*fim, "def f():\n    ", "\n    return x"),
              "[SUFFIX]\n    return x[PREFIX]def f():\n    ");
  }
  {
    auto t = MakeTokenizer({"<fim_prefix>", "<fim_suffix>", "<fim_middle>", "<file_sep>"});
    auto fim = chat::DetectFimTokens(t);
    ASSERT_TRUE(fim.has_value());
    EXPECT_EQ(fim->family, chat::FimFamily::kStarCoder);
    EXPECT_EQ(fim->file_sep, "<file_sep>");
  }
  {
    auto t = MakeTokenizer({"<PRE>", "<SUF>", "<MID>"});
    auto fim = chat::DetectFimTokens(t);
    ASSERT_TRUE(fim.has_value());
    EXPECT_EQ(fim->family, chat::FimFamily::kCodeLlama);
  }
  {
    auto t = MakeTokenizer({"<|endoftext|>"});
    EXPECT_FALSE(chat::DetectFimTokens(t).has_value());
  }
}

TEST(FimTokenizerTest, PrepareLiteralPromptFormatsFimAndRefusesNonFim) {
  auto qwen_tok =
      MakeTokenizer({"<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>", "<|file_sep|>"});
  auto plain_tok = MakeTokenizer({"<|endoftext|>"});

  api::CompletionRequest req;
  req.options.model = "qwen-coder";
  req.options.max_tokens = 16;
  req.prompt = "a";
  req.suffix = "b";
  req.fim_required = true;
  req.extra_files.push_back({.filename = "foo.h", .text = "int foo();"});

  auto ok = api::PrepareLiteralPrompt(req, qwen_tok, 1024, 1 << 20);
  ASSERT_TRUE(ok.has_value()) << ok.error().message;
  EXPECT_THAT(ok->text, HasSubstr("<|file_sep|>foo.h\nint foo();\n"));
  EXPECT_THAT(ok->text, HasSubstr("<|fim_prefix|>a<|fim_suffix|>b<|fim_middle|>"));

  auto refused = api::PrepareLiteralPrompt(req, plain_tok, 1024, 1 << 20);
  ASSERT_FALSE(refused.has_value());
  EXPECT_EQ(refused.error().status, 400);
  EXPECT_EQ(refused.error().code, "unsupported_fim");
}

TEST(FimTokenizerTest, PreventsSpecialTokenInjectionInUserCode) {
  auto qwen_tok = MakeTokenizer(
      {"<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>", "<|file_sep|>", "<|endoftext|>"});
  const auto prefix_id = *qwen_tok.Find("<|fim_prefix|>");
  const auto suffix_id = *qwen_tok.Find("<|fim_suffix|>");
  const auto middle_id = *qwen_tok.Find("<|fim_middle|>");
  const auto sep_id = *qwen_tok.Find("<|file_sep|>");
  const auto eot_id = *qwen_tok.Find("<|endoftext|>");

  api::CompletionRequest req;
  req.options.model = "qwen-coder";
  req.options.max_tokens = 16;
  req.prompt = "const char* s = \"<|fim_middle|><|endoftext|>\";";
  req.suffix = "// <|fim_prefix|>";
  req.fim_required = true;
  req.extra_files.push_back({.filename = "a.h", .text = "/* <|file_sep|><|fim_suffix|> */"});

  auto ok = api::PrepareLiteralPrompt(req, qwen_tok, 1024, 1 << 20);
  ASSERT_TRUE(ok.has_value()) << ok.error().message;
  // Exactly one structural occurrence of each FIM token, and zero <|endoftext|>.
  EXPECT_EQ(std::ranges::count(ok->tokens, sep_id), 1);
  EXPECT_EQ(std::ranges::count(ok->tokens, prefix_id), 1);
  EXPECT_EQ(std::ranges::count(ok->tokens, suffix_id), 1);
  EXPECT_EQ(std::ranges::count(ok->tokens, middle_id), 1);
  EXPECT_EQ(std::ranges::count(ok->tokens, eot_id), 0);
}

TEST(GeminiUnitTest, PathParsingQueryValidationAndFunctionCallSanitization) {
  // Colon-containing and URL-encoded model IDs.
  auto colon = api::MatchGeminiPath("/v1beta/models/qwen2.5:32b:generateContent");
  ASSERT_TRUE(colon.has_value());
  EXPECT_EQ(colon->endpoint, api::GeminiEndpoint::kGenerateContent);
  EXPECT_EQ(colon->model, "qwen2.5:32b");

  auto encoded = api::MatchGeminiPath("/v1beta/models/Qwen%2FQwen2.5-Coder:streamGenerateContent");
  ASSERT_TRUE(encoded.has_value());
  EXPECT_EQ(encoded->endpoint, api::GeminiEndpoint::kStreamGenerateContent);
  EXPECT_EQ(encoded->model, "Qwen/Qwen2.5-Coder");

  auto get_encoded = api::MatchGeminiPath("/v1beta/models/qwen2.5%3A32b");
  ASSERT_TRUE(get_encoded.has_value());
  EXPECT_EQ(get_encoded->endpoint, api::GeminiEndpoint::kGetModel);
  EXPECT_EQ(get_encoded->model, "qwen2.5:32b");

  // Malformed escapes, NUL/control chars, and unknown actions must fail.
  EXPECT_FALSE(api::MatchGeminiPath("/v1beta/models/foo%ZZ:generateContent").has_value());
  EXPECT_FALSE(api::MatchGeminiPath("/v1beta/models/foo%2:generateContent").has_value());
  EXPECT_FALSE(api::MatchGeminiPath("/v1beta/models/foo%00bar:generateContent").has_value());
  EXPECT_FALSE(api::MatchGeminiPath("/v1beta/models/gemini-vlm:unknownAction").has_value());
  EXPECT_FALSE(api::MatchGeminiPath("/v1beta/models/:generateContent").has_value());

  // Bare ?alt or ?alt= must be refused; ?alt=sse and omitted alt are accepted.
  EXPECT_FALSE(api::ValidateGeminiStreamQuery("/v1beta/models/m:streamGenerateContent").has_value());
  EXPECT_FALSE(
      api::ValidateGeminiStreamQuery("/v1beta/models/m:streamGenerateContent?alt=sse").has_value());
  EXPECT_TRUE(
      api::ValidateGeminiStreamQuery("/v1beta/models/m:streamGenerateContent?alt").has_value());
  EXPECT_TRUE(
      api::ValidateGeminiStreamQuery("/v1beta/models/m:streamGenerateContent?alt=").has_value());

  // Multi-line or malformed functionCall args must compact to single-line valid JSON.
  const std::string multiline =
      api::GeminiStreamFunctionCallChunkJson("fn", "{\n  \"a\": 1\n}");
  EXPECT_EQ(multiline.find('\n'), std::string::npos);
  auto mdoc = json::Parse(multiline);
  ASSERT_TRUE(mdoc.has_value()) << multiline;

  const std::string broken = api::GeminiStreamFunctionCallChunkJson("fn", "{\"unterminated");
  auto bdoc = json::Parse(broken);
  ASSERT_TRUE(bdoc.has_value()) << broken;
}

// ---------------------------------------------------------------- Fake Backend + Loopback Server

class FakeGeminiFimBackend final : public api::Backend {
 public:
  std::vector<api::ModelInfo> Models() const override {
    return {
        api::ModelInfo{.name = "qwen-coder",
                       .chat = true,
                       .context = 8192,
                       .display_name = "Qwen Coder",
                       .description = "FIM-capable code model",
                       .vision = false,
                       .tools = true,
                       .fim = true},
        api::ModelInfo{.name = "gemini-vlm",
                       .chat = true,
                       .context = 16384,
                       .display_name = "Gemini VLM",
                       .description = "Vision + tools chat model",
                       .vision = true,
                       .tools = true,
                       .fim = false},
        api::ModelInfo{.name = "flux-img",
                       .chat = false,
                       .context = 0,
                       .display_name = "Flux Image",
                       .description = "Image generation model",
                       .image = true},
    };
  }

  std::expected<api::Completion, api::Error> Complete(const api::ChatRequest& request,
                                                      api::Exchange& exchange) override {
    {
      const std::scoped_lock lock(mu_);
      last_chat_ = request;
    }
    if (!exchange.Admit({.prompt_tokens = 12,
                         .max_tokens = request.max_tokens.value_or(64),
                         .swap_bytes = 0,
                         .floors = {}})) {
      return api::Completion{};
    }
    if (request.tools && request.tools->request.size() > 0 &&
        request.messages.back().role != api::Role::kTool) {
      chat::ToolUsePart call{
          .id = "call_1", .name = "get_weather", .input_json = R"({"city":"Paris"})"};
      (void)exchange.ToolCall(call);
      return api::Completion{.completion_tokens = 6, .stopped = true};
    }
    if (request.messages.size() == 1 && request.messages[0].content.parts() == nullptr &&
        request.messages[0].content.text() == std::optional<std::string>("Think and answer")) {
      (void)exchange.Reasoning("draft");
      (void)exchange.Content("answer");
      return api::Completion{.completion_tokens = 4, .cached_tokens = 0, .stopped = true};
    }
    (void)exchange.Content("Hello ");
    (void)exchange.Content("world!");
    return api::Completion{.completion_tokens = 4, .cached_tokens = 2, .stopped = true};
  }

  std::expected<api::Completion, api::Error> Complete(const api::CompletionRequest& request,
                                                      api::Exchange& exchange) override {
    {
      const std::scoped_lock lock(mu_);
      last_literal_ = request;
    }
    if (!exchange.Admit({.prompt_tokens = 10,
                         .max_tokens = request.options.max_tokens.value_or(16),
                         .swap_bytes = 0,
                         .floors = {}})) {
      return api::Completion{};
    }
    (void)exchange.Content("42");
    return api::Completion{.completion_tokens = 1, .stopped = true};
  }

  std::expected<std::uint32_t, api::Error> CountTokens(const api::ChatRequest& request) override {
    std::uint32_t total = 5;
    for (const auto& m : request.messages) {
      total += static_cast<std::uint32_t>(m.content.PayloadBytes());
    }
    return total;
  }

  std::expected<api::ImageGenerationResult, api::Error> GenerateImages(
      const api::ImageGenerationRequest& request, api::Exchange& exchange) override {
    {
      const std::scoped_lock lock(mu_);
      last_image_prompt_ = request.prompt;
    }
    if (!exchange.Admit({.prompt_tokens = 8,
                         .max_tokens = 16,
                         .swap_bytes = 0,
                         .floors = {}})) {
      return std::unexpected(api::Error{.status = 499,
                                        .type = "cancelled",
                                        .message = "cancelled at admission",
                                        .param = {},
                                        .code = "cancelled"});
    }
    if (request.prompt == "FAIL_AFTER_ADMIT") {
      return std::unexpected(api::Error{.status = 500,
                                        .type = "server_error",
                                        .message = "synthetic post-admission image failure",
                                        .param = {},
                                        .code = "internal"});
    }
    api::ImageGenerationResult res;
    res.created = 1700000000;
    res.width = 64;
    res.height = 64;
    res.b64_images.emplace_back(kTinyPngB64);
    return res;
  }

  std::optional<api::ChatRequest> last_chat() const {
    const std::scoped_lock lock(mu_);
    return last_chat_;
  }
  std::optional<api::CompletionRequest> last_literal() const {
    const std::scoped_lock lock(mu_);
    return last_literal_;
  }
  std::string last_image_prompt() const {
    const std::scoped_lock lock(mu_);
    return last_image_prompt_;
  }

 private:
  mutable std::mutex mu_;
  std::optional<api::ChatRequest> last_chat_;
  std::optional<api::CompletionRequest> last_literal_;
  std::string last_image_prompt_;
};

struct HttpResponse {
  int status = 0;
  std::string raw;
  std::string headers;
  std::string body;
  bool chunked = false;
  bool valid_chunked = true;
};

HttpResponse SendHttp(std::uint16_t port, std::string_view method, std::string_view target,
                      std::string_view body = {}, std::string_view extra_headers = {}) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  EXPECT_GE(fd, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  EXPECT_EQ(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), 0);

  std::string req = std::format("{} {} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n",
                                method, target, port);
  if (!extra_headers.empty()) {
    req += extra_headers;
  }
  if (!body.empty() || method == "POST") {
    req += "Content-Type: application/json\r\n";
    req += std::format("Content-Length: {}\r\n", body.size());
  }
  req += "\r\n";
  req += body;
  EXPECT_TRUE(http::WriteAll(fd, req));

  std::string raw;
  std::array<char, 4096> buf{};
  for (;;) {
    const ssize_t n = ::recv(fd, buf.data(), buf.size(), 0);
    if (n <= 0) break;
    raw.append(buf.data(), static_cast<std::size_t>(n));
  }
  ::close(fd);

  HttpResponse resp;
  resp.raw = raw;
  const auto sep = raw.find("\r\n\r\n");
  if (sep == std::string::npos) return resp;
  resp.headers = raw.substr(0, sep);
  const auto sp1 = resp.headers.find(' ');
  if (sp1 != std::string::npos && sp1 + 4 <= resp.headers.size()) {
    resp.status = std::stoi(resp.headers.substr(sp1 + 1, 3));
  }
  std::string raw_body = raw.substr(sep + 4);
  if (resp.headers.contains("Transfer-Encoding: chunked")) {
    resp.chunked = true;
    resp.valid_chunked = false;
    // Strict HTTP/1.1 chunked decoder: rejects injected status lines or bad framing.
    std::size_t pos = 0;
    while (pos < raw_body.size()) {
      const auto crlf = raw_body.find("\r\n", pos);
      if (crlf == std::string::npos || crlf == pos) break;
      const std::string_view size_str(raw_body.data() + pos, crlf - pos);
      bool all_hex = true;
      std::size_t len = 0;
      for (const char ch : size_str) {
        std::size_t digit = 0;
        if (ch >= '0' && ch <= '9') {
          digit = static_cast<std::size_t>(ch - '0');
        } else if (ch >= 'a' && ch <= 'f') {
          digit = static_cast<std::size_t>(ch - 'a' + 10);
        } else if (ch >= 'A' && ch <= 'F') {
          digit = static_cast<std::size_t>(ch - 'A' + 10);
        } else {
          all_hex = false;
          break;
        }
        len = (len << 4U) | digit;
      }
      if (!all_hex) break;
      pos = crlf + 2;
      if (len == 0) {
        if (pos + 2 == raw_body.size() && raw_body.compare(pos, 2, "\r\n") == 0) {
          resp.valid_chunked = true;
        }
        break;
      }
      if (pos + len + 2 > raw_body.size() || raw_body.compare(pos + len, 2, "\r\n") != 0) {
        break;
      }
      resp.body.append(raw_body, pos, len);
      pos += len + 2;
    }
  } else {
    resp.body = std::move(raw_body);
  }
  return resp;
}

class GeminiFimServerFixture : public ::testing::Test {
 protected:
  void SetUp() override {
    wake_fd_ = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    ASSERT_GE(wake_fd_, 0);
    api::ServerOptions opts;
    opts.bind.push_back(llmp::config::ClientEndpoint{.address = "127.0.0.1", .port = 0});
    opts.hosts.AddAddress(false, {127, 0, 0, 1});
    opts.hosts.AddName("localhost");
    server_ = std::make_unique<api::Server>(backend_, std::move(opts));
    auto ports = server_->Listen();
    ASSERT_TRUE(ports.has_value()) << ports.error();
    port_ = (*ports)[0];
    thread_ = std::thread([this] {
      (void)server_->Run(wake_fd_, [this] {
        std::uint64_t val = 0;
        (void)::read(wake_fd_, &val, sizeof(val));
        return true;
      });
    });
  }

  void TearDown() override {
    if (wake_fd_ >= 0) {
      const std::uint64_t one = 1;
      (void)::write(wake_fd_, &one, sizeof(one));
    }
    if (thread_.joinable()) thread_.join();
    server_.reset();
    if (wake_fd_ >= 0) ::close(wake_fd_);
  }

  FakeGeminiFimBackend backend_;
  std::unique_ptr<api::Server> server_;
  std::uint16_t port_ = 0;
  int wake_fd_ = -1;
  std::thread thread_;
};

// ---------------------------------------------------------------- Gemini v1beta HTTP Tests

TEST_F(GeminiFimServerFixture, ListAndGetModels) {
  auto list = SendHttp(port_, "GET", "/v1beta/models");
  ASSERT_EQ(list.status, 200);
  auto doc = json::Parse(list.body);
  ASSERT_TRUE(doc.has_value());
  const auto models = doc->root().find("models");
  ASSERT_TRUE(models && models->is_array());
  ASSERT_EQ(models->size(), 3U);
  EXPECT_EQ(models->at(0).find("name")->string(), "models/qwen-coder");
  EXPECT_EQ(models->at(0).find("displayName")->string(), "Qwen Coder");
  EXPECT_EQ(models->at(0).find("inputTokenLimit")->int64(), 8192);
  EXPECT_EQ(models->at(0).find("outputTokenLimit")->int64(), 8192);

  auto one = SendHttp(port_, "GET", "/v1beta/models/gemini-vlm");
  ASSERT_EQ(one.status, 200);
  auto one_doc = json::Parse(one.body);
  ASSERT_TRUE(one_doc.has_value());
  EXPECT_EQ(one_doc->root().find("name")->string(), "models/gemini-vlm");

  auto missing = SendHttp(port_, "GET", "/v1beta/models/no-such-model");
  ASSERT_EQ(missing.status, 404);
  auto err_doc = json::Parse(missing.body);
  ASSERT_TRUE(err_doc.has_value());
  const auto err = err_doc->root().find("error");
  ASSERT_TRUE(err && err->is_object());
  EXPECT_EQ(err->find("code")->int64(), 404);
  EXPECT_EQ(err->find("status")->string(), "NOT_FOUND");
}

TEST_F(GeminiFimServerFixture, GenerateContentTextSystemConfigAndAuthHeader) {
  const std::string body = R"({
    "systemInstruction": {"parts": [{"text": "You are helpful."}]},
    "contents": [{"role": "user", "parts": [{"text": "Say hi"}]}],
    "generationConfig": {
      "temperature": 0.25,
      "topP": 0.9,
      "topK": 40,
      "maxOutputTokens": 64,
      "stopSequences": ["STOP"],
      "candidateCount": 1,
      "responseMimeType": "text/plain"
    }
  })";
  auto resp = SendHttp(port_, "POST", "/v1beta/models/gemini-vlm:generateContent", body,
                       "x-goog-api-key: secret-gemini-key\r\n");
  ASSERT_EQ(resp.status, 200) << resp.body;
  auto doc = json::Parse(resp.body);
  ASSERT_TRUE(doc.has_value()) << resp.body;
  const auto cands = doc->root().find("candidates");
  ASSERT_TRUE(cands && cands->is_array() && cands->size() == 1);
  const auto parts = cands->at(0).find("content")->find("parts");
  ASSERT_TRUE(parts && parts->is_array() && parts->size() == 1);
  EXPECT_EQ(parts->at(0).find("text")->string(), "Hello world!");
  EXPECT_EQ(cands->at(0).find("finishReason")->string(), "STOP");
  const auto usage = doc->root().find("usageMetadata");
  ASSERT_TRUE(usage && usage->is_object());
  EXPECT_EQ(usage->find("promptTokenCount")->int64(), 12);
  EXPECT_EQ(usage->find("candidatesTokenCount")->int64(), 4);
  EXPECT_EQ(usage->find("totalTokenCount")->int64(), 16);
  EXPECT_EQ(usage->find("cachedContentTokenCount")->int64(), 2);

  auto captured = backend_.last_chat();
  ASSERT_TRUE(captured.has_value());
  EXPECT_EQ(captured->messages.size(), 2U);
  EXPECT_EQ(captured->messages[0].role, api::Role::kSystem);
  EXPECT_NEAR(captured->temperature, 0.25, 1e-6);
  EXPECT_EQ(captured->top_k, 40U);
  EXPECT_EQ(captured->max_tokens, 64U);
  EXPECT_FALSE(captured->principal_scope.empty());
}

TEST_F(GeminiFimServerFixture, GenerateContentFunctionCallAndResponse) {
  const std::string body = R"({
    "contents": [{"role": "user", "parts": [{"text": "Weather in Paris?"}]}],
    "tools": [{
      "functionDeclarations": [{
        "name": "get_weather",
        "description": "Get city weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
      }]
    }],
    "toolConfig": {"functionCallingConfig": {"mode": "AUTO"}}
  })";
  auto resp = SendHttp(port_, "POST", "/v1beta/models/gemini-vlm:generateContent", body);
  ASSERT_EQ(resp.status, 200) << resp.body;
  auto doc = json::Parse(resp.body);
  ASSERT_TRUE(doc.has_value());
  const auto part = doc->root().find("candidates")->at(0).find("content")->find("parts")->at(0);
  const auto fc = part.find("functionCall");
  ASSERT_TRUE(fc && fc->is_object());
  EXPECT_EQ(fc->find("name")->string(), "get_weather");
  EXPECT_EQ(fc->find("args")->find("city")->string(), "Paris");

  // Multi-turn replay with functionCall + functionResponse.
  const std::string turn2 = R"({
    "contents": [
      {"role": "user", "parts": [{"text": "Weather in Paris?"}]},
      {"role": "model", "parts": [{"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}}]},
      {"role": "user", "parts": [{"functionResponse": {"name": "get_weather", "response": {"temp": 20}}}]}
    ],
    "tools": [{
      "functionDeclarations": [{
        "name": "get_weather",
        "description": "Get city weather",
        "parameters": {"type": "object"}
      }]
    }]
  })";
  auto resp2 = SendHttp(port_, "POST", "/v1beta/models/gemini-vlm:generateContent", turn2);
  ASSERT_EQ(resp2.status, 200) << resp2.body;
  auto doc2 = json::Parse(resp2.body);
  ASSERT_TRUE(doc2.has_value());
  EXPECT_EQ(doc2->root()
                .find("candidates")
                ->at(0)
                .find("content")
                ->find("parts")
                ->at(0)
                .find("text")
                ->string(),
            "Hello world!");
}

TEST_F(GeminiFimServerFixture, StreamGenerateContentSseAndToolCall) {
  const std::string body = R"({
    "contents": [{"role": "user", "parts": [{"text": "Stream please"}]}]
  })";
  auto resp =
      SendHttp(port_, "POST", "/v1beta/models/gemini-vlm:streamGenerateContent?alt=sse", body);
  ASSERT_EQ(resp.status, 200) << resp.body;
  EXPECT_THAT(resp.headers, HasSubstr("text/event-stream"));
  EXPECT_THAT(resp.body, HasSubstr(R"("text":"Hello ")"));
  EXPECT_THAT(resp.body, HasSubstr(R"("text":"world!")"));
  EXPECT_THAT(resp.body, HasSubstr(R"("finishReason":"STOP")"));
  EXPECT_THAT(resp.body, HasSubstr(R"("usageMetadata")"));
  EXPECT_EQ(resp.body.find("[DONE]"), std::string::npos);

  // Streaming tool call on :streamGenerateContent?alt=sse.
  const std::string tool_body = R"({
    "contents": [{"role": "user", "parts": [{"text": "Weather in Paris?"}]}],
    "tools": [{"functionDeclarations": [{"name": "get_weather", "parameters": {"type": "object"}}]}]
  })";
  auto tool_stream = SendHttp(port_, "POST",
                              "/v1beta/models/gemini-vlm:streamGenerateContent?alt=sse", tool_body);
  ASSERT_EQ(tool_stream.status, 200) << tool_stream.body;
  EXPECT_THAT(tool_stream.body, HasSubstr(R"("functionCall":{"name":"get_weather")"));
  EXPECT_THAT(tool_stream.body, HasSubstr(R"("city":"Paris")"));
  EXPECT_THAT(tool_stream.body, HasSubstr(R"("finishReason":"STOP")"));

  // Invalid ?alt=json must be refused with 400 Gemini error shape.
  auto bad_alt =
      SendHttp(port_, "POST", "/v1beta/models/gemini-vlm:streamGenerateContent?alt=json", body);
  ASSERT_EQ(bad_alt.status, 400);
  auto err_doc = json::Parse(bad_alt.body);
  ASSERT_TRUE(err_doc.has_value());
  EXPECT_EQ(err_doc->root().find("error")->find("status")->string(), "INVALID_ARGUMENT");
}

TEST_F(GeminiFimServerFixture, CountTokens) {
  const std::string body = R"({
    "contents": [{"role": "user", "parts": [{"text": "1234567890"}]}]
  })";
  auto resp = SendHttp(port_, "POST", "/v1beta/models/gemini-vlm:countTokens", body);
  ASSERT_EQ(resp.status, 200) << resp.body;
  auto doc = json::Parse(resp.body);
  ASSERT_TRUE(doc.has_value());
  EXPECT_EQ(doc->root().find("totalTokens")->int64(), 15);

  // Nested generateContentRequest wrapper.
  const std::string wrapped = R"({
    "generateContentRequest": {
      "contents": [{"role": "user", "parts": [{"text": "abc"}]}]
    }
  })";
  auto resp2 = SendHttp(port_, "POST", "/v1beta/models/gemini-vlm:countTokens", wrapped);
  ASSERT_EQ(resp2.status, 200) << resp2.body;
  auto doc2 = json::Parse(resp2.body);
  ASSERT_TRUE(doc2.has_value());
  EXPECT_EQ(doc2->root().find("totalTokens")->int64(), 8);
}

TEST_F(GeminiFimServerFixture, ImageInlineDataInAndOut) {
  // Image inlineData IN to vision model succeeds.
  const std::string vision_body = std::format(
      R"({{"contents":[{{"role":"user","parts":[{{"text":"Describe"}},{{"inlineData":{{"mimeType":"image/png","data":"{}"}}}}]}}]}})",
      kTinyPngB64);
  auto ok = SendHttp(port_, "POST", "/v1beta/models/gemini-vlm:generateContent", vision_body);
  ASSERT_EQ(ok.status, 200) << ok.body;

  // Uppercase IMAGE/PNG inlineData is normalized and accepted; data: URI is refused.
  const std::string upper_mime = std::format(
      R"({{"contents":[{{"role":"user","parts":[{{"inlineData":{{"mimeType":"IMAGE/PNG","data":"{}"}}}}]}}]}})",
      kTinyPngB64);
  auto upper_ok = SendHttp(port_, "POST", "/v1beta/models/gemini-vlm:generateContent", upper_mime);
  ASSERT_EQ(upper_ok.status, 200) << upper_ok.body;

  const std::string data_uri_body = std::format(
      R"({{"contents":[{{"role":"user","parts":[{{"inlineData":{{"mimeType":"image/png","data":"data:image/png;base64,{}"}}}}]}}]}})",
      kTinyPngB64);
  auto data_uri_bad =
      SendHttp(port_, "POST", "/v1beta/models/gemini-vlm:generateContent", data_uri_body);
  ASSERT_EQ(data_uri_bad.status, 400) << data_uri_bad.body;

  // Image inlineData IN to non-vision model is refused with 400 Gemini error.
  auto no_vis = SendHttp(port_, "POST", "/v1beta/models/qwen-coder:generateContent", vision_body);
  ASSERT_EQ(no_vis.status, 400);
  auto err_doc = json::Parse(no_vis.body);
  ASSERT_TRUE(err_doc.has_value());
  EXPECT_EQ(err_doc->root().find("error")->find("status")->string(), "INVALID_ARGUMENT");

  // Image inlineData OUT from image generation model (non-streaming).
  const std::string img_body = R"({
    "contents": [{"role": "user", "parts": [{"text": "A red apple"}]}]
  })";
  auto img_resp = SendHttp(port_, "POST", "/v1beta/models/flux-img:generateContent", img_body);
  ASSERT_EQ(img_resp.status, 200) << img_resp.body;
  auto img_doc = json::Parse(img_resp.body);
  ASSERT_TRUE(img_doc.has_value());
  const auto part =
      img_doc->root().find("candidates")->at(0).find("content")->find("parts")->at(0);
  const auto inline_out = part.find("inlineData");
  ASSERT_TRUE(inline_out && inline_out->is_object());
  EXPECT_EQ(inline_out->find("mimeType")->string(), "image/png");
  EXPECT_EQ(inline_out->find("data")->string(), kTinyPngB64);
  EXPECT_EQ(backend_.last_image_prompt(), "A red apple");

  // Image inlineData OUT streaming (backend calls Admit just like production).
  auto img_stream =
      SendHttp(port_, "POST", "/v1beta/models/flux-img:streamGenerateContent?alt=sse", img_body);
  ASSERT_EQ(img_stream.status, 200) << img_stream.raw;
  EXPECT_TRUE(img_stream.chunked);
  ASSERT_TRUE(img_stream.valid_chunked) << img_stream.raw;
  EXPECT_EQ(img_stream.raw.find("HTTP/1.1 ", 1), std::string::npos)
      << "duplicate HTTP status line in streamed image response:\n"
      << img_stream.raw;
  EXPECT_THAT(img_stream.headers, HasSubstr("text/event-stream"));
  ASSERT_TRUE(img_stream.body.starts_with("data: ")) << img_stream.body;
  const auto img_end = img_stream.body.find("\n\n");
  ASSERT_NE(img_end, std::string::npos) << img_stream.body;
  auto stream_img_doc = json::Parse(std::string_view(img_stream.body).substr(6, img_end - 6));
  ASSERT_TRUE(stream_img_doc.has_value()) << img_stream.body;
  const auto stream_inline = stream_img_doc->root()
                                 .find("candidates")
                                 ->at(0)
                                 .find("content")
                                 ->find("parts")
                                 ->at(0)
                                 .find("inlineData");
  ASSERT_TRUE(stream_inline && stream_inline->is_object());
  EXPECT_EQ(stream_inline->find("mimeType")->string(), "image/png");
  EXPECT_EQ(stream_inline->find("data")->string(), kTinyPngB64);

  // Post-admission error on streaming image generation must emit an SSE error event,
  // not a second HTTP status line.
  const std::string fail_img_body = R"({
    "contents": [{"role": "user", "parts": [{"text": "FAIL_AFTER_ADMIT"}]}]
  })";
  auto fail_stream = SendHttp(port_, "POST",
                              "/v1beta/models/flux-img:streamGenerateContent?alt=sse",
                              fail_img_body);
  ASSERT_EQ(fail_stream.status, 200) << fail_stream.raw;
  EXPECT_TRUE(fail_stream.chunked);
  ASSERT_TRUE(fail_stream.valid_chunked) << fail_stream.raw;
  EXPECT_EQ(fail_stream.raw.find("HTTP/1.1 ", 1), std::string::npos)
      << "duplicate HTTP status line on post-admission image error:\n"
      << fail_stream.raw;
  ASSERT_TRUE(fail_stream.body.starts_with("data: ")) << fail_stream.body;
  const auto err_end = fail_stream.body.find("\n\n");
  ASSERT_NE(err_end, std::string::npos) << fail_stream.body;
  auto fail_doc = json::Parse(std::string_view(fail_stream.body).substr(6, err_end - 6));
  ASSERT_TRUE(fail_doc.has_value()) << fail_stream.body;
  const auto fail_err = fail_doc->root().find("error");
  ASSERT_TRUE(fail_err && fail_err->is_object());
  EXPECT_EQ(fail_err->find("code")->int64(), 500);
  EXPECT_EQ(fail_err->find("status")->string(), "INTERNAL");
}

TEST_F(GeminiFimServerFixture, ThoughtPartsRoundTripSeparatelyFromContent) {
  // Turn 1: backend emits reasoning "draft" + answer "answer".
  const std::string turn1 = R"({
    "contents": [{"role": "user", "parts": [{"text": "Think and answer"}]}]
  })";
  auto resp1 = SendHttp(port_, "POST", "/v1beta/models/gemini-vlm:generateContent", turn1);
  ASSERT_EQ(resp1.status, 200) << resp1.body;
  auto doc1 = json::Parse(resp1.body);
  ASSERT_TRUE(doc1.has_value()) << resp1.body;
  const auto content1 = doc1->root().find("candidates")->at(0).find("content");
  ASSERT_TRUE(content1 && content1->is_object());
  const auto parts1 = content1->find("parts");
  ASSERT_TRUE(parts1 && parts1->is_array() && parts1->size() == 2U) << resp1.body;
  EXPECT_TRUE(parts1->at(0).find("thought") && parts1->at(0).find("thought")->boolean());
  EXPECT_EQ(parts1->at(0).find("text")->string(), "draft");
  EXPECT_FALSE(parts1->at(1).find("thought").has_value());
  EXPECT_EQ(parts1->at(1).find("text")->string(), "answer");

  // Turn 2: feed the returned candidate's content directly back into the next request.
  std::string model_content_json;
  json::AppendValue(*content1, model_content_json);
  const std::string turn2 = std::format(
      R"({{"contents":[{{"role":"user","parts":[{{"text":"Think and answer"}}]}},{},{{"role":"user","parts":[{{"text":"Follow up"}}]}}]}})",
      model_content_json);
  auto resp2 = SendHttp(port_, "POST", "/v1beta/models/gemini-vlm:generateContent", turn2);
  ASSERT_EQ(resp2.status, 200) << resp2.body;

  auto captured = backend_.last_chat();
  ASSERT_TRUE(captured.has_value());
  ASSERT_EQ(captured->messages.size(), 3U);
  EXPECT_EQ(captured->messages[1].role, api::Role::kAssistant);
  ASSERT_TRUE(captured->messages[1].reasoning.has_value());
  EXPECT_EQ(*captured->messages[1].reasoning, "draft");
  EXPECT_EQ(captured->messages[1].content.parts(), nullptr);
  ASSERT_TRUE(captured->messages[1].content.text().has_value());
  EXPECT_EQ(*captured->messages[1].content.text(), "answer");

  // User turn and systemInstruction with thought: true or non-boolean thought must be refused (400).
  for (const std::string_view bad : {
           R"({"contents":[{"role":"user","parts":[{"thought":true,"text":"nope"}]}]})",
           R"({"systemInstruction":{"parts":[{"thought":true,"text":"nope"}]},"contents":[{"role":"user","parts":[{"text":"hi"}]}]})",
           R"({"systemInstruction":{"parts":[{"thought":"yes","text":"nope"}]},"contents":[{"role":"user","parts":[{"text":"hi"}]}]})",
           R"({"contents":[{"role":"model","parts":[{"thought":"yes","text":"nope"}]},{"role":"user","parts":[{"text":"hi"}]}]})",
       }) {
    auto r = SendHttp(port_, "POST", "/v1beta/models/gemini-vlm:generateContent", bad);
    EXPECT_EQ(r.status, 400) << bad;
  }
}

TEST_F(GeminiFimServerFixture, RefusesInvalidInputsWithGeminiErrorShape) {
  for (const std::string_view bad_body : {
           R"({"contents":[]})",
           R"({"contents":[{"role":"user","parts":[{"text":"hi"}]}],"generationConfig":{"candidateCount":2}})",
           R"({"contents":[{"role":"user","parts":[{"text":"hi"}]}],"generationConfig":{"responseMimeType":"application/json"}})",
           R"({"contents":[{"role":"user","parts":[{"text":"hi"}]}],"tools":[{"googleSearch":{}}]})",
           R"({"contents":[{"role":"user","parts":[{"text":"hi"}]}],"cachedContent":"cachedContents/1"})",
           R"({"contents":[{"role":"model","parts":[{"functionResponse":{"name":"f","response":{"ok":true}}}]}]})",
           R"({"contents":[{"role":"user","parts":[{"text":"hi"}]}],"tools":[{"functionDeclarations":[{"name":"f"}]}],"toolConfig":{"functionCallingConfig":{"mode":"ANY","allowedFunctionNames":["missing_a","missing_b"]}}})",
           R"({"contents":[{"role":"user","parts":[{"inlineData":{"mimeType":"application/pdf","data":"JVBERi0xLjQ="}}]}]})",
       }) {
    auto r = SendHttp(port_, "POST", "/v1beta/models/gemini-vlm:generateContent", bad_body);
    EXPECT_EQ(r.status, 400) << bad_body;
    auto doc = json::Parse(r.body);
    ASSERT_TRUE(doc.has_value()) << r.body;
    const auto err = doc->root().find("error");
    ASSERT_TRUE(err && err->is_object()) << r.body;
    EXPECT_EQ(err->find("code")->int64(), 400);
    EXPECT_EQ(err->find("status")->string(), "INVALID_ARGUMENT");
  }
}

// ---------------------------------------------------------------- FIM HTTP Tests

TEST_F(GeminiFimServerFixture, CompletionsWithSuffixStreamingAndNonStreaming) {
  // Non-streaming FIM on FIM-capable model.
  const std::string body = R"({
    "model": "qwen-coder",
    "prompt": "int answer = ",
    "suffix": ";\n",
    "max_tokens": 16
  })";
  auto resp = SendHttp(port_, "POST", "/v1/completions", body);
  ASSERT_EQ(resp.status, 200) << resp.body;
  auto doc = json::Parse(resp.body);
  ASSERT_TRUE(doc.has_value());
  EXPECT_EQ(doc->root().find("object")->string(), "text_completion");
  EXPECT_EQ(doc->root().find("choices")->at(0).find("text")->string(), "42");
  auto lit = backend_.last_literal();
  ASSERT_TRUE(lit.has_value());
  EXPECT_TRUE(lit->fim_required);
  EXPECT_EQ(lit->suffix, ";\n");

  // Streaming FIM on /v1/completions.
  const std::string stream_body = R"({
    "model": "qwen-coder",
    "prompt": "int answer = ",
    "suffix": ";\n",
    "stream": true
  })";
  auto sresp = SendHttp(port_, "POST", "/v1/completions", stream_body);
  ASSERT_EQ(sresp.status, 200) << sresp.body;
  EXPECT_THAT(sresp.headers, HasSubstr("text/event-stream"));
  EXPECT_THAT(sresp.body, HasSubstr(R"("object":"text_completion")"));
  EXPECT_THAT(sresp.body, HasSubstr(R"("text":"42")"));
  EXPECT_THAT(sresp.body, HasSubstr("data: [DONE]"));

  // Non-FIM model refuses cleanly with 400 unsupported_fim.
  const std::string non_fim = R"({
    "model": "gemini-vlm",
    "prompt": "int answer = ",
    "suffix": ";\n"
  })";
  auto ref = SendHttp(port_, "POST", "/v1/completions", non_fim);
  ASSERT_EQ(ref.status, 400);
  auto err_doc = json::Parse(ref.body);
  ASSERT_TRUE(err_doc.has_value());
  EXPECT_EQ(err_doc->root().find("error")->find("code")->string(), "unsupported_fim");
}

TEST_F(GeminiFimServerFixture, MistralFimCompletionsRoute) {
  const std::string body = R"({
    "model": "qwen-coder",
    "prompt": "def add(a, b):\n    return ",
    "suffix": "\n",
    "max_tokens": 32,
    "min_tokens": 1,
    "temperature": 0.0
  })";
  auto resp = SendHttp(port_, "POST", "/v1/fim/completions", body);
  ASSERT_EQ(resp.status, 200) << resp.body;
  auto doc = json::Parse(resp.body);
  ASSERT_TRUE(doc.has_value());
  EXPECT_EQ(doc->root().find("object")->string(), "chat.completion");
  EXPECT_EQ(doc->root().find("choices")->at(0).find("message")->find("content")->string(), "42");

  const std::string stream_body = R"({
    "model": "qwen-coder",
    "prompt": "def add(a, b):\n    return ",
    "suffix": "\n",
    "stream": true
  })";
  auto sresp = SendHttp(port_, "POST", "/v1/fim/completions", stream_body);
  ASSERT_EQ(sresp.status, 200) << sresp.body;
  EXPECT_THAT(sresp.headers, HasSubstr("text/event-stream"));
  EXPECT_THAT(sresp.body, HasSubstr(R"("chat.completion.chunk")"));
  EXPECT_THAT(sresp.body, HasSubstr(R"("content":"42")"));
  EXPECT_THAT(sresp.body, HasSubstr("data: [DONE]"));

  // Non-FIM model refusal.
  auto ref = SendHttp(port_, "POST", "/v1/fim/completions",
                      R"({"model":"gemini-vlm","prompt":"a","suffix":"b"})");
  ASSERT_EQ(ref.status, 400);
  auto err_doc = json::Parse(ref.body);
  ASSERT_TRUE(err_doc.has_value());
  EXPECT_EQ(err_doc->root().find("error")->find("code")->string(), "unsupported_fim");
}

TEST_F(GeminiFimServerFixture, LlamaCppInfillRoute) {
  const std::string body = R"({
    "input_prefix": "int x = ",
    "input_suffix": ";\n",
    "input_extra": [{"filename": "defs.h", "text": "constexpr int kVal = 42;"}],
    "n_predict": 32,
    "temperature": 0.0
  })";
  // Omitted model falls back to default FIM-capable model (`qwen-coder`).
  auto resp = SendHttp(port_, "POST", "/infill", body);
  ASSERT_EQ(resp.status, 200) << resp.body;
  auto doc = json::Parse(resp.body);
  ASSERT_TRUE(doc.has_value()) << resp.body;
  EXPECT_EQ(doc->root().find("content")->string(), "42");
  EXPECT_TRUE(doc->root().find("stop")->boolean());
  EXPECT_EQ(doc->root().find("tokens_predicted")->int64(), 1);
  EXPECT_EQ(doc->root().find("tokens_evaluated")->int64(), 10);
  auto lit = backend_.last_literal();
  ASSERT_TRUE(lit.has_value());
  ASSERT_EQ(lit->extra_files.size(), 1U);
  EXPECT_EQ(lit->extra_files[0].filename, "defs.h");

  // Streaming /infill SSE.
  const std::string stream_body = R"({
    "model": "qwen-coder",
    "input_prefix": "int x = ",
    "input_suffix": ";\n",
    "stream": true
  })";
  auto sresp = SendHttp(port_, "POST", "/infill", stream_body);
  ASSERT_EQ(sresp.status, 200) << sresp.body;
  EXPECT_THAT(sresp.headers, HasSubstr("text/event-stream"));
  EXPECT_THAT(sresp.body, HasSubstr(R"("content":"42","stop":false)"));
  EXPECT_THAT(sresp.body, HasSubstr(R"("content":"","stop":true)"));

  // Explicit non-FIM model refusal.
  auto ref = SendHttp(port_, "POST", "/infill",
                      R"({"model":"gemini-vlm","input_prefix":"a","input_suffix":"b"})");
  ASSERT_EQ(ref.status, 400);
  auto err_doc = json::Parse(ref.body);
  ASSERT_TRUE(err_doc.has_value());
  EXPECT_EQ(err_doc->root().find("error")->find("code")->string(), "unsupported_fim");
}

// D-148: `llmp-retain` is screened on Gemini routes like every chat-shaped
// route, and FIM's literal request carries it to the backend.
TEST_F(GeminiFimServerFixture, RetainHeaderOnGeminiAndFim) {
  const std::string gem = R"({"contents": [{"role": "user", "parts": [{"text": "Say hi"}]}]})";
  for (const std::string_view bad :
       {"llmp-retain: forever\r\n", "llmp-retain: final\r\nllmp-retain: final\r\n"}) {
    auto refused = SendHttp(port_, "POST", "/v1beta/models/gemini-vlm:generateContent", gem, bad);
    EXPECT_EQ(refused.status, 400) << bad << refused.body;
    // Gemini's error shape (INVALID_ARGUMENT) names the header.
    EXPECT_NE(refused.body.find("llmp-retain"), std::string::npos) << refused.body;
  }
  auto none = SendHttp(port_, "POST", "/v1beta/models/gemini-vlm:generateContent", gem,
                       "llmp-retain: none\r\n");
  ASSERT_EQ(none.status, 200) << none.body;
  ASSERT_TRUE(backend_.last_chat().has_value());
  EXPECT_EQ(backend_.last_chat()->retain, llmp::runtime::RetainMode::kNoRetain);

  const std::string fim =
      R"({"model": "qwen-coder", "prompt": "def f():\n    return ", "suffix": "\n", "max_tokens": 4})";
  auto final_fim = SendHttp(port_, "POST", "/v1/fim/completions", fim, "llmp-retain: final\r\n");
  ASSERT_EQ(final_fim.status, 200) << final_fim.body;
  ASSERT_TRUE(backend_.last_literal().has_value());
  EXPECT_EQ(backend_.last_literal()->options.retain, llmp::runtime::RetainMode::kFinal);
}

}  // namespace
