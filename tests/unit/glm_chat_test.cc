// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// GLM-4.7-Flash's chat template, served through the interpreter, against
// Hugging Face transformers (tools/reference/glm_chat_golden.py's
// glm_chat_golden.json: every corpus conversation): the GGUF's own template
// text and tokenizer (the staged unsloth/GLM-4.7-Flash-GGUF), how
// ChatTemplate chooses for it (interpreted, GLM's pinned stops and tool
// calls), and each rendering's text. Label `models`.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "base/json.h"
#include "base/sha256.h"
#include "chat/chat.h"
#include "chat/jinja.h"
#include "chat/tool_calls.h"
#include "support/golden.h"
#include "tokenizer/gguf.h"
#include "tokenizer/tokenizer.h"
#include "tokenizer_fixtures.h"
#include "v1_frozen.h"

namespace {

namespace chat = llmp::chat;
namespace json = llmp::base::json;
namespace tok = llmp::tokenizer;
using llmp::test_support::ConversationFrom;
using llmp::test_support::Get;
using llmp::test_support::LoadJson;

constexpr std::string_view kTemplateSha =
    "d63ad536c3c81880043e22ec7fd08db42b4d8fb7c89c7138bc562bfa25281375";
// The generator's strftime_now (2026-10-02 12:34:56, a Friday).
const chat::jinja::CivilTime kNow{.year = 2026,
                                  .month = 10,
                                  .day = 2,
                                  .hour = 12,
                                  .minute = 34,
                                  .second = 56,
                                  .weekday = 5,
                                  .yearday = 274};

std::string Hex(std::string_view text) {
  return llmp::base::ToHex(llmp::base::Sha256().Update(text).Finish());
}

// The GGUF's header, which holds its tokenizer and template (the first
// 64 MiB; the tensors follow).
std::vector<std::byte> GgufPrefix(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  std::vector<std::byte> bytes(std::size_t{64} << 20U);
  in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  bytes.resize(static_cast<std::size_t>(in.gcount()));
  return bytes;
}

TEST(GlmChat, TemplateRendersAsTransformersDoesThroughTheInterpreter) {
  auto golden = llmp::test_support::golden::LoadJson("m35-glm-4-7-flash", "glm_chat_golden.json");
  ASSERT_TRUE(golden) << golden.error();
  // The published artifact's kept GGUF metadata prefix (GLM-4.7-Flash-Q8_0.kv.gguf).
  const auto id = llmp::test_support::V1IdNamed("glm-4.7-flash-q8_0");
  ASSERT_TRUE(id.has_value()) << "no v1 artifact named glm-4.7-flash-q8_0";
  LLMP_SKIP_UNLESS_PUBLISHED(*id);
  const auto gguf_path = std::filesystem::path(llmp::test_support::V1Store()) / *id / "meta" /
                         "GLM-4.7-Flash-Q8_0.kv.gguf";
  const std::vector<std::byte> prefix = GgufPrefix(gguf_path);
  ASSERT_FALSE(prefix.empty()) << "missing " << gguf_path;
  auto gguf = tok::ReadGgufTokenizer(prefix);
  ASSERT_TRUE(gguf.has_value()) << gguf.error().ToString();
  // The GGUF's template is the checkpoint's chat_template.jinja, byte for byte
  // (the chat-template corpus's zai-org/GLM-4.7-Flash@7dd20894 has this hash).
  ASSERT_EQ(Hex(gguf->chat_template), kTemplateSha);
  EXPECT_EQ(std::string(Get(golden->root(), "template_sha256").string()), kTemplateSha);
  auto tokenizer = tok::Tokenizer::Create(std::move(gguf->spec));
  ASSERT_TRUE(tokenizer.has_value()) << tokenizer.error().ToString();
  const chat::TokenFacts facts = chat::TokenFacts::From(*tokenizer);
  const json::Value root = golden->root();
  EXPECT_EQ(facts.bos, std::string(Get(root, "bos_token").string()));
  EXPECT_EQ(facts.eos, std::string(Get(root, "eos_token").string()));

  auto chosen = chat::ChatTemplate::ForText(gguf->chat_template, facts);
  ASSERT_TRUE(chosen.has_value()) << chosen.error();
  EXPECT_EQ(chosen->how(), chat::ChatTemplate::How::kInterpreted);
  const std::vector<std::string> stops = {"<|endoftext|>", "<|user|>", "<|observation|>"};
  EXPECT_EQ(chosen->stop(), stops);
  EXPECT_EQ(chosen->tool_calls(), &chat::GlmToolCalls());
  const auto stop_ids = chat::StopTokens(chosen->stop(), *tokenizer);
  ASSERT_TRUE(stop_ids.has_value()) << stop_ids.error().ToString();
  // The GGUF's eos, eot and eom token IDs.
  EXPECT_EQ(*stop_ids, (std::vector<tok::TokenId>{154820, 154827, 154829}));

  const json::Document convs = LoadJson("chat/corpus-conversations.json");
  std::map<std::string, json::Value, std::less<>> by_name;
  const json::Value conversations = Get(convs.root(), "conversations");
  for (std::size_t i = 0; i < conversations.size(); ++i) {
    by_name.emplace(std::string(Get(conversations.at(i), "name").string()), conversations.at(i));
  }
  const json::Value cases = Get(root, "cases");
  std::size_t texts = 0;
  std::size_t refusals = 0;
  for (std::size_t i = 0; i < cases.size(); ++i) {
    const json::Value c = cases.at(i);
    const std::string name(Get(c, "name").string());
    const auto conv = by_name.find(name);
    ASSERT_NE(conv, by_name.end()) << name;
    std::deque<json::Document> arguments;
    chat::Conversation conversation = ConversationFrom(conv->second, &arguments);
    const auto rendered = chosen->Render(conversation, kNow);
    if (const auto want = c.find("text")) {
      ASSERT_TRUE(rendered.has_value()) << name << ": " << rendered.error().ToString();
      EXPECT_EQ(rendered->text, want->string()) << name;
      ++texts;
    } else {
      EXPECT_FALSE(rendered.has_value())
          << name << " rendered; transformers: " << Get(c, "error").string();
      ++refusals;
    }
  }
  EXPECT_GE(texts, 15U);
  std::printf("glm: %zu renderings compared, %zu refused by both\n", texts, refusals);
}

// GLM's thinking through the tool-call interpreter's reasoning split (docs/tool-calls.md): the
// golden's generation prompts end in `<think>` (thinking on: the model writes the reasoning, then
// `</think>`, then the answer) or `</think>` (thinking off: the answer alone); every golden prompt
// that ends so is paired with such an output and must split into reasoning and answer exactly.
TEST(GlmChat, ThinkingSplitsIntoReasoningAndAnswerAsTheTemplateOpensIt) {
  auto golden = llmp::test_support::golden::LoadJson("m35-glm-4-7-flash", "glm_chat_golden.json");
  ASSERT_TRUE(golden) << golden.error();
  const json::Value cases = Get(golden->root(), "cases");
  std::size_t on = 0;
  std::size_t off = 0;
  for (std::size_t i = 0; i < cases.size(); ++i) {
    const auto text_value = cases.at(i).find("text");
    if (!text_value) continue;
    const std::string_view text = text_value->string();
    const bool thinking = text.ends_with("<|assistant|><think>");
    if (!thinking && !text.ends_with("<|assistant|></think>")) continue;
    const std::string generated =
        thinking ? "Let me work it out.</think>The answer is 391." : "The answer is 391.";
    auto request = chat::ToolRequest::Create({}, {chat::ToolChoiceKind::kNone, {}}, false, {});
    ASSERT_TRUE(request);
    chat::ToolInterpreter parser(chat::GlmToolCalls(), *request, {});
    parser.Reasoning(thinking);
    std::string reasoning;
    std::string content;
    bool in_reasoning = thinking;
    const chat::ToolInterpreter::Sink sink = [&](chat::ToolEvent event) {
      if (const auto* t = std::get_if<chat::TextPart>(&event))
        (in_reasoning ? reasoning : content) += t->text;
      else if (std::holds_alternative<chat::ToolReasoningBegin>(event))
        in_reasoning = true;
      else if (std::holds_alternative<chat::ToolReasoningEnd>(event))
        in_reasoning = false;
      return chat::ToolInterpreter::Flow(true);
    };
    ASSERT_TRUE(parser.Push(generated, sink));
    ASSERT_TRUE(parser.Finish(chat::ToolFinish::kStop, sink));
    EXPECT_EQ(reasoning, thinking ? "Let me work it out." : "")
        << Get(cases.at(i), "name").string();
    EXPECT_EQ(content, "The answer is 391.") << Get(cases.at(i), "name").string();
    (thinking ? on : off) += 1;
  }
  EXPECT_GE(on, 8U);
  EXPECT_GE(off, 1U);
}

}  // namespace
