// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// gpt-oss's harmony chat template, served through the interpreter, against
// Hugging Face transformers (tools/reference/gpt_oss_golden.py's
// gpt_oss_harmony_golden.json: every corpus conversation with
// reasoning_effort unset, low and high): the GGUF's own template text and
// tokenizer (the published gpt-oss-120b artifact's kept header), how ChatTemplate
// chooses for it (interpreted, harmony's pinned stops and tool calls), each
// rendering's text, and its IDs through the native tokenizer against
// tokenizers' on the archived tokenizer.json. Label `models`.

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
using llmp::test_support::V1IdNamed;
using llmp::test_support::V1Store;

constexpr std::string_view kTemplateSha =
    "a4c9919cbbd4acdd51ccffe22da049264b1b73e59055fa58811a99efbd7c8146";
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

// The artifact's kept GGUF header (meta/<stem>.kv.gguf: the source's keys and
// no tensors), which holds its tokenizer and template.
std::vector<std::byte> GgufPrefix(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  std::vector<std::byte> bytes(std::size_t{256} << 20U);
  in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  bytes.resize(static_cast<std::size_t>(in.gcount()));
  return bytes;
}

TEST(GptOssChat, HarmonyRendersAsTransformersDoesThroughTheInterpreter) {
  auto golden =
      llmp::test_support::golden::LoadJson("m35-gpt-oss-120b", "gpt_oss_harmony_golden.json");
  ASSERT_TRUE(golden) << golden.error();
  // The published gpt-oss-120b artifact (self-contained: the template and
  // tokenizer travel in its kept GGUF header, not the staged source).
  const auto id = V1IdNamed("gpt-oss-120b-mxfp4");
  ASSERT_TRUE(id) << "the pinned map names no gpt-oss-120b-mxfp4";
  LLMP_SKIP_UNLESS_PUBLISHED(*id);
  const auto gguf_path =
      std::filesystem::path(V1Store()) / *id / "meta" / "gpt-oss-120b-MXFP4.kv.gguf";
  ASSERT_TRUE(std::filesystem::exists(gguf_path)) << "no published artifact: " << gguf_path;
  const std::vector<std::byte> prefix = GgufPrefix(gguf_path);
  ASSERT_FALSE(prefix.empty()) << "unreadable " << gguf_path;
  auto gguf = tok::ReadGgufTokenizer(prefix);
  ASSERT_TRUE(gguf.has_value()) << gguf.error().ToString();
  // The GGUF's template is the archived chat_template.jinja, byte for byte.
  ASSERT_EQ(Hex(gguf->chat_template), kTemplateSha);
  auto tokenizer = tok::Tokenizer::Create(std::move(gguf->spec));
  ASSERT_TRUE(tokenizer.has_value()) << tokenizer.error().ToString();
  const chat::TokenFacts facts = chat::TokenFacts::From(*tokenizer);
  const json::Value root = golden->root();
  EXPECT_EQ(facts.bos, std::string(Get(root, "bos_token").string()));
  EXPECT_EQ(facts.eos, std::string(Get(root, "eos_token").string()));

  auto chosen = chat::ChatTemplate::ForText(gguf->chat_template, facts);
  ASSERT_TRUE(chosen.has_value()) << chosen.error();
  EXPECT_EQ(chosen->how(), chat::ChatTemplate::How::kInterpreted);
  const std::vector<std::string> stops = {"<|return|>", "<|call|>", "<|endoftext|>"};
  EXPECT_EQ(chosen->stop(), stops);
  EXPECT_EQ(chosen->tool_calls(), &chat::HarmonyToolCalls());
  const auto stop_ids = chat::StopTokens(chosen->stop(), *tokenizer);
  ASSERT_TRUE(stop_ids.has_value()) << stop_ids.error().ToString();
  EXPECT_EQ(*stop_ids, (std::vector<tok::TokenId>{200002, 200012, 199999}));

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
    const auto conv = by_name.find(Get(c, "conversation").string());
    ASSERT_NE(conv, by_name.end()) << name;
    std::deque<json::Document> arguments;
    chat::Conversation conversation = ConversationFrom(conv->second, &arguments);
    if (const auto effort = c.find("reasoning_effort"); effort && effort->is_string()) {
      conversation.reasoning_effort = std::string(effort->string());
    }
    const auto rendered = chosen->Render(conversation, kNow);
    if (const auto want = c.find("text")) {
      ASSERT_TRUE(rendered.has_value()) << name << ": " << rendered.error().ToString();
      EXPECT_EQ(rendered->text, want->string()) << name;
      std::vector<tok::TokenId> ids;
      ASSERT_TRUE(tokenizer->EncodeMarked(rendered->text, rendered->specials, {}, ids).has_value());
      const json::Value want_ids = Get(c, "ids");
      std::vector<tok::TokenId> hf;
      for (std::size_t j = 0; j < want_ids.size(); ++j) {
        hf.push_back(static_cast<tok::TokenId>(want_ids.at(j).int64().value_or(-1)));
      }
      EXPECT_EQ(ids, hf) << name;
      ++texts;
    } else {
      EXPECT_FALSE(rendered.has_value())
          << name << " rendered; transformers: " << Get(c, "error").string();
      ++refusals;
    }
  }
  EXPECT_GE(texts, 40U);
  std::printf("harmony: %zu renderings compared, %zu refused by both\n", texts, refusals);
}

// The chat route's harmony output split (the interpreter with tool_choice
// none, ToolCallFormat::silent_headers): every assistant message the
// transformers renderings hold, as the model writes it after its turn's
// `<|start|>assistant` (an analysis message, then the final channel's
// header and text), parses to that text as the answer and the analysis as
// reasoning.
TEST(GptOssChat, AnalysisChannelIsReasoningAndFinalIsTheAnswer) {
  auto golden =
      llmp::test_support::golden::LoadJson("m35-gpt-oss-120b", "gpt_oss_harmony_golden.json");
  ASSERT_TRUE(golden) << golden.error();
  const json::Value cases = Get(golden->root(), "cases");
  constexpr std::string_view kFinal = "<|start|>assistant<|channel|>final<|message|>";
  std::size_t messages = 0;
  for (std::size_t i = 0; i < cases.size(); ++i) {
    const auto text_value = cases.at(i).find("text");
    if (!text_value) continue;
    const std::string_view text = text_value->string();
    for (std::size_t at = text.find(kFinal); at != std::string_view::npos;
         at = text.find(kFinal, at + 1)) {
      const std::size_t body = at + kFinal.size();
      const std::size_t end = text.find("<|", body);
      ASSERT_NE(end, std::string_view::npos);
      const std::string want(text.substr(body, end - body));
      const std::string generated = "<|channel|>analysis<|message|>Thinking it over.<|end|>" +
                                    std::string(text.substr(at, end - at));
      auto request = chat::ToolRequest::Create({}, {chat::ToolChoiceKind::kNone, {}}, false, {});
      ASSERT_TRUE(request);
      chat::ToolInterpreter parser(chat::HarmonyToolCalls(), *request, {});
      std::string reasoning, content;
      bool thinking = false;
      const chat::ToolInterpreter::Sink sink = [&](chat::ToolEvent event) {
        if (const auto* t = std::get_if<chat::TextPart>(&event))
          (thinking ? reasoning : content) += t->text;
        else
          thinking = std::holds_alternative<chat::ToolReasoningBegin>(event);
        return chat::ToolInterpreter::Flow(true);
      };
      ASSERT_TRUE(parser.Push(generated, sink));
      ASSERT_TRUE(parser.Finish(chat::ToolFinish::kStop, sink));
      EXPECT_EQ(reasoning, "Thinking it over.");
      EXPECT_EQ(content, want) << Get(cases.at(i), "name").string();
      ++messages;
    }
  }
  EXPECT_GE(messages, 10U);
}

}  // namespace
