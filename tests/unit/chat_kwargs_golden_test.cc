// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// chat_template_kwargs against transformers (slice CTK): every supported
// chat template of tests/unit/data/chat/templates, rendered on corpus
// conversations with each kwarg the template reads, equals transformers'
// apply_chat_template with the same kwargs, text and token IDs
// (docs/experiments/m35-ctk/golden/, tools/reference/chat_kwargs_golden.py).
// A rendering transformers' template refuses is refused here. Label `models`:
// the golden names archived tokenizers.

#include <gtest/gtest.h>

#include <deque>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "base/json.h"
#include "base/sha256.h"
#include "chat/chat.h"
#include "expected_error.h"
#include "support/golden.h"
#include "tokenizer/hf.h"
#include "tokenizer/tokenizer.h"
#include "tokenizer_fixtures.h"

namespace {

namespace chat = llmp::chat;
namespace json = llmp::base::json;
namespace tok = llmp::tokenizer;
using llmp::test_support::ConversationFrom;
using llmp::test_support::DataDir;
using llmp::test_support::Failed;
using llmp::test_support::Get;
using llmp::test_support::Ids;
using llmp::test_support::ReadFile;

chat::TokenFacts FactsFor(std::string_view name) {
  chat::TokenFacts f;
  if (name.starts_with("deepseek")) {
    f.bos = "<｜begin▁of▁sentence｜>";
    f.eos = "<｜end▁of▁sentence｜>";
    f.control = {"<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜User｜>",
                 "<｜Assistant｜>"};
  } else if (name.starts_with("gemma")) {
    f.bos = "<bos>";
    f.eos = "<eos>";
    f.control = {"<pad>",
                 "<eos>",
                 "<bos>",
                 "<|tool>",
                 "<tool|>",
                 "<|tool_call>",
                 "<tool_call|>",
                 "<|tool_response>",
                 "<tool_response|>",
                 R"(<|"|>)",
                 "<|think|>",
                 "<|channel>",
                 "<channel|>",
                 "<|turn>",
                 "<turn|>",
                 "<|image|>",
                 "<start_of_turn>",
                 "<end_of_turn>"};
  } else if (name.starts_with("muse")) {
    f.bos = "<|begin_of_text|>";
    f.eos = "<|end_of_text|>";
    f.control = {"<|begin_of_text|>", "<|end_of_text|>", "<|start|>", "<|message|>",
                 "<|eot|>",           "<|eom|>",         "<|patch|>", "<|video|>"};
  } else {  // Qwen's and Ornith's
    f.eos = "<|im_end|>";
    f.control = {"<|im_start|>", "<|im_end|>", "<|endoftext|>"};
  }
  return f;
}

struct Rendering {
  chat::ChatTemplate tmpl;
  std::unique_ptr<tok::Tokenizer> tokenizer;
};

TEST(ChatKwargsGolden, EveryTemplateRendersAsTransformersDoes) {
  auto gold = llmp::test_support::golden::LoadJson("m35-ctk", "chat_template_kwargs_golden.json");
  ASSERT_TRUE(gold) << gold.error();
  const json::Value root = gold->root();
  std::map<std::string, Rendering, std::less<>> by_name;
  const json::Value templates = Get(root, "templates");
  for (std::size_t i = 0; i < templates.size(); ++i) {
    const json::Value t = templates.at(i);
    const std::string name(Get(t, "name").string());
    const auto text = ReadFile(DataDir() + "/chat/templates/" + name + ".jinja");
    ASSERT_TRUE(text.has_value()) << name;
    ASSERT_EQ(llmp::base::ToHex(llmp::base::Sha256().Update(std::string_view(*text)).Finish()),
              std::string(Get(t, "sha256").string()))
        << name;
    auto made = chat::ChatTemplate::ForText(*text, FactsFor(name));
    ASSERT_TRUE(made.has_value()) << name << ": " << made.error();
    const std::string revision(Get(t, "tokenizer").string());
    const auto checkpoint = gold->checkpoint(revision.substr(0, revision.find('@')));
    ASSERT_TRUE(checkpoint.has_value()) << checkpoint.error();
    const auto bytes = ReadFile((*checkpoint)->dir / "tokenizer.json", std::size_t{512} << 20U);
    ASSERT_TRUE(bytes.has_value()) << name;
    auto spec = tok::ReadHfTokenizer(*bytes);
    ASSERT_TRUE(spec.has_value()) << name << ": " << spec.error().ToString();
    auto tokenizer = tok::Tokenizer::Create(std::move(*spec));
    ASSERT_TRUE(tokenizer.has_value()) << name << ": " << tokenizer.error().ToString();
    by_name.emplace(
        name, Rendering{std::move(*made), std::make_unique<tok::Tokenizer>(std::move(*tokenizer))});
  }
  const json::Value cases = Get(root, "cases");
  std::map<std::string, std::pair<std::size_t, std::size_t>, std::less<>>
      counts;  // rendered, refused
  for (std::size_t i = 0; i < cases.size(); ++i) {
    const json::Value c = cases.at(i);
    const std::string name(Get(c, "name").string());
    const std::string template_name(Get(c, "template").string());
    const Rendering& r = by_name.at(template_name);
    std::deque<json::Document> arguments;
    chat::Conversation conversation = ConversationFrom(c, &arguments);
    auto kwargs = chat::CopyTemplateKwargs(Get(c, "kwargs"), 64);
    ASSERT_TRUE(kwargs.has_value()) << name << ": " << kwargs.error();
    const auto applied = chat::ApplyTemplateKwargs(
        r.tmpl, "", *kwargs, [](std::string_view e) { return chat::IsValidReasoningEffort(e); }, 64,
        conversation);
    ASSERT_TRUE(applied.has_value()) << name << ": " << applied.error().message;
    const auto rendered = r.tmpl.Render(conversation);
    if (const auto want = c.find("text")) {
      ASSERT_TRUE(rendered.has_value()) << name << ": " << rendered.error().ToString();
      EXPECT_EQ(rendered->text, want->string()) << name;
      std::vector<tok::TokenId> ids;
      const auto encoded = r.tokenizer->EncodeMarked(rendered->text, rendered->specials, {}, ids);
      ASSERT_TRUE(encoded.has_value()) << name << ": " << encoded.error().ToString();
      EXPECT_EQ(ids, Ids(Get(c, "hf_ids"))) << name;
      ++counts[template_name].first;
    } else {
      EXPECT_EQ(Failed(rendered, &chat::Error::rule), chat::Rule::kInvalid)
          << name << " rendered; transformers: " << Get(c, "error").string();
      ++counts[template_name].second;
    }
  }
  for (const auto& [name, n] : counts) {
    EXPECT_GE(n.first, 10U) << name;
    std::printf("%s: %zu renderings equal, %zu refused by both\n", name.c_str(), n.first, n.second);
  }
  EXPECT_EQ(counts.size(), by_name.size());
}

}  // namespace
