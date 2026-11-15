// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// chat_template_kwargs (slice CTK): the variables each pinned template reads
// (jinja::Template::ReadVariables), the entries chat::ApplyTemplateKwargs
// takes and refuses (never ignores), and a request's entries over a model's
// configured defaults.

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "base/json.h"
#include "chat/chat.h"
#include "chat/jinja.h"
#include "expected_error.h"
#include "tokenizer_fixtures.h"

namespace {

namespace chat = llmp::chat;
using llmp::test_support::DataDir;
using llmp::test_support::ReadFile;

std::string Template(std::string_view name) {
  auto text = ReadFile(DataDir() + "/chat/templates/" + std::string(name) + ".jinja");
  if (!text) llmp::test_support::BadFixture(name);
  return *text;
}

std::vector<std::string> Reads(std::string_view source) {
  auto program = chat::jinja::Template::Parse(source);
  EXPECT_TRUE(program.has_value()) << source;
  return program ? program->ReadVariables() : std::vector<std::string>{};
}

bool Has(const std::vector<std::string>& v, std::string_view name) {
  return std::ranges::find(v, name) != v.end();
}

chat::TokenFacts MuseFacts() {
  chat::TokenFacts f;
  f.bos = "<|begin_of_text|>";
  f.eos = "<|end_of_text|>";
  f.control = {"<|begin_of_text|>", "<|end_of_text|>", "<|start|>", "<|message|>", "<|eot|>",
               "<|eom|>",           "<|patch|>",       "<|video|>"};
  return f;
}

chat::TokenFacts QwenFacts() {
  chat::TokenFacts f;
  f.eos = "<|im_end|>";
  f.control = {"<|im_start|>", "<|im_end|>", "<|endoftext|>"};
  return f;
}

chat::TokenFacts DeepSeekFacts() {
  chat::TokenFacts f;
  f.bos = "<｜begin▁of▁sentence｜>";
  f.eos = "<｜end▁of▁sentence｜>";
  f.control = {"<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>"};
  return f;
}

bool AnyEffort(std::string_view effort) { return chat::IsValidReasoningEffort(effort); }

std::shared_ptr<const llmp::base::json::Document> Kwargs(std::string_view text) {
  auto parsed = chat::ParseTemplateKwargs(text, 64);
  EXPECT_TRUE(parsed.has_value()) << text << ": " << (parsed ? "" : parsed.error());
  return parsed ? *parsed : nullptr;
}

chat::Conversation OneUser() {
  chat::Conversation c;
  c.messages.push_back({.role = chat::Role::kUser, .content = chat::Content("hi")});
  return c;
}

}  // namespace

// What a template reads: a name its own text bound first (a `set`, a loop
// variable, a macro parameter) is not a variable a client can set.
TEST(ChatKwargs, ReadVariablesFollowTheTemplatesScopes) {
  EXPECT_EQ(Reads("{{ a }}{{ b }}"), (std::vector<std::string>{"a", "b"}));
  EXPECT_EQ(Reads("{% set a = 1 %}{{ a }}{{ b }}"), (std::vector<std::string>{"b"}));
  EXPECT_EQ(Reads("{% for m in messages %}{{ m.x }}{{ loop.index }}{% endfor %}{{ m }}"),
            (std::vector<std::string>{"m", "messages"}));
  EXPECT_EQ(Reads("{% macro f(x, y=z) %}{{ x }}{{ y }}{{ w }}{% endmacro %}{{ f(1) }}"),
            (std::vector<std::string>{"w", "z"}));
  // A binding inside a branch is not taken as bound after it, and a name
  // read in its own `set` before the binding is a read.
  EXPECT_EQ(Reads("{% if p %}{% set a = 1 %}{% endif %}{{ a }}"),
            (std::vector<std::string>{"a", "p"}));
  EXPECT_EQ(Reads("{% set a = a if a is defined else 2 %}{{ a }}"), (std::vector<std::string>{"a"}));
  EXPECT_EQ(Reads("{% set ns = namespace(n=0) %}{% set ns.n = ns.n + k %}{{ range(3) }}{{ "
                  "raise_exception('x') }}"),
            (std::vector<std::string>{"k"}));
}

TEST(ChatKwargs, PinnedTemplatesReadTheirVariables) {
  const auto qwen = Reads(Template("qwen3.8"));
  for (const char* name : {"enable_thinking", "reasoning_effort", "preserve_thinking"})
    EXPECT_TRUE(Has(qwen, name)) << name;
  EXPECT_FALSE(Has(qwen, "reasoning_strength"));
  const auto deepseek = Reads(Template("deepseek-v4-0731"));
  for (const char* name : {"thinking", "enable_thinking", "reasoning_effort"})
    EXPECT_TRUE(Has(deepseek, name)) << name;
  EXPECT_FALSE(Has(deepseek, "preserve_thinking"));
  for (const char* file : {"muse-glimmer", "muse-glimmer-gguf"}) {
    const auto muse = Reads(Template(file));
    for (const char* name : {"reasoning_strength", "knowledge_cutoff", "current_date",
                             "tool_namespace_descriptions"})
      EXPECT_TRUE(Has(muse, name)) << file << " " << name;
    EXPECT_FALSE(Has(muse, "enable_thinking")) << file;
  }
  const auto gemma = Reads(Template("gemma-4"));
  EXPECT_TRUE(Has(gemma, "enable_thinking"));
  EXPECT_TRUE(Has(gemma, "preserve_thinking"));
}

TEST(ChatKwargs, TypesAndReservedNamesAreRefused) {
  for (const std::string_view bad :
       {R"({"enable_thinking":"yes"})", R"({"thinking":1})", R"({"preserve_thinking":null})",
        R"({"reasoning_effort":3})", R"({"reasoning_effort":"extreme"})", R"({"messages":[]})",
        R"({"tools":[]})", R"({"add_generation_prompt":false})", R"({"bos_token":"x"})",
        R"([1])", R"("x")", R"({"a":)"}) {
    EXPECT_FALSE(chat::ParseTemplateKwargs(bad, 64).has_value()) << bad;
  }
  auto bad = chat::ParseTemplateKwargs(R"({"enable_thinking":"yes"})", 64);
  ASSERT_FALSE(bad.has_value());
  EXPECT_NE(bad.error().find("chat_template_kwargs.enable_thinking"), std::string::npos);
  EXPECT_TRUE(chat::ParseTemplateKwargs(
                  R"({"enable_thinking":true,"reasoning_effort":"low","x":{"y":[1,2.5,null]}})", 64)
                  .has_value());
}

// A name the template does not read is refused, naming it.
TEST(ChatKwargs, UnreadNamesAreRefusedNeverIgnored) {
  auto qwen = chat::ChatTemplate::ForText(Template("qwen3.8"), QwenFacts());
  ASSERT_TRUE(qwen.has_value()) << qwen.error();
  for (const char* body : {R"({"unknown_flag":true})", R"({"reasoning_strength":"low"})"}) {
    chat::Conversation c = OneUser();
    const auto r = chat::ApplyTemplateKwargs(*qwen, "", Kwargs(body), AnyEffort, 64, c);
    ASSERT_FALSE(r.has_value()) << body;
    EXPECT_NE(r.error().message.find("is not a variable"), std::string::npos) << body;
    EXPECT_FALSE(r.error().internal);
  }
  auto deepseek = chat::ChatTemplate::ForText(Template("deepseek-v4-0731"), DeepSeekFacts());
  ASSERT_TRUE(deepseek.has_value()) << deepseek.error();
  chat::Conversation c = OneUser();
  const auto r =
      chat::ApplyTemplateKwargs(*deepseek, "", Kwargs(R"({"preserve_thinking":true})"), AnyEffort, 64, c);
  ASSERT_FALSE(r.has_value());
  EXPECT_EQ(r.error().name, "preserve_thinking");
  // thinking and enable_thinking are one option; given different values a template that
  // reads both gets each as sent (DeepSeek's: `thinking` wins).
  chat::Conversation both = OneUser();
  const auto clash = chat::ApplyTemplateKwargs(
      *deepseek, "", Kwargs(R"({"thinking":true,"enable_thinking":false})"), AnyEffort, 64, both);
  ASSERT_TRUE(clash.has_value()) << clash.error().message;
  EXPECT_EQ(both.enable_thinking, true);  // `thinking` wins
  chat::Conversation thinking_on = OneUser();
  ASSERT_TRUE(chat::ApplyTemplateKwargs(*deepseek, "", Kwargs(R"({"thinking":true})"), AnyEffort, 64,
                                        thinking_on)
                  .has_value());
  const auto a = deepseek->Render(both), b = deepseek->Render(thinking_on);
  ASSERT_TRUE(a.has_value() && b.has_value());
  EXPECT_EQ(a->text, b->text);
  chat::Conversation same = OneUser();
  EXPECT_TRUE(chat::ApplyTemplateKwargs(*deepseek, "",
                                        Kwargs(R"({"thinking":true,"enable_thinking":true})"),
                                        AnyEffort, 64, same)
                  .has_value());
  EXPECT_EQ(same.enable_thinking, true);
  // An effort the model's probe refuses.
  chat::Conversation effort = OneUser();
  const auto no_effort = chat::ApplyTemplateKwargs(
      *deepseek, "", Kwargs(R"({"reasoning_effort":"low"})"), [](std::string_view) { return false; },
      64, effort);
  ASSERT_FALSE(no_effort.has_value());
  EXPECT_EQ(no_effort.error().name, "reasoning_effort");
  EXPECT_FALSE(effort.reasoning_effort.has_value());
}

// Muse's reasoning_strength, set by a request over the model's default.
TEST(ChatKwargs, RequestEntriesOverrideConfiguredDefaultsByName) {
  for (const char* file : {"muse-glimmer", "muse-glimmer-gguf"}) {
    SCOPED_TRACE(file);
    auto muse = chat::ChatTemplate::ForText(Template(file), MuseFacts());
    ASSERT_TRUE(muse.has_value()) << muse.error();
    const auto render = [&](std::string_view defaults, std::string_view request) {
      chat::Conversation c = OneUser();
      const auto applied = chat::ApplyTemplateKwargs(
          *muse, defaults, request.empty() ? nullptr : Kwargs(request), AnyEffort, 64, c);
      EXPECT_TRUE(applied.has_value()) << (applied ? "" : applied.error().message);
      const auto r = muse->Render(c);
      EXPECT_TRUE(r.has_value()) << (r ? "" : r.error().ToString());
      return r ? r->text : std::string();
    };
    const std::string date = R"("current_date":"2026-11-04")";
    EXPECT_NE(render("{" + date + "}", "").find("Reasoning strength: high."), std::string::npos);
    EXPECT_NE(render("{" + date + R"(,"reasoning_strength":"low"})", "").find("Reasoning strength: low."),
              std::string::npos);
    const std::string over = render("{" + date + R"(,"reasoning_strength":"low"})",
                                    R"({"reasoning_strength":"medium"})");
    EXPECT_NE(over.find("Reasoning strength: medium."), std::string::npos);
    EXPECT_NE(over.find("Current date: 2026-11-04."), std::string::npos);  // the default's, kept
  }
}

// A default naming a variable the template does not read is the model's own error too.
TEST(ChatKwargs, AConfiguredDefaultTheTemplateDoesNotReadIsInternal) {
  auto qwen = chat::ChatTemplate::ForText(Template("qwen3.8"), QwenFacts());
  ASSERT_TRUE(qwen.has_value()) << qwen.error();
  chat::Conversation c = OneUser();
  const auto r = chat::ApplyTemplateKwargs(*qwen, R"({"reasoning_strength":"low"})", nullptr,
                                           AnyEffort, 64, c);
  ASSERT_FALSE(r.has_value());
  EXPECT_TRUE(r.error().internal);
  EXPECT_EQ(r.error().name, "reasoning_strength");
  // The request's entry of that name wins, and then it is the client's to get right.
  chat::Conversation again = OneUser();
  const auto client = chat::ApplyTemplateKwargs(*qwen, R"({"enable_thinking":true})",
                                                Kwargs(R"({"enable_thinking":false})"), AnyEffort,
                                                64, again);
  ASSERT_TRUE(client.has_value());
  EXPECT_EQ(again.enable_thinking, false);
}

// A model's own invalid default is its error, never a client's.
TEST(ChatKwargs, AnInvalidConfiguredDefaultIsInternal) {
  auto muse = chat::ChatTemplate::ForText(Template("muse-glimmer"), MuseFacts());
  ASSERT_TRUE(muse.has_value()) << muse.error();
  chat::Conversation c = OneUser();
  const auto r = chat::ApplyTemplateKwargs(*muse, R"({"enable_thinking":3})", nullptr, AnyEffort, 64, c);
  ASSERT_FALSE(r.has_value());
  EXPECT_TRUE(r.error().internal);
}
