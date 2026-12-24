// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "chat/tool_calls.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "chat/chat.h"
#include "chat/tool_sampling.h"

namespace {
namespace c = llmp::chat;
namespace j = llmp::base::json;

j::Limits Limits() {
  return {.max_bytes = 65536, .max_depth = 32, .max_values = 65536, .max_string_bytes = 65536};
}
std::vector<c::ToolDefinition> Definitions() {
  return {
      {.name = "lookup",
       .description = "find a thing",
       .parameters_json =
           R"({"type":"object","properties":{"s":{"type":"string"},"n":{"type":"integer"},"b":{"type":"boolean"},"obj":{"type":"object"},"xs":{"type":"array"}}})"},
      {.name = "other", .description = {}}};
}
c::ToolRequest Request(c::ToolChoice choice = {}, bool parallel = true) {
  return c::ToolRequest::Create(Definitions(), std::move(choice), parallel, Limits()).value();
}
struct Output {
  std::string text;
  std::vector<c::ToolUsePart> calls;
  std::size_t reasoning_ends = 0, reasoning_begins = 0;
  c::ToolInterpreter::Sink Sink() {
    return [this](c::ToolEvent event) {
      if (auto* text_part = std::get_if<c::TextPart>(&event))
        text += text_part->text;
      else if (auto* call = std::get_if<c::ToolUsePart>(&event))
        calls.push_back(std::move(*call));
      else if (std::holds_alternative<c::ToolReasoningBegin>(event))
        ++reasoning_begins;
      else
        ++reasoning_ends;
      return true;
    };
  }
};
std::string Qwen(std::string_view args, std::string_view name = "lookup") {
  return "<tool_call>\n<function=" + std::string(name) + ">\n" + std::string(args) +
         "</function>\n</tool_call>";
}

TEST(ToolCalls, NormalizedDefinitionsOwnTheirJsonAndEveryChoiceRendersEveryDefinition) {
  auto definitions = Definitions();
  auto request =
      c::ToolRequest::Create(definitions, {c::ToolChoiceKind::kNamed, "lookup"}, true, Limits());
  ASSERT_TRUE(request);
  definitions.clear();
  auto moved = std::move(*request);
  // Named choice is enforced in sampling; the prompt keeps every tool, so it
  // does not change when a later turn changes the choice.
  const auto tools = moved.TemplateTools();
  ASSERT_EQ(tools.size(), 2U);
  EXPECT_EQ(tools[0].find("function")->find("name")->string(), "lookup");
  EXPECT_EQ(tools[1].find("function")->find("name")->string(), "other");
  EXPECT_EQ(moved.ExposedNames(), (std::vector<std::string_view>{"lookup"}));
  EXPECT_TRUE(moved.Declared("other"));
  EXPECT_EQ(moved.Parameter("lookup", "n")->find("type")->string(), "integer");
  const auto trigger = c::ToolTriggerFor(c::QwenToolCalls(), moved);
  EXPECT_TRUE(trigger.required);
  EXPECT_EQ(trigger.name, "lookup");
  EXPECT_EQ(trigger.begin, "<tool_call>");
  EXPECT_EQ(trigger.bound, "</think>");
  EXPECT_TRUE(trigger.ends_reasoning);
}
TEST(ToolCalls, ContractsAcceptStrictButRefuseDuplicatesAndInvalidRequiredChoices) {
  auto definitions = Definitions();
  definitions[0].strict = true;  // accepted and ignored, as vLLM does
  EXPECT_TRUE(c::ToolRequest::Create(definitions, {}, true, Limits()));
  definitions[0].strict = false;
  definitions.push_back(definitions[0]);
  EXPECT_FALSE(c::ToolRequest::Create(definitions, {}, true, Limits()));
  EXPECT_FALSE(c::ToolRequest::Create({}, {c::ToolChoiceKind::kRequired, {}}, true, Limits()));
  EXPECT_FALSE(c::ToolRequest::Create(Definitions(), {c::ToolChoiceKind::kNamed, "missing"}, true,
                                      Limits()));
  EXPECT_EQ(Request({c::ToolChoiceKind::kNone, {}}).TemplateTools().size(), 2U);
  EXPECT_EQ(Request({c::ToolChoiceKind::kNone, {}}).TemplateBytes(), Request().TemplateBytes());
}
TEST(ToolCalls, ActiveNamesMustRoundTripThroughTheSelectedFormat) {
  const std::array formats{c::QwenToolCalls(), c::DsmlToolCalls(), c::GemmaToolCalls()};
  for (const auto& format : formats) {
    for (const auto& name : {std::string("a") + format.name_end + "b", std::string(" padded"),
                             std::string("padded\t")}) {
      const std::array<c::ToolDefinition, 2> definitions{
          {{.name = name, .description = {}}, {.name = "valid", .description = {}}}};
      for (const auto kind :
           {c::ToolChoiceKind::kAuto, c::ToolChoiceKind::kRequired, c::ToolChoiceKind::kNamed}) {
        auto request = c::ToolRequest::Create(
            definitions, {kind, kind == c::ToolChoiceKind::kNamed ? name : ""}, true, Limits());
        ASSERT_TRUE(request);
        EXPECT_FALSE(request->ValidateNames(format)) << name;
        EXPECT_TRUE(request->ValidateNames(c::JsonToolCalls())) << name;
      }
      auto none =
          c::ToolRequest::Create(definitions, {c::ToolChoiceKind::kNone, {}}, true, Limits());
      ASSERT_TRUE(none);
      EXPECT_TRUE(none->ValidateNames(format));
      auto named =
          c::ToolRequest::Create(definitions, {c::ToolChoiceKind::kNamed, "valid"}, true, Limits());
      ASSERT_TRUE(named);
      EXPECT_TRUE(named->ValidateNames(format));  // only the exposed definition is active
    }
  }
  // A multibyte terminator can start inside the name and finish at its boundary.
  auto overlap = c::DsmlToolCalls();
  overlap.name_end = "aba";
  auto request = c::ToolRequest::Create(
      std::array<c::ToolDefinition, 1>{{{.name = "ab", .description = {}}}}, {}, true, Limits());
  ASSERT_TRUE(request);
  EXPECT_FALSE(request->ValidateNames(overlap));
}

TEST(ToolCalls, ObjectNamesObeyTheSameLexicalBoundaryAndJsonNamesRemainEscaped) {
  for (const auto& name : {std::string("a<|\"|>b"), std::string("a<tool_call|>b")}) {
    auto request = c::ToolRequest::Create(
        std::array<c::ToolDefinition, 1>{{{.name = name, .description = {}}}}, {}, true, Limits());
    ASSERT_TRUE(request);
    EXPECT_FALSE(request->ValidateNames(c::GemmaToolCalls()));
  }
  for (const auto& name : {std::string("quoted<|\"|>text<|\"|>"), std::string("工具")}) {
    auto request = c::ToolRequest::Create(
        std::array<c::ToolDefinition, 1>{{{.name = name, .description = {}}}}, {}, true, Limits());
    ASSERT_TRUE(request);
    ASSERT_TRUE(request->ValidateNames(c::GemmaToolCalls()));
    c::ToolInterpreter parser(c::GemmaToolCalls(), *request, Limits());
    Output out;
    ASSERT_TRUE(parser.Push("<|tool_call>call:" + name + "{}<tool_call|>", out.Sink()));
    ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
    ASSERT_EQ(out.calls.size(), 1U);
    EXPECT_EQ(out.calls[0].name, name);
  }
  const std::string name = " a>b\"\\\t ";
  auto request =
      c::ToolRequest::Create(std::array<c::ToolDefinition, 1>{{{.name = name, .description = {}}}},
                             {c::ToolChoiceKind::kNamed, name}, true, Limits());
  ASSERT_TRUE(request);
  ASSERT_TRUE(request->ValidateNames(c::JsonToolCalls()));
  std::string text = "{\"name\":";
  j::AppendQuoted(name, text);
  text += ",\"parameters\":{}}";
  for (std::size_t split = 0; split <= text.size(); ++split) {
    SCOPED_TRACE(split);
    c::ToolInterpreter parser(c::JsonToolCalls(), *request, Limits());
    Output out;
    auto first = parser.Push(text.substr(0, split), out.Sink());
    ASSERT_TRUE(first) << first.error();
    auto rest = parser.Push(text.substr(split), out.Sink());
    ASSERT_TRUE(rest) << rest.error();
    ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
    ASSERT_EQ(out.calls.size(), 1U);
    EXPECT_EQ(out.calls[0].name, name);
  }
}

TEST(ToolCalls, QwenAcceptsEveryFragmentBoundaryAndEmitsOnlyCompleteCalls) {
  const auto text = std::string("answer ") +
                    Qwen("<parameter=s>\nhi\n</parameter>\n<parameter=n>\n12\n</parameter>\n") +
                    " after";
  for (std::size_t split = 0; split <= text.size(); ++split) {
    SCOPED_TRACE(split);
    c::ToolInterpreter parser(c::QwenToolCalls(), Request(), Limits());
    Output out;
    ASSERT_TRUE(parser.Push(std::string_view(text).substr(0, split), out.Sink()));
    if (split < text.find("</function>") + std::string_view("</function>").size())
      EXPECT_TRUE(out.calls.empty());
    ASSERT_TRUE(parser.Push(std::string_view(text).substr(split), out.Sink()));
    ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
    ASSERT_EQ(out.calls.size(), 1U);
    EXPECT_EQ(out.calls[0].name, "lookup");
    EXPECT_EQ(out.calls[0].input_json, R"({"s":"hi","n":12})");
    EXPECT_EQ(out.text, "answer  after");
    EXPECT_EQ(out.reasoning_ends, 1U);
  }
}
TEST(ToolCalls, OmittedOuterTagsAndUnclosedParametersUseNextBoundary) {
  const std::string text =
      "<function=lookup><parameter=s>\n\n  value  \n\n<parameter=n>\n42\n</function>";
  c::ToolInterpreter parser(c::QwenToolCalls(), Request(), Limits());
  Output out;
  for (const char ch : text) ASSERT_TRUE(parser.Push(std::string_view(&ch, 1), out.Sink()));
  ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
  ASSERT_EQ(out.calls.size(), 1U);
  EXPECT_EQ(out.calls[0].input_json, R"({"s":"\n  value  \n","n":42})");
}
TEST(ToolCalls, FunctionClosureCompletesCallEvenWithoutOptionalOuterClosure) {
  c::ToolInterpreter parser(c::QwenToolCalls(), Request(), Limits());
  Output out;
  ASSERT_TRUE(parser.Push("<tool_call><function=lookup></function>", out.Sink()));
  ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
  ASSERT_EQ(out.calls.size(), 1U);
}
TEST(ToolCalls, QwenObservedAttributeHeaderAndInvokeCloseAreDeclaredAlternatives) {
  // Text recovered from the failed native 7175 tool qualification's persisted
  // token history. Token IDs and the complete request remain external evidence.
  const std::string text =
      "The user wants me to read the marker.txt file using the read_marker tool. I should call "
      "the tool with the path \"marker.txt\".\n</think><tool_call><function=read_marker>\n"
      "<parameter name=\"path\">marker.txt</parameter>\n</invoke>";
  const std::array<c::ToolDefinition, 1> definitions{
      {{.name = "read_marker",
        .description = {},
        .parameters_json = R"({"type":"object","properties":{"path":{"type":"string"}}})"}}};
  auto request = c::ToolRequest::Create(definitions, {c::ToolChoiceKind::kNamed, "read_marker"},
                                        true, Limits());
  ASSERT_TRUE(request);
  for (std::size_t split = 0; split <= text.size(); ++split) {
    SCOPED_TRACE(split);
    c::ToolInterpreter parser(c::QwenToolCalls(), *request, Limits());
    parser.Reasoning(true);
    Output out;
    ASSERT_TRUE(parser.Push(std::string_view(text).substr(0, split), out.Sink()));
    ASSERT_TRUE(parser.Push(std::string_view(text).substr(split), out.Sink()));
    EXPECT_TRUE(parser.CanStop());
    ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
    ASSERT_EQ(out.calls.size(), 1U);
    EXPECT_EQ(out.calls[0].name, "read_marker");
    EXPECT_EQ(out.calls[0].input_json, R"({"path":"marker.txt"})");
    EXPECT_EQ(out.reasoning_ends, 1U);
    EXPECT_FALSE(out.text.ends_with('>'));  // the shorter alias is erased exactly
  }
}
TEST(ToolCalls, TaggedAlternativesMixOnlyAtStructuralBoundariesAndKeepValuesOpaque) {
  const std::string text =
      R"(<tool_call><function=lookup><parameter=s>literal </invoke> and <parameter name="n"> text</parameter><parameter name="n">12</parameter><parameter=obj>{"x":"</invoke><parameter name=\"s\">"}</parameter></invoke></tool_call>after)";
  for (std::size_t split = 0; split <= text.size(); ++split) {
    c::ToolInterpreter parser(c::QwenToolCalls(), Request(), Limits());
    Output out;
    ASSERT_TRUE(parser.Push(std::string_view(text).substr(0, split), out.Sink()));
    ASSERT_TRUE(parser.Push(std::string_view(text).substr(split), out.Sink()));
    ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
    ASSERT_EQ(out.calls.size(), 1U);
    auto parsed = j::Parse(out.calls[0].input_json);
    ASSERT_TRUE(parsed);
    EXPECT_EQ(parsed->root().find("s")->string(),
              R"(literal </invoke> and <parameter name="n"> text)");
    EXPECT_EQ(parsed->root().find("n")->number(), "12");
    EXPECT_EQ(parsed->root().find("obj")->find("x")->string(), R"(</invoke><parameter name="s">)");
    EXPECT_EQ(out.text, "after");
  }
  c::ToolInterpreter bytes(c::QwenToolCalls(), Request(), Limits());
  Output out;
  for (const char ch : text) ASSERT_TRUE(bytes.Push(std::string_view(&ch, 1), out.Sink()));
  ASSERT_TRUE(bytes.Finish(c::ToolFinish::kStop, out.Sink()));
  ASSERT_EQ(out.calls.size(), 1U);
  for (const std::string malformed : {"<function=lookup><unsupported=s>x</unsupported></function>",
                                      "<function=lookup><parameter name=\"s\">x</parameter>"
                                      "<parameter=s>y</parameter></invoke>"}) {
    c::ToolInterpreter parser(c::QwenToolCalls(), Request(), Limits());
    Output bad;
    const auto pushed = parser.Push(malformed, bad.Sink());
    EXPECT_TRUE(!pushed || !parser.Finish(c::ToolFinish::kStop, bad.Sink()));
    EXPECT_TRUE(bad.calls.empty());
  }
}
TEST(ToolCalls, TaggedAlternativesRejectAmbiguousDeclarationsAndArePaidFor) {
  const auto base = *c::ToolOutputBytes(c::QwenToolCalls(), Limits().max_bytes);
  auto format = c::QwenToolCalls();
  format.call_end_aliases.push_back("</much_longer_call_end>");
  format.parameter_aliases.push_back({"<arg name=\"", "\">"});
  format.continued_route_stops.push_back("<route_marker>");
  EXPECT_GT(*c::ToolOutputBytes(format, Limits().max_bytes), base);
  for (const auto alias : {"", "</function>", "</function>suffix", "<parameter="}) {
    auto invalid = format;
    invalid.call_end_aliases.emplace_back(alias);
    c::ToolInterpreter parser(invalid, Request(), Limits());
    EXPECT_TRUE(parser.error());
    EXPECT_FALSE(parser.CanStop());
  }
}
TEST(ToolCalls, MalformedBodiesClosedByAliasesRemainErrorsAtEverySplit) {
  for (const std::string text : {"<function=lookup>junk</invoke>",
                                 "<function=lookup><unsupported=s>x</unsupported></invoke>"}) {
    for (std::size_t split = 0; split <= text.size(); ++split) {
      c::ToolInterpreter parser(c::QwenToolCalls(), Request(), Limits());
      Output out;
      const auto first = parser.Push(std::string_view(text).substr(0, split), out.Sink());
      const auto last = parser.Push(std::string_view(text).substr(split), out.Sink());
      EXPECT_FALSE(first && last);
      EXPECT_FALSE(parser.Finish(c::ToolFinish::kLength, out.Sink()));
      EXPECT_TRUE(out.calls.empty());
    }
  }
  auto suffix = c::DsmlToolCalls();
  suffix.call_end_aliases = {"</invoke>"};
  const std::string invalid =
      "<｜DSML｜invoke name=\"lookup\"><｜DSML｜parameter name=\"s\" "
      "invalid=\"true\">x</invoke>";
  for (std::size_t split = 0; split <= invalid.size(); ++split) {
    c::ToolInterpreter parser(suffix, Request(), Limits());
    Output out;
    const auto first = parser.Push(std::string_view(invalid).substr(0, split), out.Sink());
    const auto last = parser.Push(std::string_view(invalid).substr(split), out.Sink());
    EXPECT_FALSE(first && last);
    EXPECT_FALSE(parser.Finish(c::ToolFinish::kLength, out.Sink()));
    EXPECT_TRUE(out.calls.empty());
  }
}
TEST(ToolCalls, NonstrictSchemaConversionDoesNotRejectUnconvertibleScalars) {
  c::ToolInterpreter parser(c::QwenToolCalls(), Request(), Limits());
  Output out;
  ASSERT_TRUE(parser.Push(
      Qwen("<parameter=n>not a "
           "number</parameter><parameter=b>true</parameter><parameter=s>12</parameter>"),
      out.Sink()));
  ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
  ASSERT_EQ(out.calls.size(), 1U);
  EXPECT_EQ(out.calls[0].input_json, R"({"n":"not a number","b":true,"s":"12"})");
}
TEST(ToolCalls, TaggedJsonValuesKeepQuotedNestedDelimitersOpaque) {
  const auto text = Qwen(
      R"(<parameter=obj>{"text":"</function><parameter=fake>","xs":[{"v":"</parameter>"}]}</parameter><parameter=xs>["</function>",{"x":"</parameter>"}]</parameter>)");
  for (std::size_t split = 0; split <= text.size(); ++split) {
    c::ToolInterpreter parser(c::QwenToolCalls(), Request(), Limits());
    Output out;
    ASSERT_TRUE(parser.Push(std::string_view(text).substr(0, split), out.Sink()));
    ASSERT_TRUE(parser.Push(std::string_view(text).substr(split), out.Sink()));
    ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
    ASSERT_EQ(out.calls.size(), 1U);
    auto json = j::Parse(out.calls[0].input_json);
    ASSERT_TRUE(json);
    EXPECT_EQ(json->root().find("obj")->find("text")->string(), "</function><parameter=fake>");
    EXPECT_EQ(json->root().find("xs")->at(0).string(), "</function>");
    EXPECT_EQ(json->root().find("xs")->at(1).find("x")->string(), "</parameter>");
  }
}
TEST(ToolCalls, PlainStringQuotesDoNotHideParameterBoundaries) {
  c::ToolInterpreter parser(c::QwenToolCalls(), Request(), Limits());
  Output out;
  ASSERT_TRUE(parser.Push(Qwen("<parameter=s>an unmatched \" quote</parameter>"), out.Sink()));
  ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
  ASSERT_EQ(out.calls.size(), 1U);
  EXPECT_EQ(out.calls[0].input_json, R"({"s":"an unmatched \" quote"})");
}
TEST(ToolCalls, DeepSeek1214ParallelCalls) {
  const auto* format =
      c::ToolCallsForTemplate("fdcec095c496ddd4f7bf5272d906814a2f59c781a9a5075feefa6eae337b9910");
  ASSERT_EQ(
      c::ToolCallsForTemplate("0bafd715f47eba5e428028ee0f274e4774c9b15f4aae5bc31195b32c6eeb6b74"),
      format);
  ASSERT_NE(format, nullptr);
  const std::string text = R"(<｜DSML｜ calls>
<｜DSML｜ invoke name="lookup">
<｜DSML｜ parameter name="n" string="true">12</｜DSML｜ parameter>
</｜DSML｜ invoke>
<｜DSML｜ invoke name="lookup">
<｜DSML｜ parameter name="n" string="false">12</｜DSML｜ parameter>
</｜DSML｜ invoke>
</｜DSML｜ calls>)";
  for (bool stream : {false, true}) {
    c::ToolInterpreter parser(*format, Request(), Limits());
    Output out;
    if (stream) {
      for (const char ch : text) ASSERT_TRUE(parser.Push(std::string_view(&ch, 1), out.Sink()));
    } else {
      ASSERT_TRUE(parser.Push(text, out.Sink()));
    }
    ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
    ASSERT_EQ(out.calls.size(), 2U);
    EXPECT_EQ(out.calls[0].input_json, R"({"n":"12"})");
    EXPECT_EQ(out.calls[1].input_json, R"({"n":12})");
  }
}
TEST(ToolCalls, DeepSeek1214HistoryRoundTrip) {
  std::ifstream in(
      "/mnt/llm/checkpoints/hf/Mia-AiLab/"
      "DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw@deadcf390b3057d7d4b359ba26dc42fb9a071635/"
      "chat_template.jinja",
      std::ios::binary);
  if (!in) GTEST_SKIP() << "NAS chat template absent";
  const std::string source((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  const auto compiled = c::ChatTemplate::ForText(source, {});
  ASSERT_TRUE(compiled) << compiled.error();
  ASSERT_EQ(compiled->sha256(), "fdcec095c496ddd4f7bf5272d906814a2f59c781a9a5075feefa6eae337b9910");
  ASSERT_NE(compiled->tool_calls(), nullptr);
  c::Conversation mixed;
  mixed.messages = {
      {.role = c::Role::kUser,
       .content = std::vector<c::MessagePart>{
           c::TextPart{"before"}, c::ImagePart{"image/png", "data:,x"}, c::TextPart{"after"}}}};
  c::Conversation::MediaRender media{
      .begin = "<img>",
      .end = "</img>",
      .rows = {2},
      .part_wraps = {{.begin = "<img>", .end = "</img>", .embedded_boundaries = true}},
      .block_separator = "\n\n"};
  mixed.media = &media;
  auto prompt = compiled->Render(mixed);
  ASSERT_TRUE(prompt) << prompt.error().ToString();
  EXPECT_NE(prompt->text.find("before\n\n<img><img>\n\nafter"), std::string::npos) << prompt->text;
  auto a = j::Parse(R"({"s":"first"})");
  auto b = j::Parse(R"({"n":12})");
  ASSERT_TRUE(a);
  ASSERT_TRUE(b);
  c::Conversation history;
  history.messages = {{.role = c::Role::kUser, .content = "lookup"},
                      {.role = c::Role::kAssistant,
                       .content = std::nullopt,
                       .tool_calls = {{.name = "lookup", .arguments = a->root(), .id = "a"},
                                      {.name = "lookup", .arguments = b->root(), .id = "b"}}},
                      {.role = c::Role::kTool, .content = "a result", .tool_call_id = "a"},
                      {.role = c::Role::kTool, .content = "b result", .tool_call_id = "b"}};
  auto rendered = compiled->Render(history);
  ASSERT_TRUE(rendered) << rendered.error().ToString();
  const auto& format = *compiled->tool_calls();
  const auto start = rendered->text.find(format.block_begin);
  const auto end = rendered->text.find(format.block_end, start);
  ASSERT_NE(start, std::string::npos);
  ASSERT_NE(end, std::string::npos);
  c::ToolInterpreter parser(format, Request(), Limits());
  Output out;
  ASSERT_TRUE(parser.Push(
      std::string_view(rendered->text).substr(start, end - start + format.block_end.size()),
      out.Sink()));
  ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
  ASSERT_EQ(out.calls.size(), 2U);
  EXPECT_EQ(out.calls[0].input_json, R"({"s":"first"})");
  EXPECT_EQ(out.calls[1].input_json, R"({"n":12})");
}
TEST(ToolCalls, DsmlDeclaresExplicitStringAndJsonEncodings) {
  const std::string text =
      "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"lookup\">\n"
      "<｜DSML｜parameter name=\"n\" string=\"true\">12</｜DSML｜parameter>\n"
      "<｜DSML｜parameter name=\"obj\" "
      "string=\"false\">{\"x\":\"</｜DSML｜invoke>\"}</｜DSML｜parameter>\n"
      "</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
  c::ToolInterpreter parser(c::DsmlToolCalls(), Request(), Limits());
  Output out;
  for (const char ch : text) ASSERT_TRUE(parser.Push(std::string_view(&ch, 1), out.Sink()));
  ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
  ASSERT_EQ(out.calls.size(), 1U);
  EXPECT_EQ(out.calls[0].input_json, R"({"n":"12","obj":{"x":"</｜DSML｜invoke>"}})");
}
TEST(ToolCalls, GenericKeyValueGrammarPreservesUnwrappedWhitespace) {
  c::ToolCallFormat format{.call_begin = "<call>",
                           .call_end = "</call>",
                           .name_end = "\n",
                           .arguments = c::ToolArguments::kTaggedParameters,
                           .parameter_begin = "<key>",
                           .parameter_name_end = "</key><value>",
                           .parameter_end = "</value>"};
  c::ToolInterpreter parser(format, Request(), Limits());
  Output out;
  ASSERT_TRUE(parser.Push("<call>lookup\n<key>s</key><value>\n  x\n</value></call>", out.Sink()));
  ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
  EXPECT_EQ(out.calls[0].input_json, R"({"s":"\n  x\n"})");
}
TEST(ToolCalls, GemmaObjectNotationSupportsNestedValuesAndDelimiterText) {
  const std::string text =
      R"(<|tool_call>call:lookup{obj:{x:[1,true,None,<|"|><tool_call|> text<|"|>]},s:<|"|>héllo<|"|>}<tool_call|>)";
  for (std::size_t split = 0; split <= text.size(); ++split) {
    c::ToolInterpreter parser(c::GemmaToolCalls(), Request(), Limits());
    Output out;
    ASSERT_TRUE(parser.Push(std::string_view(text).substr(0, split), out.Sink()));
    ASSERT_TRUE(parser.Push(std::string_view(text).substr(split), out.Sink()));
    ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
    ASSERT_EQ(out.calls.size(), 1U);
    EXPECT_EQ(out.calls[0].input_json,
              R"({"obj":{"x":[1,true,null,"<tool_call|> text"]},"s":"héllo"})");
  }
}
TEST(ToolCalls, JsonEnvelopeKeepsEscapesAndQuotedCallEndOpaque) {
  c::ToolCallFormat format{.call_begin = "<call>", .call_end = "</call>"};
  const std::string text =
      R"(<call>{"name":"lookup","arguments":{"s":"\"</call>\"","n":1e999}}</call>)";
  c::ToolInterpreter parser(format, Request(), Limits());
  Output out;
  for (const char ch : text) ASSERT_TRUE(parser.Push(std::string_view(&ch, 1), out.Sink()));
  ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
  EXPECT_EQ(out.calls[0].input_json, R"({"s":"\"</call>\"","n":1e999})");
}
TEST(ToolCalls, AutoReturnsUndeclaredNamesButRequiredAndNamedRejectThem) {
  for (const auto& choice : {c::ToolChoice{}, c::ToolChoice{c::ToolChoiceKind::kRequired, {}},
                             c::ToolChoice{c::ToolChoiceKind::kNamed, "lookup"}}) {
    c::ToolInterpreter parser(c::QwenToolCalls(), Request(choice), Limits());
    Output out;
    const auto parsed = parser.Push(Qwen("", "unknown"), out.Sink());
    EXPECT_EQ(parsed.has_value(), choice.kind == c::ToolChoiceKind::kAuto);
    EXPECT_EQ(out.calls.size(), choice.kind == c::ToolChoiceKind::kAuto ? 1U : 0U);
  }
}
TEST(ToolCalls, NoneRefusesCallsAndKeepsTextAndMarkupPrefixes) {
  c::ToolInterpreter parser(c::QwenToolCalls(), Request({c::ToolChoiceKind::kNone, {}}), Limits());
  EXPECT_FALSE(parser.Allows(Qwen("")));
  EXPECT_FALSE(parser.Allows("<function="));
  EXPECT_TRUE(parser.Allows("<tool_"));  // a prefix may still be text
  Output out;
  ASSERT_TRUE(parser.Push("an answer <tool_ x", out.Sink()));
  ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
  EXPECT_EQ(out.text, "an answer <tool_ x");
  EXPECT_TRUE(out.calls.empty());
  c::ToolInterpreter refused(c::QwenToolCalls(), Request({c::ToolChoiceKind::kNone, {}}), Limits());
  EXPECT_FALSE(refused.Push(Qwen(""), out.Sink()));
  // A bare envelope's opener is only answer text.
  c::ToolInterpreter bare(c::JsonToolCalls(), Request({c::ToolChoiceKind::kNone, {}}), Limits());
  Output json;
  const std::string object = R"({"name":"lookup","parameters":{}})";
  ASSERT_TRUE(bare.Push(object, json.Sink()));
  ASSERT_TRUE(bare.Finish(c::ToolFinish::kStop, json.Sink()));
  EXPECT_EQ(json.text, object);
  EXPECT_TRUE(json.calls.empty());
}
TEST(ToolCalls, ParallelFalseFailsOnSecondOpenerBeforeItCanPublish) {
  c::ToolInterpreter parser(c::QwenToolCalls(), Request({}, false), Limits());
  Output out;
  ASSERT_TRUE(parser.Push(Qwen(""), out.Sink()));
  EXPECT_FALSE(parser.Push("<function=", out.Sink()));
  EXPECT_EQ(out.calls.size(), 1U);
  EXPECT_FALSE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
}
TEST(ToolCalls, LengthDropsOnlyIncompleteCallNaturalCompletionFails) {
  for (const auto finish : {c::ToolFinish::kStop, c::ToolFinish::kLength}) {
    c::ToolInterpreter parser(c::QwenToolCalls(), Request(), Limits());
    Output out;
    ASSERT_TRUE(parser.Push("kept " + Qwen("") + "<function=lookup><parameter=s>cut", out.Sink()));
    EXPECT_EQ(parser.Finish(finish, out.Sink()).has_value(), finish == c::ToolFinish::kLength);
    EXPECT_EQ(out.text, "kept ");
    ASSERT_EQ(out.calls.size(), 1U);
  }
  // A required call the token allowance cuts short ends by length (no call, no
  // error); a natural end without the call fails.
  for (const auto finish : {c::ToolFinish::kStop, c::ToolFinish::kLength}) {
    c::ToolInterpreter required(c::QwenToolCalls(), Request({c::ToolChoiceKind::kRequired, {}}),
                                Limits());
    Output out;
    ASSERT_TRUE(required.Push("<function=lookup>", out.Sink()));
    EXPECT_FALSE(required.CanStop());
    EXPECT_EQ(required.Finish(finish, out.Sink()).has_value(), finish == c::ToolFinish::kLength);
    EXPECT_TRUE(out.calls.empty());
  }
  c::ToolInterpreter nothing(c::QwenToolCalls(), Request({c::ToolChoiceKind::kNamed, "lookup"}),
                             Limits());
  Output none;
  EXPECT_FALSE(nothing.CanStop());
  EXPECT_TRUE(nothing.Finish(c::ToolFinish::kLength, none.Sink()));
}
TEST(ToolCalls, FullyClosedMalformedCallsAreErrorsNotSilentlyDropped) {
  for (const auto text :
       {"<function=></function>", "<function=lookup>bad</function>",
        "<function=lookup><parameter=s>x</parameter><parameter=s>y</parameter></function>"}) {
    c::ToolInterpreter parser(c::QwenToolCalls(), Request(), Limits());
    Output out;
    EXPECT_FALSE(parser.Push(text, out.Sink()));
    EXPECT_TRUE(out.calls.empty());
    EXPECT_FALSE(parser.Finish(c::ToolFinish::kLength, out.Sink()));
  }
}
TEST(ToolCalls, InputBudgetAndCancellationAreTerminal) {
  auto limits = Limits();
  limits.max_bytes = 10;
  c::ToolInterpreter parser(c::QwenToolCalls(), Request(), limits);
  Output out;
  ASSERT_TRUE(parser.Push("12345678", out.Sink()));
  EXPECT_FALSE(parser.Push("901", out.Sink()));
  EXPECT_EQ(out.text, "12345678");
  EXPECT_FALSE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
  c::ToolInterpreter cancelled(c::QwenToolCalls(), Request(), Limits());
  EXPECT_FALSE(cancelled.Push("text", [](c::ToolEvent) { return false; }));
  EXPECT_FALSE(cancelled.Push(Qwen(""), out.Sink()));
}
TEST(ToolCalls, ResultOrderingMovesOwnedPayloadsTogetherAndToleratesMissingIds) {
  const std::array<c::ToolUsePart, 2> calls{{{.id = "a", .name = "lookup", .input_json = "{}"},
                                             {.id = "b", .name = "other", .input_json = "{}"}}};
  const std::array<c::ToolResultPart, 2> results{
      {{.tool_use_id = "b", .text = "second", .is_error = true},
       {.tool_use_id = "a", .text = "first"}}};
  auto ordered = c::OrderToolResults(calls, results);
  ASSERT_TRUE(ordered);
  EXPECT_EQ((*ordered)[0].text, "first");
  EXPECT_EQ((*ordered)[1].text, "second");
  EXPECT_TRUE((*ordered)[1].is_error);
  auto missing = results;
  missing[1].tool_use_id.clear();
  ordered = c::OrderToolResults(calls, missing);
  ASSERT_TRUE(ordered);
  EXPECT_EQ((*ordered)[0].text, "second");
  auto invalid = results;
  invalid[1].tool_use_id = "b";
  EXPECT_FALSE(c::OrderToolResults(calls, invalid));
  invalid[1].tool_use_id = "foreign";
  EXPECT_FALSE(c::OrderToolResults(calls, invalid));
}
TEST(ToolCalls, NativeTemplateRegistrationsExposeOnlyVerifiedGrammars) {
  for (const auto& format : c::NativeTemplates()) {
    if (format.name == "gemma-3")
      EXPECT_EQ(format.tool_calls, nullptr);
    else
      EXPECT_NE(format.tool_calls, nullptr) << format.name;
  }
}
TEST(ToolCalls, TextEventsNeverSplitUtf8EvenWhenInputDoes) {
  for (const auto& choice : {c::ToolChoice{}, c::ToolChoice{c::ToolChoiceKind::kNone, {}}}) {
    c::ToolInterpreter parser(c::QwenToolCalls(), Request(choice), Limits());
    std::string collected;
    auto sink = [&](c::ToolEvent event) {
      const auto* text = std::get_if<c::TextPart>(&event);
      EXPECT_NE(text, nullptr);
      if (text) {
        EXPECT_FALSE(j::FirstInvalidUtf8(text->text));
        collected += text->text;
      }
      return true;
    };
    const std::string text = "héllø 世界";
    for (const char ch : text) ASSERT_TRUE(parser.Push(std::string_view(&ch, 1), sink));
    ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, sink));
    EXPECT_EQ(collected, text);
  }
}
TEST(ToolCalls, GrammarRoundTripsActualNativeRendererCallFragments) {
  auto arguments = j::Parse(R"({"s":"\"quoted\"","n":4,"obj":{"x":[false,null]}})");
  ASSERT_TRUE(arguments);
  c::Conversation conversation;
  conversation.enable_thinking = false;
  conversation.messages = {{.role = c::Role::kUser, .content = "question"},
                           {.role = c::Role::kAssistant,
                            .content = "",
                            .tool_calls = {{.name = "lookup", .arguments = arguments->root()}}}};
  for (const auto& native : c::NativeTemplates()) {
    if (!native.tool_calls) continue;
    SCOPED_TRACE(native.name);
    const auto rendered = native.render(conversation);
    ASSERT_TRUE(rendered);
    const auto& format = *native.tool_calls;
    const auto begin = rendered->text.find(format.call_begin);
    ASSERT_NE(begin, std::string::npos);
    const auto end = rendered->text.find(format.call_end, begin);
    ASSERT_NE(end, std::string::npos);
    // Test only the assistant call fragment emitted by the renderer. The
    // interpreter's runtime contract excludes the rendered prompt itself.
    const auto call =
        std::string_view(rendered->text).substr(begin, end + format.call_end.size() - begin);
    c::ToolInterpreter parser(format, Request(), Limits());
    Output out;
    ASSERT_TRUE(parser.Push(call, out.Sink()));
    ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
    ASSERT_EQ(out.calls.size(), 1U);
    EXPECT_EQ(out.calls[0].name, "lookup");
    auto parsed = j::Parse(out.calls[0].input_json);
    ASSERT_TRUE(parsed);
    EXPECT_EQ(parsed->root().find("s")->string(), "\"quoted\"");
    EXPECT_EQ(parsed->root().find("n")->int64(), 4);
    EXPECT_EQ(parsed->root().find("obj")->find("x")->size(), 2U);
  }
}
TEST(ToolCalls, QwenRendererRawSyntaxSurvivesUnknownAndNonstrictSchemas) {
  for (const std::string value :
       {"\"unfinished quote", "{\"unfinished quote", "[\"unfinished quote"}) {
    std::string input = "{\"s\":";
    j::AppendQuoted(value, input);
    input += '}';
    auto arguments = j::Parse(input);
    ASSERT_TRUE(arguments);
    std::vector<std::string_view> schemas{
        R"({})", R"({"properties":{"s":{"type":["string","number"]}}})",
        R"({"properties":{"s":{"type":"integer"}}})", R"({"properties":{"s":{"type":"number"}}})"};
    if (value.front() == '{') schemas.push_back(R"({"properties":{"s":{"type":"array"}}})");
    if (value.front() == '[') schemas.push_back(R"({"properties":{"s":{"type":"object"}}})");
    for (const auto schema : schemas) {
      auto definitions = Definitions();
      definitions[0].parameters_json = schema;
      for (const std::string name : {"lookup", "unknown"}) {
        auto request = c::ToolRequest::Create(definitions, {}, true, Limits());
        ASSERT_TRUE(request);
        c::Conversation conversation;
        conversation.enable_thinking = false;
        conversation.messages = {{.role = c::Role::kUser, .content = "question"},
                                 {.role = c::Role::kAssistant,
                                  .content = "",
                                  .tool_calls = {{.name = name, .arguments = arguments->root()}}}};
        for (const auto& native : c::NativeTemplates()) {
          if (native.tool_calls != &c::QwenToolCalls()) continue;
          SCOPED_TRACE(native.name);
          SCOPED_TRACE(schema);
          SCOPED_TRACE(name);
          const auto rendered = native.render(conversation);
          ASSERT_TRUE(rendered);
          const auto& format = *native.tool_calls;
          const auto begin = rendered->text.find(format.call_begin);
          ASSERT_NE(begin, std::string::npos);
          const auto end = rendered->text.find(format.call_end, begin);
          ASSERT_NE(end, std::string::npos);
          const auto call =
              std::string_view(rendered->text).substr(begin, end + format.call_end.size() - begin);
          for (std::size_t split = 0; split <= call.size(); ++split) {
            SCOPED_TRACE(split);
            c::ToolInterpreter parser(format, *request, Limits());
            Output out;
            ASSERT_TRUE(parser.Push(call.substr(0, split), out.Sink()));
            ASSERT_TRUE(parser.Push(call.substr(split), out.Sink()));
            ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
            ASSERT_EQ(out.calls.size(), 1U);
            EXPECT_EQ(out.calls[0].name, name);
            auto parsed = j::Parse(out.calls[0].input_json);
            ASSERT_TRUE(parsed);
            EXPECT_EQ(parsed->root().find("s")->string(), value);
          }
        }
      }
    }
  }
}
TEST(ToolCalls, EscapedArgumentsUseFundedExpansionWithoutIncreasingRawBudget) {
  // Both ordinary escapes and six-byte control escapes grow beyond raw input.
  for (const char ch : {'\\', '\x01'}) {
    const std::string value(200, ch);
    const auto text = "<function=lookup><parameter=s>" + value + "</parameter></function>";
    auto limits = Limits();
    limits.max_bytes = text.size();
    ASSERT_TRUE(c::ToolOutputBytes(c::QwenToolCalls(), limits.max_bytes));
    c::ToolInterpreter parser(c::QwenToolCalls(), Request(), limits);
    Output out;
    ASSERT_TRUE(parser.Push(text, out.Sink()));
    ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
    ASSERT_EQ(out.calls.size(), 1U);
    EXPECT_GT(out.calls[0].input_json.size(), limits.max_bytes);
    auto parsed = j::Parse(out.calls[0].input_json);
    ASSERT_TRUE(parsed);
    EXPECT_EQ(parsed->root().find("s")->string(), value);
    c::ToolInterpreter exceeded(c::QwenToolCalls(), Request(), limits);
    Output rejected;
    EXPECT_FALSE(exceeded.Push(text + " ", rejected.Sink()));
    EXPECT_TRUE(rejected.calls.empty());
    EXPECT_FALSE(exceeded.Finish(c::ToolFinish::kLength, rejected.Sink()));
    limits.max_values = 1;
    c::ToolInterpreter values(c::QwenToolCalls(), Request(), limits);
    EXPECT_FALSE(values.Push(text, rejected.Sink()));
  }
  auto impossible = Limits();
  impossible.max_bytes = std::numeric_limits<std::size_t>::max();
  c::ToolInterpreter overflow(c::QwenToolCalls(), Request(), impossible);
  Output out;
  EXPECT_FALSE(overflow.Push("", out.Sink()));
}
TEST(ToolCalls, NormalizedDefinitionEnvelopeUsesItsFundedExpansion) {
  const std::vector<c::ToolDefinition> definitions{
      {.name = "lookup", .description = std::string(200, '\\'), .parameters_json = "{}"}};
  auto limits = Limits();
  limits.max_bytes = definitions[0].name.size() + definitions[0].description.size() +
                     definitions[0].parameters_json.size();
  ASSERT_TRUE(c::ToolRequestBytes(definitions));
  auto request = c::ToolRequest::Create(definitions, {}, true, limits);
  ASSERT_TRUE(request);
  const auto tools = request->TemplateTools();
  ASSERT_EQ(tools.size(), 1U);
  EXPECT_EQ(tools[0].find("function")->find("description")->string(), definitions[0].description);
  --limits.max_bytes;
  EXPECT_FALSE(c::ToolRequest::Create(definitions, {}, true, limits));
  ++limits.max_bytes;
  limits.max_values = 1;  // Expansion does not erase the caller's JSON structure bound.
  EXPECT_FALSE(c::ToolRequest::Create(definitions, {}, true, limits));
}
TEST(ToolCalls, PrepaymentBoundsRejectOverflowAndCoverDenseJson) {
  EXPECT_FALSE(c::ToolOutputBytes(c::QwenToolCalls(), std::numeric_limits<std::size_t>::max()));
  EXPECT_FALSE(j::ParseWorkingBytesBound(std::numeric_limits<std::size_t>::max()));
  EXPECT_TRUE(c::ToolRequestBytes(Definitions()));
  for (const std::string_view text : {"{}", "[0,0,0,0]", R"({"a":[{"b":1}],"s":"escaped\n"})"}) {
    const auto bound = j::ParseWorkingBytesBound(text.size());
    ASSERT_TRUE(bound);
    EXPECT_GE(*bound, j::ParseWorkingBytes(text));
    const auto output = c::ToolOutputBytes(c::QwenToolCalls(), text.size());
    ASSERT_TRUE(output);
    EXPECT_GE(*output, *bound);
  }
}
TEST(ToolCalls, ExplicitJsonSyntaxCannotMasqueradeAsTruncationOrAString) {
  const std::array<std::pair<c::ToolCallFormat, std::string>, 2> cases{
      {{c::ToolCallFormat{.call_begin = "<call>", .call_end = "</call>"},
        R"(<call>{"name":"lookup","arguments":{bad</call>)"},
       {c::DsmlToolCalls(),
        "<｜DSML｜invoke name=\"lookup\"><｜DSML｜parameter name=\"obj\" "
        "string=\"false\">{bad</｜DSML｜parameter></｜DSML｜invoke>"}}};
  for (const auto& [format, text] : cases) {
    c::ToolInterpreter parser(format, Request(), Limits());
    Output out;
    EXPECT_FALSE(parser.Push(text, out.Sink()));
    EXPECT_FALSE(parser.Finish(c::ToolFinish::kLength, out.Sink()));
    EXPECT_TRUE(out.calls.empty());
  }
}
}  // namespace

TEST(ToolCalls, AcceptedPauseRetainsCurrentPushSuffixAndFinalDrainExactlyOnce) {
  c::ToolInterpreter parser(c::QwenToolCalls(), Request(), Limits());
  Output out;
  std::size_t events = 0;
  const auto sink = [&](c::ToolEvent event) -> c::ToolInterpreter::Flow {
    out.Sink()(std::move(event));
    ++events;
    return c::ToolInterpreter::Flow::kPause;
  };
  ASSERT_TRUE(parser.Push("before" + Qwen("<parameter=n>7</parameter>") + "after", sink));
  EXPECT_TRUE(parser.paused());
  EXPECT_EQ(out.text, "before");
  while (parser.paused()) ASSERT_TRUE(parser.Resume(sink));
  ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, sink));
  while (parser.paused()) ASSERT_TRUE(parser.Resume(sink));
  EXPECT_EQ(out.text, "beforeafter");
  ASSERT_EQ(out.calls.size(), 1U);
  EXPECT_EQ(out.calls[0].input_json, R"({"n":7})");
  EXPECT_EQ(out.reasoning_ends, 1U);
  EXPECT_EQ(events, 4U);
  EXPECT_TRUE(parser.ended());
}

TEST(ToolCalls, CompleteCandidateCannotHideWrongSecondNameOrQuotedDelimiter) {
  const auto request = Request({c::ToolChoiceKind::kNamed, "lookup"});
  for (std::size_t split = 0; split <= std::string("<function=lookup>").size(); ++split) {
    c::ToolInterpreter parser(c::QwenToolCalls(), request, Limits());
    const std::string header = "<function=lookup>";
    ASSERT_TRUE(parser.Push(header.substr(0, split), [](c::ToolEvent) { return true; }));
    EXPECT_TRUE(
        parser.Allows(header.substr(split) + "<parameter=s></function></parameter></function>"));
    EXPECT_FALSE(parser.Allows(header.substr(split) + "</function><function=other></function>"));
  }
  c::ToolInterpreter parser(c::QwenToolCalls(), request, Limits());
  EXPECT_FALSE(parser.Allows("<tool_call><function=other>"));
  EXPECT_TRUE(
      parser.Allows("<tool_call><function=lookup><parameter=obj>{\"x\":\"</"
                    "function><function=other>\"}</parameter></function></tool_call>"));
}

TEST(ToolCalls, DeclaredReasoningEndIsRecognizedAcrossEverySplitOnlyOutsideArguments) {
  const std::string bytes = "thought</think>answer" + Qwen("<parameter=s></think></parameter>");
  for (std::size_t split = 0; split <= bytes.size(); ++split) {
    c::ToolInterpreter parser(c::QwenToolCalls(), Request(), Limits());
    parser.Reasoning(true);
    Output out;
    ASSERT_TRUE(parser.Push(bytes.substr(0, split), out.Sink()));
    ASSERT_TRUE(parser.Push(bytes.substr(split), out.Sink()));
    ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
    EXPECT_EQ(out.reasoning_ends, 1U);
    EXPECT_EQ(out.text, "thoughtanswer");
    ASSERT_EQ(out.calls.size(), 1U);
    EXPECT_EQ(out.calls[0].input_json, R"({"s":"</think>"})");
  }
}

namespace {
namespace tok = llmp::tokenizer;
struct RawTools {
  tok::TokenizerSpec spec;
  RawTools() {
    spec.pre_tokenizer = tok::PreTokenizer::kRawBpe;
    constexpr std::string_view hex = "0123456789ABCDEF";
    for (unsigned b = 0; b < 256; ++b) {
      std::string value = "<0x00>";
      value[3] = hex[b >> 4U];
      value[4] = hex[b & 15U];
      Add(value, tok::TokenKind::kByte);
    }
    for (char ch = 'a'; ch <= 'z'; ++ch) Add(std::string(1, ch));
    Add("▁");  // actual raw-BPE whitespace alphabet required by the constructor
    Add(":");
    Add("{");
    Add("}");
  }
  std::int32_t Add(std::string value, tok::TokenKind kind = tok::TokenKind::kNormal) {
    spec.tokens.push_back(std::move(value));
    spec.kinds.push_back(kind);
    return static_cast<std::int32_t>(spec.tokens.size() - 1);
  }
  std::int32_t Merge(std::string a, std::string b) {
    spec.merges.emplace_back(a, b);
    return Add(a + b);
  }
};

TEST(ToolSampling, GemmaRawCallTailAdvancesOnlyByUnchangedOrdinarySelections) {
  RawTools raw;
  const auto marker = raw.Add("<|tool_call>", tok::TokenKind::kControl);
  raw.Merge("c", "a");
  raw.Merge("ca", "l");
  const auto call = raw.Merge("cal", "l");
  const auto colon = std::ranges::find(raw.spec.tokens, ":") - raw.spec.tokens.begin();
  auto tokenizer = tok::Tokenizer::Create(std::move(raw.spec));
  ASSERT_TRUE(tokenizer) << tokenizer.error().ToString();
  c::ToolSampling sampling(*tokenizer, c::GemmaToolCalls(),
                           Request({c::ToolChoiceKind::kRequired, {}}), Limits(), false, {});
  sampling.Budget(64, 64);
  // After the marker, "call" is the held tail's only candidate (a shorter
  // prefix has no canonical cover): sampling could choose nothing else, so
  // it joins the marker's span as a certain token.
  auto after = sampling;
  ASSERT_TRUE(after.Accept(marker));
  std::vector<float> row(tokenizer->size(), 0), scratch;
  const auto masked = after.Mask(row, scratch);
  EXPECT_TRUE(std::isfinite(masked[static_cast<std::size_t>(call)]));
  EXPECT_FALSE(std::isfinite(masked[static_cast<std::size_t>(colon)]));
  EXPECT_EQ(std::ranges::count_if(masked, [](float v) { return std::isfinite(v); }), 1);
  auto ordinary = after.Plan(call);
  ASSERT_TRUE(ordinary);
  EXPECT_EQ(ordinary->kind, c::ToolSampling::Selection::Kind::kOrdinarySelected);
  EXPECT_EQ(ordinary->tokens, (std::vector<std::int32_t>{call}));
  auto first = sampling.Plan(marker);
  ASSERT_TRUE(first);
  EXPECT_EQ(first->kind, c::ToolSampling::Selection::Kind::kStableSpan);
  EXPECT_EQ(first->tokens, (std::vector<std::int32_t>{marker, call}));
  ASSERT_TRUE(sampling.Accept(marker));
  EXPECT_TRUE(sampling.certain().empty());
  ASSERT_TRUE(sampling.Accept(call));
  auto punctuation = sampling.Plan(static_cast<std::int32_t>(colon));
  ASSERT_TRUE(punctuation);
  EXPECT_EQ(punctuation->kind, c::ToolSampling::Selection::Kind::kOrdinarySelected);
  ASSERT_TRUE(sampling.Accept(static_cast<std::int32_t>(colon)));
  EXPECT_TRUE(sampling.certain().empty());
}

TEST(ToolSampling, FutureCrossingMergeDoesNotTurnOrdinaryRawTailIntoCertainIds) {
  RawTools raw;
  const auto bc = raw.Merge("b", "c");  // higher priority than ab
  const auto ab = raw.Merge("a", "b");
  auto tokenizer = tok::Tokenizer::Create(std::move(raw.spec));
  ASSERT_TRUE(tokenizer) << tokenizer.error().ToString();
  std::vector<std::int32_t> future;
  ASSERT_TRUE(tokenizer->Encode("abc", {}, future));
  ASSERT_EQ(future.size(), 2U);
  EXPECT_EQ(future.back(), bc);
  EXPECT_NE(future.front(), ab);
  auto format = c::GemmaToolCalls();
  format.call_begin = "ab";
  c::ToolSampling sampling(*tokenizer, format, Request({c::ToolChoiceKind::kRequired, {}}),
                           Limits(), false, {});
  sampling.Budget(64, 64);
  auto selected = sampling.Plan(ab);
  ASSERT_TRUE(selected);
  EXPECT_EQ(selected->kind, c::ToolSampling::Selection::Kind::kOrdinarySelected);
  EXPECT_EQ(selected->tokens, (std::vector<std::int32_t>{ab}));
  EXPECT_TRUE(sampling.certain().empty());
}
TEST(ToolSampling, OnlyActualTerminalsAreBlockedUntilAnOpenCallCompletes) {
  for (const auto& choice : {c::ToolChoice{c::ToolChoiceKind::kAuto, {}},
                             c::ToolChoice{c::ToolChoiceKind::kRequired, {}},
                             c::ToolChoice{c::ToolChoiceKind::kNamed, "lookup"}}) {
    RawTools raw;
    const auto eos = raw.Add("<eos>", tok::TokenKind::kControl);
    const auto other = raw.Add("<hidden>", tok::TokenKind::kControl);
    auto tokenizer = tok::Tokenizer::Create(std::move(raw.spec));
    ASSERT_TRUE(tokenizer);
    const std::array terminals{eos};
    c::ToolSampling sampling(*tokenizer, c::QwenToolCalls(), Request(choice), Limits(), false,
                             terminals);
    sampling.Budget(256, 256);
    std::vector<float> row(tokenizer->size(), 0), scratch;
    EXPECT_EQ(std::isfinite(sampling.Mask(row, scratch)[static_cast<std::size_t>(eos)]),
              choice.kind == c::ToolChoiceKind::kAuto);
    for (const char ch : std::string("<tool_call><function=lookup><parameter=s>cut"))
      ASSERT_TRUE(sampling.Accept(static_cast<unsigned char>(ch)));
    const auto masked = sampling.Mask(row, scratch);
    EXPECT_FALSE(std::isfinite(masked[static_cast<std::size_t>(eos)]));
    EXPECT_TRUE(std::isfinite(masked[static_cast<std::size_t>(other)]));
    // Unconstrained auto masks the terminal but never refuses a token itself.
    const bool refuses = choice.kind != c::ToolChoiceKind::kAuto;
    EXPECT_EQ(sampling.Plan(eos).has_value(), !refuses);
    auto rejected = sampling;
    EXPECT_EQ(rejected.Accept(eos).has_value(), !refuses);
    EXPECT_EQ(rejected.refused(), refuses);
    for (const char ch : std::string("</parameter></invoke>"))
      ASSERT_TRUE(sampling.Accept(static_cast<unsigned char>(ch)));
    EXPECT_TRUE(std::isfinite(sampling.Mask(row, scratch)[static_cast<std::size_t>(eos)]));
    EXPECT_TRUE(sampling.Plan(eos));
    EXPECT_TRUE(sampling.Accept(eos));
  }
}
TEST(ToolSampling, ReasoningBoundaryAndExactRouteMarkerContinueButRealEosWins) {
  RawTools raw;
  const auto eos = raw.Add("<eos>", tok::TokenKind::kControl);
  const auto reasoning = raw.Add("</think>", tok::TokenKind::kControl);
  const auto opener = raw.Add("<|tool_call>", tok::TokenKind::kControl);
  auto tokenizer = tok::Tokenizer::Create(std::move(raw.spec));
  ASSERT_TRUE(tokenizer);
  const std::array terminals{eos, reasoning};
  c::ToolSampling thinking(*tokenizer, c::QwenToolCalls(),
                           Request({c::ToolChoiceKind::kRequired, {}}), Limits(), true, terminals);
  thinking.Budget(256, 256);
  std::vector<float> row(tokenizer->size(), 0), scratch;
  const auto masked = thinking.Mask(row, scratch);
  EXPECT_FALSE(std::isfinite(masked[static_cast<std::size_t>(eos)]));
  EXPECT_TRUE(std::isfinite(masked[static_cast<std::size_t>(reasoning)]));
  EXPECT_TRUE(thinking.Plan(reasoning));
  EXPECT_TRUE(thinking.Accept(reasoning));
  const std::array route{opener};
  c::ToolSampling gemma(*tokenizer, c::GemmaToolCalls(),
                        Request({c::ToolChoiceKind::kRequired, {}}), Limits(), false,
                        std::span<const std::int32_t>{}, route);
  gemma.Budget(256, 256);
  EXPECT_TRUE(gemma.ContinuesRouteStop(opener));
  EXPECT_FALSE(gemma.ContinuesRouteStop(eos));
  EXPECT_TRUE(std::isfinite(gemma.Mask(row, scratch)[static_cast<std::size_t>(opener)]));
  c::ToolSampling real_eos(*tokenizer, c::GemmaToolCalls(),
                           Request({c::ToolChoiceKind::kRequired, {}}), Limits(), false, route,
                           route);
  real_eos.Budget(256, 256);
  EXPECT_FALSE(std::isfinite(real_eos.Mask(row, scratch)[static_cast<std::size_t>(opener)]));
  EXPECT_FALSE(real_eos.Plan(opener));
  EXPECT_FALSE(real_eos.Accept(opener));
}
TEST(ToolSampling, DeclaredAliasControlTokensReachBothSamplingAndOutputParsers) {
  RawTools raw;
  const auto header = raw.Add("<parameter name=\"", tok::TokenKind::kControl);
  const auto name_end = raw.Add("\">", tok::TokenKind::kControl);
  const auto parameter_end = raw.Add("</parameter>", tok::TokenKind::kControl);
  const auto call_end = raw.Add("</invoke>", tok::TokenKind::kControl);
  const auto eos = raw.Add("<eos>", tok::TokenKind::kControl);
  auto tokenizer = tok::Tokenizer::Create(std::move(raw.spec));
  ASSERT_TRUE(tokenizer);
  const auto request = Request({c::ToolChoiceKind::kNamed, "lookup"});
  const std::array terminals{eos};
  c::ToolSampling sampling(*tokenizer, c::QwenToolCalls(), request, Limits(), false, terminals);
  c::ToolInterpreter parser(c::QwenToolCalls(), request, Limits());
  sampling.Budget(256, 256);
  Output output;
  for (const char ch : std::string("<tool_call><function=lookup>")) {
    ASSERT_TRUE(sampling.Accept(static_cast<unsigned char>(ch)));
    ASSERT_TRUE(parser.Push(std::string_view(&ch, 1), output.Sink()));
  }
  const std::array<std::int32_t, 6> suffix{header, 's', name_end, 'x', parameter_end, call_end};
  std::vector<float> row(tokenizer->size(), 0), scratch;
  for (const auto token : suffix) {
    if (token >= 256) EXPECT_TRUE(sampling.Preserves(token));
    EXPECT_TRUE(std::isfinite(sampling.Mask(row, scratch)[static_cast<std::size_t>(token)]));
    ASSERT_TRUE(sampling.Plan(token));
    ASSERT_TRUE(sampling.Accept(token));
    std::string piece;
    ASSERT_TRUE(tokenizer->Decode(std::span(&token, 1), {.control_tokens = true}, piece));
    ASSERT_TRUE(parser.Push(piece, output.Sink()));
  }
  ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, output.Sink()));
  ASSERT_EQ(output.calls.size(), 1U);
  EXPECT_EQ(output.calls[0].input_json, R"({"s":"x"})");
  EXPECT_TRUE(sampling.Plan(eos));
  EXPECT_TRUE(sampling.Accept(eos));
}
TEST(ToolSampling, BareJsonAutoOrdinaryOpenBraceCanEndButRecognizedPartialCallCannot) {
  RawTools raw;
  const auto eos = raw.Add("<eos>", tok::TokenKind::kControl);
  auto tokenizer = tok::Tokenizer::Create(std::move(raw.spec));
  ASSERT_TRUE(tokenizer);
  for (const auto text : {"Use { to open a block", "{\"name\":\"ordinary\",\"x\":",
                          "{\"name\":\"lookup\",\"parameters\":{"}) {
    const bool ordinary = std::string_view(text).find("lookup") == std::string_view::npos;
    const std::array terminals{eos};
    c::ToolSampling sampling(*tokenizer, c::JsonToolCalls(), Request(), Limits(), false, terminals);
    sampling.Budget(256, 256);
    c::ToolInterpreter parser(c::JsonToolCalls(), Request(), Limits());
    Output output;
    for (const char ch : std::string(text))
      ASSERT_TRUE(sampling.Accept(static_cast<unsigned char>(ch)));
    ASSERT_TRUE(parser.Push(text, output.Sink()));
    EXPECT_EQ(parser.CanStop(), ordinary);
    std::vector<float> row(tokenizer->size(), 0), scratch;
    EXPECT_EQ(std::isfinite(sampling.Mask(row, scratch)[static_cast<std::size_t>(eos)]), ordinary);
    EXPECT_TRUE(sampling.Plan(eos));  // auto: masked, never refused
    EXPECT_FALSE(sampling.refused());
    EXPECT_EQ(parser.Finish(c::ToolFinish::kStop, output.Sink()).has_value(), ordinary);
    if (ordinary) EXPECT_EQ(output.text, text);
  }
}
}  // namespace

namespace {
TEST(ToolCalls, BareJsonEnvelopeKeepsKeyOrderEscapesAndOrdinaryJsonAcrossEverySplit) {
  // Only a leading object (after whitespace), or one right after a call, is
  // a candidate (B7). JSON in prose stays text whatever its keys.
  const std::string call =
      R"({"parameters":{"s":"} { \"name\": \"other\""}, "na\u006de":"unknown"})";
  const std::string leading = " \n" + call + " " + call + " after {\"name\":\"lookup\"}";
  const std::string prose = "before {\"answer\":42} " + call + " after";
  for (const bool is_prose : {false, true}) {
    const auto& text = is_prose ? prose : leading;
    for (std::size_t split = 0; split <= text.size(); ++split) {
      c::ToolInterpreter parser(c::JsonToolCalls(), Request(), Limits());
      Output output;
      ASSERT_TRUE(parser.Push(std::string_view(text).substr(0, split), output.Sink()));
      ASSERT_TRUE(parser.Push(std::string_view(text).substr(split), output.Sink()));
      ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, output.Sink()));
      if (is_prose) {
        EXPECT_TRUE(output.calls.empty());
        EXPECT_EQ(output.text, prose);
        continue;
      }
      ASSERT_EQ(output.calls.size(), 2U);
      EXPECT_EQ(output.calls[0].name, "unknown");
      EXPECT_EQ(output.calls[1].name, "unknown");
      EXPECT_EQ(output.text, " \n  after {\"name\":\"lookup\"}");
    }
  }
}
TEST(ToolCalls, BareJsonNameConstraintChecksEveryCompleteTokenIncludingSecondCall) {
  const auto request = Request({c::ToolChoiceKind::kNamed, "lookup"});
  const std::string good = R"({"parameters":{"s":"other"},"name":"lookup"})";
  const std::string bad = R"({"parameters":{},"name":"other"})";
  for (std::size_t split = 0; split <= bad.size(); ++split) {
    c::ToolInterpreter parser(c::JsonToolCalls(), request, Limits());
    if (!parser.Allows(std::string_view(bad).substr(0, split))) continue;
    ASSERT_TRUE(
        parser.Push(std::string_view(bad).substr(0, split), [](c::ToolEvent) { return true; }));
    EXPECT_FALSE(parser.Allows(std::string_view(bad).substr(split)));
  }
  c::ToolInterpreter parser(c::JsonToolCalls(), request, Limits());
  EXPECT_TRUE(parser.Allows(good));
  EXPECT_FALSE(parser.Allows(good + bad));
}
TEST(ToolCalls, BareJsonIncompleteAnswerIsRetainedButTruncatedCallIsDropped) {
  for (const auto finish : {c::ToolFinish::kStop, c::ToolFinish::kLength}) {
    c::ToolInterpreter answer(c::JsonToolCalls(), Request(), Limits());
    Output plain;
    ASSERT_TRUE(answer.Push(R"({"answer":"unfinished)", plain.Sink()));
    ASSERT_TRUE(answer.Finish(finish, plain.Sink()));
    EXPECT_EQ(plain.text, R"({"answer":"unfinished)");
    c::ToolInterpreter call(c::JsonToolCalls(), Request(), Limits());
    Output tool;
    ASSERT_TRUE(call.Push(R"({"name":"lookup","parameters":{"s":"unfinished)", tool.Sink()));
    EXPECT_EQ(call.Finish(finish, tool.Sink()).has_value(), finish == c::ToolFinish::kLength);
    EXPECT_TRUE(tool.text.empty());
    EXPECT_TRUE(tool.calls.empty());
  }
  // Auto: a leading object that does not parse as a call is answer text (B7);
  // required and named refuse it.
  const std::string malformed_text = R"({"name":"lookup","parameters":nope})";
  c::ToolInterpreter malformed(c::JsonToolCalls(), Request(), Limits());
  Output output;
  ASSERT_TRUE(malformed.Push(malformed_text, output.Sink()));
  ASSERT_TRUE(malformed.Finish(c::ToolFinish::kStop, output.Sink()));
  EXPECT_TRUE(output.calls.empty());
  EXPECT_EQ(output.text, malformed_text);
  c::ToolInterpreter required(c::JsonToolCalls(), Request({c::ToolChoiceKind::kRequired, {}}),
                              Limits());
  EXPECT_FALSE(required.Push(malformed_text, output.Sink()));
}
}  // namespace

namespace {
// Frozen e0338017 envelope projection, independent of the incremental cursor.
bool Space(char ch) { return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n'; }
bool PrefixOf(std::string_view prefix, std::string_view text) { return text.starts_with(prefix); }
std::string_view Strip(std::string_view text) {
  while (!text.empty() && Space(text.front())) text.remove_prefix(1);
  while (!text.empty() && Space(text.back())) text.remove_suffix(1);
  return text;
}
struct DelimiterScan {
  std::size_t at = 0;
  std::vector<char> nesting;
  bool quoted = false, escaped = false;
};
std::optional<std::size_t> Outside(std::string_view text, std::string_view needle,
                                   std::string_view quote, DelimiterScan& scan,
                                   std::string_view second = {}, std::string_view third = {},
                                   bool structured = true) {
  while (scan.at < text.size()) {
    const auto rest = text.substr(scan.at);
    const auto boundary = [&](std::string_view token) {
      if (token.empty() || !rest.starts_with(token)) return false;
      // An XML-like boundary outside a quoted string closes a malformed JSON
      // value too: unclosed braces must not turn a fully closed bad call into
      // a length-truncated call that would silently disappear.
      return scan.nesting.empty() ||
             (token.front() != '}' && token.front() != ']' && token.front() != ',');
    };
    if (!scan.quoted && (boundary(needle) || boundary(second) || boundary(third))) return scan.at;
    if (scan.quoted) {
      if (quote == "\"" && !scan.escaped && rest.front() == '\\') {
        scan.escaped = true;
        ++scan.at;
        continue;
      }
      if (!scan.escaped && rest.starts_with(quote)) {
        scan.quoted = false;
        scan.at += quote.size();
        continue;
      }
      if (!scan.escaped && rest.size() < quote.size() && PrefixOf(rest, quote)) return {};
      scan.escaped = false;
    } else {
      if (structured && rest.starts_with(quote)) {
        scan.quoted = true;
        scan.at += quote.size();
        continue;
      }
      if ((structured && rest.size() < quote.size() && PrefixOf(rest, quote)) ||
          (rest.size() < needle.size() && PrefixOf(rest, needle)) ||
          (rest.size() < second.size() && PrefixOf(rest, second)) ||
          (rest.size() < third.size() && PrefixOf(rest, third)))
        return {};
      const char c = rest.front();
      if (structured && (c == '{' || c == '[')) scan.nesting.push_back(c);
      if ((c == '}' || c == ']') && !scan.nesting.empty()) scan.nesting.pop_back();
    }
    ++scan.at;
  }
  return {};
}

struct EnvelopeInfo {
  bool name = false, arguments = false, allowed = false;
  bool stopped = false;  // not an object with string keys: answer text (B7)
};
// Scan top-level envelope keys without copying argument payloads. Both the
// output interpreter and vocabulary probes use this same lexical projection;
// full JSON validation occurs once when an accepted call closes.
EnvelopeInfo OriginalEnvelope(std::string_view text, const c::ToolCallFormat& format,
                              const c::ToolRequest& request) {
  EnvelopeInfo info;
  std::size_t at = 0;
  while (at < text.size()) {
    while (at < text.size() && (Space(text[at]) || text[at] == ',')) ++at;
    if (at == text.size()) break;
    if (text[at] != '"') {
      info.stopped = true;
      break;
    }
    const auto key_start = at++;
    bool escaped = false;
    while (at < text.size()) {
      const char ch = text[at++];
      if (!escaped && ch == '"') break;
      if (!escaped && ch == '\\')
        escaped = true;
      else
        escaped = false;
    }
    if (at > text.size() || text[at - 1] != '"') break;
    std::string key;
    if (at - key_start <= 6 * std::max(format.name_key.size(), format.arguments_key.size()) + 2) {
      const auto bytes = static_cast<std::string>(text.substr(key_start, at - key_start));
      auto parsed = j::Parse(bytes, {.max_bytes = bytes.size(),
                                     .max_depth = bytes.size(),
                                     .max_values = bytes.size(),
                                     .max_string_bytes = bytes.size()});
      if (parsed && parsed->root().is_string()) key = parsed->root().string();
    }
    while (at < text.size() && Space(text[at])) ++at;
    if (at == text.size()) break;
    if (text[at++] != ':') {
      info.stopped = true;
      break;
    }
    while (at < text.size() && Space(text[at])) ++at;
    if (at == text.size()) break;
    const auto value = at;
    DelimiterScan scan;
    const auto end = Outside(text.substr(value), ",", "\"", scan);
    at = end ? value + *end : text.size();
    if (key == format.arguments_key) info.arguments = true;
    if (key == format.name_key) {
      info.name = true;
      // The entire name, including JSON escapes, is checked before any token
      // containing its closing quote can be chosen/kept. Other fields may come
      // first, and whitespace/key order are ordinary JSON semantics.
      auto encoded = Strip(text.substr(value, at - value));
      // (One fix to the frozen projection: a string still open, even one
      // whose last byte is a quote, is an open name, not a complete invalid one.)
      if (!scan.quoted && encoded.size() >= 2 && encoded.front() == '"' && encoded.back() == '"' &&
          encoded.size() <= 6 * request.NameBytes() + 2) {
        const auto bytes = static_cast<std::string>(encoded);
        auto parsed = j::Parse(bytes, {.max_bytes = bytes.size(),
                                       .max_depth = bytes.size(),
                                       .max_values = bytes.size(),
                                       .max_string_bytes = bytes.size()});
        if (parsed && parsed->root().is_string()) {
          const auto name = parsed->root().string();
          info.allowed = request.choice().kind == c::ToolChoiceKind::kNamed
                             ? name == request.choice().name
                             : request.Declared(name);
        }
      } else if (!end) {
        // An unfinished name is still a viable prefix; final closure must
        // authenticate a complete name. No minimum-completion grammar here.
        info.name = false;
      }
    }
    if (!end) break;
    ++at;
  }
  return info;
}

TEST(ToolCalls, IncrementalEnvelopeMatchesOriginalAtEveryHostilePrefix) {
  const std::vector<std::string> bodies{
      R"("parameters":{"s":"a\\\"b","xs":[{},[],{"n":1}]},"na\u006de":"lookup"   )",
      R"("name":"lookup","name":"unknown","parameters":{)",
      R"("name":"lookup","name":nope,"parameters":{)",
      R"("name":"unknown","name":"lookup","name":"unfinished)",
      R"("name":"lookup","name":"bad\q","parameters":{)",
      R"("parameters":,"name":null, "name":"lookup"x)",
      R"("parameters":{},"name":"lookup",not_a_key,"name":"unknown")",
      R"("na\u006de":"look\u0075p","parameters":{"s":"},\"name\":\"unknown\""})",
      R"("name\"":"ignored","parameters":{},"name":"unknown")",
      "\"" + std::string(1024, 'x') + "\":\"ignored\",\"name\":\"lookup\"",
      "\"parameters\":{\"s\":\"" + std::string(4096, 'x')};
  const auto auto_request = Request();
  const auto named_request = Request({c::ToolChoiceKind::kNamed, "lookup"});
  for (const auto& body : bodies) {
    c::ToolInterpreter incremental(c::JsonToolCalls(), auto_request, Limits());
    c::ToolInterpreter named(c::JsonToolCalls(), named_request, Limits());
    const auto sink = [](c::ToolEvent) { return true; };
    ASSERT_TRUE(incremental.Push("{", sink));
    ASSERT_TRUE(named.Push("{", sink));
    bool named_open = true;
    for (std::size_t size = 0; size <= body.size(); ++size) {
      const auto prefix = std::string_view(body).substr(0, size);
      const auto ordinary = OriginalEnvelope(prefix, c::JsonToolCalls(), auto_request);
      // A body that stops being an object is answer text at once (B7).
      const bool can_stop =
          ordinary.stopped || (!(ordinary.name && ordinary.arguments) && !ordinary.allowed);
      EXPECT_EQ(incremental.CanStop(), can_stop) << prefix;
      if (size == body.size()) break;
      const auto next = std::string_view(body).substr(size, 1);
      if (named_open) {
        // The named grammar is at least the frozen projection's (it also
        // checks the open name as a prefix), and the parser agrees with it.
        const auto future = OriginalEnvelope(std::string_view(body).substr(0, size + 1),
                                             c::JsonToolCalls(), named_request);
        const bool allowed = named.Allows(next);
        if (!(!future.name || future.allowed)) EXPECT_FALSE(allowed) << prefix << next;
        auto copy = named;
        EXPECT_EQ(copy.Push(next, sink).has_value(), allowed) << prefix << next;
        named_open = allowed && named.Push(next, sink).has_value();
      }
      ASSERT_TRUE(incremental.Push(next, sink));
    }
  }
}

TEST(ToolCalls, IncrementalEnvelopeCopiesKeepIndependentProvisionalNamesAndRollback) {
  const std::string prefix = R"({"parameters":{"s":"value"},"name":"look)";
  c::ToolInterpreter original(c::JsonToolCalls(), Request(), Limits());
  Output output;
  ASSERT_TRUE(original.Push(prefix, output.Sink()));
  EXPECT_TRUE(original.CanStop());
  auto accepted = original;
  auto rejected = original;
  Output good, bad;
  ASSERT_TRUE(accepted.Push("up\"", good.Sink()));
  ASSERT_TRUE(rejected.Push("else\"", bad.Sink()));
  EXPECT_FALSE(accepted.CanStop());
  EXPECT_FALSE(rejected.CanStop());  // both fields authenticate a call, even an undeclared name
  EXPECT_TRUE(original.CanStop());
  EXPECT_TRUE(original.Allows("up\"}"));
  ASSERT_TRUE(accepted.Push("}", good.Sink()));
  ASSERT_TRUE(accepted.Finish(c::ToolFinish::kStop, good.Sink()));
  ASSERT_EQ(good.calls.size(), 1U);
  EXPECT_EQ(good.calls[0].name, "lookup");
  ASSERT_TRUE(original.Finish(c::ToolFinish::kStop, output.Sink()));
  EXPECT_EQ(output.text, prefix);
}

TEST(ToolCalls, PausedBareEnvelopeRetainsWholePendingAndFirstBodyProjections) {
  for (const std::string close : {"}", "}\n", "</call>"}) {
    for (const bool second : {false, true}) {
      const std::string suffix =
          second ? R"( {"name":"other","parameters":{})" + close : " trailing answer";
      auto format = c::JsonToolCalls();
      format.opener_ends_reasoning = true;
      format.call_end = close;
      const std::string input = R"({"name":"lookup","parameters":{})" + close + suffix;
      c::ToolInterpreter parser(format, Request(), Limits());
      Output output;
      ASSERT_TRUE(parser.Push(input, [&](c::ToolEvent event) {
        EXPECT_TRUE(std::holds_alternative<c::ToolReasoningEnd>(event));
        return c::ToolInterpreter::Flow::kPause;
      }));
      ASSERT_TRUE(parser.paused());
      // CanStop is Finish(kStop)'s own decision: every buffered call completes.
      EXPECT_TRUE(parser.CanStop());
      EXPECT_TRUE(parser.Allows({}));
      auto speculative = parser;
      EXPECT_TRUE(speculative.Allows(" more"));
      ASSERT_TRUE(speculative.Finish(c::ToolFinish::kStop, output.Sink()));
      EXPECT_TRUE(speculative.paused());
      ASSERT_TRUE(speculative.Resume(output.Sink()));
      EXPECT_TRUE(speculative.ended());
      ASSERT_EQ(output.calls.size(), second ? 2U : 1U);
      EXPECT_EQ(output.calls.front().name, "lookup");
      EXPECT_TRUE(parser.paused());
      Output resumed;
      ASSERT_TRUE(parser.Resume(resumed.Sink()));
      EXPECT_TRUE(parser.CanStop());
      EXPECT_TRUE(parser.Allows(" more"));
      ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, resumed.Sink()));
      EXPECT_EQ(resumed.calls.size(), output.calls.size());
      EXPECT_EQ(resumed.text, output.text);
    }
  }
}

}  // namespace

namespace {
TEST(ToolCalls, IncrementalEnvelopeHoldsEverySplitOfDeclaredClosingDelimiter) {
  for (const std::string close : {"}\n", "END", "</call>"}) {
    auto format = c::JsonToolCalls();
    format.call_end = close;
    const std::string body = R"({"parameters":{"s":"value"},"name":"lookup")";
    for (std::size_t split = 0; split < close.size(); ++split) {
      c::ToolInterpreter parser(format, Request(), Limits());
      c::ToolInterpreter named(format, Request({c::ToolChoiceKind::kNamed, "lookup"}), Limits());
      Output output, named_output;
      ASSERT_TRUE(parser.Push(body + close.substr(0, split), output.Sink()));
      ASSERT_TRUE(named.Push(body + close.substr(0, split), named_output.Sink()));
      const auto suffix = std::string_view(close).substr(split);
      EXPECT_TRUE(parser.Allows(suffix)) << close << split;
      EXPECT_TRUE(named.Allows(suffix)) << close << split;
      ASSERT_TRUE(parser.Push(suffix, output.Sink()));
      ASSERT_TRUE(named.Push(suffix, named_output.Sink()));
      ASSERT_EQ(output.calls.size(), 1U) << close << split;
      ASSERT_EQ(named_output.calls.size(), 1U) << close << split;
      EXPECT_EQ(output.calls.front().name, "lookup");
      ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, output.Sink()));
    }
  }
}

TEST(ToolCalls, ReasoningBlocksOpenersUnlessOpenerEndsReasoning) {
  auto format = c::GemmaToolCalls();
  format.reasoning_end = "<channel|>";
  ASSERT_FALSE(format.opener_ends_reasoning);
  const auto named = Request({c::ToolChoiceKind::kNamed, "lookup"});
  c::ToolInterpreter parser(format, named, Limits());
  parser.Reasoning(true);
  // While reasoning is active and opener_ends_reasoning is false, tool call markers
  // in reasoning text are ordinary text rather than tool calls.
  EXPECT_TRUE(parser.Allows("<|tool_call>call:other{}<tool_call|>"));
  Output out;
  ASSERT_TRUE(
      parser.Push("thinking <|tool_call>call:other{}<tool_call|> done<channel|>"
                  "<|tool_call>call:lookup{n:1}<tool_call|>",
                  out.Sink()));
  ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
  EXPECT_EQ(out.reasoning_ends, 1U);
  EXPECT_EQ(out.text, "thinking <|tool_call>call:other{}<tool_call|> done");
  ASSERT_EQ(out.calls.size(), 1U);
  EXPECT_EQ(out.calls[0].name, "lookup");
  EXPECT_EQ(out.calls[0].input_json, R"({"n":1})");

  // Once reasoning has ended, undeclared/wrong-name calls are rejected by Allows.
  c::ToolInterpreter after_reasoning(format, named, Limits());
  after_reasoning.Reasoning(true);
  Output after_out;
  ASSERT_TRUE(after_reasoning.Push("thought<channel|>", after_out.Sink()));
  EXPECT_FALSE(after_reasoning.Allows("<|tool_call>call:other{}"));
  EXPECT_TRUE(after_reasoning.Allows("<|tool_call>call:lookup{}"));
}

TEST(ToolSampling, SpontaneousOpenerDuringWaitingRespectsOpenerEndsReasoningAndForcesSuffix) {
  {
    RawTools raw;
    const auto open_tok = raw.Add("<tool_call>", tok::TokenKind::kControl);
    raw.Add("</think>", tok::TokenKind::kControl);
    auto tokenizer = tok::Tokenizer::Create(std::move(raw.spec));
    ASSERT_TRUE(tokenizer) << tokenizer.error().ToString();
    c::ToolSampling sampling(*tokenizer, c::QwenToolCalls(),
                             Request({c::ToolChoiceKind::kNamed, "lookup"}), Limits(), true, {});
    sampling.Budget(128, 128);
    // Spontaneous <tool_call> during reasoning ends waiting and leaves "<function=lookup>"
    // still forced rather than marking the entire prefix as already forced.
    ASSERT_TRUE(sampling.Accept(open_tok));
    std::vector<float> row(tokenizer->size(), 0), scratch;
    const auto masked = sampling.Mask(row, scratch);
    EXPECT_TRUE(std::isfinite(masked[static_cast<std::size_t>('<')]));
    EXPECT_FALSE(std::isfinite(masked[static_cast<std::size_t>('x')]));
  }
  {
    RawTools raw;
    const auto open_tok = raw.Add("<|tool_call>", tok::TokenKind::kControl);
    const auto end_tok = raw.Add("<channel|>", tok::TokenKind::kControl);
    auto tokenizer = tok::Tokenizer::Create(std::move(raw.spec));
    ASSERT_TRUE(tokenizer) << tokenizer.error().ToString();
    auto format = c::GemmaToolCalls();
    format.reasoning_end = "<channel|>";
    c::ToolSampling sampling(*tokenizer, format, Request({c::ToolChoiceKind::kNamed, "lookup"}),
                             Limits(), true, {});
    sampling.Budget(128, 128);
    // Because opener_ends_reasoning is false for Gemma, <|tool_call> during reasoning
    // is ordinary reasoning text and does not satisfy or trigger the post-reasoning prefix.
    ASSERT_TRUE(sampling.Accept(open_tok));
    std::vector<float> row(tokenizer->size(), 0), scratch;
    const auto during_reasoning = sampling.Mask(row, scratch);
    EXPECT_TRUE(std::isfinite(during_reasoning[static_cast<std::size_t>('x')]));
    ASSERT_TRUE(sampling.Accept(end_tok));
    const auto after_reasoning = sampling.Mask(row, scratch);
    EXPECT_TRUE(std::isfinite(after_reasoning[static_cast<std::size_t>(open_tok)]));
    EXPECT_FALSE(std::isfinite(after_reasoning[static_cast<std::size_t>('x')]));
  }
}

TEST(ToolCalls, BlockBoundariesRequireOpenBlockAndAtLeastOneCall) {
  // Stray block_end outside a block is ordinary text.
  {
    c::ToolInterpreter parser(c::QwenToolCalls(), Request(), Limits());
    Output out;
    EXPECT_TRUE(parser.Allows("hello </tool_call> world"));
    ASSERT_TRUE(parser.Push("hello </tool_call> world", out.Sink()));
    ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
    EXPECT_EQ(out.text, "hello </tool_call> world");
    EXPECT_TRUE(out.calls.empty());
  }
  // Empty block, nested block opener, and non-whitespace inside a block are rejected.
  for (const std::string_view bad : {"<tool_call></tool_call>", "<tool_call>\n</tool_call>",
                                     "<tool_call>\n<tool_call>", "<tool_call>hello"}) {
    c::ToolInterpreter parser(c::QwenToolCalls(), Request(), Limits());
    EXPECT_FALSE(parser.Allows(bad)) << bad;
    Output out;
    EXPECT_FALSE(parser.Push(bad, out.Sink())) << bad;
  }
}

TEST(ToolCalls, ObjectNotationAllowsValidPrefixesAndRejectsMalformedArgumentsDuringSampling) {
  c::ToolInterpreter parser(c::GemmaToolCalls(), Request(), Limits());
  Output out;
  ASSERT_TRUE(parser.Push("<|tool_call>call:lookup{", out.Sink()));
  for (const std::string_view valid :
       {"}", "s:<|\"|>hi", "s:<|\"|>hi<|\"|>,n:-12", "obj:{a:[true,null,1.5e-2]}",
        "s:<|\"|>hi<|\"|>}<tool_call|>"}) {
    EXPECT_TRUE(parser.Allows(valid)) << valid;
  }
  for (const std::string_view invalid :
       {":1", "s:\"hi\"", "s:truX", "s:01", "s:--1", "s:1,}", "s:1,]", "s:1,,"}) {
    EXPECT_FALSE(parser.Allows(invalid)) << invalid;
  }

  RawTools raw;
  auto tokenizer = tok::Tokenizer::Create(std::move(raw.spec));
  ASSERT_TRUE(tokenizer) << tokenizer.error().ToString();
  // Required: the constrained mask applies the grammar (auto applies it
  // only after a first call, to refuse a second without parallel calls).
  c::ToolSampling sampling(*tokenizer, c::GemmaToolCalls(),
                           Request({c::ToolChoiceKind::kRequired, {}}), Limits(), false, {});
  sampling.Budget(128, 128);
  for (const char ch : std::string("<|tool_call>call:lookup{"))
    ASSERT_TRUE(sampling.Accept(static_cast<unsigned char>(ch)));
  std::vector<float> row(tokenizer->size(), 0), scratch;
  const auto at_key = sampling.Mask(row, scratch);
  const auto colon = static_cast<std::size_t>(*tokenizer->Find(":"));
  const auto rbrace = static_cast<std::size_t>(*tokenizer->Find("}"));
  const auto n_tok = static_cast<std::size_t>(*tokenizer->Find("n"));
  EXPECT_FALSE(std::isfinite(at_key[colon]));
  EXPECT_TRUE(std::isfinite(at_key[rbrace]));
  EXPECT_TRUE(std::isfinite(at_key[n_tok]));
  ASSERT_TRUE(sampling.Accept(static_cast<std::int32_t>(n_tok)));
  ASSERT_TRUE(sampling.Accept(static_cast<std::int32_t>(colon)));
  const auto at_val = sampling.Mask(row, scratch);
  EXPECT_TRUE(std::isfinite(at_val[static_cast<std::size_t>('1')]));
  EXPECT_TRUE(std::isfinite(at_val[static_cast<std::size_t>('-')]));
  EXPECT_FALSE(std::isfinite(at_val[rbrace]));
  EXPECT_FALSE(std::isfinite(at_val[colon]));
}

TEST(ToolCalls, M35TemplateHashLookupAndBindings) {
  // Llama-3.3 / Llama-3.2
  EXPECT_EQ(
      c::ToolCallsForTemplate("e10ca381b1ccc5cf9db52e371f3b6651576caee0a630b452e2816b2d404d4b65"),
      &c::JsonToolCalls());
  EXPECT_EQ(
      c::ToolCallsForTemplate("5816fce10444e03c2e9ee1ef8a4a1ea61ae7e69e438613f3b17b69d0426223a4"),
      &c::JsonToolCalls());

  // Qwen / Nemotron / MiMo / Ornith
  const std::array qwen_hashes{
      "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
      "575fb74f54ed264df9047d0ecce3c98938aae953fb4f50356675706264cbb68a",
      "ab7813c3abdd9cb655905a410728b26c7884eca45ddfab8d9f931553485a7862",
      "4b82ee810198cef6707e07968e8c892b6083a65928246d6e8bf7d487134809ba",
      "58933db77d3099b4f78c55a38347a72e1ea05b97d6bd8f38775303dc0194e0a9",
      "6521afc75afb0661e3558e7e6dee5f2d15de8be1c4dece8171935e778ea283f4",
      "853650bee57bf95020373e4c928bd5a4b41b9915adf964a77711d2b49a291887",
      "11ea52e156de38a458e6b7720ad45915d65b97d4ec979a09f55e3c9bd1b4d059",
      "182e77dd83bd8e9ca818b240b82e28f243762cd5dda32e6eef327df7b1cd107e",
      "e84f32a23fdda27689f868aa4a1a5621f41133e51a48d7f3efcbea2839574259",
      "f55f52930aa8bf44ab5cb85f99370fcc3c56e9a85640b812086d5330bce5d86b",
      "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041",
      "12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce",
      "5a38bfa05833266240066aedc497decc9b00cc0d3e3b8cceea98cf530196ab06",
  };
  for (const auto h : qwen_hashes) {
    EXPECT_EQ(c::ToolCallsForTemplate(h), &c::QwenToolCalls()) << h;
  }

  // Qwen JSON
  const std::array qwen_json_hashes{
      "45777d2e798aae1d1ce6844e69edcb23fc0c710009554711c78efab9044da2c8",
      "cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f",
      "d5495a1e5db0611132a97e46a65dbb64a642a499421228b9c8b93229097fa9a4",
      "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8",
  };
  for (const auto h : qwen_json_hashes) {
    EXPECT_EQ(c::ToolCallsForTemplate(h), &c::QwenJsonToolCalls()) << h;
  }

  // DSML
  const std::array dsml_hashes{
      "7d1356675e429ec4a55cbcc1a6fbeb40615dbeb257aca25b8c3705a42087f33e",
      "b6f8261e0d132011f6420590294c9811f715fc9a51fb376d939d1f1d7150e967",
      "e643c31fcec17f342f72296e02c46d35846bf4c70f6a0271f23bad73fd4eb645",
      "872492071c22c8d2025238120309ffbddddb666b49f4433f55c19b69bf51af27",
  };
  for (const auto h : dsml_hashes) {
    EXPECT_EQ(c::ToolCallsForTemplate(h), &c::DsmlToolCalls()) << h;
  }

  // Gemma
  const std::array gemma_hashes{
      "94899c0f917d93f6fe81c95744d1e8ddab2d21d39228d2e4aec1fb2a25bff413",
      "2dfbfc7d538912f4ea11d29d85b4e25d7bc26386e53f57529f1d707c28b5828c",
      "845f1ee48e39fc942fe190da9df6a1c5db229e17a96ea08966ad1c9274e73d1b",
      "241c50d86bdfe5e43307da87f559cd2416aacd67a8de46c15acc0105ef2200b7",
      "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4",
      "0a2c8073c878ab1da004bee933a998606537bbb62016310352c7285c3f01c5b5",
      "6a1015c47ccfcfa67c3b772385bccee357a4d37c3cda37bd202e9047f391ab82",
      "603a42db292c25278e9b23d94c7abbe77453f13e26a053c43c5c2f900b4136f7",
  };
  for (const auto h : gemma_hashes) {
    EXPECT_EQ(c::ToolCallsForTemplate(h), &c::GemmaToolCalls()) << h;
  }

  // GLM
  const std::array glm_hashes{
      "34d5ee66b12fa6446cdae131c352b8f68cd85369e0e6fda115583805fada3891",
      "41cff9af7b3a86c96751b107a8444f245fbda0bd5320b636a5bb1f7f4ba1a5c3",
      "0c4099f3382d6c92700dfb99725025360966fd73032f0ecf32377c0d9e6309c5",
      "d63ad536c3c81880043e22ec7fd08db42b4d8fb7c89c7138bc562bfa25281375",
  };
  for (const auto h : glm_hashes) {
    EXPECT_EQ(c::ToolCallsForTemplate(h), &c::GlmToolCalls()) << h;
  }

  // Mistral
  const std::array mistral_hashes{
      "de56319deee1deb2b88cf576cf20bdc57a8789723f7ff75f9c54acd740d15ecb",
      "6480e9efbdf1ab1018c5c974549d63307faacd2a0420191758cfeee3e6d6c092",
      "a126eea7996a0ac9540b2fc7fb4af1dad975d3b388c194c713921f2b4205aa19",
  };
  for (const auto h : mistral_hashes) {
    EXPECT_EQ(c::ToolCallsForTemplate(h), &c::MistralToolCalls()) << h;
  }

  // Harmony
  EXPECT_EQ(
      c::ToolCallsForTemplate("a4c9919cbbd4acdd51ccffe22da049264b1b73e59055fa58811a99efbd7c8146"),
      &c::HarmonyToolCalls());

  // ATEM
  EXPECT_EQ(
      c::ToolCallsForTemplate("114f55ebdc1804c1af371197b9fdf2d6bb925966c9dfe46b73782a71bc07965e"),
      &c::AtemToolCalls());
  EXPECT_EQ(
      c::ToolCallsForTemplate("cfc67e5f349f37690dfd31ed1f18bc4442a9dd32fe39a648f993cb4eb3cae678"),
      &c::AtemToolCalls());

  // Kimi
  const std::array kimi_hashes{
      "75e3cd76bd26b77c02507eb35073b66c8ffd0c88eab185ebc6f8c6e425161809",
      "39e8c195b474c1a4148046f41fedd177b2ff8f420fa376e52fcdddb829e8f0c5",
  };
  for (const auto h : kimi_hashes) {
    EXPECT_EQ(c::ToolCallsForTemplate(h), &c::KimiToolCalls()) << h;
  }

  // Unknown
  EXPECT_EQ(c::ToolCallsForTemplate("unknown_hash"), nullptr);
  EXPECT_EQ(c::ToolCallsForTemplate(""), nullptr);

  // Hash real pinned template files from disk via ChatTemplate::ForText and verify
  // their computed SHA-256 digest and bound ToolCallFormat* match (A1).
  const auto read_template_file = [](std::string_view filename) -> std::string {
    std::vector<std::string> prefixes;
    // NOLINTNEXTLINE(concurrency-mt-unsafe)
    if (const char* env_dir = std::getenv("LLMP_TEST_DATA"); env_dir != nullptr) {
      prefixes.push_back(std::string(env_dir) + "/chat/templates/");
    }
    prefixes.emplace_back("tests/unit/data/chat/templates/");
    prefixes.emplace_back("build/native/tests/unit/data/chat/templates/");
    prefixes.emplace_back("../tests/unit/data/chat/templates/");
    prefixes.emplace_back("../../tests/unit/data/chat/templates/");
    for (const auto& prefix : prefixes) {
      std::ifstream in(prefix + std::string(filename), std::ios::binary);
      if (in) {
        return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
      }
    }
    return {};
  };

  struct PinnedTemplateCase {
    std::string_view file;
    std::string_view expected_sha256;
    const c::ToolCallFormat* expected_format;
  };
  const std::array<PinnedTemplateCase, 7> pinned_files{{
      {"deepseek-v4-0731.jinja", "e643c31fcec17f342f72296e02c46d35846bf4c70f6a0271f23bad73fd4eb645",
       &c::DsmlToolCalls()},
      {"deepseek-v4-chat-v2.jinja",
       "872492071c22c8d2025238120309ffbddddb666b49f4433f55c19b69bf51af27", &c::DsmlToolCalls()},
      {"gemma-4-20260402.jinja", "2dfbfc7d538912f4ea11d29d85b4e25d7bc26386e53f57529f1d707c28b5828c",
       &c::GemmaToolCalls()},
      {"gemma-4-20260428.jinja", "94899c0f917d93f6fe81c95744d1e8ddab2d21d39228d2e4aec1fb2a25bff413",
       &c::GemmaToolCalls()},
      {"gemma-4-e.jinja", "0a2c8073c878ab1da004bee933a998606537bbb62016310352c7285c3f01c5b5",
       &c::GemmaToolCalls()},
      {"gemma-4.jinja", "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4",
       &c::GemmaToolCalls()},
      {"qwen3.8.jinja", "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041",
       &c::QwenToolCalls()},
  }};
  for (const auto& tc : pinned_files) {
    const std::string text = read_template_file(tc.file);
    ASSERT_FALSE(text.empty()) << tc.file;
    const auto compiled = c::ChatTemplate::ForText(text, {});
    ASSERT_TRUE(compiled.has_value()) << tc.file << ": " << compiled.error();
    EXPECT_EQ(compiled->sha256(), tc.expected_sha256) << tc.file;
    EXPECT_EQ(compiled->tool_calls(), tc.expected_format) << tc.file;
    EXPECT_EQ(c::ToolCallsForTemplate(compiled->sha256()), tc.expected_format) << tc.file;
  }
}

TEST(ToolCalls, M35ActiveNamesValidateAcrossAllNewFormats) {
  const auto make_request = [](std::string_view name) {
    const std::array<c::ToolDefinition, 2> definitions{
        {{.name = std::string(name), .description = {}}, {.name = "valid", .description = {}}}};
    return c::ToolRequest::Create(definitions, {}, true, Limits());
  };

  // GlmToolCalls: empty name_end, boundaries are parameter_begin, call_end, aliases
  {
    const auto& format = c::GlmToolCalls();
    EXPECT_TRUE(make_request("lookup")->ValidateNames(format));
    EXPECT_FALSE(make_request("lookup<arg_key>x")->ValidateNames(format));
    EXPECT_FALSE(make_request("lookup</tool_call>x")->ValidateNames(format));
    EXPECT_FALSE(make_request(" lookup")->ValidateNames(format));
    EXPECT_FALSE(make_request("lookup ")->ValidateNames(format));
    EXPECT_FALSE(make_request("look up")->ValidateNames(format));
  }

  // MistralToolCalls: empty call_end, name_end = "[ARGS]{"
  {
    const auto& format = c::MistralToolCalls();
    EXPECT_TRUE(make_request("lookup")->ValidateNames(format));
    EXPECT_FALSE(make_request("lookup[ARGS]{x")->ValidateNames(format));
    EXPECT_FALSE(make_request(" lookup")->ValidateNames(format));
  }

  // HarmonyToolCalls: call_end = "<|call|>", name_end = "<|channel|>commentary json<|message|>{"
  {
    const auto& format = c::HarmonyToolCalls();
    EXPECT_TRUE(make_request("lookup")->ValidateNames(format));
    EXPECT_FALSE(make_request("lookup<|call|>x")->ValidateNames(format));
    EXPECT_FALSE(
        make_request("lookup<|channel|>commentary json<|message|>{")->ValidateNames(format));
  }

  // AtemToolCalls: call_end = "</atem:invoke>", name_end = "\">"
  {
    const auto& format = c::AtemToolCalls();
    EXPECT_TRUE(make_request("lookup")->ValidateNames(format));
    EXPECT_FALSE(make_request("lookup\">x")->ValidateNames(format));
  }

  // KimiToolCalls: call_end = "<|tool_call_end|>", name_end = "<|tool_call_argument_begin|>{"
  {
    const auto& format = c::KimiToolCalls();
    EXPECT_TRUE(make_request("lookup")->ValidateNames(format));
    EXPECT_FALSE(make_request("lookup<|tool_call_end|>x")->ValidateNames(format));
    EXPECT_FALSE(make_request("lookup<|tool_call_argument_begin|>{")->ValidateNames(format));
  }

  // QwenJsonToolCalls: json envelope is always valid for names
  {
    const auto& format = c::QwenJsonToolCalls();
    EXPECT_TRUE(make_request("lookup")->ValidateNames(format));
    EXPECT_TRUE(make_request("any:name:with:colons")->ValidateNames(format));
  }
}

TEST(ToolCalls, M35StreamingPushAndEverySplit) {
  struct Case {
    std::string name;
    c::ToolCallFormat format;
    std::string text;
    std::vector<std::pair<std::string, std::string>> expected_calls;  // {name, json_substr}
    std::string expected_text;
  };

  const std::vector<Case> cases{
      {.name = "GlmToolCalls",
       .format = c::GlmToolCalls(),
       .text = "<think>pondering</think><tool_call>lookup<arg_key>s</arg_key><arg_value>paris</"
               "arg_value><arg_key>n</arg_key><arg_value>42</arg_value><arg_key>b</"
               "arg_key><arg_value>true</arg_value></tool_call><tool_call>other</tool_call>final "
               "answer",
       .expected_calls = {{"lookup", R"("s":"paris")"}, {"other", "{}"}},
       .expected_text = "ponderingfinal answer"},
      {.name = "MistralToolCalls",
       .format = c::MistralToolCalls(),
       .text = "[THINK]plan[/THINK][TOOL_CALLS]lookup[ARGS]{\"s\":\"paris\",\"n\":42,\"b\":true}"
               "[TOOL_CALLS]other[ARGS]{}final answer",
       .expected_calls = {{"lookup", R"("s":"paris")"}, {"other", "{}"}},
       .expected_text = "planfinal answer"},
      {.name = "HarmonyToolCalls",
       .format = c::HarmonyToolCalls(),
       .text = "<|channel|>analysis<|message|>plan<|end|>to=functions.lookup<|channel|>commentary "
               "json<|message|>{\"s\":\"paris\",\"n\":42,\"b\":true}<|call|>to=functions.other<|"
               "channel|>commentary json<|message|>{}<|call|>final answer",
       .expected_calls = {{"lookup", R"("s":"paris")"}, {"other", "{}"}},
       .expected_text = "planfinal answer"},
      {.name = "AtemToolCalls",
       .format = c::AtemToolCalls(),
       .text = " to=self<|message|>plan<|eom|><atem:function_calls><atem:invoke "
               "name=\"lookup\"><atem:parameter name=\"s\">paris</atem:parameter><atem:parameter "
               "name=\"n\">42</atem:parameter><atem:parameter "
               "name=\"b\">true</atem:parameter></atem:invoke><atem:invoke "
               "name=\"other\"></atem:invoke></atem:function_calls>final answer",
       .expected_calls = {{"lookup", R"("s":"paris")"}, {"other", "{}"}},
       .expected_text = "planfinal answer"},
      {.name = "KimiToolCalls",
       .format = c::KimiToolCalls(),
       .text = "<think>plan</think><|tool_calls_section_begin|><|tool_call_begin|>functions."
               "lookup:0<|tool_call_argument_begin|>{\"s\":\"paris\",\"n\":42,\"b\":true}<|"
               "tool_call_end|><|tool_call_begin|>functions.other:1<|tool_call_argument_begin|>{}"
               "<|tool_call_end|><|tool_calls_section_end|>final answer",
       .expected_calls = {{"lookup", R"("s":"paris")"}, {"other", "{}"}},
       .expected_text = "planfinal answer"},
      {.name = "QwenJsonToolCalls",
       .format = c::QwenJsonToolCalls(),
       .text = "<think>plan</think><tool_call>{\"name\":\"lookup\",\"arguments\":{\"s\":\"paris\","
               "\"n\":42,\"b\":true}}</tool_call><tool_call>{\"name\":\"other\",\"arguments\":{}}"
               "</tool_call>final answer",
       .expected_calls = {{"lookup", R"("s":"paris")"}, {"other", "{}"}},
       .expected_text = "planfinal answer"},
  };

  for (const auto& tc : cases) {
    SCOPED_TRACE(tc.name);

    // 1. Single chunk Push
    {
      c::ToolInterpreter parser(tc.format, Request(), Limits());
      Output out;
      ASSERT_TRUE(parser.Push(tc.text, out.Sink()));
      ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
      EXPECT_EQ(out.text, tc.expected_text);
      ASSERT_EQ(out.calls.size(), tc.expected_calls.size());
      for (std::size_t i = 0; i < tc.expected_calls.size(); ++i) {
        EXPECT_EQ(out.calls[i].name, tc.expected_calls[i].first);
        EXPECT_TRUE(out.calls[i].input_json.find(tc.expected_calls[i].second) != std::string::npos)
            << "call " << i << " json: " << out.calls[i].input_json;
      }
    }

    // 2. Byte-by-byte Push
    {
      c::ToolInterpreter parser(tc.format, Request(), Limits());
      Output out;
      for (const char ch : tc.text) {
        ASSERT_TRUE(parser.Push(std::string_view(&ch, 1), out.Sink()));
      }
      ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
      EXPECT_EQ(out.text, tc.expected_text);
      ASSERT_EQ(out.calls.size(), tc.expected_calls.size());
      for (std::size_t i = 0; i < tc.expected_calls.size(); ++i) {
        EXPECT_EQ(out.calls[i].name, tc.expected_calls[i].first);
        EXPECT_TRUE(out.calls[i].input_json.find(tc.expected_calls[i].second) != std::string::npos);
      }
    }

    // 3. Every 2-split
    for (std::size_t split = 0; split <= tc.text.size(); ++split) {
      c::ToolInterpreter parser(tc.format, Request(), Limits());
      Output out;
      ASSERT_TRUE(parser.Push(std::string_view(tc.text).substr(0, split), out.Sink()));
      ASSERT_TRUE(parser.Push(std::string_view(tc.text).substr(split), out.Sink()));
      ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
      EXPECT_EQ(out.text, tc.expected_text);
      ASSERT_EQ(out.calls.size(), tc.expected_calls.size());
    }
  }
}

TEST(ToolCalls, M35AllowsAgreementAndConstrainedChoices) {
  // 1. GLM constrained choice
  {
    const auto& format = c::GlmToolCalls();
    c::ToolInterpreter req_parser(format, Request({c::ToolChoiceKind::kRequired, {}}), Limits());
    EXPECT_TRUE(req_parser.Allows("<tool_call>lookup"));
    EXPECT_TRUE(req_parser.Allows("<tool_call>other"));
    EXPECT_FALSE(req_parser.Allows("<tool_call>missing"));
    EXPECT_TRUE(req_parser.Allows("<tool_call>lookup<arg_key>s</arg_key><arg_value>x</arg_value>"));
    EXPECT_TRUE(req_parser.Allows("<tool_call>lookup</tool_call>"));
    EXPECT_FALSE(req_parser.Allows("<tool_call>lookup bad"));

    c::ToolInterpreter named_parser(format, Request({c::ToolChoiceKind::kNamed, "lookup"}),
                                    Limits());
    EXPECT_TRUE(named_parser.Allows("<tool_call>lookup"));
    EXPECT_FALSE(named_parser.Allows("<tool_call>other"));
  }

  // 2. Kimi constrained choice and call index stripping
  {
    const auto& format = c::KimiToolCalls();
    c::ToolInterpreter req_parser(format, Request({c::ToolChoiceKind::kRequired, {}}), Limits());
    EXPECT_TRUE(
        req_parser.Allows("<|tool_calls_section_begin|><|tool_call_begin|>functions.lookup"));
    EXPECT_TRUE(
        req_parser.Allows("<|tool_calls_section_begin|><|tool_call_begin|>functions.lookup:0"));
    EXPECT_TRUE(
        req_parser.Allows("<|tool_calls_section_begin|><|tool_call_begin|>functions.lookup:42"));
    EXPECT_FALSE(
        req_parser.Allows("<|tool_calls_section_begin|><|tool_call_begin|>functions.lookup:abc"));
    EXPECT_FALSE(
        req_parser.Allows("<|tool_calls_section_begin|><|tool_call_begin|>functions.missing"));

    c::ToolInterpreter named_parser(format, Request({c::ToolChoiceKind::kNamed, "lookup"}),
                                    Limits());
    EXPECT_TRUE(
        named_parser.Allows("<|tool_calls_section_begin|><|tool_call_begin|>functions.lookup:0"));
    EXPECT_FALSE(
        named_parser.Allows("<|tool_calls_section_begin|><|tool_call_begin|>functions.other:0"));
  }

  // 3. Mistral constrained choice
  {
    const auto& format = c::MistralToolCalls();
    c::ToolInterpreter req_parser(format, Request({c::ToolChoiceKind::kRequired, {}}), Limits());
    EXPECT_TRUE(req_parser.Allows("[TOOL_CALLS]lookup"));
    EXPECT_TRUE(req_parser.Allows("[TOOL_CALLS]other"));
    EXPECT_FALSE(req_parser.Allows("[TOOL_CALLS]missing"));

    c::ToolInterpreter named_parser(format, Request({c::ToolChoiceKind::kNamed, "lookup"}),
                                    Limits());
    EXPECT_TRUE(named_parser.Allows("[TOOL_CALLS]lookup[ARGS]{"));
    EXPECT_FALSE(named_parser.Allows("[TOOL_CALLS]other[ARGS]{"));
  }

  // 4. Harmony constrained choice
  {
    const auto& format = c::HarmonyToolCalls();
    c::ToolInterpreter req_parser(format, Request({c::ToolChoiceKind::kRequired, {}}), Limits());
    EXPECT_TRUE(req_parser.Allows("to=functions.lookup"));
    EXPECT_TRUE(req_parser.Allows("to=functions.other"));
    EXPECT_FALSE(req_parser.Allows("to=functions.missing"));

    c::ToolInterpreter named_parser(format, Request({c::ToolChoiceKind::kNamed, "lookup"}),
                                    Limits());
    EXPECT_TRUE(named_parser.Allows("to=functions.lookup"));
    EXPECT_FALSE(named_parser.Allows("to=functions.other"));
  }

  // 5. Atem constrained choice
  {
    const auto& format = c::AtemToolCalls();
    c::ToolInterpreter req_parser(format, Request({c::ToolChoiceKind::kRequired, {}}), Limits());
    EXPECT_TRUE(req_parser.Allows("<atem:function_calls><atem:invoke name=\"lookup\">"));
    EXPECT_TRUE(req_parser.Allows("<atem:function_calls><atem:invoke name=\"other\">"));
    EXPECT_FALSE(req_parser.Allows("<atem:function_calls><atem:invoke name=\"missing\">"));

    c::ToolInterpreter named_parser(format, Request({c::ToolChoiceKind::kNamed, "lookup"}),
                                    Limits());
    EXPECT_TRUE(named_parser.Allows("<atem:function_calls><atem:invoke name=\"lookup\">"));
    EXPECT_FALSE(named_parser.Allows("<atem:function_calls><atem:invoke name=\"other\">"));
  }

  // 6. QwenJson constrained choice
  {
    const auto& format = c::QwenJsonToolCalls();
    c::ToolInterpreter req_parser(format, Request({c::ToolChoiceKind::kRequired, {}}), Limits());
    EXPECT_TRUE(req_parser.Allows("<tool_call>{\"name\":\"lookup\""));
    EXPECT_TRUE(req_parser.Allows("<tool_call>{\"name\":\"other\""));
    EXPECT_FALSE(req_parser.Allows("<tool_call>{\"name\":\"missing\""));
    EXPECT_TRUE(req_parser.Allows("<tool_call>{\"arguments\":{},\"name\":\"lookup\"}</tool_call>"));
    EXPECT_FALSE(
        req_parser.Allows("<tool_call>{\"arguments\":{},\"name\":\"missing\"}</tool_call>"));

    c::ToolInterpreter named_parser(format, Request({c::ToolChoiceKind::kNamed, "lookup"}),
                                    Limits());
    EXPECT_TRUE(named_parser.Allows("<tool_call>{\"name\":\"lookup\""));
    EXPECT_FALSE(named_parser.Allows("<tool_call>{\"name\":\"other\""));
    EXPECT_TRUE(
        named_parser.Allows("<tool_call>{\"arguments\":{},\"name\":\"lookup\"}</tool_call>"));
  }
}

TEST(ToolSampling, M35AllTenGrammarsAndSpeculativeDraftVerification) {
  RawTools raw;
  const auto eos = raw.Add("<eos>", tok::TokenKind::kControl);

  // Control tokens for all 10 formats
  raw.Add("<tool_call>", tok::TokenKind::kControl);
  raw.Add("</tool_call>", tok::TokenKind::kControl);
  raw.Add("<｜DSML｜tool_calls>", tok::TokenKind::kControl);
  raw.Add("</｜DSML｜tool_calls>", tok::TokenKind::kControl);
  raw.Add("<|tool_call>call:", tok::TokenKind::kControl);
  raw.Add("<tool_call|>", tok::TokenKind::kControl);
  raw.Add("<|\"|>", tok::TokenKind::kControl);
  raw.Add("[TOOL_CALLS]", tok::TokenKind::kControl);
  raw.Add("to=functions.", tok::TokenKind::kControl);
  raw.Add("<|call|>", tok::TokenKind::kControl);
  raw.Add("<atem:function_calls>", tok::TokenKind::kControl);
  raw.Add("</atem:function_calls>", tok::TokenKind::kControl);
  raw.Add("<|tool_calls_section_begin|>", tok::TokenKind::kControl);
  raw.Add("<|tool_calls_section_end|>", tok::TokenKind::kControl);
  raw.Add("<|tool_call_begin|>functions.", tok::TokenKind::kControl);
  raw.Add("<|tool_call_end|>", tok::TokenKind::kControl);

  auto tokenizer = tok::Tokenizer::Create(std::move(raw.spec));
  ASSERT_TRUE(tokenizer);
  const std::array terminals{eos};

  struct GrammarTest {
    std::string name;
    c::ToolCallFormat format;
    std::string opener;
    std::string valid_call;
    std::string disallowed_named;
    std::string disallowed_req;
  };

  const std::vector<GrammarTest> grammars = {
      {.name = "QwenToolCalls",
       .format = c::QwenToolCalls(),
       .opener = "<tool_call>",
       .valid_call =
           "<tool_call><function=lookup><parameter=s>paris</parameter></function></tool_call>",
       .disallowed_named =
           "<tool_call><function=other><parameter=s>paris</parameter></function></tool_call>",
       .disallowed_req =
           "<tool_call><function=missing><parameter=s>paris</parameter></function></tool_call>"},
      {.name = "QwenJsonToolCalls",
       .format = c::QwenJsonToolCalls(),
       .opener = "<tool_call>",
       .valid_call = "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"s\":\"paris\"}}</tool_call>",
       .disallowed_named =
           "<tool_call>{\"name\":\"other\",\"arguments\":{\"s\":\"paris\"}}</tool_call>",
       .disallowed_req =
           "<tool_call>{\"name\":\"missing\",\"arguments\":{\"s\":\"paris\"}}</tool_call>"},
      {.name = "DsmlToolCalls",
       .format = c::DsmlToolCalls(),
       .opener = "<｜DSML｜tool_calls>",
       .valid_call =
           "<｜DSML｜tool_calls><｜DSML｜invoke name=\"lookup\"><｜DSML｜parameter name=\"s\" "
           "string=\"true\">paris</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>",
       .disallowed_named =
           "<｜DSML｜tool_calls><｜DSML｜invoke name=\"other\"><｜DSML｜parameter name=\"s\" "
           "string=\"true\">paris</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>",
       .disallowed_req =
           "<｜DSML｜tool_calls><｜DSML｜invoke name=\"missing\"><｜DSML｜parameter name=\"s\" "
           "string=\"true\">paris</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>"},
      {.name = "GemmaToolCalls",
       .format = c::GemmaToolCalls(),
       .opener = "<|tool_call>call:",
       .valid_call = "<|tool_call>call:lookup{s:<|\"|>paris<|\"|>}<tool_call|>",
       .disallowed_named = "<|tool_call>call:other{s:<|\"|>paris<|\"|>}<tool_call|>",
       .disallowed_req = "<|tool_call>call:missing{s:<|\"|>paris<|\"|>}<tool_call|>"},
      {.name = "JsonToolCalls",
       .format = c::JsonToolCalls(),
       .opener = "{",
       .valid_call = "{\"name\":\"lookup\",\"parameters\":{\"s\":\"paris\"}}",
       .disallowed_named = "{\"name\":\"other\",\"parameters\":{\"s\":\"paris\"}}",
       .disallowed_req = "{\"name\":\"missing\",\"parameters\":{\"s\":\"paris\"}}"},
      {.name = "GlmToolCalls",
       .format = c::GlmToolCalls(),
       .opener = "<tool_call>",
       .valid_call =
           "<tool_call>lookup<arg_key>s</arg_key><arg_value>paris</arg_value></tool_call>",
       .disallowed_named =
           "<tool_call>other<arg_key>s</arg_key><arg_value>paris</arg_value></tool_call>",
       .disallowed_req =
           "<tool_call>missing<arg_key>s</arg_key><arg_value>paris</arg_value></tool_call>"},
      {.name = "MistralToolCalls",
       .format = c::MistralToolCalls(),
       .opener = "[TOOL_CALLS]",
       .valid_call = "[TOOL_CALLS]lookup[ARGS]{\"s\":\"paris\"}",
       .disallowed_named = "[TOOL_CALLS]other[ARGS]{\"s\":\"paris\"}",
       .disallowed_req = "[TOOL_CALLS]missing[ARGS]{\"s\":\"paris\"}"},
      {.name = "HarmonyToolCalls",
       .format = c::HarmonyToolCalls(),
       .opener = "to=functions.",
       .valid_call =
           "to=functions.lookup<|channel|>commentary json<|message|>{\"s\":\"paris\"}<|call|>",
       .disallowed_named =
           "to=functions.other<|channel|>commentary json<|message|>{\"s\":\"paris\"}<|call|>",
       .disallowed_req =
           "to=functions.missing<|channel|>commentary json<|message|>{\"s\":\"paris\"}<|call|>"},
      {.name = "AtemToolCalls",
       .format = c::AtemToolCalls(),
       .opener = "<atem:function_calls>",
       .valid_call = "<atem:function_calls><atem:invoke name=\"lookup\"><atem:parameter "
                     "name=\"s\">paris</atem:parameter></atem:invoke></atem:function_calls>",
       .disallowed_named = "<atem:function_calls><atem:invoke name=\"other\"><atem:parameter "
                           "name=\"s\">paris</atem:parameter></atem:invoke></atem:function_calls>",
       .disallowed_req = "<atem:function_calls><atem:invoke name=\"missing\"><atem:parameter "
                         "name=\"s\">paris</atem:parameter></atem:invoke></atem:function_calls>"},
      {.name = "KimiToolCalls",
       .format = c::KimiToolCalls(),
       .opener = "<|tool_calls_section_begin|>",
       .valid_call =
           "<|tool_calls_section_begin|><|tool_call_begin|>functions.lookup<|tool_call_argument_"
           "begin|>{\"s\":\"paris\"}<|tool_call_end|><|tool_calls_section_end|>",
       .disallowed_named =
           "<|tool_calls_section_begin|><|tool_call_begin|>functions.other<|tool_call_argument_"
           "begin|>{\"s\":\"paris\"}<|tool_call_end|><|tool_calls_section_end|>",
       .disallowed_req =
           "<|tool_calls_section_begin|><|tool_call_begin|>functions.missing<|tool_call_argument_"
           "begin|>{\"s\":\"paris\"}<|tool_call_end|><|tool_calls_section_end|>"},
  };

  for (const auto& gt : grammars) {
    SCOPED_TRACE(gt.name);

    // 1. ToolChoiceKind::kNone
    {
      c::ToolSampling sampling_none(*tokenizer, gt.format, Request({c::ToolChoiceKind::kNone, {}}),
                                    Limits(), false, terminals);
      EXPECT_FALSE(sampling_none.Identity());
      EXPECT_TRUE(sampling_none.Allowed(eos));
      const auto text_tok = static_cast<std::int32_t>('h');
      EXPECT_TRUE(sampling_none.Allowed(text_tok));
      std::vector<float> row(tokenizer->size(), 0.0f), scratch;
      const auto masked = sampling_none.Mask(row, scratch);
      EXPECT_TRUE(std::isfinite(masked[static_cast<std::size_t>(eos)]));
      EXPECT_TRUE(std::isfinite(masked[static_cast<std::size_t>(text_tok)]));

      const auto op_token = tokenizer->Find(gt.opener);
      if (op_token.has_value() && !gt.format.bare_envelope) {
        EXPECT_FALSE(sampling_none.Allowed(*op_token));
        EXPECT_FALSE(std::isfinite(masked[static_cast<std::size_t>(*op_token)]));
      }
    }

    // 2. ToolChoiceKind::kAuto
    {
      c::ToolSampling sampling_auto(*tokenizer, gt.format, Request({c::ToolChoiceKind::kAuto, {}}),
                                    Limits(), false, terminals);
      sampling_auto.Budget(512, 512);
      EXPECT_TRUE(sampling_auto.Identity());
      EXPECT_TRUE(sampling_auto.Allowed(eos));
      EXPECT_TRUE(sampling_auto.Allowed(static_cast<std::int32_t>('h')));

      std::vector<tok::TokenId> valid_tokens;
      ASSERT_TRUE(
          tokenizer->Encode(gt.valid_call, {.special = tok::SpecialTokens::kParse}, valid_tokens));
      ASSERT_FALSE(valid_tokens.empty());

      // Advance tokens to open the call
      std::size_t open_idx = 0;
      while (open_idx < valid_tokens.size()) {
        const auto tok = valid_tokens[open_idx++];
        EXPECT_TRUE(sampling_auto.Allowed(tok));
        ASSERT_TRUE(sampling_auto.Accept(tok));
        if (!sampling_auto.Allowed(eos)) {
          break;
        }
      }
      EXPECT_FALSE(sampling_auto.Allowed(eos));
      std::vector<float> row(tokenizer->size(), 0.0f), scratch;
      EXPECT_FALSE(std::isfinite(sampling_auto.Mask(row, scratch)[static_cast<std::size_t>(eos)]));

      // Advance through remainder of valid call until it completes
      while (open_idx < valid_tokens.size()) {
        const auto tok = valid_tokens[open_idx++];
        EXPECT_TRUE(sampling_auto.Allowed(tok));
        ASSERT_TRUE(sampling_auto.Accept(tok));
      }
      EXPECT_TRUE(sampling_auto.Allowed(eos));
    }

    // 3. ToolChoiceKind::kRequired and ToolChoiceKind::kNamed
    for (const auto& choice : {c::ToolChoice{c::ToolChoiceKind::kRequired, {}},
                               c::ToolChoice{c::ToolChoiceKind::kNamed, "lookup"}}) {
      SCOPED_TRACE(choice.kind == c::ToolChoiceKind::kRequired ? "kRequired" : "kNamed");

      c::ToolSampling sampling(*tokenizer, gt.format, Request(choice), Limits(), false, terminals);
      sampling.Budget(512, 512);

      // Verify <eos> is masked initially
      EXPECT_FALSE(sampling.Allowed(eos));

      std::vector<tok::TokenId> valid_tokens;
      ASSERT_TRUE(
          tokenizer->Encode(gt.valid_call, {.special = tok::SpecialTokens::kParse}, valid_tokens));
      ASSERT_FALSE(valid_tokens.empty());

      c::ToolInterpreter interpreter(gt.format, Request(choice), Limits());
      Output out;

      for (const auto tok : valid_tokens) {
        EXPECT_TRUE(sampling.Allowed(tok));
        ASSERT_TRUE(sampling.Accept(tok));
        const auto piece = tokenizer->Piece(tok, {.control_tokens = true});
        ASSERT_TRUE(interpreter.Push(piece, out.Sink()));
      }

      // Once call closes, eos becomes allowed
      EXPECT_TRUE(sampling.Allowed(eos));
      ASSERT_TRUE(interpreter.Finish(c::ToolFinish::kStop, out.Sink()));
      ASSERT_EQ(out.calls.size(), 1U);
      EXPECT_EQ(out.calls[0].name, "lookup");
      EXPECT_TRUE(out.calls[0].input_json.find("\"s\":\"paris\"") != std::string::npos);

      // Speculative multi-token draft verification (copy-and-advance)
      {
        c::ToolSampling spec_cursor(*tokenizer, gt.format, Request(choice), Limits(), false,
                                    terminals);
        spec_cursor.Budget(512, 512);

        std::vector<std::int32_t> draft(valid_tokens.begin(), valid_tokens.end());
        draft.push_back(eos);
        const auto trailing_token = static_cast<std::int32_t>('z');
        draft.push_back(trailing_token);

        std::vector<std::int32_t> accepted;
        for (const auto draft_tok : draft) {
          if (!spec_cursor.Allowed(draft_tok)) break;
          auto status = spec_cursor.Accept(draft_tok);
          if (!status.has_value()) break;
          accepted.push_back(draft_tok);
          if (draft_tok == eos) break;  // Natural terminator stop!
        }
        EXPECT_EQ(accepted.size(), valid_tokens.size() + 1);
        EXPECT_EQ(accepted.back(), eos);
      }

      // Verify disallowed function name token in draft
      {
        const std::string& disallowed_call =
            (choice.kind == c::ToolChoiceKind::kRequired) ? gt.disallowed_req : gt.disallowed_named;
        std::vector<tok::TokenId> bad_tokens;
        ASSERT_TRUE(tokenizer->Encode(disallowed_call, {.special = tok::SpecialTokens::kParse},
                                      bad_tokens));

        c::ToolSampling bad_cursor(*tokenizer, gt.format, Request(choice), Limits(), false,
                                   terminals);
        bad_cursor.Budget(512, 512);

        std::size_t accepted_count = 0;
        for (const auto tok : bad_tokens) {
          if (!bad_cursor.Allowed(tok)) {
            break;
          }
          ASSERT_TRUE(bad_cursor.Accept(tok));
          accepted_count++;
        }
        EXPECT_LT(accepted_count, bad_tokens.size());
        EXPECT_GT(accepted_count, 0U);
      }
    }
  }
}

// Harmony's real output carries role and channel headers between its
// messages (`<|start|>assistant`, `<|channel|>final<|message|>`): structure,
// never answer text (ToolCallFormat::silent_headers), with tools or without
// (tool_choice none, the chat route's reasoning-only parser), however the
// bytes are chunked.
// A chat without tools runs a format's interpreter only for harmony
// (ToolCallFormat::channel_reasoning): Gemma 4's thought channel and
// Mistral's [THINK] markers declare reasoning too, and their no-tools chats
// keep the plain path unchanged (the route's branch is this predicate).
TEST(ToolCalls, OnlyChannelReasoningFormatsInterpretAChatWithoutTools) {
  const std::array<const c::ToolCallFormat*, 14> formats{
      &c::QwenToolCalls(),     &c::DsmlToolCalls(),    &c::GemmaToolCalls(),
      &c::QwenJsonToolCalls(), &c::JsonToolCalls(),    &c::GlmToolCalls(),
      &c::MistralToolCalls(),  &c::HarmonyToolCalls(), &c::AtemToolCalls(),
      &c::Atem15ToolCalls(),   &c::KimiToolCalls(),    &c::InklingToolCalls(),
      &c::CommandRToolCalls(), &c::Llama4ToolCalls()};
  for (const auto* format : formats) {
    const bool channel = format == &c::HarmonyToolCalls() || format == &c::InklingToolCalls() ||
                         format == &c::Atem15ToolCalls();
    EXPECT_EQ(c::NoToolsReasoningFormat(format), channel ? format : nullptr);
  }
  EXPECT_EQ(c::NoToolsReasoningFormat(nullptr), nullptr);
  // Gemma 4's format declares a reasoning channel, which the earlier
  // condition (reasoning markers without a <think> pair) caught.
  EXPECT_FALSE(c::GemmaToolCalls().reasoning_begin.empty());
  EXPECT_FALSE(c::GemmaToolCalls().channel_reasoning);
  EXPECT_FALSE(c::MistralToolCalls().channel_reasoning);
  EXPECT_FALSE(c::CommandRToolCalls().channel_reasoning);
  EXPECT_FALSE(c::Llama4ToolCalls().channel_reasoning);
  EXPECT_TRUE(c::HarmonyToolCalls().channel_reasoning);
  EXPECT_TRUE(c::InklingToolCalls().channel_reasoning);
  EXPECT_TRUE(c::Atem15ToolCalls().channel_reasoning);
  EXPECT_FALSE(c::Atem15ToolCalls().trim_wrapping_newline);
  EXPECT_TRUE(c::Atem15ToolCalls().repeat_reasoning);
  EXPECT_EQ(
      c::ToolCallsForTemplate("ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3"),
      &c::Atem15ToolCalls());
  EXPECT_TRUE(c::InklingToolCalls().rescue_stray_calls);
  EXPECT_FALSE(c::HarmonyToolCalls().rescue_stray_calls);
}

TEST(ToolCalls, HarmonyHeadersAreStructureAndReasoningIsTheAnalysisChannel) {
  struct Split {
    std::string reasoning, content;
    std::vector<c::ToolUsePart> calls;
    bool thinking = false;
    c::ToolInterpreter::Sink Sink() {
      return [this](c::ToolEvent event) {
        if (auto* t = std::get_if<c::TextPart>(&event))
          (thinking ? reasoning : content) += t->text;
        else if (auto* call = std::get_if<c::ToolUsePart>(&event))
          calls.push_back(std::move(*call));
        else
          thinking = std::holds_alternative<c::ToolReasoningBegin>(event);
        return true;
      };
    }
  };
  const std::string answer =
      "<|channel|>analysis<|message|>The user asks for the capital.<|end|>"
      "<|start|>assistant<|channel|>final<|message|>Paris";
  for (const std::size_t chunk : {std::size_t{1}, std::size_t{3}, answer.size()}) {
    for (const auto kind : {c::ToolChoiceKind::kNone, c::ToolChoiceKind::kAuto}) {
      c::ToolInterpreter parser(c::HarmonyToolCalls(), Request({kind, {}}), Limits());
      Split out;
      for (std::size_t at = 0; at < answer.size(); at += chunk)
        ASSERT_TRUE(parser.Push(std::string_view(answer).substr(at, chunk), out.Sink()));
      ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
      EXPECT_EQ(out.reasoning, "The user asks for the capital.") << chunk;
      EXPECT_EQ(out.content, "Paris") << chunk;
      EXPECT_TRUE(out.calls.empty());
    }
  }
  // A final answer without analysis, and a call after analysis.
  {
    c::ToolInterpreter parser(c::HarmonyToolCalls(), Request({c::ToolChoiceKind::kNone, {}}),
                              Limits());
    Split out;
    ASSERT_TRUE(parser.Push("<|channel|>final<|message|>Hello!", out.Sink()));
    ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
    EXPECT_EQ(out.content, "Hello!");
    EXPECT_TRUE(out.reasoning.empty());
  }
  {
    c::ToolInterpreter parser(c::HarmonyToolCalls(), Request(), Limits());
    Split out;
    ASSERT_TRUE(parser.Push(
        "<|channel|>analysis<|message|>Need the weather.<|end|><|start|>assistant<|channel|>"
        "commentary to=functions.lookup <|constrain|>json<|message|>{\"s\":\"paris\"}<|call|>",
        out.Sink()));
    ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
    EXPECT_EQ(out.reasoning, "Need the weather.");
    EXPECT_TRUE(out.content.empty()) << out.content;
    ASSERT_EQ(out.calls.size(), 1U);
    EXPECT_EQ(out.calls[0].name, "lookup");
  }
}

TEST(ToolCalls, HarmonyCommentaryAliasGemmaEscapesAndKimiCallIds) {
  // 1. A7: Harmony commentary to=functions.X without <|constrain|>json and with <|constrain|>json
  for (const std::string_view wire : {
           "<|channel|>commentary to=functions.lookup<|message|>{\"s\":\"paris\"}<|call|>",
           "<|channel|>commentary to=functions.lookup "
           "<|constrain|>json<|message|>{\"s\":\"paris\"}<|call|>",
           "<|channel|>commentary "
           "to=functions.lookup<|constrain|>json<|message|>{\"s\":\"paris\"}<|call|>",
       }) {
    c::ToolInterpreter parser(c::HarmonyToolCalls(), Request(), Limits());
    Output out;
    EXPECT_TRUE(parser.Allows(wire)) << wire;
    ASSERT_TRUE(parser.Push(wire, out.Sink())) << wire;
    ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink())) << wire;
    ASSERT_EQ(out.calls.size(), 1U) << wire;
    EXPECT_EQ(out.calls[0].name, "lookup");
    EXPECT_EQ(out.calls[0].input_json, R"({"s":"paris"})");
  }

  // 2. V1-M2: Gemma tool calls unescape \" and \\ inside <|"|>...<|"|> string arguments
  {
    const std::string gemma_wire =
        R"(<|tool_call>call:lookup{s:<|"|>say \"hello\" \\ world<|"|>}<tool_call|>)";
    c::ToolInterpreter parser(c::GemmaToolCalls(), Request(), Limits());
    Output out;
    ASSERT_TRUE(parser.Push(gemma_wire, out.Sink()));
    ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
    ASSERT_EQ(out.calls.size(), 1U);
    EXPECT_EQ(out.calls[0].name, "lookup");
    EXPECT_EQ(out.calls[0].input_json, R"({"s":"say \"hello\" \\ world"})");
  }

  // 3. V1-M3: Kimi tool call ID extracted from functions.name:idx
  {
    const std::string kimi_wire =
        "<|tool_calls_section_begin|><|tool_call_begin|>functions.lookup:0"
        "<|tool_call_argument_begin|>{\"s\":\"paris\"}<|tool_call_end|>"
        "<|tool_call_begin|>functions.other:7"
        "<|tool_call_argument_begin|>{}<|tool_call_end|><|tool_calls_section_end|>";
    c::ToolInterpreter parser(c::KimiToolCalls(), Request(), Limits());
    Output out;
    ASSERT_TRUE(parser.Push(kimi_wire, out.Sink()));
    ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
    ASSERT_EQ(out.calls.size(), 2U);
    EXPECT_EQ(out.calls[0].name, "lookup");
    EXPECT_EQ(out.calls[0].id, "functions.lookup:0");
    EXPECT_EQ(out.calls[1].name, "other");
    EXPECT_EQ(out.calls[1].id, "functions.other:7");
  }

  // 4. A16: Non-bare JSON envelope rejects non-object or multi-object payloads inside <tool_call>
  {
    for (const std::string_view bad_wire : {
             "<tool_call>[{\"name\":\"lookup\",\"arguments\":{}}]</tool_call>",
             "<tool_call>{\"name\":\"lookup\",\"arguments\":{}},"
             "{\"name\":\"other\",\"arguments\":{}}</tool_call>",
             "<tool_call>{{\"name\":\"lookup\",\"arguments\":{}}}</tool_call>",
             "<tool_call>\"name\":\"lookup\"</tool_call>",
         }) {
      c::ToolInterpreter parser(c::QwenJsonToolCalls(), Request(), Limits());
      EXPECT_FALSE(parser.Allows(bad_wire)) << bad_wire;
      Output out;
      EXPECT_FALSE(parser.Push(bad_wire, out.Sink())) << bad_wire;
    }
  }
}

TEST(ToolCalls, A2ExactByteEditPreservesTerminalLfAcrossFormats) {
  // Exact-byte edit payload ending with a terminal LF, plus edge cases:
  // empty, single LF, double trailing LF, and CRLF.
  const std::string edit_content =
      "def clamp(value: int, low: int, high: int) -> int:\n"
      "    if value < low:\n"
      "        return low\n"
      "    if value > high:\n"
      "        return high\n"
      "    return value\n";
  const std::vector<c::ToolDefinition> defs{{.name = "edit",
                                             .description = "Exact-byte file edit",
                                             .parameters_json =
                                                 R"({"type":"object","properties":{)"
                                                 R"("path":{"type":"string"},)"
                                                 R"("content":{"type":"string"}}})"}};
  auto req = c::ToolRequest::Create(defs, {}, true, Limits());
  ASSERT_TRUE(req.has_value()) << req.error();

  // 1. Qwen XML (trim_wrapping_newline = true): wrapping \n on each side is
  // stripped once, preserving the payload's own terminal LF at every split.
  {
    const std::string wire =
        "<tool_call>\n<function=edit>\n<parameter=path>\nclamp.py\n"
        "</parameter>\n<parameter=content>\n" +
        edit_content + "\n</parameter>\n</function>\n</tool_call>";
    for (std::size_t split = 0; split <= wire.size(); split += 7) {
      c::ToolInterpreter parser(c::QwenToolCalls(), *req, Limits());
      Output out;
      ASSERT_TRUE(parser.Push(std::string_view(wire).substr(0, split), out.Sink()));
      ASSERT_TRUE(parser.Push(std::string_view(wire).substr(split), out.Sink()));
      ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
      ASSERT_EQ(out.calls.size(), 1U);
      EXPECT_EQ(out.calls[0].name, "edit");
      auto parsed = j::Parse(out.calls[0].input_json, Limits());
      ASSERT_TRUE(parsed.has_value()) << out.calls[0].input_json;
      ASSERT_TRUE(parsed->root().find("content").has_value());
      EXPECT_EQ(parsed->root().find("content")->string(), edit_content);
      EXPECT_TRUE(parsed->root().find("content")->string().ends_with('\n'));
    }

    // Edge cases for wrapping-newline trim: "", "\n", "a\n\n", "a\r\n".
    for (const std::string_view payload : {"", "\n", "a\n\n", "a\r\n"}) {
      const std::string edge_wire = "<tool_call>\n<function=edit>\n<parameter=content>\n" +
                                    std::string(payload) +
                                    "\n</parameter>\n</function>\n</tool_call>";
      c::ToolInterpreter parser(c::QwenToolCalls(), *req, Limits());
      Output out;
      ASSERT_TRUE(parser.Push(edge_wire, out.Sink()));
      ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
      ASSERT_EQ(out.calls.size(), 1U);
      auto parsed = j::Parse(out.calls[0].input_json, Limits());
      ASSERT_TRUE(parsed.has_value());
      EXPECT_EQ(parsed->root().find("content")->string(), payload);
    }
  }

  // 2. Round-trip through RenderQwen38 -> ToolInterpreter preserves exact bytes + terminal LF.
  {
    std::string args_json = R"({"path":"clamp.py","content":)";
    j::AppendQuoted(edit_content, args_json);
    args_json += '}';
    c::Conversation conv;
    conv.tools = req->TemplateTools();
    conv.messages.push_back({.role = c::Role::kUser, .content = c::Content("Fix clamp.py")});
    conv.messages.push_back({.role = c::Role::kAssistant,
                             .content = c::Content(std::vector<c::MessagePart>{c::ToolUsePart{
                                 .id = "c1", .name = "edit", .input_json = args_json}})});
    conv.add_generation_prompt = false;
    auto projected = c::ProjectContent(conv, true);
    ASSERT_TRUE(projected.has_value()) << projected.error().reason;
    auto rendered = c::RenderQwen38(*projected);
    ASSERT_TRUE(rendered.has_value()) << rendered.error().reason;
    const auto call_pos = rendered->text.rfind("<tool_call>");
    ASSERT_NE(call_pos, std::string::npos);
    const auto call_end = rendered->text.find("</tool_call>", call_pos);
    ASSERT_NE(call_end, std::string::npos);
    const std::string_view emitted =
        std::string_view(rendered->text).substr(call_pos, call_end - call_pos + 12);
    c::ToolInterpreter parser(c::QwenToolCalls(), *req, Limits());
    Output out;
    ASSERT_TRUE(parser.Push(emitted, out.Sink()));
    ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
    ASSERT_EQ(out.calls.size(), 1U);
    auto parsed = j::Parse(out.calls[0].input_json, Limits());
    ASSERT_TRUE(parsed.has_value()) << out.calls[0].input_json;
    auto val = parsed->root().find("content");
    ASSERT_TRUE(val.has_value()) << out.calls[0].input_json;
    EXPECT_EQ(val->string(), edit_content);
  }

  // 3. Gemma object notation (<|"|>...<|"|>) and DSML (trim_wrapping_newline = false)
  // preserve exact bytes and terminal LF.
  {
    const std::string gemma_wire = "<|tool_call>call:edit{content:<|\"|>" + edit_content +
                                   "<|\"|>,path:<|\"|>clamp.py<|\"|>}<tool_call|>";
    c::ToolInterpreter parser(c::GemmaToolCalls(), *req, Limits());
    Output out;
    ASSERT_TRUE(parser.Push(gemma_wire, out.Sink()));
    ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
    ASSERT_EQ(out.calls.size(), 1U);
    auto parsed = j::Parse(out.calls[0].input_json, Limits());
    ASSERT_TRUE(parsed.has_value());
    EXPECT_EQ(parsed->root().find("content")->string(), edit_content);
  }
  {
    const std::string dsml_wire =
        "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"edit\">\n"
        "<｜DSML｜parameter name=\"path\" string=\"true\">clamp.py</｜DSML｜parameter>\n"
        "<｜DSML｜parameter name=\"content\" string=\"true\">" +
        edit_content + "</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
    c::ToolInterpreter parser(c::DsmlToolCalls(), *req, Limits());
    Output out;
    ASSERT_TRUE(parser.Push(dsml_wire, out.Sink()));
    ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
    ASSERT_EQ(out.calls.size(), 1U);
    auto parsed = j::Parse(out.calls[0].input_json, Limits());
    ASSERT_TRUE(parsed.has_value());
    EXPECT_EQ(parsed->root().find("content")->string(), edit_content);
  }
}

TEST(ToolCalls, A2FailingToolErrorPrefixAndRecoveryHistory) {
  const std::vector<c::ToolDefinition> defs{
      {.name = "run_tests",
       .description = "Run unit tests",
       .parameters_json = R"({"type":"object","properties":{}})"},
      {.name = "edit",
       .description = "Edit a file",
       .parameters_json = R"({"type":"object","properties":{"path":{"type":"string"}}})"}};
  auto req = c::ToolRequest::Create(defs, {}, true, Limits());
  ASSERT_TRUE(req.has_value()) << req.error();

  c::Conversation conv;
  conv.tools = req->TemplateTools();
  conv.messages.push_back({.role = c::Role::kUser, .content = c::Content("Fix the failing tests")});
  conv.messages.push_back({.role = c::Role::kAssistant,
                           .content = c::Content(std::vector<c::MessagePart>{c::ToolUsePart{
                               .id = "call_1", .name = "run_tests", .input_json = "{}"}})});
  conv.messages.push_back(
      {.role = c::Role::kTool,
       .content = c::Content(std::vector<c::MessagePart>{c::ToolResultPart{
           .tool_use_id = "call_1",
           .text = "FAIL: test_below_low (test_clamp.ClampTest)\nAssertionError: 10 != 0",
           .is_error = true}})});
  conv.messages.push_back(
      {.role = c::Role::kAssistant,
       .content = c::Content(std::vector<c::MessagePart>{c::ToolUsePart{
           .id = "call_2", .name = "edit", .input_json = R"({"path":"clamp.py"})"}})});
  conv.messages.push_back(
      {.role = c::Role::kTool,
       .content = c::Content(std::vector<c::MessagePart>{c::ToolResultPart{
           .tool_use_id = "call_2", .text = "edited clamp.py", .is_error = false}})});

  auto projected = c::ProjectContent(conv, true);
  ASSERT_TRUE(projected.has_value()) << projected.error().reason;

  // Setting a short SSO reasoning_effort (e.g. Claude Code output_config.effort = "medium")
  // after funding ProjectionStorageBytes must not fail with a false storage-bound error.
  {
    c::Conversation funded = conv;
    funded.max_projection_bytes = static_cast<std::size_t>(c::ProjectionStorageBytes(funded));
    funded.reasoning_effort = "medium";
    auto ok = c::ProjectContent(funded, true);
    ASSERT_TRUE(ok.has_value()) << ok.error().reason;
  }
  // Error prefix applied once on failing tool result, absent on succeeding tool result.
  ASSERT_EQ(projected->messages[2].content.text(),
            "[tool error] FAIL: test_below_low (test_clamp.ClampTest)\nAssertionError: 10 != 0");
  ASSERT_EQ(projected->messages[4].content.text(), "edited clamp.py");

  // Re-projecting an already normalized conversation must not duplicate [tool error].
  auto reprojected = c::ProjectContent(*projected, true);
  ASSERT_TRUE(reprojected.has_value()) << reprojected.error().reason;
  EXPECT_EQ(reprojected->messages[2].content.text(),
            "[tool error] FAIL: test_below_low (test_clamp.ClampTest)\nAssertionError: 10 != 0");

  auto rendered = c::RenderQwen38(*projected);
  ASSERT_TRUE(rendered.has_value()) << rendered.error().reason;
  EXPECT_NE(rendered->text.find("<tool_response>\n[tool error] FAIL: test_below_low"),
            std::string::npos);
  EXPECT_NE(rendered->text.find("<tool_response>\nedited clamp.py\n</tool_response>"),
            std::string::npos);
}

TEST(ToolCalls, A2UnforcedAutoExhaustionAndMalformedCallsFailExplicitly) {
  // Unforced auto mode must never silently drop a malformed or unclosed tool call
  // into an empty success at natural completion.
  for (const std::string_view bad : {
           "<tool_call>\n<function=lookup>\n<parameter=s>\nhello",
           "<tool_call>\n</tool_call>",
           "<tool_call>\n<function=lookup>\n<parameter=s>\na\n</parameter>\n"
           "<parameter=s>\nb\n</parameter>\n</function>\n</tool_call>",
       }) {
    c::ToolInterpreter parser(c::QwenToolCalls(), Request(), Limits());
    Output out;
    auto pushed = parser.Push(bad, out.Sink());
    if (pushed) {
      auto finished = parser.Finish(c::ToolFinish::kStop, out.Sink());
      EXPECT_FALSE(finished.has_value()) << bad;
    } else {
      EXPECT_FALSE(pushed.has_value());
    }
    EXPECT_TRUE(out.calls.empty()) << bad;
  }
}

TEST(ToolCalls, Inkling2MiniFormatStreamingAndStrayCallRescue) {
  EXPECT_EQ(
      c::ToolCallsForTemplate("53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc"),
      &c::InklingToolCalls());

  struct Split {
    std::string reasoning, content;
    std::vector<c::ToolUsePart> calls;
    bool thinking = false;
    c::ToolInterpreter::Sink Sink() {
      return [this](c::ToolEvent event) {
        if (auto* t = std::get_if<c::TextPart>(&event))
          (thinking ? reasoning : content) += t->text;
        else if (auto* call = std::get_if<c::ToolUsePart>(&event))
          calls.push_back(std::move(*call));
        else
          thinking = std::holds_alternative<c::ToolReasoningBegin>(event);
        return true;
      };
    }
  };

  // Reasoning + parallel tool calls, non-streaming and byte-by-byte streaming.
  const std::string reply =
      "<|message_model|><|content_thinking|>Need weather and time.<|end_message|>"
      "<|message_model|>lookup<|content_invoke_tool_json|>"
      R"({"name":"lookup","args":{"s":"NYC"}})"
      "<|end_message|>"
      "<|message_model|>lookup<|content_invoke_tool_json|>"
      R"({"name":"lookup","args":{"s":"BOS"}})"
      "<|end_message|><|content_model_end_sampling|>";
  for (const std::size_t chunk : {std::size_t{1}, std::size_t{5}, reply.size()}) {
    c::ToolInterpreter parser(c::InklingToolCalls(), Request(), Limits());
    Split out;
    for (std::size_t at = 0; at < reply.size(); at += chunk) {
      auto st = parser.Push(std::string_view(reply).substr(at, chunk), out.Sink());
      ASSERT_TRUE(st.has_value()) << st.error() << " chunk=" << chunk;
    }
    auto fin = parser.Finish(c::ToolFinish::kStop, out.Sink());
    ASSERT_TRUE(fin.has_value()) << fin.error() << " chunk=" << chunk;
    EXPECT_EQ(out.reasoning, "Need weather and time.") << chunk;
    EXPECT_TRUE(out.content.empty()) << out.content;
    ASSERT_EQ(out.calls.size(), 2U) << chunk;
    EXPECT_EQ(out.calls[0].name, "lookup");
    EXPECT_EQ(out.calls[0].input_json, R"({"s":"NYC"})");
    EXPECT_EQ(out.calls[1].name, "lookup");
    EXPECT_EQ(out.calls[1].input_json, R"({"s":"BOS"})");
  }

  // Reasoning + direct text answer (disambiguates <|message_model|> vs
  // <|message_model|><|content_text|>).
  const std::string text_reply =
      "<|message_model|><|content_thinking|>Simple.<|end_message|>"
      "<|message_model|><|content_text|>The answer is 42.<|end_message|>"
      "<|content_model_end_sampling|>";
  for (const std::size_t chunk : {std::size_t{1}, std::size_t{17}, text_reply.size()}) {
    c::ToolInterpreter parser(c::InklingToolCalls(), Request(), Limits());
    Split out;
    for (std::size_t at = 0; at < text_reply.size(); at += chunk) {
      auto st = parser.Push(std::string_view(text_reply).substr(at, chunk), out.Sink());
      ASSERT_TRUE(st.has_value()) << st.error() << " chunk=" << chunk;
    }
    ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
    EXPECT_EQ(out.reasoning, "Simple.") << chunk;
    EXPECT_EQ(out.content, "The answer is 42.") << chunk;
    EXPECT_TRUE(out.calls.empty());
  }

  // Mismatched prefix name vs JSON name fails explicitly.
  {
    c::ToolInterpreter parser(c::InklingToolCalls(), Request(), Limits());
    Split out;
    auto st = parser.Push(
        "<|message_model|>lookup<|content_invoke_tool_json|>"
        R"({"name":"other","args":{"s":"x"}}<|end_message|>)",
        out.Sink());
    EXPECT_FALSE(st.has_value());
  }

  // No-tools request (empty definitions + kNone): stray tool-call markup is rescued cleanly.
  auto no_tools = c::ToolRequest::Create({}, {c::ToolChoiceKind::kNone, {}}, false, Limits());
  ASSERT_TRUE(no_tools.has_value());
  const std::string stray_reply =
      "<|message_model|><|content_thinking|>Let me check.<|end_message|>"
      "<|message_model|>python<|content_invoke_tool_json|>"
      R"({"name":"python","args":{"code":"1+1"}})"
      "<|end_message|>"
      "<|message_model|><|content_text|>The sum is 2.<|end_message|>"
      "<|content_model_end_sampling|>";
  for (const std::size_t chunk : {std::size_t{1}, std::size_t{7}, stray_reply.size()}) {
    c::ToolInterpreter parser(c::InklingToolCalls(), *no_tools, Limits());
    Split out;
    for (std::size_t at = 0; at < stray_reply.size(); at += chunk) {
      auto st = parser.Push(std::string_view(stray_reply).substr(at, chunk), out.Sink());
      ASSERT_TRUE(st.has_value()) << st.error() << " chunk=" << chunk;
    }
    auto fin = parser.Finish(c::ToolFinish::kStop, out.Sink());
    ASSERT_TRUE(fin.has_value()) << fin.error() << " chunk=" << chunk;
    EXPECT_EQ(out.reasoning, "Let me check.") << chunk;
    EXPECT_EQ(out.content, "The sum is 2.") << chunk;
    EXPECT_TRUE(out.calls.empty());
  }

  // Unclosed stray call on a no-tools request drops cleanly at Finish(kStop).
  {
    c::ToolInterpreter parser(c::InklingToolCalls(), *no_tools, Limits());
    Split out;
    ASSERT_TRUE(
        parser.Push("<|message_model|><|content_text|>Hello<|end_message|>"
                    "<|message_model|>search<|content_invoke_tool_json|>{\"name\":\"search\"",
                    out.Sink()));
    EXPECT_TRUE(parser.CanStop());
    ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
    EXPECT_EQ(out.content, "Hello");
    EXPECT_TRUE(out.calls.empty());
  }

  // When tools ARE declared and tool_choice is kNone, tool calls are still refused.
  {
    c::ToolInterpreter parser(c::InklingToolCalls(), Request({c::ToolChoiceKind::kNone, {}}),
                              Limits());
    Split out;
    auto st = parser.Push(
        "<|message_model|>lookup<|content_invoke_tool_json|>"
        R"({"name":"lookup","args":{"s":"x"}}<|end_message|>)",
        out.Sink());
    EXPECT_FALSE(st.has_value());
  }
}

TEST(ToolCalls, CommandR7bFormatStreamingAndBlockScoping) {
  EXPECT_EQ(
      c::ToolCallsForTemplate("3732db8c378e5817a7b03183b0d80baaebce13a59b3a947336fd70572ce94ef3"),
      &c::CommandRToolCalls());

  struct Split {
    std::string reasoning, content;
    std::vector<c::ToolUsePart> calls;
    bool thinking = false;
    c::ToolInterpreter::Sink Sink() {
      return [this](c::ToolEvent event) {
        if (auto* t = std::get_if<c::TextPart>(&event))
          (thinking ? reasoning : content) += t->text;
        else if (auto* call = std::get_if<c::ToolUsePart>(&event))
          calls.push_back(std::move(*call));
        else
          thinking = std::holds_alternative<c::ToolReasoningBegin>(event);
        return true;
      };
    }
  };

  // Reasoning + parallel JSON array action block, streaming and non-streaming.
  const std::string reply =
      "<|START_THINKING|>Plan two lookups.<|END_THINKING|>"
      "<|START_ACTION|>[\n"
      R"(    {"tool_call_id": "0", "tool_name": "lookup", "parameters": {"s": "paris"}},)"
      "\n"
      R"(    {"tool_call_id": "1", "tool_name": "lookup", "parameters": {"s": "london"}})"
      "\n]<|END_ACTION|>";
  for (const std::size_t chunk : {std::size_t{1}, std::size_t{7}, reply.size()}) {
    c::ToolInterpreter parser(c::CommandRToolCalls(), Request(), Limits());
    Split out;
    for (std::size_t at = 0; at < reply.size(); at += chunk) {
      auto st = parser.Push(std::string_view(reply).substr(at, chunk), out.Sink());
      ASSERT_TRUE(st.has_value()) << st.error() << " chunk=" << chunk;
    }
    auto fin = parser.Finish(c::ToolFinish::kStop, out.Sink());
    ASSERT_TRUE(fin.has_value()) << fin.error() << " chunk=" << chunk;
    EXPECT_EQ(out.reasoning, "Plan two lookups.") << chunk;
    EXPECT_TRUE(out.content.empty());
    ASSERT_EQ(out.calls.size(), 2U);
    EXPECT_EQ(out.calls[0].name, "lookup");
    EXPECT_EQ(out.calls[0].input_json, R"({"s":"paris"})");
    EXPECT_EQ(out.calls[1].name, "lookup");
    EXPECT_EQ(out.calls[1].input_json, R"({"s":"london"})");
  }

  // Direct response with curly braces in answer text: require_block keeps '{' as ordinary text.
  {
    c::ToolInterpreter parser(c::CommandRToolCalls(), Request(), Limits());
    Split out;
    const std::string text = "<|START_RESPONSE|>Use {\"key\": 1} in JSON.<|END_RESPONSE|>";
    ASSERT_TRUE(parser.Push(text, out.Sink()));
    ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
    EXPECT_EQ(out.content, "Use {\"key\": 1} in JSON.");
    EXPECT_TRUE(out.calls.empty());
  }

  // Constrained named choice rejects undeclared tool names.
  {
    c::ToolInterpreter parser(c::CommandRToolCalls(),
                              Request({c::ToolChoiceKind::kNamed, "lookup"}), Limits());
    Split out;
    auto st = parser.Push(
        R"(<|START_ACTION|>[{"tool_name": "wrong", "parameters": {"s": "x"}}]<|END_ACTION|>)",
        out.Sink());
    EXPECT_FALSE(st.has_value());
  }
}

TEST(ToolCalls, Llama4ScoutPythonicCallsStreamingAndProseDemotion) {
  EXPECT_EQ(
      c::ToolCallsForTemplate("93c6a232af67e2b3bc9218179ec3fea5176ec88b2a4a4fb66e51feb2ef63c0bd"),
      &c::Llama4ToolCalls());

  // Parallel Pythonic calls with strings (double & single quotes), numbers, bools, None, lists,
  // dicts.
  const std::string reply =
      R"([lookup(s="Vancouver", n=3, flag=True, empty=None, tags=['a', "b"], meta={'k': 1.5}), )"
      R"(lookup(s='Boston'))";
  const std::string full_reply = reply + "]";
  for (const std::size_t chunk : {std::size_t{1}, std::size_t{4}, full_reply.size()}) {
    c::ToolInterpreter parser(c::Llama4ToolCalls(), Request(), Limits());
    Output out;
    for (std::size_t at = 0; at < full_reply.size(); at += chunk) {
      auto st = parser.Push(std::string_view(full_reply).substr(at, chunk), out.Sink());
      ASSERT_TRUE(st.has_value()) << st.error() << " chunk=" << chunk;
    }
    auto fin = parser.Finish(c::ToolFinish::kStop, out.Sink());
    ASSERT_TRUE(fin.has_value()) << fin.error() << " chunk=" << chunk;
    EXPECT_TRUE(out.text.empty());
    ASSERT_EQ(out.calls.size(), 2U) << chunk;
    EXPECT_EQ(out.calls[0].name, "lookup");
    EXPECT_EQ(
        out.calls[0].input_json,
        R"({"s":"Vancouver","n":3,"flag":true,"empty":null,"tags":["a","b"],"meta":{"k":1.5}})");
    EXPECT_EQ(out.calls[1].name, "lookup");
    EXPECT_EQ(out.calls[1].input_json, R"({"s":"Boston"})");
  }

  // Zero-argument call.
  {
    c::ToolInterpreter parser(c::Llama4ToolCalls(), Request(), Limits());
    Output out;
    ASSERT_TRUE(parser.Push("[lookup()]", out.Sink()));
    ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
    ASSERT_EQ(out.calls.size(), 1U);
    EXPECT_EQ(out.calls[0].name, "lookup");
    EXPECT_EQ(out.calls[0].input_json, "{}");
  }

  // Prose starting with '[' or containing '[' demotes cleanly in auto mode.
  for (const std::string_view prose :
       {"[Note] Here is the answer.", "See [1] for details.", "[1, 2, 3]"}) {
    c::ToolInterpreter parser(c::Llama4ToolCalls(), Request(), Limits());
    Output out;
    ASSERT_TRUE(parser.Push(prose, out.Sink())) << prose;
    ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink())) << prose;
    EXPECT_EQ(out.text, prose);
    EXPECT_TRUE(out.calls.empty()) << prose;
  }

  // Parallel=false rejects a second call in the list.
  {
    c::ToolInterpreter parser(c::Llama4ToolCalls(), Request({c::ToolChoiceKind::kAuto, {}}, false),
                              Limits());
    Output out;
    auto st = parser.Push(R"([lookup(s="a"), lookup(s="b")])", out.Sink());
    EXPECT_FALSE(st.has_value());
  }

  // Constrained named choice enforces tool name, including multi-call lists and leading whitespace.
  {
    c::ToolInterpreter parser(c::Llama4ToolCalls(), Request({c::ToolChoiceKind::kNamed, "lookup"}),
                              Limits());
    EXPECT_FALSE(parser.Allows(R"([wrong(s="a")])"));
    EXPECT_TRUE(parser.Allows(R"([lookup(s="a")])"));
    EXPECT_TRUE(parser.Allows(R"([ lookup(s="a")])"));
    EXPECT_FALSE(parser.Allows(R"raw([lookup(s="a")))raw"));
    Output out;
    const std::string multi = R"([lookup(s="a"), lookup(s="b")])";
    for (std::size_t at = 0; at < multi.size(); ++at) {
      auto st = parser.Push(std::string_view(multi).substr(at, 1), out.Sink());
      ASSERT_TRUE(st.has_value()) << st.error() << " at=" << at;
    }
    ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
    ASSERT_EQ(out.calls.size(), 2U);
    EXPECT_EQ(out.calls[0].input_json, R"({"s":"a"})");
    EXPECT_EQ(out.calls[1].input_json, R"({"s":"b"})");
  }

  // Adversarial Pythonic cases: escaped backslashes before quotes, Unicode escapes,
  // trailing arg comma, unbalanced delimiters, malformed numbers, and deep nesting.
  {
    const std::string adv =
        R"([lookup(s="a\"b\\c", t='x\'y\\', u="\u0041\uD83D\uDE00", n=-1.25e+2,)])";
    c::ToolInterpreter parser(c::Llama4ToolCalls(), Request(), Limits());
    Output out;
    for (std::size_t at = 0; at < adv.size(); ++at) {
      auto st = parser.Push(std::string_view(adv).substr(at, 1), out.Sink());
      ASSERT_TRUE(st.has_value()) << st.error() << " at=" << at;
    }
    ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
    ASSERT_EQ(out.calls.size(), 1U);
    EXPECT_EQ(
        out.calls[0].input_json,
        "{\"s\":\"a\\\"b\\\\c\",\"t\":\"x'y\\\\\",\"u\":\"A\xF0\x9F\x98\x80\",\"n\":-1.25e+2}");
  }

  // Unbalanced delimiter demotes immediately in auto mode without buffering the rest of the reply.
  {
    c::ToolInterpreter parser(c::Llama4ToolCalls(), Request(), Limits());
    Output out;
    ASSERT_TRUE(parser.Push(R"([lookup(s="a")) trailing text)", out.Sink()));
    EXPECT_FALSE(out.text.empty());
    ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink()));
    EXPECT_EQ(out.text, R"([lookup(s="a")) trailing text)");
    EXPECT_TRUE(out.calls.empty());
  }

  // Malformed Pythonic calls and prose starting with [ident(...)] demote cleanly in auto mode.
  for (const std::string_view bad : {
           "[something(not_a_call)]",
           "[lookup(s=01)]",
           "[lookup(s=1.)]",
           "[lookup(s=1e)]",
           "[lookup(s=\"unterminated)]",
           "[lookup(s=\"a\"),]",
           "[lookup(s=[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[1]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]])]",
       }) {
    auto lim = Limits();
    lim.max_depth = 16;
    c::ToolInterpreter parser(c::Llama4ToolCalls(), Request(), lim);
    Output out;
    ASSERT_TRUE(parser.Push(bad, out.Sink())) << bad;
    ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, out.Sink())) << bad;
    EXPECT_EQ(out.text, bad);
    EXPECT_TRUE(out.calls.empty()) << bad;
  }
}

TEST(ToolCalls, Atem15StringArgsWhitespaceAndMultiMessageRecipients) {
  auto def_file = c::ToolDefinition{
      .name = "write_file",
      .description = "Write a file",
      .parameters_json =
          R"({"type":"object","properties":{"path":{"type":"string"},"zip":{"type":"string"},"flag":{"type":"string"},"meta":{"type":"string"},"body":{"type":"string"}}})"};
  auto def_info = c::ToolDefinition{
      .name = "get_info",
      .description = "Get info",
      .parameters_json = R"({"type":"object","properties":{"zip":{"type":"string"}}})"};
  const std::vector<c::ToolDefinition> defs{def_file, def_info};
  auto req =
      c::ToolRequest::Create(defs, {.kind = c::ToolChoiceKind::kAuto, .name = {}}, true, Limits());
  ASSERT_TRUE(req.has_value()) << req.error();

  const std::string reply =
      " to=self<|message|>plan first<|eom|>"
      "<|start|>assistant to=commentary<|message|>Checking files.<|eom|>"
      "<|start|>assistant to=self<|message|>re-enter reasoning<|eom|>"
      "<|start|>assistant to=write_file<|message|>"
      "<atem:function_calls>\n"
      "<atem:invoke name=\"write_file\">\n"
      "<atem:parameter name=\"path\">package.json</atem:parameter>\n"
      "<atem:parameter name=\"zip\">90210</atem:parameter>\n"
      "<atem:parameter name=\"flag\">true</atem:parameter>\n"
      "<atem:parameter name=\"meta\">{\"name\":\"app\"}</atem:parameter>\n"
      "<atem:parameter name=\"body\">\n  line1\n  line2\n</atem:parameter>\n"
      "</atem:invoke>\n"
      "</atem:function_calls><|eom|>"
      "<|start|>assistant to=get_info<|message|>"
      "<atem:function_calls>\n"
      "<atem:invoke name=\"get_info\">\n"
      "<atem:parameter name=\"zip\">90210</atem:parameter>\n"
      "</atem:invoke>\n"
      "</atem:function_calls><|eot|>";

  for (const std::size_t chunk : {reply.size(), std::size_t{1}, std::size_t{3}, std::size_t{7}}) {
    std::string reasoning;
    std::string content;
    std::vector<c::ToolUsePart> calls;
    bool thinking = false;
    c::ToolInterpreter parser(c::Atem15ToolCalls(), *req, Limits());
    const c::ToolInterpreter::Sink sink = [&](c::ToolEvent event) -> c::ToolInterpreter::Flow {
      if (auto* t = std::get_if<c::TextPart>(&event)) {
        (thinking ? reasoning : content) += t->text;
      } else if (auto* call = std::get_if<c::ToolUsePart>(&event)) {
        calls.push_back(std::move(*call));
      } else {
        thinking = std::holds_alternative<c::ToolReasoningBegin>(event);
      }
      return true;
    };
    for (std::size_t at = 0; at < reply.size(); at += chunk) {
      const auto st = parser.Push(std::string_view(reply).substr(at, chunk), sink);
      ASSERT_TRUE(st.has_value()) << st.error() << " chunk=" << chunk << " at=" << at;
    }
    ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, sink)) << " chunk=" << chunk;
    EXPECT_EQ(reasoning, "plan firstre-enter reasoning") << " chunk=" << chunk;
    EXPECT_EQ(content, "Checking files.") << " chunk=" << chunk;
    ASSERT_EQ(calls.size(), 2U) << " chunk=" << chunk;
    EXPECT_EQ(calls[0].name, "write_file");
    EXPECT_EQ(
        calls[0].input_json,
        R"({"path":"package.json","zip":"90210","flag":"true","meta":"{\"name\":\"app\"}","body":"\n  line1\n  line2\n"})")
        << " chunk=" << chunk;
    EXPECT_EQ(calls[1].name, "get_info");
    EXPECT_EQ(calls[1].input_json, R"({"zip":"90210"})") << " chunk=" << chunk;
  }
}

TEST(ToolCalls, Atem15NativeRendererIsEscCleanAndValidatesEffort) {
  const auto* tmpl =
      c::FindTemplate("ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3");
  ASSERT_NE(tmpl, nullptr);
  EXPECT_EQ(tmpl->tool_calls, &c::Atem15ToolCalls());

  c::Conversation conv;
  conv.reasoning_effort = "high";
  conv.messages.push_back(
      {.role = c::Role::kUser,
       .content = c::Content("Keep <|eot|> and <image> and <video> intact in tokenizer.json")});
  const auto rendered = c::RenderMuseGlimmer15(conv);
  ASSERT_TRUE(rendered.has_value()) << rendered.error().ToString();
  EXPECT_NE(rendered->text.find("Reasoning strength: 256."), std::string::npos);

  ASSERT_NE(tmpl->render_with_now, nullptr);
  const auto dated = tmpl->render_with_now(
      conv, llmp::chat::jinja::CivilTime{.year = 2026, .month = 12, .day = 22});
  ASSERT_TRUE(dated.has_value()) << dated.error().ToString();
  EXPECT_NE(dated->text.find("Current date: 2026-12-22."), std::string::npos);
  const std::string_view payload = "Keep <|eot|> and <image> and <video> intact in tokenizer.json";
  const std::size_t pos = rendered->text.find(payload);
  ASSERT_NE(pos, std::string::npos);
  // Confirm the literal `<|eot|>` inside user text is NOT marked as a special span.
  for (const auto& sp : rendered->specials) {
    EXPECT_TRUE(sp.offset + sp.length <= pos || sp.offset >= pos + payload.size())
        << "user payload overlapped special span at " << sp.offset;
  }

  c::Conversation none_effort = conv;
  none_effort.reasoning_effort = "none";
  const auto none_rendered = c::RenderMuseGlimmer15(none_effort);
  ASSERT_TRUE(none_rendered.has_value()) << none_rendered.error().ToString();
  EXPECT_NE(none_rendered->text.find("Reasoning strength: 512."), std::string::npos);

  c::Conversation bad = conv;
  bad.reasoning_effort = "invalid_effort";
  EXPECT_FALSE(c::RenderMuseGlimmer15(bad).has_value());
}

TEST(ToolCalls, Atem15NamedAndEmptyRecipientEdgeCases) {
  auto def_fn = c::ToolDefinition{
      .name = "read_file",
      .description = "Read a file",
      .parameters_json = R"({"type":"object","properties":{"path":{"type":"string"}}})"};
  const std::vector<c::ToolDefinition> defs{def_fn};
  auto req_named = c::ToolRequest::Create(
      defs, {.kind = c::ToolChoiceKind::kNamed, .name = "read_file"}, true, Limits());
  ASSERT_TRUE(req_named.has_value()) << req_named.error();
  const auto trigger = c::ToolTriggerFor(c::Atem15ToolCalls(), *req_named);
  EXPECT_TRUE(trigger.required);
  EXPECT_EQ(trigger.name, "read_file");

  // An empty recipient header ` to=<|message|>` must not block scanning a real header after it.
  auto req_auto =
      c::ToolRequest::Create(defs, {.kind = c::ToolChoiceKind::kAuto, .name = {}}, true, Limits());
  ASSERT_TRUE(req_auto.has_value()) << req_auto.error();
  const std::string reply =
      "literal to=<|message|> then"
      "<|start|>assistant to=read_file<|message|>"
      "<atem:function_calls>\n<atem:invoke name=\"read_file\">\n"
      "<atem:parameter name=\"path\">a.txt</atem:parameter>\n"
      "</atem:invoke>\n</atem:function_calls><|eot|>";
  std::string content;
  std::vector<c::ToolUsePart> calls;
  c::ToolInterpreter parser(c::Atem15ToolCalls(), *req_auto, Limits());
  const c::ToolInterpreter::Sink sink = [&](c::ToolEvent event) -> c::ToolInterpreter::Flow {
    if (auto* t = std::get_if<c::TextPart>(&event))
      content += t->text;
    else if (auto* call = std::get_if<c::ToolUsePart>(&event))
      calls.push_back(std::move(*call));
    return true;
  };
  ASSERT_TRUE(parser.Push(reply, sink)) << parser.error().value_or("");
  ASSERT_TRUE(parser.Finish(c::ToolFinish::kStop, sink));
  EXPECT_EQ(content, "literal to=<|message|> then");
  ASSERT_EQ(calls.size(), 1U);
  EXPECT_EQ(calls[0].name, "read_file");
  EXPECT_EQ(calls[0].input_json, R"({"path":"a.txt"})");
}

}  // namespace
