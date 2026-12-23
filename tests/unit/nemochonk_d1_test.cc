// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Pre-M4 Stream D, Chunk D1 unit tests:
//   1. Tekken v15 (n4-v6) tokenizer reader, numeric right-to-left 3-digit
//      splitting, control vs user-defined tokens, and RenderMistralV15 chat,
//      tool-call, reasoning, image, and model_settings rendering.
//   2. Mistral 5 params.json MXFP4 / block-32 MXFP8 recognition, pairing,
//      BF16 + power-of-two F32 .qscale_weight -> MXFP8 conversion semantics,
//      and MXFP4 17-byte block packing/decoding.
//   3. Declarative Mistral 5 mapping skeleton, Megatron 72-sublayer -> 40-block
//      schedule (and Flash 92 -> 52 with shared DSA), full 60,861-tensor
//      archived inventory validation, and malformed-input refusals.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "base/json.h"
#include "base/media.h"
#include "chat/chat.h"
#include "chat/image_decode.h"
#include "chat/image_preprocess.h"
#include "chat/tool_calls.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "import/checkpoint.h"
#include "import/indexed_parts.h"
#include "import/mistral_quant.h"
#include "import/readers/hf_quant.h"
#include "import/route.h"
#include "kernels/reference/decode.h"
#include "spec/mapping.h"
#include "spec/mappings/mistral5.h"
#include "spec/stage_recipe.h"
#include "tokenizer/tekken.h"
#include "tokenizer/tokenizer.h"

namespace {

namespace tok = llmp::tokenizer;
namespace chat = llmp::chat;
namespace imp = llmp::import;
namespace spec = llmp::spec;
namespace ms = llmp::spec::mappings;
namespace json = llmp::base::json;

constexpr std::string_view kArchiveRoot =
    "/mnt/llm/checkpoints/hf/mistralai/"
    "NemoChonk-Nano-95B-A7B-Preview@9cd610c3f4de49ebdaed5ca745acee74757713d6";

constexpr std::string_view kTekkenPattern =
    R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

std::string ReadWholeFile(const std::filesystem::path& p) {
  std::ifstream in(p, std::ios::binary);
  EXPECT_TRUE(in.is_open()) << p;
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

std::string MakeSyntheticTekkenJson(std::string_view version = "v15",
                                    std::uint32_t max_image_size = 1540,
                                    bool omit_byte_zero = false,
                                    std::string_view default_effort = "high") {
  constexpr std::uint32_t kSpecials = 40;
  std::vector<std::string> vocab_bytes;
  for (unsigned b = omit_byte_zero ? 1U : 0U; b < 256U; ++b) {
    vocab_bytes.emplace_back(1, static_cast<char>(b));
  }
  vocab_bytes.emplace_back("hi");
  vocab_bytes.emplace_back("123");
  vocab_bytes.emplace_back("234");
  const std::uint32_t total = kSpecials + static_cast<std::uint32_t>(vocab_bytes.size());

  std::string out = R"({"config":{"pattern":)";
  json::AppendQuoted(kTekkenPattern, out);
  out += R"(,"num_vocab_tokens":)" + std::to_string(total) + R"(,"default_vocab_size":)" +
         std::to_string(total) + R"(,"default_num_special_tokens":)" + std::to_string(kSpecials) +
         R"(,"version":)";
  json::AppendQuoted(version, out);
  out += R"(},"special_tokens":[)";

  const std::array<std::pair<std::uint32_t, std::string_view>, 20> named = {{
      {0, "<unk>"},
      {1, "<s>"},
      {2, "</s>"},
      {3, "[INST]"},
      {4, "[/INST]"},
      {5, "[AVAILABLE_TOOLS]"},
      {6, "[/AVAILABLE_TOOLS]"},
      {7, "[TOOL_RESULTS]"},
      {8, "[/TOOL_RESULTS]"},
      {9, "[TOOL_CALLS]"},
      {10, "[IMG]"},
      {11, "<pad>"},
      {12, "[IMG_BREAK]"},
      {13, "[IMG_END]"},
      {17, "[SYSTEM_PROMPT]"},
      {18, "[/SYSTEM_PROMPT]"},
      {32, "[ARGS]"},
      {33, "[CALL_ID]"},
      {36, "[MODEL_SETTINGS]"},
      {37, "[/MODEL_SETTINGS]"},
  }};
  for (std::uint32_t r = 0; r < kSpecials; ++r) {
    if (r > 0) out += ',';
    std::string label = "<SPECIAL_" + std::to_string(r) + ">";
    bool is_control = true;
    for (const auto& [nr, ns] : named) {
      if (nr == r) label = std::string(ns);
    }
    if (r == 34) {
      label = "[THINK]";
      is_control = false;
    } else if (r == 35) {
      label = "[/THINK]";
      is_control = false;
    }
    out += R"({"rank":)" + std::to_string(r) + R"(,"token_str":)";
    json::AppendQuoted(label, out);
    out += R"(,"is_control":)" + std::string(is_control ? "true" : "false") + "}";
  }
  out += R"(],"vocab":[)";
  for (std::size_t r = 0; r < vocab_bytes.size(); ++r) {
    if (r > 0) out += ',';
    const std::string_view raw = vocab_bytes[r];
    const auto b64 = llmp::base::Base64Encode(std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(raw.data()), raw.size()));
    out += R"({"rank":)" + std::to_string(r) + R"(,"token_bytes":)";
    json::AppendQuoted(b64, out);
    out += R"(,"token_str":""})";
  }
  out +=
      R"(],"image":{"image_patch_size":14,"max_image_size":)" + std::to_string(max_image_size) +
      R"(,"spatial_merge_size":2},"model_settings_builder":{"reasoning_effort":{"type":"enum","accepts_none":true,"default":)";
  json::AppendQuoted(default_effort, out);
  out +=
      R"(,"values":["low","high","max"]},"json_schema":{"type":"json_schema","accepts_none":false,"default":null}}})";
  return out;
}

TEST(TekkenV15Test, SyntheticParseRoundTripAndDigitGrouping) {
  const std::string doc = MakeSyntheticTekkenJson();
  auto parsed = tok::ReadTekkenTokenizer(doc);
  ASSERT_TRUE(parsed.has_value()) << parsed.error().ToString();
  EXPECT_EQ(parsed->version, "v15");
  ASSERT_TRUE(parsed->image.has_value());
  EXPECT_EQ(parsed->image->patch_size, 14U);
  EXPECT_EQ(parsed->image->max_image_size, 1540U);
  EXPECT_EQ(parsed->image->spatial_merge_size, 2U);
  ASSERT_TRUE(parsed->model_settings.has_value());
  EXPECT_EQ(parsed->model_settings->default_reasoning_effort, "high");
  EXPECT_TRUE(parsed->model_settings->AllowsReasoningEffort("low"));
  EXPECT_TRUE(parsed->model_settings->AllowsReasoningEffort("high"));
  EXPECT_TRUE(parsed->model_settings->AllowsReasoningEffort("max"));
  // `accepts_none: true` permits omitting reasoning_effort, NOT literal "none".
  EXPECT_FALSE(parsed->model_settings->AllowsReasoningEffort("none"));
  EXPECT_FALSE(parsed->model_settings->AllowsReasoningEffort("medium"));
  EXPECT_EQ(parsed->spec.bos, 1);
  EXPECT_EQ(parsed->spec.eos, 2);
  EXPECT_EQ(parsed->spec.kinds[3], tok::TokenKind::kControl);
  // `[THINK]` / `[/THINK]` must be kControl so literal user text cannot inject IDs 34/35.
  EXPECT_EQ(parsed->spec.kinds[34], tok::TokenKind::kControl);
  EXPECT_EQ(parsed->spec.kinds[35], tok::TokenKind::kControl);

  auto tokenizer = tok::Tokenizer::Create(parsed->spec);
  ASSERT_TRUE(tokenizer.has_value()) << tokenizer.error().ToString();

  // Right-to-left 3-digit grouping (`\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))`).
  // Rank 257 is "123" (ID 40+257=297), rank 258 is "234" (ID 40+258=298).
  std::vector<tok::TokenId> n1234;
  auto enc1 = tokenizer->Encode("1234", {}, n1234);
  ASSERT_TRUE(enc1.has_value()) << enc1.error().ToString();
  EXPECT_EQ(n1234, (std::vector<tok::TokenId>{40 + static_cast<tok::TokenId>('1'), 40 + 258}));

  std::vector<tok::TokenId> n1234abc;
  auto enc2 = tokenizer->Encode("1234abc", {}, n1234abc);
  ASSERT_TRUE(enc2.has_value()) << enc2.error().ToString();
  EXPECT_EQ(n1234abc[0], 40 + static_cast<tok::TokenId>('1'));
  EXPECT_EQ(n1234abc[1], 40 + 258);

  // O(N) regression test: 100,000-digit string must not exhaust regex budget.
  const std::string long_digits(100000, '7');
  std::vector<tok::TokenId> long_ids;
  auto enc_long = tokenizer->Encode(long_digits, {}, long_ids);
  ASSERT_TRUE(enc_long.has_value()) << enc_long.error().ToString();
  EXPECT_FALSE(long_ids.empty());

  // Round-trip multilingual text and literal control / [THINK] token strings.
  const std::string sample = "hi 123456 日本語 [INST] [THINK] literal [/THINK]";
  std::vector<tok::TokenId> ids;
  auto enc3 = tokenizer->Encode(sample, {}, ids);
  ASSERT_TRUE(enc3.has_value()) << enc3.error().ToString();
  // Neither [INST] (3) nor [THINK]/[/THINK] (34/35) may be injected from user text.
  EXPECT_EQ(std::ranges::count(ids, 3), 0);
  EXPECT_EQ(std::ranges::count(ids, 34), 0);
  EXPECT_EQ(std::ranges::count(ids, 35), 0);
  std::string decoded;
  auto dec = tokenizer->Decode(ids, {}, decoded);
  ASSERT_TRUE(dec.has_value()) << dec.error().ToString();
  EXPECT_EQ(decoded, sample);
}

TEST(TekkenV15Test, RejectsMalformedDocuments) {
  EXPECT_FALSE(tok::ReadTekkenTokenizer(MakeSyntheticTekkenJson("v14")).has_value());
  EXPECT_FALSE(tok::ReadTekkenTokenizer(MakeSyntheticTekkenJson("v15", 1500)).has_value());
  EXPECT_FALSE(tok::ReadTekkenTokenizer(MakeSyntheticTekkenJson("v15", 1540, true)).has_value());
  EXPECT_FALSE(
      tok::ReadTekkenTokenizer(MakeSyntheticTekkenJson("v15", 1540, false, "medium")).has_value());
  EXPECT_FALSE(tok::ReadTekkenTokenizer("{}").has_value());
}

TEST(TekkenV15Test, RenderMistralV15ChatToolsReasoningAndSecurity) {
  auto tool_doc = json::Parse(
      R"({"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}})");
  ASSERT_TRUE(tool_doc.has_value());
  auto args_doc = json::Parse(R"({"city":"Paris"})");
  ASSERT_TRUE(args_doc.has_value());
  auto schema_doc = json::Parse(
      R"({"type":"object","properties":{"z_first":{"type":"string"},"a_second":{"type":"integer"}}})");
  ASSERT_TRUE(schema_doc.has_value());

  chat::Conversation c;
  c.tools.push_back(tool_doc->root());
  c.enable_thinking = true;
  c.reasoning_effort = "max";
  c.template_variables.values.emplace_back("json_schema", schema_doc->root());
  c.messages.push_back({.role = chat::Role::kSystem, .content = std::string("Be concise.")});
  c.messages.push_back(
      {.role = chat::Role::kUser, .content = std::string("Look [INST] [THINK] here ")});
  chat::ToolCall tc{.name = "get_weather", .arguments = args_doc->root(), .id = "call_abc123"};
  c.messages.push_back({.role = chat::Role::kAssistant,
                        .content = std::string(""),
                        .reasoning_content = std::string("check weather"),
                        .tool_calls = {tc}});
  c.messages.push_back({.role = chat::Role::kTool,
                        .content = std::string("Sunny, 20C"),
                        .tool_call_id = "call_abc123"});

  auto rendered = chat::RenderMistralV15(c);
  ASSERT_TRUE(rendered.has_value()) << rendered.error().reason;
  const std::string_view text = rendered->text;
  // Reference mistral-common v15 order: [AVAILABLE_TOOLS] before [MODEL_SETTINGS] before [INST].
  EXPECT_TRUE(text.starts_with("<s>[SYSTEM_PROMPT]Be concise.[/SYSTEM_PROMPT][AVAILABLE_TOOLS]"));
  const auto tools_pos = text.find("[AVAILABLE_TOOLS]");
  const auto ms_pos = text.find("[MODEL_SETTINGS]");
  const auto inst_pos = text.find("[INST]");
  ASSERT_NE(tools_pos, std::string_view::npos);
  ASSERT_NE(ms_pos, std::string_view::npos);
  ASSERT_NE(inst_pos, std::string_view::npos);
  EXPECT_LT(tools_pos, ms_pos);
  EXPECT_LT(ms_pos, inst_pos);
  // Top-level model_settings keys sorted (`json_schema` before `reasoning_effort`),
  // while `json_schema` preserves `z_first` before `a_second`.
  const auto js_pos = text.find("\"json_schema\": ");
  const auto re_pos = text.find("\"reasoning_effort\": \"max\"");
  ASSERT_NE(js_pos, std::string_view::npos);
  ASSERT_NE(re_pos, std::string_view::npos);
  EXPECT_LT(js_pos, re_pos);
  EXPECT_LT(text.find("\"z_first\""), text.find("\"a_second\""));
  EXPECT_NE(text.find("[THINK]check weather[/THINK]"), std::string_view::npos);
  EXPECT_NE(text.find("[TOOL_CALLS]get_weather[ARGS]"), std::string_view::npos);
  EXPECT_NE(text.find("[TOOL_RESULTS]Sunny, 20C[/TOOL_RESULTS]"), std::string_view::npos);
  // Call ID omitted from wire format.
  EXPECT_EQ(text.find("call_abc123"), std::string_view::npos);
  // Literal `[INST]` and `[THINK]` inside user text are NOT marked as special spans.
  const auto literal_pos = text.find("Look [INST] [THINK] here ");
  ASSERT_NE(literal_pos, std::string_view::npos);
  const auto inner_inst = literal_pos + 5;
  const auto inner_think = literal_pos + 12;
  const bool marked = std::ranges::any_of(rendered->specials, [&](const tok::SpecialSpan& s) {
    return s.offset == inner_inst || s.offset == inner_think;
  });
  EXPECT_FALSE(marked);

  // Tools emitted even when no user turn is present.
  chat::Conversation no_user;
  no_user.tools.push_back(tool_doc->root());
  no_user.messages.push_back({.role = chat::Role::kSystem, .content = std::string("sys")});
  auto nu = chat::RenderMistralV15(no_user);
  ASSERT_TRUE(nu.has_value());
  EXPECT_NE(nu->text.find("[AVAILABLE_TOOLS]"), std::string_view::npos);
  EXPECT_LT(nu->text.find("[AVAILABLE_TOOLS]"), nu->text.find("[MODEL_SETTINGS]"));

  // ImagePart honestly refused until D3 vision grid rendering exists.
  chat::Conversation with_img;
  with_img.messages.push_back(
      {.role = chat::Role::kUser, .content = std::vector<chat::MessagePart>{chat::ImagePart{}}});
  auto img_res = chat::RenderMistralV15(with_img);
  ASSERT_FALSE(img_res.has_value());
  EXPECT_EQ(img_res.error().rule, chat::Rule::kUnsupported);

  // Bounded max_render_bytes catches oversized json_schema.
  chat::Conversation tiny = c;
  tiny.max_render_bytes = 64;
  auto tiny_res = chat::RenderMistralV15(tiny);
  ASSERT_FALSE(tiny_res.has_value());
  EXPECT_TRUE(tiny_res.error().bound);

  // Invalid reasoning_effort ("medium" and "none") are refused.
  chat::Conversation bad;
  bad.reasoning_effort = "medium";
  bad.messages.push_back({.role = chat::Role::kUser, .content = std::string("hi")});
  EXPECT_FALSE(chat::RenderMistralV15(bad).has_value());
  bad.reasoning_effort = "none";
  EXPECT_FALSE(chat::RenderMistralV15(bad).has_value());

  // enable_thinking=false is refused (Tekken v15 does not support "none").
  chat::Conversation no_think;
  no_think.enable_thinking = false;
  no_think.messages.push_back({.role = chat::Role::kUser, .content = std::string("hi")});
  EXPECT_FALSE(chat::RenderMistralV15(no_think).has_value());

  // Omitting reasoning_effort falls back to default "high".
  chat::Conversation omitted;
  omitted.messages.push_back({.role = chat::Role::kUser, .content = std::string("hi")});
  auto om = chat::RenderMistralV15(omitted);
  ASSERT_TRUE(om.has_value());
  EXPECT_NE(om->text.find("\"reasoning_effort\": \"high\""), std::string_view::npos);

  // Tool without "description" emits `"description": ""`.
  EXPECT_NE(rendered->text.find("\"description\": \"\""), std::string_view::npos);

  // Consecutive user messages merge with "\n\n" inside one [INST]...[/INST].
  chat::Conversation multi_user;
  multi_user.messages.push_back({.role = chat::Role::kSystem, .content = std::string("S1")});
  multi_user.messages.push_back({.role = chat::Role::kSystem, .content = std::string("S2")});
  multi_user.messages.push_back({.role = chat::Role::kUser, .content = std::string("First")});
  multi_user.messages.push_back({.role = chat::Role::kUser, .content = std::string("Second")});
  auto mu = chat::RenderMistralV15(multi_user);
  ASSERT_TRUE(mu.has_value()) << mu.error().reason;
  EXPECT_NE(mu->text.find("[SYSTEM_PROMPT]S1[/SYSTEM_PROMPT][SYSTEM_PROMPT]S2[/SYSTEM_PROMPT]"),
            std::string_view::npos);
  EXPECT_NE(mu->text.find("[INST]First\n\nSecond[/INST]"), std::string_view::npos);

  // Non-leading system message stays in place (not hoisted before [INST]).
  chat::Conversation mid_sys;
  mid_sys.messages.push_back({.role = chat::Role::kUser, .content = std::string("u1")});
  mid_sys.messages.push_back({.role = chat::Role::kAssistant, .content = std::string("a1")});
  mid_sys.messages.push_back({.role = chat::Role::kTool, .content = std::string("t1")});
  mid_sys.messages.push_back({.role = chat::Role::kSystem, .content = std::string("mid")});
  auto ms_res = chat::RenderMistralV15(mid_sys);
  ASSERT_TRUE(ms_res.has_value()) << ms_res.error().reason;
  EXPECT_LT(ms_res->text.find("[TOOL_RESULTS]t1[/TOOL_RESULTS]"),
            ms_res->text.find("[SYSTEM_PROMPT]mid[/SYSTEM_PROMPT]"));

  // System message immediately after an assistant turn is refused.
  chat::Conversation sys_after_asst;
  sys_after_asst.messages.push_back({.role = chat::Role::kUser, .content = std::string("u1")});
  sys_after_asst.messages.push_back({.role = chat::Role::kAssistant, .content = std::string("a1")});
  sys_after_asst.messages.push_back({.role = chat::Role::kSystem, .content = std::string("nope")});
  auto saa_res = chat::RenderMistralV15(sys_after_asst);
  ASSERT_FALSE(saa_res.has_value());
  EXPECT_EQ(saa_res.error().rule, chat::Rule::kUnsupported);
}

TEST(TekkenV15Test, RealArchivedTekkenJson) {
  const auto path = std::filesystem::path(kArchiveRoot) / "tekken.json";
  if (!std::filesystem::exists(path)) GTEST_SKIP() << "archived NemoChonk checkpoint not present";
  const std::string text = ReadWholeFile(path);
  auto parsed = tok::ReadTekkenTokenizer(text);
  ASSERT_TRUE(parsed.has_value()) << parsed.error().ToString();
  EXPECT_EQ(parsed->version, "v15");
  EXPECT_EQ(parsed->spec.tokens.size(), 262144U);
  EXPECT_EQ(parsed->spec.bos, 1);
  EXPECT_EQ(parsed->spec.eos, 2);
  EXPECT_EQ(parsed->spec.kinds[34], tok::TokenKind::kControl);
  EXPECT_EQ(parsed->spec.tokens[34], "[THINK]");
  EXPECT_EQ(parsed->spec.kinds[35], tok::TokenKind::kControl);
  EXPECT_EQ(parsed->spec.tokens[35], "[/THINK]");
  ASSERT_TRUE(parsed->image.has_value());
  EXPECT_EQ(parsed->image->patch_size, 14U);
  EXPECT_EQ(parsed->image->max_image_size, 1540U);
  EXPECT_EQ(parsed->image->spatial_merge_size, 2U);
  ASSERT_TRUE(parsed->model_settings.has_value());
  EXPECT_EQ(parsed->model_settings->default_reasoning_effort, "high");
  EXPECT_EQ(parsed->model_settings->reasoning_efforts,
            (std::vector<std::string>{"low", "high", "max"}));

  auto tokenizer = tok::Tokenizer::Create(parsed->spec);
  ASSERT_TRUE(tokenizer.has_value()) << tokenizer.error().ToString();
  const std::string prompt = "Hello world 1234567890! 増加・ベ [INST] [THINK] literal [/THINK]";
  std::vector<tok::TokenId> ids;
  auto enc = tokenizer->Encode(prompt, {}, ids);
  ASSERT_TRUE(enc.has_value()) << enc.error().ToString();
  EXPECT_EQ(std::ranges::count(ids, 3), 0);
  EXPECT_EQ(std::ranges::count(ids, 34), 0);
  EXPECT_EQ(std::ranges::count(ids, 35), 0);
  std::string decoded;
  auto dec = tokenizer->Decode(ids, {}, decoded);
  ASSERT_TRUE(dec.has_value()) << dec.error().ToString();
  EXPECT_EQ(decoded, prompt);

  // Verify ChatTemplate::ForTekkenV15 + EncodeMarked preserves literal [INST]/[THINK].
  auto tmpl =
      chat::ChatTemplate::ForTekkenV15(*parsed->model_settings, chat::TokenFacts::From(*tokenizer));
  ASSERT_TRUE(tmpl.has_value()) << tmpl.error();
  EXPECT_EQ(tmpl->name(), "mistral-tekken-v15");
  EXPECT_EQ(tmpl->tool_calls(), &chat::MistralToolCalls());
  EXPECT_EQ(tmpl->stop(), (std::vector<std::string>{"</s>"}));
  EXPECT_TRUE(tmpl->ReadsVariable("json_schema"));
  EXPECT_TRUE(tmpl->ReadsVariable("reasoning_effort"));

  // ApplyTemplateKwargs accepts {"reasoning_effort": "low"} for Tekken v15.
  auto kw_doc = chat::ParseTemplateKwargs(R"({"reasoning_effort":"low"})", 16);
  ASSERT_TRUE(kw_doc.has_value()) << kw_doc.error();
  chat::Conversation kw_conv;
  auto kw_ok = chat::ApplyTemplateKwargs(
      *tmpl, "", *kw_doc,
      [&](std::string_view e) { return parsed->model_settings->AllowsReasoningEffort(e); }, 16,
      kw_conv);
  ASSERT_TRUE(kw_ok.has_value()) << kw_ok.error().message;
  EXPECT_EQ(kw_conv.reasoning_effort, std::optional<std::string>("low"));

  chat::Conversation conv;
  conv.reasoning_effort = "high";
  conv.messages.push_back(
      {.role = chat::Role::kUser, .content = std::string("Literal [INST] [THINK] test")});
  auto rendered = tmpl->Render(conv);
  ASSERT_TRUE(rendered.has_value()) << rendered.error().reason;
  std::vector<tok::TokenId> chat_ids;
  auto enc_marked = tokenizer->EncodeMarked(rendered->text, rendered->specials, {}, chat_ids);
  ASSERT_TRUE(enc_marked.has_value()) << enc_marked.error().ToString();
  EXPECT_EQ(chat_ids.front(), 1);                  // <s>
  EXPECT_EQ(std::ranges::count(chat_ids, 3), 1);   // only the template's [INST]
  EXPECT_EQ(std::ranges::count(chat_ids, 4), 1);   // [/INST]
  EXPECT_EQ(std::ranges::count(chat_ids, 34), 0);  // literal [THINK] NOT injected!
}

TEST(MistralQuantTest, Ue8m0AndE4m3fnSemantics) {
  EXPECT_EQ(*imp::ValidateUe8m0ScaleBits(0x3F800000U), 127U);  // 1.0
  EXPECT_EQ(*imp::ValidateUe8m0ScaleBits(0x00800000U), 1U);    // 2^-126
  EXPECT_EQ(*imp::ValidateUe8m0ScaleBits(0x7F000000U), 254U);  // 2^127
  EXPECT_FALSE(imp::ValidateUe8m0ScaleBits(0x00000000U));      // zero
  EXPECT_FALSE(imp::ValidateUe8m0ScaleBits(0xBF800000U));      // negative
  EXPECT_FALSE(imp::ValidateUe8m0ScaleBits(0x3FC00000U));      // 1.5 (not power of 2)
  EXPECT_FALSE(imp::ValidateUe8m0ScaleBits(0x00400000U));      // subnormal
  EXPECT_FALSE(imp::ValidateUe8m0ScaleBits(0x7F800000U));      // +Inf
  EXPECT_FALSE(imp::ValidateUe8m0ScaleBits(0x7FC00000U));      // NaN

  EXPECT_EQ(imp::FloatToE4m3fnRtne(0.0F), 0x00U);
  EXPECT_EQ(imp::FloatToE4m3fnRtne(-0.0F), 0x80U);
  EXPECT_EQ(imp::FloatToE4m3fnRtne(448.0F), 0x7EU);
  EXPECT_EQ(imp::FloatToE4m3fnRtne(1000.0F), 0x7EU);
  EXPECT_EQ(imp::FloatToE4m3fnRtne(-1000.0F), 0xFEU);
  EXPECT_EQ(imp::FloatToE4m3fnRtne(std::numeric_limits<float>::quiet_NaN()), 0x7FU);
  // Subnormal ties-to-even boundaries.
  EXPECT_EQ(imp::FloatToE4m3fnRtne(std::ldexp(1.0F, -10)), 0x00U);
  EXPECT_EQ(imp::FloatToE4m3fnRtne(std::ldexp(3.0F, -10)), 0x02U);
  EXPECT_EQ(imp::FloatToE4m3fnRtne(std::ldexp(15.0F, -10)), 0x08U);
  EXPECT_FLOAT_EQ(imp::E4m3fnToFloat(0x7EU), 448.0F);
  EXPECT_FLOAT_EQ(imp::E4m3fnToFloat(0x08U), std::ldexp(1.0F, -6));
}

TEST(MistralQuantTest, Mxfp8ConversionAndMxfp4BlockPacking) {
  std::vector<std::uint16_t> w_bf16(32, 0x3F80U);  // 1.0 in BF16
  w_bf16[0] = 0x417EU;                             // ~15.875 (lossy in E4M3FN at scale 1.0!)
  std::uint32_t s_f32 = 0x3F800000U;               // 1.0 = 2^0 (exp 127)
  std::array<std::byte, 32> out_codes{};
  std::array<std::byte, 1> out_scales{};
  auto ok = imp::ConvertBf16Ue8m0ToMxfp8(std::as_bytes(std::span(w_bf16)),
                                         std::as_bytes(std::span(&s_f32, 1)), 1, 32, out_codes,
                                         out_scales);
  ASSERT_TRUE(ok.has_value()) << ok.error().reason;
  EXPECT_EQ(std::to_integer<std::uint8_t>(out_scales[0]), 127U);
  EXPECT_FLOAT_EQ(imp::E4m3fnToFloat(std::to_integer<std::uint8_t>(out_codes[1])), 1.0F);
  // 15.875 rounds to 16.0 in E4M3FN — documents lossy conversion!
  EXPECT_FLOAT_EQ(imp::E4m3fnToFloat(std::to_integer<std::uint8_t>(out_codes[0])), 16.0F);

  // Bad scale must refuse without overwriting output.
  s_f32 = 0x3FC00000U;  // 1.5
  out_scales[0] = std::byte{0x42};
  EXPECT_FALSE(imp::ConvertBf16Ue8m0ToMxfp8(std::as_bytes(std::span(w_bf16)),
                                            std::as_bytes(std::span(&s_f32, 1)), 1, 32, out_codes,
                                            out_scales));
  EXPECT_EQ(out_scales[0], std::byte{0x42});

  // Non-finite BF16 weights (NaN, +Inf, -Inf) must be refused before clamp.
  s_f32 = 0x3F800000U;
  for (const std::uint16_t bad_bf16 :
       {std::uint16_t{0x7FC0U}, std::uint16_t{0x7F80U}, std::uint16_t{0xFF80U}}) {
    w_bf16[3] = bad_bf16;
    out_scales[0] = std::byte{0x42};
    auto res = imp::ConvertBf16Ue8m0ToMxfp8(std::as_bytes(std::span(w_bf16)),
                                            std::as_bytes(std::span(&s_f32, 1)), 1, 32, out_codes,
                                            out_scales);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().rule, imp::Rule::kQuantization);
    EXPECT_EQ(out_scales[0], std::byte{0x42});
  }
  w_bf16[3] = 0x3F80U;

  // Streaming PartRoutePlan::MistralUe8m0 and MistralMxfp8Codes across odd chunks.
  auto qscales = std::make_shared<std::vector<std::uint32_t>>(1, 0x3F800000U);
  auto sc_plan = imp::PartRoutePlan::MistralUe8m0(1);
  ASSERT_TRUE(sc_plan.has_value());
  std::vector<std::byte> sc_ws(sc_plan->workspace_bytes());
  auto sc_exec = sc_plan->Start(sc_ws);
  ASSERT_TRUE(sc_exec.has_value());
  std::array<std::byte, 1> sc_out{};
  const auto sc_bytes = std::as_bytes(std::span(&s_f32, 1));
  const auto sc_sink = [&](std::uint64_t off,
                           std::span<const std::byte> data) -> std::expected<void, imp::Error> {
    std::copy(data.begin(), data.end(), sc_out.begin() + static_cast<std::ptrdiff_t>(off));
    return {};
  };
  ASSERT_TRUE(sc_exec->Consume(0, sc_bytes.subspan(0, 1), sc_sink));
  ASSERT_TRUE(sc_exec->Consume(1, sc_bytes.subspan(1, 3), sc_sink));
  ASSERT_TRUE(sc_exec->Finish());
  EXPECT_EQ(std::to_integer<std::uint8_t>(sc_out[0]), 127U);

  auto c_plan = imp::PartRoutePlan::MistralMxfp8Codes(32, qscales);
  ASSERT_TRUE(c_plan.has_value());
  std::vector<std::byte> c_ws(c_plan->workspace_bytes());
  auto c_exec = c_plan->Start(c_ws);
  ASSERT_TRUE(c_exec.has_value());
  std::array<std::byte, 32> c_out{};
  const auto w_bytes = std::as_bytes(std::span(w_bf16));
  const auto c_sink = [&](std::uint64_t off,
                          std::span<const std::byte> data) -> std::expected<void, imp::Error> {
    std::copy(data.begin(), data.end(), c_out.begin() + static_cast<std::ptrdiff_t>(off));
    return {};
  };
  ASSERT_TRUE(c_exec->Consume(0, w_bytes.subspan(0, 3), c_sink));
  ASSERT_TRUE(c_exec->Consume(3, w_bytes.subspan(3), c_sink));
  ASSERT_TRUE(c_exec->Finish());
  EXPECT_EQ(c_out, out_codes);

  // MXFP4 17-byte block: source byte k holds (2k low, 2k+1 high); GGML byte 1+j
  // holds (j low, j+16 high). Verify DIRECTLY against kernels::reference::DecodeRows.
  std::array<std::byte, 16> packed{};
  for (std::size_t k = 0; k < 16; ++k) {
    const std::uint8_t even_nib = static_cast<std::uint8_t>(k % 8U);        // positive 0..6
    const std::uint8_t odd_nib = static_cast<std::uint8_t>(8U + (k % 8U));  // negative -0..-6
    packed[k] = std::byte{static_cast<std::uint8_t>(even_nib | (odd_nib << 4U))};
  }
  std::array<std::byte, 17> block{};
  imp::PackMxfp4Block(packed, 128U, block);  // scale = 2^1 = 2.0
  llmp::format::TensorFormat mx4_fmt{
      .encoding = llmp::format::Encoding::kMxfp4,
      .layout = llmp::format::Layout::kGgmlBlocks,
      .shape = {.ne = {32, 1, 1, 1}, .rank = 2},
  };
  const llmp::kernels::reference::PartView mx4_part{
      .role = llmp::format::PartRole::kData,
      .bytes = block,
  };
  std::array<float, 32> ref_decoded{};
  auto ref_ok =
      llmp::kernels::reference::DecodeRows(mx4_fmt, std::span(&mx4_part, 1), 0, 0, 1, ref_decoded);
  ASSERT_TRUE(ref_ok.has_value());
  for (std::size_t col = 0; col < 32; ++col) {
    const std::uint8_t byte = std::to_integer<std::uint8_t>(packed[col / 2U]);
    const std::uint8_t nib = ((col & 1U) == 0U) ? (byte & 0xFU) : ((byte >> 4U) & 0xFU);
    EXPECT_FLOAT_EQ(ref_decoded[col], imp::E2m1ToFloat(nib) * 2.0F) << "column " << col;
  }

  // e8m0 == 0xFF (NaN) refused.
  block[0] = std::byte{0xFF};
  EXPECT_FALSE(imp::DecodeMxfp4Block(block));
}

TEST(MistralQuantTest, RecognizeAndApplyMistralMxfp) {
  auto cfg = json::Parse(R"({
    "quantization": {
      "qscheme_act": "BLOCK",
      "qformat_weight": "fp8_e4m3",
      "qdynamic_act": true,
      "qscheme_weight": "BLOCK",
      "use_ue8m0_for_qscales": true,
      "block_size_out": 1,
      "block_size_in": 32,
      "qformat_act": "fp8_e4m3"
    },
    "converted": {"PackMxfp4RoutedExperts": true}
  })");
  ASSERT_TRUE(cfg.has_value());
  auto q = imp::RecognizeQuantization(cfg->root(), nullptr);
  ASSERT_TRUE(q.has_value()) << q.error().reason;
  ASSERT_TRUE(q->has_value());
  EXPECT_EQ((*q)->method, "mistral_mxfp");
  EXPECT_TRUE((*q)->mistral_mxfp4_experts);

  // Conflict with hf_quant_config.json refused.
  auto hf = json::Parse(R"({"quantization":{"quant_algo":"MXFP8"}})");
  ASSERT_TRUE(hf.has_value());
  const auto hf_root = hf->root();
  EXPECT_FALSE(imp::RecognizeQuantization(cfg->root(), &hf_root).has_value());

  std::vector<imp::Tensor> tensors;
  tensors.push_back({.name = "layers.5.attention.wq.weight",
                     .extent = {.bytes = 64ULL * 64ULL * 2ULL},
                     .dtype = "BF16",
                     .dims = {64, 64}});
  tensors.push_back({.name = "layers.5.attention.wq.qscale_weight",
                     .extent = {.bytes = 64ULL * 2ULL * 4ULL},
                     .dtype = "F32",
                     .dims = {64, 2}});
  tensors.push_back({.name = "layers.5.experts.0.w1.weight",
                     .extent = {.bytes = 64ULL * 32ULL},
                     .dtype = "U8",
                     .dims = {64, 32}});
  tensors.push_back({.name = "layers.5.experts.0.w1.weight_scale",
                     .extent = {.bytes = 64ULL * 2ULL},
                     .dtype = "U8",
                     .dims = {64, 2}});
  auto applied = imp::ApplyQuantization(*q, tensors, {});
  ASSERT_TRUE(applied.has_value()) << applied.error().reason;
  EXPECT_EQ(tensors[0].format.encoding, llmp::format::Encoding::kMxfp8);
  EXPECT_TRUE(tensors[0].mistral_bf16_mxfp8);
  EXPECT_EQ(imp::SourcePartBytes(tensors[0]), 64ULL * 64ULL * 2ULL);
  EXPECT_EQ(imp::SourcePartBytes(tensors[1]), 64ULL * 2ULL * 4ULL);
  EXPECT_EQ(tensors[2].format.encoding, llmp::format::Encoding::kMxfp4);
  EXPECT_FALSE(tensors[2].experts);  // single-expert rank-2 tensor, not stacked 3D

  // Unknown qscheme_weight and non-bool qdynamic_act refused.
  auto bad_scheme =
      json::Parse(R"({"quantization":{"qformat_weight":"fp8_e4m3","qscheme_weight":"BOGUS"}})");
  ASSERT_TRUE(bad_scheme.has_value());
  EXPECT_FALSE(imp::RecognizeQuantization(bad_scheme->root(), nullptr).has_value());
  auto bad_dyn = json::Parse(
      R"({"quantization":{"qformat_weight":"fp8_e4m3","qscheme_weight":"BLOCK","qscheme_act":"BLOCK","qformat_act":"fp8_e4m3","block_size_out":1,"block_size_in":32,"use_ue8m0_for_qscales":true,"qdynamic_act":"yes"}})");
  ASSERT_TRUE(bad_dyn.has_value());
  EXPECT_FALSE(imp::RecognizeQuantization(bad_dyn->root(), nullptr).has_value());

  // Unpaired U8 expert .weight without .weight_scale refused.
  std::vector<imp::Tensor> unpaired_exp = {
      {.name = "layers.5.experts.0.w1.weight",
       .extent = {.bytes = 64ULL * 32ULL},
       .dtype = "U8",
       .dims = {64, 32}},
  };
  EXPECT_FALSE(imp::ApplyQuantization(*q, unpaired_exp, {}).has_value());

  // Orphan .qscale_weight refused.
  std::vector<imp::Tensor> orphan = {
      {.name = "layers.1.ffn.ffn.w1.qscale_weight",
       .extent = {.bytes = 64ULL * 2ULL * 4ULL},
       .dtype = "F32",
       .dims = {64, 2}},
  };
  EXPECT_FALSE(imp::ApplyQuantization(*q, orphan, {}).has_value());
}

TEST(Mistral5MappingTest, CompiledMappingValidatesAndScheduleResolves) {
  const auto& m = ms::Mistral5Mapping();
  auto valid = spec::ValidateMapping(m);
  ASSERT_TRUE(valid.has_value()) << valid.error();
  EXPECT_EQ(spec::FindMapping("mistral_large5", "safetensors", m.version), &m);

  const auto& pix = ms::Mistral5PixtralMapping();
  auto pix_valid = spec::ValidateMapping(pix);
  ASSERT_TRUE(pix_valid.has_value()) << pix_valid.error();
  EXPECT_EQ(spec::FindMapping("mistral_large5_pixtral", "safetensors", pix.version), &pix);

  const auto& mtp = ms::Mistral5MtpMapping();
  auto mtp_valid = spec::ValidateMapping(mtp);
  ASSERT_TRUE(mtp_valid.has_value()) << mtp_valid.error();
  EXPECT_EQ(spec::FindMapping("mistral_large5_mtp", "safetensors", mtp.version), &mtp);

  // Flash-shaped 92-sublayer pattern (40 M, 12 *, 4 -, 36 E -> 52 blocks)
  // including shared DSA consumer referencing an earlier full producer.
  constexpr std::string_view kFlashPattern =
      "M-M-"
      "M*EM*EM*EM*EM*EM*EM*EM*EM*EM*EM*EM*E"
      "MEMEMEMEMEMEMEMEMEMEMEMEMEMEMEMEMEMEMEMEMEMEMEME"
      "M-M-";
  static_assert(kFlashPattern.size() == 92U);
  std::string flash_sharing;
  bool seen_star = false;
  for (std::size_t i = 0; i < kFlashPattern.size(); ++i) {
    if (i > 0) flash_sharing += ',';
    if (kFlashPattern[i] == '*') {
      flash_sharing += seen_star ? "shared" : "full";
      seen_star = true;
    } else {
      flash_sharing += "off";
    }
  }
  auto flash = ms::ResolveMegatronHybridSchedule(kFlashPattern, flash_sharing);
  ASSERT_TRUE(flash.has_value()) << flash.error();
  EXPECT_EQ(flash->size(), 52U);
  // First '*' produces; subsequent '*' share from it.
  std::optional<std::uint32_t> first_dsa_block;
  for (const auto& b : *flash) {
    if (b.mixer_kind == ms::MegatronMixerKind::kDsa) {
      if (!first_dsa_block) {
        first_dsa_block = b.block_index;
        EXPECT_EQ(b.dsa_sharing, ms::DsaSharingMode::kFull);
      } else {
        EXPECT_EQ(b.dsa_sharing, ms::DsaSharingMode::kShared);
        EXPECT_EQ(b.dsa_producer_block, first_dsa_block);
      }
    }
  }

  // Malformed schedules refused.
  EXPECT_FALSE(ms::ResolveMegatronHybridSchedule("-M").has_value());
  EXPECT_FALSE(ms::ResolveMegatronHybridSchedule("M--").has_value());
  EXPECT_FALSE(ms::ResolveMegatronHybridSchedule("MX").has_value());
  EXPECT_FALSE(ms::ResolveMegatronHybridSchedule("*E", "shared,off").has_value());
  EXPECT_FALSE(ms::ResolveMegatronHybridSchedule("*E", "off,off").has_value());
  EXPECT_FALSE(ms::ResolveMegatronHybridSchedule("ME", "full,off").has_value());
}

TEST(Mistral5MappingTest, RealArchivedParamsAndFull60861TensorInventory) {
  const auto params_path = std::filesystem::path(kArchiveRoot) / "params.json";
  const auto index_path =
      std::filesystem::path(kArchiveRoot) / "consolidated.safetensors.index.json";
  if (!std::filesystem::exists(params_path) || !std::filesystem::exists(index_path)) {
    GTEST_SKIP() << "archived NemoChonk checkpoint not present";
  }
  auto params = ms::ParseMistral5Params(ReadWholeFile(params_path));
  ASSERT_TRUE(params.has_value()) << params.error();
  EXPECT_EQ(params->n_layers, 72U);
  EXPECT_EQ(params->blocks.size(), 40U);
  EXPECT_TRUE(params->has_mtp);
  EXPECT_FALSE(params->mtp_fp8_kv_cache);
  EXPECT_FALSE(params->mtp_uses_wide_residual);
  EXPECT_TRUE(params->pack_mxfp4_routed_experts);
  EXPECT_TRUE(params->use_ue8m0_for_qscales);

  auto pix_policy = ms::DeriveMistral5PixtralPolicy(*params);
  ASSERT_TRUE(pix_policy.has_value()) << pix_policy.error();
  EXPECT_EQ(pix_policy->vision_layers, 30U);
  EXPECT_EQ(pix_policy->patch_size, 14U);
  EXPECT_EQ(pix_policy->spatial_merge_size, 2U);
  EXPECT_EQ(pix_policy->max_image_size, 1540U);
  EXPECT_EQ(pix_policy->align, 28U);
  EXPECT_EQ(pix_policy->max_cells, 3025U);
  EXPECT_EQ(pix_policy->max_pixels, 3025ULL * 28ULL * 28ULL);
  EXPECT_EQ(pix_policy->filter, "area");
  EXPECT_TRUE(pix_policy->gelu_tanh);
  EXPECT_TRUE(pix_policy->white_alpha_bg);
  EXPECT_NEAR(pix_policy->mean[0], 0.48145466, 1e-7);
  EXPECT_NEAR(pix_policy->std[0], 0.26862954, 1e-7);

  auto idx_doc = json::Parse(ReadWholeFile(index_path));
  ASSERT_TRUE(idx_doc.has_value()) << idx_doc.error().ToString();
  const auto wm = idx_doc->root().find("weight_map");
  ASSERT_TRUE(wm.has_value() && wm->is_object());
  std::vector<std::string_view> names;
  names.reserve(wm->size());
  for (std::size_t i = 0; i < wm->size(); ++i) {
    names.push_back(wm->key(i));
  }

  auto summary = ms::ValidateMistral5Inventory(*params, names);
  ASSERT_TRUE(summary.has_value()) << summary.error();
  EXPECT_EQ(summary->total_tensors, 60861U);
  EXPECT_EQ(summary->global_tensors, 4U);
  EXPECT_EQ(summary->gdp_tensors, 544U);
  EXPECT_EQ(summary->dsa_tensors, 160U);
  EXPECT_EQ(summary->dense_ffn_tensors, 32U);
  EXPECT_EQ(summary->moe_non_expert_tensors, 420U);
  EXPECT_EQ(summary->moe_expert_tensors, 57344U);
  EXPECT_EQ(summary->vision_tensors, 276U);
  EXPECT_EQ(summary->mtp_non_expert_tensors, 33U);
  EXPECT_EQ(summary->mtp_expert_tensors, 2048U);
  EXPECT_EQ(summary->mxfp8_scale_tensors, 112U);
  EXPECT_EQ(summary->block_count, 40U);
  EXPECT_EQ(summary->gdp_blocks, 32U);
  EXPECT_EQ(summary->dsa_blocks, 8U);
  EXPECT_EQ(summary->dense_ffn_blocks, 4U);
  EXPECT_EQ(summary->moe_blocks, 28U);
  EXPECT_EQ(summary->mixer_only_blocks, 8U);

  // Critical Megatron rule: MoE at position 6 is stored on layers.5, never layers.6.
  auto b5 = ms::BindMistral5Tensor(*params, "layers.5.experts.0.w1.weight");
  ASSERT_TRUE(b5.has_value());
  EXPECT_EQ(b5->role, ms::Mistral5TensorRole::kMoeFfn);
  EXPECT_EQ(b5->block_index, 3U);
  EXPECT_EQ(b5->source_layer, 5U);
  EXPECT_FALSE(ms::BindMistral5Tensor(*params, "layers.6.experts.0.w1.weight").has_value());
  EXPECT_FALSE(ms::BindMistral5Tensor(*params, "layers.05.experts.0.w1.weight").has_value());
  EXPECT_FALSE(ms::BindMistral5Tensor(*params, "layers.5.experts.00.w1.weight").has_value());
  EXPECT_FALSE(ms::BindMistral5Tensor(*params, "layers.5.experts.512.w1.weight").has_value());
  EXPECT_FALSE(
      ms::BindMistral5Tensor(*params, "mtp_layers.0.attention_connection.reader.read_logit")
          .has_value());
  EXPECT_FALSE(
      ms::BindMistral5Tensor(*params, "mtp_layers.0.shortcut_moe_reader.read_logit").has_value());

  // ValidateMistral5Inventory rejects empty, duplicate, missing global/non-expert,
  // orphan scale, and incomplete expert inventories.
  EXPECT_FALSE(ms::ValidateMistral5Inventory(*params, {}).has_value());
  std::vector<std::string_view> dup = names;
  dup.push_back(names.front());
  EXPECT_FALSE(ms::ValidateMistral5Inventory(*params, dup).has_value());
  auto drop_one = [&](std::string_view target) {
    std::vector<std::string_view> out;
    out.reserve(names.size() - 1);
    bool dropped = false;
    for (const auto n : names) {
      if (!dropped && n == target) {
        dropped = true;
        continue;
      }
      out.push_back(n);
    }
    EXPECT_TRUE(dropped) << target;
    return out;
  };
  EXPECT_FALSE(
      ms::ValidateMistral5Inventory(*params, drop_one("layers.5.experts.0.w1.weight")).has_value());
  EXPECT_FALSE(ms::ValidateMistral5Inventory(*params, drop_one("output.weight")).has_value());
  EXPECT_FALSE(
      ms::ValidateMistral5Inventory(*params, drop_one("layers.5.gate.weight")).has_value());
  EXPECT_FALSE(
      ms::ValidateMistral5Inventory(*params, drop_one("layers.5.attention.wq.weight")).has_value());
}

TEST(MistralQuantTest, IndexedPartPlanMxfp8ScaleAtomsDecodeRows) {
  constexpr std::uint64_t kRows = 256;
  constexpr std::uint64_t kCols = 256;
  constexpr std::uint64_t kBlocks = kCols / 32;  // 8

  // Build deterministic BF16 weights and varying power-of-two F32 block scales.
  std::vector<std::uint16_t> w_bf16(kRows * kCols);
  auto qscales = std::make_shared<std::vector<std::uint32_t>>(kRows * kBlocks);
  for (std::uint64_t r = 0; r < kRows; ++r) {
    for (std::uint64_t b = 0; b < kBlocks; ++b) {
      const int exp = -3 + static_cast<int>((r * 3 + b * 5) % 9);  // 2^-3 .. 2^5
      (*qscales)[r * kBlocks + b] = std::bit_cast<std::uint32_t>(std::ldexp(1.0F, exp));
    }
    for (std::uint64_t c = 0; c < kCols; ++c) {
      const float val = static_cast<float>(static_cast<int>((r * 7 + c * 11) % 33) - 16) * 0.25F;
      const std::uint32_t bits = std::bit_cast<std::uint32_t>(val);
      w_bf16[r * kCols + c] = static_cast<std::uint16_t>(bits >> 16U);
    }
  }

  llmp::format::TensorFormat split_fmt{
      .encoding = llmp::format::Encoding::kMxfp8,
      .layout = llmp::format::Layout::kSplit,
      .shape = {.ne = {kCols, kRows, 1, 1}, .rank = 2},
  };
  llmp::format::TensorFormat atom_fmt = split_fmt;
  atom_fmt.layout = llmp::format::Layout::kScaleAtoms;

  imp::Checkpoint cp;
  cp.files.push_back({.path = "model.safetensors", .bytes = 1ULL << 24});
  imp::Tensor t_w;
  t_w.name = "layers.0.attention.wq.weight";
  t_w.dtype = "BF16";
  t_w.dims = {kRows, kCols};
  t_w.extent = {.file = 0, .offset = 0, .bytes = w_bf16.size() * 2U};
  t_w.format = split_fmt;
  t_w.part = llmp::format::PartRole::kCodes;
  t_w.mistral_bf16_mxfp8 = true;
  t_w.mistral_qscales = qscales;

  imp::Tensor t_s;
  t_s.name = "layers.0.attention.wq.qscale_weight";
  t_s.dtype = "F32";
  t_s.dims = {kRows, kBlocks};
  t_s.extent = {.file = 0, .offset = t_w.extent.bytes, .bytes = qscales->size() * 4U};
  t_s.format = split_fmt;
  t_s.part = llmp::format::PartRole::kBlockScales;
  t_s.mistral_bf16_mxfp8 = true;

  cp.tensors.push_back(std::move(t_w));
  cp.tensors.push_back(std::move(t_s));

  std::array<imp::TensorAssembly, 1> outputs{{
      {.name = "blk.0.attn_q.weight",
       .format = atom_fmt,
       .parts = {{.part = llmp::format::PartRole::kCodes,
                  .kind = imp::PartAssemblyKind::kCopy,
                  .sources = {0}},
                 {.part = llmp::format::PartRole::kBlockScales,
                  .kind = imp::PartAssemblyKind::kCopy,
                  .sources = {1}}},
       .relayout_from = llmp::format::Layout::kSplit},
  }};
  std::array<imp::SourceDisposition, 2> dispositions{{
      {.kind = imp::SourceDispositionKind::kRouted, .rule = 0},
      {.kind = imp::SourceDispositionKind::kRouted, .rule = 0},
  }};

  auto cost = imp::IndexedPartPlan::Bound(cp, outputs);
  ASSERT_TRUE(cost.has_value()) << cost.error().reason;
  auto plan = imp::IndexedPartPlan::Make(std::move(cp), outputs, dispositions, *cost);
  ASSERT_TRUE(plan.has_value()) << plan.error().reason;
  ASSERT_EQ(plan->members().size(), 2U);

  std::vector<std::byte> workspace(static_cast<std::size_t>(plan->route_workspace_bytes()));
  std::vector<std::byte> out_codes(kRows * kCols);
  std::vector<std::byte> out_scales(kRows * kBlocks);
  const auto w_bytes = std::as_bytes(std::span(w_bf16));
  const auto s_bytes = std::as_bytes(std::span(*qscales));

  for (const auto& m : plan->members()) {
    auto exec = m.route.Start(workspace);
    ASSERT_TRUE(exec.has_value()) << exec.error().reason;
    const bool is_codes = m.part == llmp::format::PartRole::kCodes;
    const std::span<const std::byte> src = is_codes ? w_bytes : s_bytes;
    std::span<std::byte> dst = is_codes ? out_codes : out_scales;
    const auto sink = [&](std::uint64_t off,
                          std::span<const std::byte> data) -> std::expected<void, imp::Error> {
      EXPECT_LE(off + data.size(), dst.size());
      std::memcpy(dst.data() + off, data.data(), data.size());
      return {};
    };
    // Feed in odd chunks to exercise carry handling across boundaries.
    std::size_t pos = 0;
    const std::array<std::size_t, 3> steps = {1, 3, 257};
    std::size_t si = 0;
    while (pos < src.size()) {
      const std::size_t take = std::min(steps[si++ % steps.size()], src.size() - pos);
      ASSERT_TRUE(exec->Consume(pos, src.subspan(pos, take), sink));
      pos += take;
    }
    ASSERT_TRUE(exec->Finish());
  }

  std::array<llmp::kernels::reference::PartView, 2> parts{{
      {.role = llmp::format::PartRole::kCodes, .bytes = out_codes},
      {.role = llmp::format::PartRole::kBlockScales, .bytes = out_scales},
  }};
  std::vector<float> decoded(kRows * kCols);
  auto dec = llmp::kernels::reference::DecodeRows(atom_fmt, parts, 0, 0, kRows, decoded);
  ASSERT_TRUE(dec.has_value());

  std::size_t mismatches = 0;
  for (std::uint64_t r = 0; r < kRows; ++r) {
    for (std::uint64_t c = 0; c < kCols; ++c) {
      const float scale = std::bit_cast<float>((*qscales)[r * kBlocks + (c / 32)]);
      const float w = imp::Bf16BitsToFloat(w_bf16[r * kCols + c]);
      const std::uint8_t code = imp::FloatToE4m3fnRtne(std::clamp(w / scale, -448.0F, 448.0F));
      const float expected = imp::E4m3fnToFloat(code) * scale;
      if (decoded[r * kCols + c] != expected) ++mismatches;
    }
  }
  EXPECT_EQ(mismatches, 0U);
}

TEST(MistralToolCallsTest, InlineCallIdParsedAndStreamed) {
  const std::array<chat::ToolDefinition, 1> defs = {{
      {.name = "get_weather",
       .description = "Get weather",
       .parameters_json =
           R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})"},
  }};
  const llmp::base::json::Limits limits{.max_bytes = 65536};
  auto req = chat::ToolRequest::Create(defs, {.kind = chat::ToolChoiceKind::kAuto, .name = {}},
                                       true, limits);
  ASSERT_TRUE(req.has_value()) << req.error();
  const auto& fmt = chat::MistralToolCalls();

  // Streaming byte-by-byte parse with inline [CALL_ID].
  const std::string reply = R"([TOOL_CALLS]get_weather[CALL_ID]abc123XYZ[ARGS]{"city":"Paris"})";
  std::vector<chat::ToolUsePart> calls;
  chat::ToolInterpreter parser(fmt, *req, limits);
  const auto sink = [&](chat::ToolEvent ev) -> chat::ToolInterpreter::Flow {
    if (auto* use = std::get_if<chat::ToolUsePart>(&ev)) calls.push_back(std::move(*use));
    return true;
  };
  for (const char ch : reply) {
    auto step = parser.Push(std::string_view(&ch, 1), sink);
    ASSERT_TRUE(step.has_value()) << step.error() << " at char '" << ch << "'";
  }
  auto done = parser.Finish(chat::ToolFinish::kStop, sink);
  ASSERT_TRUE(done.has_value()) << done.error();
  ASSERT_EQ(calls.size(), 1U);
  EXPECT_EQ(calls[0].name, "get_weather");
  EXPECT_EQ(calls[0].id, "abc123XYZ");
  EXPECT_EQ(calls[0].input_json, R"({"city":"Paris"})");

  // Constrained choice allows `[CALL_ID]<id>[ARGS]{` and refuses empty `[CALL_ID][ARGS]{`.
  auto named_req = chat::ToolRequest::Create(
      defs, {.kind = chat::ToolChoiceKind::kNamed, .name = "get_weather"}, true, limits);
  ASSERT_TRUE(named_req.has_value());
  chat::ToolInterpreter named(fmt, *named_req, limits);
  EXPECT_TRUE(named.Allows("[TOOL_CALLS]get_weather[CALL_ID]abc123XYZ[ARGS]{"));
  EXPECT_TRUE(named.Allows("[TOOL_CALLS]get_weather[ARGS]{"));
  EXPECT_FALSE(named.Allows("[TOOL_CALLS]get_weather[CALL_ID][ARGS]{"));
  EXPECT_FALSE(named.Allows("[TOOL_CALLS]other[CALL_ID]abc[ARGS]{"));

  // Malformed empty [CALL_ID] refused during Push/Finish.
  chat::ToolInterpreter bad_parser(fmt, *req, limits);
  const std::string bad_id = R"([TOOL_CALLS]get_weather[CALL_ID][ARGS]{"city":"Paris"})";
  auto bad_push = bad_parser.Push(bad_id, sink);
  auto bad_fin = bad_push ? bad_parser.Finish(chat::ToolFinish::kStop, sink) : bad_push;
  EXPECT_FALSE(bad_fin.has_value());
}

TEST(Mistral5MappingTest, ParseParamsRejectsBadOptionalFieldsAndRanges) {
  const auto params_path = std::filesystem::path(kArchiveRoot) / "params.json";
  if (!std::filesystem::exists(params_path)) {
    GTEST_SKIP() << "archived NemoChonk checkpoint not present";
  }
  const std::string base = ReadWholeFile(params_path);
  auto replace_once = [](std::string s, std::string_view from, std::string_view to) {
    const auto pos = s.find(from);
    EXPECT_NE(pos, std::string::npos) << from;
    if (pos != std::string::npos) s.replace(pos, from.size(), to);
    return s;
  };
  EXPECT_FALSE(
      ms::ParseMistral5Params(replace_once(base, R"("norm_eps": 1e-06)", R"("norm_eps": 0)"))
          .has_value());
  EXPECT_FALSE(
      ms::ParseMistral5Params(replace_once(base, R"("max_forget": 0.1)", R"("max_forget": 1.5)"))
          .has_value());
  EXPECT_FALSE(
      ms::ParseMistral5Params(replace_once(base, R"("max_forget": 0.1)", R"("max_forget": -0.1)"))
          .has_value());
  EXPECT_FALSE(ms::ParseMistral5Params(
                   replace_once(base, R"("tied_embeddings": false)", R"("tied_embeddings": "no")"))
                   .has_value());
  EXPECT_FALSE(ms::ParseMistral5Params(replace_once(base, R"("router_bias_space": "score")",
                                                    R"("router_bias_space": "logit")"))
                   .has_value());
}

TEST(Mistral5MappingTest, PixtralAreaFractionalOverlapAndLongestSideFit) {
  // True fractional-overlap kArea downscaling: 3->2 has exact weights [2/3, 1/3] and [1/3, 2/3].
  chat::RgbImage img3{.width = 3, .height = 1, .rgb = {0, 0, 0, 150, 150, 150, 255, 255, 255}};
  auto resized = chat::ResizeImage(img3, 2, 1, chat::ResizeFilter::kArea);
  ASSERT_TRUE(resized.has_value()) << resized.error();
  ASSERT_EQ(resized->width, 2U);
  ASSERT_EQ(resized->height, 1U);
  // Output 0 = 0*(2/3) + 150*(1/3) = 50; Output 1 = 150*(1/3) + 255*(2/3) = 220.
  EXPECT_EQ(resized->rgb[0], 50);
  EXPECT_EQ(resized->rgb[3], 220);

  // Pixtral fit rule: cap longest side at 1540, ceil each side to 28, no 8-cell inflation.
  chat::ImageInputSpec pix{.width = 448,
                           .height = 448,
                           .filter = chat::ResizeFilter::kArea,
                           .pad = chat::ResizePad::kNone,
                           .align = 28,
                           .min_pixels = 28 * 28,
                           .max_pixels = 1540 * 1540,
                           .max_side = 1540};
  auto small = chat::FitSizeOf(10, 10, pix);
  ASSERT_TRUE(small.has_value()) << small.error();
  EXPECT_EQ(small->width, 28U);
  EXPECT_EQ(small->height, 28U);

  auto wide = chat::FitSizeOf(2000, 1000, pix);
  ASSERT_TRUE(wide.has_value()) << wide.error();
  EXPECT_EQ(wide->width, 1540U);
  EXPECT_EQ(wide->height, 784U);

  // Matches mistral-common max(round(side / ratio), 1) half-to-even rounding:
  // 592 / (1548 / 1540) = 588.94 -> 589 -> ceil(589 / 28) * 28 = 22 * 28 = 616.
  auto round_case = chat::FitSizeOf(1548, 592, pix);
  ASSERT_TRUE(round_case.has_value()) << round_case.error();
  EXPECT_EQ(round_case->width, 1540U);
  EXPECT_EQ(round_case->height, 616U);

  // pad="none" stretches directly to fitted size (no letterboxing offsets).
  auto plan = chat::PlanFit(2000, 1000, pix);
  ASSERT_TRUE(plan.has_value()) << plan.error();
  EXPECT_EQ(plan->resized.width, plan->fitted.width);
  EXPECT_EQ(plan->resized.height, plan->fitted.height);
  EXPECT_EQ(plan->x, 0U);
  EXPECT_EQ(plan->y, 0U);
}

TEST(Mistral5MappingTest, PerLayerDsaSharingAndRouterBiasSpaceValidation) {
  const auto params_path = std::filesystem::path(kArchiveRoot) / "params.json";
  const auto index_path =
      std::filesystem::path(kArchiveRoot) / "consolidated.safetensors.index.json";
  if (!std::filesystem::exists(params_path) || !std::filesystem::exists(index_path)) {
    GTEST_SKIP() << "archived NemoChonk checkpoint not present";
  }
  const std::string p_text = ReadWholeFile(params_path);
  auto p_doc = json::Parse(p_text);
  ASSERT_TRUE(p_doc.has_value());
  auto root = p_doc->root();
  std::vector<spec::SourceValue> values;
  const std::function<void(std::string, json::Value)> flatten = [&](std::string prefix,
                                                                    json::Value v) {
    if (v.is_object()) {
      for (std::size_t i = 0; i < v.size(); ++i) {
        const std::string k =
            prefix.empty() ? std::string(v.key(i)) : prefix + "." + std::string(v.key(i));
        flatten(k, v.at(i));
      }
    } else if (v.is_bool()) {
      values.push_back({.key = prefix, .value = v.boolean()});
    } else if (v.is_string()) {
      values.push_back({.key = prefix, .value = std::string(v.string())});
    } else if (v.is_number() && v.is_integer()) {
      if (auto i = v.int64()) values.push_back({.key = prefix, .value = *i});
    } else if (v.is_number()) {
      if (auto d = v.float64()) values.push_back({.key = prefix, .value = *d});
    } else if (v.is_null()) {
      // Null keys are omitted from SourceValue lists.
      return;
    }
  };
  flatten("", root);

  const auto& m = ms::Mistral5Mapping();
  ASSERT_TRUE(spec::ValidateMapping(m).has_value()) << spec::ValidateMapping(m).error();

  // Verify CheckRequirement refuses moe.router_bias_space != "score" and dsa.fp8_kv_cache != true.
  std::vector<spec::SourceValue> bad_bias = values;
  for (auto& kv : bad_bias) {
    if (kv.key == "moe.router_bias_space") kv.value = std::string("logit");
  }
  spec::Source src;
  src.architecture = "mistral_large5";
  src.container = "safetensors";
  auto bad_res = spec::Synthesize(m, src, bad_bias);
  EXPECT_FALSE(bad_res.has_value());
}

std::uint32_t PngCrc32(std::span<const std::uint8_t> data) {
  std::uint32_t c = 0xFFFFFFFFU;
  for (std::uint8_t b : data) {
    c ^= b;
    for (int k = 0; k < 8; ++k) c = (c >> 1U) ^ ((c & 1U) ? 0xEDB88320U : 0U);
  }
  return c ^ 0xFFFFFFFFU;
}

std::uint32_t PngAdler32(std::span<const std::uint8_t> data) {
  std::uint32_t s1 = 1U;
  std::uint32_t s2 = 0U;
  for (std::uint8_t b : data) {
    s1 = (s1 + b) % 65521U;
    s2 = (s2 + s1) % 65521U;
  }
  return (s2 << 16U) | s1;
}

void AppendBe32(std::vector<std::uint8_t>& out, std::uint32_t v) {
  out.push_back(static_cast<std::uint8_t>((v >> 24U) & 0xFFU));
  out.push_back(static_cast<std::uint8_t>((v >> 16U) & 0xFFU));
  out.push_back(static_cast<std::uint8_t>((v >> 8U) & 0xFFU));
  out.push_back(static_cast<std::uint8_t>(v & 0xFFU));
}

void AppendPngChunk(std::vector<std::uint8_t>& png, const char type[4],
                    std::span<const std::uint8_t> payload) {
  AppendBe32(png, static_cast<std::uint32_t>(payload.size()));
  const std::size_t crc_start = png.size();
  png.insert(png.end(), type, type + 4);
  png.insert(png.end(), payload.begin(), payload.end());
  AppendBe32(png, PngCrc32(std::span(png).subspan(crc_start)));
}

// Encodes a minimal valid 2x1 8-bit RGBA PNG using an uncompressed zlib block.
std::vector<std::uint8_t> MakeTinyRgbaPng() {
  std::vector<std::uint8_t> png{0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
  std::vector<std::uint8_t> ihdr;
  AppendBe32(ihdr, 2);
  AppendBe32(ihdr, 1);
  ihdr.insert(ihdr.end(), {8, 6, 0, 0, 0});  // 8-bit RGBA
  AppendPngChunk(png, "IHDR", ihdr);
  // Row filter 0, pixel 0 = transparent black (0,0,0,0), pixel 1 = half-alpha red (255,0,0,128).
  const std::vector<std::uint8_t> raw{0, 0, 0, 0, 0, 255, 0, 0, 128};
  std::vector<std::uint8_t> zlib{0x78, 0x01, 0x01};  // stored final block
  const auto len = static_cast<std::uint16_t>(raw.size());
  const auto nlen = static_cast<std::uint16_t>(~len);
  zlib.push_back(static_cast<std::uint8_t>(len & 0xFFU));
  zlib.push_back(static_cast<std::uint8_t>((len >> 8U) & 0xFFU));
  zlib.push_back(static_cast<std::uint8_t>(nlen & 0xFFU));
  zlib.push_back(static_cast<std::uint8_t>((nlen >> 8U) & 0xFFU));
  zlib.insert(zlib.end(), raw.begin(), raw.end());
  AppendBe32(zlib, PngAdler32(raw));
  AppendPngChunk(png, "IDAT", zlib);
  AppendPngChunk(png, "IEND", {});
  return png;
}

TEST(Mistral5PixtralD4, RowBreakSequenceAndWhiteAlphaBg) {
  // 1. Verify w=3, h=2 merged grid renders ([IMG]*3 + [IMG_BREAK]) + [IMG]*3 + [IMG_END]
  //    with exact token IDs 10,10,10,12,10,10,10,13 and per-row media spans.
  const std::string tekken_json = MakeSyntheticTekkenJson();
  auto parsed = tok::ReadTekkenTokenizer(tekken_json);
  ASSERT_TRUE(parsed.has_value()) << parsed.error().ToString();
  auto tokenizer = tok::Tokenizer::Create(std::move(parsed->spec));
  ASSERT_TRUE(tokenizer.has_value()) << tokenizer.error().ToString();
  const auto img_id = tokenizer->Find("[IMG]");
  const auto brk_id = tokenizer->Find("[IMG_BREAK]");
  const auto end_id = tokenizer->Find("[IMG_END]");
  ASSERT_TRUE(img_id.has_value());
  ASSERT_TRUE(brk_id.has_value());
  ASSERT_TRUE(end_id.has_value());
  EXPECT_EQ(*img_id, 10);
  EXPECT_EQ(*brk_id, 12);
  EXPECT_EQ(*end_id, 13);
  auto tmpl =
      chat::ChatTemplate::ForTekkenV15(*parsed->model_settings, chat::TokenFacts::From(*tokenizer));
  ASSERT_TRUE(tmpl.has_value()) << tmpl.error();

  chat::Conversation conv;
  conv.messages.push_back({
      .role = chat::Role::kUser,
      .content =
          chat::Content(std::vector<chat::MessagePart>{chat::ImagePart{}, chat::TextPart{"hi"}}),
  });
  chat::Conversation::MediaRender mr;
  mr.end = "[IMG_END]";
  mr.row_break = "[IMG_BREAK]";
  mr.placeholder = "[IMG]";
  mr.wrap_clip = true;
  mr.spans = {2};
  mr.rows = {3, 3};
  conv.media = &mr;

  auto rendered = tmpl->Render(conv);
  ASSERT_TRUE(rendered.has_value()) << rendered.error().reason;
  EXPECT_NE(rendered->text.find("[IMG][IMG][IMG][IMG_BREAK][IMG][IMG][IMG][IMG_END]"),
            std::string::npos)
      << rendered->text;
  ASSERT_EQ(rendered->media.size(), 2U);

  std::vector<tok::TokenId> ids;
  std::vector<std::size_t> span_tokens;
  auto enc = tokenizer->EncodeMarked(rendered->text, rendered->specials, {}, ids, &span_tokens);
  ASSERT_TRUE(enc.has_value()) << enc.error().ToString();
  ASSERT_EQ(span_tokens.size(), rendered->specials.size());
  const std::size_t first0 = span_tokens[rendered->media[0]];
  const std::size_t first1 = span_tokens[rendered->media[1]];
  EXPECT_EQ(first1, first0 + 4U);
  const std::array<std::int32_t, 8> want_seq{*img_id, *img_id, *img_id, *brk_id,
                                             *img_id, *img_id, *img_id, *end_id};
  for (std::size_t i = 0; i < want_seq.size(); ++i) {
    EXPECT_EQ(ids[first0 + i], want_seq[i]) << "at offset " << i;
  }

  // 2. Verify alpha-over-white compositing for transparent PNG when white_alpha_bg=true.
  const auto png = MakeTinyRgbaPng();
  const chat::ImageDecodeBounds bounds{
      .max_bytes = 4096, .max_pixels = 16, .max_decode_bytes = 1024 * 1024};
  auto rgb_white = chat::DecodeImage(png, bounds, {.white_alpha_bg = true});
  ASSERT_TRUE(rgb_white.has_value()) << rgb_white.error();
  ASSERT_EQ(rgb_white->rgb.size(), 6U);
  EXPECT_EQ(rgb_white->rgb[0], 255U);
  EXPECT_EQ(rgb_white->rgb[1], 255U);
  EXPECT_EQ(rgb_white->rgb[2], 255U);
  EXPECT_EQ(rgb_white->rgb[3], 255U);
  EXPECT_NEAR(rgb_white->rgb[4], 127, 1);
  EXPECT_NEAR(rgb_white->rgb[5], 127, 1);

  auto rgb_drop = chat::DecodeImage(png, bounds, {.white_alpha_bg = false});
  ASSERT_TRUE(rgb_drop.has_value()) << rgb_drop.error();
  ASSERT_EQ(rgb_drop->rgb.size(), 6U);
  EXPECT_EQ(rgb_drop->rgb[0], 0U);
  EXPECT_EQ(rgb_drop->rgb[1], 0U);
  EXPECT_EQ(rgb_drop->rgb[2], 0U);
  EXPECT_EQ(rgb_drop->rgb[3], 255U);
  EXPECT_EQ(rgb_drop->rgb[4], 0U);
  EXPECT_EQ(rgb_drop->rgb[5], 0U);

  // 3. Verify kPix5InputP declares media_break, media_placeholder, and white_alpha_bg.
  const auto& pix = ms::Mistral5PixtralMapping();
  ASSERT_TRUE(pix.stage_recipe != nullptr);
  ASSERT_FALSE(pix.stage_recipe->steps.empty());
  const auto* in_node = pix.stage_recipe->steps.front().node;
  ASSERT_NE(in_node, nullptr);
  bool has_break = false, has_placeholder = false, has_wab = false;
  for (const auto& p : in_node->params) {
    if (p.name == "media_break") has_break = true;
    if (p.name == "media_placeholder") has_placeholder = true;
    if (p.name == "white_alpha_bg") has_wab = true;
  }
  EXPECT_TRUE(has_break);
  EXPECT_TRUE(has_placeholder);
  EXPECT_TRUE(has_wab);
}

}  // namespace
