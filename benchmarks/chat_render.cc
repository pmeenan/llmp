// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// CPU-only: an artifact's chat rendering as serving tokenizes it (Llm::RenderChat:
// ReadChatAssets, the chosen ChatTemplate, EncodeMarked with the template's control
// tokens), for fixed message lists. No model execution. The M6 acceptance trace
// (tools/m6_trace.py) pins these token arrays by hash and checks them against the
// reference engines' tokenizers.
//
//   llmp_chat_render ARTIFACT_DIR CONVERSATIONS.json OUT.json
//
// CONVERSATIONS.json: {"conversations":[{"name":S,"add_generation_prompt":B,
//   "messages":[{"role":"system|user|assistant","content":S},...]},...]}
// OUT.json: {"artifact":ID,"template_sha256":H,"how":S,"renders":[{"name":S,"ids":[...]}]}

#include <cstdint>
#include <cstdio>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <print>
#include <string>
#include <utility>
#include <vector>

#include "artifact/artifact.h"
#include "base/json.h"
#include "chat/chat.h"
#include "config/node_config.h"
#include "runtime/model_settings.h"
#include "tokenizer/tokenizer.h"

namespace {
namespace fs = std::filesystem;
namespace chat = llmp::chat;
namespace json = llmp::base::json;
using Result = std::expected<void, std::string>;

constexpr std::uint64_t kMaxInputBytes = std::uint64_t{64} << 20U;

std::string Quoted(std::string_view text) {
  std::string out;
  json::AppendQuoted(text, out);
  return out;
}

std::expected<chat::Role, std::string> RoleOf(std::string_view name) {
  if (name == "system") return chat::Role::kSystem;
  if (name == "user") return chat::Role::kUser;
  if (name == "assistant") return chat::Role::kAssistant;
  return std::unexpected(std::format("unsupported role {}", Quoted(name)));
}

Result Run(int argc, char** argv) {
  if (argc != 4) return std::unexpected("usage: ARTIFACT_DIR CONVERSATIONS.json OUT.json");
  auto artifact = llmp::artifact::Artifact::Open(argv[1]);
  if (!artifact) return std::unexpected(artifact.error().ToString());
  const llmp::config::ModelEntry entry{};
  auto assets = llmp::runtime::ReadChatAssets(*artifact, entry);
  if (!assets) return std::unexpected(assets.error());
  if (!assets->chat_template) return std::unexpected("the artifact keeps no chat template");
  auto tokenizer = llmp::tokenizer::Tokenizer::Create(std::move(assets->spec));
  if (!tokenizer) return std::unexpected(tokenizer.error().ToString());
  auto chosen = chat::ChatTemplate::ForText(
      *assets->chat_template, chat::TokenFacts::From(*tokenizer), chat::jinja::Limits{});
  if (!chosen) return std::unexpected(chosen.error());

  auto input = llmp::runtime::ReadRegularFile(argv[2], kMaxInputBytes);
  if (!input) return std::unexpected(input.error());
  auto document = json::Parse(*input);
  if (!document) return std::unexpected(document.error().ToString());
  const auto list = document->root().find("conversations");
  if (!list || !list->is_array()) return std::unexpected("conversations: array required");

  std::string out = std::format(
      R"({{"artifact":{},"template_sha256":{},"how":{},"renders":[)", Quoted(artifact->id()),
      Quoted(chosen->sha256()),
      Quoted(chosen->how() == chat::ChatTemplate::How::kInterpreted ? "interpreted"
                                                                    : std::string(chosen->name())));
  for (std::size_t c = 0; c < list->size(); ++c) {
    const json::Value item = list->at(c);
    const auto name = item.find("name");
    const auto messages = item.find("messages");
    const auto generation = item.find("add_generation_prompt");
    if (!name || !name->is_string() || !messages || !messages->is_array() || !generation ||
        !generation->is_bool())
      return std::unexpected(
          std::format("conversation {}: name, messages and "
                      "add_generation_prompt required",
                      c));
    chat::Conversation conversation;
    conversation.add_generation_prompt = generation->boolean();
    conversation.enable_thinking = false;  // Llm::Defaults for a model without a thought channel
    for (std::size_t m = 0; m < messages->size(); ++m) {
      const json::Value message = messages->at(m);
      const auto role = message.find("role");
      const auto content = message.find("content");
      if (!role || !role->is_string() || !content || !content->is_string())
        return std::unexpected(
            std::format("{} message {}: role and content strings required", name->string(), m));
      auto parsed = RoleOf(role->string());
      if (!parsed) return std::unexpected(parsed.error());
      conversation.messages.push_back({.role = *parsed,
                                       .content = std::string(content->string()),
                                       .reasoning_content = std::nullopt,
                                       .tool_calls = {}});
    }
    auto rendered = chosen->Render(conversation);
    if (!rendered) return std::unexpected(rendered.error().ToString());
    std::vector<llmp::tokenizer::TokenId> ids;
    if (auto r =
            tokenizer->EncodeMarked(rendered->text, rendered->specials,
                                    {.special = llmp::tokenizer::SpecialTokens::kUserDefinedOnly,
                                     .add_bos_eos = false,
                                     .max_bytes = rendered->text.size()},
                                    ids);
        !r)
      return std::unexpected(r.error().ToString());
    out += std::format(R"({}{{"name":{},"ids":[)", c == 0 ? "" : ",", Quoted(name->string()));
    for (std::size_t i = 0; i < ids.size(); ++i)
      out += std::format("{}{}", i == 0 ? "" : ",", ids[i]);
    out += "]}";
  }
  out += "]}\n";
  std::ofstream file(argv[3], std::ios::binary | std::ios::trunc);
  file.write(out.data(), static_cast<std::streamsize>(out.size()));
  file.close();
  if (!file) return std::unexpected("output write or close failed");
  return {};
}
}  // namespace

int main(int argc, char** argv) {
  if (auto r = Run(argc, argv); !r) {
    std::println(stderr, "llmp_chat_render: {}", r.error());
    return 1;
  }
  return 0;
}
