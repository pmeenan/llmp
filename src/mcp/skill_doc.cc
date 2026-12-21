// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "mcp/skill_doc.h"

#include <algorithm>
#include <format>
#include <string>
#include <string_view>

namespace llmp::mcp {
namespace {

std::string_view TrimTrailingSlash(std::string_view url) {
  while (url.size() > 1 && url.ends_with('/')) {
    url.remove_suffix(1);
  }
  return url;
}

std::string SafeEnvVarName(std::string_view name) {
  if (name.empty()) return "LLMP_API_KEY";
  const bool ok = std::ranges::all_of(name, [](char ch) {
    return (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '_';
  });
  return ok ? std::string(name) : "LLMP_API_KEY";
}

std::string FindModelForModality(const SkillDocOptions& opts, std::string_view modality,
                                 std::string_view fallback) {
  for (const auto& m : opts.models) {
    if (std::ranges::contains(m.modalities, modality)) {
      return m.id;
    }
  }
  if (modality == "chat" && !opts.models.empty()) {
    for (const auto& m : opts.models) {
      const bool non_chat = std::ranges::contains(m.modalities, "image_gen") ||
                            std::ranges::contains(m.modalities, "video_gen") ||
                            std::ranges::contains(m.modalities, "tts") ||
                            std::ranges::contains(m.modalities, "stt") ||
                            std::ranges::contains(m.modalities, "embedding") ||
                            std::ranges::contains(m.modalities, "decision");
      if (!non_chat) return m.id;
    }
  }
  return std::string(fallback);
}

}  // namespace

std::string GenerateSkillMarkdown(const SkillDocOptions& options) {
  const std::string_view base = TrimTrailingSlash(options.base_url);
  const std::string env_var = SafeEnvVarName(options.auth_env_var);
  const std::string auth_flag =
      options.auth_required ? std::format("-H \"Authorization: Bearer ${}\" ", env_var) : "";
  const std::string chat_model = FindModelForModality(options, "chat", "<chat-model>");
  const std::string image_model = FindModelForModality(options, "image_gen", "<image-model>");
  const std::string video_model = FindModelForModality(options, "video_gen", "<video-model>");
  const std::string tts_model = FindModelForModality(options, "tts", "<tts-model>");
  const std::string stt_model = FindModelForModality(options, "stt", "<stt-model>");
  const std::string embed_model = FindModelForModality(options, "embedding", "<embedding-model>");
  const std::string decide_model = FindModelForModality(options, "decision", "<decision-model>");

  std::string out;
  out.reserve(4096);
  out += std::format(
      "---\n"
      "name: llmpalooza\n"
      "description: Live local inference, multimodal media, and node control API for llmpalooza "
      "({})\n"
      "version: {}\n"
      "---\n\n"
      "# Llmpalooza API\n\n"
      "Base URL: `{}`\n\n"
      "Authentication: export `{}` in your environment (never embed raw keys in configs, "
      "skills, or prompts).\n",
      base, options.version, base, env_var);

  if (options.has_mcp) {
    out += std::format("Remote MCP (Streamable HTTP): `{}/mcp`\n", base);
  }

  if (!options.models.empty()) {
    out += "\n## Installed Models\n\n";
    for (const auto& m : options.models) {
      out += std::format("- `{}`", m.id);
      if (!m.modalities.empty()) {
        out += " (";
        for (std::size_t i = 0; i < m.modalities.size(); ++i) {
          if (i > 0) out += ", ";
          out += m.modalities[i];
        }
        out += ")";
      }
      if (m.context_window > 0) {
        out += std::format(", ctx={}", m.context_window);
      }
      if (m.reasoning) {
        out += ", reasoning";
      }
      if (!m.voices.empty()) {
        out += ", voices=";
        for (std::size_t i = 0; i < m.voices.size(); ++i) {
          if (i > 0) out += "/";
          out += m.voices[i];
        }
      }
      out += "\n";
    }
  }

  out += std::format(
      "\n## Inference Routes\n\n"
      "### List Models\n"
      "```sh\n"
      "curl -sS {}{}/v1/models\n"
      "```\n\n"
      "### Chat Completions & Continuation Reuse\n"
      "Pass `llmp-retain: final` to retain KV/continuation state and reuse the returned "
      "`llmp-continuation` handle; close it with `/llmp/v1/continuations/close` when done.\n"
      "```sh\n"
      "curl -sS -D - -X POST {}-H \"Content-Type: application/json\" \\\n"
      "  -H \"llmp-retain: final\" \\\n"
      "  -d '{{\"model\":\"{}\",\"messages\":[{{\"role\":\"user\",\"content\":\"hello\"}}]}}' \\\n"
      "  {}/v1/chat/completions\n"
      "```\n\n"
      "### Multimodal Input (Image / Audio / Video / PDF)\n"
      "```sh\n"
      "curl -sS -X POST {}-H \"Content-Type: application/json\" \\\n"
      "  -d '{{\"model\":\"{}\",\"messages\":[{{\"role\":\"user\",\"content\":["
      "{{\"type\":\"text\",\"text\":\"Describe this\"}},"
      "{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"data:image/png;base64,...\"}}}}"
      "]}}]}}' \\\n"
      "  {}/v1/chat/completions\n"
      "```\n\n"
      "### Responses API\n"
      "```sh\n"
      "curl -sS -X POST {}-H \"Content-Type: application/json\" \\\n"
      "  -d '{{\"model\":\"{}\",\"input\":\"hello\"}}' \\\n"
      "  {}/v1/responses\n"
      "```\n\n"
      "### Images (Generate & Edit)\n"
      "```sh\n"
      "curl -sS -X POST {}-H \"Content-Type: application/json\" \\\n"
      "  -d '{{\"model\":\"{}\",\"prompt\":\"a coastal lighthouse\"}}' \\\n"
      "  {}/v1/images/generations\n"
      "curl -sS -X POST {}-H \"Content-Type: application/json\" \\\n"
      "  -d '{{\"model\":\"{}\",\"prompt\":\"brighten sky\","
      "\"image\":\"data:image/png;base64,...\"}}' \\\n"
      "  {}/v1/images/edits\n"
      "```\n\n"
      "### Audio (Speech & Transcriptions)\n"
      "```sh\n"
      "curl -sS -X POST {}-H \"Content-Type: application/json\" \\\n"
      "  -d '{{\"model\":\"{}\",\"input\":\"Hello from llmpalooza.\"}}' \\\n"
      "  --output speech.wav {}/v1/audio/speech\n"
      "curl -sS -X POST {} \\\n"
      "  -F model={} -F file=@clip.wav {}/v1/audio/transcriptions\n"
      "```\n\n"
      "### Video (Async Submit, Poll, Content, Cancel)\n"
      "```sh\n"
      "curl -sS -X POST {}-H \"Content-Type: application/json\" \\\n"
      "  -d '{{\"model\":\"{}\",\"prompt\":\"ocean waves\",\"seconds\":2}}' \\\n"
      "  {}/v1/videos\n"
      "curl -sS {}{}/v1/videos/<id>\n"
      "curl -sS {}{}/v1/videos/<id>/content --output clip.mp4\n"
      "curl -sS -X DELETE {}{}/v1/videos/<id>\n"
      "```\n\n"
      "### Decision (SystemOne)\n"
      "```sh\n"
      "curl -sS -X POST {}-H \"Content-Type: application/json\" \\\n"
      "  -d '{{\"model\":\"{}\",\"state\":\"...\",\"questions\":[],"
      "\"decision_attention_layout\":\"auto\"}}' \\\n"
      "  {}/v1/systemone\n"
      "```\n\n"
      "### Embeddings\n"
      "```sh\n"
      "curl -sS -X POST {}-H \"Content-Type: application/json\" \\\n"
      "  -d '{{\"model\":\"{}\",\"input\":[\"hello\"]}}' \\\n"
      "  {}/v1/embeddings\n"
      "```\n\n"
      "## Lifecycle & Discovery (`/llmp/v1/*`)\n\n"
      "- `GET {}/llmp/v1/status` — live memory, residency, queues, and swap timings\n"
      "- `POST {}/llmp/v1/warm` — warm a model (`{{\"model\":\"{}\"}}`)\n"
      "- `POST {}/llmp/v1/release` — release a model or continuation handle\n"
      "- `POST {}/llmp/v1/continuations/close` — close a continuation (`{{\"handle\":\"...\"}}`)\n"
      "- `POST {}/llmp/v1/models/install` — start an async Hugging Face import job\n"
      "- `GET {}/llmp/v1/jobs` / `GET {}/llmp/v1/jobs/<id>` — inspect import jobs\n"
      "- `GET {}/llmp/v1/client-config?client=<name>` — generate client CLI/config snippets\n"
      "- `GET {}/llmp/v1/skill.md` — fetch this skill document live\n"
      "- `DELETE {}/llmp/v1/models/<id>` — remove artifact (admin API key required)\n",
      auth_flag, base, auth_flag, chat_model, base, auth_flag, chat_model, base, auth_flag,
      chat_model, base, auth_flag, image_model, base, auth_flag, image_model, base, auth_flag,
      tts_model, base, auth_flag, stt_model, base, auth_flag, video_model, base, auth_flag, base,
      auth_flag, base, auth_flag, base, auth_flag, decide_model, base, auth_flag, embed_model,
      base, base, base, chat_model, base, base, base, base, base, base, base, base);

  return out;
}

}  // namespace llmp::mcp
