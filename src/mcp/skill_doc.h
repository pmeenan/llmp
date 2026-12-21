// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Shared live-configured SKILL.md generator (M3.11 Step 7).
// Never embeds raw API keys; always references an environment variable.

#ifndef LLMP_MCP_SKILL_DOC_H_
#define LLMP_MCP_SKILL_DOC_H_

#include <cstdint>
#include <string>
#include <vector>

namespace llmp::mcp {

struct SkillModelSummary {
  std::string id;
  std::vector<std::string> modalities;  // e.g. "chat", "vision", "audio", "video", "image_gen", "tts", "stt", "embedding", "decision"
  std::uint64_t context_window = 0;
  bool reasoning = false;
  std::vector<std::string> voices;
};

struct SkillDocOptions {
  std::string base_url = "https://localhost:8114";
  std::string version = "0.1.0";
  bool auth_required = true;
  std::string auth_env_var = "LLMP_API_KEY";
  bool has_mcp = true;
  std::vector<SkillModelSummary> models;
};

// Generates a standard SKILL.md with YAML frontmatter and concise curl recipes
// covering every /v1/* and /llmp/v1/* endpoint with zero embedded secrets.
std::string GenerateSkillMarkdown(const SkillDocOptions& options);

}  // namespace llmp::mcp

#endif  // LLMP_MCP_SKILL_DOC_H_
