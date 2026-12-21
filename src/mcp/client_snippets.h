// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Shared client CLI command, config snippet, and skill-install command
// generators (M3.11 Step 7). Never accepts or embeds raw API keys: every
// generated snippet references an environment variable placeholder.

#ifndef LLMP_MCP_CLIENT_SNIPPETS_H_
#define LLMP_MCP_CLIENT_SNIPPETS_H_

#include <expected>
#include <string>
#include <string_view>
#include <vector>

namespace llmp::mcp {

struct ClientSnippetOptions {
  std::string base_url = "https://localhost:8114";
  std::string default_model;
  std::vector<std::string> chat_models;
  bool auth_required = true;
  std::string auth_env_var = "LLMP_API_KEY";
  std::string mcp_server_name = "llmp";
};

struct ClientSnippet {
  std::string client;
  std::string base_url;
  std::string mcp_url;
  std::string default_model;
  bool auth_required = true;
  std::string auth_env_var;
  std::vector<std::string> cli_commands;
  std::string config_path;
  std::string config_content;
  std::string sdk_snippet;  // optional (e.g. Antigravity Python SDK)

  // Serializes the snippet to JSON (matching GET /llmp/v1/client-config).
  std::string ToJson() const;
};

struct SkillInstallTarget {
  std::string target;
  std::string posix_path;
  std::string windows_path;
  std::string posix_command;
  std::string powershell_command;
};

// Returns canonical supported client names.
std::vector<std::string_view> SupportedSnippetClients();

// Returns canonical supported skill install target names (excluding "all").
std::vector<std::string_view> SupportedSkillTargets();

// Generates ready-to-run CLI commands and config snippets for `client`:
// one of opencode, claude-code, codex, gemini, antigravity, cursor, openai,
// ollama, env.
std::expected<ClientSnippet, std::string> GenerateClientSnippet(
    std::string_view client, const ClientSnippetOptions& options);

// Generates curl (Linux/macOS) and PowerShell (Windows) commands that install
// the live SKILL.md into the target client's skills directory. `target` may be
// claude-code, codex, opencode, antigravity, gemini, cursor, agents, or all.
std::expected<std::vector<SkillInstallTarget>, std::string> GenerateSkillInstallCommands(
    std::string_view target, const ClientSnippetOptions& options);

}  // namespace llmp::mcp

#endif  // LLMP_MCP_CLIENT_SNIPPETS_H_
