// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "mcp/client_snippets.h"

#include <algorithm>
#include <cctype>
#include <format>
#include <string>
#include <string_view>
#include <vector>

#include "base/json.h"

namespace llmp::mcp {
namespace {

constexpr std::string_view kClaudeAliasPrefix = "claude-local-";

std::string_view TrimTrailingSlash(std::string_view url) {
  while (url.size() > 1 && url.ends_with('/')) {
    url.remove_suffix(1);
  }
  return url;
}

std::string LowerAscii(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (char ch : s) {
    out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
  }
  return out;
}

std::string SafeEnvVarName(std::string_view name) {
  if (name.empty()) return "LLMP_API_KEY";
  const bool ok = std::ranges::all_of(name, [](char ch) {
    return (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '_';
  });
  return ok ? std::string(name) : "LLMP_API_KEY";
}

std::string SafeServerName(std::string_view name) {
  if (name.empty()) return "llmp";
  const bool ok = std::ranges::all_of(name, [](char ch) {
    return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') ||
           ch == '-' || ch == '_';
  });
  return ok ? std::string(name) : "llmp";
}

std::string ClaudeModelId(std::string_view model) {
  if (model.empty()) return "default";
  const std::string lower = LowerAscii(model);
  if (lower.find("claude") != std::string::npos || lower.find("anthropic") != std::string::npos) {
    return std::string(model);
  }
  return std::format("{}{}", kClaudeAliasPrefix, model);
}

std::string Quoted(std::string_view s) {
  std::string out;
  base::json::AppendQuoted(s, out);
  return out;
}

SkillInstallTarget MakeSkillTarget(std::string_view target, std::string_view posix_path,
                                   std::string_view windows_path, std::string_view skill_url,
                                   bool auth_required, std::string_view env_var) {
  const std::string curl_auth =
      auth_required ? std::format("-H \"Authorization: Bearer ${}\" ", env_var) : "";
  const std::string ps_auth =
      auth_required ? std::format(" -Headers @{{ Authorization = \"Bearer $env:{}\" }}", env_var)
                    : "";
  // Extract parent directories cleanly for mkdir -p / New-Item.
  const std::size_t posix_slash = posix_path.rfind('/');
  const std::string_view posix_dir =
      posix_slash == std::string_view::npos ? "." : posix_path.substr(0, posix_slash);
  const std::size_t win_slash = windows_path.rfind('\\');
  const std::string_view win_dir =
      win_slash == std::string_view::npos ? "." : windows_path.substr(0, win_slash);

  return SkillInstallTarget{
      .target = std::string(target),
      .posix_path = std::string(posix_path),
      .windows_path = std::string(windows_path),
      .posix_command = std::format("mkdir -p {} && curl -fsSL {}{} -o {}", posix_dir, curl_auth,
                                   skill_url, posix_path),
      .powershell_command = std::format(
          "New-Item -ItemType Directory -Force -Path \"{}\" | Out-Null; "
          "Invoke-WebRequest -Uri \"{}\"{} -OutFile \"{}\"",
          win_dir, skill_url, ps_auth, windows_path),
  };
}

}  // namespace

std::vector<std::string_view> SupportedSnippetClients() {
  return {"opencode", "claude-code", "codex",  "gemini", "antigravity",
          "cursor",   "openai",      "ollama", "env"};
}

std::vector<std::string_view> SupportedSkillTargets() {
  return {"claude-code", "codex", "opencode", "antigravity", "gemini", "cursor", "agents"};
}

std::string ClientSnippet::ToJson() const {
  std::string out = "{";
  out += "\"client\":" + Quoted(client);
  out += ",\"base_url\":" + Quoted(base_url);
  out += ",\"mcp_url\":" + Quoted(mcp_url);
  out += ",\"default_model\":" + Quoted(default_model);
  out += std::format(",\"auth_required\":{}", auth_required ? "true" : "false");
  out += ",\"auth_env\":" + Quoted(auth_env_var);
  out += ",\"cli_commands\":[";
  for (std::size_t i = 0; i < cli_commands.size(); ++i) {
    if (i > 0) out += ",";
    out += Quoted(cli_commands[i]);
  }
  out += "]";
  out += ",\"cli_command\":" + Quoted(cli_commands.empty() ? "" : cli_commands.front());
  out += ",\"config_path\":" + Quoted(config_path);
  out += ",\"config_content\":" + Quoted(config_content);
  if (!sdk_snippet.empty()) {
    out += ",\"sdk_snippet\":" + Quoted(sdk_snippet);
  }
  out += "}";
  return out;
}

std::expected<ClientSnippet, std::string> GenerateClientSnippet(
    std::string_view client, const ClientSnippetOptions& options) {
  const std::string base(TrimTrailingSlash(options.base_url));
  const std::string v1 = std::format("{}/v1", base);
  const std::string mcp = std::format("{}/mcp", base);
  const std::string env_var = SafeEnvVarName(options.auth_env_var);
  const std::string server = SafeServerName(options.mcp_server_name);
  const std::string model = options.default_model.empty()
                                ? (options.chat_models.empty() ? "default"
                                                               : options.chat_models.front())
                                : options.default_model;

  ClientSnippet out{
      .client = std::string(client),
      .base_url = base,
      .mcp_url = mcp,
      .default_model = model,
      .auth_required = options.auth_required,
      .auth_env_var = env_var,
      .cli_commands = {},
      .config_path = {},
      .config_content = {},
      .sdk_snippet = {},
  };

  const std::string header_flag =
      options.auth_required
          ? std::format(" --header \"Authorization: Bearer ${{{}}}\"", env_var)
          : "";

  if (client == "claude-code") {
    const std::string claude_model = ClaudeModelId(model);
    out.cli_commands.push_back(
        std::format("claude mcp add --transport http {} {}{}", server, mcp, header_flag));
    out.cli_commands.push_back(std::format(
        "ANTHROPIC_BASE_URL={} ANTHROPIC_AUTH_TOKEN=\"${{{}}}\" "
        "CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY=1 "
        "CLAUDE_CODE_GATEWAY_HINT_HEADERS=1 "
        "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1 "
        "ANTHROPIC_DEFAULT_HAIKU_MODEL={} "
        "claude --model {}",
        base, env_var, claude_model, claude_model));
    out.config_path = "~/.claude/settings.json";
    out.config_content = std::format(
        "{{\n"
        "  \"env\": {{\n"
        "    \"ANTHROPIC_BASE_URL\": {},\n"
        "    \"ANTHROPIC_AUTH_TOKEN\": \"${}\",\n"
        "    \"CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY\": \"1\",\n"
        "    \"CLAUDE_CODE_GATEWAY_HINT_HEADERS\": \"1\",\n"
        "    \"CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS\": \"1\",\n"
        "    \"ANTHROPIC_DEFAULT_HAIKU_MODEL\": {},\n"
        "    \"ANTHROPIC_MODEL\": {}\n"
        "  }}\n"
        "}}",
        Quoted(base), env_var, Quoted(claude_model), Quoted(claude_model));
    return out;
  }

  if (client == "codex") {
    out.cli_commands.push_back(
        std::format("codex mcp add {} --url {}{}", server, mcp,
                    options.auth_required ? std::format(" --bearer-token-env-var {}", env_var)
                                          : ""));
    out.cli_commands.push_back(
        std::format("OPENAI_BASE_URL={} OPENAI_API_KEY=\"${{{}}}\" codex --model {}", v1, env_var,
                    model));
    out.config_path = "~/.codex/config.toml";
    out.config_content = std::format(
        "model_provider = \"llmp\"\n"
        "model = {}\n\n"
        "[model_providers.llmp]\n"
        "name = \"llmpalooza\"\n"
        "base_url = {}\n"
        "env_key = {}\n"
        "wire_api = \"responses\"\n\n"
        "[mcp_servers.{}]\n"
        "url = {}\n"
        "bearer_token_env_var = {}\n",
        Quoted(model), Quoted(v1), Quoted(env_var), server, Quoted(mcp), Quoted(env_var));
    return out;
  }

  if (client == "opencode") {
    out.cli_commands.push_back(
        std::format("opencode mcp add {} --url {}{}", server, mcp, header_flag));
    out.cli_commands.push_back(
        std::format("OPENAI_BASE_URL={} OPENAI_API_KEY=\"${{{}}}\" opencode", v1, env_var));
    out.config_path = "opencode.jsonc";
    std::string models_json;
    if (!options.chat_models.empty()) {
      models_json = ",\n      \"models\": {\n";
      for (std::size_t i = 0; i < options.chat_models.size(); ++i) {
        if (i > 0) models_json += ",\n";
        models_json += std::format("        {}: {{\"name\": {}}}", Quoted(options.chat_models[i]),
                                   Quoted(options.chat_models[i]));
      }
      models_json += "\n      }";
    }
    const std::string mcp_headers =
        options.auth_required
            ? std::format(",\n      \"headers\": {{\"Authorization\": \"Bearer {{env:{}}}\"}}",
                          env_var)
            : "";
    out.config_content = std::format(
        "{{\n"
        "  \"$schema\": \"https://opencode.ai/config.json\",\n"
        "  \"provider\": {{\n"
        "    \"llmp\": {{\n"
        "      \"npm\": \"@ai-sdk/openai-compatible\",\n"
        "      \"options\": {{\n"
        "        \"baseURL\": {},\n"
        "        \"apiKey\": \"{{env:{}}}\",\n"
        "        \"headers\": {{\"X-Title\": \"opencode\"}}\n"
        "      }}{}\n"
        "    }}\n"
        "  }},\n"
        "  \"mcp\": {{\n"
        "    \"{}\": {{\n"
        "      \"type\": \"remote\",\n"
        "      \"url\": {},\n"
        "      \"enabled\": true{}\n"
        "    }}\n"
        "  }}\n"
        "}}",
        Quoted(v1), env_var, models_json, server, Quoted(mcp), mcp_headers);
    return out;
  }

  if (client == "gemini") {
    out.cli_commands.push_back(
        std::format("gemini mcp add --transport http {} {}{}", server, mcp, header_flag));
    out.cli_commands.push_back(
        std::format("GOOGLE_GEMINI_BASE_URL={} GEMINI_API_KEY=\"${{{}}}\" gemini --model {}", base,
                    env_var, model));
    out.config_path = "~/.gemini/settings.json";
    const std::string headers_json =
        options.auth_required
            ? std::format(",\n      \"headers\": {{\"Authorization\": \"Bearer ${}\"}}", env_var)
            : "";
    out.config_content = std::format(
        "{{\n"
        "  \"mcpServers\": {{\n"
        "    \"{}\": {{\n"
        "      \"httpUrl\": {}{}\n"
        "    }}\n"
        "  }}\n"
        "}}",
        server, Quoted(mcp), headers_json);
    return out;
  }

  if (client == "antigravity") {
    out.cli_commands.push_back(
        std::format("agy mcp add --transport http {} {}{}", server, mcp, header_flag));
    out.cli_commands.push_back(
        std::format("OPENAI_BASE_URL={} OPENAI_API_KEY=\"${{{}}}\" agy", v1, env_var));
    out.config_path = "~/.gemini/config/mcp_config.json";
    const std::string headers_json =
        options.auth_required
            ? std::format(",\n      \"headers\": {{\"Authorization\": \"Bearer ${}\"}}", env_var)
            : "";
    out.config_content = std::format(
        "{{\n"
        "  \"mcpServers\": {{\n"
        "    \"{}\": {{\n"
        "      \"serverUrl\": {}{}\n"
        "    }}\n"
        "  }}\n"
        "}}",
        server, Quoted(mcp), headers_json);
    out.sdk_snippet = std::format(
        "import os\n"
        "from antigravity import LocalOpenAIAgentConfig\n\n"
        "config = LocalOpenAIAgentConfig(\n"
        "    base_url={},\n"
        "    api_key=os.environ.get({}, \"\"),\n"
        "    model={},\n"
        ")\n",
        Quoted(v1), Quoted(env_var), Quoted(model));
    return out;
  }

  if (client == "cursor") {
    out.cli_commands.push_back(
        std::format("Configure Cursor OpenAI Base URL: {} (API Key: ${{{}}})", v1, env_var));
    out.config_path = "~/.cursor/mcp.json";
    const std::string headers_json =
        options.auth_required
            ? std::format(",\n      \"headers\": {{\"Authorization\": \"Bearer ${{{}}}\"}}",
                          env_var)
            : "";
    out.config_content = std::format(
        "{{\n"
        "  \"mcpServers\": {{\n"
        "    \"{}\": {{\n"
        "      \"url\": {}{}\n"
        "    }}\n"
        "  }}\n"
        "}}",
        server, Quoted(mcp), headers_json);
    return out;
  }

  if (client == "openai") {
    out.cli_commands.push_back(std::format(
        "export OPENAI_BASE_URL={} OPENAI_API_KEY=\"${{{}}}\"", v1, env_var));
    out.cli_commands.push_back(
        std::format("curl -sS -H \"Authorization: Bearer ${{{}}}\" {}/models", env_var, v1));
    out.config_path = "env";
    out.config_content = std::format(
        "OPENAI_BASE_URL={}\nOPENAI_API_KEY=${}\nLLMP_DEFAULT_MODEL={}\n", v1, env_var, model);
    return out;
  }

  if (client == "ollama") {
    out.cli_commands.push_back(std::format("OLLAMA_HOST={} ollama list", base));
    out.config_path = "env";
    out.config_content = std::format("OLLAMA_HOST={}\n", base);
    return out;
  }

  if (client == "env") {
    const std::string claude_model = ClaudeModelId(model);
    out.cli_commands.push_back(std::format(
        "export LLMP_BASE_URL={} OPENAI_BASE_URL={} OLLAMA_HOST={} "
        "ANTHROPIC_BASE_URL={} ANTHROPIC_AUTH_TOKEN=\"${{{}}}\" "
        "OPENAI_API_KEY=\"${{{}}}\" "
        "CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY=1 "
        "CLAUDE_CODE_GATEWAY_HINT_HEADERS=1 "
        "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1 "
        "ANTHROPIC_DEFAULT_HAIKU_MODEL={}",
        base, v1, base, base, env_var, env_var, claude_model));
    out.config_path = "shell";
    out.config_content = std::format(
        "export LLMP_BASE_URL={}\n"
        "export OPENAI_BASE_URL={}\n"
        "export OPENAI_API_KEY=\"${{{}}}\"\n"
        "export OLLAMA_HOST={}\n"
        "export ANTHROPIC_BASE_URL={}\n"
        "export ANTHROPIC_AUTH_TOKEN=\"${{{}}}\"\n"
        "export CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY=1\n"
        "export CLAUDE_CODE_GATEWAY_HINT_HEADERS=1\n"
        "export CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1\n"
        "export ANTHROPIC_DEFAULT_HAIKU_MODEL={}\n",
        base, v1, env_var, base, base, env_var, claude_model);
    return out;
  }

  return std::unexpected(
      std::format("unknown client '{}'; expected one of: opencode, claude-code, codex, gemini, "
                  "antigravity, cursor, openai, ollama, env",
                  client));
}

std::expected<std::vector<SkillInstallTarget>, std::string> GenerateSkillInstallCommands(
    std::string_view target, const ClientSnippetOptions& options) {
  const std::string base(TrimTrailingSlash(options.base_url));
  const std::string skill_url = std::format("{}/llmp/v1/skill.md", base);
  const std::string env_var = SafeEnvVarName(options.auth_env_var);

  const auto make_one = [&](std::string_view t) -> std::optional<SkillInstallTarget> {
    if (t == "claude-code") {
      return MakeSkillTarget(t, "~/.claude/skills/llmp/SKILL.md",
                             "$HOME\\.claude\\skills\\llmp\\SKILL.md", skill_url,
                             options.auth_required, env_var);
    }
    if (t == "codex") {
      return MakeSkillTarget(t, "~/.codex/skills/llmp/SKILL.md",
                             "$HOME\\.codex\\skills\\llmp\\SKILL.md", skill_url,
                             options.auth_required, env_var);
    }
    if (t == "opencode") {
      return MakeSkillTarget(t, "~/.config/opencode/skills/llmp/SKILL.md",
                             "$HOME\\.config\\opencode\\skills\\llmp\\SKILL.md", skill_url,
                             options.auth_required, env_var);
    }
    if (t == "antigravity") {
      return MakeSkillTarget(t, "~/.gemini/antigravity/skills/llmp/SKILL.md",
                             "$HOME\\.gemini\\antigravity\\skills\\llmp\\SKILL.md", skill_url,
                             options.auth_required, env_var);
    }
    if (t == "gemini") {
      return MakeSkillTarget(t, "~/.gemini/skills/llmp/SKILL.md",
                             "$HOME\\.gemini\\skills\\llmp\\SKILL.md", skill_url,
                             options.auth_required, env_var);
    }
    if (t == "cursor") {
      return MakeSkillTarget(t, "~/.cursor/skills/llmp/SKILL.md",
                             "$HOME\\.cursor\\skills\\llmp\\SKILL.md", skill_url,
                             options.auth_required, env_var);
    }
    if (t == "agents") {
      return MakeSkillTarget(t, ".agents/skills/llmp/SKILL.md",
                             ".agents\\skills\\llmp\\SKILL.md", skill_url, options.auth_required,
                             env_var);
    }
    return std::nullopt;
  };

  std::vector<SkillInstallTarget> results;
  if (target == "all") {
    for (std::string_view t : SupportedSkillTargets()) {
      if (auto item = make_one(t)) {
        results.push_back(std::move(*item));
      }
    }
    return results;
  }

  auto single = make_one(target);
  if (!single) {
    return std::unexpected(
        std::format("unknown skill target '{}'; expected one of: claude-code, codex, opencode, "
                    "antigravity, gemini, cursor, agents, all",
                    target));
  }
  results.push_back(std::move(*single));
  return results;
}

}  // namespace llmp::mcp
