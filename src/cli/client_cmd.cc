// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "cli/client_cmd.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "base/json.h"
#include "cli/cli.h"
#include "config/node_config.h"
#include "mcp/client_snippets.h"
#include "platform/diagnostics_probe.h"

namespace llmp::cli {
namespace {

constexpr std::string_view kClientUsage =
    "Usage: llmp client <opencode|claude-code|codex|gemini|antigravity|cursor|openai|ollama|env>\n"
    "                   [--url BASE_URL] [--model MODEL] [--config FILE] [--json]\n"
    "       llmp client config --client <TARGET> [--url BASE_URL] [--model MODEL] [--config FILE] "
    "[--json]\n"
    "       llmp client skill [claude-code|codex|opencode|antigravity|gemini|cursor|agents|all]\n"
    "                         [--url BASE_URL] [--os linux|macos|windows|all] [--config FILE] "
    "[--json]\n"
    "       llmp client list\n";

bool WriteAll(std::FILE* stream, std::string_view text) {
  return std::fwrite(text.data(), 1, text.size(), stream) == text.size() &&
         std::fflush(stream) == 0;
}

std::string LowerAscii(std::string_view sv) {
  std::string out(sv);
  for (char& c : out) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return out;
}

std::filesystem::path ResolveConfigPath(const std::optional<std::filesystem::path>& flag_path) {
  if (flag_path) return *flag_path;
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  if (const char* env = std::getenv("LLMP_CONFIG"); env != nullptr && env[0] != '\0') {
    return std::filesystem::path(env);
  }
  return std::filesystem::path(config::kDefaultConfigFile);
}

std::string_view ExtractUrlHost(std::string_view url) {
  const std::size_t scheme = url.find("://");
  std::string_view rest = (scheme == std::string_view::npos) ? url : url.substr(scheme + 3);
  if (const std::size_t slash = rest.find('/'); slash != std::string_view::npos) {
    rest = rest.substr(0, slash);
  }
  if (rest.starts_with('[')) {
    const std::size_t rb = rest.find(']');
    if (rb != std::string_view::npos) return rest.substr(1, rb - 1);
  }
  const std::size_t colon = rest.rfind(':');
  return (colon == std::string_view::npos) ? rest : rest.substr(0, colon);
}

std::string DetectLiveBaseUrl(const config::NodeConfig& cfg) {
  const platform::TailscaleStatus ts = platform::ProbeTailscale();
  if (!cfg.tailscale.service.empty() && !ts.magic_dns_name.empty()) {
    const std::size_t dot = ts.magic_dns_name.find('.');
    if (dot != std::string::npos) {
      const std::string host = std::format("{}{}", cfg.tailscale.service, ts.magic_dns_name.substr(dot));
      return cfg.tailscale.https_port == 443
                 ? std::format("https://{}", host)
                 : std::format("https://{}:{}", host, cfg.tailscale.https_port);
    }
  }
  if (cfg.tailscale.mode != config::TailscaleMode::kOff) {
    for (const auto& route : ts.serve_routes) {
      if (!route.host.empty()) {
        const std::string port_suffix =
            route.port == 443 || route.port == 0 ? "" : std::format(":{}", route.port);
        if (route.target.find(std::to_string(cfg.client.port)) != std::string::npos) {
          return std::format("https://{}{}", route.host, port_suffix);
        }
      }
    }
    if (!ts.magic_dns_name.empty()) {
      return cfg.tailscale.https_port == 443
                 ? std::format("https://{}", ts.magic_dns_name)
                 : std::format("https://{}:{}", ts.magic_dns_name, cfg.tailscale.https_port);
    }
  }
  const bool has_tls = !cfg.tls.certificates.empty() || cfg.tls.local_ca;
  const std::uint16_t port = cfg.client.port;
  bool has_non_loopback = false;
  for (const auto& bind : cfg.client.bind) {
    if (bind.kind == config::BindEntry::Kind::kAddress) {
      const std::string& addr = bind.endpoint.address;
      const std::uint16_t p = bind.endpoint.port == 0 ? port : bind.endpoint.port;
      if (addr != "127.0.0.1" && addr != "::1" && addr != "0.0.0.0" && addr != "::") {
        const std::string_view scheme = has_tls ? "https" : "http";
        return bind.endpoint.ipv6 ? std::format("{}://[{}]:{}", scheme, addr, p)
                                  : std::format("{}://{}:{}", scheme, addr, p);
      }
      if (addr == "0.0.0.0" || addr == "::") {
        has_non_loopback = true;
      }
    }
  }
  if (has_non_loopback && has_tls) {
    return std::format("https://localhost:{}", port);
  }
  return std::format("http://127.0.0.1:{}", port);
}

std::expected<config::NodeConfig, std::string> LoadConfigOrDefaults(
    const std::optional<std::filesystem::path>& config_flag) {
  config::LoadOptions load;
  load.main_file = ResolveConfigPath(config_flag);
  load.main_file_optional = !config_flag.has_value();
  auto cfg = config::LoadNodeConfig(load);
  if (!cfg) {
    std::string msg;
    for (const auto& d : cfg.error()) {
      msg += (msg.empty() ? "" : "; ") + config::FormatDiagnostic(d);
    }
    return std::unexpected(msg);
  }
  return std::move(*cfg);
}

std::string CaReminder(std::string_view base_url, bool local_ca_enabled) {
  if (!NeedsLocalCaReminder(base_url, local_ca_enabled)) return {};
  return std::format(
      "\nNote: this endpoint uses llmp's local CA. On each client machine, install and verify it:\n"
      "  llmp tls ca-install --url {}\n",
      base_url);
}

int EmitSnippet(std::string_view target, const mcp::ClientSnippetOptions& opts,
                bool local_ca_enabled, bool as_json, std::FILE* out, std::FILE* err) {
  auto snippet = mcp::GenerateClientSnippet(target, opts);
  if (!snippet) {
    WriteAll(err, std::format("llmp client: {}\n", snippet.error()));
    return kExitUsage;
  }
  if (as_json) {
    const std::string json = snippet->ToJson() + "\n";
    return WriteAll(out, json) ? kExitOk : kExitFailure;
  }
  std::string text;
  text += std::format("Client:   {}\n", snippet->client);
  text += std::format("Base URL: {}\n", snippet->base_url);
  if (!snippet->mcp_url.empty()) {
    text += std::format("MCP URL:  {}\n", snippet->mcp_url);
  }
  if (!snippet->default_model.empty()) {
    text += std::format("Model:    {}\n", snippet->default_model);
  }
  if (snippet->auth_required) {
    text += std::format("Auth:     required (set ${})\n", snippet->auth_env_var);
  } else {
    text += "Auth:     optional (anonymous access allowed)\n";
  }
  if (!snippet->cli_commands.empty()) {
    text += "\nCommands:\n";
    for (const std::string& cmd : snippet->cli_commands) {
      text += std::format("  {}\n", cmd);
    }
  }
  if (!snippet->config_content.empty()) {
    if (!snippet->config_path.empty()) {
      text += std::format("\nConfig ({}):\n", snippet->config_path);
    } else {
      text += "\nConfig:\n";
    }
    text += snippet->config_content;
    if (!snippet->config_content.ends_with('\n')) text.push_back('\n');
  }
  if (!snippet->sdk_snippet.empty()) {
    text += "\nSDK snippet:\n";
    text += snippet->sdk_snippet;
    if (!snippet->sdk_snippet.ends_with('\n')) text.push_back('\n');
  }
  text += CaReminder(snippet->base_url, local_ca_enabled);
  return WriteAll(out, text) ? kExitOk : kExitFailure;
}

int EmitSkill(std::string_view target, std::string_view os_filter,
              const mcp::ClientSnippetOptions& opts, bool local_ca_enabled, bool as_json,
              std::FILE* out, std::FILE* err) {
  auto targets = mcp::GenerateSkillInstallCommands(target, opts);
  if (!targets) {
    WriteAll(err, std::format("llmp client skill: {}\n", targets.error()));
    return kExitUsage;
  }
  const bool show_posix = (os_filter == "all" || os_filter == "linux" || os_filter == "macos");
  const bool show_windows = (os_filter == "all" || os_filter == "windows");
  if (as_json) {
    std::string j = "{\"base_url\":";
    base::json::AppendQuoted(opts.base_url, j);
    j += ",\"os\":";
    base::json::AppendQuoted(os_filter, j);
    j += ",\"targets\":[";
    for (std::size_t i = 0; i < targets->size(); ++i) {
      if (i > 0) j.push_back(',');
      const auto& t = (*targets)[i];
      j += "{\"target\":";
      base::json::AppendQuoted(t.target, j);
      if (show_posix) {
        j += ",\"posix_path\":";
        base::json::AppendQuoted(t.posix_path, j);
        j += ",\"posix_command\":";
        base::json::AppendQuoted(t.posix_command, j);
      }
      if (show_windows) {
        j += ",\"windows_path\":";
        base::json::AppendQuoted(t.windows_path, j);
        j += ",\"powershell_command\":";
        base::json::AppendQuoted(t.powershell_command, j);
      }
      j.push_back('}');
    }
    j += "]}\n";
    return WriteAll(out, j) ? kExitOk : kExitFailure;
  }
  std::string text;
  for (const auto& t : *targets) {
    text += std::format("### {}\n", t.target);
    if (show_posix) {
      text += std::format("Linux/macOS ({}):\n  {}\n", t.posix_path, t.posix_command);
    }
    if (show_windows) {
      text += std::format("Windows PowerShell ({}):\n  {}\n", t.windows_path, t.powershell_command);
    }
    text.push_back('\n');
  }
  text += CaReminder(opts.base_url, local_ca_enabled);
  return WriteAll(out, text) ? kExitOk : kExitFailure;
}

}  // namespace

bool NeedsLocalCaReminder(std::string_view base_url, bool local_ca_enabled) {
  if (!local_ca_enabled) return false;
  if (!base_url.starts_with("https://")) return false;
  const std::string host = LowerAscii(ExtractUrlHost(base_url));
  if (host.empty()) return false;
  if (host.ends_with(".ts.net")) return false;
  return true;
}

int ClientCmd(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  if (args.empty()) {
    WriteAll(err, kClientUsage);
    return kExitUsage;
  }
  if (args[0] == "--help" || args[0] == "-h") {
    return WriteAll(out, kClientUsage) ? kExitOk : kExitFailure;
  }
  if (args[0] == "list") {
    if (args.size() > 1) {
      WriteAll(err, std::format("llmp client list: unexpected argument '{}'\n", args[1]));
      return kExitUsage;
    }
    std::string text = "Clients:\n";
    for (std::string_view c : mcp::SupportedSnippetClients()) {
      text += std::format("  {}\n", c);
    }
    text += "\nSkill targets:\n";
    for (std::string_view s : mcp::SupportedSkillTargets()) {
      text += std::format("  {}\n", s);
    }
    return WriteAll(out, text) ? kExitOk : kExitFailure;
  }

  std::string_view sub = args[0];
  std::size_t idx = 1;
  bool is_skill = false;
  std::string_view target;
  if (sub == "config") {
    // Expect `--client <target>` below.
  } else if (sub == "skill") {
    is_skill = true;
    target = "all";
    if (idx < args.size() && !args[idx].starts_with('-')) {
      target = args[idx++];
    }
  } else {
    target = sub;
  }

  std::optional<std::string> url_override;
  std::optional<std::string> model_override;
  std::optional<std::filesystem::path> config_flag;
  std::string_view os_filter = "all";
  bool as_json = false;

  for (std::size_t i = idx; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "--help" || arg == "-h") {
      return WriteAll(out, kClientUsage) ? kExitOk : kExitFailure;
    }
    if (arg == "--json") {
      as_json = true;
    } else if (arg == "--client") {
      if (sub != "config" || i + 1 >= args.size() || args[i + 1].empty()) {
        WriteAll(err, std::format("llmp client: invalid --client flag\n{}", kClientUsage));
        return kExitUsage;
      }
      target = args[++i];
    } else if (arg == "--url") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteAll(err, "llmp client: --url requires a base URL\n");
        return kExitUsage;
      }
      url_override = std::string(args[++i]);
    } else if (arg == "--model") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteAll(err, "llmp client: --model requires a model name\n");
        return kExitUsage;
      }
      model_override = std::string(args[++i]);
    } else if (arg == "--os") {
      if (!is_skill || i + 1 >= args.size()) {
        WriteAll(err, std::format("llmp client: invalid --os flag\n{}", kClientUsage));
        return kExitUsage;
      }
      os_filter = args[++i];
      if (os_filter != "linux" && os_filter != "macos" && os_filter != "windows" &&
          os_filter != "all") {
        WriteAll(err, "llmp client skill: --os must be linux, macos, windows, or all\n");
        return kExitUsage;
      }
    } else if (arg == "--config") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteAll(err, "llmp client: --config requires a file\n");
        return kExitUsage;
      }
      config_flag = std::filesystem::path(args[++i]);
    } else {
      WriteAll(err, std::format("llmp client: unknown option '{}'\n{}", arg, kClientUsage));
      return kExitUsage;
    }
  }

  if (sub == "config" && target.empty()) {
    WriteAll(err, std::format("llmp client config: --client <TARGET> is required\n{}", kClientUsage));
    return kExitUsage;
  }

  auto cfg = LoadConfigOrDefaults(config_flag);
  if (!cfg) {
    WriteAll(err, std::format("llmp client: {}\n", cfg.error()));
    return kExitFailure;
  }

  mcp::ClientSnippetOptions opts;
  opts.base_url = url_override ? *url_override : DetectLiveBaseUrl(*cfg);
  opts.default_model = model_override ? *model_override : cfg->client.default_model;
  for (const auto& m : cfg->models) {
    if (m.enabled) {
      opts.chat_models.push_back(m.name);
      if (opts.default_model.empty()) opts.default_model = m.name;
    }
  }
  opts.auth_required = (!cfg->client.api_keys.empty() || cfg->client.api_key_file.has_value());
  opts.auth_env_var = "LLMP_API_KEY";

  const bool local_ca_enabled = cfg->tls.local_ca;
  if (is_skill) {
    return EmitSkill(target, os_filter, opts, local_ca_enabled, as_json, out, err);
  }
  return EmitSnippet(target, opts, local_ca_enabled, as_json, out, err);
}

}  // namespace llmp::cli
