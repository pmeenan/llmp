// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "cli/config_cmd.h"

#include <unistd.h>

#include <algorithm>
#include <chrono>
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
#include "config/config_edit.h"
#include "config/node_config.h"
#include "platform/diagnostics_probe.h"
#include "platform/process.h"

namespace llmp::cli {
namespace {

constexpr std::string_view kConfigUsage =
    "Usage: llmp config show [--config FILE] [--json]\n"
    "       llmp config get <KEY> [--config FILE] [--json]\n"
    "       llmp config set <KEY> <VALUE> [--config FILE]\n"
    "       llmp config unset <KEY> [--config FILE]\n"
    "       llmp config check [--config FILE] [--json]\n"
    "       llmp config reset [--config FILE]\n"
    "       llmp config tailscale enable [--mode serve|cert] [--https PORT] [--service NAME] "
    "[--config FILE] [--json]\n"
    "       llmp config tailscale disable [--https PORT] [--config FILE] [--json]\n"
    "       llmp config tailscale status [--config FILE] [--json]\n";

constexpr std::string_view kModelUsage =
    "Usage: llmp model enable <ALIAS> [--config FILE]\n"
    "       llmp model disable <ALIAS> [--config FILE]\n"
    "       llmp model set <ALIAS> [--context N] [--slots N] [--kv-encoding ENC]\n"
    "                      [--drafter ID] [--temperature F] [--top-p F] [--top-k N]\n"
    "                      [--reasoning-start S] [--reasoning-end S]\n"
    "                      [--max-request-class C] [--switching-policy P] [--config FILE]\n"
    "       llmp model default <ALIAS> [--config FILE]\n"
    "       llmp model alias set <ALIAS> <TARGET> [--config FILE]\n"
    "       llmp model alias rm <ALIAS> [--config FILE]\n"
    "       llmp model alias ls [--config FILE] [--json]\n";

bool WriteText(std::FILE* stream, std::string_view text) {
  return std::fwrite(text.data(), 1, text.size(), stream) == text.size() &&
         std::fflush(stream) == 0;
}

std::filesystem::path ResolveConfigPath(const std::optional<std::filesystem::path>& flag_path) {
  if (flag_path) return *flag_path;
  if (const char* env = std::getenv("LLMP_CONFIG"); env != nullptr && env[0] != '\0') {
    return std::filesystem::path(env);
  }
  return std::filesystem::path(config::kDefaultConfigFile);
}

std::optional<std::uint16_t> ParsePort(std::string_view s) {
  if (s.empty()) return std::nullopt;
  unsigned long p = 0;
  for (char c : s) {
    if (c < '0' || c > '9') return std::nullopt;
    p = p * 10 + static_cast<unsigned long>(c - '0');
    if (p > 65535) return std::nullopt;
  }
  if (p == 0) return std::nullopt;
  return static_cast<std::uint16_t>(p);
}

bool IsValidAlias(std::string_view s) {
  if (s.empty() || s.size() > config::kMaxModelName) return false;
  const auto is_alnum = [](char c) {
    return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
  };
  if (!is_alnum(s.front())) return false;
  for (char c : s) {
    if (!is_alnum(c) && c != '.' && c != '_' && c != '-') return false;
  }
  return true;
}

bool IsValidServiceName(std::string_view s) {
  if (s.empty() || s.size() > 63) return false;
  const auto is_alnum = [](char c) {
    return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
  };
  if (!is_alnum(s.front())) return false;
  for (char c : s) {
    if (!is_alnum(c) && c != '-') return false;
  }
  return true;
}

std::string QuoteTomlString(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 2);
  out.push_back('"');
  for (char c : s) {
    if (c == '"' || c == '\\') {
      out.push_back('\\');
      out.push_back(c);
    } else {
      out.push_back(c);
    }
  }
  out.push_back('"');
  return out;
}

std::string QuoteConfigKeyPart(std::string_view part) {
  const bool bare = !part.empty() && std::ranges::all_of(part, [](char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
           c == '_' || c == '-';
  });
  if (bare) return std::string(part);
  return QuoteTomlString(part);
}

std::optional<std::filesystem::path> FindTailscaleBinary() {
  for (const std::string_view dir : {"/usr/bin", "/usr/local/bin", "/bin"}) {
    std::filesystem::path p = std::filesystem::path(dir) / "tailscale";
    if (::access(p.c_str(), X_OK) == 0) return p;
  }
  if (const char* path_env = std::getenv("PATH"); path_env != nullptr && path_env[0] != '\0') {
    std::string_view rest(path_env);
    while (!rest.empty()) {
      const std::size_t sep = rest.find(':');
      const std::string_view entry = (sep == std::string_view::npos) ? rest : rest.substr(0, sep);
      if (!entry.empty()) {
        std::filesystem::path p = std::filesystem::path(entry) / "tailscale";
        if (::access(p.c_str(), X_OK) == 0) return p;
      }
      if (sep == std::string_view::npos) break;
      rest.remove_prefix(sep + 1);
    }
  }
  return std::nullopt;
}

std::string BuildTailscaleEndpointUrl(const platform::TailscaleStatus& ts,
                                      std::string_view service, std::uint16_t port) {
  std::string host = ts.magic_dns_name;
  if (!service.empty()) {
    const std::size_t dot = ts.magic_dns_name.find('.');
    if (dot != std::string::npos) {
      host = std::format("{}{}", service, ts.magic_dns_name.substr(dot));
    } else {
      host = std::string(service);
    }
  }
  if (host.empty()) return {};
  if (port == 443) {
    return std::format("https://{}", host);
  }
  return std::format("https://{}:{}", host, port);
}

int ConfigTailscale(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  if (args.empty() || args[0] == "--help" || args[0] == "-h") {
    WriteText(args.empty() ? err : out, kConfigUsage);
    return args.empty() ? kExitUsage : kExitOk;
  }
  const std::string_view action = args[0];
  if (action != "enable" && action != "disable" && action != "status") {
    WriteText(err,
              std::format("llmp config tailscale: unknown action '{}'\n{}", action, kConfigUsage));
    return kExitUsage;
  }

  std::string_view mode_str = "serve";
  std::optional<std::uint16_t> https_port_override;
  std::optional<std::string> service_override;
  std::optional<std::filesystem::path> config_flag;
  bool as_json = false;

  for (std::size_t i = 1; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "--help" || arg == "-h") {
      return WriteText(out, kConfigUsage) ? kExitOk : kExitFailure;
    }
    if (arg == "--mode") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp config tailscale: --mode requires serve or cert\n");
        return kExitUsage;
      }
      mode_str = args[++i];
    } else if (arg == "--https") {
      if (i + 1 >= args.size()) {
        WriteText(err, "llmp config tailscale: --https requires a port (1-65535)\n");
        return kExitUsage;
      }
      const auto p = ParsePort(args[++i]);
      if (!p) {
        WriteText(err, "llmp config tailscale: invalid --https port (must be 1-65535)\n");
        return kExitUsage;
      }
      https_port_override = *p;
    } else if (arg == "--service") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp config tailscale: --service requires a name\n");
        return kExitUsage;
      }
      if (!IsValidServiceName(args[i + 1])) {
        WriteText(err,
                  "llmp config tailscale: --service must match [a-z0-9][a-z0-9-]{0,62}\n");
        return kExitUsage;
      }
      service_override = std::string(args[++i]);
    } else if (arg == "--config") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp config tailscale: --config requires a file\n");
        return kExitUsage;
      }
      config_flag = std::filesystem::path(args[++i]);
    } else if (arg == "--json") {
      as_json = true;
    } else {
      WriteText(err,
                std::format("llmp config tailscale: unknown option '{}'\n{}", arg, kConfigUsage));
      return kExitUsage;
    }
  }

  const std::filesystem::path cfg_path = ResolveConfigPath(config_flag);
  config::LoadOptions load_opts;
  load_opts.main_file = cfg_path;
  load_opts.main_file_optional = !config_flag.has_value();
  auto cfg = config::LoadNodeConfig(load_opts);
  if (!cfg) {
    for (const auto& d : cfg.error()) {
      WriteText(err, std::format("llmp config tailscale: {}\n", config::FormatDiagnostic(d)));
    }
    return kExitFailure;
  }

  const auto ts_status = platform::ProbeTailscale();

  if (action == "status") {
    const std::string endpoint_url =
        BuildTailscaleEndpointUrl(ts_status, cfg->tailscale.service, cfg->tailscale.https_port);
    if (as_json) {
      std::string j = "{\"mode\":";
      base::json::AppendQuoted(config::ToString(cfg->tailscale.mode), j);
      j.append(std::format(",\"https_port\":{}", cfg->tailscale.https_port));
      j.append(",\"service\":");
      base::json::AppendQuoted(cfg->tailscale.service, j);
      j.append(std::format(",\"client_port\":{}", cfg->client.port));
      j.append(std::format(",\"binary_found\":{},\"daemon_running\":{},\"backend_state\":",
                           ts_status.binary_found ? "true" : "false",
                           ts_status.daemon_running ? "true" : "false"));
      base::json::AppendQuoted(ts_status.backend_state, j);
      j.append(",\"magic_dns_name\":");
      base::json::AppendQuoted(ts_status.magic_dns_name, j);
      j.append(",\"endpoint_url\":");
      base::json::AppendQuoted(endpoint_url, j);
      j.append(std::format(",\"serve_available\":{},\"service_status\":",
                           ts_status.serve_available ? "true" : "false"));
      base::json::AppendQuoted(ts_status.service_status, j);
      j.append(",\"tailnet_ips\":[");
      for (std::size_t i = 0; i < ts_status.tailnet_ips.size(); ++i) {
        if (i > 0) j.push_back(',');
        base::json::AppendQuoted(ts_status.tailnet_ips[i], j);
      }
      j.append("],\"serve_routes\":[");
      for (std::size_t i = 0; i < ts_status.serve_routes.size(); ++i) {
        if (i > 0) j.push_back(',');
        const auto& r = ts_status.serve_routes[i];
        j.append("{\"host\":");
        base::json::AppendQuoted(r.host, j);
        j.append(std::format(",\"port\":{},\"target\":", r.port));
        base::json::AppendQuoted(r.target, j);
        j.push_back('}');
      }
      j.append("]}\n");
      return WriteText(out, j) ? kExitOk : kExitFailure;
    }

    std::string text;
    text += std::format("configured mode: {}\n", config::ToString(cfg->tailscale.mode));
    text += std::format("https port:      {}\n", cfg->tailscale.https_port);
    if (!cfg->tailscale.service.empty()) {
      text += std::format("service name:    svc:{}\n", cfg->tailscale.service);
    }
    text += std::format("local port:      {}\n", cfg->client.port);
    text += std::format("tailscale CLI:   {}\n", ts_status.binary_found ? "found" : "not found");
    text += std::format("tailscaled:      {}\n",
                        ts_status.daemon_running ? ts_status.backend_state : "not running");
    if (!ts_status.magic_dns_name.empty()) {
      text += std::format("MagicDNS:        {}\n", ts_status.magic_dns_name);
    }
    if (!ts_status.tailnet_ipv4.empty()) {
      text += std::format("tailnet IPv4:    {}\n", ts_status.tailnet_ipv4);
    }
    if (!endpoint_url.empty()) {
      text += std::format("endpoint URL:    {}\n", endpoint_url);
    }
    if (!ts_status.service_status.empty()) {
      text += std::format("serve status:    {}\n", ts_status.service_status);
    }
    for (const auto& r : ts_status.serve_routes) {
      text += std::format("  route: https://{}:{} -> {}\n", r.host, r.port, r.target);
    }
    if (!ts_status.error.empty()) {
      text += std::format("note:            {}\n", ts_status.error);
    }
    return WriteText(out, text) ? kExitOk : kExitFailure;
  }

  if (action == "enable") {
    if (mode_str != "serve" && mode_str != "cert") {
      WriteText(err, std::format("llmp config tailscale enable: invalid mode '{}' (use serve or "
                                 "cert)\n",
                                 mode_str));
      return kExitUsage;
    }
    const std::uint16_t https_port = https_port_override.value_or(cfg->tailscale.https_port);
    const std::string service = service_override.value_or(cfg->tailscale.service);

    if (auto rc = config::SetConfigValue(cfg_path, "tailscale.mode", QuoteTomlString(mode_str));
        !rc) {
      WriteText(err, std::format("llmp config tailscale enable: {}\n", rc.error()));
      return kExitFailure;
    }
    if (auto rc =
            config::SetConfigValue(cfg_path, "tailscale.https_port", std::to_string(https_port));
        !rc) {
      WriteText(err, std::format("llmp config tailscale enable: {}\n", rc.error()));
      return kExitFailure;
    }
    if (service_override) {
      if (auto rc =
              config::SetConfigValue(cfg_path, "tailscale.service", QuoteTomlString(*service_override));
          !rc) {
        WriteText(err, std::format("llmp config tailscale enable: {}\n", rc.error()));
        return kExitFailure;
      }
    }

    if (mode_str == "serve") {
      const std::string target = std::format("http://127.0.0.1:{}", cfg->client.port);
      std::vector<std::string> ts_args = {"serve", "--bg"};
      if (!service.empty()) {
        ts_args.push_back(std::format("--service=svc:{}", service));
      }
      ts_args.push_back(std::format("--https={}", https_port));
      ts_args.push_back(target);

      std::string cmd_str = "tailscale";
      for (const auto& a : ts_args) {
        cmd_str += " " + a;
      }

      bool applied = false;
      std::string ts_note;
      if (const auto ts_bin = FindTailscaleBinary(); ts_bin && ts_status.daemon_running) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        auto res = platform::RunCapturing(
            *ts_bin, ts_args, "", 64 * 1024,
            [deadline] { return std::chrono::steady_clock::now() >= deadline; });
        if (res && !res->cancelled && res->exit_code == 0) {
          applied = true;
          ts_note = res->out;
        } else if (res) {
          ts_note = res->err.empty() ? res->out : res->err;
        } else {
          ts_note = res.error();
        }
      } else {
        ts_note = "tailscale CLI/daemon not active; run command above once tailscaled is running";
      }

      const std::string endpoint_url = BuildTailscaleEndpointUrl(ts_status, service, https_port);
      if (as_json) {
        std::string j = "{\"mode\":\"serve\",\"https_port\":";
        j.append(std::format("{},\"applied\":{},\"command\":", https_port,
                             applied ? "true" : "false"));
        base::json::AppendQuoted(cmd_str, j);
        j.append(",\"endpoint_url\":");
        base::json::AppendQuoted(endpoint_url, j);
        j.append(",\"note\":");
        base::json::AppendQuoted(ts_note, j);
        j.append("}\n");
        return WriteText(out, j) ? kExitOk : kExitFailure;
      }
      std::string msg = std::format("configured [tailscale] mode = \"serve\", https_port = {}\n",
                                    https_port);
      msg += std::format("command: {}\n", cmd_str);
      if (applied) {
        msg += "status:  applied\n";
      } else {
        msg += std::format("status:  pending ({})\n", ts_note);
      }
      if (!endpoint_url.empty()) {
        msg += std::format("URL:     {}\n", endpoint_url);
      }
      return WriteText(out, msg) ? kExitOk : kExitFailure;
    }

    // cert mode
    if (auto rc =
            config::SetConfigValue(cfg_path, "client.bind", R"(["loopback", "tailscale"])");
        !rc) {
      WriteText(err, std::format("llmp config tailscale enable: {}\n", rc.error()));
      return kExitFailure;
    }
    const std::string dns =
        ts_status.magic_dns_name.empty() ? "<node>.<tailnet>.ts.net" : ts_status.magic_dns_name;
    const std::string msg = std::format(
        "configured [tailscale] mode = \"cert\" and [client] bind = [\"loopback\", \"tailscale\"]\n"
        "Next steps:\n"
        "  sudo tailscale cert --cert-file /var/lib/llmp/tls/{0}.crt "
        "--key-file /var/lib/llmp/tls/{0}.key {0}\n"
        "  sudo systemctl enable --now llmp-tailscale-cert.timer\n",
        dns);
    if (as_json) {
      std::string j = "{\"mode\":\"cert\",\"magic_dns_name\":";
      base::json::AppendQuoted(dns, j);
      j.append(",\"timer\":\"llmp-tailscale-cert.timer\"}\n");
      return WriteText(out, j) ? kExitOk : kExitFailure;
    }
    return WriteText(out, msg) ? kExitOk : kExitFailure;
  }

  // disable
  const std::uint16_t https_port = https_port_override.value_or(cfg->tailscale.https_port);
  std::string cmd_str;
  if (cfg->tailscale.mode == config::TailscaleMode::kServe) {
    std::vector<std::string> ts_args = {"serve"};
    if (!cfg->tailscale.service.empty()) {
      ts_args.push_back(std::format("--service=svc:{}", cfg->tailscale.service));
    }
    ts_args.push_back(std::format("--https={}", https_port));
    ts_args.push_back("off");
    cmd_str = "tailscale";
    for (const auto& a : ts_args) cmd_str += " " + a;
    if (const auto ts_bin = FindTailscaleBinary(); ts_bin && ts_status.daemon_running) {
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
      auto res = platform::RunCapturing(
          *ts_bin, ts_args, "", 64 * 1024,
          [deadline] { return std::chrono::steady_clock::now() >= deadline; });
      if (!res || res->cancelled || res->exit_code != 0) {
        const std::string detail = !res                ? res.error()
                                   : res->cancelled    ? "timed out"
                                   : !res->err.empty() ? res->err
                                   : !res->out.empty() ? res->out
                                   : std::format("exit code {}", res->exit_code);
        WriteText(err, std::format("llmp config tailscale disable: '{}' failed: {}\n", cmd_str,
                                   detail));
        return kExitFailure;
      }
    }
  }
  if (auto rc = config::SetConfigValue(cfg_path, "tailscale.mode", "\"off\""); !rc) {
    WriteText(err, std::format("llmp config tailscale disable: {}\n", rc.error()));
    return kExitFailure;
  }
  if (as_json) {
    std::string j = "{\"mode\":\"off\",\"command\":";
    base::json::AppendQuoted(cmd_str, j);
    j.append("}\n");
    return WriteText(out, j) ? kExitOk : kExitFailure;
  }
  return WriteText(out, "disabled Tailscale integration\n") ? kExitOk : kExitFailure;
}

}  // namespace

int Config(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  if (args.empty() || args[0] == "--help" || args[0] == "-h") {
    WriteText(args.empty() ? err : out, kConfigUsage);
    return args.empty() ? kExitUsage : kExitOk;
  }
  const std::string_view sub = args[0];
  if (sub == "tailscale") {
    return ConfigTailscale(args.subspan(1), out, err);
  }
  if (sub != "show" && sub != "get" && sub != "set" && sub != "unset" && sub != "check" &&
      sub != "reset") {
    WriteText(err, std::format("llmp config: unknown subcommand '{}'\n{}", sub, kConfigUsage));
    return kExitUsage;
  }

  std::optional<std::filesystem::path> config_flag;
  bool as_json = false;
  std::vector<std::string_view> pos;
  for (std::size_t i = 1; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "--help" || arg == "-h") {
      return WriteText(out, kConfigUsage) ? kExitOk : kExitFailure;
    }
    if (arg == "--config") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp config: --config requires a file\n");
        return kExitUsage;
      }
      config_flag = std::filesystem::path(args[++i]);
    } else if (arg == "--json") {
      as_json = true;
    } else if (arg.starts_with('-')) {
      WriteText(err, std::format("llmp config {}: unknown option '{}'\n{}", sub, arg, kConfigUsage));
      return kExitUsage;
    } else {
      pos.push_back(arg);
    }
  }

  const std::filesystem::path path = ResolveConfigPath(config_flag);

  if (sub == "show") {
    if (!pos.empty()) {
      WriteText(err, std::format("llmp config show: unexpected argument '{}'\n", pos.front()));
      return kExitUsage;
    }
    auto text = config::FormatConfigShow(path, as_json);
    if (!text) {
      WriteText(err, std::format("llmp config show: {}\n", text.error()));
      return kExitFailure;
    }
    return WriteText(out, *text) ? kExitOk : kExitFailure;
  }

  if (sub == "get") {
    if (pos.size() != 1) {
      WriteText(err, "Usage: llmp config get <KEY> [--config FILE] [--json]\n");
      return kExitUsage;
    }
    auto val = config::GetConfigValue(path, pos[0], as_json);
    if (!val) {
      WriteText(err, std::format("llmp config get: {}\n", val.error()));
      return kExitFailure;
    }
    std::string out_text = *val;
    if (!out_text.ends_with('\n')) out_text.push_back('\n');
    return WriteText(out, out_text) ? kExitOk : kExitFailure;
  }

  if (sub == "set") {
    if (pos.size() != 2) {
      WriteText(err, "Usage: llmp config set <KEY> <VALUE> [--config FILE]\n");
      return kExitUsage;
    }
    if (auto rc = config::SetConfigValue(path, pos[0], pos[1]); !rc) {
      WriteText(err, std::format("llmp config set: {}\n", rc.error()));
      return kExitFailure;
    }
    const std::string_view display_val =
        (pos[0] == "client.api_keys" || pos[0].starts_with("client.api_keys.")) ? "<redacted>"
                                                                                : pos[1];
    return WriteText(out, std::format("set {} = {}\n", pos[0], display_val)) ? kExitOk
                                                                             : kExitFailure;
  }

  if (sub == "unset") {
    if (pos.size() != 1) {
      WriteText(err, "Usage: llmp config unset <KEY> [--config FILE]\n");
      return kExitUsage;
    }
    if (auto rc = config::UnsetConfigValue(path, pos[0]); !rc) {
      WriteText(err, std::format("llmp config unset: {}\n", rc.error()));
      return kExitFailure;
    }
    return WriteText(out, std::format("unset {}\n", pos[0])) ? kExitOk : kExitFailure;
  }

  if (sub == "reset") {
    if (!pos.empty()) {
      WriteText(err, "Usage: llmp config reset [--config FILE]\n");
      return kExitUsage;
    }
    if (auto rc = config::ResetConfig(path); !rc) {
      WriteText(err, std::format("llmp config reset: {}\n", rc.error()));
      return kExitFailure;
    }
    return WriteText(out, std::format("reset {} to defaults\n", path.string())) ? kExitOk
                                                                                : kExitFailure;
  }

  // check
  if (!pos.empty()) {
    WriteText(err, "Usage: llmp config check [--config FILE] [--json]\n");
    return kExitUsage;
  }
  config::LoadOptions opts;
  opts.main_file = path;
  opts.main_file_optional = !config_flag.has_value();
  auto cfg = config::LoadNodeConfig(opts);
  if (as_json) {
    if (cfg) {
      std::string j = "{\"ok\":true,\"diagnostics\":[],\"path\":";
      base::json::AppendQuoted(path.string(), j);
      j.append("}\n");
      return WriteText(out, j) ? kExitOk : kExitFailure;
    }
    std::string j = "{\"ok\":false,\"diagnostics\":[";
    for (std::size_t i = 0; i < cfg.error().size(); ++i) {
      if (i > 0) j.push_back(',');
      base::json::AppendQuoted(config::FormatDiagnostic(cfg.error()[i]), j);
    }
    j.append("],\"path\":");
    base::json::AppendQuoted(path.string(), j);
    j.append("}\n");
    (void)WriteText(out, j);
    return kExitFailure;
  }
  if (!cfg) {
    for (const auto& d : cfg.error()) {
      WriteText(err, std::format("error: {}\n", config::FormatDiagnostic(d)));
    }
    return kExitFailure;
  }
  return WriteText(out, std::format("{}: OK\n", path.string())) ? kExitOk : kExitFailure;
}

int ModelCmd(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  if (args.empty() || args[0] == "--help" || args[0] == "-h") {
    WriteText(args.empty() ? err : out, kModelUsage);
    return args.empty() ? kExitUsage : kExitOk;
  }
  const std::string_view sub = args[0];

  if (sub == "alias") {
    if (args.size() < 2) {
      WriteText(err, kModelUsage);
      return kExitUsage;
    }
    const std::string_view action = args[1];
    std::optional<std::filesystem::path> config_flag;
    bool as_json = false;
    std::vector<std::string_view> pos;
    for (std::size_t i = 2; i < args.size(); ++i) {
      if (args[i] == "--config") {
        if (i + 1 >= args.size() || args[i + 1].empty()) {
          WriteText(err, "llmp model alias: --config requires a file\n");
          return kExitUsage;
        }
        config_flag = std::filesystem::path(args[++i]);
      } else if (args[i] == "--json") {
        as_json = true;
      } else if (args[i] == "--help" || args[i] == "-h") {
        return WriteText(out, kModelUsage) ? kExitOk : kExitFailure;
      } else {
        pos.push_back(args[i]);
      }
    }
    const std::filesystem::path path = ResolveConfigPath(config_flag);
    if (action == "set") {
      if (pos.size() != 2) {
        WriteText(err, "Usage: llmp model alias set <ALIAS> <TARGET> [--config FILE]\n");
        return kExitUsage;
      }
      if (!IsValidAlias(pos[0])) {
        WriteText(err, std::format("llmp model alias set: invalid alias '{}'\n", pos[0]));
        return kExitUsage;
      }
      const std::string key = "client.aliases." + QuoteConfigKeyPart(pos[0]);
      if (auto rc = config::SetConfigValue(path, key, QuoteTomlString(pos[1])); !rc) {
        WriteText(err, std::format("llmp model alias set: {}\n", rc.error()));
        return kExitFailure;
      }
      return WriteText(out, std::format("alias {} -> {}\n", pos[0], pos[1])) ? kExitOk
                                                                             : kExitFailure;
    }
    if (action == "rm") {
      if (pos.size() != 1) {
        WriteText(err, "Usage: llmp model alias rm <ALIAS> [--config FILE]\n");
        return kExitUsage;
      }
      const std::string key = "client.aliases." + QuoteConfigKeyPart(pos[0]);
      if (auto rc = config::UnsetConfigValue(path, key); !rc) {
        WriteText(err, std::format("llmp model alias rm: {}\n", rc.error()));
        return kExitFailure;
      }
      return WriteText(out, std::format("removed alias {}\n", pos[0])) ? kExitOk : kExitFailure;
    }
    if (action == "ls") {
      config::LoadOptions opts;
      opts.main_file = path;
      opts.main_file_optional = !config_flag.has_value();
      auto cfg = config::LoadNodeConfig(opts);
      if (!cfg) {
        for (const auto& d : cfg.error()) {
          WriteText(err, std::format("llmp model alias ls: {}\n", config::FormatDiagnostic(d)));
        }
        return kExitFailure;
      }
      if (as_json) {
        std::string j = "{";
        bool first = true;
        for (const auto& [k, v] : cfg->client.aliases) {
          if (!first) j.push_back(',');
          first = false;
          base::json::AppendQuoted(k, j);
          j.push_back(':');
          base::json::AppendQuoted(v, j);
        }
        j.append("}\n");
        return WriteText(out, j) ? kExitOk : kExitFailure;
      }
      if (cfg->client.aliases.empty()) {
        return WriteText(out, "no aliases configured\n") ? kExitOk : kExitFailure;
      }
      std::string text;
      for (const auto& [k, v] : cfg->client.aliases) {
        text += std::format("{} -> {}\n", k, v);
      }
      return WriteText(out, text) ? kExitOk : kExitFailure;
    }
    WriteText(err, std::format("llmp model alias: unknown action '{}'\n{}", action, kModelUsage));
    return kExitUsage;
  }

  std::optional<std::filesystem::path> config_flag;
  std::optional<std::string_view> alias;
  std::vector<std::pair<std::string, std::string>> updates;

  for (std::size_t i = 1; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "--help" || arg == "-h") {
      return WriteText(out, kModelUsage) ? kExitOk : kExitFailure;
    }
    if (arg == "--config") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp model: --config requires a file\n");
        return kExitUsage;
      }
      config_flag = std::filesystem::path(args[++i]);
    } else if (sub == "set" && arg == "--context") {
      if (i + 1 >= args.size()) {
        WriteText(err, "llmp model set: --context requires a value\n");
        return kExitUsage;
      }
      updates.emplace_back("context", std::string(args[++i]));
    } else if (sub == "set" && arg == "--slots") {
      if (i + 1 >= args.size()) {
        WriteText(err, "llmp model set: --slots requires a value\n");
        return kExitUsage;
      }
      updates.emplace_back("max_slots", std::string(args[++i]));
    } else if (sub == "set" && arg == "--kv-encoding") {
      if (i + 1 >= args.size()) {
        WriteText(err, "llmp model set: --kv-encoding requires a value\n");
        return kExitUsage;
      }
      updates.emplace_back("kv_cache_encoding", QuoteTomlString(args[++i]));
    } else if (sub == "set" && arg == "--drafter") {
      if (i + 1 >= args.size()) {
        WriteText(err, "llmp model set: --drafter requires a value\n");
        return kExitUsage;
      }
      updates.emplace_back("drafter", QuoteTomlString(args[++i]));
    } else if (sub == "set" && arg == "--temperature") {
      if (i + 1 >= args.size()) {
        WriteText(err, "llmp model set: --temperature requires a value\n");
        return kExitUsage;
      }
      updates.emplace_back("temperature", std::string(args[++i]));
    } else if (sub == "set" && arg == "--top-p") {
      if (i + 1 >= args.size()) {
        WriteText(err, "llmp model set: --top-p requires a value\n");
        return kExitUsage;
      }
      updates.emplace_back("top_p", std::string(args[++i]));
    } else if (sub == "set" && arg == "--top-k") {
      if (i + 1 >= args.size()) {
        WriteText(err, "llmp model set: --top-k requires a value\n");
        return kExitUsage;
      }
      updates.emplace_back("top_k", std::string(args[++i]));
    } else if (sub == "set" && arg == "--reasoning-start") {
      if (i + 1 >= args.size()) {
        WriteText(err, "llmp model set: --reasoning-start requires a value\n");
        return kExitUsage;
      }
      updates.emplace_back("reasoning_start", QuoteTomlString(args[++i]));
    } else if (sub == "set" && arg == "--reasoning-end") {
      if (i + 1 >= args.size()) {
        WriteText(err, "llmp model set: --reasoning-end requires a value\n");
        return kExitUsage;
      }
      updates.emplace_back("reasoning_end", QuoteTomlString(args[++i]));
    } else if (sub == "set" && arg == "--max-request-class") {
      if (i + 1 >= args.size()) {
        WriteText(err, "llmp model set: --max-request-class requires a value\n");
        return kExitUsage;
      }
      updates.emplace_back("max_request_class", QuoteTomlString(args[++i]));
    } else if (sub == "set" && arg == "--switching-policy") {
      if (i + 1 >= args.size()) {
        WriteText(err, "llmp model set: --switching-policy requires a value\n");
        return kExitUsage;
      }
      updates.emplace_back("switching_policy", QuoteTomlString(args[++i]));
    } else if (arg.starts_with('-')) {
      WriteText(err, std::format("llmp model {}: unknown option '{}'\n{}", sub, arg, kModelUsage));
      return kExitUsage;
    } else if (!alias) {
      alias = arg;
    } else {
      WriteText(err, std::format("llmp model {}: unexpected argument '{}'\n{}", sub, arg, kModelUsage));
      return kExitUsage;
    }
  }

  if (!alias || !IsValidAlias(*alias)) {
    WriteText(err, std::format("llmp model {}: missing or invalid model alias\n{}", sub, kModelUsage));
    return kExitUsage;
  }

  const std::filesystem::path path = ResolveConfigPath(config_flag);
  const std::string model_prefix = "models." + QuoteConfigKeyPart(*alias) + ".";

  if (sub == "enable" || sub == "disable") {
    const std::string_view val = (sub == "enable") ? "true" : "false";
    if (auto rc = config::SetConfigValue(path, model_prefix + "enabled", val); !rc) {
      WriteText(err, std::format("llmp model {}: {}\n", sub, rc.error()));
      return kExitFailure;
    }
    return WriteText(out, std::format("{}d model {}\n", sub, *alias)) ? kExitOk : kExitFailure;
  }

  if (sub == "default") {
    if (auto rc =
            config::SetConfigValue(path, "client.default_model", QuoteTomlString(*alias));
        !rc) {
      WriteText(err, std::format("llmp model default: {}\n", rc.error()));
      return kExitFailure;
    }
    return WriteText(out, std::format("default model set to {}\n", *alias)) ? kExitOk
                                                                            : kExitFailure;
  }

  if (sub == "set") {
    if (updates.empty()) {
      WriteText(err, std::format("llmp model set: no settings specified\n{}", kModelUsage));
      return kExitUsage;
    }
    for (const auto& [k, v] : updates) {
      if (auto rc = config::SetConfigValue(path, model_prefix + k, v); !rc) {
        WriteText(err, std::format("llmp model set: {}\n", rc.error()));
        return kExitFailure;
      }
    }
    return WriteText(out, std::format("updated {} setting(s) on {}\n", updates.size(), *alias))
               ? kExitOk
               : kExitFailure;
  }

  WriteText(err, std::format("llmp model: unknown subcommand '{}'\n{}", sub, kModelUsage));
  return kExitUsage;
}

}  // namespace llmp::cli
