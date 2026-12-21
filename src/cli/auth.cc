// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "cli/auth.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "base/json.h"
#include "cli/cli.h"
#include "config/api_keys.h"
#include "config/node_config.h"
#include "platform/diagnostics_probe.h"
#include "platform/paths.h"

namespace llmp::cli {
namespace {

constexpr std::string_view kAuthUsage =
    "Usage: llmp auth hf [set|status|clear] [--stdin] [--file PATH] [--config FILE] [--json]\n"
    "       llmp auth key create [--role inference|admin] [--label TEXT] [--file PATH] [--config "
    "FILE] [--json]\n"
    "       llmp auth key revoke <id-or-prefix> [--file PATH] [--config FILE]\n"
    "       llmp auth key list [--file PATH] [--config FILE] [--json]\n";

bool WriteText(std::FILE* stream, std::string_view text) {
  return std::fwrite(text.data(), 1, text.size(), stream) == text.size() &&
         std::fflush(stream) == 0;
}

std::filesystem::path DefaultConfigSubpath(std::string_view filename) {
  if (const char* xdg = std::getenv("XDG_CONFIG_HOME"); xdg != nullptr && xdg[0] != '\0') {
    return std::filesystem::path(xdg) / "llmp" / filename;
  }
  if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') {
    return std::filesystem::path(home) / ".config" / "llmp" / filename;
  }
  return std::filesystem::path("/etc/llmp") / filename;
}

std::optional<config::NodeConfig> TryLoadConfig(
    const std::optional<std::filesystem::path>& config_file) {
  config::LoadOptions opts;
  if (config_file) {
    opts.main_file = *config_file;
    opts.main_file_optional = false;
  } else {
    opts.main_file = std::filesystem::path(config::kDefaultConfigFile);
    opts.main_file_optional = true;
  }
  auto cfg = config::LoadNodeConfig(opts);
  if (!cfg) return std::nullopt;
  return std::move(*cfg);
}

std::expected<void, std::string> WriteSecretFileAtomic(const std::filesystem::path& path,
                                                       std::string_view secret) {
  std::error_code ec;
  const std::filesystem::path parent = path.parent_path();
  if (!parent.empty()) {
    std::vector<std::filesystem::path> to_create;
    std::filesystem::path cur = parent;
    while (!cur.empty()) {
      std::error_code st_ec;
      (void)std::filesystem::symlink_status(cur, st_ec);
      if (st_ec != std::errc::no_such_file_or_directory) {
        break;
      }
      to_create.push_back(cur);
      const std::filesystem::path next = cur.parent_path();
      if (next == cur) break;
      cur = next;
    }
    for (auto it = to_create.rbegin(); it != to_create.rend(); ++it) {
      const bool created = std::filesystem::create_directory(*it, ec);
      if (ec) {
        return std::unexpected(
            std::format("cannot create directory '{}': {}", it->string(), ec.message()));
      }
      // Only tighten permissions on directories we newly created; never chmod
      // pre-existing directories (e.g. /etc/llmp or /tmp).
      if (created) {
        (void)::chmod(it->c_str(), 0700);
      }
    }
  }
  const std::filesystem::path tmp =
      parent / std::format("{}.llmp-tmp.{}", path.filename().string(), ::getpid());
  const int fd =
      ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_NOFOLLOW, 0600);
  if (fd < 0) {
    return std::unexpected(
        std::format("cannot open temp token file '{}': {}", tmp.string(), std::strerror(errno)));
  }
  // Explicitly enforce 0600 regardless of process umask.
  if (::fchmod(fd, 0600) != 0) {
    const int err = errno;
    ::close(fd);
    std::filesystem::remove(tmp, ec);
    return std::unexpected(
        std::format("cannot set mode 0600 on '{}': {}", tmp.string(), std::strerror(err)));
  }
  std::string payload(secret);
  payload.push_back('\n');
  std::size_t off = 0;
  while (off < payload.size()) {
    const ssize_t n = ::write(fd, payload.data() + off, payload.size() - off);
    if (n < 0) {
      if (errno == EINTR) continue;
      const int err = errno;
      ::close(fd);
      std::filesystem::remove(tmp, ec);
      return std::unexpected(
          std::format("write failed on '{}': {}", tmp.string(), std::strerror(err)));
    }
    off += static_cast<std::size_t>(n);
  }
  if (::fsync(fd) != 0) {
    const int err = errno;
    ::close(fd);
    std::filesystem::remove(tmp, ec);
    return std::unexpected(
        std::format("fsync failed on '{}': {}", tmp.string(), std::strerror(err)));
  }
  ::close(fd);
  if (::rename(tmp.c_str(), path.c_str()) != 0) {
    const int err = errno;
    std::filesystem::remove(tmp, ec);
    return std::unexpected(
        std::format("rename failed for '{}': {}", path.string(), std::strerror(err)));
  }
  return {};
}

bool HasInvalidControlChars(std::string_view s) {
  for (char ch : s) {
    const auto c = static_cast<unsigned char>(ch);
    if (c < 0x20 || c == 0x7F) return true;
  }
  return false;
}

int AuthHf(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  std::string_view action = "status";
  std::size_t start_idx = 0;
  if (!args.empty() && !args[0].starts_with('-')) {
    action = args[0];
    start_idx = 1;
  }
  if (action != "set" && action != "status" && action != "clear") {
    if (action == "--help" || action == "-h") {
      return WriteText(out, kAuthUsage) ? kExitOk : kExitFailure;
    }
    WriteText(err, std::format("llmp auth hf: unknown action '{}'\n{}", action, kAuthUsage));
    return kExitUsage;
  }

  bool from_stdin = false;
  bool as_json = false;
  std::optional<std::filesystem::path> file_override;
  std::optional<std::filesystem::path> config_file;

  for (std::size_t i = start_idx; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "--help" || arg == "-h") {
      return WriteText(out, kAuthUsage) ? kExitOk : kExitFailure;
    }
    if (arg == "--stdin") {
      from_stdin = true;
    } else if (arg == "--json") {
      as_json = true;
    } else if (arg == "--file") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp auth hf: --file requires a path\n");
        return kExitUsage;
      }
      file_override = std::filesystem::path(args[++i]);
    } else if (arg == "--config") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp auth hf: --config requires a file\n");
        return kExitUsage;
      }
      config_file = std::filesystem::path(args[++i]);
    } else if (arg.starts_with('-')) {
      WriteText(err, std::format("llmp auth hf: unknown option '{}'\n{}", arg, kAuthUsage));
      return kExitUsage;
    } else {
      // Security: NEVER accept token values on argv (and never echo the argument!).
      if (action == "set") {
        WriteText(err,
                  "llmp auth hf set: refusing token on command line; pass via --stdin or "
                  "interactive echo-off prompt\n");
        return kExitUsage;
      }
      WriteText(err, std::format("llmp auth hf: unexpected positional argument\n{}", kAuthUsage));
      return kExitUsage;
    }
  }

  std::filesystem::path token_path;
  if (file_override) {
    token_path = *file_override;
  } else if (auto cfg = TryLoadConfig(config_file); cfg && cfg->hub.token_file) {
    token_path = *cfg->hub.token_file;
  } else {
    token_path = DefaultConfigSubpath("hf_token");
  }

  if (action == "set") {
    auto secret = platform::ReadSecretLine("Hugging Face token: ", from_stdin);
    if (!secret) {
      WriteText(err, std::format("llmp auth hf set: {}\n", secret.error()));
      return kExitFailure;
    }
    if (secret->empty()) {
      WriteText(err, "llmp auth hf set: token must not be empty\n");
      return kExitFailure;
    }
    if (HasInvalidControlChars(*secret)) {
      WriteText(err, "llmp auth hf set: token contains invalid control characters\n");
      return kExitFailure;
    }
    if (auto written = WriteSecretFileAtomic(token_path, *secret); !written) {
      WriteText(err, std::format("llmp auth hf set: {}\n", written.error()));
      return kExitFailure;
    }
    // Zero sensitive buffer before return (best-effort).
    std::fill(secret->begin(), secret->end(), '\0');
    if (as_json) {
      std::string j = "{\"configured\":true,\"mode\":\"0600\",\"path\":";
      base::json::AppendQuoted(token_path.string(), j);
      j.append("}\n");
      return WriteText(out, j) ? kExitOk : kExitFailure;
    }
    return WriteText(out, std::format("saved Hugging Face token to {} (mode 0600)\n",
                                      token_path.string()))
               ? kExitOk
               : kExitFailure;
  }

  if (action == "clear") {
    std::error_code ec;
    const bool existed = std::filesystem::remove(token_path, ec);
    if (ec) {
      WriteText(err, std::format("llmp auth hf clear: cannot remove '{}': {}\n",
                                 token_path.string(), ec.message()));
      return kExitFailure;
    }
    if (as_json) {
      std::string j = std::format("{{\"removed\":{},\"path\":", existed ? "true" : "false");
      base::json::AppendQuoted(token_path.string(), j);
      j.append("}\n");
      return WriteText(out, j) ? kExitOk : kExitFailure;
    }
    return WriteText(out, existed ? std::format("removed {}\n", token_path.string())
                                  : std::format("no token file at {}\n", token_path.string()))
               ? kExitOk
               : kExitFailure;
  }

  // status (never reads or prints the secret itself!)
  struct stat st{};
  const bool file_exists = (::stat(token_path.c_str(), &st) == 0 && S_ISREG(st.st_mode));
  const bool env_set = [] {
    const char* env = std::getenv("HF_TOKEN");
    return env != nullptr && env[0] != '\0';
  }();
  const std::string mode_str = file_exists ? platform::OctalMode(st.st_mode) : "";
  const bool mode_ok = !file_exists || ((st.st_mode & 0077) == 0);
  const std::string_view source = file_exists ? "file" : (env_set ? "env" : "none");

  if (as_json) {
    std::string j = std::format("{{\"configured\":{},\"source\":",
                                (file_exists || env_set) ? "true" : "false");
    base::json::AppendQuoted(source, j);
    j.append(",\"path\":");
    base::json::AppendQuoted(token_path.string(), j);
    j.append(std::format(",\"file_exists\":{},\"env_set\":{},\"mode\":",
                         file_exists ? "true" : "false", env_set ? "true" : "false"));
    base::json::AppendQuoted(mode_str, j);
    j.append(std::format(",\"mode_secure\":{}}}\n", mode_ok ? "true" : "false"));
    return WriteText(out, j) ? kExitOk : kExitFailure;
  }
  std::string msg;
  if (file_exists) {
    msg += std::format("Hugging Face token: configured (file: {}, mode {}{})\n",
                       token_path.string(), mode_str,
                       mode_ok ? "" : ", WARNING: looser than 0600");
  } else if (env_set) {
    msg += "Hugging Face token: configured (HF_TOKEN environment variable)\n";
  } else {
    msg += std::format("Hugging Face token: not configured (expected file: {})\n",
                       token_path.string());
  }
  return WriteText(out, msg) ? kExitOk : kExitFailure;
}

int AuthKey(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  if (args.empty() || args[0] == "--help" || args[0] == "-h") {
    return WriteText(args.empty() ? err : out, kAuthUsage) ? (args.empty() ? kExitUsage : kExitOk)
                                                           : kExitFailure;
  }
  const std::string_view action = args[0];
  if (action != "create" && action != "revoke" && action != "list") {
    WriteText(err, std::format("llmp auth key: unknown action '{}'\n{}", action, kAuthUsage));
    return kExitUsage;
  }

  std::string_view role_str = "inference";
  std::string_view label;
  std::optional<std::string_view> target_id;
  std::optional<std::filesystem::path> file_override;
  std::optional<std::filesystem::path> config_file;
  bool as_json = false;

  for (std::size_t i = 1; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "--help" || arg == "-h") {
      return WriteText(out, kAuthUsage) ? kExitOk : kExitFailure;
    }
    if (arg == "--role") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp auth key: --role requires inference or admin\n");
        return kExitUsage;
      }
      role_str = args[++i];
    } else if (arg == "--label") {
      if (i + 1 >= args.size()) {
        WriteText(err, "llmp auth key: --label requires a value\n");
        return kExitUsage;
      }
      label = args[++i];
    } else if (arg == "--file") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp auth key: --file requires a path\n");
        return kExitUsage;
      }
      file_override = std::filesystem::path(args[++i]);
    } else if (arg == "--config") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp auth key: --config requires a file\n");
        return kExitUsage;
      }
      config_file = std::filesystem::path(args[++i]);
    } else if (arg == "--json") {
      as_json = true;
    } else if (arg.starts_with('-')) {
      WriteText(err, std::format("llmp auth key: unknown option '{}'\n{}", arg, kAuthUsage));
      return kExitUsage;
    } else if (action == "revoke" && !target_id) {
      target_id = arg;
    } else {
      WriteText(err, std::format("llmp auth key: unexpected argument '{}'\n{}", arg, kAuthUsage));
      return kExitUsage;
    }
  }

  std::filesystem::path key_path;
  if (file_override) {
    key_path = *file_override;
  } else if (auto cfg = TryLoadConfig(config_file); cfg && cfg->client.api_key_file) {
    key_path = *cfg->client.api_key_file;
  } else {
    key_path = DefaultConfigSubpath("api_keys");
  }

  if (action == "create") {
    const auto role = config::KeyRoleOf(role_str);
    if (!role) {
      WriteText(err,
                std::format("llmp auth key create: invalid role '{}' (use inference or admin)\n",
                            role_str));
      return kExitUsage;
    }
    auto created = config::CreateApiKey(key_path, *role, label);
    if (!created) {
      WriteText(err, std::format("llmp auth key create: {}\n", created.error()));
      return kExitFailure;
    }
    if (as_json) {
      std::string j = "{\"id\":";
      base::json::AppendQuoted(created->id, j);
      j.append(",\"role\":");
      base::json::AppendQuoted(config::ToString(created->role), j);
      j.append(",\"label\":");
      base::json::AppendQuoted(created->label, j);
      j.append(",\"prefix\":");
      base::json::AppendQuoted(created->prefix, j);
      j.append(",\"secret\":");
      base::json::AppendQuoted(created->secret, j);
      j.append(",\"path\":");
      base::json::AppendQuoted(key_path.string(), j);
      j.append("}\n");
      const bool ok = WriteText(out, j);
      std::fill(created->secret.begin(), created->secret.end(), '\0');
      return ok ? kExitOk : kExitFailure;
    }
    const std::string text = std::format(
        "id:     {}\nrole:   {}\nlabel:  {}\nprefix: {}\nsecret: {}\n\nSave this secret now; it "
        "will not be shown again.\n",
        created->id, config::ToString(created->role), created->label, created->prefix,
        created->secret);
    const bool ok = WriteText(out, text);
    std::fill(created->secret.begin(), created->secret.end(), '\0');
    return ok ? kExitOk : kExitFailure;
  }

  if (action == "revoke") {
    if (!target_id || target_id->empty()) {
      WriteText(err, "llmp auth key revoke: missing <id-or-prefix>\n");
      return kExitUsage;
    }
    if (auto revoked = config::RevokeApiKey(key_path, *target_id); !revoked) {
      WriteText(err, std::format("llmp auth key revoke: {}\n", revoked.error()));
      return kExitFailure;
    }
    return WriteText(out, std::format("revoked key '{}'\n", *target_id)) ? kExitOk : kExitFailure;
  }

  // list (NEVER prints full secrets!)
  auto keys = config::ListApiKeys(key_path);
  if (!keys) {
    // Missing key file means zero keys configured.
    std::error_code ec;
    if (!std::filesystem::exists(key_path, ec)) {
      if (as_json) {
        std::string j = "{\"path\":";
        base::json::AppendQuoted(key_path.string(), j);
        j.append(",\"keys\":[]}\n");
        return WriteText(out, j) ? kExitOk : kExitFailure;
      }
      return WriteText(out, std::format("no API keys configured ({})\n", key_path.string()))
                 ? kExitOk
                 : kExitFailure;
    }
    WriteText(err, std::format("llmp auth key list: {}\n", keys.error()));
    return kExitFailure;
  }

  if (as_json) {
    std::string j = "{\"path\":";
    base::json::AppendQuoted(key_path.string(), j);
    j.append(",\"keys\":[");
    for (std::size_t i = 0; i < keys->size(); ++i) {
      if (i > 0) j.push_back(',');
      const auto& k = (*keys)[i];
      j.append("{\"id\":");
      base::json::AppendQuoted(k.id, j);
      j.append(",\"role\":");
      base::json::AppendQuoted(config::ToString(k.role), j);
      j.append(",\"label\":");
      base::json::AppendQuoted(k.label, j);
      j.append(",\"prefix\":");
      base::json::AppendQuoted(k.prefix, j);
      j.push_back('}');
    }
    j.append("]}\n");
    return WriteText(out, j) ? kExitOk : kExitFailure;
  }
  if (keys->empty()) {
    return WriteText(out, std::format("no API keys configured ({})\n", key_path.string()))
               ? kExitOk
               : kExitFailure;
  }
  std::string table = std::format("{:<20} {:<10} {:<24} {}\n", "ID", "ROLE", "PREFIX", "LABEL");
  table += std::string(70, '-') + "\n";
  for (const auto& k : *keys) {
    table += std::format("{:<20} {:<10} {:<24} {}\n", k.id, config::ToString(k.role), k.prefix,
                         k.label);
  }
  return WriteText(out, table) ? kExitOk : kExitFailure;
}

}  // namespace

int Auth(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  if (args.empty() || args[0] == "--help" || args[0] == "-h") {
    WriteText(args.empty() ? err : out, kAuthUsage);
    return args.empty() ? kExitUsage : kExitOk;
  }
  if (args[0] == "hf") {
    return AuthHf(args.subspan(1), out, err);
  }
  if (args[0] == "key") {
    return AuthKey(args.subspan(1), out, err);
  }
  WriteText(err, std::format("llmp auth: unknown subcommand '{}'\n{}", args[0], kAuthUsage));
  return kExitUsage;
}

}  // namespace llmp::cli
