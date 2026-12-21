// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "cli/init.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <iostream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "base/report.h"
#include "cli/catalog.h"
#include "cli/cli.h"
#include "cli/config_cmd.h"
#include "cli/install.h"
#include "config/config_edit.h"
#include "config/node_config.h"
#include "config/storage_roles.h"
#include "platform/diagnostics_probe.h"
#include "platform/host_probe.h"
#include "platform/process.h"
#include "providers/device_probe.h"

namespace llmp::cli {
namespace {

constexpr std::uint64_t kBytesPerGib = std::uint64_t{1} << 30U;

constexpr std::string_view kInitHelp =
    "Usage: llmp init [--yes] [--config FILE] [--store DIR] [--model SHORT_NAME]\n"
    "                 [--tailscale] [--no-start] [--skip-model] [--help]\n"
    "\n"
    "First-run onboarding wizard: checks hardware/storage, writes validated\n"
    "llmp.toml, optionally configures Hugging Face auth and Tailscale, installs\n"
    "a starter model sized to your memory budget, and starts llmp.service.\n";

bool WriteText(std::FILE* stream, std::string_view text) {
  return std::fwrite(text.data(), 1, text.size(), stream) == text.size() &&
         std::fflush(stream) == 0;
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

std::filesystem::path DefaultUserConfigPath() {
  if (const char* xdg = std::getenv("XDG_CONFIG_HOME"); xdg != nullptr && xdg[0] != '\0') {
    return std::filesystem::path(xdg) / "llmp" / "llmp.toml";
  }
  if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') {
    return std::filesystem::path(home) / ".config" / "llmp" / "llmp.toml";
  }
  return std::filesystem::path(config::kDefaultConfigFile);
}

std::filesystem::path DefaultUserDataDir() {
  if (const char* xdg = std::getenv("XDG_STATE_HOME"); xdg != nullptr && xdg[0] != '\0') {
    return std::filesystem::path(xdg) / "llmp";
  }
  if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') {
    return std::filesystem::path(home) / ".local" / "state" / "llmp";
  }
  return std::filesystem::path(config::kDefaultDataDir);
}

std::filesystem::path ResolveConfigPath(const std::optional<std::filesystem::path>& flag_path) {
  if (flag_path) return *flag_path;
  if (const char* env = std::getenv("LLMP_CONFIG"); env != nullptr && env[0] != '\0') {
    return std::filesystem::path(env);
  }
  if (::geteuid() == 0) {
    return std::filesystem::path(config::kDefaultConfigFile);
  }
  return DefaultUserConfigPath();
}

std::filesystem::path ResolveHfTokenPath() {
  if (const char* xdg = std::getenv("XDG_CONFIG_HOME"); xdg != nullptr && xdg[0] != '\0') {
    return std::filesystem::path(xdg) / "llmp" / "hf_token";
  }
  if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') {
    return std::filesystem::path(home) / ".config" / "llmp" / "hf_token";
  }
  return std::filesystem::path("/etc/llmp/hf_token");
}

bool PromptYesNo(std::FILE* out, std::string_view question, bool default_yes) {
  WriteText(out, std::format("{} [{}]: ", question, default_yes ? "Y/n" : "y/N"));
  std::string line;
  if (!std::getline(std::cin, line)) return default_yes;
  if (line.empty()) return default_yes;
  const char c = line.front();
  if (c == 'y' || c == 'Y') return true;
  if (c == 'n' || c == 'N') return false;
  return default_yes;
}

std::expected<void, std::string> WriteSecretFile0600(const std::filesystem::path& path,
                                                     std::string_view secret) {
  std::error_code ec;
  const std::filesystem::path parent = path.parent_path();
  if (!parent.empty()) {
    std::filesystem::create_directories(parent, ec);
    if (ec) {
      return std::unexpected(
          std::format("cannot create directory '{}': {}", parent.string(), ec.message()));
    }
  }
  const std::filesystem::path tmp =
      parent / std::format("{}.llmp-tmp.{}", path.filename().string(), ::getpid());
  const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_NOFOLLOW, 0600);
  if (fd < 0) {
    return std::unexpected(
        std::format("cannot open temp token file '{}': {}", tmp.string(), std::strerror(errno)));
  }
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

std::optional<CatalogEntry> PickStarterModel(std::uint32_t budget_gib) {
  const auto entries = CuratedCatalog();
  const std::uint32_t usable =
      budget_gib > 4 ? budget_gib - std::max<std::uint32_t>(2, budget_gib / 8) : budget_gib;
  std::optional<CatalogEntry> best_qualified;
  std::optional<CatalogEntry> best_chat;
  std::optional<CatalogEntry> smallest_chat;

  for (const auto& e : entries) {
    if (e.modality != "chat" && e.modality != "vlm") continue;
    if (!smallest_chat || e.approx_vram_gib < smallest_chat->approx_vram_gib) {
      smallest_chat = e;
    }
    const bool fits = (budget_gib == 0) || (e.approx_vram_gib <= usable);
    if (!fits) continue;
    if (e.status == "qualified") {
      if (!best_qualified || e.approx_vram_gib > best_qualified->approx_vram_gib) {
        best_qualified = e;
      }
    }
    if (!best_chat || e.approx_vram_gib > best_chat->approx_vram_gib) {
      best_chat = e;
    }
  }
  if (best_qualified) return best_qualified;
  if (best_chat) return best_chat;
  return smallest_chat;
}

std::filesystem::path FindSystemctl() {
  for (const char* candidate : {"/usr/bin/systemctl", "/bin/systemctl"}) {
    std::error_code ec;
    if (std::filesystem::exists(candidate, ec)) {
      return candidate;
    }
  }
  return {};
}

}  // namespace

int RunInit(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  bool assume_yes = false;
  bool enable_tailscale = false;
  bool no_start = false;
  bool skip_model = false;
  std::optional<std::filesystem::path> config_override;
  std::optional<std::filesystem::path> store_override;
  std::optional<std::string_view> model_override;

  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "--help" || arg == "-h") {
      return WriteText(out, kInitHelp) ? kExitOk : kExitFailure;
    }
    if (arg == "--yes" || arg == "-y") {
      assume_yes = true;
    } else if (arg == "--tailscale") {
      enable_tailscale = true;
    } else if (arg == "--no-start") {
      no_start = true;
    } else if (arg == "--skip-model") {
      skip_model = true;
    } else if (arg == "--config") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp init: --config requires a file\n");
        return kExitUsage;
      }
      config_override = std::filesystem::path(args[++i]);
    } else if (arg == "--store") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp init: --store requires a directory\n");
        return kExitUsage;
      }
      store_override = std::filesystem::path(args[++i]);
    } else if (arg == "--model") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp init: --model requires a catalog short name\n");
        return kExitUsage;
      }
      model_override = args[++i];
    } else {
      WriteText(err, std::format("llmp init: unknown option '{}'\n", arg));
      return kExitUsage;
    }
  }

  const bool interactive = !assume_yes && (::isatty(STDIN_FILENO) == 1);
  const std::filesystem::path config_path = ResolveConfigPath(config_override);
  std::error_code ec;
  const bool config_exists = std::filesystem::exists(config_path, ec);
  std::optional<config::NodeConfig> existing_cfg;
  if (config_exists) {
    config::LoadOptions load_opts;
    load_opts.main_file = config_path;
    load_opts.main_file_optional = false;
    if (auto loaded = config::LoadNodeConfig(load_opts)) {
      existing_cfg = std::move(*loaded);
    } else {
      WriteText(err, std::format("llmp init: existing config '{}' is invalid:\n",
                                 config_path.string()));
      for (const auto& d : loaded.error()) {
        WriteText(err, std::format("  {}\n", config::FormatDiagnostic(d)));
      }
      return kExitFailure;
    }
  }

  std::filesystem::path data_dir =
      (::geteuid() == 0 && !config_override) ? std::filesystem::path(config::kDefaultDataDir)
                                              : DefaultUserDataDir();
  if (existing_cfg && !existing_cfg->storage.data_dir.empty()) {
    data_dir = existing_cfg->storage.data_dir;
  }
  std::filesystem::path store_dir = data_dir / "installed";
  if (store_override) {
    store_dir = *store_override;
  } else if (existing_cfg && !existing_cfg->storage.installed.empty()) {
    store_dir = existing_cfg->storage.installed;
  }

  WriteText(out, "=== llmp init ===\n");

  // 1. Pre-flight diagnostics: GPU/memory and storage direct-I/O check.
  WriteText(out, "\n[1/5] Pre-flight hardware & storage diagnostics\n");
  const auto devices = providers::ProbeDeviceTelemetry();
  if (devices.empty()) {
    WriteText(out, "  GPU:    none detected (or telemetry unavailable)\n");
  } else {
    for (const auto& d : devices) {
      const std::string mem =
          d.mem_total_bytes
              ? std::format("{:.1f} GiB {}",
                            static_cast<double>(*d.mem_total_bytes) /
                                static_cast<double>(kBytesPerGib),
                            d.unified_memory ? "unified" : "VRAM")
              : "memory unknown";
      WriteText(out, std::format("  GPU #{}: {} ({})\n", d.device_index,
                                 d.name.empty() ? "device" : d.name, mem));
    }
  }
  const auto total_ram = platform::TotalMemoryBytes();
  const auto avail_ram = platform::AvailableMemoryBytes();
  if (total_ram) {
    WriteText(out, std::format("  RAM:    {:.1f} GiB total",
                               static_cast<double>(*total_ram) /
                                   static_cast<double>(kBytesPerGib)));
    if (avail_ram) {
      WriteText(out, std::format(" ({:.1f} GiB available)",
                                 static_cast<double>(*avail_ram) /
                                     static_cast<double>(kBytesPerGib)));
    }
    WriteText(out, "\n");
  }
  const std::uint32_t budget_gib = DetectBudgetGib();
  if (budget_gib > 0) {
    WriteText(out, std::format("  Budget: ~{} GiB usable for model weights + state\n", budget_gib));
  }

  config::Storage storage_probe;
  if (existing_cfg) {
    storage_probe = existing_cfg->storage;
    if (store_override) storage_probe.installed = *store_override;
  } else {
    storage_probe.data_dir = data_dir;
    storage_probe.installed = store_dir;
    storage_probe.spill = data_dir / "spill";
    storage_probe.state = data_dir / "state";
    storage_probe.checkpoints = data_dir / "checkpoints";
  }
  const std::filesystem::path archive_root = storage_probe.checkpoints;
  base::Report storage_report;
  config::DescribeStorage(storage_probe, ::geteuid(), {}, storage_report);
  WriteText(out, std::format("  Store:  {}\n", store_dir.string()));
  for (const auto& w : storage_report.warnings) {
    WriteText(out, std::format("  warn:   {}\n", base::Printable(w)));
  }
  for (const auto& p : storage_report.problems) {
    WriteText(out, std::format("  issue:  {}\n", base::Printable(p)));
  }

  // 2. Write / update validated llmp.toml.
  WriteText(out, std::format("\n[2/5] Writing validated config ({})\n", config_path.string()));
  if (!config_exists) {
    if (auto rc = config::ResetConfig(config_path, config::kMinimalDefaultConfig); !rc) {
      WriteText(err, std::format("llmp init: failed to create '{}': {}\n", config_path.string(),
                                 rc.error()));
      return kExitFailure;
    }
  }
  if (!config_exists || store_override) {
    if (auto rc = config::SetConfigValue(config_path, "storage.installed",
                                         QuoteTomlString(store_dir.string()));
        !rc) {
      WriteText(err, std::format("llmp init: failed to set storage.installed: {}\n", rc.error()));
      return kExitFailure;
    }
  }
  if (!config_exists && !store_override) {
    if (auto rc = config::SetConfigValue(config_path, "storage.data_dir",
                                         QuoteTomlString(data_dir.string()));
        !rc) {
      WriteText(err, std::format("llmp init: failed to set storage.data_dir: {}\n", rc.error()));
      return kExitFailure;
    }
  }
  WriteText(out, "  Config validated and saved.\n");

  // 3. Optional Hugging Face token & Tailscale setup.
  WriteText(out, "\n[3/5] Optional credentials & remote access\n");
  if (interactive) {
    if (PromptYesNo(out, "  Configure a Hugging Face access token (stored mode 0600)?", false)) {
      auto secret = platform::ReadSecretLine("  HF token (input hidden): ", false);
      if (!secret) {
        WriteText(err, std::format("  warn: could not read HF token: {}\n", secret.error()));
      } else if (!secret->empty()) {
        const bool has_existing_token_file =
            existing_cfg && existing_cfg->hub.token_file && !existing_cfg->hub.token_file->empty();
        const auto hf_path =
            has_existing_token_file ? *existing_cfg->hub.token_file : ResolveHfTokenPath();
        if (auto wr = WriteSecretFile0600(hf_path, *secret); !wr) {
          WriteText(err, std::format("  warn: {}\n", wr.error()));
        } else {
          if (!has_existing_token_file) {
            if (auto rc = config::SetConfigValue(config_path, "hub.token_file",
                                                 QuoteTomlString(hf_path.string()));
                !rc) {
              WriteText(err, std::format("  warn: failed to set hub.token_file: {}\n", rc.error()));
            }
          }
          WriteText(out, std::format("  Saved HF token to {} (mode 0600).\n", hf_path.string()));
        }
      }
    }
  } else {
    WriteText(out, "  Skipping HF token prompt (non-interactive; run `llmp auth hf set` later).\n");
  }

  bool do_tailscale = enable_tailscale;
  if (!do_tailscale && interactive) {
    const auto ts = platform::ProbeTailscale();
    if (ts.daemon_running) {
      do_tailscale = PromptYesNo(out, "  Tailscale detected. Expose llmp on your tailnet?", false);
    }
  }
  if (do_tailscale) {
    const auto ts = platform::ProbeTailscale();
    if (auto rc =
            config::SetConfigValue(config_path, "client.bind", R"(["loopback", "tailscale"])");
        !rc) {
      WriteText(err, std::format("  warn: failed to update client.bind: {}\n", rc.error()));
    } else if (ts.daemon_running) {
      const std::string cfg_str = config_path.string();
      std::array<std::string_view, 4> ts_args = {"tailscale", "enable", "--config", cfg_str};
      const int ts_rc = Config(ts_args, out, err);
      if (ts_rc != kExitOk) {
        WriteText(err, "  warn: Tailscale setup did not complete; run `llmp config tailscale enable` later.\n");
      }
    } else {
      WriteText(out, "  Added \"tailscale\" to client.bind. Start tailscaled and run "
                     "`llmp config tailscale enable` to finish.\n");
    }
  }

  // 4. Recommend & install starter model.
  WriteText(out, "\n[4/5] Starter model\n");
  std::optional<CatalogEntry> chosen;
  if (model_override) {
    chosen = ResolveCatalogShortName(*model_override);
    if (!chosen) {
      WriteText(err, std::format("llmp init: unknown catalog model '{}'\n", *model_override));
      return kExitUsage;
    }
  } else {
    chosen = PickStarterModel(budget_gib);
  }

  if (chosen) {
    WriteText(out, std::format("  Recommended: {} ({}, ~{} GiB, {})\n    {}\n",
                               chosen->short_name, chosen->format, chosen->approx_vram_gib,
                               chosen->status, chosen->summary));
  }
  if (skip_model) {
    WriteText(out, "  Skipping model download (--skip-model).\n");
  } else if (!chosen) {
    WriteText(out, "  No catalog model matched; run `llmp catalog` to choose one.\n");
  } else if (!interactive && !assume_yes && !model_override) {
    WriteText(out, std::format(
                       "  Skipping model download in non-interactive mode without --yes or --model.\n"
                       "  Re-run with `llmp init --yes` or `llmp init --model {}`, or run "
                       "`llmp install {}`.\n",
                       chosen->short_name, chosen->short_name));
  } else {
    const bool install_it =
        !interactive || PromptYesNo(out, std::format("  Install {} now?", chosen->short_name), true);
    if (install_it) {
      const std::string model_arg(chosen->short_name);
      const std::string store_str = store_dir.string();
      const std::string cfg_str = config_path.string();
      std::vector<std::string_view> install_args = {model_arg, "--store", store_str, "--config",
                                                    cfg_str};
      if (!std::filesystem::is_regular_file(archive_root / "llmp-archive-root.json", ec)) {
        install_args.push_back("--init-root");
      }
      if (assume_yes) install_args.push_back("--yes");
      const int irc = Install(install_args, out, err, false);
      if (irc != kExitOk) {
        WriteText(err, "  warn: starter model install failed; retry with `llmp install " +
                           model_arg + "`.\n");
      }
    } else {
      WriteText(out, "  Skipped. Install later with `llmp install " +
                         std::string(chosen->short_name) + "`.\n");
    }
  }

  // 5. Start llmp.service (unless --no-start or inside container).
  WriteText(out, "\n[5/5] Service startup\n");
  if (no_start) {
    WriteText(out, "  Skipping service start (--no-start).\n");
  } else if (platform::IsRunningInContainer()) {
    WriteText(out, "  Container environment detected; skipping systemctl start.\n");
  } else {
    const auto sys_status = platform::ProbeSystemdService("llmp.service", false);
    const auto user_status = platform::ProbeSystemdService("llmp.service", true);
    const std::filesystem::path systemctl = FindSystemctl();
    if (!systemctl.empty() && sys_status.exists && !sys_status.active) {
      const std::vector<std::string> sc_args = {"start", "llmp.service"};
      auto res = platform::RunCapturing(systemctl, sc_args, {}, 65536, [] { return false; });
      if (res && res->exit_code == 0) {
        WriteText(out, "  Started llmp.service.\n");
      } else {
        WriteText(out, "  Could not start llmp.service automatically; run: "
                       "`sudo systemctl start llmp.service`\n");
      }
    } else if (!systemctl.empty() && user_status.exists && !user_status.active) {
      const std::vector<std::string> sc_args = {"--user", "start", "llmp.service"};
      auto res = platform::RunCapturing(systemctl, sc_args, {}, 65536, [] { return false; });
      if (res && res->exit_code == 0) {
        WriteText(out, "  Started user llmp.service.\n");
      } else {
        WriteText(out, "  Could not start user llmp.service; run: "
                       "`systemctl --user start llmp.service`\n");
      }
    } else if (sys_status.active || user_status.active) {
      WriteText(out, "  llmp.service is already active.\n");
    } else {
      WriteText(out, "  llmp.service unit not installed yet; start manually or install the package.\n");
    }
  }

  WriteText(out, "\nNext steps:\n"
                 "  llmp chat     # interactive terminal chat\n"
                 "  llmp top      # live GPU, memory, and throughput monitor\n"
                 "  llmp client   # configure Cursor, OpenCode, Codex, or Claude Code\n"
                 "  llmp doctor   # full host and driver diagnostics\n");
  return kExitOk;
}

}  // namespace llmp::cli
