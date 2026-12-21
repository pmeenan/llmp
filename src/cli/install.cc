// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "cli/install.h"

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "base/json.h"
#include "cli/catalog.h"
#include "cli/cli.h"
#include "cli/import.h"
#include "cli/management.h"
#include "config/node_config.h"
#include "install/archive_writer.h"
#include "install/hf_cache.h"
#include "install/hf_client.h"
#include "install/token.h"
#include "platform/diagnostics_probe.h"

namespace llmp::cli {
namespace {

bool WriteText(std::FILE* stream, std::string_view text) {
  return std::fwrite(text.data(), 1, text.size(), stream) == text.size() &&
         std::fflush(stream) == 0;
}

constexpr std::string_view kInstallUsage =
    "Usage: llmp install <short-name|org/repo[@rev]|local-path> [--store DIRECTORY]\n"
    "                    [--archive DIRECTORY] [--quant PATTERN] [--init-root]\n"
    "                    [--archive-only] [--no-cache] [--hf-cache DIRECTORY]\n"
    "                    [--background] [--management-url URL] [--yes]\n"
    "                    [--config FILE] [--endpoint URL]\n";

std::string FormatSizeShort(std::uint64_t bytes) {
  constexpr double kGib = 1024.0 * 1024.0 * 1024.0;
  constexpr double kMib = 1024.0 * 1024.0;
  if (bytes >= (std::uint64_t{1} << 30U)) {
    return std::format("{:.2f} GiB", static_cast<double>(bytes) / kGib);
  }
  if (bytes >= (std::uint64_t{1} << 20U)) {
    return std::format("{:.1f} MiB", static_cast<double>(bytes) / kMib);
  }
  return std::format("{} B", bytes);
}

std::string FormatEta(double seconds) {
  if (seconds < 0 || seconds > 86400.0 * 7.0) return "?";
  const auto total = static_cast<std::uint64_t>(seconds);
  if (total >= 3600) {
    return std::format("{}h{:02}m", total / 3600, (total % 3600) / 60);
  }
  if (total >= 60) {
    return std::format("{}m{:02}s", total / 60, total % 60);
  }
  return std::format("{}s", total);
}

std::optional<std::string> PromptVariantSelection(const install::HfRevisionInfo& rev,
                                                  std::FILE* out, std::FILE* err) {
  const auto variants = install::ListArchiveVariants(rev);
  if (variants.size() <= 1) {
    return std::nullopt;
  }
  WriteText(out, std::format("Available variants for {}@{}:\n", rev.repo,
                             rev.commit.substr(0, std::min<std::size_t>(8, rev.commit.size()))));
  for (std::size_t i = 0; i < variants.size(); ++i) {
    WriteText(out, std::format("  [{}] {:<32} {:<10} {}\n", i + 1, variants[i].id,
                               variants[i].role, FormatSizeShort(variants[i].bytes)));
  }
  WriteText(out, "Select variant number (Enter for all): ");
  char line[128]{};
  if (std::fgets(line, sizeof(line), stdin) == nullptr) {
    return std::nullopt;
  }
  std::string_view choice(line);
  while (!choice.empty() && (choice.back() == '\n' || choice.back() == '\r' || choice.back() == ' ')) {
    choice.remove_suffix(1);
  }
  while (!choice.empty() && choice.front() == ' ') {
    choice.remove_prefix(1);
  }
  if (choice.empty()) {
    return std::nullopt;
  }
  std::size_t idx = 0;
  for (char c : choice) {
    if (c < '0' || c > '9') {
      WriteText(err, std::format("llmp install: invalid selection '{}'; downloading all\n", choice));
      return std::nullopt;
    }
    idx = idx * 10 + static_cast<std::size_t>(c - '0');
  }
  if (idx == 0 || idx > variants.size()) {
    WriteText(err, std::format("llmp install: selection {} out of range; downloading all\n", idx));
    return std::nullopt;
  }
  return "*" + variants[idx - 1].id + "*";
}

class TempStagingDir {
 public:
  explicit TempStagingDir(const std::filesystem::path& base) {
    std::error_code ec;
    std::filesystem::create_directories(base, ec);
    std::string pattern = (base / "llmp-cache-stage-XXXXXX").string();
    if (::mkdtemp(pattern.data()) != nullptr) {
      path_ = pattern;
    }
  }
  TempStagingDir(const TempStagingDir&) = delete;
  TempStagingDir& operator=(const TempStagingDir&) = delete;
  ~TempStagingDir() {
    if (!path_.empty()) {
      std::error_code ec;
      std::filesystem::remove_all(path_, ec);
    }
  }
  const std::filesystem::path& path() const { return path_; }

 private:
  std::filesystem::path path_;
};

int SubmitBackgroundInstall(const std::string& repo_spec,
                            const std::optional<std::string>& quant_filter,
                            const std::optional<std::filesystem::path>& archive_override,
                            const std::optional<std::filesystem::path>& config_file,
                            const std::optional<std::string>& endpoint_override,
                            std::string_view management_url, std::FILE* out, std::FILE* err) {
  std::string body = "{\"repo\":";
  base::json::AppendQuoted(repo_spec, body);
  if (quant_filter && !quant_filter->empty()) {
    body.append(",\"quant\":");
    base::json::AppendQuoted(*quant_filter, body);
  }
  if (archive_override && !archive_override->empty()) {
    body.append(",\"archive\":");
    base::json::AppendQuoted(archive_override->string(), body);
  }
  if (config_file && !config_file->empty()) {
    body.append(",\"config\":");
    base::json::AppendQuoted(config_file->string(), body);
  }
  if (endpoint_override && !endpoint_override->empty()) {
    body.append(",\"endpoint\":");
    base::json::AppendQuoted(*endpoint_override, body);
  }
  body.push_back('}');

  auto res = PostManagementJson(management_url, "/llmp/v1/models/install", body);
  if (!res) {
    WriteText(err, std::format("llmp install --background: {}\n", res.error()));
    return kExitFailure;
  }
  if (res->status < 200 || res->status >= 300) {
    WriteText(err, std::format("llmp install --background: HTTP {}: {}\n", res->status, res->body));
    return kExitFailure;
  }
  std::string job_id;
  if (auto doc = base::json::Parse(res->body); doc && doc->root().is_object()) {
    if (const auto id = doc->root().find("id"); id && id->is_string()) {
      job_id = std::string(id->string());
    } else if (const auto jid = doc->root().find("job_id"); jid && jid->is_string()) {
      job_id = std::string(jid->string());
    }
  }
  if (!job_id.empty()) {
    return WriteText(out, std::format("submitted install job {}\nTrack with: llmp jobs {}\n",
                                      job_id, job_id))
               ? kExitOk
               : kExitFailure;
  }
  return WriteText(out, res->body) ? kExitOk : kExitFailure;
}

}  // namespace

int Install(std::span<const std::string_view> args, std::FILE* out, std::FILE* err,
            bool archive_only_default) {
  std::optional<std::string_view> raw_spec;
  std::optional<std::filesystem::path> store_override;
  std::optional<std::filesystem::path> archive_override;
  std::optional<std::filesystem::path> config_file;
  std::optional<std::filesystem::path> hf_cache_override;
  std::optional<std::string> quant_filter;
  std::optional<std::string> endpoint_override;
  std::string management_url = "http://127.0.0.1:8115";
  if (const char* env = std::getenv("LLMP_MANAGEMENT_URL"); env != nullptr && env[0] != '\0') {
    management_url = env;
  }
  bool init_root = false;
  bool archive_only = archive_only_default;
  bool no_cache = false;
  bool background = false;
  bool assume_yes = false;

  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "--help" || arg == "-h") {
      return WriteText(out, kInstallUsage) ? kExitOk : kExitFailure;
    }
    if (arg == "--store") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp install: --store requires a directory\n");
        return kExitUsage;
      }
      store_override = std::filesystem::path(args[++i]);
    } else if (arg == "--archive") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp install: --archive requires a directory\n");
        return kExitUsage;
      }
      archive_override = std::filesystem::path(args[++i]);
    } else if (arg == "--quant") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp install: --quant requires a pattern\n");
        return kExitUsage;
      }
      quant_filter = std::string(args[++i]);
    } else if (arg == "--config") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp install: --config requires a file\n");
        return kExitUsage;
      }
      config_file = std::filesystem::path(args[++i]);
    } else if (arg == "--endpoint") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp install: --endpoint requires a URL\n");
        return kExitUsage;
      }
      endpoint_override = std::string(args[++i]);
    } else if (arg == "--hf-cache") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp install: --hf-cache requires a directory\n");
        return kExitUsage;
      }
      hf_cache_override = std::filesystem::path(args[++i]);
    } else if (arg == "--management-url") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp install: --management-url requires a URL\n");
        return kExitUsage;
      }
      management_url = std::string(args[++i]);
    } else if (arg == "--init-root") {
      init_root = true;
    } else if (arg == "--archive-only") {
      archive_only = true;
    } else if (arg == "--no-cache") {
      no_cache = true;
    } else if (arg == "--background") {
      background = true;
    } else if (arg == "--yes" || arg == "-y") {
      assume_yes = true;
    } else if (arg.starts_with('-')) {
      WriteText(err, std::format("llmp install: unknown option '{}'\n{}", arg, kInstallUsage));
      return kExitUsage;
    } else if (!raw_spec) {
      raw_spec = arg;
    } else {
      WriteText(err, std::format("llmp install: unexpected argument '{}'\n{}", arg, kInstallUsage));
      return kExitUsage;
    }
  }

  if (!raw_spec) {
    WriteText(err,
              std::format("llmp install: missing <short-name|org/repo[@rev]|local-path>\n{}",
                          kInstallUsage));
    return kExitUsage;
  }

  // Load node config (optional unless --config passed).
  config::LoadOptions load_opts;
  if (config_file) {
    load_opts.main_file = *config_file;
    load_opts.main_file_optional = false;
  } else {
    load_opts.main_file_optional = true;
  }
  auto cfg = config::LoadNodeConfig(load_opts);
  if (!cfg) {
    for (const auto& d : cfg.error()) {
      WriteText(err, std::format("llmp install: config: {}\n", config::FormatDiagnostic(d)));
    }
    return kExitFailure;
  }
  const std::filesystem::path archive_root = archive_override.value_or(cfg->storage.checkpoints);
  const std::filesystem::path store_dir = store_override.value_or(cfg->storage.installed);

  // 1. Direct local path import (directory or .gguf file) without downloading.
  std::error_code ec;
  const std::filesystem::path local_path(*raw_spec);
  if (std::filesystem::exists(local_path, ec) && !ec) {
    if (archive_only) {
      WriteText(err, "llmp install: --archive-only cannot be used with a local path\n");
      return kExitUsage;
    }
    const std::string src_str = local_path.string();
    const std::string store_str = store_dir.string();
    std::vector<std::string_view> import_args = {src_str, "--store", store_str};
    std::string artifact_id;
    return Import(import_args, out, err, &artifact_id);
  }

  // 2. Curated catalog short-name resolution.
  std::string effective_repo_spec(*raw_spec);
  if (const auto entry = ResolveCatalogShortName(*raw_spec)) {
    effective_repo_spec = std::format("{}@{}", entry->repo, entry->revision);
    if (!quant_filter && !entry->quant_filter.empty()) {
      quant_filter = std::string(entry->quant_filter);
    }
    if (!entry->drafter.empty()) {
      WriteText(out, std::format("resolved '{}' -> {} (tip: pair with drafter: llmp install {})\n",
                                 entry->short_name, effective_repo_spec, entry->drafter));
    } else {
      WriteText(out, std::format("resolved '{}' -> {}\n", entry->short_name, effective_repo_spec));
    }
  }

  // 3. Background install via management API (`POST /llmp/v1/models/install`).
  if (background) {
    return SubmitBackgroundInstall(effective_repo_spec, quant_filter, archive_override, config_file,
                                   endpoint_override, management_url, out, err);
  }

  auto parsed_spec = install::ParseRepoSpec(effective_repo_spec);
  if (!parsed_spec) {
    WriteText(err, std::format("llmp install: {}\n", parsed_spec.error()));
    return kExitUsage;
  }

  // 4. Local Hugging Face cache reuse (unless --no-cache).
  if (!no_cache) {
    if (auto cached = install::FindHfCacheSnapshot(parsed_spec->repo, parsed_spec->revision,
                                                   hf_cache_override)) {
      const bool archive_ready =
          std::filesystem::is_regular_file(archive_root / "llmp-archive-root.json", ec) || init_root;
      if (archive_only || archive_ready) {
        if (init_root &&
            !std::filesystem::is_regular_file(archive_root / "llmp-archive-root.json", ec)) {
          std::filesystem::create_directories(archive_root, ec);
          if (FILE* mf = std::fopen((archive_root / "llmp-archive-root.json").c_str(), "wb")) {
            WriteText(mf, "{\"format\":\"llmp-archive-root\",\"format_version\":1}\n");
            std::fclose(mf);
          }
        }
        const std::filesystem::path dest =
            archive_root / "hf" / (cached->repo + "@" + cached->commit);
        auto mat = install::MaterializeHfCacheSnapshot(*cached, dest, quant_filter, store_dir);
        if (mat) {
          WriteText(out,
                    std::format("reused local HF cache {}@{} ({} copied, {} reused, {} bytes)\n",
                                cached->repo, cached->commit, mat->files_copied, mat->files_reused,
                                mat->bytes_copied));
          if (archive_only) {
            return kExitOk;
          }
          const std::string src_str = mat->import_source.string();
          const std::string store_str = store_dir.string();
          std::vector<std::string_view> import_args = {src_str, "--store", store_str,
                                                       "--strict-links"};
          std::string artifact_id;
          const int rc = Import(import_args, out, err, &artifact_id);
          if (rc == kExitOk && !artifact_id.empty()) {
            if (auto ev = install::WriteInstallCatalogEvent(archive_root, artifact_id, store_dir);
                !ev) {
              WriteText(err, std::format("llmp install: warning: catalog install event failed: {}\n",
                                         ev.error()));
            }
          }
          return rc;
        }
        WriteText(err, std::format("llmp install: local HF cache unusable ({}); falling back to "
                                   "download\n",
                                   mat.error()));
      } else {
        TempStagingDir stage(store_dir.empty() ? std::filesystem::temp_directory_path()
                                               : store_dir.parent_path());
        if (!stage.path().empty()) {
          auto mat =
              install::MaterializeHfCacheSnapshot(*cached, stage.path(), quant_filter, store_dir);
          if (mat) {
            WriteText(out, std::format("reused local HF cache {}@{} ({} copied, {} bytes)\n",
                                       cached->repo, cached->commit, mat->files_copied,
                                       mat->bytes_copied));
            const std::string src_str = mat->import_source.string();
            const std::string store_str = store_dir.string();
            std::vector<std::string_view> import_args = {src_str, "--store", store_str,
                                                         "--strict-links"};
            std::string artifact_id;
            return Import(import_args, out, err, &artifact_id);
          }
        }
      }
    }
  }

  // 5. Remote Hugging Face Hub fetch (resumable, verified, preflight space check).
  auto tok = install::LoadHfToken(cfg->hub.token_file, std::filesystem::path(".env"));
  if (!tok) {
    WriteText(err, std::format("llmp install: {}\n", tok.error()));
    return kExitFailure;
  }
  if (!tok->warning.empty()) {
    WriteText(err, std::format("llmp install: {}\n", tok->warning));
  }

  install::HfClientOptions client_opts;
  client_opts.endpoint = endpoint_override.value_or(cfg->hub.endpoint);
  client_opts.token = tok->token;

  install::HfClient client(client_opts);
  auto rev = client.FetchRevision(parsed_spec->repo, parsed_spec->revision);
  if (!rev) {
    WriteText(err, std::format("llmp install: {}\n", rev.error()));
    return kExitFailure;
  }

  // Interactive TTY variant picker when --quant is omitted and multiple variants exist.
  const bool interactive =
      !assume_yes && !quant_filter && platform::TerminalSize(STDIN_FILENO).is_tty &&
      platform::TerminalSize(STDOUT_FILENO).is_tty;
  if (interactive) {
    quant_filter = PromptVariantSelection(*rev, out, err);
  }

  const bool show_tty_progress = platform::TerminalSize(STDERR_FILENO).is_tty;
  auto start_time = std::chrono::steady_clock::now();
  auto last_print = start_time;
  std::string current_file;

  install::ArchiveInstallRequest req;
  req.repo = parsed_spec->repo;
  req.revision = parsed_spec->revision;
  req.archive_root = archive_root;
  req.installed_store = store_dir;
  req.quant_filter = quant_filter;
  req.init_root = init_root;
  req.client_options = client_opts;
  req.prefetched_revision = *rev;
  if (show_tty_progress) {
    req.progress = [&](std::string_view file, std::uint64_t done, std::uint64_t total) {
      const auto now = std::chrono::steady_clock::now();
      if (file != current_file) {
        current_file = std::string(file);
        start_time = now;
        last_print = now - std::chrono::seconds(1);
      }
      if (done < total && now - last_print < std::chrono::milliseconds(200)) {
        return;
      }
      last_print = now;
      const double elapsed =
          std::chrono::duration_cast<std::chrono::duration<double>>(now - start_time).count();
      const double rate = elapsed > 0.05 ? static_cast<double>(done) / elapsed : 0.0;
      const double eta = rate > 1.0 && total > done ? static_cast<double>(total - done) / rate : 0.0;
      const double pct = total > 0 ? (100.0 * static_cast<double>(done) / static_cast<double>(total)) : 100.0;
      WriteText(err, std::format("\r{:<40} {:5.1f}%  {}/{}  {}/s  ETA {}{}",
                                 current_file.size() > 40 ? current_file.substr(0, 40) : current_file,
                                 pct, FormatSizeShort(done), FormatSizeShort(total),
                                 FormatSizeShort(static_cast<std::uint64_t>(rate)), FormatEta(eta),
                                 done >= total ? "\n" : ""));
    };
  }

  auto archived = install::InstallToArchive(req);
  if (!archived) {
    WriteText(err, std::format("llmp install: {}\n", archived.error()));
    return kExitFailure;
  }

  WriteText(out, std::format("archived {}@{} ({} downloaded, {} reused, {} bytes)\n",
                             archived->repo, archived->commit, archived->files_downloaded,
                             archived->files_reused, archived->bytes_downloaded));

  if (archive_only) {
    return kExitOk;
  }

  // Invoke native importer with strict no-links confinement policy (D-063, D-114).
  const std::filesystem::path import_target =
      archived->import_source.empty() ? archived->revision_dir : archived->import_source;
  const std::string rev_str = import_target.string();
  const std::string store_str = store_dir.string();
  std::vector<std::string_view> import_args = {rev_str, "--store", store_str, "--strict-links"};

  std::string artifact_id;
  const int import_rc = Import(import_args, out, err, &artifact_id);
  if (import_rc == kExitOk && !artifact_id.empty()) {
    if (auto ev = install::WriteInstallCatalogEvent(archive_root, artifact_id, store_dir); !ev) {
      WriteText(err, std::format("llmp install: warning: catalog install event failed: {}\n",
                                 ev.error()));
    }
  }
  return import_rc;
}

}  // namespace llmp::cli
