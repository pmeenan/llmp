// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "cli/install.h"

#include <cstdio>
#include <filesystem>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "cli/cli.h"
#include "cli/import.h"
#include "config/node_config.h"
#include "install/archive_writer.h"
#include "install/hf_client.h"
#include "install/token.h"

namespace llmp::cli {
namespace {

bool WriteText(std::FILE* stream, std::string_view text) {
  return std::fwrite(text.data(), 1, text.size(), stream) == text.size() &&
         std::fflush(stream) == 0;
}

constexpr std::string_view kInstallUsage =
    "Usage: llmp install <org>/<repo>[@<rev>] [--store DIRECTORY] [--archive DIRECTORY]\n"
    "                    [--quant PATTERN] [--init-root] [--archive-only]\n"
    "                    [--config FILE] [--endpoint URL]\n";

}  // namespace

int Install(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  std::optional<std::string_view> repo_spec;
  std::optional<std::filesystem::path> store_override;
  std::optional<std::filesystem::path> archive_override;
  std::optional<std::filesystem::path> config_file;
  std::optional<std::string> quant_filter;
  std::optional<std::string> endpoint_override;
  bool init_root = false;
  bool archive_only = false;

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
    } else if (arg == "--init-root") {
      init_root = true;
    } else if (arg == "--archive-only") {
      archive_only = true;
    } else if (arg.starts_with('-')) {
      WriteText(err, std::format("llmp install: unknown option '{}'\n{}", arg, kInstallUsage));
      return kExitUsage;
    } else if (!repo_spec) {
      repo_spec = arg;
    } else {
      WriteText(err, std::format("llmp install: unexpected argument '{}'\n{}", arg, kInstallUsage));
      return kExitUsage;
    }
  }

  if (!repo_spec) {
    WriteText(err, std::format("llmp install: missing <org>/<repo>[@<rev>]\n{}", kInstallUsage));
    return kExitUsage;
  }

  auto parsed_spec = install::ParseRepoSpec(*repo_spec);
  if (!parsed_spec) {
    WriteText(err, std::format("llmp install: {}\n", parsed_spec.error()));
    return kExitUsage;
  }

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

  const std::filesystem::path archive_root =
      archive_override.value_or(cfg->storage.checkpoints);
  const std::filesystem::path store_dir =
      store_override.value_or(cfg->storage.installed);

  auto tok = install::LoadHfToken(cfg->hub.token_file, std::filesystem::path(".env"));
  if (!tok) {
    WriteText(err, std::format("llmp install: {}\n", tok.error()));
    return kExitFailure;
  }
  if (!tok->warning.empty()) {
    WriteText(err, std::format("llmp install: {}\n", tok->warning));
  }

  install::ArchiveInstallRequest req;
  req.repo = parsed_spec->repo;
  req.revision = parsed_spec->revision;
  req.archive_root = archive_root;
  req.installed_store = store_dir;
  req.quant_filter = quant_filter;
  req.init_root = init_root;
  req.client_options.endpoint = endpoint_override.value_or(cfg->hub.endpoint);
  req.client_options.token = tok->token;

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

  std::FILE* capture = std::tmpfile();
  if (capture == nullptr) {
    return Import(import_args, out, err);
  }
  const int import_rc = Import(import_args, capture, err);
  std::rewind(capture);
  std::string import_out;
  char buf[512];
  while (const std::size_t n = std::fread(buf, 1, sizeof(buf), capture)) {
    import_out.append(buf, n);
  }
  std::fclose(capture);
  WriteText(out, import_out);

  if (import_rc == kExitOk) {
    // Parse "<published|verified> <artifact_id>" and emit catalog install event.
    const std::size_t sp = import_out.find(' ');
    if (sp != std::string::npos) {
      std::size_t end = import_out.find_first_of("\r\n ", sp + 1);
      const std::string_view artifact_id =
          end == std::string::npos ? std::string_view(import_out).substr(sp + 1)
                                   : std::string_view(import_out).substr(sp + 1, end - (sp + 1));
      if (!artifact_id.empty()) {
        if (auto ev = install::WriteInstallCatalogEvent(archive_root, artifact_id, store_dir);
            !ev) {
          WriteText(err, std::format("llmp install: warning: catalog install event failed: {}\n",
                                     ev.error()));
        }
      }
    }
  }
  return import_rc;
}

}  // namespace llmp::cli
