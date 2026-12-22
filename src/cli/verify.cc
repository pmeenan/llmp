// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "cli/verify.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <filesystem>
#include <format>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "artifact/verify.h"
#include "cli/cli.h"
#include "platform/confine.h"
#include "platform/files.h"

namespace llmp::cli {
namespace {

constexpr std::string_view kVerifyUsage =
    "Usage: llmp verify [--confine] [--allow-hardlinks] [--external-table-root DIR]... "
    "[--expected-id ID] [--expected-content DIGEST] ARTIFACT_OR_STORE\n";

bool WriteAll(std::FILE* stream, std::string_view text) {
  return std::fwrite(text.data(), 1, text.size(), stream) == text.size() &&
         std::fflush(stream) == 0;
}

int UsageError(std::FILE* err, std::string_view message) {
  WriteAll(err, std::format("llmp verify: {}\n{}", message, kVerifyUsage));
  return kExitUsage;
}

}  // namespace

int Verify(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  bool confine = false;
  artifact::VerifyOptions options;
  std::filesystem::path target;

  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "--confine") {
      confine = true;
    } else if (arg == "--allow-hardlinks") {
      options.reject_hardlinks = false;
    } else if (arg == "--external-table-root") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        return UsageError(err, "--external-table-root requires a directory");
      }
      options.external_table_roots.emplace_back(args[++i]);
    } else if (arg == "--expected-id") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        return UsageError(err, "--expected-id requires a value");
      }
      options.open.expected_id = std::string(args[++i]);
    } else if (arg == "--expected-content") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        return UsageError(err, "--expected-content requires a value");
      }
      options.open.expected_content = std::string(args[++i]);
    } else if (arg == "--help" || arg == "-h") {
      return WriteAll(out, kVerifyUsage) ? kExitOk : kExitFailure;
    } else if (arg.starts_with('-')) {
      return UsageError(err, std::format("unknown option '{}'", arg));
    } else if (target.empty()) {
      target = std::filesystem::path(arg);
    } else {
      return UsageError(err, std::format("unexpected argument '{}'", arg));
    }
  }

  if (target.empty()) {
    return UsageError(err, "missing artifact or store directory");
  }

  std::error_code ec;
  if (!std::filesystem::is_directory(target, ec) || ec) {
    WriteAll(err, std::format("llmp verify: '{}' is not a directory\n", target.string()));
    return kExitFailure;
  }

  if (confine) {
    const std::filesystem::path resolved = std::filesystem::canonical(target, ec);
    if (ec) {
      WriteAll(err, std::format("llmp verify: cannot resolve '{}': {}\n", target.string(),
                                ec.message()));
      return kExitFailure;
    }
    std::filesystem::path normalized = target;
    while (normalized.has_relative_path() && !normalized.has_filename()) {
      normalized = normalized.parent_path();
    }
    if (!options.open.expected_id && normalized.has_filename() &&
        normalized.filename() != resolved.filename()) {
      options.open.expected_id = normalized.filename().string();
    }
    std::vector<std::filesystem::path> read_trees;
    read_trees.push_back(resolved);
    for (auto& ext_root : options.external_table_roots) {
      ec.clear();
      const auto ext_resolved = std::filesystem::canonical(ext_root, ec);
      if (ec) {
        WriteAll(err, std::format("llmp verify: cannot resolve external table root '{}': {}\n",
                                  ext_root.string(), ec.message()));
        return kExitFailure;
      }
      ext_root = ext_resolved;
      read_trees.push_back(ext_resolved);
    }
    if (auto ok = platform::ConfineSelf({.read = read_trees, .write = {}, .allow_fd_reopen = true});
        !ok) {
      WriteAll(err, std::format("llmp verify: confinement failed: {}\n", ok.error()));
      return kExitFailure;
    }
    target = resolved;
  }

  // Single artifact directory if it carries any artifact layout marker
  // (manifest.json, content.sha256, index.json, spec.json, data/, meta/) or
  // explicit single-artifact expectations; this prevents a broken artifact
  // missing manifest.json from silently passing as an empty store.
  const auto has_entry = [](const std::filesystem::path& p) {
    std::error_code entry_ec;
    const auto st = std::filesystem::symlink_status(p, entry_ec);
    return !entry_ec && std::filesystem::exists(st);
  };
  const bool single_artifact =
      options.open.expected_id.has_value() || options.open.expected_content.has_value() ||
      has_entry(target / "manifest.json") || has_entry(target / "content.sha256") ||
      has_entry(target / "index.json") || has_entry(target / "spec.json") ||
      has_entry(target / "data") || has_entry(target / "meta");
  const auto format_ext = [](const artifact::VerifyReport& r) {
    if (r.external_tables_checked == 0 && r.external_tables_unverified == 0) return std::string{};
    return std::format(" external_tables={} unverified={}", r.external_tables_checked,
                       r.external_tables_unverified);
  };
  if (single_artifact) {
    auto report = artifact::VerifyArtifactDeep(target, options);
    if (!report) {
      WriteAll(err,
               std::format("llmp verify: {}: {}\n", target.string(), report.error().ToString()));
      return kExitFailure;
    }
    if (!WriteAll(out, std::format("ok {} shards={} chunks={} metadata={} bytes={}{}\n", report->id,
                                   report->shards_checked, report->chunks_checked,
                                   report->metadata_checked, report->bytes_checked,
                                   format_ext(*report)))) {
      WriteAll(err, "llmp verify: cannot write to standard output\n");
      return kExitFailure;
    }
    return kExitOk;
  }

  // When verifying an artifact store, include the store root as an external
  // table search root (content-addressed `<store>/shared-tables/...`).
  if (std::ranges::find(options.external_table_roots, target) ==
      options.external_table_roots.end()) {
    options.external_table_roots.push_back(target);
  }

  // Otherwise treat target as an artifact store and verify every non-hidden
  // subdirectory or symlinked entry (never silently skipping malformed ones).
  auto names = platform::ListDirectory(target);
  if (!names) {
    WriteAll(err, std::format("llmp verify: cannot list '{}': {}\n", target.string(),
                              names.error().message()));
    return kExitFailure;
  }

  std::vector<std::filesystem::path> artifacts;
  for (const std::string& name : *names) {
    if (name.starts_with('.') || name == "shared-tables") continue;
    const std::filesystem::path candidate = target / name;
    ec.clear();
    const auto link_st = std::filesystem::symlink_status(candidate, ec);
    if (ec) {
      artifacts.push_back(candidate);
      continue;
    }
    if (std::filesystem::is_symlink(link_st)) {
      artifacts.push_back(candidate);
      continue;
    }
    if (std::filesystem::is_directory(link_st)) {
      artifacts.push_back(candidate);
    }
  }

  std::size_t passed = 0;
  std::size_t failed = 0;
  for (const std::filesystem::path& dir : artifacts) {
    auto report = artifact::VerifyArtifactDeep(dir, options);
    if (!report) {
      ++failed;
      WriteAll(err,
               std::format("fail {}: {}\n", dir.filename().string(), report.error().ToString()));
    } else {
      ++passed;
      if (!WriteAll(out, std::format("ok {} shards={} chunks={} metadata={} bytes={}{}\n",
                                     report->id, report->shards_checked, report->chunks_checked,
                                     report->metadata_checked, report->bytes_checked,
                                     format_ext(*report)))) {
        WriteAll(err, "llmp verify: cannot write to standard output\n");
        return kExitFailure;
      }
    }
  }

  if (!WriteAll(out, std::format("verified {} artifacts ({} ok, {} failed)\n", artifacts.size(),
                                 passed, failed))) {
    WriteAll(err, "llmp verify: cannot write to standard output\n");
    return kExitFailure;
  }
  return failed == 0 ? kExitOk : kExitFailure;
}

}  // namespace llmp::cli
