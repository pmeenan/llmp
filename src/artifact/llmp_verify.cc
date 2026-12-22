// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Standalone deep artifact verifier (/usr/libexec/llmp/llmp-verify; D-009,
// D-054, D-056). Optionally confines itself read-only to the target artifact
// directory via platform::ConfineSelf before touching untrusted bytes.

#include <array>
#include <cstdio>
#include <filesystem>
#include <format>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "artifact/verify.h"
#include "platform/confine.h"

namespace {

constexpr int kExitOk = 0;
constexpr int kExitFailure = 1;
constexpr int kExitUsage = 2;

constexpr std::string_view kUsage =
    "Usage: llmp-verify [--confine] [--allow-hardlinks] [--external-table-root DIR]... "
    "[--expected-id ID] [--expected-content DIGEST] ARTIFACT_DIR\n";

void WriteText(std::FILE* stream, std::string_view text) {
  (void)std::fwrite(text.data(), 1, text.size(), stream);
  (void)std::fflush(stream);
}

}  // namespace

int main(int argc, char** argv) {
  bool confine = false;
  llmp::artifact::VerifyOptions options;
  std::filesystem::path target;

  for (int i = 1; i < argc; ++i) {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
    const std::string_view arg(argv[i]);
    if (arg == "--confine") {
      confine = true;
    } else if (arg == "--allow-hardlinks") {
      options.reject_hardlinks = false;
    } else if (arg == "--external-table-root") {
      if (i + 1 >= argc) {
        WriteText(stderr, "llmp-verify: --external-table-root requires an argument\n");
        WriteText(stderr, kUsage);
        return kExitUsage;
      }
      // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
      options.external_table_roots.emplace_back(argv[++i]);
    } else if (arg == "--expected-id") {
      if (i + 1 >= argc) {
        WriteText(stderr, "llmp-verify: --expected-id requires an argument\n");
        WriteText(stderr, kUsage);
        return kExitUsage;
      }
      // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
      options.open.expected_id = std::string(argv[++i]);
    } else if (arg == "--expected-content") {
      if (i + 1 >= argc) {
        WriteText(stderr, "llmp-verify: --expected-content requires an argument\n");
        WriteText(stderr, kUsage);
        return kExitUsage;
      }
      // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
      options.open.expected_content = std::string(argv[++i]);
    } else if (arg == "--help" || arg == "-h") {
      WriteText(stdout, kUsage);
      return kExitOk;
    } else if (arg.starts_with('-')) {
      WriteText(stderr, std::format("llmp-verify: unknown option '{}'\n", arg));
      WriteText(stderr, kUsage);
      return kExitUsage;
    } else if (target.empty()) {
      target = std::filesystem::path(arg);
    } else {
      WriteText(stderr, std::format("llmp-verify: unexpected argument '{}'\n", arg));
      WriteText(stderr, kUsage);
      return kExitUsage;
    }
  }

  if (target.empty()) {
    WriteText(stderr, "llmp-verify: missing artifact directory\n");
    WriteText(stderr, kUsage);
    return kExitUsage;
  }

  if (confine) {
    std::error_code ec;
    const std::filesystem::path resolved = std::filesystem::canonical(target, ec);
    if (ec) {
      WriteText(stderr, std::format("llmp-verify: cannot resolve '{}': {}\n", target.string(),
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
        WriteText(stderr, std::format("llmp-verify: cannot resolve external table root '{}': {}\n",
                                      ext_root.string(), ec.message()));
        return kExitFailure;
      }
      ext_root = ext_resolved;
      read_trees.push_back(ext_resolved);
    }
    if (auto ok =
            llmp::platform::ConfineSelf({.read = read_trees, .write = {}, .allow_fd_reopen = true});
        !ok) {
      WriteText(stderr, std::format("llmp-verify: confinement failed: {}\n", ok.error()));
      return kExitFailure;
    }
    target = resolved;
  }

  auto result = llmp::artifact::VerifyArtifactDeep(target, options);
  if (!result) {
    WriteText(stderr, std::format("llmp-verify: {}\n", result.error().ToString()));
    return kExitFailure;
  }

  const std::string ext_info =
      (result->external_tables_checked == 0 && result->external_tables_unverified == 0)
          ? std::string{}
          : std::format(" external_tables={} unverified={}", result->external_tables_checked,
                        result->external_tables_unverified);
  WriteText(stdout, std::format("ok {} shards={} chunks={} metadata={} bytes={}{}\n", result->id,
                                result->shards_checked, result->chunks_checked,
                                result->metadata_checked, result->bytes_checked, ext_info));
  return kExitOk;
}
