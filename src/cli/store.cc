// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "cli/store.h"

#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <map>
#include <string>

#include "artifact/artifact.h"
#include "artifact/json.h"
#include "artifact/schema.h"
#include "cli/cli.h"
#include "import/reseal.h"

namespace llmp::cli {
namespace {

namespace fs = std::filesystem;

constexpr std::string_view kStoreUsage =
    "Usage: llmp store reseal --store DIRECTORY --map FILE [--dry-run] [--events DIRECTORY]\n";

bool Write(std::FILE* stream, std::string_view text) {
  return std::fwrite(text.data(), 1, text.size(), stream) == text.size() &&
         std::fflush(stream) == 0;
}

// Replaces `path` with `text` durably: a temporary beside it, synced, renamed.
bool Save(const fs::path& path, std::string_view text) {
  const auto temporary = fs::path(path.string() + ".tmp");
  std::error_code error;
  fs::remove(temporary, error);
  artifact::FileDescriptor file(
      ::open(temporary.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600));
  if (!file.valid()) return false;
  std::size_t done = 0;
  while (done < text.size()) {
    const auto n = ::write(file.get(), text.data() + done, text.size() - done);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return false;
    done += static_cast<std::size_t>(n);
  }
  if (::fsync(file.get()) != 0) return false;
  fs::rename(temporary, path, error);
  if (error) return false;
  const auto parent = path.has_parent_path() ? path.parent_path() : fs::path(".");
  artifact::FileDescriptor dir(::open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
  return dir.valid() && ::fsync(dir.get()) == 0;
}

// An earlier run's pairs, from the map it wrote (absent: none). A dry-run map
// never recorded any actual renames, so real runs refuse it as known pairs.
std::expected<std::map<std::string, std::string>, std::string> Known(const fs::path& path,
                                                                     bool dry_run) {
  std::map<std::string, std::string> out;
  std::error_code error;
  if (!fs::exists(path, error)) return out;
  std::ifstream in(path, std::ios::binary);
  const std::string text((std::istreambuf_iterator<char>(in)), {});
  auto doc = artifact::json::Parse(text, true);
  const auto artifacts =
      doc && doc->root().is_object() ? doc->root().find("artifacts") : std::nullopt;
  if (!artifacts || !artifacts->is_object())
    return std::unexpected("--map names a file that is not a reseal map");
  if (const auto dry = doc->root().find("dry_run");
      dry && dry->kind() == artifact::json::Kind::kTrue) {
    if (!dry_run) {
      return std::unexpected("--map names a dry-run reseal map");
    }
    return out;
  }
  for (std::size_t i = 0; i < artifacts->size(); ++i) {
    const auto value = artifacts->member(i);
    if (!artifact::schema::IsHex(artifacts->key(i)) || !artifact::schema::IsHex(value.string()))
      return std::unexpected("--map names a reseal map with a malformed pair");
    out.emplace(std::string(artifacts->key(i)), std::string(value.string()));
  }
  return out;
}

}  // namespace

int Store(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  const auto usage = [&]() {
    Write(err, kStoreUsage);
    return kExitUsage;
  };
  if (args.empty() || args[0] != "reseal") return usage();
  import::ResealOptions options;
  fs::path map;
  for (std::size_t i = 1; i < args.size(); ++i) {
    if (args[i] == "--dry-run" && !options.dry_run) {
      options.dry_run = true;
      continue;
    }
    if (i + 1 == args.size() || args[i + 1].empty()) return usage();
    if (args[i] == "--store" && options.store.empty()) {
      options.store = fs::path(args[++i]);
    } else if (args[i] == "--map" && map.empty()) {
      map = fs::path(args[++i]);
    } else if (args[i] == "--events" && options.events.empty()) {
      options.events = fs::path(args[++i]);
    } else {
      return usage();
    }
  }
  if (options.store.empty() || map.empty()) return usage();
  auto known = Known(map, options.dry_run);
  if (!known) {
    Write(err, std::format("llmp store reseal: {}\n", known.error()));
    return kExitFailure;
  }
  options.known = std::move(*known);
  // The plan is durable before the first rename, so an interrupted run's
  // pairs survive for its rerun (which reads them back from --map).
  options.before_renames = [&](const import::ResealReport& planned) {
    return Save(map, import::ResealMapJson(planned));
  };
  auto report = import::Reseal(options);
  if (!report) {
    Write(err, std::format("llmp store reseal: {}\n", report.error().ToString()));
    return kExitFailure;
  }
  if (!Save(map, import::ResealMapJson(*report))) {
    Write(err, "llmp store reseal: cannot write --map\n");
    return kExitFailure;
  }
  const bool ok = Write(
      out, std::format("{}: {} stable, {} {}, {} dropped, {} need re-import ({} derived)\n",
                       report->dry_run ? "dry run" : "resealed", report->stable, report->resealed,
                       report->dry_run ? "to reseal" : "resealed", report->dropped.size(),
                       report->needs_reimport.size(), report->derived.size()));
  return ok ? kExitOk : kExitFailure;
}

}  // namespace llmp::cli
