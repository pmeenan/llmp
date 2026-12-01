// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "import/reseal.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <format>
#include <fstream>
#include <optional>
#include <ranges>
#include <set>
#include <string_view>
#include <system_error>
#include <utility>

#include "artifact/artifact.h"
#include "artifact/composition.h"
#include "artifact/identity.h"
#include "artifact/json.h"
#include "artifact/schema.h"
#include "base/json.h"
#include "base/sha256.h"
#include "import/source_mapping.h"
#include "import/writer.h"
#include "platform/files.h"
#include "platform/sockets.h"
#include "spec/image_family.h"
#include "spec/mapping.h"

namespace llmp::import {
namespace {

namespace fs = std::filesystem;
using artifact::FileDescriptor;

constexpr std::string_view kEmptyOptions =
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
constexpr std::size_t kManifestCap = std::size_t{1} << 20U;
constexpr std::size_t kEventCap = std::size_t{1} << 16U;

std::unexpected<Error> Bad(std::string_view reason, std::string detail = {}) {
  return std::unexpected(
      Error{.rule = Rule::kIo, .reason = reason, .detail = ErrorDetail(std::move(detail))});
}

std::optional<std::string> ReadSmall(const fs::path& path, std::size_t cap) {
  FileDescriptor file(::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
  if (!file.valid()) return std::nullopt;
  struct stat status{};
  if (::fstat(file.get(), &status) != 0 || !S_ISREG(status.st_mode) || status.st_size < 0 ||
      std::cmp_greater(status.st_size, cap))
    return std::nullopt;
  std::string text(static_cast<std::size_t>(status.st_size), '\0');
  std::size_t done = 0;
  while (done < text.size()) {
    const auto n = ::read(file.get(), text.data() + done, text.size() - done);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return std::nullopt;
    done += static_cast<std::size_t>(n);
  }
  return text;
}

std::expected<void, Error> SyncDirectory(const fs::path& path) {
  FileDescriptor dir(::open(path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
  if (!dir.valid() || ::fsync(dir.get()) != 0)
    return Bad("cannot sync a store directory", path.string());
  return {};
}

std::expected<void, Error> SaveNew(const fs::path& path, std::string_view text) {
  FileDescriptor file(::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600));
  if (!file.valid() || ::fchmod(file.get(), 0600) != 0)
    return Bad("cannot create a resealed file", path.string());
  std::size_t done = 0;
  while (done < text.size()) {
    const auto n = ::write(file.get(), text.data() + done, text.size() - done);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return Bad("cannot write a resealed file", path.string());
    done += static_cast<std::size_t>(n);
  }
  if (::fsync(file.get()) != 0) return Bad("cannot sync a resealed file", path.string());
  return {};
}

// Seconds since the epoch of "YYYY-MM-DDTHH:MM:SSZ" (the catalog's event
// times), or nothing.
std::optional<std::int64_t> ParseTime(std::string_view text) {
  if (text.size() != 20 || text[4] != '-' || text[7] != '-' || text[10] != 'T' || text[13] != ':' ||
      text[16] != ':' || text[19] != 'Z')
    return std::nullopt;
  std::tm tm{};
  auto parse_int = [](std::string_view sv, int& out) -> bool {
    const char* end = sv.data() + sv.size();  // NOLINT(bugprone-suspicious-stringview-data-usage)
    const auto [ptr, ec] =
        std::from_chars(sv.data(), end, out);  // NOLINT(bugprone-suspicious-stringview-data-usage)
    return ec == std::errc{} && ptr == end;
  };
  if (!parse_int(text.substr(0, 4), tm.tm_year) || !parse_int(text.substr(5, 2), tm.tm_mon) ||
      !parse_int(text.substr(8, 2), tm.tm_mday) || !parse_int(text.substr(11, 2), tm.tm_hour) ||
      !parse_int(text.substr(14, 2), tm.tm_min) || !parse_int(text.substr(17, 2), tm.tm_sec))
    return std::nullopt;
  tm.tm_year -= 1900;
  tm.tm_mon -= 1;
  return static_cast<std::int64_t>(::timegm(&tm));
}

// This host's name as the catalog's import events record it
// (archive_input.cc WriteArchiveEvent).
std::string EventHost() {
  std::array<char, 256> hostname{};
  if (::gethostname(hostname.data(), hostname.size() - 1) != 0) return "host";
  std::string host;
  for (char c : std::string_view(hostname.data())) {
    if (c == '.' || host.size() == 32) break;
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    host += ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-') ? c : '-';
  }
  return host.empty() ? std::string("host") : host;
}

// The latest import event time per content digest in a catalog's events,
// this host's only (the catalog is shared; another host's import says
// nothing about this store).
std::map<std::string, std::int64_t> ImportTimes(const fs::path& events) {
  std::map<std::string, std::int64_t> out;
  if (events.empty()) return out;
  const std::string here = EventHost();
  std::error_code error;
  for (fs::directory_iterator entry(events, error), end; !error && entry != end;
       entry.increment(error)) {
    const auto& path = entry->path();
    if (path.extension() != ".json") continue;
    const auto text = ReadSmall(path, kEventCap);
    if (!text) continue;
    auto doc = artifact::json::Parse(*text, true);
    if (!doc) continue;
    const auto root = doc->root();
    if (!root.is_object()) continue;
    const auto kind = root.find("kind");
    const auto time = root.find("time");
    const auto body = root.find("body");
    const auto host = root.find("host");
    if (!kind || kind->string() != "import" || !time || !body || !body->is_object() || !host ||
        host->string() != here)
      continue;
    const auto art = body->find("artifact");
    if (!art || !art->is_object()) continue;
    // Keyed by content: a stable ID's events share its ID across contents,
    // and a pre-D-138 event's ID is its content digest.
    auto key = art->find("content");
    if (!key) key = art->find("id");
    const auto when = ParseTime(time->string());
    if (!key || !artifact::schema::IsHex(key->string()) || !when) continue;
    auto& slot = out[std::string(key->string())];
    slot = std::max(slot, *when);
  }
  return out;
}

std::int64_t ModifiedTime(const fs::path& dir) {
  struct stat status{};
  if (::stat((dir / "manifest.json").c_str(), &status) != 0) return 0;
  return static_cast<std::int64_t>(status.st_mtim.tv_sec);
}

// The (architecture, version) a planning by `m` records as the manifest's
// importer mapping, when it can have produced an artifact whose model is
// `architecture` from a `container` source.
bool CouldProduce(const spec::Mapping& m, std::string_view architecture,
                  std::string_view container) {
  if (!m.dialects.empty()) {
    return std::ranges::any_of(m.dialects, [&](const auto& d) {
      if (d.container != container) return false;
      const auto produced =
          d.execution_architecture.empty() ? d.architecture : d.execution_architecture;
      return produced == architecture;
    });
  }
  // A normalized plan's canonical architecture (a configured spatial
  // component's included) is the mapping's own.
  return m.architecture == architecture && std::ranges::contains(m.containers, container);
}

// NOLINTBEGIN(readability-redundant-member-init)
struct Derived {
  std::string architecture{};
  std::uint32_t version = 0;
};
// NOLINTEND(readability-redundant-member-init)

// The importer mapping a manifest without one would record when imported
// now, only when provable (reseal.h); else the refusal's reason.
std::expected<Derived, std::string> DeriveMapping(std::string_view architecture,
                                                  std::string_view container) {
  const auto* found = FindImportMapping(container, architecture);
  if (found == nullptr) return std::unexpected("no unique registered mapping for its architecture");
  // A diffusers pipeline's component keeps its source class name and
  // records the pipeline's image mapping (image_pipeline.cc), which is not
  // a registered one: a class a configured component mapping accepts may be
  // either. (The decision pipeline recorded its mapping since it landed.)
  for (const auto* m : spec::Mappings())
    if (m->stage_recipe != nullptr && m->architecture != architecture &&
        spec::SupportsSource(*m, architecture, container))
      return std::unexpected("it may be an image pipeline's component");
  for (const auto* image : spec::ImageMappings())
    for (const auto& rule : image->components)
      if (std::ranges::contains(rule.architectures, architecture) &&
          (rule.containers.empty() || std::ranges::contains(rule.containers, container)))
        return std::unexpected("it may be an image pipeline's component");
  if (!CouldProduce(*found, architecture, container))
    return std::unexpected("its mapping would not produce its architecture");
  std::set<std::pair<std::string_view, std::uint32_t>> recorded;
  for (const auto* m : spec::Mappings())
    if (CouldProduce(*m, architecture, container)) recorded.emplace(m->architecture, m->version);
  if (recorded.size() != 1 || *recorded.begin() != std::pair<std::string_view, std::uint32_t>(
                                                       found->architecture, found->version))
    return std::unexpected("several registered mappings could have produced it");
  return Derived{.architecture = std::string(found->architecture), .version = found->version};
}

// `m` (canonical) re-serialized with importer.mapping_architecture and
// mapping_version added, and with each composition component's artifact
// replaced through `components`; canonical, newline-terminated.
std::string Rewrite(artifact::json::Value m, const std::optional<Derived>& mapping,
                    const std::map<std::string, std::string>& components) {
  std::string out = "{";
  for (std::size_t i = 0; i < m.size(); ++i) {
    if (i) out += ',';
    const auto key = m.key(i);
    const auto value = m.member(i);
    base::json::AppendQuoted(key, out);
    out += ':';
    if (key == "importer" && mapping && value.is_object()) {
      std::map<std::string, std::string> members;
      for (std::size_t j = 0; j < value.size(); ++j) {
        std::string text;
        artifact::json::Serialize(value.member(j), text);
        members.emplace(std::string(value.key(j)), std::move(text));
      }
      std::string arch;
      base::json::AppendQuoted(mapping->architecture, arch);
      members.emplace("mapping_architecture", std::move(arch));
      members.emplace("mapping_version", std::to_string(mapping->version));
      out += '{';
      bool first = true;
      for (const auto& [k, v] : members) {
        if (!first) out += ',';
        first = false;
        base::json::AppendQuoted(k, out);
        out += ':';
        out += v;
      }
      out += '}';
    } else if (key == "components" && value.is_array() && !components.empty()) {
      out += '[';
      for (std::size_t j = 0; j < value.size(); ++j) {
        if (j) out += ',';
        const auto c = value.at(j);
        out += '{';
        for (std::size_t k = 0; k < c.size(); ++k) {
          if (k) out += ',';
          base::json::AppendQuoted(c.key(k), out);
          out += ':';
          const auto found = c.key(k) == "artifact"
                                 ? components.find(std::string(c.member(k).string()))
                                 : components.end();
          if (found != components.end())
            base::json::AppendQuoted(found->second, out);
          else
            artifact::json::Serialize(c.member(k), out);
        }
        out += '}';
      }
      out += ']';
    } else {
      artifact::json::Serialize(value, out);
    }
  }
  out += "}\n";
  return out;
}

enum class Kind : std::uint8_t { kArtifact, kComposition };

// One pre-D-138 directory to reseal.
// NOLINTBEGIN(readability-redundant-member-init)
struct Legacy {
  std::string old{};
  Kind kind = Kind::kArtifact;
  std::string manifest{};  // the resealed manifest's bytes
  std::string id{};        // its stable ID
  std::string content{};   // its content digest
  std::int64_t time = 0;
  bool derived = false;
  fs::path staged{};  // the verified copy in staging (not in a dry run)
};
// A stable directory already in the store.
struct Stable {
  Kind kind = Kind::kArtifact;
  std::optional<std::string> content{};  // nothing: it does not open
  std::int64_t time = 0;
};

struct Planner {
  const ResealOptions& options;
  ResealReport& report;
  std::map<std::string, std::int64_t> times{};
  std::map<std::string, Stable> stable{};
  std::vector<Legacy> artifacts{};
  std::vector<std::string> compositions{};  // pre-D-138 composition directories
  std::vector<Legacy> composed{};
  // NOLINTEND(readability-redundant-member-init)

  fs::path Dir(std::string_view id) const { return options.store / std::string(id); }
  // The import time of `content` in the directory `name`.
  std::int64_t TimeOf(const std::string& content, const std::string& name) const {
    const auto found = times.find(content);
    return found != times.end() ? found->second : ModifiedTime(Dir(name));
  }
  void Refuse(std::string id, std::string reason) {
    if (std::ranges::any_of(report.needs_reimport, [&](const auto& r) { return r.id == id; }))
      return;
    report.needs_reimport.push_back({.id = std::move(id), .reason = std::move(reason)});
  }

  // Sorts every 64-hex directory of the store into stable, pre-D-138 or
  // refused.
  std::expected<void, Error> Scan() {
    std::error_code error;
    std::vector<std::string> names;
    for (fs::directory_iterator entry(options.store, error), end; !error && entry != end;
         entry.increment(error)) {
      const auto name = entry->path().filename().string();
      if (artifact::schema::IsHex(name)) names.push_back(name);
    }
    if (error) return Bad("cannot list the store", options.store.string());
    std::ranges::sort(names);
    for (const auto& name : names) {
      const auto dir = Dir(name);
      std::error_code kind_error;
      if (fs::is_symlink(fs::symlink_status(dir, kind_error))) {
        // A root kept on another drive: hard links cannot reach it.
        Refuse(name, "a linked artifact root (reseal it where it lives, or re-import)");
        continue;
      }
      const auto text = ReadSmall(dir / "manifest.json", kManifestCap);
      if (!text) {
        Refuse(name, "no readable manifest.json");
        continue;
      }
      auto doc = artifact::json::Parse(*text, true);
      if (!doc || !doc->canonical() || !doc->root().is_object()) {
        Refuse(name, "manifest.json is not canonical JSON");
        continue;
      }
      const auto m = doc->root();
      const auto format = m.find("format");
      const Kind kind =
          format && format->string() == "llmp-composition" ? Kind::kComposition : Kind::kArtifact;
      const bool recorded = fs::exists(dir / std::string(artifact::kContentRecord), kind_error);
      if (recorded && artifact::StableId(m) == name) {
        Stable s{.kind = kind};
        if (kind == Kind::kComposition) {
          if (auto opened = artifact::OpenComposition(dir)) s.content = opened->content_digest();
        } else if (auto opened = artifact::Artifact::Open(dir)) {
          s.content = opened->content_digest();
        }
        s.time = TimeOf(s.content.value_or(name), name);
        stable.emplace(name, std::move(s));
        ++report.stable;
        continue;
      }
      if (recorded || artifact::ContentDigestHex(m) != name) {
        Refuse(name, "neither a stable nor a pre-D-138 directory");
        continue;
      }
      if (kind == Kind::kComposition) {
        compositions.push_back(name);
        continue;
      }
      auto opened = artifact::Artifact::OpenLegacy(dir);
      if (!opened) {
        Refuse(name, "the pre-D-138 artifact does not open: " + opened.error().ToString());
        continue;
      }
      const auto importer = m.find("importer");
      const auto options_digest = importer ? importer->find("options_sha256") : std::nullopt;
      if (!options_digest || options_digest->string() != kEmptyOptions) {
        Refuse(name,
               "an import with options (a draft head, whose options digest predates "
               "draft_head_sha256)");
        continue;
      }
      std::optional<Derived> mapping;
      if (!importer->find("mapping_architecture")) {
        const auto model = m.find("model");
        const auto arch = model ? model->find("architecture") : std::nullopt;
        const auto container = model ? model->find("container") : std::nullopt;
        if (!arch || !container) {
          Refuse(name, "no model architecture and container");
          continue;
        }
        auto derived = DeriveMapping(arch->string(), container->string());
        if (!derived) {
          Refuse(name, "importer mapping not provable: " + derived.error());
          continue;
        }
        mapping = std::move(*derived);
      }
      auto item = Seal(name, Kind::kArtifact, m, mapping, {});
      if (!item) {
        Refuse(name, item.error());
        continue;
      }
      artifacts.push_back(std::move(*item));
    }
    return {};
  }

  std::expected<Legacy, std::string> Seal(
      const std::string& old, Kind kind, artifact::json::Value m,
      const std::optional<Derived>& mapping,
      const std::map<std::string, std::string>& components) const {
    Legacy item{.old = old, .kind = kind, .time = TimeOf(old, old), .derived = mapping.has_value()};
    item.manifest = Rewrite(m, mapping, components);
    auto doc = artifact::json::Parse(item.manifest, true);
    if (!doc || !doc->canonical()) return std::unexpected("its resealed manifest is not canonical");
    const auto id = artifact::StableId(doc->root());
    if (!id) return std::unexpected("its manifest carries no identity");
    item.id = *id;
    item.content = artifact::ContentDigestHex(doc->root());
    return item;
  }

  // Where component `id` of a pre-D-138 composition lives after this run.
  std::optional<std::string> Component(const std::string& id,
                                       const std::set<std::string>& published) const {
    for (const auto& a : artifacts)
      if (a.old == id) return a.id;
    if (const auto s = stable.find(id);
        s != stable.end() && s->second.kind == Kind::kArtifact && s->second.content)
      return id;
    if (const auto k = options.known.find(id);
        k != options.known.end() && (published.contains(k->second) ||
                                     (stable.contains(k->second) && stable.at(k->second).content)))
      return k->second;
    return std::nullopt;
  }

  // Plans every pre-D-138 composition against the artifacts planned now;
  // returns the refused ones and why.
  std::map<std::string, std::string> PlanCompositions(const std::set<std::string>& published) {
    std::map<std::string, std::string> refused;
    const auto Refuse = [&](const std::string& name, std::string reason) {
      refused.emplace(name, std::move(reason));
    };
    for (const auto& name : compositions) {
      const auto dir = Dir(name);
      auto opened = artifact::OpenLegacyComposition(dir);
      if (!opened) {
        Refuse(name, "the pre-D-138 composition does not open: " + opened.error().ToString());
        continue;
      }
      std::map<std::string, std::string> rewrite;
      std::string missing;
      for (const auto& c : opened->components()) {
        const auto now = Component(c.artifact, published);
        if (!now) {
          missing = c.artifact;
          break;
        }
        if (*now != c.artifact) rewrite.emplace(c.artifact, *now);
      }
      if (!missing.empty()) {
        Refuse(name, "its component " + missing + " is not resealed");
        continue;
      }
      const auto text = ReadSmall(dir / "manifest.json", kManifestCap);
      if (!text) {
        Refuse(name, "manifest.json changed while resealing");
        continue;
      }
      auto doc = artifact::json::Parse(*text, true);
      if (!doc || !doc->canonical() || artifact::ContentDigestHex(doc->root()) != name) {
        Refuse(name, "manifest.json changed while resealing");
        continue;
      }
      auto item = Seal(name, Kind::kComposition, doc->root(), std::nullopt, rewrite);
      if (!item) {
        Refuse(name, item.error());
        continue;
      }
      composed.push_back(std::move(*item));
    }
    return refused;
  }

  // The component artifact IDs a pre-D-138 composition's manifest names.
  std::vector<std::string> ComponentsOf(const std::string& name) const {
    std::vector<std::string> out;
    const auto text = ReadSmall(Dir(name) / "manifest.json", kManifestCap);
    if (!text) return out;
    auto doc = artifact::json::Parse(*text, true);
    if (!doc || !doc->root().is_object()) return out;
    const auto components = doc->root().find("components");
    if (!components || !components->is_array()) return out;
    for (std::size_t i = 0; i < components->size(); ++i) {
      const auto c = components->at(i);
      const auto id = c.is_object() ? c.find("artifact") : std::nullopt;
      if (id && id->is_string()) out.emplace_back(id->string());
    }
    return out;
  }
};

// The resealed copy of `item` in staging: hard links to every file of the
// pre-D-138 directory but its manifest, the new manifest and content record,
// all synced, then opened by the ordinary reader at its ID and content.
std::expected<void, std::string> StageInto(const fs::path& source, const fs::path& job,
                                           const Legacy& item) {
  std::error_code error;
  if (::mkdir(job.c_str(), 0700) != 0)
    return std::unexpected("cannot create its staging directory");
  std::vector<fs::path> dirs{job};
  for (fs::recursive_directory_iterator it(source, error), end; !error && it != end;
       it.increment(error)) {
    const auto relative = it->path().lexically_relative(source);
    const auto target = job / relative;
    const auto status = it->symlink_status(error);
    if (error) break;
    if (fs::is_directory(status)) {
      if (::mkdir(target.c_str(), 0700) != 0) return std::unexpected("cannot create a directory");
      dirs.push_back(target);
    } else if (fs::is_regular_file(status)) {
      if (relative == "manifest.json") continue;
      if (::link(it->path().c_str(), target.c_str()) != 0)
        return std::unexpected(std::format("cannot link {}: {}", relative.string(),
                                           std::generic_category().message(errno)));
    } else {
      return std::unexpected("a non-regular entry inside it");
    }
  }
  if (error) return std::unexpected("cannot walk it");
  if (auto ok = SaveNew(job / "manifest.json", item.manifest); !ok)
    return std::unexpected(ok.error().ToString());
  if (auto ok = SaveNew(job / std::string(artifact::kContentRecord),
                        artifact::ContentRecord(item.content));
      !ok)
    return std::unexpected(ok.error().ToString());
  for (auto& dir : std::views::reverse(dirs))
    if (auto ok = SyncDirectory(dir); !ok) return std::unexpected(ok.error().ToString());
  if (item.kind == Kind::kComposition) {
    auto opened = artifact::OpenComposition(job, item.id, item.content);
    if (!opened)
      return std::unexpected("its resealed composition does not open: " +
                             opened.error().ToString());
  } else {
    auto opened =
        artifact::Artifact::Open(job, {.expected_id = item.id, .expected_content = item.content});
    if (!opened)
      return std::unexpected("its resealed artifact does not open: " + opened.error().ToString());
  }
  return {};
}
std::expected<fs::path, std::string> Stage(const fs::path& store, const Legacy& item) {
  auto job = store / ".staging" / ("job-reseal-" + item.old);
  std::error_code error;
  fs::remove_all(job, error);
  if (auto ok = StageInto(store / item.old, job, item); !ok) {
    fs::remove_all(job, error);
    return std::unexpected(ok.error());
  }
  return job;
}

// Names directly beneath `staging` that some process still holds open or
// mapped (matches writer.cc's HeldStagingEntries): a running server holding an
// artifact's directory fd keeps opening weight shards beneath it until closed.
std::set<std::string> HeldStagingEntries(const fs::path& staging) {
  std::set<std::string> held;
  std::error_code error;
  const auto real = fs::canonical(staging, error);
  if (error) return held;
  const std::string prefix = real.string() + '/';
  const auto take = [&](std::string_view path) {
    for (auto at = path.find(prefix); at != std::string_view::npos;
         at = path.find(prefix, at + 1)) {
      auto rest = path.substr(at + prefix.size());
      const auto end = rest.find_first_of("/ \n");
      held.emplace(rest.substr(0, end));
    }
  };
  const fs::directory_iterator end;
  for (fs::directory_iterator process("/proc", error); !error && process != end;
       process.increment(error)) {
    const auto name = process->path().filename().string();
    if (name.empty() || !std::ranges::all_of(name, [](char c) { return c >= '0' && c <= '9'; }))
      continue;
    std::error_code fd_error;
    for (fs::directory_iterator descriptor(process->path() / "fd", fd_error);
         !fd_error && descriptor != end; descriptor.increment(fd_error)) {
      std::error_code link_error;
      const auto target = fs::read_symlink(descriptor->path(), link_error);
      if (!link_error) take(target.string());
    }
    std::ifstream maps(process->path() / "maps");
    for (std::string line; std::getline(maps, line);) take(line);
  }
  return held;
}

fs::path UniqueAside(const fs::path& staging, std::string_view prefix) {
  std::array<std::byte, 8> random{};
  if (platform::FillRandom(random)) {
    const auto suffix = base::ToHex(base::Sha256().Update(random).Finish()).substr(0, 16);
    return staging / std::format("{}-{}", prefix, suffix);
  }
  return staging / std::string(prefix);
}

// Removes a retired staging directory unless a process still holds it open; if
// held, it stays under `.staging/replaced-*` for the next StoreLock sweep.
void RetireStagingEntry(const fs::path& staging, const fs::path& aside) {
  if (HeldStagingEntries(staging).contains(aside.filename().string())) return;
  std::error_code error;
  fs::remove_all(aside, error);
}

// Moves a store directory into staging and retires it there, so a crash never
// leaves a partly removed directory under an ID and a running process holding
// an open directory fd keeps reading it until closed.
std::expected<void, Error> Discard(const fs::path& store, const std::string& name,
                                   std::string_view tag) {
  const auto staging = store / ".staging";
  const auto aside = UniqueAside(staging, std::format("replaced-{}-{}", tag, name));
  if (::rename((store / name).c_str(), aside.c_str()) != 0)
    return Bad("cannot move a dropped directory aside", name);
  if (auto ok = SyncDirectory(staging); !ok) return ok;
  if (auto ok = SyncDirectory(store); !ok) return ok;
  RetireStagingEntry(staging, aside);
  return {};
}

std::string Describe(std::int64_t seconds) {
  std::time_t t = seconds;
  std::tm tm{};
  ::gmtime_r(&t, &tm);
  std::array<char, 32> text{};
  const std::size_t n = std::strftime(text.data(), text.size(), "%FT%TZ", &tm);
  return {text.data(), n};
}

// One stable ID's outcome: the newest content wins (an existing stable
// directory on a tie or equal content); the others are dropped.
// NOLINTBEGIN(readability-redundant-member-init)
struct Decision {
  std::string id{};
  std::vector<Legacy*> legacy{};
  Legacy* winner = nullptr;  // the pre-D-138 directory published; null: the existing one stays
  bool replaces = false;     // the winner replaces an existing directory of the ID
};
// NOLINTEND(readability-redundant-member-init)

Decision Decide(Planner& plan, const std::string& id, std::vector<Legacy*> group) {
  Decision out{.id = id, .legacy = std::move(group)};
  const auto existing = plan.stable.find(id);
  Legacy* newest = nullptr;
  for (auto* item : out.legacy)
    if (!newest || item->time > newest->time ||
        (item->time == newest->time && item->old < newest->old))
      newest = item;
  if (!newest) return out;
  const bool keep_existing =
      existing != plan.stable.end() && existing->second.content.has_value() &&
      (*existing->second.content == newest->content || existing->second.time >= newest->time);
  const std::string kept_content =
      (keep_existing && existing->second.content) ? *existing->second.content : newest->content;
  const std::int64_t kept_time = keep_existing ? existing->second.time : newest->time;
  for (auto* item : out.legacy) plan.report.artifacts[item->old] = id;
  if (!keep_existing) {
    out.winner = newest;
    out.replaces = existing != plan.stable.end();
    ++plan.report.resealed;
    if (out.replaces)
      plan.report.dropped.push_back(
          {.id = id,
           .kept = id,
           .reason = existing->second.content
                         ? std::format("its older content {} ({}) replaced by {} ({})",
                                       *existing->second.content, Describe(existing->second.time),
                                       newest->content, Describe(newest->time))
                         : std::string("its damaged directory replaced")});
  }
  for (const auto* item : out.legacy) {
    if (item == out.winner) continue;
    plan.report.dropped.push_back(
        {.id = item->old,
         .kept = id,
         .reason = item->content == kept_content
                       ? std::string("duplicate")
                       : std::format("older content {} ({}) than the kept {} ({})", item->content,
                                     Describe(item->time), kept_content, Describe(kept_time))});
  }
  return out;
}

// Publishes first, then drops: an interruption never loses the kept content.
std::expected<void, Error> Execute(const fs::path& store, const Decision& decision) {
  std::error_code error;
  const auto staging = store / ".staging";
  if (decision.winner) {
    const auto& staged = decision.winner->staged;
    const auto target = store / decision.id;
    fs::path displaced;
    if (decision.replaces) {
      auto exchanged = platform::RenameExchange(staged, target);
      if (exchanged) {
        // `staged` now names the displaced older directory; move it to a
        // unique `replaced-*` entry and defer removal while any process holds it.
        const auto aside = UniqueAside(staging, "replaced-" + decision.id);
        if (::rename(staged.c_str(), aside.c_str()) == 0) {
          displaced = aside;
        } else {
          // Leave it as a `job-*` entry for the next StoreLock sweep.
          displaced = staged;
        }
      } else {
        if (exchanged.error() != std::errc::invalid_argument &&
            exchanged.error() != std::errc::function_not_supported &&
            exchanged.error() != std::errc::operation_not_supported)
          return Bad("cannot replace an older directory of a stable ID", decision.id);
        // No exchange: a crash between leaves the ID absent and the
        // pre-D-138 directory in place, which a rerun publishes.
        if (auto ok = Discard(store, decision.id, "replaced"); !ok) return ok;
        if (!platform::RenameNoReplace(staged, target))
          return Bad("cannot publish a resealed directory", decision.id);
      }
    } else if (!platform::RenameNoReplace(staged, target)) {
      return Bad("cannot publish a resealed directory", decision.id);
    }
    if (auto ok = SyncDirectory(staging); !ok) return ok;
    if (auto ok = SyncDirectory(store); !ok) return ok;
    if (!displaced.empty()) RetireStagingEntry(staging, displaced);
  }
  // Then every pre-D-138 directory of the ID goes, the winner's included:
  // its files live on as the published directory's hard links.
  for (const auto* item : decision.legacy) {
    if (!item) continue;
    if (item != decision.winner && !item->staged.empty()) fs::remove_all(item->staged, error);
    if (auto ok = Discard(store, item->old, item == decision.winner ? "resealed" : "dropped"); !ok)
      return ok;
  }
  return {};
}

}  // namespace

std::expected<ResealReport, Error> Reseal(const ResealOptions& options) {
  ResealReport report{.dry_run = options.dry_run};
  std::error_code error;
  if (!fs::is_directory(options.store, error))
    return Bad("the store is not a directory", options.store.string());
  std::optional<StoreLock> lock;
  if (!options.dry_run) {
    auto taken = StoreLock::Acquire(options.store);
    if (!taken) return std::unexpected(taken.error());
    lock.emplace(std::move(*taken));
  }
  Planner plan{.options = options, .report = report, .times = ImportTimes(options.events)};
  if (auto ok = plan.Scan(); !ok) return std::unexpected(ok.error());

  // An ID whose directory exists but is not a stable one that opens (a
  // linked root, a damaged or unreadable directory) is left for inspection
  // with every pre-D-138 directory of it: reseal never replaces what it
  // cannot read.
  const auto blocked = [&](const std::string& id) {
    std::error_code e;
    if (!fs::exists(fs::symlink_status(plan.Dir(id), e))) return false;
    const auto found = plan.stable.find(id);
    return found == plan.stable.end() || !found->second.content;
  };
  const auto unstage = [&](Legacy& item) {
    if (!item.staged.empty()) fs::remove_all(item.staged, error);
    item.staged.clear();
  };
  std::erase_if(plan.artifacts, [&](Legacy& item) {
    if (!blocked(item.id)) return false;
    plan.Refuse(item.old, "its stable ID " + item.id + " exists but does not open");
    return true;
  });
  // Stage every artifact (not in a dry run); one that does not verify
  // stays as it is, refused, and so does its ID's whole group.
  std::set<std::string> failed_ids;
  if (!options.dry_run) {
    for (auto& item : plan.artifacts) {
      auto staged = Stage(options.store, item);
      if (!staged) {
        plan.Refuse(item.old, staged.error());
        failed_ids.insert(item.id);
        continue;
      }
      item.staged = *staged;
    }
  }
  std::erase_if(plan.artifacts, [&](Legacy& item) {
    if (!failed_ids.contains(item.id)) return false;
    unstage(item);
    plan.Refuse(item.old, "another directory of its stable ID did not verify");
    return true;
  });
  // Compositions, to a fixed point: a refused composition keeps its
  // pre-D-138 components where they are (it still names them), which may
  // refuse other compositions sharing them.
  std::set<std::string> published;
  std::map<std::string, std::string> refused;
  for (;;) {
    published.clear();
    for (const auto& item : plan.artifacts) published.insert(item.id);
    for (auto& item : plan.composed) unstage(item);
    plan.composed.clear();
    refused = plan.PlanCompositions(published);
    std::set<std::string> failed;
    for (auto& item : plan.composed) {
      if (blocked(item.id)) {
        refused.emplace(item.old, "its stable ID " + item.id + " exists but does not open");
        failed.insert(item.id);
        continue;
      }
      if (options.dry_run) continue;
      auto staged = Stage(options.store, item);
      if (!staged) {
        refused.emplace(item.old, staged.error());
        failed.insert(item.id);
        continue;
      }
      item.staged = *staged;
    }
    std::erase_if(plan.composed, [&](Legacy& item) {
      if (!failed.contains(item.id)) return false;
      unstage(item);
      refused.emplace(item.old, "another directory of its stable ID did not verify");
      return true;
    });
    bool changed = false;
    for (const auto& [name, reason] : refused)
      for (const auto& component : plan.ComponentsOf(name))
        changed |= std::erase_if(plan.artifacts, [&](Legacy& item) {
                     if (item.old != component) return false;
                     unstage(item);
                     plan.Refuse(item.old, "a component of the composition " + name +
                                               ", which is not resealed");
                     return true;
                   }) > 0;
    if (!changed) break;
  }
  for (const auto& [name, reason] : refused) plan.Refuse(name, reason);
  for (auto& item : plan.composed) published.insert(item.id);
  // An earlier run's pairs stay only where their old directory is gone and
  // their stable ID is in place (or published now).
  for (const auto& [old, now] : options.known) {
    std::error_code e;
    if (!report.artifacts.contains(old) && !fs::exists(fs::symlink_status(plan.Dir(old), e)) &&
        (plan.stable.contains(now) || published.contains(now)))
      report.artifacts.emplace(old, now);
  }
  report.derived.reserve(plan.artifacts.size());
  for (const auto& item : plan.artifacts)
    if (item.derived) report.derived.push_back(item.old);

  // Group by stable ID and decide; component artifacts publish before
  // compositions so an interrupted run never leaves a published composition
  // pointing at an unrenamed component ID (reseal.h).
  std::map<std::string, std::vector<Legacy*>> artifact_groups;
  std::map<std::string, std::vector<Legacy*>> composition_groups;
  for (auto& item : plan.artifacts) artifact_groups[item.id].push_back(&item);
  for (auto& item : plan.composed) composition_groups[item.id].push_back(&item);
  std::vector<Decision> decisions;
  decisions.reserve(artifact_groups.size() + composition_groups.size());
  for (auto& [id, group] : artifact_groups) decisions.push_back(Decide(plan, id, group));
  for (auto& [id, group] : composition_groups) decisions.push_back(Decide(plan, id, group));
  if (options.dry_run) return report;
  if (options.before_renames && !options.before_renames(report))
    return Bad("the caller stopped the reseal before any rename");
  for (const auto& decision : decisions)
    if (auto ok = Execute(options.store, decision); !ok) return std::unexpected(ok.error());
  report.complete = true;
  return report;
}

std::string ResealMapJson(const ResealReport& report) {
  std::string out = "{\"artifacts\":{";
  bool first = true;
  for (const auto& [old, now] : report.artifacts) {
    if (!first) out += ',';
    first = false;
    base::json::AppendQuoted(old, out);
    out += ':';
    base::json::AppendQuoted(now, out);
  }
  out += std::format(R"(}},"complete":{},"derived":[)", report.complete);
  for (std::size_t i = 0; i < report.derived.size(); ++i) {
    if (i) out += ',';
    base::json::AppendQuoted(report.derived[i], out);
  }
  out += "],\"dropped\":[";
  for (std::size_t i = 0; i < report.dropped.size(); ++i) {
    if (i) out += ',';
    out += "{\"id\":";
    base::json::AppendQuoted(report.dropped[i].id, out);
    out += ",\"kept\":";
    base::json::AppendQuoted(report.dropped[i].kept, out);
    out += ",\"reason\":";
    base::json::AppendQuoted(report.dropped[i].reason, out);
    out += '}';
  }
  out += std::format(R"(],"dry_run":{},"needs_reimport":[)", report.dry_run);
  for (std::size_t i = 0; i < report.needs_reimport.size(); ++i) {
    if (i) out += ',';
    out += "{\"id\":";
    base::json::AppendQuoted(report.needs_reimport[i].id, out);
    out += ",\"reason\":";
    base::json::AppendQuoted(report.needs_reimport[i].reason, out);
    out += '}';
  }
  out += std::format("],\"resealed\":{},\"stable\":{}}}\n", report.resealed, report.stable);
  return out;
}

}  // namespace llmp::import
