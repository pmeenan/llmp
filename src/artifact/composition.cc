// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The checks follow docs/experiments/artifact-layout/import_m3.py's
// verify_composition, in its order, so that a malformed v0 composition
// fails the same rule here as in the prototype (the oracle). v1 (D-113)
// takes the same steps with its own keys and its spec document.

#include "artifact/composition.h"

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "artifact/artifact.h"
#include "artifact/error.h"
#include "artifact/identity.h"
#include "artifact/importer_schema.h"
#include "artifact/json.h"
#include "artifact/schema.h"
#include "base/bytes.h"
#include "base/sha256.h"
#include "platform/files.h"

namespace llmp::artifact {

const CompositionComponent* Composition::Find(std::string_view role) const {
  const auto it = std::ranges::find(components_, role, &CompositionComponent::role);
  return it == components_.end() ? nullptr : &*it;
}

std::optional<std::string_view> Composition::Metadata(std::string_view name) const {
  const auto it = std::ranges::find(kept_, name, &KeptFile::name);
  if (it == kept_.end()) {
    return std::nullopt;
  }
  return std::string_view(it->bytes);
}

namespace {

using schema::Fail;
using Step = std::expected<void, Error>;

constexpr std::string_view kFormatV1 = "llmp-composition";
constexpr std::size_t kMaxEntriesPerDirectory = 1024;

template <typename T>
std::unexpected<Error> Pass(const std::expected<T, Error>& failed) {
  return std::unexpected(failed.error());
}

// [a-z][a-z0-9_]{0,63}: a component's role.
constexpr bool IsRole(std::string_view s) {
  if (s.empty() || s.size() > 64 || s[0] < 'a' || s[0] > 'z') {
    return false;
  }
  return std::ranges::all_of(
      s, [](char c) { return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_'; });
}

// The names in `dir` (a fresh descriptor of it, so `dir` keeps its
// position), refusing links and anything but regular files (hard links
// allowed, D-056 as amended on 2026-10-09) and, where `dirs` is given,
// directories.
std::expected<std::vector<std::string>, Error> Scan(int dir, std::vector<std::string>* dirs,
                                                    std::size_t& remaining) {
  const int fresh = ::openat(dir, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (fresh < 0) {
    return Fail(Rule::kFileType, "unreadable directory");
  }
  DIR* stream = ::fdopendir(fresh);
  if (stream == nullptr) {
    ::close(fresh);
    return Fail(Rule::kFileType, "unreadable directory");
  }
  std::vector<std::string> files;
  std::expected<std::vector<std::string>, Error> result;
  std::size_t seen = 0;
  while (true) {
    errno = 0;
    const dirent* entry = ::readdir(stream);  // NOLINT(concurrency-mt-unsafe): own stream
    if (entry == nullptr) {
      if (errno != 0) {
        result = Fail(Rule::kFileType, "unreadable directory");
      }
      break;
    }
    const std::string name = entry->d_name;
    if (name == "." || name == "..") {
      continue;
    }
    if (remaining == 0) {
      result = Fail(Rule::kFileSet, "composition directory tree exceeds its aggregate entry cap");
      break;
    }
    --remaining;
    if (++seen > kMaxEntriesPerDirectory) {
      result = Fail(Rule::kFileSet, "more directory entries than a composition lists");
      break;
    }
    struct stat status{};
    if (::fstatat(dir, name.c_str(), &status, AT_SYMLINK_NOFOLLOW) != 0) {
      result = Fail(Rule::kFileType, "unreadable directory entry");
      break;
    }
    if (S_ISLNK(status.st_mode)) {
      result = Fail(Rule::kFileType, "a symbolic link in the composition");
      break;
    }
    if (S_ISDIR(status.st_mode) && dirs != nullptr) {
      dirs->push_back(name);
      continue;
    }
    if (!S_ISREG(status.st_mode)) {
      result = Fail(S_ISDIR(status.st_mode) ? Rule::kFileSet : Rule::kFileType,
                    S_ISDIR(status.st_mode) ? "an unexpected directory" : "not a regular file");
      break;
    }
    files.push_back(name);
  }
  ::closedir(stream);
  if (!result) {
    return result;
  }
  std::ranges::sort(files);
  return files;
}

// A whole regular file of at most `limit` bytes, and `size` when given.
std::expected<std::string, Error> ReadFile(int dir, const char* name,
                                           std::optional<std::uint64_t> size, std::uint64_t limit,
                                           std::uint64_t item) {
  if (size && *size > limit) {
    return Fail(Rule::kFileSize, "document larger than its cap", item);
  }
  auto pinned = platform::OpenPathReference(dir, name, false);
  if (!pinned) {
    return Fail(Rule::kFileType, "cannot open a listed file as a regular file", item);
  }
  const FileDescriptor reference(*pinned);
  auto opened = platform::ReopenRegularFileForRead(reference.get());
  if (!opened) {
    if (opened.error() == EIO || opened.error() == EBADF) {
      return Fail(Rule::kIo, "cannot examine a pinned listed file", item);
    }
    return Fail(Rule::kFileType, "cannot open a listed file as a regular file", item);
  }
  const FileDescriptor owned(*opened);
  const int fd = owned.get();
  struct stat status{};
  if (::fstat(fd, &status) != 0) {
    return Fail(Rule::kIo, "fstat failed", item);
  }
  if (!S_ISREG(status.st_mode)) {
    return Fail(Rule::kFileType, "not a regular file", item);
  }
  if (size && std::cmp_not_equal(status.st_size, *size)) {
    return Fail(Rule::kFileSize, "size differs from the manifest", item);
  }
  std::string data;
  while (true) {
    const std::size_t have = data.size();
    const std::size_t want = std::min<std::uint64_t>(limit + 1 - have, std::uint64_t{1} << 20U);
    data.resize(have + want);
    ssize_t n = 0;
    do {
      n = ::pread(fd, data.data() + have, want, static_cast<off_t>(have));
    } while (n < 0 && errno == EINTR);
    if (n < 0) {
      return Fail(Rule::kIo, "read failed", item);
    }
    data.resize(have + static_cast<std::size_t>(n));
    if (data.size() > limit) {
      return Fail(Rule::kFileSize, "document larger than its cap", item);
    }
    if (std::cmp_less(n, want)) {
      return data;
    }
  }
}

}  // namespace

class CompositionOpener {
 public:
  CompositionOpener(std::filesystem::path root, std::optional<std::string> expected_id,
                    std::optional<std::string> expected_content, bool legacy = false)
      : root_path_(std::move(root)),
        expected_id_(std::move(expected_id)),
        expected_content_(std::move(expected_content)),
        legacy_(legacy) {}

  std::expected<Composition, Error> Run() {
    for (auto step : {&CompositionOpener::Walk, &CompositionOpener::ReadManifest,
                      &CompositionOpener::CheckManifest, &CompositionOpener::CheckIdentity,
                      &CompositionOpener::CheckFiles}) {
      if (auto ok = (this->*step)(); !ok) {
        return std::unexpected(ok.error());
      }
    }
    return std::move(out_);
  }

 private:
  Step Walk() {
    std::filesystem::path root = root_path_;
    while (root.has_relative_path() && !root.has_filename()) {
      root = root.parent_path();  // "a/b/" names b
    }
    out_.id_ = expected_id_ ? *expected_id_ : root.filename().string();
    // The root may be a link; nothing inside it may be.
    root_ = FileDescriptor(::open(root.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
    if (!root_.valid()) {
      return Fail(Rule::kFileType, "the composition root must be a directory");
    }
    std::vector<std::string> dirs;
    // At most the old root/meta/data scan budget, shared across v2 role directories.
    std::size_t remaining = 3 * kMaxEntriesPerDirectory;
    auto files = Scan(root_.get(), &dirs, remaining);
    if (!files) {
      return Pass(files);
    }
    for (const std::string& name : *files) {
      present_.push_back(name);
    }
    for (const std::string& d : dirs) {
      if (d != "data" && d != "meta") {
        return Fail(Rule::kFileSet, "an unexpected directory");
      }
      has_data_ = has_data_ || d == "data";
      FileDescriptor fd(
          ::openat(root_.get(), d.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
      if (!fd.valid()) {
        return Fail(Rule::kFileType, "unreadable directory");
      }
      std::vector<std::string> roles;
      auto nested = Scan(fd.get(), d == "meta" ? &roles : nullptr, remaining);
      if (!nested) {
        return Pass(nested);
      }
      for (const std::string& name : *nested) {
        std::string path = d;
        path += '/';
        path += name;
        present_.push_back(std::move(path));
      }
      if (d == "meta") {
        for (const auto& role : roles) {
          if (!schema::IsRoleName(role))
            return Fail(Rule::kPath, "invalid metadata role directory");
          FileDescriptor child(
              ::openat(fd.get(), role.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
          if (!child.valid()) return Fail(Rule::kFileType, "unreadable metadata role directory");
          auto leaves = Scan(child.get(), nullptr, remaining);
          if (!leaves) return Pass(leaves);
          if (leaves->empty()) return Fail(Rule::kFileSet, "empty metadata role directory");
          for (const auto& leaf : *leaves) {
            std::string path = "meta/";
            path += role;
            path += '/';
            path += leaf;
            present_.push_back(std::move(path));
          }
        }
        meta_ = std::move(fd);
      }
    }
    std::ranges::sort(present_);
    return {};
  }

  Step ReadManifest() {
    auto bytes = ReadFile(root_.get(), "manifest.json", std::nullopt, kMaxManifestBytes, kNoItem);
    if (!bytes) {
      return Pass(bytes);
    }
    bytes_ = std::move(*bytes);
    auto parsed = json::Parse(bytes_, true);
    if (!parsed) {
      return Pass(parsed);
    }
    doc_ = std::move(*parsed);
    const json::Value m = doc_->root();
    const auto format = m.find("format");
    if (!m.is_object() || !format || !schema::IsString(*format, kFormatV1)) {
      return Fail(Rule::kFormat, "not a llmpalooza composition");
    }
    if (has_data_) {
      return Fail(Rule::kFileSet, "a composition holds no data shards");
    }
    const auto version = m.find("format_version");
    const auto version_int = version ? version->integer() : std::nullopt;
    if (!version_int || (*version_int != 1 && *version_int != 2)) {
      return Fail(
          Rule::kUnsupportedVersion, "format_version is not one this build reads",
          version_int && *version_int >= 0 ? static_cast<std::uint64_t>(*version_int) : kNoItem);
    }
    out_.format_version_ = static_cast<std::uint32_t>(*version_int);
    if (!doc_->canonical()) {
      return Fail(Rule::kCanonical, "manifest.json is not in canonical form");
    }
    return {};
  }

  // As the artifact reader's (D-138), once the manifest's schema is known.
  Step CheckIdentity() {
    if (!doc_) {
      return Fail(Rule::kFormat, "manifest not loaded");
    }
    const json::Value m = doc_->root();
    if (legacy_) {
      out_.content_ = ContentDigestHex(m);
      if (out_.id_ != out_.content_ || !StableId(m)) {
        return Fail(Rule::kIdentity, "the composition is not a pre-D-138 one");
      }
      return {};
    }
    if (out_.id_ != StableId(m)) {
      return Fail(Rule::kIdentity, "the composition name is not its identity's digest");
    }
    out_.content_ = ContentDigestHex(m);
    if (expected_content_ && *expected_content_ != out_.content_) {
      return Fail(Rule::kIdentity, "the manifest is not the expected content");
    }
    const std::string record = ContentRecord(out_.content_);
    auto recorded = ReadFile(root_.get(), std::string(kContentRecord).c_str(), record.size(),
                             record.size(), kNoItem);
    if (!recorded) {
      return Fail(Rule::kIdentity, "content.sha256 is missing or not one digest");
    }
    if (*recorded != record) {
      return Fail(Rule::kIdentity, "content.sha256 does not record the manifest's digest");
    }
    return {};
  }

  Step CheckManifest() {
    if (!doc_) {
      return Fail(Rule::kFormat, "no manifest was read");
    }
    const json::Value m = doc_->root();
    if (auto ok = schema::Object(m,
                                 {"format", "format_version", "experimental", "model", "components",
                                  "source", "importer", "files"},
                                 {}, "composition keys");
        !ok) {
      return ok;
    }
    if (schema::Get(m, "experimental").kind() != json::Kind::kTrue) {
      return Fail(Rule::kSchema, "experimental must be true before D-018's gate");
    }
    const json::Value model = schema::Get(m, "model");
    if (auto ok = schema::Object(model, {"architecture"}, {}, "model keys"); !ok) {
      return ok;
    }
    auto arch =
        schema::Str(schema::Get(model, "architecture"), schema::IsName, "model.architecture");
    if (!arch) {
      return Pass(arch);
    }
    out_.architecture_ = std::string(*arch);
    const json::Value components = schema::Get(m, "components");
    if (auto ok = schema::List(components, 1, "components"); !ok) {
      return ok;
    }
    if (components.size() > kMaxComponents) {
      return Fail(Rule::kSchema, "more than 16 components");
    }
    for (std::size_t i = 0; i < components.size(); ++i) {
      const json::Value c = components.at(i);
      if (auto ok =
              schema::Object(c, {"role", "artifact", "architecture"}, {}, "component keys", i);
          !ok) {
        return ok;
      }
      auto role = schema::Str(schema::Get(c, "role"), IsRole, "component.role", i);
      if (!role) {
        return Pass(role);
      }
      auto id = schema::Str(schema::Get(c, "artifact"), schema::IsHex, "component.artifact", i);
      if (!id) {
        return Pass(id);
      }
      auto carch =
          schema::Str(schema::Get(c, "architecture"), schema::IsName, "component.architecture", i);
      if (!carch) {
        return Pass(carch);
      }
      if (!out_.components_.empty() && out_.components_.back().role >= *role) {
        return Fail(Rule::kCanonical, "components not in canonical order or duplicated", i);
      }
      out_.components_.push_back({.role = std::string(*role),
                                  .artifact = std::string(*id),
                                  .architecture = std::string(*carch)});
    }
    // A composition may keep nothing (a target and its drafter).
    const json::Value sources = schema::Get(m, "source");
    if (auto ok = schema::List(sources, 0, "source"); !ok) {
      return ok;
    }
    for (std::size_t i = 0; i < sources.size(); ++i) {
      const json::Value s = sources.at(i);
      if (auto ok = schema::Object(s, {"name", "bytes", "sha256"}, {}, "source keys", i); !ok) {
        return ok;
      }
      auto name = schema::Str(
          schema::Get(s, "name"),
          [&](std::string_view name) {
            return out_.format_version_ >= 2 ? schema::IsKeptName(name) : schema::IsFileName(name);
          },
          "source.name", i);
      if (!name) {
        return Pass(name);
      }
      auto bytes = schema::Int(schema::Get(s, "bytes"), 0, schema::kMaxInt, "source.bytes", i);
      if (!bytes) {
        return Pass(bytes);
      }
      auto sha = schema::Str(schema::Get(s, "sha256"), schema::IsHex, "source.sha256", i);
      if (!sha) {
        return Pass(sha);
      }
      if (!out_.sources_.empty() && out_.sources_.back().name >= *name) {
        return Fail(Rule::kCanonical, "source not in canonical order or duplicated", i);
      }
      out_.sources_.push_back({.name = std::string(*name),
                               .bytes = Bytes(*bytes),
                               .sha256 = schema::DigestFromHex(*sha).value_or(Digest{})});
    }
    if (auto ok = CheckImporter(schema::Get(m, "importer")); !ok) {
      return ok;
    }
    const json::Value files = schema::Get(m, "files");
    if (auto ok = schema::List(files, 0, "files"); !ok) {
      return ok;
    }
    for (std::size_t i = 0; i < files.size(); ++i) {
      const json::Value f = files.at(i);
      if (auto ok = schema::Object(f, {"path", "role", "bytes", "sha256"}, {}, "file keys", i);
          !ok) {
        return ok;
      }
      // spec.json, the one file outside meta/ (its path sorts last).
      const bool spec = schema::IsString(schema::Get(f, "role"), "spec");
      auto path =
          spec ? schema::Str(
                     schema::Get(f, "path"), [](std::string_view p) { return p == "spec.json"; },
                     "file.path", i)
               : schema::Str(
                     schema::Get(f, "path"),
                     [&](std::string_view path) {
                       return path.starts_with("meta/") &&
                              (out_.format_version_ >= 2 ? schema::IsKeptName(path.substr(5))
                                                         : schema::IsFileName(path.substr(5)));
                     },
                     "file.path", i);
      if (!path) {
        return Pass(path);
      }
      if (!spec && !schema::IsString(schema::Get(f, "role"), "source-metadata")) {
        return Fail(Rule::kPath, "a composition lists kept metadata only", i);
      }
      auto bytes = schema::Int(schema::Get(f, "bytes"), 0,
                               static_cast<std::int64_t>(spec ? kMaxSpecBytes : kMaxMetadataBytes),
                               "file.bytes", i);
      if (!bytes) {
        return Pass(bytes);
      }
      auto sha = schema::Str(schema::Get(f, "sha256"), schema::IsHex, "file.sha256", i);
      if (!sha) {
        return Pass(sha);
      }
      if (!listed_.empty() && listed_.back().path >= *path) {
        return Fail(Rule::kCanonical, "files not in canonical order or duplicated", i);
      }
      listed_.push_back({.path = std::string(*path),
                         .role = spec ? FileRole::kSpec : FileRole::kSourceMetadata,
                         .bytes = Bytes(*bytes),
                         .sha256 = schema::DigestFromHex(*sha).value_or(Digest{})});
    }
    return {};
  }

  Step CheckFiles() {
    std::vector<std::string> expected = {"manifest.json"};
    if (!legacy_) expected.emplace_back(kContentRecord);
    for (const ListedFile& f : listed_) {
      expected.push_back(f.path);
    }
    std::ranges::sort(expected);
    if (expected != present_) {
      return Fail(Rule::kFileSet, "files differ from the manifest's list");
    }
    // spec.json sorts after every meta/ path, so the kept files come first.
    const ListedFile* spec =
        !listed_.empty() && listed_.back().role == FileRole::kSpec ? &listed_.back() : nullptr;
    const std::size_t kept = listed_.size() - (spec != nullptr ? 1 : 0);
    if (out_.sources_.size() != kept) {
      return Fail(Rule::kFileSet, "every source is a kept file and every kept file a source");
    }
    std::uint64_t total = 0;
    for (std::size_t i = 0; i < kept; ++i) {
      const ListedFile& f = listed_[i];
      const std::string name = f.path.substr(5);
      // Both lists are sorted, and "meta/" is a common prefix.
      const Source& s = out_.sources_[i];
      if (s.name != name) {
        return Fail(Rule::kFileSet, "every source is a kept file and every kept file a source", i);
      }
      if (s.bytes != f.bytes || s.sha256 != f.sha256) {
        return Fail(Rule::kFileSet, "a kept file is not a verbatim copy of a recorded source", i);
      }
      total += f.bytes.value();
      if (total > kMaxMetadataTotal) {
        return Fail(Rule::kFileSize, "kept metadata exceeds its total cap", i);
      }
      FileDescriptor role_dir;
      int dir = meta_.get();
      std::string leaf = name;
      if (const auto slash = name.find('/'); slash != std::string::npos) {
        role_dir = FileDescriptor(::openat(dir, name.substr(0, slash).c_str(),
                                           O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
        if (!role_dir.valid())
          return Fail(Rule::kFileType, "unreadable metadata role directory", i);
        dir = role_dir.get();
        leaf = name.substr(slash + 1);
      }
      auto data = ReadFile(dir, leaf.c_str(), f.bytes.value(), kMaxMetadataBytes, i);
      if (!data) {
        return Pass(data);
      }
      if (base::Sha256().Update(*data).Finish() != f.sha256) {
        return Fail(Rule::kHash, "a kept file's digest differs from the manifest", i);
      }
      out_.kept_.push_back({.name = name, .bytes = std::move(*data)});
    }
    return spec != nullptr ? ReadSpec(*spec, kept) : Step{};
  }

  // v1's spec.json, as an artifact's (artifact.cc ReadSpec).
  Step ReadSpec(const ListedFile& f, std::size_t item) {
    auto data = ReadFile(root_.get(), "spec.json", f.bytes.value(), kMaxSpecBytes, item);
    if (!data) {
      return Pass(data);
    }
    if (base::Sha256().Update(*data).Finish() != f.sha256) {
      return Fail(Rule::kHash, "spec.json differs from its manifest digest", item);
    }
    auto parsed = json::Parse(*data);
    if (!parsed) {
      return Pass(parsed);
    }
    if (!parsed->canonical()) {
      return Fail(Rule::kCanonical, "spec.json is not in canonical form", item);
    }
    if (!parsed->root().is_object()) {
      return Fail(Rule::kSchema, "spec.json is not an object", item);
    }
    out_.spec_json_ = std::move(*data);
    return {};
  }

  // v1's importer, as an artifact's without its mapping (importer_schema.h).
  Step CheckImporter(json::Value importer) {
    auto converter = schema::ReadImporter(importer, false);
    if (!converter) {
      return Pass(converter);
    }
    out_.converter_ = std::move(*converter);
    return {};
  }

  std::filesystem::path root_path_;
  std::optional<std::string> expected_id_;
  std::optional<std::string> expected_content_;
  bool legacy_ = false;
  FileDescriptor root_;
  FileDescriptor meta_;
  std::vector<std::string> present_;
  bool has_data_ = false;
  std::string bytes_;
  std::optional<json::Document> doc_;
  std::vector<ListedFile> listed_;
  Composition out_;
};

std::expected<Composition, Error> OpenComposition(
    const std::filesystem::path& root, const std::optional<std::string>& expected_id,
    const std::optional<std::string>& expected_content) {
  return CompositionOpener(root, expected_id, expected_content).Run();
}

std::expected<Composition, Error> OpenLegacyComposition(const std::filesystem::path& root) {
  return CompositionOpener(root, std::nullopt, std::nullopt, true).Run();
}

}  // namespace llmp::artifact
