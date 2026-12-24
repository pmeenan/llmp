// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The checks follow docs/experiments/artifact-layout/layout.py's _verify
// with deep=False, in its order, so that a malformed v0 artifact fails the
// same rule here as in the prototype (the oracle, D-056). Comments name the
// prototype's function where the correspondence is not obvious. v1 (D-113)
// takes the same steps with its own manifest, descriptors and spec
// document; it has no prototype, and its own tests are the oracle.

#include "artifact/artifact.h"

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

#include "artifact/error.h"
#include "artifact/external_table.h"
#include "artifact/format_json.h"
#include "artifact/identity.h"
#include "artifact/importer_schema.h"
#include "artifact/json.h"
#include "artifact/layout.h"
#include "artifact/schema.h"
#include "base/bytes.h"
#include "base/check.h"
#include "base/sha256.h"
#include "format/layout.h"
#include "format/part_slicer.h"
#include "format/tensor_format.h"
#include "platform/direct_io.h"
#include "platform/files.h"

namespace llmp::artifact {
std::string CellRecord::Name() const {
  std::string name = layer ? "layer." + std::to_string(*layer) + "." : "";
  name += kind;
  if (band) name += ".b" + std::to_string(*band);
  if (expert_half) name += ".e" + std::to_string(*expert_half);
  return name;
}
std::expected<void, std::string> Artifact::RequireCells(std::string_view mask) const {
  if (mask.size() != coverage_.size() || mask.find_first_not_of("01") != std::string_view::npos)
    return std::unexpected("invalid cell closure");
  for (std::size_t i = 0; i < mask.size(); ++i)
    if (mask[i] == '1' && !Covered(i))
      return std::unexpected("missing cell " + cells_[i].Name() + " shard " + std::to_string(i) +
                             " (" + layout_.shards[i].path + ")");
  return {};
}

std::expected<void, Error> CheckPairAgreement(const ArtifactPartition& a,
                                              const ArtifactPartition& b) {
  if (!schema::IsHex(a.base_model_id) || !schema::IsHex(a.assignment_sha256) ||
      a.base_model_id != b.base_model_id || a.assignment_sha256 != b.assignment_sha256 ||
      a.world_size != b.world_size || a.rank >= a.world_size || b.rank >= b.world_size ||
      a.rank == b.rank)
    return std::unexpected(Error{.rule = Rule::kIdentity, .reason = "partition mismatch"});
  return {};
}

FileDescriptor& FileDescriptor::operator=(FileDescriptor&& other) noexcept {
  if (this != &other) {
    if (fd_ >= 0) {
      ::close(fd_);
    }
    fd_ = std::exchange(other.fd_, -1);
  }
  return *this;
}

FileDescriptor::~FileDescriptor() {
  if (fd_ >= 0) {
    ::close(fd_);
  }
}

namespace {

using schema::Fail;
using Item = std::uint64_t;

constexpr std::string_view kManifestFormatV1 = "llmp-artifact";
constexpr std::string_view kIndexFormatV1 = "llmp-index";
constexpr std::string_view kShardPrefixV1 =
    R"({"__metadata__":{"format":"llmp-shard","format_version":"1"})";
constexpr std::uint64_t kSaturated = std::numeric_limits<std::uint64_t>::max();
constexpr std::size_t kReadPiece = std::size_t{1} << 20U;

std::uint64_t SatAdd(std::uint64_t a, std::uint64_t b) {
  std::uint64_t out = 0;
  return __builtin_add_overflow(a, b, &out) ? kSaturated : out;
}

// Rounded up to a multiple of `unit`, or saturated.
std::uint64_t AlignUp(std::uint64_t n, std::uint64_t unit) {
  const std::uint64_t padded = SatAdd(n, unit - 1);
  return padded == kSaturated ? kSaturated : padded / unit * unit;
}

Digest Sha256Of(std::string_view bytes) { return base::Sha256().Update(bytes).Finish(); }

std::uint64_t Chunks(std::uint64_t stored) {
  return (stored / kChunkBytes) + (stored % kChunkBytes != 0 ? 1 : 0);
}

template <typename T>
std::unexpected<Error> Pass(const std::expected<T, Error>& failed) {
  return std::unexpected(failed.error());
}

// Opens `name` beneath dir without following a link or opening a non-regular
// object for I/O, even if the name changes; kFileType unless it is regular. Hard links
// are the filesystem's business (a deduplicated store, D-056 as amended on
// 2026-10-09).
std::expected<FileDescriptor, Error> OpenRegular(int dir, const char* name, struct stat& status,
                                                 Item item) {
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
  FileDescriptor fd(*opened);
  if (::fstat(fd.get(), &status) != 0) {
    return Fail(Rule::kIo, "fstat failed", item);
  }
  if (!S_ISREG(status.st_mode)) {
    return Fail(Rule::kFileType, "not a regular file", item);
  }
  return fd;
}

// Reads length bytes at offset; fewer only at the end of the file.
std::expected<std::size_t, Error> ReadAt(int fd, std::uint64_t offset, std::span<char> out,
                                         Item item) {
  std::size_t done = 0;
  while (done < out.size()) {
    const ssize_t n =
        ::pread(fd, out.data() + done, out.size() - done, static_cast<off_t>(offset + done));
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      return Fail(Rule::kIo, "read failed", item);
    }
    if (n == 0) {
      break;
    }
    done += static_cast<std::size_t>(n);
  }
  return done;
}

// A whole document of at most `limit` bytes (layout.py _read_doc): larger
// is kFileSize, whatever the file claims.
std::expected<std::string, Error> ReadDocument(int dir, const char* name,
                                               std::optional<std::uint64_t> size,
                                               std::uint64_t limit, Item item) {
  if (size && *size > limit) {
    return Fail(Rule::kFileSize, "document larger than its cap", item);
  }
  struct stat status{};
  auto fd = OpenRegular(dir, name, status, item);
  if (!fd) {
    return Pass(fd);
  }
  if (size && std::cmp_not_equal(status.st_size, *size)) {
    return Fail(Rule::kFileSize, "size differs from the manifest", item);
  }
  std::string data;
  std::size_t have = 0;
  while (true) {
    const std::size_t want = std::min<std::uint64_t>(limit + 1 - have, kReadPiece);
    data.resize(have + want);
    auto n = ReadAt(fd->get(), have, std::span(data).subspan(have, want), item);
    if (!n) {
      return Pass(n);
    }
    have += *n;
    data.resize(have);
    if (have > limit) {
      return Fail(Rule::kFileSize, "document larger than its cap", item);
    }
    if (*n < want) {
      return data;
    }
  }
}

// The names in a directory, through a fresh open of it (so the caller's
// descriptor keeps its own position).
std::expected<std::vector<std::string>, Error> ListNames(int dir, std::size_t& budget, Item item) {
  const int fresh = ::openat(dir, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (fresh < 0) {
    return Fail(Rule::kFileType, "unreadable directory", item);
  }
  DIR* stream = ::fdopendir(fresh);
  if (stream == nullptr) {
    ::close(fresh);
    return Fail(Rule::kFileType, "unreadable directory", item);
  }
  std::vector<std::string> names;
  std::expected<std::vector<std::string>, Error> result;
  while (true) {
    errno = 0;
    const dirent* entry = ::readdir(stream);  // NOLINT(concurrency-mt-unsafe): own stream
    if (entry == nullptr) {
      if (errno != 0) {
        result = Fail(Rule::kFileType, "unreadable directory", item);
      }
      break;
    }
    const std::string_view name = entry->d_name;
    if (name == "." || name == "..") {
      continue;
    }
    if (budget == 0) {
      result = Fail(Rule::kFileSet, "more directory entries than any manifest lists", item);
      break;
    }
    --budget;
    names.emplace_back(name);
  }
  ::closedir(stream);
  if (!result) {
    return result;
  }
  std::ranges::sort(names);
  return names;
}

struct Span {
  std::uint32_t group = 0;
  std::uint64_t offset = 0;
  std::uint64_t bytes = 0;
  std::uint64_t readable = 0;
  std::string name;
  ContainerView view;
};

bool SpanLess(const Span& a, const Span& b) {
  return std::tie(a.group, a.offset, a.bytes, a.readable, a.name) <
         std::tie(b.group, b.offset, b.bytes, b.readable, b.name);
}

}  // namespace

class Opener {
 public:
  Opener(std::filesystem::path root, OpenOptions options, bool legacy = false)
      : root_path_(std::move(root)), options_(std::move(options)), legacy_(legacy) {}

  std::expected<Artifact, Error> Run() {
    for (auto step :
         {&Opener::OpenRoot, &Opener::Walk, &Opener::ReadManifest, &Opener::CheckManifest,
          &Opener::CheckIdentity, &Opener::CheckFileSet, &Opener::CheckMetadata, &Opener::ReadSpec,
          &Opener::ReadIndex, &Opener::CheckIndex, &Opener::CheckShards}) {
      if (auto ok = (this->*step)(); !ok) {
        return std::unexpected(ok.error());
      }
    }
    Finish();
    if (!options_.activation && (!options_.selected.empty() || !options_.local_slices.empty()))
      return Fail(Rule::kSchema, "cell selection requires a resolved assignment");
    if (!options_.physical && !artifact_.cells_.empty()) {
      if (auto ok = Project(); !ok) return std::unexpected(ok.error());
    }
    if (options_.activation) {
      if (options_.physical || artifact_.partition_ || artifact_.cells_.empty() ||
          !artifact_.RequireCells(options_.selected) || options_.activation->world_size != 2 ||
          options_.activation->rank >= 2 || options_.activation->base_model_id != artifact_.id_)
        return Fail(Rule::kSchema, "invalid activation");
      artifact_.partition_ = std::move(options_.activation);
      artifact_.selected_ = std::move(options_.selected);
      for (auto& a : artifact_.expert_arrays_) {
        auto selected = [&](std::uint32_t e) {
          return artifact_.Selected(artifact_.layout_.groups[a.first_group + e].shard);
        };
        auto first = std::uint32_t{0};
        while (first < a.count && !selected(first)) ++first;
        if (first == a.count) continue;
        auto end = first;
        while (end < a.count && selected(end)) ++end;
        if (end - first == a.count) continue;
        if (end - first != a.count / 2 || first != artifact_.partition_->rank * (a.count / 2) ||
            a.count % 2 || a.slice)
          return Fail(Rule::kSchema, "invalid expert ownership");
        a.first_group += first;
        a.first_expert = first;
        a.count = end - first;
        if (!a.slices.empty()) {
          a.slices.erase(a.slices.begin(), a.slices.begin() + first);
          a.slices.resize(a.count);
        }
      }
    }
    return std::move(artifact_);
  }

 private:
  using Step = std::expected<void, Error>;

  // --- the directory (layout.py _verify's root check and _walk)

  Step OpenRoot() {
    std::filesystem::path root = root_path_;
    while (root.has_relative_path() && !root.has_filename()) {
      root = root.parent_path();  // "a/b/" names b
    }
    artifact_.id_ = options_.expected_id ? *options_.expected_id : root.filename().string();
    // The root may be a link (an artifact kept on another drive, D-056 as
    // amended on 2026-10-09); nothing inside it may be.
    artifact_.root_ = FileDescriptor(::open(root.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
    if (!artifact_.root_.valid()) {
      return Fail(Rule::kFileType, "the artifact root must be a directory");
    }
    struct stat status{};
    if (::fstat(artifact_.root_.get(), &status) != 0) {
      return Fail(Rule::kIo, "fstat failed");
    }
    return {};
  }

  // Every entry of one directory: links are refused, directories are
  // returned, regular files are recorded as present.
  std::expected<std::vector<std::string>, Error> Scan(int dir, std::string_view prefix) {
    auto names = ListNames(dir, budget_, kNoItem);
    if (!names) {
      return Pass(names);
    }
    std::vector<std::string> dirs;
    for (const std::string& name : *names) {
      struct stat status{};
      if (::fstatat(dir, name.c_str(), &status, AT_SYMLINK_NOFOLLOW) != 0) {
        return Fail(Rule::kFileType, "unreadable directory entry");
      }
      if (S_ISLNK(status.st_mode)) {
        return Fail(Rule::kFileType, "a symbolic link in the artifact");
      }
      if (S_ISDIR(status.st_mode)) {
        dirs.push_back(name);
        continue;
      }
      if (!S_ISREG(status.st_mode)) {
        return Fail(Rule::kFileType, "not a regular file");
      }
      present_.push_back(std::string(prefix) + name);
    }
    return dirs;
  }

  Step Walk() {
    auto dirs = Scan(artifact_.root_.get(), "");
    if (!dirs) {
      return Pass(dirs);
    }
    for (const std::string& d : *dirs) {
      if (d != "data" && d != "meta") {
        return Fail(Rule::kFileSet, "an unexpected directory");
      }
    }
    for (const std::string& d : *dirs) {
      FileDescriptor fd(::openat(artifact_.root_.get(), d.c_str(),
                                 O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
      if (!fd.valid()) {
        return Fail(Rule::kFileType, "unreadable directory");
      }
      auto nested = Scan(fd.get(), d + "/");
      if (!nested) {
        return Pass(nested);
      }
      if (!nested->empty()) {
        return Fail(Rule::kFileSet, "an unexpected directory");
      }
      (d == "data" ? data_ : meta_) = std::move(fd);
    }
    std::ranges::sort(present_);
    return {};
  }

  // --- manifest.json (layout.py _verify and _check_manifest)

  Step ReadManifest() {
    auto bytes = ReadDocument(artifact_.root_.get(), "manifest.json", std::nullopt,
                              kMaxManifestBytes, kNoItem);
    if (!bytes) {
      return Pass(bytes);
    }
    manifest_bytes_ = std::move(*bytes);
    auto parsed = json::Parse(manifest_bytes_, true);
    if (!parsed) {
      return Pass(parsed);
    }
    manifest_ = std::move(*parsed);
    const json::Value m = manifest_.root();
    const auto format = m.find("format");
    if (!m.is_object() || !format || !schema::IsString(*format, kManifestFormatV1)) {
      return Fail(Rule::kFormat, "not a llmpalooza artifact");
    }
    const auto version = m.find("format_version");
    if (!version || !schema::IsInt(*version, 1)) {
      // A later version needs a later runtime, an earlier one a re-import;
      // the item says which version was found.
      const auto found = version ? version->integer() : std::nullopt;
      return Fail(Rule::kUnsupportedVersion, "format_version is not one this build reads",
                  found && *found >= 0 ? static_cast<Item>(*found) : kNoItem);
    }
    artifact_.format_version_ = 1;
    const auto layout = m.find("layout");
    if (!layout || !IsProfile(*layout)) {
      return Fail(Rule::kUnsupportedProfile, "layout is not spark v1; re-import required");
    }
    if (!manifest_.canonical()) {
      return Fail(Rule::kCanonical, "manifest.json is not in canonical form");
    }
    return {};
  }

  // The name is the identity's digest and content.sha256 records the
  // manifest's content digest (D-138), once the manifest's schema is known.
  Step CheckIdentity() {
    const json::Value m = manifest_.root();
    if (legacy_) {
      // Reseal's input: named by the content digest, carrying an identity,
      // and no content record yet (reseal writes one only in its staged copy).
      artifact_.content_ = ContentDigestHex(m);
      if (artifact_.id_ != artifact_.content_ || !StableId(m)) {
        return Fail(Rule::kIdentity, "the artifact is not a pre-D-138 one");
      }
      return {};
    }
    if (m.find("partition")) {
      auto identity = ReadIdentityPartition(m);
      if (!identity) return Fail(Rule::kIdentity, "invalid partition identity");
      auto& p = artifact_.partition_.emplace();
      static_cast<IdentityPartition&>(p) = *identity;
      auto assignment = schema::Get(schema::Get(m, "partition"), "assignment");
      if (!schema::Object(assignment, {"choices", "devices", "plan"}, {}, "assignment"))
        return Fail(Rule::kSchema, "invalid assignment");
      auto choices = schema::Get(assignment, "choices"),
           devices = schema::Get(assignment, "devices");
      if (!schema::List(choices, 1, "choices") || !schema::List(devices, 2, "devices") ||
          devices.size() != p.world_size ||
          !schema::Str(schema::Get(assignment, "plan"), schema::IsHex, "plan"))
        return Fail(Rule::kSchema, "partition topology");
      std::set<std::uint32_t> ids;
      for (std::size_t j = 0; j < devices.size(); ++j) {
        auto id = schema::Int(devices.at(j), 0, UINT32_MAX, "device");
        if (!id || !ids.insert(static_cast<std::uint32_t>(*id)).second)
          return Fail(Rule::kSchema, "partition device");
      }
      for (std::size_t j = 0; j < choices.size(); ++j) {
        auto c = choices.at(j);
        if (!schema::Object(c, {"component", "option", "devices"}, {}, "choice"))
          return Fail(Rule::kSchema, "partition choice");
        auto component = schema::Int(schema::Get(c, "component"), 0, UINT16_MAX, "component"),
             option = schema::Int(schema::Get(c, "option"), 0, UINT8_MAX, "option");
        auto list = schema::Get(c, "devices");
        if (!component || !option || !schema::List(list, 1, "devices") ||
            (!p.choices.empty() && p.choices.back().component >= *component))
          return Fail(Rule::kSchema, "partition choice");
        auto& choice = p.choices.emplace_back();
        choice.component = static_cast<std::uint16_t>(*component);
        choice.option = static_cast<std::uint8_t>(*option);
        for (std::size_t k = 0; k < list.size(); ++k) {
          auto id = schema::Int(list.at(k), 0, UINT32_MAX, "device");
          if (!id || !ids.contains(static_cast<std::uint32_t>(*id)) ||
              std::ranges::contains(choice.devices, *id))
            return Fail(Rule::kSchema, "partition choice device");
          choice.devices.push_back(static_cast<std::uint32_t>(*id));
        }
      }
    }
    if ((artifact_.partition_ ||
         (manifest_.root().find("coverage") && artifact_.id_ == ContentDigestHex(m))) &&
        !options_.expected_id) {
      if (artifact_.id_ != ContentDigestHex(m))
        return Fail(Rule::kIdentity, "rank directory digest");
      artifact_.id_ = *StableId(m);
    }
    if (artifact_.id_ != StableId(m)) {
      return Fail(Rule::kIdentity, "the artifact name is not its identity's digest");
    }
    artifact_.content_ = ContentDigestHex(m);
    if (options_.expected_content && *options_.expected_content != artifact_.content_) {
      return Fail(Rule::kIdentity, "the manifest is not the expected content");
    }
    // The recorded version: exactly the record of this manifest's digest.
    const std::string record = ContentRecord(artifact_.content_);
    auto recorded = ReadDocument(artifact_.root_.get(), std::string(kContentRecord).c_str(),
                                 record.size(), record.size(), kNoItem);
    if (!recorded) {
      return Fail(Rule::kIdentity, "content.sha256 is missing or not one digest");
    }
    if (*recorded != record) {
      return Fail(Rule::kIdentity, "content.sha256 does not record the manifest's digest");
    }
    return {};
  }

  static bool IsProfile(json::Value v) {
    if (!v.is_object() || v.size() != 7) {
      return false;
    }
    const auto get = [&](std::string_view key) { return v.find(key); };
    const auto profile = get("profile");
    const auto version = get("profile_version");
    const auto file_alignment = get("file_alignment");
    const auto chunk = get("chunk_bytes");
    const auto member = get("member_alignment");
    const auto container = get("container");
    const auto order = get("byte_order");
    return profile && schema::IsString(*profile, "spark") && version &&
           schema::IsInt(*version, 1) && file_alignment &&
           schema::IsInt(*file_alignment, static_cast<std::int64_t>(kFileAlignment)) && chunk &&
           schema::IsInt(*chunk, static_cast<std::int64_t>(kChunkBytes)) && member &&
           schema::IsInt(*member, static_cast<std::int64_t>(kMemberAlignment)) && container &&
           schema::IsString(*container, "safetensors") && order &&
           schema::IsString(*order, "little");
  }

  Step CheckManifest() {
    const json::Value m = manifest_.root();
    if (auto ok = schema::Object(m,
                                 {"format", "format_version", "experimental", "layout", "model",
                                  "source", "transformations", "importer", "files"},
                                 {"partition", "coverage"}, "manifest keys");
        !ok) {
      return ok;
    }
    if (schema::Get(m, "experimental").kind() != json::Kind::kTrue) {
      return Fail(Rule::kSchema, "experimental must be true before D-018's gate");
    }
    if (auto ok = CheckModel(schema::Get(m, "model")); !ok) {
      return ok;
    }
    if (auto ok = CheckSources(schema::Get(m, "source")); !ok) {
      return ok;
    }
    if (auto ok = CheckTransformations(schema::Get(m, "transformations")); !ok) {
      return ok;
    }
    if (auto ok = CheckImporter(schema::Get(m, "importer")); !ok) {
      return ok;
    }
    if (auto ok = CheckFiles(schema::Get(m, "files")); !ok) return ok;
    if (auto mask = m.find("coverage")) {
      if (m.find("partition") || !mask->is_string() || mask->string().empty() ||
          mask->string().find_first_not_of("01") != std::string_view::npos ||
          std::cmp_not_equal(
              mask->string().size(),
              std::ranges::count(artifact_.files_, FileRole::kShard, &ListedFile::role)))
        return Fail(Rule::kSchema, "invalid cell coverage");
      artifact_.coverage_ = mask->string();
    }
    return {};
  }

  // v1's importer: what made the artifact (importer_schema.h), with the
  // architecture mapping it ran.
  Step CheckImporter(json::Value importer) {
    auto converter = schema::ReadImporter(importer, true);
    if (!converter) {
      return Pass(converter);
    }
    artifact_.converter_ = std::move(*converter);
    return {};
  }

  Step CheckModel(json::Value model) {
    if (auto ok =
            schema::Object(model, {"architecture", "container", "expert_count"}, {}, "model keys");
        !ok) {
      return ok;
    }
    auto arch =
        schema::Str(schema::Get(model, "architecture"), schema::IsName, "model.architecture");
    if (!arch) {
      return Pass(arch);
    }
    auto container =
        schema::Str(schema::Get(model, "container"), schema::IsContainerName, "model.container");
    if (!container) {
      return Pass(container);
    }
    auto experts = schema::Int(schema::Get(model, "expert_count"), 0,
                               static_cast<std::int64_t>(kMaxExperts), "model.expert_count");
    if (!experts) {
      return Pass(experts);
    }
    artifact_.model_.architecture = std::string(*arch);
    artifact_.model_.container = std::string(*container);
    artifact_.model_.expert_count = static_cast<std::uint32_t>(*experts);
    return {};
  }

  Step CheckSources(json::Value sources) {
    if (auto ok = schema::List(sources, 1, "source"); !ok) {
      return ok;
    }
    for (std::size_t i = 0; i < sources.size(); ++i) {
      const json::Value s = sources.at(i);
      if (auto ok = schema::Object(s, {"name", "bytes", "sha256"}, {}, "source keys", i); !ok) {
        return ok;
      }
      auto name = schema::Str(schema::Get(s, "name"), schema::IsKeptName, "source.name", i);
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
      artifact_.sources_.push_back({.name = std::string(*name),
                                    .bytes = Bytes(*bytes),
                                    .sha256 = schema::DigestFromHex(*sha).value_or(Digest{})});
    }
    for (std::size_t i = 1; i < artifact_.sources_.size(); ++i) {
      if (artifact_.sources_[i - 1].name >= artifact_.sources_[i].name) {
        return Fail(Rule::kCanonical, "source not in canonical order or duplicated", i);
      }
    }
    return {};
  }

  Step CheckTransformations(json::Value list) {
    if (auto ok = schema::List(list, 0, "transformations"); !ok) {
      return ok;
    }
    for (std::size_t i = 0; i < list.size(); ++i) {
      const json::Value t = list.at(i);
      const auto kind = t.is_object() ? t.find("kind") : std::nullopt;
      const std::string_view k = kind && kind->is_string() ? kind->string() : "";
      if (k == "dedupe-identical") {
        if (auto ok = schema::Object(t, {"kind", "resource", "role", "sha256"}, {},
                                     "transformation keys", i);
            !ok) {
          return ok;
        }
        auto resource =
            schema::Str(schema::Get(t, "resource"), schema::IsName, "transformation.resource", i);
        if (!resource) {
          return Pass(resource);
        }
        auto role = schema::Str(schema::Get(t, "role"), schema::IsName, "transformation.role", i);
        if (!role) {
          return Pass(role);
        }
        auto sha = schema::Str(schema::Get(t, "sha256"), schema::IsHex, "transformation.sha256", i);
        if (!sha) {
          return Pass(sha);
        }
        dedupes_.emplace_back(*resource, *role);
      } else if (k == "expert-slice") {
        if (auto ok = schema::Object(t, {"kind", "tensor", "count"}, {}, "transformation keys", i);
            !ok) {
          return ok;
        }
        auto tensor =
            schema::Str(schema::Get(t, "tensor"), schema::IsName, "transformation.tensor", i);
        if (!tensor) {
          return Pass(tensor);
        }
        auto count = schema::Int(schema::Get(t, "count"), 1, static_cast<std::int64_t>(kMaxExperts),
                                 "transformation.count", i);
        if (!count) {
          return Pass(count);
        }
        slices_.emplace_back(*tensor, *count);
      } else if (k == "fold" || k == "source-fold" || k == "relayout") {
        if (auto ok = CheckApplied(t, k != "relayout", i, k == "source-fold"); !ok) {
          return ok;
        }
      } else if (k == "transcode") {
        if (auto ok = CheckTranscode(t, i); !ok) {
          return ok;
        }
      } else {
        return Fail(Rule::kSchema, "unknown transformation kind", i);
      }
    }
    // Canonical order: by each element's canonical JSON (layout.py _canon_key).
    std::string previous;
    std::string current;
    for (std::size_t i = 0; i < list.size(); ++i) {
      current.clear();
      json::Serialize(list.at(i), current);
      if (i > 0 && previous >= current) {
        return Fail(Rule::kCanonical, "transformations not in canonical order or duplicated", i);
      }
      std::swap(previous, current);
    }
    return {};
  }

  // v1's `fold` / `source-fold` {kind, fold, tensors} and
  // `relayout` {kind, from, tensors}:
  // a fold catalog name, or the layout the tensors were relaid out from,
  // and the tensors (resource and expert array names, sorted, at least
  // one). Each fold and each `from` once. The tensors are resolved against
  // the index once it is read (CheckTransformationsMatch).
  Step CheckApplied(json::Value t, bool fold, Item i, bool source_fold = false) {
    auto& folds = source_fold ? applied_source_folds_ : applied_folds_;
    if (auto ok =
            fold ? schema::Object(t, {"kind", "fold", "tensors"}, {}, "transformation keys", i)
                 : schema::Object(t, {"kind", "from", "tensors"}, {}, "transformation keys", i);
        !ok) {
      return ok;
    }
    std::string_view name;
    format::Layout from = format::Layout::kDense;
    if (fold) {
      auto n = schema::Str(schema::Get(t, "fold"), schema::IsFoldName, "transformation.fold", i);
      if (!n) {
        return Pass(n);
      }
      name = *n;
      if (std::ranges::contains(folds, name, &Applied::name)) {
        return Fail(Rule::kSchema, "a fold recorded twice", i);
      }
    } else {
      const json::Value f = schema::Get(t, "from");
      const auto layout = f.is_string() ? format::LayoutByName(f.string()) : std::nullopt;
      if (!layout) {
        return Fail(Rule::kSchema, "transformation.from is not a layout", i);
      }
      from = *layout;
      if (std::ranges::contains(applied_relayouts_, from, &Applied::from)) {
        return Fail(Rule::kSchema, "a relayout's source layout recorded twice", i);
      }
    }
    const json::Value tensors = schema::Get(t, "tensors");
    if (auto ok = schema::List(tensors, 1, "transformation.tensors", i); !ok) {
      return ok;
    }
    applied_tensors_ += tensors.size();
    if (applied_tensors_ > kMaxEntries) {
      return Fail(Rule::kBounds, "more tensors in folds and relayouts than the cap", i);
    }
    Applied out{.name = name, .from = from, .tensors = {}};
    for (std::size_t k = 0; k < tensors.size(); ++k) {
      auto tensor = schema::Str(tensors.at(k), schema::IsName, "transformation.tensors", i);
      if (!tensor) {
        return Pass(tensor);
      }
      if (!out.tensors.empty() && out.tensors.back() >= *tensor) {
        return Fail(Rule::kCanonical, "a transformation's tensors not sorted or duplicated", i);
      }
      out.tensors.push_back(*tensor);
    }
    (fold ? folds : applied_relayouts_).push_back(std::move(out));
    return {};
  }

  // v1's opt-in `transcode` {kind, from, to, tensors} (D-108 Clause 4):
  // source and target encodings and the transcoded resource names, sorted,
  // at least one. Each (from, to) pair once.
  Step CheckTranscode(json::Value t, Item i) {
    if (auto ok =
            schema::Object(t, {"kind", "from", "to", "tensors"}, {}, "transformation keys", i);
        !ok) {
      return ok;
    }
    const json::Value f = schema::Get(t, "from");
    const json::Value to = schema::Get(t, "to");
    const auto from_enc = f.is_string() ? format::EncodingByName(f.string()) : std::nullopt;
    const auto to_enc = to.is_string() ? format::EncodingByName(to.string()) : std::nullopt;
    if (!from_enc || !to_enc || *from_enc == *to_enc || format::Info(*from_enc).quantized ||
        !format::Info(*to_enc).quantized) {
      return Fail(Rule::kSchema, "transformation.from/to is not a valid float-to-quant transcode",
                  i);
    }
    if (std::ranges::any_of(applied_transcodes_, [&](const AppliedTranscode& e) {
          return e.from == *from_enc && e.to == *to_enc;
        })) {
      return Fail(Rule::kSchema, "a transcode's (from, to) pair recorded twice", i);
    }
    const json::Value tensors = schema::Get(t, "tensors");
    if (auto ok = schema::List(tensors, 1, "transformation.tensors", i); !ok) {
      return ok;
    }
    applied_tensors_ += tensors.size();
    if (applied_tensors_ > kMaxEntries) {
      return Fail(Rule::kBounds, "more tensors in folds, relayouts and transcodes than the cap", i);
    }
    AppliedTranscode out{.from = *from_enc, .to = *to_enc, .tensors = {}};
    for (std::size_t k = 0; k < tensors.size(); ++k) {
      auto tensor = schema::Str(tensors.at(k), schema::IsName, "transformation.tensors", i);
      if (!tensor) {
        return Pass(tensor);
      }
      if (!out.tensors.empty() && out.tensors.back() >= *tensor) {
        return Fail(Rule::kCanonical, "a transformation's tensors not sorted or duplicated", i);
      }
      out.tensors.push_back(*tensor);
    }
    applied_transcodes_.push_back(std::move(out));
    return {};
  }

  Step CheckFiles(json::Value list) {
    if (auto ok = schema::List(list, 2, "files"); !ok) {
      return ok;
    }
    for (std::size_t i = 0; i < list.size(); ++i) {
      const json::Value f = list.at(i);
      if (auto ok = schema::Object(f, {"path", "role", "bytes", "sha256"}, {}, "file keys", i);
          !ok) {
        return ok;
      }
      auto path = schema::Str(schema::Get(f, "path"), schema::AnyString, "file.path", i);
      if (!path) {
        return Pass(path);
      }
      auto role = schema::Str(schema::Get(f, "role"), schema::AnyString, "file.role", i);
      if (!role) {
        return Pass(role);
      }
      FileRole kind = FileRole::kIndex;
      bool fits = false;
      if (*role == "index") {
        fits = *path == "index.json";
      } else if (*role == "shard") {
        kind = FileRole::kShard;
        fits = schema::IsShardPath(*path);
      } else if (*role == "source-metadata") {
        kind = FileRole::kSourceMetadata;
        fits = schema::IsMetaPath(*path);
      } else if (*role == "spec") {
        kind = FileRole::kSpec;
        fits = *path == "spec.json";
      }
      if (!fits) {
        return Fail(Rule::kPath, "a listed path does not fit its role", i);
      }
      auto bytes = schema::Int(schema::Get(f, "bytes"), 0, schema::kMaxInt, "file.bytes", i);
      if (!bytes) {
        return Pass(bytes);
      }
      auto sha = schema::Str(schema::Get(f, "sha256"), schema::IsHex, "file.sha256", i);
      if (!sha) {
        return Pass(sha);
      }
      artifact_.files_.push_back({.path = std::string(*path),
                                  .role = kind,
                                  .bytes = Bytes(*bytes),
                                  .sha256 = schema::DigestFromHex(*sha).value_or(Digest{})});
    }
    const auto& files = artifact_.files_;
    for (std::size_t i = 1; i < files.size(); ++i) {
      if (files[i - 1].path >= files[i].path) {
        return Fail(Rule::kCanonical, "files not in canonical order or duplicated", i);
      }
    }
    if (std::ranges::count(files, FileRole::kIndex, &ListedFile::role) != 1) {
      return Fail(Rule::kFileSet, "exactly one index.json is required");
    }
    return {};
  }

  const ListedFile* FindFile(std::string_view path) const {
    const auto& files = artifact_.files_;
    const auto found = std::ranges::lower_bound(files, path, {}, &ListedFile::path);
    return found != files.end() && found->path == path ? &*found : nullptr;
  }

  // --- the listed files against what is there

  Step CheckFileSet() {
    std::vector<std::string> listed;
    listed.reserve(artifact_.files_.size() + 1);
    std::size_t shard = 0;
    auto absent = [&](const ListedFile& f) {
      return f.role == FileRole::kShard && !artifact_.coverage_.empty() &&
             artifact_.coverage_[shard++] == '0';
    };
    for (const ListedFile& f : artifact_.files_) {
      if (absent(f)) continue;
      listed.push_back(f.path);
    }
    listed.emplace_back("manifest.json");
    if (!legacy_) listed.emplace_back(kContentRecord);
    std::ranges::sort(listed);
    if (listed != present_) {
      return Fail(Rule::kFileSet, "files present and listed differ");
    }
    shard = 0;
    // Sizes first: nothing below trusts a declared length.
    for (std::size_t i = 0; i < artifact_.files_.size(); ++i) {
      const ListedFile& f = artifact_.files_[i];
      if (absent(f)) continue;
      // Through the directories the walk opened, never re-resolving a path.
      int dir = artifact_.root_.get();
      std::string_view name = f.path;
      if (name.starts_with("data/") || name.starts_with("meta/")) {
        dir = name.starts_with("data/") ? data_.get() : meta_.get();
        name.remove_prefix(5);
      }
      struct stat status{};
      if (::fstatat(dir, std::string(name).c_str(), &status, AT_SYMLINK_NOFOLLOW) != 0) {
        return Fail(Rule::kIo, "fstatat failed", i);
      }
      if (static_cast<std::uint64_t>(status.st_size) != f.bytes.value()) {
        return Fail(Rule::kFileSize, "size differs from the manifest", i);
      }
    }
    return {};
  }

  // Kept metadata: within its caps, and each file a recorded source (or,
  // for <stem>.kv.gguf, kept from a recorded <stem>.gguf or <stem>.gguf_file).
  // Contents are not read here (see artifact.h).
  Step CheckMetadata() {
    std::uint64_t total = 0;
    const auto source = [&](std::string_view name) -> const Source* {
      const auto& sources = artifact_.sources_;
      const auto found = std::ranges::lower_bound(sources, name, {}, &Source::name);
      return found != sources.end() && found->name == name ? &*found : nullptr;
    };
    for (std::size_t i = 0; i < artifact_.files_.size(); ++i) {
      const ListedFile& f = artifact_.files_[i];
      if (f.role != FileRole::kSourceMetadata) {
        continue;
      }
      total = SatAdd(total, f.bytes.value());
      if (f.bytes.value() > kMaxMetadataBytes || total > kMaxMetadataTotal) {
        return Fail(Rule::kFileSize, "kept metadata over its caps", i);
      }
      const std::string_view name = std::string_view(f.path).substr(5);
      constexpr std::string_view kKv = ".kv.gguf";
      if (name.ends_with(kKv)) {
        const std::string_view stem = name.substr(0, name.size() - kKv.size());
        if (source(std::string(stem) + ".gguf") == nullptr &&
            source(std::string(stem) + ".gguf_file") == nullptr) {
          return Fail(Rule::kFileSet, "kept GGUF metadata without its GGUF source", i);
        }
      } else {
        const Source* s = source(name);
        if (s == nullptr || s->bytes != f.bytes || s->sha256 != f.sha256) {
          return Fail(Rule::kFileSet, "kept metadata is not a verbatim recorded source", i);
        }
      }
    }
    return {};
  }

  // --- v1's spec.json: read whole from the bytes it is hashed over, strict
  // canonical JSON whose root is an object; its schema is the spec module's.
  // The path's uniqueness makes it at most one file.

  Step ReadSpec() {
    const ListedFile* file = FindFile("spec.json");
    if (file == nullptr) {
      return {};
    }
    const Item item = static_cast<Item>(file - artifact_.files_.data());
    auto bytes =
        ReadDocument(artifact_.root_.get(), "spec.json", file->bytes.value(), kMaxSpecBytes, item);
    if (!bytes) {
      return Pass(bytes);
    }
    if (Sha256Of(*bytes) != file->sha256) {
      return Fail(Rule::kHash, "spec.json differs from its manifest digest", item);
    }
    auto parsed = json::Parse(*bytes);
    if (!parsed) {
      return Pass(parsed);
    }
    if (!parsed->canonical()) {
      return Fail(Rule::kCanonical, "spec.json is not in canonical form", item);
    }
    if (!parsed->root().is_object()) {
      return Fail(Rule::kSchema, "spec.json is not an object", item);
    }
    artifact_.spec_json_ = std::move(*bytes);
    return {};
  }

  // --- index.json (layout.py _check_index)

  Step ReadIndex() {
    const ListedFile* file = FindFile("index.json");
    auto bytes = ReadDocument(artifact_.root_.get(), "index.json", file->bytes.value(),
                              kMaxIndexBytes, kNoItem);
    if (!bytes) {
      return Pass(bytes);
    }
    index_bytes_ = std::move(*bytes);
    if (Sha256Of(index_bytes_) != file->sha256) {
      return Fail(Rule::kHash, "index.json differs from its manifest digest");
    }
    artifact_.index_digest_ = file->sha256;
    auto parsed = json::Parse(index_bytes_);
    if (!parsed) {
      return Pass(parsed);
    }
    index_ = std::move(*parsed);
    if (!index_.canonical()) {
      return Fail(Rule::kCanonical, "index.json is not in canonical form");
    }
    return {};
  }

  Step CheckIndex() {
    const json::Value index = index_.root();
    if (auto ok = schema::Object(
            index,
            {"format", "format_version", "file_alignment", "chunk_bytes", "member_alignment",
             "shards", "groups", "resources", "expert_arrays", "chunk_sha256"},
            {"external_tables", "cells", "mirrors"}, "index keys");
        !ok) {
      return ok;
    }
    if (!schema::IsString(schema::Get(index, "format"), kIndexFormatV1) ||
        index.find("cells").has_value() != !artifact_.coverage_.empty() ||
        !schema::IsInt(schema::Get(index, "format_version"), artifact_.coverage_.empty() ? 1 : 2) ||
        !schema::IsInt(schema::Get(index, "file_alignment"),
                       static_cast<std::int64_t>(kFileAlignment)) ||
        !schema::IsInt(schema::Get(index, "chunk_bytes"), static_cast<std::int64_t>(kChunkBytes)) ||
        !schema::IsInt(schema::Get(index, "member_alignment"),
                       static_cast<std::int64_t>(kMemberAlignment))) {
      return Fail(Rule::kUnsupportedVersion, "index header differs from the profile");
    }
    for (auto step : {&Opener::CheckShardList, &Opener::CheckGroups, &Opener::CheckCells,
                      &Opener::CheckChunkHashes, &Opener::CheckExternalTables,
                      &Opener::CheckResources, &Opener::CheckExpertArrays, &Opener::CheckBindings,
                      &Opener::CheckPlacement, &Opener::CheckTransformationsMatch}) {
      if (auto ok = (this->*step)(); !ok) {
        return ok;
      }
    }
    return {};
  }

  Step CheckExternalTables() {
    const auto tables = index_.root().find("external_tables");
    if (!tables) return {};
    if (auto ok = schema::List(*tables, 0, "external_tables"); !ok) return ok;
    if (tables->size() > kMaxEntries) {
      return Fail(Rule::kBounds, "too many external_tables entries");
    }
    artifact_.external_tables_.reserve(tables->size());
    for (std::size_t i = 0; i < tables->size(); ++i) {
      const json::Value t = tables->at(i);
      if (auto ok = schema::Object(
              t,
              {"name", "shard_filename", "file_bytes", "file_sha256", "rows", "row_data_offset",
               "row_data_bytes", "data_encoding", "data_row_bytes", "scale_offset", "scale_bytes",
               "scale_encoding", "scale_row_bytes", "block_size"},
              {"segments"}, "external_table keys", i);
          !ok) {
        return ok;
      }
      auto name = schema::Str(schema::Get(t, "name"), schema::IsName, "external_table.name", i);
      if (!name) return Pass(name);
      auto shard = schema::Str(schema::Get(t, "shard_filename"), schema::IsFileName,
                               "external_table.shard_filename", i);
      if (!shard) return Pass(shard);
      auto file_bytes = schema::Int(schema::Get(t, "file_bytes"), 1, schema::kMaxInt,
                                    "external_table.file_bytes", i);
      if (!file_bytes) return Pass(file_bytes);
      auto sha = schema::Str(schema::Get(t, "file_sha256"), schema::IsHex,
                             "external_table.file_sha256", i);
      if (!sha) return Pass(sha);
      auto rows = schema::Int(schema::Get(t, "rows"), 1, schema::kMaxInt, "external_table.rows", i);
      if (!rows) return Pass(rows);
      auto data_off = schema::Int(schema::Get(t, "row_data_offset"), 0, schema::kMaxInt,
                                  "external_table.row_data_offset", i);
      if (!data_off) return Pass(data_off);
      auto data_bytes = schema::Int(schema::Get(t, "row_data_bytes"), 1, schema::kMaxInt,
                                    "external_table.row_data_bytes", i);
      if (!data_bytes) return Pass(data_bytes);
      auto data_enc_s = schema::Str(schema::Get(t, "data_encoding"), schema::IsName,
                                    "external_table.data_encoding", i);
      if (!data_enc_s) return Pass(data_enc_s);
      auto data_row_bytes = schema::Int(schema::Get(t, "data_row_bytes"), 1, schema::kMaxInt,
                                        "external_table.data_row_bytes", i);
      if (!data_row_bytes) return Pass(data_row_bytes);
      auto scale_off = schema::Int(schema::Get(t, "scale_offset"), 0, schema::kMaxInt,
                                   "external_table.scale_offset", i);
      if (!scale_off) return Pass(scale_off);
      auto scale_bytes = schema::Int(schema::Get(t, "scale_bytes"), 1, schema::kMaxInt,
                                     "external_table.scale_bytes", i);
      if (!scale_bytes) return Pass(scale_bytes);
      auto scale_enc_s = schema::Str(schema::Get(t, "scale_encoding"), schema::IsName,
                                     "external_table.scale_encoding", i);
      if (!scale_enc_s) return Pass(scale_enc_s);
      auto scale_row_bytes = schema::Int(schema::Get(t, "scale_row_bytes"), 1, schema::kMaxInt,
                                         "external_table.scale_row_bytes", i);
      if (!scale_row_bytes) return Pass(scale_row_bytes);
      auto block_size =
          schema::Int(schema::Get(t, "block_size"), 1, UINT32_MAX, "external_table.block_size", i);
      if (!block_size) return Pass(block_size);
      const auto data_enc = format::EncodingByName(*data_enc_s);
      const auto scale_enc = format::EncodingByName(*scale_enc_s);
      if (!data_enc || !scale_enc) {
        return Fail(Rule::kRepr, "unknown external_table encoding", i);
      }
      ExternalTableRef ref{
          .name = std::string(*name),
          .shard_filename = std::string(*shard),
          .file_bytes = Bytes(*file_bytes),
          .file_sha256 = schema::DigestFromHex(*sha).value_or(Digest{}),
          .rows = *rows,
          .row_data_offset = *data_off,
          .row_data_bytes = *data_bytes,
          .data_encoding = *data_enc,
          .data_row_bytes = *data_row_bytes,
          .scale_offset = *scale_off,
          .scale_bytes = *scale_bytes,
          .scale_encoding = *scale_enc,
          .scale_row_bytes = *scale_row_bytes,
          .block_size = static_cast<std::uint32_t>(*block_size),
      };
      if (auto list = t.find("segments")) {
        if (!list->is_array() || list->size() == 0 || list->size() > kMaxEntries)
          return Fail(Rule::kSchema, "invalid external segments", i);
        for (std::size_t k = 0; k < list->size(); ++k) {
          auto segment = list->at(k);
          if (auto ok = schema::Object(
                  segment,
                  {"first_head", "head_count", "first_row", "valid_rows", "sha256", "offsets"}, {},
                  "external segment keys", i);
              !ok)
            return ok;
          auto digest =
              schema::Str(schema::Get(segment, "sha256"), schema::IsHex, "segment.sha256", i);
          if (!digest) return Pass(digest);
          auto& range = ref.segments.emplace_back();
          range.sha256 = schema::DigestFromHex(*digest).value_or(Digest{});
          auto first = schema::Int(*segment.find("first_head"), 0, UINT32_MAX, "first_head"),
               count = schema::Int(*segment.find("head_count"), 1, UINT32_MAX, "head_count"),
               row = schema::Int(*segment.find("first_row"), 0, schema::kMaxInt, "first_row"),
               valid = schema::Int(*segment.find("valid_rows"), 1, schema::kMaxInt, "valid_rows");
          auto offsets = *segment.find("offsets");
          if (!first || !count || !row || !valid || !offsets.is_array() ||
              offsets.size() != *count + 1)
            return Fail(Rule::kSchema, "head slice");
          range.first_head = static_cast<std::uint32_t>(*first);
          range.head_count = static_cast<std::uint32_t>(*count);
          range.first_row = *row;
          range.valid_rows = *valid;
          for (std::size_t j = 0; j < offsets.size(); ++j) {
            auto n = schema::Int(offsets.at(j), 0, schema::kMaxInt, "head offset");
            if (!n) return Pass(n);
            range.offsets.push_back(*n);
          }
        }
      }
      if (auto ok = ValidateExternalTableRef(ref, i); !ok) {
        return ok;
      }
      if (!artifact_.external_tables_.empty() &&
          artifact_.external_tables_.back().name >= ref.name) {
        return Fail(Rule::kCanonical, "external_tables not in canonical order or duplicated", i);
      }
      artifact_.external_tables_.push_back(std::move(ref));
    }
    return {};
  }

  Step CheckShardList() {
    const json::Value shards = schema::Get(index_.root(), "shards");
    if (auto ok = schema::List(shards, 1, "shards"); !ok) {
      return ok;
    }
    auto& out = artifact_.layout_.shards;
    for (std::size_t i = 0; i < shards.size(); ++i) {
      const json::Value s = shards.at(i);
      if (auto ok = schema::Object(s, {"path", "data_offset", "data_bytes", "header_sha256"}, {},
                                   "shard keys", i);
          !ok) {
        return ok;
      }
      auto path = schema::Str(schema::Get(s, "path"), schema::IsShardPath, "shard.path", i);
      if (!path) {
        return Pass(path);
      }
      if (*path != ShardPath(i)) {
        return Fail(Rule::kFileSet, "shard path out of sequence", i);
      }
      auto offset =
          schema::Int(schema::Get(s, "data_offset"), static_cast<std::int64_t>(kFileAlignment),
                      schema::kMaxInt, "shard.data_offset", i);
      if (!offset) {
        return Pass(offset);
      }
      if (*offset % kFileAlignment != 0) {
        return Fail(Rule::kBounds, "shard alignment", i);
      }
      auto bytes =
          schema::Int(schema::Get(s, "data_bytes"), static_cast<std::int64_t>(kFileAlignment),
                      schema::kMaxInt, "shard.data_bytes", i);
      if (!bytes) {
        return Pass(bytes);
      }
      if (*bytes % kFileAlignment != 0) {
        return Fail(Rule::kBounds, "shard alignment", i);
      }
      auto sha =
          schema::Str(schema::Get(s, "header_sha256"), schema::IsHex, "shard.header_sha256", i);
      if (!sha) {
        return Pass(sha);
      }
      const ListedFile* file = FindFile(*path);
      if (file == nullptr || file->role != FileRole::kShard ||
          file->bytes.value() != *offset + *bytes) {
        return Fail(Rule::kFileSet, "shard not listed or of the wrong size", i);
      }
      out.push_back({.path = std::string(*path),
                     .data_offset = Bytes(*offset),
                     .data_bytes = Bytes(*bytes),
                     .header_sha256 = schema::DigestFromHex(*sha).value_or(Digest{})});
    }
    const auto listed = std::ranges::count(artifact_.files_, FileRole::kShard, &ListedFile::role);
    if (static_cast<std::size_t>(listed) != out.size()) {
      return Fail(Rule::kFileSet, "listed shards and indexed shards differ");
    }
    return {};
  }

  static std::string ShardPath(std::size_t i) {
    std::string digits = std::to_string(i);
    if (digits.size() < 5) {
      digits.insert(0, 5 - digits.size(), '0');
    }
    return "data/" + digits + ".safetensors";
  }

  Step CheckGroups() {
    const json::Value groups = schema::Get(index_.root(), "groups");
    if (auto ok = schema::List(groups, 1, "groups"); !ok) {
      return ok;
    }
    const auto& shards = artifact_.layout_.shards;
    std::vector<std::uint64_t> cursor(shards.size(), 0);
    std::uint64_t next_chunk = 0;
    std::uint64_t last_shard = 0;
    auto& out = artifact_.layout_.groups;
    for (std::size_t gid = 0; gid < groups.size(); ++gid) {
      const json::Value g = groups.at(gid);
      if (auto ok = schema::Object(g,
                                   {"kind", "layer", "expert", "shard", "offset", "stored_bytes",
                                    "used_bytes", "first_chunk"},
                                   {}, "group keys", gid);
          !ok) {
        return ok;
      }
      const json::Value kind_value = schema::Get(g, "kind");
      const std::string_view kind_name = kind_value.is_string() ? kind_value.string() : "";
      Group group;
      if (kind_name == "table") {
        group.kind = GroupKind::kTable;
      } else if (kind_name == "layer") {
        group.kind = GroupKind::kLayer;
      } else if (kind_name == "expert") {
        group.kind = GroupKind::kExpert;
      } else if (kind_name == "global") {
        group.kind = GroupKind::kGlobal;
      } else if (kind_name == "head") {
        group.kind = GroupKind::kHead;
      } else {
        return Fail(Rule::kSchema, "group kind", gid);
      }
      const json::Value layer = schema::Get(g, "layer");
      if (group.kind == GroupKind::kLayer || group.kind == GroupKind::kExpert) {
        auto n = schema::Int(layer, 0, static_cast<std::int64_t>(kMaxLayer), "group layer", gid);
        if (!n) {
          return Pass(n);
        }
        group.layer = static_cast<std::uint32_t>(*n);
      } else if (layer.kind() != json::Kind::kNull) {
        return Fail(Rule::kSchema, "group layer", gid);
      }
      const json::Value expert = schema::Get(g, "expert");
      if (group.kind == GroupKind::kExpert) {
        auto n =
            schema::Int(expert, 0, static_cast<std::int64_t>(kMaxExperts), "group expert", gid);
        if (!n) {
          return Pass(n);
        }
        group.expert = static_cast<std::uint32_t>(*n);
        if (artifact_.coverage_.empty() &&
            !expert_seen_.emplace(group.layer.value_or(0), *n).second) {
          return Fail(Rule::kExpertArray, "duplicate expert group", gid);
        }
      } else if (expert.kind() != json::Kind::kNull) {
        return Fail(Rule::kSchema, "group expert", gid);
      }
      auto shard = schema::Int(schema::Get(g, "shard"), 0,
                               static_cast<std::int64_t>(shards.size()) - 1, "group shard", gid);
      if (!shard) {
        return Pass(shard);
      }
      if (*shard < last_shard) {
        return Fail(Rule::kBounds, "group shard order", gid);
      }
      last_shard = *shard;
      auto stored =
          schema::Int(schema::Get(g, "stored_bytes"), static_cast<std::int64_t>(kFileAlignment),
                      schema::kMaxInt, "group stored_bytes", gid);
      if (!stored) {
        return Pass(stored);
      }
      auto used =
          schema::Int(schema::Get(g, "used_bytes"), 1, schema::kMaxInt, "group used_bytes", gid);
      if (!used) {
        return Pass(used);
      }
      auto offset = schema::Int(schema::Get(g, "offset"), 0, schema::kMaxInt, "group offset", gid);
      if (!offset) {
        return Pass(offset);
      }
      if (*offset != cursor[*shard] || *stored != AlignUp(*used, kFileAlignment)) {
        return Fail(Rule::kBounds, "group offset or size", gid);
      }
      auto first =
          schema::Int(schema::Get(g, "first_chunk"), 0, schema::kMaxInt, "group first_chunk", gid);
      if (!first) {
        return Pass(first);
      }
      if (*first != next_chunk) {
        return Fail(Rule::kBounds, "group chunk numbering", gid);
      }
      cursor[*shard] = SatAdd(cursor[*shard], *stored);
      next_chunk = SatAdd(next_chunk, Chunks(*stored));
      group.shard = static_cast<std::uint32_t>(*shard);
      group.offset = Bytes(*offset);
      group.used = Bytes(*used);
      group.stored = Bytes(*stored);
      group.first_chunk = *first;
      out.push_back(group);
    }
    for (std::size_t i = 0; i < shards.size(); ++i) {
      if (cursor[i] != shards[i].data_bytes.value()) {
        return Fail(Rule::kBounds, "groups do not tile the shard", i);
      }
    }
    total_chunks_ = next_chunk;
    return {};
  }

  Step CheckCells() {
    if (artifact_.coverage_.empty()) {
      if (index_.root().find("mirrors")) return Fail(Rule::kSchema, "mirrors require cells");
      return {};
    }
    auto entries = schema::Get(index_.root(), "cells");
    if (!entries.is_array() || entries.size() != artifact_.layout_.shards.size())
      return Fail(Rule::kSchema, "cell count");
    for (std::size_t i = 0; i < entries.size(); ++i) {
      auto entry = entries.at(i);
      if (!schema::Object(entry, {"kind", "layer", "band", "expert_half", "shards"}, {}, "cell"))
        return Fail(Rule::kSchema, "cell fields", i);
      auto shards = schema::Get(entry, "shards");
      auto kind = schema::Get(entry, "kind");
      if (!shards.is_array() || shards.size() != 1 ||
          !schema::IsInt(shards.at(0), static_cast<std::int64_t>(i)) || !kind.is_string() ||
          (kind.string() != "shared" && kind.string() != "dense" && kind.string() != "moe"))
        return Fail(Rule::kSchema, "cell identity", i);
      auto& cell = artifact_.cells_.emplace_back();
      cell.shards.push_back(static_cast<std::uint32_t>(i));
      cell.kind = kind.string();
      auto field = [&](std::string_view key, std::optional<std::uint32_t>& value,
                       std::int64_t limit) {
        auto v = schema::Get(entry, key);
        if (v.kind() == json::Kind::kNull) return true;
        auto n = schema::Int(v, 0, limit, key);
        if (!n) return false;
        value = static_cast<std::uint32_t>(*n);
        return true;
      };
      if (!field("layer", cell.layer, kMaxLayer) || !field("band", cell.band, 1) ||
          !field("expert_half", cell.expert_half, 1) ||
          (cell.kind == "shared" && (cell.band || cell.expert_half)) ||
          (cell.kind == "dense" && (!cell.band || cell.expert_half)) ||
          (cell.kind == "moe" && !cell.expert_half))
        return Fail(Rule::kSchema, "cell bounds", i);
    }
    auto mirrors = index_.root().find("mirrors");
    if (!mirrors || !mirrors->is_array() || mirrors->size() > entries.size() / 2)
      return Fail(Rule::kSchema, "invalid mirror cells");
    std::map<std::uint32_t, std::uint32_t> peers;
    for (std::size_t i = 0; i < mirrors->size(); ++i) {
      auto pair = mirrors->at(i);
      if (!pair.is_array() || pair.size() != 2) return Fail(Rule::kSchema, "invalid cell pair");
      auto a =
          schema::Int(pair.at(0), 0, static_cast<std::int64_t>(entries.size() - 1), "first band");
      auto b =
          schema::Int(pair.at(1), 0, static_cast<std::int64_t>(entries.size() - 1), "second band");
      if (!a || !b || *a >= *b ||
          !peers.emplace(static_cast<std::uint32_t>(*a), static_cast<std::uint32_t>(*b)).second)
        return Fail(Rule::kSchema, "invalid mirror order");
      const auto& first = artifact_.cells_[*a];
      const auto& second = artifact_.cells_[*b];
      if (first.band != 0 || second.band != 1 || first.kind != second.kind ||
          first.layer != second.layer || first.expert_half != second.expert_half)
        return Fail(Rule::kSchema, "mismatched mirror");
    }
    const auto& groups = artifact_.layout_.groups;
    auto& mapping = artifact_.mirror_groups_;
    if (!peers.empty()) mapping.resize(groups.size(), UINT32_MAX);
    std::size_t next = 0;
    while (next < groups.size() && artifact_.cells_[groups[next].shard].band != 1) ++next;
    for (std::size_t i = 0; i < groups.size(); ++i) {
      const auto& group = groups[i];
      const auto& cell = artifact_.cells_[group.shard];
      if (cell.band && !cell.layer) return Fail(Rule::kSchema, "band outside layer", i);
      if (cell.band == 1) {
        if (mapping.empty() || mapping[i] == UINT32_MAX)
          return Fail(Rule::kSchema, "orphan mirror");
        continue;
      }
      if (group.expert && !expert_seen_.emplace(group.layer.value_or(0), *group.expert).second)
        return Fail(Rule::kExpertArray, "duplicate expert group", i);
      if (cell.band == 0) {
        if (!peers.contains(group.shard) || next >= groups.size())
          return Fail(Rule::kSchema, "missing mirror");
        const auto& peer = groups[next];
        if (peer.shard != peers.at(group.shard) || group.expert != peer.expert ||
            group.layer != peer.layer || group.offset != peer.offset || group.used != peer.used ||
            group.stored != peer.stored || group.kind != peer.kind)
          return Fail(Rule::kSchema, "mirror geometry", i);
        mapping[i] = static_cast<std::uint32_t>(next);
        mapping[next++] = static_cast<std::uint32_t>(i);
      }
      if (cell.layer != group.layer || (cell.kind == "moe") != group.expert.has_value())
        return Fail(Rule::kSchema, "cell group mismatch", group.shard);
    }
    return {};
  }
  Step CheckChunkHashes() {
    const json::Value hashes = schema::Get(index_.root(), "chunk_sha256");
    if (auto ok = schema::List(hashes, 0, "chunk_sha256"); !ok) {
      return ok;
    }
    if (hashes.size() != total_chunks_) {
      return Fail(Rule::kSchema, "chunk_sha256 count differs from the chunks");
    }
    artifact_.chunk_sha256_.reserve(hashes.size());
    for (std::size_t i = 0; i < hashes.size(); ++i) {
      const json::Value h = hashes.at(i);
      if (!h.is_string() || !schema::IsHex(h.string())) {
        return Fail(Rule::kSchema, "chunk_sha256", i);
      }
      artifact_.chunk_sha256_.push_back(schema::DigestFromHex(h.string()).value_or(Digest{}));
    }
    // Per-group chunk counts are now known to fit (the list bounds them).
    for (Group& g : artifact_.layout_.groups) {
      g.chunks = static_cast<std::uint32_t>(Chunks(g.stored.value()));
    }
    return {};
  }

  Step Claim(std::string_view name, Item item) {
    if (!names_.insert(name).second) {
      return Fail(Rule::kSchema, "duplicate name", item);
    }
    return {};
  }

  Step CheckResources() {
    const json::Value resources = schema::Get(index_.root(), "resources");
    if (auto ok = schema::List(resources, 0, "resources"); !ok) {
      return ok;
    }
    const json::Value arrays = schema::Get(index_.root(), "expert_arrays");
    if (auto ok = schema::List(arrays, 0, "expert_arrays"); !ok) {
      return ok;
    }
    const std::size_t groups = artifact_.layout_.groups.size();
    if (groups > kMaxEntries || resources.size() + arrays.size() > kMaxEntries) {
      return Fail(Rule::kBounds, "more entries than the cap");
    }
    entries_ = resources.size();
    for (std::size_t i = 0; i < resources.size(); ++i) {
      if (auto ok = CheckResource(resources.at(i), i); !ok) {
        return ok;
      }
    }
    const auto& out = artifact_.resources_;
    for (std::size_t i = 1; i < out.size(); ++i) {
      const Resource& prev = out[i - 1];
      const Resource& cur = out[i];
      if (prev.is_external() && !cur.is_external()) {
        return Fail(Rule::kCanonical, "external resources must follow shard resources", i);
      }
      if (prev.is_external() && cur.is_external()) {
        if (std::pair(*prev.external_table, static_cast<std::uint8_t>(prev.external_part)) >=
            std::pair(*cur.external_table, static_cast<std::uint8_t>(cur.external_part))) {
          return Fail(Rule::kCanonical, "external resources not in canonical order or duplicated",
                      i);
        }
      } else if (!prev.is_external() && !cur.is_external()) {
        if (std::pair(prev.group, prev.offset) >= std::pair(cur.group, cur.offset)) {
          return Fail(Rule::kCanonical, "resources not in canonical order or duplicated", i);
        }
      }
    }
    return {};
  }

  Step CheckResource(json::Value r, std::size_t i) {
    if (auto ok = schema::Object(
            r, {"name", "group", "offset", "bytes", "readable_bytes", "roles", "format", "part"},
            {"access", "external_table", "external_part", "slice"}, "resource keys", i);
        !ok) {
      return ok;
    }
    auto name = schema::Str(schema::Get(r, "name"), schema::IsName, "resource.name", i);
    if (!name) {
      return Pass(name);
    }
    if (*name == "__metadata__") {
      return Fail(Rule::kSchema, "reserved name", i);
    }
    if (auto ok = Claim(*name, i); !ok) {
      return ok;
    }
    const auto ext_name = r.find("external_table");
    const auto ext_part_v = r.find("external_part");
    if (ext_name.has_value() != ext_part_v.has_value()) {
      return Fail(Rule::kSchema, "external_table and external_part must appear together", i);
    }
    std::optional<std::uint32_t> ext_index;
    ExternalTablePart ext_part = ExternalTablePart::kNone;
    std::uint32_t gid_val = 0;
    if (ext_name) {
      auto en = schema::Str(*ext_name, schema::IsName, "resource.external_table", i);
      if (!en) return Pass(en);
      for (std::size_t idx = 0; idx < artifact_.external_tables_.size(); ++idx) {
        if (artifact_.external_tables_[idx].name == *en) {
          ext_index = static_cast<std::uint32_t>(idx);
          break;
        }
      }
      if (!ext_index) {
        return Fail(Rule::kSchema, "resource.external_table not found in external_tables", i);
      }
      if (schema::IsString(*ext_part_v, "data")) {
        ext_part = ExternalTablePart::kData;
      } else if (schema::IsString(*ext_part_v, "scales")) {
        ext_part = ExternalTablePart::kScales;
      } else {
        return Fail(Rule::kSchema, "resource.external_part must be data or scales", i);
      }
      if (schema::Get(r, "group").kind() != json::Kind::kNull) {
        return Fail(Rule::kSchema, "external resource group must be null", i);
      }
      gid_val = Resource::kExternalGroup;
    } else {
      const auto& groups = artifact_.layout_.groups;
      auto gid = schema::Int(schema::Get(r, "group"), 0,
                             static_cast<std::int64_t>(groups.size()) - 1, "resource.group", i);
      if (!gid) {
        return Pass(gid);
      }
      if (groups[*gid].kind == GroupKind::kExpert) {
        return Fail(Rule::kExpertArray, "a resource placed in an expert group", i);
      }
      gid_val = static_cast<std::uint32_t>(*gid);
    }
    const json::Value roles = schema::Get(r, "roles");
    if (auto ok = schema::List(roles, 1, "resource.roles", i); !ok) {
      return ok;
    }
    if (!schema::IsString(roles.at(0), *name)) {
      return Fail(Rule::kSchema, "roles[0] must be the name", i);
    }
    if (roles.size() > 1 + kMaxAliases) {
      return Fail(Rule::kBounds, "more alias roles than the cap", i);
    }
    entries_ += roles.size() - 1;
    if (entries_ > kMaxExpandedEntries) {
      return Fail(Rule::kBounds, "more entries than the cap", i);
    }
    for (std::size_t k = 0; k < roles.size(); ++k) {
      if (!roles.at(k).is_string()) {
        return Fail(Rule::kCanonical, "alias roles must be sorted and unique", i);
      }
    }
    for (std::size_t k = 2; k < roles.size(); ++k) {
      if (roles.at(k - 1).string() >= roles.at(k).string()) {
        return Fail(Rule::kCanonical, "alias roles must be sorted and unique", i);
      }
    }
    Resource out;
    out.name = std::string(*name);
    out.group = gid_val;
    out.external_table = ext_index;
    out.external_part = ext_part;
    for (std::size_t k = 0; k < roles.size(); ++k) {
      const std::string_view role = roles.at(k).string();
      if (!schema::IsName(role) || role == "__metadata__") {
        return Fail(Rule::kSchema, "bad role", i);
      }
      if (!roles_.insert(role).second) {
        return Fail(Rule::kSchema, "a role bound twice", i);
      }
      out.roles.emplace_back(role);
    }
    const auto access = r.find("access");
    if (access && !schema::IsString(*access, "rows")) {
      return Fail(Rule::kSchema, "access must be rows", i);
    }
    return CheckResourceV1(r, i, std::move(out), access.has_value());
  }

  // A v1 entry's format and part (the size rule gives the part's bytes and
  // readable range, which the entry must record exactly).
  struct Described {
    format::TensorFormat format;
    format::PartRole part = format::PartRole::kData;
    format::PartExtent extent;
  };

  static std::expected<Described, Error> Describe(json::Value entry, Item i) {
    auto f = ParseFormat(schema::Get(entry, "format"));
    if (!f) {
      return std::unexpected(Error{.rule = f.error().rule, .reason = f.error().reason, .item = i});
    }
    const json::Value part_name = schema::Get(entry, "part");
    if (!part_name.is_string()) {
      return Fail(Rule::kSchema, "part", i);
    }
    const auto part = PartRoleByName(part_name.string());
    if (!part) {
      return Fail(Rule::kRepr, "an unknown part role", i);
    }
    // Validated by ParseFormat, so the size rule holds.
    const auto parts = format::PartsOf(*f);
    const auto extent = parts ? parts->Find(*part) : std::nullopt;
    if (!extent) {
      return Fail(Rule::kRepr, "a part its format does not have", i);
    }
    return Described{.format = *f, .part = *part, .extent = *extent};
  }

  Step CheckResourceV1(json::Value r, std::size_t i, Resource out, bool rows) {
    auto d = Describe(r, i);
    if (!d) {
      return Pass(d);
    }
    auto bytes = schema::Int(schema::Get(r, "bytes"), 1, schema::kMaxInt, "resource.bytes", i);
    if (!bytes) {
      return Pass(bytes);
    }
    if (*bytes != d->extent.bytes) {
      return Fail(Rule::kRepr, "bytes differ from what the format implies", i);
    }
    auto readable = schema::Int(schema::Get(r, "readable_bytes"), 1, schema::kMaxInt,
                                "resource.readable_bytes", i);
    if (!readable) {
      return Pass(readable);
    }
    if (*readable != d->extent.readable) {
      return Fail(Rule::kRepr, "readable_bytes differ from what the format implies", i);
    }
    // A row table: one matrix whose part has addressable rows.
    if (rows && (d->format.shape.rank > 2 || !format::RowBytes(d->format, d->part))) {
      return Fail(Rule::kRepr, "a row table must be one matrix of addressable rows", i);
    }
    auto offset = schema::Int(schema::Get(r, "offset"), 0, schema::kMaxInt, "resource.offset", i);
    if (!offset) {
      return Pass(offset);
    }
    if (out.is_external()) {
      if (!rows || *offset != 0) {
        return Fail(Rule::kSchema, "external resource must have access rows and offset 0", i);
      }
      const ExternalTableRef& ext = artifact_.external_tables_[*out.external_table];
      const bool is_scale = out.external_part == ExternalTablePart::kScales;
      const std::uint64_t want_bytes = is_scale ? ext.scale_bytes : ext.row_data_bytes;
      const std::uint64_t want_row_bytes = is_scale ? ext.scale_row_bytes : ext.data_row_bytes;
      const auto got_row_bytes = format::RowBytes(d->format, d->part);
      const format::Encoding want_enc = is_scale ? ext.scale_encoding : ext.data_encoding;
      const bool enc_part_ok = (d->format.encoding == format::Encoding::kMxfp8 &&
                                d->format.layout == format::Layout::kSplit &&
                                ((!is_scale && d->part == format::PartRole::kCodes &&
                                  want_enc == format::Encoding::kF8E4M3) ||
                                 (is_scale && d->part == format::PartRole::kBlockScales &&
                                  want_enc == format::Encoding::kE8M0))) ||
                               (d->format.encoding == want_enc);
      if (!enc_part_ok || static_cast<std::uint64_t>(*bytes) != want_bytes ||
          static_cast<std::uint64_t>(*readable) != want_bytes ||
          d->format.shape.ne[1] != ext.rows || !got_row_bytes || *got_row_bytes != want_row_bytes) {
        return Fail(Rule::kRepr, "external resource geometry or encoding disagrees with table", i);
      }
    }
    out.offset = Bytes(*offset);
    out.bytes = Bytes(*bytes);
    out.readable = Bytes(*readable);
    out.rows = rows;
    if (!out.is_external()) {
      spans_.push_back({.group = out.group,
                        .offset = *offset,
                        .bytes = *bytes,
                        .readable = *readable,
                        .name = out.name,
                        .view = ContainerViewOf(d->format, d->part, *bytes)});
    }
    out.format = d->format;
    out.part = d->part;
    if (auto ok = ReadSlice(r, d->format, out.slice); !ok) return ok;
    if (out.slice) out.band_dim = out.slice->dim;
    if (out.is_external()) {
      const auto& table = artifact_.external_tables_[*out.external_table];
      if (out.slice &&
          (table.segments.size() != 1 || out.slice->dim != 1 || out.slice->stacked != 1 ||
           table.segments.front().first_head !=
               std::uint64_t{table.segments.front().head_count} * out.slice->band))
        return Fail(Rule::kRepr, "external resource slice disagrees with table heads", i);
    }
    artifact_.resources_.push_back(std::move(out));
    return {};
  }

  static std::unexpected<Error> Pass(const Error& error) { return std::unexpected(error); }
  template <typename T>
  static std::unexpected<Error> Pass(const std::expected<T, Error>& failed) {
    return std::unexpected(failed.error());
  }

  Step ReadSlice(json::Value entry, format::TensorFormat local,
                 std::optional<TensorSliceRecord>& result) {
    auto s = entry.find("slice");
    if (!s) return {};
    if ((!artifact_.partition_ && artifact_.coverage_.empty()) ||
        !schema::Object(*s, {"dim", "band", "bands", "stacked", "global_shape"}, {}, "slice"))
      return Fail(Rule::kSchema, "invalid slice");
    auto number = [&](std::string_view key, int lo, std::int64_t hi) {
      return schema::Int(schema::Get(*s, key), lo, hi, key);
    };
    auto dim = number("dim", 0, 3), part = number("band", 0, UINT32_MAX),
         parts = number("bands", 2, artifact_.partition_ ? artifact_.partition_->world_size : 2),
         stacked = number("stacked", 1, 255);
    auto shape = schema::Get(*s, "global_shape");
    if (!dim || !part || !parts || !stacked || *part >= *parts ||
        (artifact_.partition_ &&
         (*part != artifact_.partition_->rank || *parts != artifact_.partition_->world_size)) ||
        !shape.is_array() || shape.size() != local.shape.rank)
      return Fail(Rule::kSchema, "slice bounds");
    auto global = local;
    for (std::size_t j = 0; j < shape.size(); ++j) {
      auto n = schema::Int(shape.at(j), 1, schema::kMaxInt, "global_shape");
      if (!n) return Pass(n);
      global.shape.ne.at(j) = *n;
    }
    // A flexible cell can split a single encoded matrix as several
    // projections. Validate the cut in that geometry, leaving the stored
    // format intact for the whole view.
    if (!artifact_.partition_ && *dim == 1 && global.stacked == 1) {
      global.stacked = static_cast<std::uint8_t>(*stacked);
      local.stacked = global.stacked;
    }
    if (global.stacked != *stacked ||
        format::SliceFormat(global, static_cast<std::uint8_t>(*dim),
                            static_cast<std::uint32_t>(*parts)) != local)
      return Fail(Rule::kRepr, "slice geometry");
    result = TensorSliceRecord{static_cast<std::uint8_t>(*dim), static_cast<std::uint32_t>(*part),
                               static_cast<std::uint32_t>(*parts), global.stacked, global.shape};
    return {};
  }
  Step CheckExpertArrays() {
    const json::Value arrays = schema::Get(index_.root(), "expert_arrays");
    const auto& groups = artifact_.layout_.groups;
    for (std::size_t i = 0; i < arrays.size(); ++i) {
      const json::Value a = arrays.at(i);
      if (auto ok = schema::Object(
              a,
              {"name", "layer", "count", "first_group", "group_offset", "slice_bytes",
               "readable_bytes", "format", "part"},
              {"slice_formats", "slices", "slice", "first_expert", "global_expert_count"},
              "expert array keys", i);
          !ok) {
        return ok;
      }
      auto name = schema::Str(schema::Get(a, "name"), schema::IsName, "expert_array.name", i);
      if (!name) {
        return Pass(name);
      }
      if (*name == "__metadata__") {
        return Fail(Rule::kSchema, "reserved name", i);
      }
      if (auto ok = Claim(*name, i); !ok) {
        return ok;
      }
      auto layer = schema::Int(schema::Get(a, "layer"), 0, static_cast<std::int64_t>(kMaxLayer),
                               "expert_array.layer", i);
      if (!layer) {
        return Pass(layer);
      }
      auto count = schema::Int(schema::Get(a, "count"), 1, static_cast<std::int64_t>(kMaxExperts),
                               "expert_array.count", i);
      if (!count) {
        return Pass(count);
      }
      entries_ += *count;
      if (entries_ > kMaxExpandedEntries) {
        return Fail(Rule::kBounds, "more resources and expert slices than the cap", i);
      }
      if (*count > artifact_.model_.expert_count) {
        return Fail(Rule::kExpertArray, "count exceeds model.expert_count", i);
      }
      auto first =
          schema::Int(schema::Get(a, "first_group"), 0,
                      static_cast<std::int64_t>(groups.size()) - static_cast<std::int64_t>(*count),
                      "expert_array.first_group", i);
      if (!first) {
        return Pass(first);
      }
      // A slice's size: by its format (one matrix of at most two dimensions)
      // and part.
      ExpertArray out;
      out.name = std::string(*name);
      out.layer = static_cast<std::uint32_t>(*layer);
      out.count = static_cast<std::uint32_t>(*count);
      out.first_group = static_cast<std::uint32_t>(*first);
      auto d = Describe(a, i);
      if (!d) {
        return Pass(d);
      }
      if (d->format.shape.rank > 2) {
        return Fail(Rule::kExpertArray, "a slice must be one matrix of at most two dimensions", i);
      }
      const std::uint64_t want_bytes = d->extent.bytes;
      const std::uint64_t want_readable = d->extent.readable;
      const std::string_view disagree = "slice sizes disagree with the format";
      const ContainerView view = ContainerViewOf(d->format, d->part, want_bytes);
      out.format = d->format;
      out.part = d->part;
      auto slice = schema::Int(schema::Get(a, "slice_bytes"), 1, schema::kMaxInt,
                               "expert_array.slice_bytes", i);
      if (!slice) {
        return Pass(slice);
      }
      if (*slice != want_bytes) {
        return Fail(Rule::kRepr, disagree, i);
      }
      auto readable = schema::Int(schema::Get(a, "readable_bytes"), 1, schema::kMaxInt,
                                  "expert_array.readable_bytes", i);
      if (!readable) {
        return Pass(readable);
      }
      if (*readable != want_readable) {
        return Fail(Rule::kRepr, disagree, i);
      }
      const auto sf_opt = a.find("slice_formats");
      const auto sl_opt = a.find("slices");
      const bool has_sf = sf_opt.has_value();
      const bool has_sl = sl_opt.has_value();
      if (has_sf != has_sl) {
        return Fail(Rule::kSchema, "expert array slice_formats and slices must appear together", i);
      }
      auto group_offset = schema::Int(schema::Get(a, "group_offset"), 0, schema::kMaxInt,
                                      "expert_array.group_offset", i);
      if (!group_offset) {
        return Pass(group_offset);
      }
      if (!has_sf) {
        for (std::uint64_t e = 0; e < *count; ++e) {
          const Group& g = groups[*first + e];
          if (g.kind != GroupKind::kExpert || g.layer != *layer || g.expert != e) {
            return Fail(Rule::kExpertArray, "groups are not uniform expert groups", i);
          }
        }
        for (std::uint64_t e = 0; e < *count; ++e) {
          spans_.push_back({.group = static_cast<std::uint32_t>(*first + e),
                            .offset = *group_offset,
                            .bytes = *slice,
                            .readable = *readable,
                            .name = std::string(*name) + "#" + std::to_string(e),
                            .view = view});
        }
      } else {
        // Heterogeneous per-expert directory: each slice has its own concrete format
        // and/or offset; group stored sizes may differ across experts (D-108).
        const json::Value sf_arr = *sf_opt;
        const json::Value sl_arr = *sl_opt;
        if (!sf_arr.is_array() || sf_arr.size() < 1 ||
            sf_arr.size() > static_cast<std::size_t>(*count)) {
          return Fail(Rule::kExpertArray,
                      "expert array slice_formats must hold 1..count distinct formats", i);
        }
        if (!sl_arr.is_array() || sl_arr.size() != static_cast<std::size_t>(*count)) {
          return Fail(Rule::kExpertArray, "expert array slices length must equal count", i);
        }
        std::vector<format::TensorFormat> table;
        std::vector<std::uint64_t> table_bytes;
        std::vector<std::uint64_t> table_readable;
        std::vector<std::string> table_json;
        std::vector<bool> table_used(sf_arr.size(), false);
        table.reserve(sf_arr.size());
        for (std::size_t fi = 0; fi < sf_arr.size(); ++fi) {
          auto tf = ParseFormat(sf_arr.at(fi));
          if (!tf) return Pass(tf);
          if (tf->shape.rank > 2 || tf->encoding != d->format.encoding ||
              tf->layout != d->format.layout || tf->shape != d->format.shape ||
              tf->stacked != d->format.stacked) {
            return Fail(Rule::kExpertArray,
                        "heterogeneous slice format disagrees on encoding/layout/shape", i);
          }
          const auto parts = format::PartsOf(*tf);
          if (!parts) return Fail(Rule::kRepr, format::FormatErrorName(parts.error()), i);
          const auto pext = parts->Find(d->part);
          if (!pext) return Fail(Rule::kRepr, "slice format lacks array part", i);
          std::string canon;
          AppendFormatJson(*tf, canon);
          if (fi > 0 && table_json.back() >= canon) {
            return Fail(Rule::kCanonical, "slice_formats not sorted or duplicated", i);
          }
          table.push_back(*tf);
          table_bytes.push_back(pext->bytes);
          table_readable.push_back(pext->readable);
          table_json.push_back(std::move(canon));
        }
        out.slices.reserve(static_cast<std::size_t>(*count));
        for (std::uint64_t e = 0; e < *count; ++e) {
          const Group& g = groups[*first + e];
          if (g.kind != GroupKind::kExpert || g.layer != *layer || g.expert != e) {
            return Fail(Rule::kExpertArray, "groups are not matching expert groups", i);
          }
          const json::Value se = sl_arr.at(static_cast<std::size_t>(e));
          if (auto ok =
                  schema::Object(se, {"format", "group_offset", "readable_bytes", "slice_bytes"},
                                 {}, "expert slice keys", i);
              !ok) {
            return ok;
          }
          auto fidx =
              schema::Int(schema::Get(se, "format"), 0, static_cast<std::int64_t>(table.size()) - 1,
                          "expert_slice.format", i);
          if (!fidx) return Pass(fidx);
          auto s_off = schema::Int(schema::Get(se, "group_offset"), 0, schema::kMaxInt,
                                   "expert_slice.group_offset", i);
          if (!s_off) return Pass(s_off);
          auto s_bytes = schema::Int(schema::Get(se, "slice_bytes"), 1, schema::kMaxInt,
                                     "expert_slice.slice_bytes", i);
          if (!s_bytes) return Pass(s_bytes);
          auto s_read = schema::Int(schema::Get(se, "readable_bytes"), 1, schema::kMaxInt,
                                    "expert_slice.readable_bytes", i);
          if (!s_read) return Pass(s_read);
          const auto fi = static_cast<std::size_t>(*fidx);
          if (*s_bytes != table_bytes[fi] || *s_read != table_readable[fi]) {
            return Fail(Rule::kRepr, "expert slice sizes disagree with slice_formats", i);
          }
          table_used[fi] = true;
          out.slices.push_back(ExpertSlice{.group_offset = Bytes(*s_off),
                                           .slice_bytes = Bytes(*s_bytes),
                                           .readable = Bytes(*s_read),
                                           .format = table[fi]});
          const ContainerView sv = ContainerViewOf(table[fi], d->part, *s_bytes);
          spans_.push_back({.group = static_cast<std::uint32_t>(*first + e),
                            .offset = *s_off,
                            .bytes = *s_bytes,
                            .readable = *s_read,
                            .name = std::string(*name) + "#" + std::to_string(e),
                            .view = sv});
        }
        if (std::ranges::any_of(table_used, [](bool u) { return !u; })) {
          return Fail(Rule::kCanonical, "unused format in slice_formats", i);
        }
        if (out.slices[0].format != d->format ||
            out.slices[0].group_offset.value() != static_cast<std::uint64_t>(*group_offset) ||
            out.slices[0].slice_bytes.value() != static_cast<std::uint64_t>(*slice) ||
            out.slices[0].readable.value() != static_cast<std::uint64_t>(*readable)) {
          return Fail(Rule::kCanonical, "expert array top-level summary disagrees with slice 0", i);
        }
      }
      auto local = d->format;
      local.shape.rank = 3;
      local.shape.ne[2] = out.count;
      if (auto ok = ReadSlice(a, local, out.slice); !ok) return ok;
      out.global_expert_count = out.count;
      if (out.slice && !out.slices.empty())
        return Fail(Rule::kRepr, "heterogeneous expert array has a uniform slice", i);
      if (out.slice && out.slice->dim == 2) {
        if (out.slice->global_shape.ne[2] > artifact_.model_.expert_count)
          return Fail(Rule::kExpertArray, "global expert count");
        out.global_expert_count = static_cast<std::uint32_t>(out.slice->global_shape.ne[2]);
        out.first_expert = out.slice->band * out.count;
      }
      if (artifact_.partition_ || a.find("first_expert") || a.find("global_expert_count")) {
        if (!artifact_.partition_ || !a.find("first_expert") || !a.find("global_expert_count") ||
            !schema::IsInt(*a.find("first_expert"), out.first_expert) ||
            !schema::IsInt(*a.find("global_expert_count"), out.global_expert_count))
          return Fail(Rule::kExpertArray, "expert partition");
      }
      auto& layer_arrays = arrays_by_layer_[*layer];
      layer_arrays.emplace_back(*first, *count);
      out.group_offset = Bytes(*group_offset);
      out.slice_bytes = Bytes(*slice);
      out.readable = Bytes(*readable);
      artifact_.expert_arrays_.push_back(std::move(out));
    }
    const auto& out = artifact_.expert_arrays_;
    // Enforce uniform group stored sizes only on layers with no heterogeneous array.
    std::set<std::uint32_t> heterogeneous_layers;
    for (const ExpertArray& a : out) {
      if (a.is_heterogeneous()) heterogeneous_layers.insert(a.layer);
    }
    for (const ExpertArray& a : out) {
      if (a.is_heterogeneous() || heterogeneous_layers.contains(a.layer)) continue;
      const Group& g0 = groups[a.first_group];
      for (std::uint32_t e = 1; e < a.count; ++e) {
        if (groups[a.first_group + e].stored != g0.stored) {
          return Fail(Rule::kExpertArray, "groups are not uniform expert groups", a.layer);
        }
      }
    }
    if (!out.empty()) {
      std::uint32_t max_count = 0;
      for (const ExpertArray& a : out) max_count = std::max(max_count, a.global_expert_count);
      if (max_count != artifact_.model_.expert_count) {
        return Fail(Rule::kExpertArray, "max expert array count differs from model.expert_count");
      }
    }
    for (std::size_t i = 1; i < out.size(); ++i) {
      if (std::pair(out[i - 1].first_group, out[i - 1].group_offset) >=
          std::pair(out[i].first_group, out[i].group_offset)) {
        return Fail(Rule::kCanonical, "expert_arrays not in canonical order or duplicated", i);
      }
    }
    return {};
  }

  // Roles against array names and expert coverage.
  Step CheckBindings() {
    for (const ExpertArray& a : artifact_.expert_arrays_) {
      if (roles_.contains(a.name)) {
        return Fail(Rule::kSchema, "a role names an expert array");
      }
    }
    std::vector<std::pair<std::uint64_t, std::uint64_t>> covered_want;
    for (const auto& [layer, arrays] : arrays_by_layer_) {
      for (const auto& a : arrays) {
        if (a != arrays.front()) {
          return Fail(Rule::kExpertArray, "a layer's arrays disagree on their expert groups",
                      layer);
        }
      }
      for (std::uint64_t e = 0; e < arrays.front().second; ++e) {
        covered_want.emplace_back(layer, e);
      }
    }
    const std::vector<std::pair<std::uint64_t, std::uint64_t>> covered(expert_seen_.begin(),
                                                                       expert_seen_.end());
    std::ranges::sort(covered_want);
    if (covered != covered_want) {
      return Fail(Rule::kExpertArray, "expert groups without a covering array");
    }
    return {};
  }

  // Aligned, non-overlapping readable ranges inside each group, the last
  // ending at used_bytes.
  Step CheckPlacement() {
    const auto& mapping = artifact_.mirror_groups_;
    if (!mapping.empty()) {
      const auto count = spans_.size();
      for (std::size_t i = 0; i < count; ++i) {
        auto peer = mapping[spans_[i].group];
        if (peer == UINT32_MAX) continue;
        if (peer <= spans_[i].group) return Fail(Rule::kSchema, "resource in mirror");
        auto copy = spans_[i];
        copy.group = peer;
        spans_.push_back(std::move(copy));
      }
    }
    std::ranges::sort(spans_, SpanLess);
    const auto& groups = artifact_.layout_.groups;
    std::size_t s = 0;
    for (std::uint32_t gid = 0; gid < groups.size(); ++gid) {
      const Group& g = groups[gid];
      if (s >= spans_.size() || spans_[s].group != gid) {
        return Fail(Rule::kBounds, "an empty group", gid);
      }
      std::uint64_t end = 0;
      for (; s < spans_.size() && spans_[s].group == gid; ++s) {
        const Span& span = spans_[s];
        if (span.offset % kMemberAlignment != 0) {
          return Fail(Rule::kAlignment, "a resource off its member alignment", gid);
        }
        if (span.offset < end) {
          return Fail(Rule::kOverlap, "readable ranges overlap", gid);
        }
        // Both are at most 2^63 - 1, so the sum fits.
        if (span.offset + span.readable > g.stored.value()) {
          return Fail(Rule::kBounds, "a readable range outside its group", gid);
        }
        end = span.offset + span.readable;
      }
      if (end != g.used.value()) {
        return Fail(Rule::kBounds, "used_bytes is not the last readable end", gid);
      }
    }
    return {};
  }

  // The manifest's transformations describe the index exactly.
  Step CheckTransformationsMatch() {
    std::vector<std::pair<std::string_view, std::uint64_t>> want_slices;
    want_slices.reserve(artifact_.expert_arrays_.size());
    for (const ExpertArray& a : artifact_.expert_arrays_) {
      want_slices.emplace_back(a.name, a.count);
    }
    std::ranges::sort(want_slices);
    std::ranges::sort(slices_);
    if (slices_ != want_slices) {
      return Fail(Rule::kSchema, "expert-slice transformations disagree with the index");
    }
    std::vector<std::pair<std::string_view, std::string_view>> want_dedupes;
    for (const Resource& r : artifact_.resources_) {
      for (std::size_t k = 1; k < r.roles.size(); ++k) {
        want_dedupes.emplace_back(r.name, r.roles[k]);
      }
    }
    std::ranges::sort(want_dedupes);
    std::ranges::sort(dedupes_);
    if (dedupes_ != want_dedupes) {
      return Fail(Rule::kSchema, "dedupe transformations disagree with roles");
    }
    return CheckApplications();
  }

  // v1: every tensor a fold or relayout names is a resource (by its name,
  // not a tied alias, so one content has one manifest) or an expert array;
  // a tensor is relaid out from at most one layout, which is not the one
  // it has and which holds its format (a relayout is lossless only between
  // layouts of one format).
  Step CheckApplications() {
    if (applied_folds_.empty() && applied_source_folds_.empty() && applied_relayouts_.empty() &&
        applied_transcodes_.empty()) {
      return {};
    }
    // Every v1 entry has a format (CheckResourceV1, CheckExpertArrays).
    std::map<std::string_view, const format::TensorFormat*> formats;
    for (const Resource& r : artifact_.resources_) {
      formats.emplace(r.name, r.format ? &*r.format : nullptr);
    }
    for (const ExpertArray& a : artifact_.expert_arrays_) {
      formats.emplace(a.name, a.format ? &*a.format : nullptr);
    }
    const auto named = [&](std::string_view name) -> const format::TensorFormat* {
      const auto found = formats.find(name);
      return found == formats.end() ? nullptr : found->second;
    };
    std::set<std::string_view> relaid;
    std::set<std::pair<std::string_view, std::string_view>> folded;
    const auto fold_count = applied_folds_.size() + applied_source_folds_.size();
    for (std::size_t k = 0; k < fold_count + applied_relayouts_.size(); ++k) {
      const bool fold = k < fold_count;
      const Applied& a = [&]() -> const Applied& {
        if (k < applied_folds_.size()) {
          return applied_folds_[k];
        }
        if (fold) {
          return applied_source_folds_[k - applied_folds_.size()];
        }
        return applied_relayouts_[k - fold_count];
      }();
      for (const std::string_view t : a.tensors) {
        const format::TensorFormat* f = named(t);
        if (f == nullptr) {
          return Fail(Rule::kSchema, "a fold or relayout names no resource or expert array", k);
        }
        if (fold) {
          if (!folded.emplace(a.name, t).second)
            return Fail(Rule::kSchema, "source and importer folds overlap", k);
          continue;
        }
        if (!relaid.insert(t).second) {
          return Fail(Rule::kSchema, "a tensor relaid out from two layouts", k);
        }
        format::TensorFormat before = *f;
        before.layout = a.from;
        if (f->layout == a.from || !format::Validate(before)) {
          return Fail(Rule::kRepr, "a relayout from its own layout, or one its format has not", k);
        }
      }
    }
    for (const Applied& a : applied_folds_) {
      artifact_.folds_.push_back(
          {.name = std::string(a.name), .tensors = {a.tensors.begin(), a.tensors.end()}});
    }
    for (const Applied& a : applied_source_folds_) {
      artifact_.source_folds_.push_back(
          {.name = std::string(a.name), .tensors = {a.tensors.begin(), a.tensors.end()}});
    }
    for (const Applied& a : applied_relayouts_) {
      artifact_.relayouts_.push_back(
          {.from = a.from, .tensors = {a.tensors.begin(), a.tensors.end()}});
    }
    std::set<std::string_view> transcoded;
    for (std::size_t k = 0; k < applied_transcodes_.size(); ++k) {
      const AppliedTranscode& tc = applied_transcodes_[k];
      for (const std::string_view t : tc.tensors) {
        const format::TensorFormat* f = named(t);
        if (f == nullptr) {
          return Fail(Rule::kSchema, "a transcode names no resource or expert array", k);
        }
        if (!transcoded.insert(t).second) {
          return Fail(Rule::kSchema, "a tensor transcoded twice", k);
        }
        if (f->encoding != tc.to) {
          return Fail(Rule::kRepr, "a transcode's target encoding disagrees with its tensor", k);
        }
      }
      artifact_.transcodes_.push_back(
          {.from = tc.from, .to = tc.to, .tensors = {tc.tensors.begin(), tc.tensors.end()}});
    }
    return {};
  }

  // --- shard headers (layout.py expected_shard_header and _check_shard)

  // The one header the index implies for shard `shard`: resources in
  // offset order, a single zero pad per gap numbered in order, then spaces
  // up to the 4 KiB-aligned data offset.
  std::expected<std::string, Error> ExpectedHeader(std::uint32_t shard) const {
    // The 8-byte length comes first; it is filled in at the end.
    std::string text(8, '\0');
    text += kShardPrefixV1;
    std::uint64_t size = text.size() - 8 + 1;  // the JSON, with its closing brace
    std::uint64_t pads = 0;
    std::string piece;
    const auto add = [&](std::string_view name, std::string_view dtype,
                         std::span<const std::uint64_t> shape, std::uint64_t start,
                         std::uint64_t end) -> Step {
      if (!schema::IsName(name) && !schema::IsSliceName(name) && !schema::IsPadName(name)) {
        return Fail(Rule::kSchema, "an unrepresentable entry name", shard);
      }
      piece.clear();
      piece += ",\"";
      piece += name;
      piece += R"(":{"dtype":")";
      piece += dtype;
      piece += R"(","shape":[)";
      for (std::size_t k = 0; k < shape.size(); ++k) {
        if (k > 0) {
          piece += ',';
        }
        piece += std::to_string(shape[k]);
      }
      piece += R"(],"data_offsets":[)";
      piece += std::to_string(start);
      piece += ',';
      piece += std::to_string(end);
      piece += "]}";
      size += piece.size();
      if (size > kMaxShardHeader) {
        return Fail(Rule::kContainer, "shard header over the upstream cap", shard);
      }
      text += piece;
      return {};
    };
    const auto pad = [&](std::uint64_t start, std::uint64_t end) -> Step {
      const std::string name = "~pad." + std::to_string(pads++);
      const std::array<std::uint64_t, 1> shape = {end - start};
      return add(name, "U8", shape, start, end);
    };
    const auto& groups = artifact_.layout_.groups;
    const auto first_span = [&](std::uint32_t gid) {
      return std::ranges::lower_bound(spans_, gid, {}, &Span::group);
    };
    // Groups are in shard order (CheckGroups), so a shard's are contiguous.
    const auto first_group = std::ranges::lower_bound(groups, shard, {}, &Group::shard);
    for (auto gid = static_cast<std::uint32_t>(first_group - groups.begin());
         gid < groups.size() && groups[gid].shard == shard; ++gid) {
      const Group& g = groups[gid];
      std::uint64_t cursor = g.offset.value();
      for (auto it = first_span(gid); it != spans_.end() && it->group == gid; ++it) {
        const std::uint64_t at = g.offset.value() + it->offset;
        if (at > cursor) {
          if (auto ok = pad(cursor, at); !ok) {
            return Pass(ok);
          }
        }
        if (auto ok = add(it->name, it->view.dtype, it->view.shape, at, at + it->bytes); !ok) {
          return Pass(ok);
        }
        cursor = at + it->bytes;
      }
      const std::uint64_t end = g.offset.value() + g.stored.value();
      if (end > cursor) {
        if (auto ok = pad(cursor, end); !ok) {
          return Pass(ok);
        }
      }
    }
    text += '}';
    const std::uint64_t data_offset = AlignUp(text.size(), kFileAlignment);
    if (data_offset - 8 > kMaxShardHeader) {
      return Fail(Rule::kContainer, "shard header over the upstream cap", shard);
    }
    const std::uint64_t length = data_offset - 8;
    for (std::size_t k = 0; k < 8; ++k) {
      text[k] = static_cast<char>((length >> (8U * k)) & 0xFFU);
    }
    text.resize(data_offset, ' ');
    return text;
  }

  Step CheckShards() {
    const auto& shards = artifact_.layout_.shards;
    for (std::uint32_t i = 0; i < shards.size(); ++i) {
      const Shard& s = shards[i];
      auto expected = ExpectedHeader(i);
      if (!expected) {
        return Pass(expected);
      }
      if (expected->size() != s.data_offset.value()) {
        return Fail(Rule::kContainer, "the data offset is not the canonical one", i);
      }
      const ListedFile* file = FindFile(s.path);
      if (!artifact_.Covered(i)) {
        if (base::Sha256().Update(*expected).Finish() != s.header_sha256)
          return Fail(Rule::kHash, "absent cell header digest", i);
        artifact_.shard_bytes_.push_back(file->bytes.value());
        continue;
      }
      struct stat status{};
      auto fd = OpenRegular(data_.get(), s.path.c_str() + 5, status, i);
      if (!fd) {
        return Pass(fd);
      }
      if (static_cast<std::uint64_t>(status.st_size) != file->bytes.value()) {
        return Fail(Rule::kFileSize, "size differs from the manifest", i);
      }
      base::Sha256 hash;
      std::string got(std::min<std::size_t>(expected->size(), kReadPiece), '\0');
      for (std::size_t at = 0; at < expected->size(); at += got.size()) {
        const std::size_t n = std::min(got.size(), expected->size() - at);
        auto read = ReadAt(fd->get(), at, std::span(got).first(n), i);
        if (!read) {
          return Pass(read);
        }
        const std::string_view piece = std::string_view(got).substr(0, *read);
        if (*read != n || piece != std::string_view(*expected).substr(at, n)) {
          return Fail(Rule::kContainer, "the shard header disagrees with the index", i);
        }
        hash.Update(piece);
      }
      if (hash.Finish() != s.header_sha256) {
        return Fail(Rule::kHash, "the shard header region differs from its digest", i);
      }
      artifact_.shard_bytes_.push_back(file->bytes.value());
    }
    return {};
  }

  Step Project() {
    auto& groups = artifact_.layout_.groups;
    auto& peers = artifact_.mirror_groups_;
    const auto& mask = options_.selected;
    if (!mask.empty() && !artifact_.RequireCells(mask))
      return Fail(Rule::kFileSet, "missing selected cells");
    std::size_t count = 0;
    while (count < groups.size() && artifact_.cells_[groups[count].shard].band != 1) ++count;
    artifact_.band_runs_.resize(count);
    struct MemberView {
      Bytes *offset, *bytes, *readable;
      format::TensorFormat* format;
      format::PartRole role;
      std::optional<TensorSliceRecord>* slice;
      std::uint32_t count;
      const std::string* name;
      bool mixed;
    };
    std::map<std::uint32_t, std::vector<MemberView>> members;
    for (std::size_t i = 0; i < artifact_.external_tables_.size(); ++i) {
      auto& table = artifact_.external_tables_[i];
      std::optional<TensorSliceRecord> request;
      for (auto& r : artifact_.resources_) {
        if (r.external_table != i) continue;
        auto it = options_.local_slices.find(r.name);
        if (it == options_.local_slices.end()) continue;
        if (request && *request != it->second)
          return Fail(Rule::kRepr, "inconsistent external cuts");
        request = it->second;
      }
      if (!request) continue;
      if (request->dim != 1 || request->stacked != 1 || request->bands != 2 || request->band >= 2 ||
          table.segments.size() != 2 || table.segments.front().first_row != 0 ||
          table.segments.front().first_head != 0 ||
          table.segments[0].head_count != table.segments[1].head_count ||
          table.segments.back().first_row + table.segments.back().valid_rows != table.rows)
        return Fail(Rule::kRepr, "invalid paired external segments");
      auto segment = table.segments[request->band];
      table.row_data_offset += segment.first_row * table.data_row_bytes;
      table.scale_offset += segment.first_row * table.scale_row_bytes;
      table.rows = segment.valid_rows;
      table.row_data_bytes = table.rows * table.data_row_bytes;
      table.scale_bytes = table.rows * table.scale_row_bytes;
      table.segments = {segment};
      for (auto& r : artifact_.resources_) {
        if (r.external_table != i) continue;
        if (!options_.local_slices.contains(r.name) || !r.rows || !r.format)
          return Fail(Rule::kRepr, "missing external cut");
        r.slice = request;
        r.slice->global_shape = r.format->shape;
        r.format->shape.ne[1] = table.rows;
        r.bytes = r.readable =
            Bytes(r.external_part == ExternalTablePart::kScales ? table.scale_bytes
                                                                : table.row_data_bytes);
      }
    }
    for (auto& r : artifact_.resources_)
      if (!r.is_external())
        members[r.group].push_back(
            {&r.offset, &r.bytes, &r.readable, &*r.format, r.part, &r.slice, 1, &r.name, false});
    for (auto& a : artifact_.expert_arrays_)
      members[a.first_group].push_back({&a.group_offset, &a.slice_bytes, &a.readable, &*a.format,
                                        a.part, &a.slice, a.count, &a.name, a.is_heterogeneous()});
    auto tail = [&](std::uint32_t id, std::uint64_t dest, std::uint64_t size,
                    std::uint64_t readable) {
      if (readable > size)
        artifact_.band_runs_[id].push_back({.destination = dest + size, .bytes = readable - size});
    };
    std::vector<std::uint64_t> cursors(artifact_.cells_.size());
    for (auto& [first, list] : members) {
      const auto n = list.front().count;
      if (groups[first].expert) {
        for (std::uint32_t e = 0; e < n; ++e) {
          const auto& c = artifact_.cells_[groups[first + e].shard];
          if (c.expert_half != (e >= n / 2 ? 1U : 0U) ||
              c.band != artifact_.cells_[groups[first].shard].band)
            return Fail(Rule::kExpertArray, "inconsistent expert cell", first + e);
        }
      }
      if (first >= count || n > count - first) return Fail(Rule::kBounds, "virtual group");
      const auto other = peers.empty() ? UINT32_MAX : peers[first];
      if (other == UINT32_MAX) {
        for (auto& m : list)
          if (*m.slice) return Fail(Rule::kSchema, "slice lacks mirror");
        if (!std::ranges::any_of(
                list, [&](const auto& m) { return options_.local_slices.contains(*m.name); }))
          continue;
        std::ranges::sort(list, {}, [](auto& m) { return m.offset->value(); });
        std::uint64_t used = 0;
        for (auto& m : list) {
          if (m.mixed || m.count != n) return Fail(Rule::kRepr, "mixed local slice geometry");
          auto width = m.bytes->value(), period = width, skip = std::uint64_t{0};
          auto size = width, readable = m.readable->value();
          if (auto it = options_.local_slices.find(*m.name); it != options_.local_slices.end()) {
            auto cut = it->second;
            auto global = *m.format;
            cut.global_shape = global.shape;
            if (groups[first].expert) {
              cut.global_shape.rank = 3;
              cut.global_shape.ne[2] = n;
            }
            auto stripe =
                format::SlicePartStripes(global, m.role, cut.dim, cut.band, 2, cut.stacked);
            auto local = format::SliceFormat(global, cut.dim, 2);
            if (!stripe || !local || !stripe->width || !stripe->period ||
                stripe->bytes != m.bytes->value() || stripe->bytes % stripe->period ||
                (stripe->source_stride && (stripe->source_stride % stripe->period ||
                                           stripe->local_stride * 2 != stripe->source_stride)))
              return Fail(Rule::kRepr, "unsupported local stripe");
            width = stripe->width;
            period = stripe->period;
            skip = stripe->skip;
            size = stripe->bytes / period * width;
            readable = stripe->readable;
            *m.slice = cut;
            *m.format = *local;
          }
          auto dest = AlignUp(used, kMemberAlignment);
          for (std::uint32_t e = 0; e < n; ++e) {
            const auto& physical = groups[first + e];
            const auto& shard = artifact_.layout_.shards[physical.shard];
            artifact_.band_runs_[first + e].push_back(
                {shard.data_offset.value() + physical.offset.value() + m.offset->value() + skip,
                 dest, width, size, physical.shard, period});
            tail(first + e, dest, size, readable);
          }
          used = dest + readable;
          *m.offset = Bytes(dest);
          *m.bytes = Bytes(size);
          *m.readable = Bytes(readable);
        }
        for (std::uint32_t e = 0; e < n; ++e) {
          auto& group = groups[first + e];
          group.offset = Bytes(cursors[group.shard]);
          group.used = Bytes(used);
          group.stored = Bytes(AlignUp(used, kFileAlignment));
          cursors[group.shard] += group.stored.value();
          group.chunks = static_cast<std::uint32_t>(Chunks(group.stored.value()));
        }
        continue;
      }
      const auto& g = groups[first];
      const auto& mirror = groups[other];
      bool one = !mask.empty() && mask[g.shard] != mask[mirror.shard];
      const bool second = one && mask[mirror.shard] == '1';
      std::ranges::sort(list, {}, [](auto& m) { return m.offset->value(); });
      std::uint64_t used = 0;
      for (auto& m : list) {
        if (!*m.slice || (*m.slice)->band != 0 || (*m.slice)->bands != 2 ||
            (*m.slice)->dim > (g.expert ? 1 : 2) || m.count != n)
          return Fail(Rule::kSchema, "invalid band member");
        auto f = *m.format;
        auto slice = **m.slice;
        f.shape = slice.global_shape;
        if (g.expert) {
          f.shape.rank = 2;
          f.shape.ne[2] = 1;
        }
        auto stripe = format::SlicePartStripes(f, m.role, slice.dim, 0, 2, slice.stacked);
        auto parts = format::PartsOf(f);
        auto part = parts ? parts->Find(m.role) : std::nullopt;
        const bool replicated = stripe && stripe->period == stripe->width;
        const unsigned copies = replicated ? 1 : 2;
        if (!stripe || !part || !stripe->width || stripe->period != copies * stripe->width ||
            part->bytes != copies * m.bytes->value() || m.bytes->value() % stripe->width)
          return Fail(Rule::kRepr, "unsupported cell stripes");
        const auto dest = AlignUp(used, kMemberAlignment);
        auto requested = options_.local_slices.find(*m.name);
        std::uint64_t source_skip = 0;
        if (!one && requested != options_.local_slices.end() && !g.expert && slice.dim == 1 &&
            requested->second.dim == 2) {
          // Older cells stripe each group across both column bands. A rank
          // needs the same contiguous group range from each physical band.
          auto cut = requested->second;
          auto local = format::SliceFormat(f, 2, 2);
          if (!local || f.shape.rank != 3 || cut.bands != 2 || cut.band >= 2 ||
              cut.stacked != slice.stacked)
            return Fail(Rule::kRepr, "invalid group projection");
          auto local_parts = format::PartsOf(*local);
          auto projected = local_parts ? local_parts->Find(m.role) : std::nullopt;
          if (!projected || projected->bytes * 2 != part->bytes ||
              projected->bytes % stripe->period)
            return Fail(Rule::kRepr, "group cut crosses a band stripe");
          source_skip = cut.band * (projected->bytes / copies);
          cut.global_shape = f.shape;
          *m.slice = cut;
          f = *local;
          part = projected;
        } else if (one || requested != options_.local_slices.end()) {
          if (requested == options_.local_slices.end() || requested->second.dim != slice.dim ||
              requested->second.stacked != slice.stacked || requested->second.band > 1 ||
              (one && requested->second.band != (second ? 1U : 0U)))
            return Fail(Rule::kRepr, "placement disagrees with cell axis");
          (*m.slice)->band = requested->second.band;
          if (one) continue;
          // A different member needs both files. This part still consumes
          // only its own compact band in the local group.
          for (std::uint32_t e = 0; e < n; ++e) {
            auto id = first + e;
            if (peers[id] == UINT32_MAX) return Fail(Rule::kBounds, "missing band group");
            const auto& physical = groups[requested->second.band ? peers[id] : id];
            const auto& shard = artifact_.layout_.shards[physical.shard];
            artifact_.band_runs_[id].push_back(
                {shard.data_offset.value() + physical.offset.value() + m.offset->value(), dest,
                 m.bytes->value(), m.bytes->value(), physical.shard, m.bytes->value()});
            tail(id, dest, m.bytes->value(), m.readable->value());
          }
          used = dest + m.readable->value();
          *m.offset = Bytes(dest);
          continue;
        } else {
          m.slice->reset();
        }
        if (part->readable > schema::kMaxInt - dest)
          return Fail(Rule::kBounds, "virtual extent overflow");
        for (std::uint32_t e = 0; e < n; ++e) {
          auto id = first + e;
          if (peers[id] == UINT32_MAX) return Fail(Rule::kBounds, "missing expert mirror");
          for (unsigned b = 0; b < copies; ++b) {
            const auto& physical = groups[b ? peers[id] : id];
            const auto& shard = artifact_.layout_.shards[physical.shard];
            artifact_.band_runs_[id].push_back(
                {shard.data_offset.value() + physical.offset.value() + m.offset->value() +
                     source_skip,
                 dest + b * stripe->width, stripe->width, part->bytes / copies, physical.shard,
                 replicated ? stripe->width : 0});
          }
          tail(id, dest, part->bytes, part->readable);
        }
        used = dest + part->readable;
        *m.offset = Bytes(dest);
        *m.bytes = Bytes(part->bytes);
        *m.readable = Bytes(part->readable);
        *m.format = f;
      }
      for (std::uint32_t e = 0; e < n; ++e) {
        auto id = first + e;
        if (peers[id] == UINT32_MAX) return Fail(Rule::kBounds, "missing band group");
        auto& group = groups[id];
        if (one) {
          if (second) group = groups[peers[id]];
          continue;
        }
        group.offset = Bytes(cursors[group.shard]);
        group.used = Bytes(used);
        group.stored = Bytes(AlignUp(used, kFileAlignment));
        cursors[group.shard] += group.stored.value();
        group.chunks = static_cast<std::uint32_t>(Chunks(group.stored.value()));
      }
    }
    groups.resize(count);
    return {};
  }
  void Finish() {
    auto& roles = artifact_.roles_;
    for (std::uint32_t i = 0; i < artifact_.resources_.size(); ++i) {
      for (const std::string& role : artifact_.resources_[i].roles) {
        roles.emplace_back(role, i);
      }
    }
    std::ranges::sort(roles);
    auto& arrays = artifact_.array_names_;
    for (std::uint32_t i = 0; i < artifact_.expert_arrays_.size(); ++i) {
      arrays.emplace_back(artifact_.expert_arrays_[i].name, i);
    }
    std::ranges::sort(arrays);
  }

  // A v1 fold or relayout as the manifest records it, its strings views
  // into the manifest's bytes.
  struct Applied {
    std::string_view name;                         // a fold's
    format::Layout from = format::Layout::kDense;  // a relayout's
    std::vector<std::string_view> tensors;
  };

  std::filesystem::path root_path_;
  OpenOptions options_;
  bool legacy_ = false;
  Artifact artifact_;
  FileDescriptor data_;
  FileDescriptor meta_;
  std::size_t budget_ = kMaxDirectoryEntries;
  std::vector<std::string> present_;
  std::string manifest_bytes_;
  json::Document manifest_;
  std::string index_bytes_;
  json::Document index_;
  std::vector<std::pair<std::string_view, std::string_view>> dedupes_;
  std::vector<std::pair<std::string_view, std::uint64_t>> slices_;
  struct AppliedTranscode {
    format::Encoding from = format::Encoding::kBF16;
    format::Encoding to = format::Encoding::kQ4_K;
    std::vector<std::string_view> tensors;
  };
  std::vector<Applied> applied_folds_;
  std::vector<Applied> applied_source_folds_;
  std::vector<Applied> applied_relayouts_;
  std::vector<AppliedTranscode> applied_transcodes_;
  std::uint64_t applied_tensors_ = 0;
  std::uint64_t total_chunks_ = 0;
  std::uint64_t entries_ = 0;
  // Ordered sets, not hash sets: their keys come from the artifact, which
  // could choose them to collide in a fixed hash and make each insert linear.
  std::set<std::string_view> names_;
  std::set<std::string_view> roles_;
  std::set<std::pair<std::uint64_t, std::uint64_t>> expert_seen_;
  std::map<std::uint64_t, std::vector<std::pair<std::uint64_t, std::uint64_t>>> arrays_by_layer_;
  std::vector<Span> spans_;
};

std::expected<Artifact, Error> Artifact::Open(const std::filesystem::path& root,
                                              const OpenOptions& options) {
  Opener opener(root, options);
  return opener.Run();
}

std::expected<Artifact, Error> Artifact::OpenLegacy(const std::filesystem::path& root) {
  Opener opener(root, {}, true);
  return opener.Run();
}

std::optional<std::uint32_t> Artifact::FindResource(std::string_view role) const {
  const auto found = std::ranges::lower_bound(
      roles_, role, {}, [](const auto& entry) { return std::string_view(entry.first); });
  if (found == roles_.end() || found->first != role) {
    return std::nullopt;
  }
  return found->second;
}

std::optional<std::uint32_t> Artifact::FindExpertArray(std::string_view name) const {
  const auto found = std::ranges::lower_bound(
      array_names_, name, {}, [](const auto& entry) { return std::string_view(entry.first); });
  if (found == array_names_.end() || found->first != name) {
    return std::nullopt;
  }
  return found->second;
}

std::expected<Placement, Error> Artifact::ResourcePlacement(std::uint32_t resource) const {
  if (resource >= resources_.size()) {
    return Fail(Rule::kBounds, "no such resource", resource);
  }
  const Resource& r = resources_[resource];
  if (r.is_external()) {
    return Fail(Rule::kBounds, "external resource has no shard placement", resource);
  }
  auto closure = ClosureOf(layout_, r.group, r.offset, r.readable);
  if (!closure) {
    return std::unexpected(closure.error());
  }
  return Placement{.group = r.group,
                   .offset = r.offset,
                   .bytes = r.bytes,
                   .readable = r.readable,
                   .closure = *closure};
}

std::expected<Placement, Error> Artifact::SlicePlacement(std::uint32_t array,
                                                         std::uint32_t expert) const {
  if (array >= expert_arrays_.size()) {
    return Fail(Rule::kBounds, "no such expert array", array);
  }
  const ExpertArray& a = expert_arrays_[array];
  if (expert >= a.count) {
    return Fail(Rule::kBounds, "no such expert", expert);
  }
  const std::uint32_t group = a.first_group + expert;
  const Bytes off = a.slice_offset(expert);
  const Bytes bytes = a.slice_bytes_at(expert);
  const Bytes readable = a.slice_readable_at(expert);
  auto closure = ClosureOf(layout_, group, off, readable);
  if (!closure) {
    return std::unexpected(closure.error());
  }
  return Placement{
      .group = group, .offset = off, .bytes = bytes, .readable = readable, .closure = *closure};
}

std::expected<RowGeometry, Error> Artifact::Rows(std::uint32_t resource) const {
  if (resource >= resources_.size() || !resources_[resource].rows) {
    return Fail(Rule::kBounds, "not a row table", resource);
  }
  const Resource& r = resources_[resource];
  // One matrix of addressable rows (CheckResourceV1): ne[1] rows of the
  // part's row bytes, which together are its bytes.
  if (!r.format) {
    return Fail(Rule::kBounds, "not a row table", resource);  // unreachable once validated
  }
  const auto row_bytes = format::RowBytes(*r.format, r.part);
  if (!row_bytes) {
    return Fail(Rule::kBounds, "not a row table", resource);  // unreachable once validated
  }
  return RowGeometry{.rows = r.format->shape.ne[1], .row_bytes = *row_bytes};
}

std::expected<std::vector<ChunkKey>, Error> Artifact::RowChunks(
    std::uint32_t resource, std::span<const std::uint64_t> rows) const {
  auto geometry = Rows(resource);
  if (!geometry) {
    return std::unexpected(geometry.error());
  }
  const Resource& r = resources_[resource];
  if (r.is_external()) {
    return Fail(Rule::kBounds, "external resource has no shard chunks", resource);
  }
  std::vector<ChunkKey> out;
  for (const std::uint64_t row : rows) {
    if (row >= geometry->rows) {
      return Fail(Rule::kBounds, "a row outside the table", row);
    }
    // row < rows, so row * row_bytes <= bytes.
    const Bytes start(r.offset.value() + (row * geometry->row_bytes));
    auto closure = ClosureOf(layout_, r.group, start, Bytes(geometry->row_bytes));
    if (!closure) {
      return std::unexpected(closure.error());
    }
    for (std::uint32_t k = closure->first; k <= closure->last; ++k) {
      out.push_back({.group = r.group, .chunk = k});
    }
  }
  std::ranges::sort(out);
  const auto [first, last] = std::ranges::unique(out);
  out.erase(first, last);
  return out;
}

std::expected<FileDescriptor, Error> Artifact::OpenShardForDirectRead(std::uint32_t shard) const {
  if (!Covered(shard)) {
    return Fail(Rule::kBounds, "no such shard", shard);
  }
  FileDescriptor data(
      ::openat(root_.get(), "data", O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
  if (!data.valid()) {
    return Fail(Rule::kFileType, "the data directory is gone or replaced", shard);
  }
  // Non-blocking until it is known to be the regular file validated at
  // open; then blocking, since io_uring would honour O_NONBLOCK.
  const auto opened =
      platform::OpenForDirectRead(data.get(), layout_.shards[shard].path.c_str() + 5);
  if (!opened) {
    return Fail(opened.error() == EINVAL ? Rule::kIo : Rule::kFileType,
                "cannot open the shard for direct reads", shard);
  }
  FileDescriptor fd(opened->fd);
  struct stat status{};
  if (::fstat(fd.get(), &status) != 0) {
    return Fail(Rule::kIo, "fstat failed", shard);
  }
  if (!S_ISREG(status.st_mode)) {
    return Fail(Rule::kFileType, "the shard is not a regular file", shard);
  }
  if (std::cmp_not_equal(status.st_size, shard_bytes_[shard])) {
    return Fail(Rule::kFileSize, "the shard's size differs from its installed manifest", shard);
  }
  const int flags = ::fcntl(fd.get(), F_GETFL);
  if (flags < 0 || ::fcntl(fd.get(), F_SETFL, flags & ~O_NONBLOCK) != 0) {
    return Fail(Rule::kIo, "fcntl failed", shard);
  }
  return fd;
}

std::expected<std::string, Error> Artifact::ReadMetadata(std::string_view name) const {
  const std::string path = "meta/" + std::string(name);
  const auto listed = std::ranges::find_if(files_, [&path](const ListedFile& f) {
    return f.role == FileRole::kSourceMetadata && f.path == path;
  });
  if (name.empty() || name.contains('/') || listed == files_.end()) {
    return Fail(Rule::kFileSet, "no such kept metadata file", kNoItem);
  }
  const Item item = static_cast<Item>(listed - files_.begin());
  FileDescriptor meta(
      ::openat(root_.get(), "meta", O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
  if (!meta.valid()) {
    return Fail(Rule::kFileType, "the meta directory is gone or replaced", item);
  }
  // The listed size bounds the read (the manifest's caps bound that).
  auto bytes = ReadDocument(meta.get(), std::string(name).c_str(), listed->bytes.value(),
                            kMaxMetadataBytes, item);
  if (!bytes) {
    return Pass(bytes);
  }
  if (Sha256Of(*bytes) != listed->sha256) {
    return Fail(Rule::kHash, "kept metadata differs from its listed digest", item);
  }
  return bytes;
}

}  // namespace llmp::artifact
