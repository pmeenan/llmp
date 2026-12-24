// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The prepared-artifact reader (docs/artifact-format.md; D-009, D-018,
// D-056, D-113). Artifact::Open treats the directory as untrusted input and
// either refuses it with the violated rule or returns its validated view:
// the manifest's identity and model, the dependency groups and their
// chunks, every resource's and expert slice's place in its group, and
// coalesced direct-read plans for missing chunks. It never reads tensor
// payload.
//
// It reads format version 1 ("llmp-artifact", format_version 1): its
// resources carry their tensor's format and the part of it they hold
// (format_json.h), its manifest names the importer, the source container
// and the folds and relayouts the importer applied, and it may carry the
// model spec as a hashed document of its own, spec.json. Any other version
// is refused (kUnsupportedVersion, `item` the version found): a newer
// artifact needs a newer runtime, an older one a re-import; nothing is
// migrated (D-018, D-121; the v0 reader was removed in M3.5 U2).
//
// Open checks what the prototype verifier checks when a loader opens an
// artifact (layout.py's verify with deep=False), in its order:
//
//   - the directory (itself possibly reached through a link): holding
//     only data/ and meta/ and regular files, no links inside it, exactly
//     the files the manifest lists plus manifest.json and content.sha256;
//   - manifest.json (at most 1 MiB): strict JSON, the v1 format and
//     the spark v1 profile exactly, canonical bytes, the directory named by
//     its identity's digest and content.sha256 recording its content digest
//     (D-138, artifact/identity.h); every key and value
//     typed and patterned, lists in canonical order;
//   - every listed file's size, before anything reads it; kept metadata
//     within its caps and covered by the recorded sources;
//   - v1's spec.json, when listed (at most kMaxSpecBytes): its digest, and
//     strict canonical JSON whose root is an object. Its schema is the
//     spec module's (spec/stored.h), which comes after this one in the
//     layers; so is checking the applied folds' names against the fold
//     catalog;
//   - index.json (at most 64 MiB): its manifest digest, strict canonical
//     JSON, the profile's header, shards, groups tiling each shard in
//     order with chunks numbered in group order, resources and expert
//     arrays sized by their representations (v0) or formats (v1),
//     aligned, inside their groups and not overlapping, EXL3 closure (v0),
//     expert structure, and the manifest's model and transformations
//     agreeing with it;
//   - each shard's header: rebuilt from the index and compared byte for
//     byte, never parsed, and its digest checked.
//
// Deep verification (payload, chunk and kept-metadata digests, zero pads)
// is install-time work (D-054) and not done here. Nor are kept metadata
// files' contents read: in particular a kept `.kv.gguf` is not parsed
// (the prototype's loader-open does parse it); the reader does not use
// them, and whatever does must validate them.
//
// Caps bound every allocation by the documents' size limits: 2^19
// resources plus expert slices plus alias roles, 2^18 groups, 8 alias
// roles per resource, 2^18 tensors named by v1's folds and relayouts,
// 100,000,000-byte shard headers, 2^16 directory entries.

#ifndef LLMP_ARTIFACT_ARTIFACT_H_
#define LLMP_ARTIFACT_ARTIFACT_H_

#include <cstdint>
#include <expected>
#include <filesystem>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "artifact/error.h"
#include "artifact/identity.h"
#include "artifact/layout.h"
#include "base/bytes.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"

namespace llmp::artifact {

// A row table's geometry: 2-D only.
struct RowGeometry {
  std::uint64_t rows = 0;
  std::uint64_t row_bytes = 0;
};

// A validated reference to one immutable external paired row table (e.g.
// DeepSeek-V4.1's `layers.{1,14}.engram.embed` backed by a shared shard).
struct PartitionChoiceRecord {
  std::uint16_t component = 0;
  std::uint8_t option = 0;
  std::vector<std::uint32_t> devices{};
};
struct ArtifactPartition : IdentityPartition {
  std::vector<PartitionChoiceRecord> choices{};
};
std::expected<void, Error> CheckPairAgreement(const ArtifactPartition& a,
                                              const ArtifactPartition& b);
// A compact run of bytes in one physical shard. A whole projection
// interleaves its width-byte rows at a destination pitch of twice width.
// A nonzero source_pitch selects compact output from a G=1 input.
struct BandRun {
  // A zero width denotes a zero fill of bytes at destination, with no file read.
  std::uint64_t file = 0, destination = 0, width = 0, bytes = 0;
  std::uint32_t shard = 0;
  // When set, compact a stripe from a whole G=1 part instead.
  std::uint64_t source_pitch = 0;
};
struct CellRecord {
  std::optional<std::uint32_t> layer{};
  std::string kind{};
  std::optional<std::uint32_t> band{}, expert_half{};
  std::vector<std::uint32_t> shards{};
  std::string Name() const;
};
struct TensorSliceRecord {
  std::uint8_t dim = 0;
  std::uint32_t band = 0, bands = 1;
  std::uint8_t stacked = 1;
  format::Shape global_shape{};
  bool operator==(const TensorSliceRecord&) const = default;
};
struct ExternalTableSegment {
  std::uint32_t first_head = 0, head_count = 0;
  std::uint64_t first_row = 0, valid_rows = 0;
  Digest sha256{};
  std::vector<std::uint64_t> offsets{};
  bool operator==(const ExternalTableSegment&) const = default;
};
struct ExternalTableRef {
  std::string name;            // logical stem, e.g. "layers.1.engram.embed"
  std::string shard_filename;  // plain filename, e.g. "model-00047-of-00048.safetensors"
  Bytes file_bytes;
  Digest file_sha256{};
  std::uint64_t rows = 0;
  std::uint64_t row_data_offset = 0;
  std::uint64_t row_data_bytes = 0;
  format::Encoding data_encoding = format::Encoding::kF8E4M3;
  std::uint64_t data_row_bytes = 0;
  std::uint64_t scale_offset = 0;
  std::uint64_t scale_bytes = 0;
  format::Encoding scale_encoding = format::Encoding::kE8M0;
  std::uint64_t scale_row_bytes = 0;
  std::uint32_t block_size = 32;

  std::vector<ExternalTableSegment> segments{};
  bool operator==(const ExternalTableRef&) const = default;
};

inline constexpr std::uint64_t kMaxManifestBytes = std::uint64_t{1} << 20U;
inline constexpr std::uint64_t kMaxIndexBytes = std::uint64_t{64} << 20U;
inline constexpr std::uint64_t kMaxMetadataBytes = std::uint64_t{64} << 20U;
inline constexpr std::uint64_t kMaxMetadataTotal = std::uint64_t{128} << 20U;
inline constexpr std::uint64_t kMaxShardHeader = 100'000'000;
inline constexpr std::uint64_t kMaxEntries = std::uint64_t{1} << 18U;
// One logical expert contributes a slice per physical part. Keep this
// bound separate from the number of groups and unexpanded schema entries.
inline constexpr std::uint64_t kMaxExpandedEntries = std::uint64_t{1} << 19U;
inline constexpr std::uint64_t kMaxAliases = 8;
inline constexpr std::uint64_t kMaxExperts = std::uint64_t{1} << 20U;
inline constexpr std::uint64_t kMaxLayer = std::uint64_t{1} << 20U;
inline constexpr std::uint64_t kMaxDirectoryEntries = std::uint64_t{1} << 16U;
// v1's spec.json; spec::kMaxSpecBytes (spec/stored.cc checks they agree).
inline constexpr std::uint64_t kMaxSpecBytes = std::uint64_t{4} << 20U;
// The artifact format version this build reads.
inline constexpr std::uint32_t kFormatVersion = 1;

// An owned file descriptor.
class FileDescriptor {
 public:
  FileDescriptor() = default;
  explicit FileDescriptor(int fd) : fd_(fd) {}
  FileDescriptor(const FileDescriptor&) = delete;
  FileDescriptor& operator=(const FileDescriptor&) = delete;
  FileDescriptor(FileDescriptor&& other) noexcept : fd_(std::exchange(other.fd_, -1)) {}
  FileDescriptor& operator=(FileDescriptor&& other) noexcept;
  ~FileDescriptor();

  int get() const { return fd_; }
  bool valid() const { return fd_ >= 0; }
  // The descriptor, no longer owned (the caller closes it).
  int release() { return std::exchange(fd_, -1); }

 private:
  int fd_ = -1;
};

struct Model {
  std::string architecture;
  std::uint32_t expert_count = 0;
  // The container the importer read ("gguf", "safetensors", "mlx", "exl3").
  std::string container;
};

struct Source {
  std::string name;
  Bytes bytes;
  Digest sha256{};
};

enum class FileRole : std::uint8_t { kIndex, kShard, kSourceMetadata, kSpec };

struct ListedFile {
  std::string path;
  FileRole role = FileRole::kShard;
  Bytes bytes;
  Digest sha256{};
};

// The manifest's `importer`: its name, version, build identity and the
// SHA-256 of the options it ran with.
// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
// includers.
struct Converter {
  std::string name;
  std::string version;
  std::string build{};
  Digest options_sha256{};
  std::string mapping_architecture{};
  std::uint32_t mapping_version = 0;
  // An import A/B's variant tag (D-138), empty when none.
  std::string variant{};
};
// NOLINTEND(readability-redundant-member-init)

enum class ExternalTablePart : std::uint8_t { kNone, kData, kScales };

struct Resource {
  static constexpr std::uint32_t kExternalGroup = std::numeric_limits<std::uint32_t>::max();
  std::string name;
  std::vector<std::string> roles;  // the name, then tied aliases, sorted
  std::uint32_t group = 0;
  Bytes offset;  // within the group, 256-byte aligned (0 for external tables)
  Bytes bytes;
  Bytes readable;  // bytes plus the backend's over-read (zero pad)
  // The format of the tensor it holds a part of, and that part.
  std::optional<format::TensorFormat> format;
  format::PartRole part = format::PartRole::kData;
  bool rows = false;  // a row table (`access: "rows"`)
  // When set, this resource is backed directly by `external_tables()[*external_table]`
  // with no shard group or copied payload in `data/NNNNN.safetensors`.
  std::optional<std::uint32_t> external_table{};
  ExternalTablePart external_part = ExternalTablePart::kNone;
  std::optional<TensorSliceRecord> slice{};
  // Physical axis retained when the whole view clears its logical slice.
  std::optional<std::uint8_t> band_dim{};
  bool is_external() const noexcept { return external_table.has_value(); }
};

// One slice of a heterogeneous expert array (when experts in one MoE layer /
// projection hold mixed bit-widths or formats without widening, D-108).
struct ExpertSlice {
  Bytes group_offset;
  Bytes slice_bytes;
  Bytes readable;
  format::TensorFormat format{};
};

// A sliced expert tensor: slice e lives in group first_group + e at
// slice_offset(e). When `slices` is empty (homogeneous fast path), every
// expert shares `group_offset`, `slice_bytes`, `readable` and `format`.
struct ExpertArray {
  std::string name;
  std::uint32_t layer = 0;
  std::uint32_t count = 0;
  std::uint32_t first_group = 0;
  Bytes group_offset;
  Bytes slice_bytes;
  Bytes readable;
  // One slice's format (at most two dimensions) and the part each slice
  // holds, as for a resource. When heterogeneous, equals slices[0].format.
  std::optional<format::TensorFormat> format;
  format::PartRole part = format::PartRole::kData;
  // Empty when homogeneous; length `count` when experts have mixed widths/formats.
  std::vector<ExpertSlice> slices{};

  std::uint32_t first_expert = 0, global_expert_count = 0;
  std::optional<TensorSliceRecord> slice{};
  bool is_heterogeneous() const { return !slices.empty(); }
  Bytes slice_offset(std::uint32_t e) const {
    return slices.empty() ? group_offset : slices[e].group_offset;
  }
  Bytes slice_bytes_at(std::uint32_t e) const {
    return slices.empty() ? slice_bytes : slices[e].slice_bytes;
  }
  Bytes slice_readable_at(std::uint32_t e) const {
    return slices.empty() ? readable : slices[e].readable;
  }
  const format::TensorFormat& slice_format_at(std::uint32_t e) const {
    return slices.empty() ? *format : slices[e].format;
  }
};

// v1: a fold the importer applied (a name from the fold catalog,
// spec/spec.h's FoldInfo) and the tensors it applied it to, by resource
// name or expert array name, sorted.
struct AppliedFold {
  std::string name;
  std::vector<std::string> tensors;
};

// v1: tensors the importer relaid out losslessly from layout `from` into
// the one their format records.
struct Relayout {
  format::Layout from = format::Layout::kDense;
  std::vector<std::string> tensors;  // sorted
};

// v1: tensors the importer explicitly transcoded (opt-in lossy quantization,
// D-108 Clause 4) from encoding `from` into encoding `to`.
struct Transcode {
  format::Encoding from = format::Encoding::kBF16;
  format::Encoding to = format::Encoding::kQ4_K;
  std::vector<std::string> tensors;  // sorted
};

// Where a resource or slice lives: its byte range in its group and the
// chunks its readable range needs.
struct Placement {
  std::uint32_t group = 0;
  Bytes offset;
  Bytes bytes;
  Bytes readable;
  Closure closure{};
};

// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
// includers.
struct OpenOptions {
  // The ID the manifest's identity must hash to (artifact/identity.h); by
  // default the directory's name.
  std::optional<std::string> expected_id;
  // The content digest the manifest must have (hex), beyond the one its
  // content.sha256 records: what a caller holding it from elsewhere (an
  // import's own write, D-054's authenticated session) requires.
  std::optional<std::string> expected_content{};
  // Verification needs the on-disk groups, including mirror shards.
  // Serving projects those groups into the selected local or whole view.
  bool physical = false;
  std::string selected{};
  std::optional<ArtifactPartition> activation{};
  std::map<std::string, TensorSliceRecord> local_slices{};
};
// NOLINTEND(readability-redundant-member-init)

class Artifact {
 public:
  static std::expected<Artifact, Error> Open(const std::filesystem::path& root,
                                             const OpenOptions& options = {});
  // The pre-D-138 form, for `llmp store reseal` (import/reseal.h) alone: the
  // directory named by its manifest's content digest and no content.sha256;
  // every other check as Open's. No reader that serves or names artifacts
  // calls it, so what they accept is unchanged. id() is the legacy name.
  static std::expected<Artifact, Error> OpenLegacy(const std::filesystem::path& root);

  Artifact(const Artifact&) = delete;
  Artifact& operator=(const Artifact&) = delete;
  Artifact(Artifact&&) noexcept = default;
  Artifact& operator=(Artifact&&) noexcept = default;
  ~Artifact() = default;

  const std::optional<ArtifactPartition>& partition() const { return partition_; }
  const std::string& base_model_id() const { return partition_ ? partition_->base_model_id : id_; }
  const std::string& id() const { return id_; }
  // The content digest (hex; artifact/identity.h): the artifact's version.
  const Digest& index_digest() const { return index_digest_; }
  const std::string& content_digest() const { return content_; }
  // v1.
  std::uint32_t format_version() const { return format_version_; }
  const Model& model() const { return model_; }
  const Converter& converter() const { return converter_; }
  std::span<const Source> sources() const { return sources_; }
  std::span<const ListedFile> files() const { return files_; }
  std::span<const BandRun> BandRuns(std::size_t group) const {
    if (group >= band_runs_.size()) return {};
    return band_runs_[group];
  }
  std::span<const CellRecord> cells() const { return cells_; }
  std::string_view coverage() const { return coverage_; }
  bool Selected(std::size_t shard) const {
    return selected_.empty() || (shard < selected_.size() && selected_[shard] == '1');
  }
  bool Covered(std::size_t shard) const {
    return shard < layout_.shards.size() && (coverage_.empty() || coverage_[shard] == '1');
  }
  std::expected<void, std::string> RequireCells(std::string_view mask) const;
  const Layout& layout() const { return layout_; }
  std::span<const Shard> shards() const { return layout_.shards; }
  std::span<const Group> groups() const { return layout_.groups; }
  std::span<const Resource> resources() const { return resources_; }
  std::span<const ExpertArray> expert_arrays() const { return expert_arrays_; }
  std::span<const ExternalTableRef> external_tables() const { return external_tables_; }
  // One digest per chunk, by global chunk number (for verification and
  // replication; page-in never hashes).
  std::span<const Digest> chunk_sha256() const { return chunk_sha256_; }
  // v1: the spec.json bytes Open read, hashed and checked, when the
  // artifact carries a spec (spec/stored.h parses them). Their SHA-256 is
  // the spec's digest, the spec's JSON being canonical.
  std::optional<std::string_view> spec_json() const {
    return spec_json_ ? std::optional<std::string_view>(*spec_json_) : std::nullopt;
  }
  // What the importer applied.
  std::span<const AppliedFold> folds() const { return folds_; }
  // Folds already present in the source, asserted by the selected import dialect.
  std::span<const AppliedFold> source_folds() const { return source_folds_; }
  std::span<const Relayout> relayouts() const { return relayouts_; }
  std::span<const Transcode> transcodes() const { return transcodes_; }

  // The resource bound to `role` (its name or a tied alias).
  std::optional<std::uint32_t> FindResource(std::string_view role) const;
  std::optional<std::uint32_t> FindExpertArray(std::string_view name) const;

  std::expected<Placement, Error> ResourcePlacement(std::uint32_t resource) const;
  std::expected<Placement, Error> SlicePlacement(std::uint32_t array, std::uint32_t expert) const;

  // A row table's geometry, from its representation.
  std::expected<RowGeometry, Error> Rows(std::uint32_t resource) const;
  // The chunks the given rows need, deduplicated and sorted. Row IDs are
  // untrusted: one outside the table is refused, never clamped.
  std::expected<std::vector<ChunkKey>, Error> RowChunks(std::uint32_t resource,
                                                        std::span<const std::uint64_t> rows) const;

  std::expected<std::vector<ReadRun>, Error> PlanReads(std::span<const ChunkKey> missing,
                                                       std::span<const ChunkKey> resident,
                                                       ReadLimits limits = {}) const {
    return artifact::PlanReads(layout_, missing, resident, limits);
  }

  // Shard `shard` opened read-only for direct I/O, beneath the artifact
  // and without following links; refused unless it is a regular file
  // (kFileType) of the size the installed manifest lists (kFileSize).
  // Called whenever the shard's model becomes active again
  // (engine/paged_weights.h), perhaps long after Open: the check is the
  // read's functional one, not the file's identity (D-056 as amended on
  // 2026-10-10), so a shard whose status changed (a mode, a new hard
  // link) still opens, and one whose contents changed at the same size is
  // the user's to answer for, as the store is (D-073 as amended).
  std::expected<FileDescriptor, Error> OpenShardForDirectRead(std::uint32_t shard) const;

  // A kept metadata file (`meta/<name>`, listed with the role
  // source-metadata), read beneath the artifact without following links:
  // refused (kFileSet) unless the manifest lists it, and (kFileSize,
  // kHash) unless it still has the listed size and SHA-256. Within
  // kMaxMetadataBytes by the manifest's caps.
  std::expected<std::string, Error> ReadMetadata(std::string_view name) const;

 private:
  friend class Opener;
  friend std::expected<struct VerifyReport, Error> VerifyArtifactDeep(
      const std::filesystem::path& root, const struct VerifyOptions& options);
  Artifact() = default;

  FileDescriptor root_;
  std::optional<ArtifactPartition> partition_{};
  std::string id_;
  std::string content_;
  Digest index_digest_{};
  std::vector<CellRecord> cells_{};
  std::vector<std::vector<BandRun>> band_runs_{};
  std::vector<std::uint32_t> mirror_groups_{};
  std::string coverage_{}, selected_{};
  std::uint32_t format_version_ = 1;
  Model model_;
  Converter converter_;
  std::vector<Source> sources_;
  std::vector<ListedFile> files_;
  Layout layout_;
  std::vector<std::uint64_t> shard_bytes_;  // each shard file's listed size
  std::vector<Resource> resources_;
  std::vector<ExpertArray> expert_arrays_;
  std::vector<ExternalTableRef> external_tables_;
  std::vector<Digest> chunk_sha256_;
  std::optional<std::string> spec_json_;
  std::vector<AppliedFold> folds_;
  std::vector<AppliedFold> source_folds_;
  std::vector<Relayout> relayouts_;
  std::vector<Transcode> transcodes_;
  // (role, resource) and (name, array), sorted by name.
  std::vector<std::pair<std::string, std::uint32_t>> roles_;
  std::vector<std::pair<std::string, std::uint32_t>> array_names_;
};

}  // namespace llmp::artifact

#endif  // LLMP_ARTIFACT_ARTIFACT_H_
