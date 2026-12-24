// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#ifndef LLMP_IMPORT_WRITER_H_
#define LLMP_IMPORT_WRITER_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "artifact/composition.h"
#include "import/indexed_parts.h"
#include "import/normalize.h"
#include "import/space_check.h"
#include "platform/lock_file.h"

namespace llmp::planner {
struct Topology;
struct PlacementPin;
}  // namespace llmp::planner
namespace llmp::import {
// NOLINTBEGIN(readability-redundant-member-init)
struct ComponentPlan {
  const Checkpoint& checkpoint;
  spec::Source canonical{};
  spec::ModelSpec spec{};
  std::vector<CopyRoute> routes{};
  std::uint64_t payload_bytes = 0;
  // Each canonical tensor's group, in its order; empty: as the spec binds it.
  std::vector<ComponentGroup> groups{};
  // The folds the importer applied at the routes (spec.h's catalog), each
  // with the canonical tensors it folded (indices into `canonical.tensors`).
  std::vector<PlannedPartFold> folds{};
  // The mapping that planned it (an image pipeline's, or a configured
  // spatial component's) and its version, recorded in the manifest's
  // importer (and compared by image component reuse); empty: none.
  std::string mapping_architecture{};
  std::uint16_t mapping_version = 0;
};
// NOLINTEND(readability-redundant-member-init)
// A store's native import lock (`.staging/native-import.lock`), which every
// publication into the store holds. An import takes it before it plans, so
// a second import into the same store fails at once rather than after its
// planning, and passes it to each publication (WriteOptions::lock). Taking
// it creates the store and its private staging directory, and removes the
// staging jobs an earlier holder abandoned.
class StoreLock {
 public:
  static std::expected<StoreLock, Error> Acquire(const std::filesystem::path& store);
  const std::filesystem::path& store() const { return store_; }

 private:
  StoreLock(std::filesystem::path store, platform::LockFile lock)
      : store_(std::move(store)), lock_(std::move(lock)) {}
  std::filesystem::path store_;
  platform::LockFile lock_;
};
// Called after staging and verification, immediately before renaming into the
// published namespace (docs/architecture.md#import-install-and-archive-jobs).
// Returning an error aborts publication without renaming.
using PublishGrantHook = std::function<std::expected<void, Error>(
    std::string_view artifact_id, std::span<const std::string> referenced_artifacts)>;

// NOLINTBEGIN(readability-redundant-member-init)
struct CompositionWriteOptions {
  std::filesystem::path store{};
  // The lock the caller holds on `store`; null: publication takes it.
  const StoreLock* lock = nullptr;
  std::string build{};
  std::string architecture{};
  std::vector<artifact::CompositionComponent> components{};
  std::vector<SourceFile> files{};
  std::span<const std::optional<base::Sha256Digest>> expected{};
  // The spec of the model the composition makes (D-113), kept as its
  // spec.json, its stages' artifact indexes counting the components in
  // order; none: a composition without one.
  std::optional<spec::ModelSpec> spec{};
  // As WriteOptions::variant.
  std::string variant{};
  // Pre-write statvfs free-space check (D-054).
  bool check_free_space = true;
  std::uint64_t space_reserve_bytes = kDefaultSpaceReserveBytes;
  // Optional publication grant callback invoked immediately before rename.
  PublishGrantHook publish_grant{};
};
struct WriteResult;
struct WriteOptions {
  std::filesystem::path store{};
  // The lock the caller holds on `store`; null: publication takes it.
  const StoreLock* lock = nullptr;
  std::string build{};
  // One optional archive identity per source file, in the plan's order.
  std::span<const std::optional<base::Sha256Digest>> expected{};
  // Explicit ceiling for newly requested metadata, excluding the owned plan.
  std::uint64_t metadata_bytes = 0;
  // The import options that change what is published, as canonical JSON
  // (empty: none); the manifest's importer records their SHA-256 (D-113).
  std::string options{};
  // An import A/B's variant tag (D-138; empty: none), recorded as the
  // manifest's importer.variant and part of the identity, so a tagged
  // import coexists with the untagged one of the same model and quant.
  std::string variant{};
  // Pre-write statvfs free-space check (D-054).
  bool check_free_space = true;
  std::uint64_t space_reserve_bytes = kDefaultSpaceReserveBytes;
  // Optional publication grant callback invoked immediately before rename.
  PublishGrantHook publish_grant{};
  const planner::Topology* topology = nullptr;
  std::string placement = "auto";
  std::optional<std::uint32_t> rank{};
  std::vector<WriteResult>* results = nullptr;
};
struct WriteResult {
  // The stable ID (artifact/identity.h) and the content digest (hex).
  std::string id{};
  std::filesystem::path path{};
  std::string content{};
  // The ID existed with this content: verified, nothing written.
  bool reused = false;
  // The ID existed with other content (an earlier import of the same
  // identity, or a damaged one): replaced atomically (D-138).
  bool replaced = false;
  // The replaced directory is still held by a process, so it stays in
  // the store's staging directory until a later import's sweep.
  bool previous_in_use = false;
};
// NOLINTEND(readability-redundant-member-init)
// Publish a placement subset without reopening the source checkpoint.
std::expected<WriteResult, Error> PruneArtifact(const std::filesystem::path& source,
                                                const WriteOptions& options);
// Writes a privately owned normalized plan. Sources remain open one at a time,
// payload working space is bounded, expert arrays become contiguous slices,
// and a failed stream leaves no published artifact. After the streams, one
// read of each written shard (shards in parallel) computes its digest and
// its chunks'. Publication is serialized within one store. The ID names the
// identity (D-138, artifact/identity.h). An existing artifact of the ID with
// the same content digest is reused after structural verification: its
// manifest lists exactly the file and chunk digests this import computed
// from the bytes it wrote; its payload is not re-read (deep verification is
// install-time work, D-054). One with other content is replaced atomically.
std::expected<WriteResult, Error> WriteArtifact(const NormalizedPlan& plan,
                                                const WriteOptions& options);
std::expected<WriteResult, Error> WriteArtifact(const ComponentPlan& plan,
                                                const WriteOptions& options);
std::expected<void, Error> ValidateCompositionFiles(std::span<const SourceFile> files);
std::expected<WriteResult, Error> WriteComposition(const CompositionWriteOptions& options);
namespace publication_detail {
// Reproduce an existing physical layout independently of runtime placement.
std::expected<WriteResult, Error> WriteCells(const ComponentPlan& plan, const WriteOptions& options,
                                             std::span<const planner::PlacementPin> pins);
std::expected<WriteResult, Error> WriteIndexed(
    const IndexedPartPlan& parts, const spec::Source& source, const spec::ModelSpec& model,
    std::uint64_t payload, std::span<const NormalizedPartBinding> bindings,
    std::span<const SemanticReceipt> semantic, std::span<const PlannedPartFold> folds,
    std::span<const GeneratedPart> generated, const WriteOptions& options);

// Internal metadata-only check of the exact placement/transfer planner used by
// WriteArtifact. No file opens, payload reads, or publication effects. The
// caller funds temporary layout metadata just as for publication.
struct PlacementSummary {
  std::uint64_t metadata_bytes = 0;
  std::size_t copies = 0, destinations = 0, tables = 0, globals = 0;
  std::size_t layers = 0, heads = 0, expert_groups = 0, row_tables = 0;
};
std::expected<PlacementSummary, Error> InspectPlacement(const NormalizedPlan& plan,
                                                        std::uint64_t metadata_bytes);
}  // namespace publication_detail
}  // namespace llmp::import
#endif  // LLMP_IMPORT_WRITER_H_
