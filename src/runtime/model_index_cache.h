// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Compact installed-model index cache, shallow-check startup, post-readiness
// background registration, and on-demand first-use detail/plan lifecycle inside
// F reservations (docs/architecture.md#model-lifecycle; M5-10).
//
// Vendor-free: lives in llmp_runtime so both CPU unit tests and CUDA serving
// share one lifecycle implementation.

#ifndef LLMP_RUNTIME_MODEL_INDEX_CACHE_H_
#define LLMP_RUNTIME_MODEL_INDEX_CACHE_H_

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "artifact/identity.h"
#include "catalog/catalog.h"
#include "runtime/api.h"

namespace llmp::runtime {

inline constexpr std::string_view kModelIndexCacheFormat = "llmp-model-index-cache-v1";
inline constexpr std::string_view kModelIndexCacheFilename = "model-index-cache.json";
inline constexpr std::size_t kMaxModelIndexCacheBytes = std::size_t{16} << 20U;
inline constexpr std::uint32_t kPendingRegistrationRetryAfterSeconds = api::kRetryAfterSeconds;

// The host/build/profile environment that invalidates cached support and
// detail-sizing entries when any component changes.
struct ModelIndexEnvironment {
  std::string build_id;
  std::string profile;
  std::string platform_capabilities_digest;

  bool operator==(const ModelIndexEnvironment&) const = default;
};

// Computes the current process's environment key from BuildIdentity(), the
// profile label, and a SHA-256 digest of probed device capabilities.
ModelIndexEnvironment CurrentModelIndexEnvironment(std::string_view profile = "default");

// Full cache key for one installed artifact.
struct ModelIndexCacheKey {
  std::string artifact_id;
  std::string content_sha256;
  std::string build_id;
  std::string profile;
  std::string platform_capabilities_digest;

  bool operator==(const ModelIndexCacheKey&) const = default;
};

enum class SupportStatus : std::uint8_t {
  kSupported,
  kUnsupported,
};

std::string_view SupportStatusName(SupportStatus status);

// Lightweight filesystem fingerprint checked on every shallow startup scan
// without opening or parsing index.json.
struct ModelIndexFingerprint {
  std::uint64_t manifest_size = 0;
  std::int64_t manifest_mtime_ns = 0;
  std::uint64_t index_size = 0;
  std::int64_t index_mtime_ns = 0;

  bool operator==(const ModelIndexFingerprint&) const = default;
};

// Compact per-model summary persisted in model-index-cache.json and kept in
// memory at startup so startup time and F metadata grow with this compact
// entry rather than every artifact's full index.json.
struct ModelIndexEntry {
  ModelIndexCacheKey key;
  SupportStatus support_status = SupportStatus::kSupported;
  std::string unsupported_reason;
  std::string architecture;
  std::string container;
  std::string pipeline;
  std::vector<std::string> modalities;
  std::uint32_t context_length = 0;
  std::uint64_t parameter_count = 0;
  std::uint64_t weight_bytes = 0;
  std::string template_hash;
  std::vector<std::string> operations;
  std::uint32_t resource_count = 0;
  std::uint32_t group_count = 0;
  std::uint32_t shard_count = 0;
  std::uint64_t estimated_detail_bytes = 0;
  std::uint64_t estimated_plan_bytes = 0;
  ModelIndexFingerprint fingerprint;

  std::uint64_t estimated_f_reservation_bytes() const {
    std::uint64_t total = 0;
    if (__builtin_add_overflow(estimated_detail_bytes, estimated_plan_bytes, &total)) {
      return std::numeric_limits<std::uint64_t>::max();
    }
    return total;
  }

  std::uint64_t EstimatedMemoryBytes() const;
};

// Result of running shallow checks on an installed artifact directory without
// opening or parsing index.json, spec.json, or shard headers.
struct ShallowArtifactSummary {
  std::optional<artifact::IdentityPartition> partition{};
  std::string artifact_id;
  std::string content_sha256;
  std::string architecture;
  std::string container;
  std::uint32_t expert_count = 0;
  std::uint32_t shard_count = 0;
  std::uint64_t total_shard_bytes = 0;
  ModelIndexFingerprint fingerprint;
};

// Performs the verifier's shallow checks on `artifact_root` without opening or
// parsing index.json, spec.json, or shard headers:
//   - root is a directory; no symlinks inside; regular files only; only data/
//     and meta/ subdirectories;
//   - manifest.json (<= 1 MiB) is strict canonical v1 JSON;
//   - directory name (or expected_id) matches StableId(manifest);
//   - content.sha256 matches ContentDigestHex(manifest);
//   - exact file set matches manifest.files + manifest.json + content.sha256;
//   - every listed file's st_size matches its manifest size.
std::expected<ShallowArtifactSummary, std::string> ShallowCheckArtifact(
    const std::filesystem::path& artifact_root,
    std::optional<std::string_view> expected_id = std::nullopt);

// Disposable, checksummed, atomically written cache stored at
// `<state_dir>/model-index-cache.json`.
class ModelIndexCache {
 public:
  struct LoadResult;

  // Loads the cache from `<state_dir>/model-index-cache.json`. Missing,
  // unreadable, truncated, checksum-mismatched, or version-mismatched files
  // are cleanly discarded (returning an empty cache, never failing startup).
  static LoadResult Load(const std::filesystem::path& state_dir);

  // Atomically writes the cache (temp file + fsync + rename + dir fsync) with
  // a SHA-256 checksum over the canonical entries payload.
  std::expected<void, std::string> Save(const std::filesystem::path& state_dir) const;

  // Looks up an entry matching both the full key and the filesystem fingerprint.
  const ModelIndexEntry* Find(const ModelIndexCacheKey& key,
                              const ModelIndexFingerprint& fingerprint) const;

  // Looks up an entry by artifact ID alone (for diagnostics/inspection).
  const ModelIndexEntry* FindByArtifactId(std::string_view artifact_id) const;

  // Inserts or replaces the entry for `entry.key.artifact_id`.
  void Upsert(ModelIndexEntry entry);

  // Removes entries whose artifact_id is not in `present_artifact_ids` or whose
  // environment does not match `current_env`. Returns the count of pruned entries.
  std::size_t Prune(const std::set<std::string>& present_artifact_ids,
                    const ModelIndexEnvironment& current_env);

  std::size_t size() const { return entries_.size(); }
  bool empty() const { return entries_.empty(); }
  std::uint64_t EstimatedMemoryBytes() const;
  std::vector<ModelIndexEntry> entries() const;

 private:
  std::map<std::string, ModelIndexEntry, std::less<>> entries_;
};

struct ModelIndexCache::LoadResult {
  ModelIndexCache cache;
  bool loaded_from_disk = false;
  bool discarded_corrupt = false;
  std::string note;
};

// Per-model registration state tracked across shallow startup and
// post-readiness background registration.
enum class ModelRegistrationState : std::uint8_t {
  kPendingRegistration,
  kRegistered,
  kUnsupported,
  kFailed,
};

std::string_view RegistrationStateName(ModelRegistrationState state);

// Structured refusal for requests targeting a model that is not ready yet
// (503 + Retry-After for kPendingRegistration).
struct RegistrationRefusal {
  api::Error error;
  std::uint32_t retry_after_seconds = 0;
};

// Builds the structured 503 + Retry-After refusal for a model still in
// kPendingRegistration (D-045; docs/architecture.md#model-lifecycle).
RegistrationRefusal PendingRegistrationError(
    std::string_view model_name,
    std::uint32_t retry_after_seconds = kPendingRegistrationRetryAfterSeconds);

// Computes the F reservation bound in bytes for on-demand detail + plan
// construction from a compact index entry.
std::uint64_t EstimateDetailReservationBytes(const ModelIndexEntry& entry);

// Telemetry exposed for M5 exit scaling measurements.
struct ModelLifecycleTelemetry {
  double startup_scan_ms = 0.0;
  std::uint64_t total_artifacts = 0;
  std::uint64_t cache_hits = 0;
  std::uint64_t cache_misses = 0;
  std::uint64_t shallow_failures = 0;
  std::uint64_t background_registered = 0;
  std::uint64_t background_unsupported = 0;
  std::uint64_t background_failed = 0;
  std::uint64_t pruned_entries = 0;
  std::uint64_t compact_metadata_bytes = 0;
  std::uint64_t active_detail_f_bytes = 0;
  std::uint64_t detail_builds = 0;
  std::uint64_t detail_drops = 0;
  double total_cold_detail_build_ms = 0.0;
  double last_cold_detail_build_ms = 0.0;
};

// RAII F reservation backed by a pinned catalog::MemoryClass::kRuntime extent.
class DetailFReservation {
 public:
  static std::expected<std::unique_ptr<DetailFReservation>, std::string> Acquire(
      catalog::Catalog& catalog, catalog::DomainId domain, std::uint64_t bytes,
      std::uint64_t f_budget_cap);

  ~DetailFReservation();
  DetailFReservation(const DetailFReservation&) = delete;
  DetailFReservation& operator=(const DetailFReservation&) = delete;
  DetailFReservation(DetailFReservation&&) = delete;
  DetailFReservation& operator=(DetailFReservation&&) = delete;

  std::uint64_t bytes() const { return bytes_; }
  catalog::ExtentId extent() const { return extent_; }

 private:
  DetailFReservation(catalog::Catalog& catalog, catalog::ExtentId extent, std::uint64_t bytes)
      : catalog_(&catalog), extent_(extent), bytes_(bytes) {}

  catalog::Catalog* catalog_ = nullptr;
  catalog::ExtentId extent_;
  std::uint64_t bytes_ = 0;
};

// Coordinates shallow-check startup scanning, compact index caching,
// post-readiness background registration, and on-demand revocable detail/plan
// construction inside F reservations.
class ModelLifecycleRegistry {
 public:
  struct ArtifactTarget {
    std::string alias;
    std::string artifact_id;
  };

  // Callback executed on the post-readiness background worker for each
  // uncached artifact. Returns the populated compact entry (with support
  // status settled) or an error string (which transitions the model to
  // kFailed).
  using RegistrarFn = std::function<std::expected<ModelIndexEntry, std::string>(
      const std::string& alias, const std::filesystem::path& artifact_path,
      const ShallowArtifactSummary& shallow, const ModelIndexEnvironment& env)>;

  // Callback executed on first use (or after an idle drop) inside an F
  // reservation to construct heavy detail/plans.
  using DetailBuilderFn = std::function<std::expected<std::shared_ptr<void>, std::string>(
      const ModelIndexEntry& entry, std::uint64_t reserved_f_bytes)>;

  // RAII lease over a model's constructed detail payload. While any lease is
  // alive, DropIdleDetail refuses to drop the model's detail.
  class DetailLease {
   public:
    DetailLease() = default;
    ~DetailLease();
    DetailLease(const DetailLease&) = delete;
    DetailLease& operator=(const DetailLease&) = delete;
    DetailLease(DetailLease&& other) noexcept;
    DetailLease& operator=(DetailLease&& other) noexcept;

    bool valid() const { return registry_ != nullptr; }
    std::uint64_t generation() const { return generation_; }
    bool rebuilt() const { return rebuilt_; }
    std::uint64_t reserved_f_bytes() const { return reserved_f_bytes_; }
    const std::shared_ptr<void>& payload() const { return payload_; }
    void Release();

   private:
    friend class ModelLifecycleRegistry;
    DetailLease(ModelLifecycleRegistry* registry, std::string artifact_id, std::uint64_t scan_epoch,
                std::uint64_t generation, bool rebuilt, std::uint64_t reserved_f_bytes,
                std::shared_ptr<void> payload)
        : registry_(registry),
          artifact_id_(std::move(artifact_id)),
          scan_epoch_(scan_epoch),
          generation_(generation),
          rebuilt_(rebuilt),
          reserved_f_bytes_(reserved_f_bytes),
          payload_(std::move(payload)) {}

    ModelLifecycleRegistry* registry_ = nullptr;
    std::string artifact_id_;
    std::uint64_t scan_epoch_ = 0;
    std::uint64_t generation_ = 0;
    bool rebuilt_ = false;
    std::uint64_t reserved_f_bytes_ = 0;
    std::shared_ptr<void> payload_;
  };

  ModelLifecycleRegistry() = default;
  ~ModelLifecycleRegistry();
  ModelLifecycleRegistry(const ModelLifecycleRegistry&) = delete;
  ModelLifecycleRegistry& operator=(const ModelLifecycleRegistry&) = delete;
  ModelLifecycleRegistry(ModelLifecycleRegistry&&) = delete;
  ModelLifecycleRegistry& operator=(ModelLifecycleRegistry&&) = delete;

  // Runs shallow checks for `targets` (or, if `targets` is empty, discovers
  // all 64-hex artifact directories under `installed_dir`). Cache hits settle
  // immediately; cache misses enter kPendingRegistration; shallow check
  // failures enter kFailed without failing startup.
  void ScanInstalled(const std::filesystem::path& installed_dir,
                     const std::filesystem::path& state_dir, const ModelIndexEnvironment& env,
                     std::span<const ArtifactTarget> targets = {});

  // Starts the post-readiness background registration worker for all models
  // currently in kPendingRegistration. Returns immediately so readiness is not
  // blocked on uncached artifacts.
  void StartBackgroundRegistration(RegistrarFn registrar);

  // Blocks until the background registration worker finishes all queued items.
  void WaitForBackgroundRegistration();

  // Stops the background worker cooperatively and joins it.
  void Stop();

  // Directly records a settled compact entry (e.g. after synchronous setup)
  // and marks the cache dirty for persistence.
  void RecordRegisteredEntry(std::string_view alias, ModelIndexEntry entry);

  // Saves the compact index cache atomically to `state_dir`.
  std::expected<void, std::string> SaveCache() const;

  // Queries registration state by alias or artifact_id.
  bool Contains(std::string_view name_or_id) const;
  ModelRegistrationState StateOf(std::string_view name_or_id) const;
  std::optional<std::string> ErrorOf(std::string_view name_or_id) const;
  std::optional<ModelIndexEntry> EntryOf(std::string_view name_or_id) const;
  std::optional<ShallowArtifactSummary> ShallowOf(std::string_view name_or_id) const;

  // Returns nullopt if ready (kRegistered); returns 503 + Retry-After if
  // kPendingRegistration, 400 if kUnsupported, or 503 if kFailed.
  std::optional<RegistrationRefusal> CheckRegistrationReady(std::string_view name_or_id) const;

  // Acquires (or builds on first use inside an F reservation) the revocable
  // detail/plans for `name_or_id`.
  std::expected<DetailLease, RegistrationRefusal> AcquireDetail(std::string_view name_or_id,
                                                                catalog::Catalog& catalog,
                                                                catalog::DomainId domain,
                                                                std::uint64_t f_budget_cap,
                                                                const DetailBuilderFn& builder);

  // Marks whether the model currently has resident/loading chunks (preventing
  // idle detail drop while true).
  void SetResidentChunks(std::string_view name_or_id, bool has_resident);

  // Drops the revocable detail/plans for `name_or_id` if idle (no active
  // leases and no resident chunks), releasing its F catalog extent. Returns
  // the freed F bytes (0 if not dropped or already absent).
  std::uint64_t DropIdleDetail(std::string_view name_or_id);

  // Drops revocable detail/plans for all idle models. Returns total freed F bytes.
  std::uint64_t DropAllIdleDetails();

  bool HasDetail(std::string_view name_or_id) const;
  std::uint64_t DetailGeneration(std::string_view name_or_id) const;
  // Models still in kPendingRegistration; lock-free, safe on any thread.
  std::size_t PendingCount() const;
  bool cache_loaded_from_disk() const;
  bool cache_discarded_corrupt() const;
  ModelLifecycleTelemetry telemetry() const;

 private:
  struct ModelRecord {
    std::string alias;
    std::string artifact_id;
    std::filesystem::path artifact_path;
    ModelRegistrationState state = ModelRegistrationState::kPendingRegistration;
    std::string error;
    std::optional<ShallowArtifactSummary> shallow;
    std::optional<ModelIndexEntry> entry;

    // Revocable detail state. Declaration order ensures detail_payload is
    // destroyed before f_reservation refunds its catalog extent.
    std::uint64_t detail_generation = 0;
    std::unique_ptr<DetailFReservation> f_reservation;
    std::shared_ptr<void> detail_payload;
    std::uint32_t active_refs = 0;
    bool detail_building = false;
    bool has_resident_chunks = false;
  };

  void ReleaseLease(const std::string& artifact_id, std::uint64_t scan_epoch);
  ModelRecord* FindRecordLocked(std::string_view name_or_id);
  const ModelRecord* FindRecordLocked(std::string_view name_or_id) const;
  void UpdateTelemetryLocked();

  // Lock order (when multiple locks are acquired): worker_mu_ -> save_mu_ -> mu_.
  mutable std::mutex worker_mu_;
  mutable std::mutex save_mu_;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::uint64_t scan_epoch_ = 0;
  std::filesystem::path installed_dir_;
  std::filesystem::path state_dir_;
  ModelIndexEnvironment env_;
  ModelIndexCache cache_;
  bool cache_loaded_from_disk_ = false;
  bool cache_discarded_corrupt_ = false;
  bool cache_dirty_ = false;
  std::map<std::string, ModelRecord, std::less<>> records_;
  std::map<std::string, std::string, std::less<>> alias_to_id_;
  std::vector<std::string> pending_queue_;
  // pending_queue_.size() as of its last change (UpdateTelemetryLocked),
  // read without mu_ (PendingCount: the chat route's /readyz, D-145).
  std::atomic<std::size_t> pending_count_{0};
  bool background_running_ = false;
  ModelLifecycleTelemetry telemetry_;
  std::jthread worker_;
};

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_MODEL_INDEX_CACHE_H_
