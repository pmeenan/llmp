// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Durable job store, confined job runner, startup crash recovery, and
// quiescence-gated artifact removal (D-041, D-054, D-063, D-074; slice M5-09).

#ifndef LLMP_MANAGEMENT_JOBS_H_
#define LLMP_MANAGEMENT_JOBS_H_

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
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

#include "config/node_config.h"

namespace llmp::management {

enum class JobStatus : std::uint8_t {
  kQueued,
  kRunning,
  kSucceeded,
  kFailed,
  kCancelled,
};

std::string_view ToString(JobStatus status);
std::optional<JobStatus> ParseJobStatus(std::string_view text);

struct JobProgress {
  std::uint64_t bytes_done = 0;
  std::uint64_t bytes_total = 0;
  std::string phase;
};

struct JobRecord {
  std::string id;
  std::string kind;  // "import", "install", "remove", ...
  JobStatus status = JobStatus::kQueued;
  std::string target;        // source path, repo spec, or artifact ID
  std::vector<std::string> args;  // extra CLI arguments (e.g. install flags)
  std::string conflict_key;  // serializes conflicting jobs per model/artifact
  std::uint64_t submit_generation = 0;
  std::uint64_t install_generation = 0;
  JobProgress progress;
  std::string created_at;
  std::string updated_at;
  std::string completed_at;
  std::string error;
  std::string result_artifact_id;
  std::vector<std::string> granted_artifact_ids;
  std::vector<std::string> leased_artifact_ids;
  bool publication_granted = false;
  std::string cgroup_path;
  std::string lock_file;
  std::uint32_t retries = 0;
};

std::string SerializeJobRecord(const JobRecord& rec);
std::expected<JobRecord, std::string> ParseJobRecord(std::string_view json_text);

// Tracks active request/I/O leases on installed artifacts so removal waits for
// quiescence before renaming into `.staging/removed-*` and deleting (D-054).
class ArtifactLeaseTracker {
 public:
  class Lease {
   public:
    Lease() = default;
    Lease(ArtifactLeaseTracker* tracker, std::string artifact_id);
    Lease(Lease&& other) noexcept;
    Lease& operator=(Lease&& other) noexcept;
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;
    ~Lease();

    void Release();
    bool active() const { return tracker_ != nullptr; }

   private:
    ArtifactLeaseTracker* tracker_ = nullptr;
    std::string artifact_id_;
  };

  // Acquires a lease on `artifact_id`; returns error if removal is in progress.
  std::expected<Lease, std::string> Acquire(std::string_view artifact_id);

  // Marks `artifact_id` as draining (blocking new leases) and waits until all
  // existing leases are released, up to `timeout`. On timeout, unmarks draining
  // and returns an error.
  std::expected<void, std::string> BeginRemovalAndWaitQuiescence(std::string_view artifact_id,
                                                                 std::chrono::milliseconds timeout);

  // Clears the draining/removing mark after removal finishes or aborts.
  void FinishRemoval(std::string_view artifact_id);

  // Advances and returns the shared monotonic generation counter used to order
  // job submissions, publication grants, and artifact removals.
  std::uint64_t NextGeneration();
  void EnsureGenerationAtLeast(std::uint64_t min_gen);

  // Attaches a durable JSON file for removal generations, loading any existing
  // entries and advancing `next_generation_` past the highest stored
  // generation. Subsequent `RecordRemoval` / `RecordRemovalDurable` calls
  // atomically persist the updated map to this file.
  std::expected<void, std::string> AttachRemovalGenerationFile(const std::filesystem::path& path);

  struct RemovalRollback {
    std::string artifact_id;
    std::uint64_t recorded_generation = 0;
    std::uint64_t prev_next_generation = 0;
    bool had_prev = false;
    std::uint64_t prev_gen = 0;
  };

  // Records that `artifact_id` was removed at a fresh generation. Call while
  // holding the removal gate before `FinishRemoval` so subsequent grants from
  // earlier-submitted imports observe the removal generation.
  std::uint64_t RecordRemoval(std::string_view artifact_id);

  // Like `RecordRemoval`, but surfaces any persistence error when a removal
  // generation file is attached and returns a rollback token in case the
  // subsequent store move fails before modifying the installed store.
  std::expected<RemovalRollback, std::string> RecordRemovalDurable(std::string_view artifact_id);

  // Rolls back an uncommitted `RecordRemovalDurable` call when the artifact
  // directory was never moved out of the installed store, restoring both
  // in-memory state and the persisted removal generation file.
  std::expected<void, std::string> RollbackRemovalDurable(const RemovalRollback& rollback);

  // Returns the latest removal generation for `artifact_id`, or 0 if never removed.
  std::uint64_t RemovalGeneration(std::string_view artifact_id) const;

  std::size_t ActiveLeases(std::string_view artifact_id) const;

 private:
  friend class Lease;
  void ReleaseOne(const std::string& artifact_id);

  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::map<std::string, std::size_t, std::less<>> active_;
  std::set<std::string, std::less<>> removing_;
  std::uint64_t next_generation_ = 1;
  std::map<std::string, std::uint64_t, std::less<>> removal_generation_;
  std::filesystem::path removal_generation_file_;
};

// Checks whether any other artifact or composition manifest in `installed_store`
// references `artifact_id`. Returns the referencing artifact's ID if found,
// `std::nullopt` if none reference it, or an error if the store or any manifest
// cannot be inspected.
std::expected<std::optional<std::string>, std::string> FindDependentArtifact(
    const std::filesystem::path& installed_store, std::string_view artifact_id);

// Returns the attempt-specific delegated cgroup name for `job_id` at `retries`
// (0 for the initial attempt, 1 for the first retry, ...).
std::string CgroupAttemptName(std::string_view job_id, std::uint32_t retries);

// Quiescence-gated artifact removal (D-054):
// 1. Refuses if another artifact/composition in `installed_store` references `artifact_id`.
// 2. Blocks new leases and waits for existing leases to drain (up to `quiescence_timeout`).
// 3. Atomically renames `<installed_store>/<artifact_id>` into
//    `<installed_store>/.staging/removed-<artifact_id>-<nonce>` and removes it.
std::expected<void, std::string> RemoveArtifactQuiesced(
    const std::filesystem::path& installed_store, std::string_view artifact_id,
    ArtifactLeaseTracker& leases,
    std::chrono::milliseconds quiescence_timeout = std::chrono::seconds(30));

struct JobRunnerConfig {
  std::filesystem::path state_dir;        // storage.state (jobs stored in state_dir/jobs/)
  std::filesystem::path installed_dir;    // storage.installed
  std::filesystem::path checkpoints_dir;  // storage.checkpoints (allowed read-only source store)
  std::optional<std::filesystem::path> long_term_dir;     // optional storage.long_term
  std::optional<std::filesystem::path> jobs_cgroup_root;  // optional delegated cgroup root
  bool enforce_source_confinement = true;
  ArtifactLeaseTracker* leases = nullptr;  // optional shared lease tracker for publication grants
};

struct JobExecutionContext {
  const JobRecord& record;
  std::atomic<bool>& cancel_requested;
  std::function<void(const JobProgress&)> report_progress;
  // Requests the runtime's durable publication grant before renaming
  // `artifact_id` into the installed store (docs/architecture.md:1206-1217).
  std::function<std::expected<void, std::string>(std::string_view artifact_id,
                                                 std::span<const std::string> referenced_artifacts)>
      request_publish_grant;
};

struct JobExecutionResult {
  std::string result_artifact_id;
};

// Request parameters for `JobManager::SubmitInstallJob` (spawns `llmp install`
// in a separate delegated process so `llmp-runtime` never links libcurl, D-005).
struct InstallJobRequest {
  std::string repo_spec;                            // <org>/<repo>[@<rev>]
  std::optional<std::string> quant;                 // optional --quant pattern
  std::optional<std::string> endpoint;              // optional --endpoint URL
  std::optional<std::filesystem::path> archive_dir; // optional --archive DIRECTORY
  std::optional<std::filesystem::path> config_path; // optional --config FILE
  std::string conflict_key;                         // defaults to repo_spec
};

// Custom executor callback (returns result artifact ID or error string).
// When unset, the runner executes confined `llmp import --strict-links` or
// `llmp install` jobs in a separate CLI subprocess.
using JobExecutor =
    std::function<std::expected<JobExecutionResult, std::string>(JobExecutionContext&)>;

class JobManager {
 public:
  explicit JobManager(JobRunnerConfig config, JobExecutor executor = nullptr);
  ~JobManager();

  JobManager(const JobManager&) = delete;
  JobManager& operator=(const JobManager&) = delete;

  // Sweeps `state_dir/jobs/*.json`, checks `JobEnded(cgroup, lock_file)` for
  // any unfinished jobs, settles crashed jobs to `failed`, and restores
  // `next_generation_`. Returns the number of crashed jobs settled.
  std::expected<std::size_t, std::string> RecoverOnStartup();

  // Submits an import job. Enforces source confinement under checkpoints/long_term
  // when enabled, assigns an install-generation grant, persists the record
  // atomically, and either starts immediately or queues behind a conflicting job.
  std::expected<JobRecord, std::string> SubmitImportJob(const std::filesystem::path& source_path,
                                                        std::string conflict_key = {});

  // Submits an install job spawning `llmp install ...` via ResolveCliExecutable()
  // in a separate delegated process (keeping `llmp-runtime` curl-free, D-005).
  std::expected<JobRecord, std::string> SubmitInstallJob(const InstallJobRequest& request);

  std::vector<JobRecord> ListJobs() const;
  std::optional<JobRecord> GetJob(std::string_view job_id) const;

  // Cancels a queued or running job (calls KillCgroup if a cgroup is active).
  std::expected<JobRecord, std::string> CancelJob(std::string_view job_id);

  // Retries a failed or cancelled job with a new install-generation grant.
  std::expected<JobRecord, std::string> RetryJob(std::string_view job_id);

  // Waits until no jobs are queued or running (useful for clean shutdown & tests).
  void WaitAll();

  // Records a completed removal of `artifact_id` so earlier-submitted imports
  // cannot undo it with a stale publication grant.
  std::uint64_t RecordArtifactRemoval(std::string_view artifact_id);

  const JobRunnerConfig& config() const { return config_; }

 private:
  struct ActiveRun {
    std::atomic<bool> cancel_requested{false};
    std::thread worker;
    std::vector<ArtifactLeaseTracker::Lease> publish_leases;
    std::set<std::string, std::less<>> leased_ids;
  };

  std::uint64_t NextGenerationLocked();
  std::uint64_t RemovalGenerationLocked(std::string_view artifact_id) const;
  std::expected<void, std::string> PersistLocked(const JobRecord& rec);
  std::expected<void, std::string> RequestPublishGrant(
      const std::string& job_id, const std::shared_ptr<ActiveRun>& run,
      std::string_view artifact_id, std::span<const std::string> referenced_artifacts);
  void ScheduleNextLocked(const std::string& conflict_key);
  void LaunchLocked(const std::string& job_id);
  void SpawnRecoveredMonitorLocked(const JobRecord& rec);
  void RunWorker(std::string job_id, std::shared_ptr<ActiveRun> run);
  void MonitorRecoveredJob(std::string job_id, std::shared_ptr<ActiveRun> run);
  bool IsSourceConfined(const std::filesystem::path& source) const;

  JobRunnerConfig config_;
  JobExecutor executor_;
  std::filesystem::path jobs_dir_;

  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::atomic<bool> stop_monitors_{false};
  std::map<std::string, JobRecord, std::less<>> jobs_;
  std::map<std::string, std::string, std::less<>> active_by_key_;  // conflict_key -> job_id
  std::map<std::string, std::shared_ptr<ActiveRun>, std::less<>> runs_;
  std::vector<std::thread> finished_workers_;
  std::uint64_t next_generation_ = 1;
  std::map<std::string, std::uint64_t, std::less<>> removal_generation_;
};

// Applies Landlock + seccomp confinement (read-only on `read_roots`, write on
// `staging_dir`) for an in-process confined import stage (D-074).
std::expected<void, std::string> ApplyImportConfinement(
    const std::vector<std::filesystem::path>& read_roots, const std::filesystem::path& staging_dir);

// Resolves the `llmp` CLI executable for import jobs: honors `LLMP_CLI_PROGRAM`,
// then checks sibling `llmp`, `../cli/llmp`, `../../bin/llmp`, `/usr/bin/llmp`,
// and `/usr/local/bin/llmp`. Never returns `llmp-runtime`.
std::expected<std::filesystem::path, std::string> ResolveCliExecutable();

// Parses a `published <64-hex>` or `verified <64-hex>` line from `llmp import`
// output and returns the 64-hex artifact ID, if present.
std::optional<std::string> ParsePublishedArtifactId(std::string_view output);

// Reconciles any interrupted fallback replacements (`replace-backup-*`) in
// `<installed_store>/.staging` by acquiring and releasing `import::StoreLock`
// without launching any queued jobs. Intended to run before opening configured
// models at service startup.
std::expected<void, std::string> ReconcileStoreBeforeStartup(
    const std::filesystem::path& installed_store);

// Acquires active leases in `leases` for every artifact, composition, drafter,
// and encoder ID referenced by `models`, as well as every component artifact
// referenced by configured compositions in `installed_store` (when provided),
// so `RemoveArtifactQuiesced` refuses or waits while the runtime holds those
// artifacts open.
std::expected<std::vector<ArtifactLeaseTracker::Lease>, std::string>
AcquireConfiguredArtifactLeases(std::span<const config::ModelEntry> models,
                                ArtifactLeaseTracker& leases,
                                const std::filesystem::path& installed_store = {});

namespace detail {

// Optional test-only fault-injection hook invoked by directory fsyncs in
// `jobs.cc`. When set and returning a non-nullopt error message, the directory
// sync fails with that error.
using DirSyncHook = std::function<std::optional<std::string>(const std::filesystem::path&)>;
void SetDirSyncHookForTesting(DirSyncHook hook);

class ScopedDirSyncHookForTesting {
 public:
  explicit ScopedDirSyncHookForTesting(DirSyncHook hook) {
    SetDirSyncHookForTesting(std::move(hook));
  }
  ~ScopedDirSyncHookForTesting() { SetDirSyncHookForTesting({}); }
  ScopedDirSyncHookForTesting(const ScopedDirSyncHookForTesting&) = delete;
  ScopedDirSyncHookForTesting& operator=(const ScopedDirSyncHookForTesting&) = delete;
};

}  // namespace detail

}  // namespace llmp::management

#endif  // LLMP_MANAGEMENT_JOBS_H_
