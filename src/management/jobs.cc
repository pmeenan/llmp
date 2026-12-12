// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "management/jobs.h"

#include <fcntl.h>
#include <poll.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <format>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>

#include "artifact/schema.h"
#include "base/json.h"
#include "import/files.h"
#include "platform/confine.h"
#include "platform/files.h"
#include "platform/job.h"

namespace llmp::management {
namespace {

std::string UtcNowIso() {
  const std::time_t now = std::time(nullptr);
  std::tm utc{};
  ::gmtime_r(&now, &utc);
  std::array<char, 32> buf{};
  std::strftime(buf.data(), buf.size(), "%Y-%m-%dT%H:%M:%SZ", &utc);
  return std::string(buf.data());
}

std::string RandomHex12() {
  std::random_device rd;
  const std::uint64_t a = rd();
  const std::uint64_t b = rd();
  return std::format("{:08x}{:04x}", static_cast<std::uint32_t>(a),
                     static_cast<std::uint16_t>(b & 0xFFFFU));
}

std::string JsonEscape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 2);
  out.push_back('"');
  for (const char ch : s) {
    const auto c = static_cast<unsigned char>(ch);
    switch (c) {
      case '"':
        out.append("\\\"");
        break;
      case '\\':
        out.append("\\\\");
        break;
      case '\b':
        out.append("\\b");
        break;
      case '\f':
        out.append("\\f");
        break;
      case '\n':
        out.append("\\n");
        break;
      case '\r':
        out.append("\\r");
        break;
      case '\t':
        out.append("\\t");
        break;
      default:
        if (c < 0x20) {
          out.append(std::format("\\u{:04x}", static_cast<unsigned>(c)));
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  out.push_back('"');
  return out;
}

bool IsValidJobId(std::string_view id) {
  if (id.empty() || id.size() > 64) return false;
  return std::ranges::all_of(id, [](char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
           c == '-' || c == '_';
  });
}

bool IsValidArtifactId(std::string_view id) {
  if (id.size() != 64) return false;
  return std::ranges::all_of(id, [](char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
  });
}

std::expected<void, std::string> AtomicWriteFile(const std::filesystem::path& path,
                                                 std::string_view content) {
  std::error_code ec;
  std::filesystem::create_directories(path.parent_path(), ec);
  if (ec) {
    return std::unexpected(std::format("cannot create directory '{}': {}",
                                       path.parent_path().string(), ec.message()));
  }
  const std::filesystem::path tmp =
      path.parent_path() / (path.filename().string() + ".tmp." + RandomHex12());
  const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
  if (fd < 0) {
    return std::unexpected(
        std::format("cannot open temp file '{}': {}", tmp.string(), std::strerror(errno)));
  }
  std::size_t off = 0;
  while (off < content.size()) {
    const ssize_t n = ::write(fd, content.data() + off, content.size() - off);
    if (n < 0) {
      if (errno == EINTR) continue;
      const int err = errno;
      ::close(fd);
      std::filesystem::remove(tmp, ec);
      return std::unexpected(
          std::format("write failed on '{}': {}", tmp.string(), std::strerror(err)));
    }
    off += static_cast<std::size_t>(n);
  }
  if (::fsync(fd) != 0) {
    const int err = errno;
    ::close(fd);
    std::filesystem::remove(tmp, ec);
    return std::unexpected(
        std::format("fsync failed on '{}': {}", tmp.string(), std::strerror(err)));
  }
  ::close(fd);
  if (::rename(tmp.c_str(), path.c_str()) != 0) {
    const int err = errno;
    std::filesystem::remove(tmp, ec);
    return std::unexpected(std::format("rename '{}' -> '{}' failed: {}", tmp.string(),
                                       path.string(), std::strerror(err)));
  }
  // Best-effort directory fsync for crash durability.
  const int dfd = ::open(path.parent_path().c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (dfd >= 0) {
    (void)::fsync(dfd);
    ::close(dfd);
  }
  return {};
}

std::filesystem::path StripTrailingEmpty(std::filesystem::path p) {
  while (p.has_relative_path() && p.filename().empty()) {
    p = p.parent_path();
  }
  return p;
}

bool PathWithinRoot(const std::filesystem::path& root, const std::filesystem::path& candidate) {
  if (!candidate.is_absolute()) return false;
  std::error_code ec;
  auto canon_root = std::filesystem::weakly_canonical(root, ec);
  if (ec || canon_root.empty()) return false;
  auto canon_cand = std::filesystem::weakly_canonical(candidate, ec);
  if (ec || canon_cand.empty()) return false;
  canon_root = StripTrailingEmpty(std::move(canon_root));
  canon_cand = StripTrailingEmpty(std::move(canon_cand));
  auto rit = canon_root.begin();
  auto cit = canon_cand.begin();
  for (; rit != canon_root.end(); ++rit, ++cit) {
    if (cit == canon_cand.end() || *rit != *cit) return false;
  }
  return true;
}

bool JsonValueReferencesArtifact(const base::json::Value& val, std::string_view artifact_id,
                                 bool is_root = true) {
  if (val.is_string()) {
    return val.string() == artifact_id;
  }
  if (val.is_array()) {
    for (std::size_t i = 0; i < val.size(); ++i) {
      if (JsonValueReferencesArtifact(val.at(i), artifact_id, false)) return true;
    }
  } else if (val.is_object()) {
    for (std::size_t i = 0; i < val.size(); ++i) {
      if (is_root && val.key(i) == "id") continue;  // skip only the manifest's own top-level ID
      if (JsonValueReferencesArtifact(val.member(i), artifact_id, false)) return true;
    }
  }
  return false;
}

}  // namespace

std::string_view ToString(JobStatus status) {
  switch (status) {
    case JobStatus::kQueued:
      return "queued";
    case JobStatus::kRunning:
      return "running";
    case JobStatus::kSucceeded:
      return "succeeded";
    case JobStatus::kFailed:
      return "failed";
    case JobStatus::kCancelled:
      return "cancelled";
  }
  return "failed";
}

std::optional<JobStatus> ParseJobStatus(std::string_view text) {
  if (text == "queued") return JobStatus::kQueued;
  if (text == "running") return JobStatus::kRunning;
  if (text == "succeeded") return JobStatus::kSucceeded;
  if (text == "failed") return JobStatus::kFailed;
  if (text == "cancelled") return JobStatus::kCancelled;
  return std::nullopt;
}

std::string SerializeJobRecord(const JobRecord& rec) {
  std::ostringstream out;
  out << "{\"cgroup_path\":" << JsonEscape(rec.cgroup_path)
      << ",\"completed_at\":" << JsonEscape(rec.completed_at)
      << ",\"conflict_key\":" << JsonEscape(rec.conflict_key)
      << ",\"created_at\":" << JsonEscape(rec.created_at) << ",\"error\":" << JsonEscape(rec.error)
      << ",\"id\":" << JsonEscape(rec.id) << ",\"install_generation\":" << rec.install_generation
      << ",\"kind\":" << JsonEscape(rec.kind) << ",\"lock_file\":" << JsonEscape(rec.lock_file)
      << ",\"progress\":{\"bytes_done\":" << rec.progress.bytes_done
      << ",\"bytes_total\":" << rec.progress.bytes_total
      << ",\"phase\":" << JsonEscape(rec.progress.phase) << "}"
      << ",\"result_artifact_id\":" << JsonEscape(rec.result_artifact_id)
      << ",\"retries\":" << rec.retries << ",\"status\":" << JsonEscape(ToString(rec.status))
      << ",\"target\":" << JsonEscape(rec.target) << ",\"updated_at\":" << JsonEscape(rec.updated_at)
      << "}\n";
  return out.str();
}

std::expected<JobRecord, std::string> ParseJobRecord(std::string_view json_text) {
  auto doc = base::json::Parse(json_text);
  if (!doc || !doc->root().is_object()) {
    return std::unexpected("invalid job record JSON");
  }
  const base::json::Value& root = doc->root();
  auto get_str = [&](std::string_view key) -> std::string {
    if (const auto v = root.find(key); v && v->is_string()) {
      return std::string(v->string());
    }
    return {};
  };

  JobRecord rec;
  rec.id = get_str("id");
  if (!IsValidJobId(rec.id)) {
    return std::unexpected("job record missing valid 'id'");
  }
  rec.kind = get_str("kind");
  const auto status = ParseJobStatus(get_str("status"));
  if (!status) {
    return std::unexpected("job record missing valid 'status'");
  }
  rec.status = *status;
  rec.target = get_str("target");
  rec.conflict_key = get_str("conflict_key");
  if (const auto gen = root.find("install_generation"); gen) {
    if (const auto v = gen->uint64()) rec.install_generation = *v;
  }
  if (const auto retries = root.find("retries"); retries) {
    if (const auto v = retries->uint64()) rec.retries = static_cast<std::uint32_t>(*v);
  }
  rec.created_at = get_str("created_at");
  rec.updated_at = get_str("updated_at");
  rec.completed_at = get_str("completed_at");
  rec.error = get_str("error");
  rec.result_artifact_id = get_str("result_artifact_id");
  rec.cgroup_path = get_str("cgroup_path");
  rec.lock_file = get_str("lock_file");

  if (const auto prog = root.find("progress"); prog && prog->is_object()) {
    if (const auto bd = prog->find("bytes_done"); bd) {
      if (const auto v = bd->uint64()) rec.progress.bytes_done = *v;
    }
    if (const auto bt = prog->find("bytes_total"); bt) {
      if (const auto v = bt->uint64()) rec.progress.bytes_total = *v;
    }
    if (const auto ph = prog->find("phase"); ph && ph->is_string()) {
      rec.progress.phase = std::string(ph->string());
    }
  }
  return rec;
}

// ArtifactLeaseTracker -----------------------------------------------------------------

ArtifactLeaseTracker::Lease::Lease(ArtifactLeaseTracker* tracker, std::string artifact_id)
    : tracker_(tracker), artifact_id_(std::move(artifact_id)) {}

ArtifactLeaseTracker::Lease::Lease(Lease&& other) noexcept
    : tracker_(std::exchange(other.tracker_, nullptr)),
      artifact_id_(std::move(other.artifact_id_)) {}

ArtifactLeaseTracker::Lease& ArtifactLeaseTracker::Lease::operator=(Lease&& other) noexcept {
  if (this != &other) {
    Release();
    tracker_ = std::exchange(other.tracker_, nullptr);
    artifact_id_ = std::move(other.artifact_id_);
  }
  return *this;
}

ArtifactLeaseTracker::Lease::~Lease() { Release(); }

void ArtifactLeaseTracker::Lease::Release() {
  if (tracker_ != nullptr) {
    tracker_->ReleaseOne(artifact_id_);
    tracker_ = nullptr;
    artifact_id_.clear();
  }
}

std::expected<ArtifactLeaseTracker::Lease, std::string> ArtifactLeaseTracker::Acquire(
    std::string_view artifact_id) {
  std::lock_guard<std::mutex> lock(mu_);
  if (removing_.contains(artifact_id)) {
    return std::unexpected(
        std::format("artifact '{}' is draining for removal", artifact_id));
  }
  std::string key(artifact_id);
  ++active_[key];
  return Lease(this, std::move(key));
}

void ArtifactLeaseTracker::ReleaseOne(const std::string& artifact_id) {
  std::lock_guard<std::mutex> lock(mu_);
  const auto it = active_.find(artifact_id);
  if (it != active_.end()) {
    if (it->second <= 1) {
      active_.erase(it);
    } else {
      --it->second;
    }
  }
  cv_.notify_all();
}

std::expected<void, std::string> ArtifactLeaseTracker::BeginRemovalAndWaitQuiescence(
    std::string_view artifact_id, std::chrono::milliseconds timeout) {
  std::unique_lock<std::mutex> lock(mu_);
  std::string key(artifact_id);
  if (!removing_.insert(key).second) {
    return std::unexpected(
        std::format("removal of artifact '{}' is already in progress", artifact_id));
  }
  const bool drained = cv_.wait_for(lock, timeout, [&]() {
    const auto it = active_.find(key);
    return it == active_.end() || it->second == 0;
  });
  if (!drained) {
    removing_.erase(key);
    return std::unexpected(std::format(
        "timed out waiting for quiescence on artifact '{}' ({} active lease(s) remain)",
        artifact_id, active_[key]));
  }
  return {};
}

void ArtifactLeaseTracker::FinishRemoval(std::string_view artifact_id) {
  std::lock_guard<std::mutex> lock(mu_);
  if (const auto it = removing_.find(artifact_id); it != removing_.end()) {
    removing_.erase(it);
  }
  cv_.notify_all();
}

std::size_t ArtifactLeaseTracker::ActiveLeases(std::string_view artifact_id) const {
  std::lock_guard<std::mutex> lock(mu_);
  const auto it = active_.find(artifact_id);
  return it == active_.end() ? 0 : it->second;
}

std::optional<std::string> FindDependentArtifact(const std::filesystem::path& installed_store,
                                                 std::string_view artifact_id) {
  std::error_code ec;
  if (!std::filesystem::is_directory(installed_store, ec) || ec) {
    return std::nullopt;
  }
  for (const auto& entry : std::filesystem::directory_iterator(installed_store, ec)) {
    if (ec) break;
    if (!entry.is_directory(ec) || ec) continue;
    const std::string other_id = entry.path().filename().string();
    if (other_id == artifact_id || other_id.starts_with('.')) continue;

    for (const char* manifest_name : {"manifest.json", "composition.json"}) {
      const std::filesystem::path mp = entry.path() / manifest_name;
      if (!std::filesystem::is_regular_file(mp, ec) || ec) continue;
      auto text = platform::ReadSmallFile(mp, std::size_t{4} << 20U);
      if (!text) continue;
      auto doc = base::json::Parse(*text);
      if (!doc) continue;
      if (JsonValueReferencesArtifact(doc->root(), artifact_id)) {
        return other_id;
      }
    }
  }
  return std::nullopt;
}

std::expected<void, std::string> RemoveArtifactQuiesced(
    const std::filesystem::path& installed_store, std::string_view artifact_id,
    ArtifactLeaseTracker& leases, std::chrono::milliseconds quiescence_timeout) {
  if (!IsValidArtifactId(artifact_id)) {
    return std::unexpected(std::format("invalid artifact ID '{}'", artifact_id));
  }
  const std::filesystem::path target = installed_store / artifact_id;
  std::error_code ec;
  const auto st = std::filesystem::symlink_status(target, ec);
  if (ec || std::filesystem::is_symlink(st) || !std::filesystem::is_directory(st)) {
    return std::unexpected(std::format("artifact '{}' not found in store", artifact_id));
  }

  // 1. Refuse if another artifact or composition references this artifact.
  if (auto dep = FindDependentArtifact(installed_store, artifact_id)) {
    return std::unexpected(std::format(
        "cannot remove artifact '{}': referenced by dependent artifact '{}'", artifact_id, *dep));
  }

  // 2. Block new leases and wait for active leases/I/O to drain.
  if (auto waited = leases.BeginRemovalAndWaitQuiescence(artifact_id, quiescence_timeout);
      !waited) {
    return std::unexpected(waited.error());
  }
  struct RemovalGuard {
    ArtifactLeaseTracker& tracker;
    std::string id;
    ~RemovalGuard() { tracker.FinishRemoval(id); }
  } guard{leases, std::string(artifact_id)};

  // Re-check dependents after acquiring exclusive removal gate.
  if (auto dep = FindDependentArtifact(installed_store, artifact_id)) {
    return std::unexpected(std::format(
        "cannot remove artifact '{}': referenced by dependent artifact '{}'", artifact_id, *dep));
  }

  // 3. Atomically rename into `.staging/removed-*` and delete cleanly.
  const std::filesystem::path staging = installed_store / ".staging";
  std::filesystem::create_directories(staging, ec);
  if (ec) {
    return std::unexpected(
        std::format("cannot create staging dir '{}': {}", staging.string(), ec.message()));
  }
  const std::filesystem::path tomb =
      staging / ("removed-" + std::string(artifact_id) + "-" + RandomHex12());
  if (::rename(target.c_str(), tomb.c_str()) != 0) {
    return std::unexpected(std::format("cannot move artifact '{}' to staging: {}", artifact_id,
                                       std::strerror(errno)));
  }
  std::filesystem::remove_all(tomb, ec);
  if (ec) {
    return std::unexpected(
        std::format("artifact '{}' moved to staging, cleanup failed: {}", artifact_id,
                    ec.message()));
  }
  return {};
}

// JobManager ---------------------------------------------------------------------------

JobManager::JobManager(JobRunnerConfig config, JobExecutor executor)
    : config_(std::move(config)),
      executor_(std::move(executor)),
      jobs_dir_(config_.state_dir / "jobs") {}

JobManager::~JobManager() { WaitAll(); }

std::expected<void, std::string> JobManager::PersistLocked(const JobRecord& rec) {
  return AtomicWriteFile(jobs_dir_ / (rec.id + ".json"), SerializeJobRecord(rec));
}

bool JobManager::IsSourceConfined(const std::filesystem::path& source) const {
  if (!config_.enforce_source_confinement) return true;
  if (!config_.checkpoints_dir.empty() && PathWithinRoot(config_.checkpoints_dir, source)) {
    return true;
  }
  if (config_.long_term_dir && PathWithinRoot(*config_.long_term_dir, source)) {
    return true;
  }
  return false;
}

std::expected<std::size_t, std::string> JobManager::RecoverOnStartup() {
  std::lock_guard<std::mutex> lock(mu_);
  std::error_code ec;
  if (!std::filesystem::is_directory(jobs_dir_, ec) || ec) {
    return 0;
  }

  std::size_t settled = 0;
  for (const auto& entry : std::filesystem::directory_iterator(jobs_dir_, ec)) {
    if (ec) break;
    if (!entry.is_regular_file(ec) || ec) continue;
    if (entry.path().extension() != ".json") continue;
    auto text = platform::ReadSmallFile(entry.path(), std::size_t{1} << 20U);
    if (!text) continue;
    auto parsed = ParseJobRecord(*text);
    if (!parsed) continue;

    JobRecord rec = std::move(*parsed);
    if (rec.install_generation >= next_generation_) {
      next_generation_ = rec.install_generation + 1;
    }

    if (rec.status == JobStatus::kRunning || rec.status == JobStatus::kQueued) {
      bool ended = true;
      if (!rec.cgroup_path.empty() || !rec.lock_file.empty()) {
        const std::filesystem::path cg = rec.cgroup_path;
        const std::filesystem::path lf = rec.lock_file;
        if (!cg.empty() && !lf.empty()) {
          auto check = platform::JobEnded(cg, lf);
          ended = !check || *check;
        } else if (!lf.empty()) {
          auto check = platform::LockIsFree(lf);
          ended = !check || *check;
        }
      }
      if (ended) {
        rec.status = JobStatus::kFailed;
        rec.error = "job process exited unexpectedly (settled on startup recovery)";
        rec.updated_at = UtcNowIso();
        rec.completed_at = rec.updated_at;
        if (auto saved = PersistLocked(rec); !saved) {
          return std::unexpected(saved.error());
        }
        ++settled;
      }
    }
    jobs_[rec.id] = std::move(rec);
  }
  return settled;
}

std::expected<JobRecord, std::string> JobManager::SubmitImportJob(
    const std::filesystem::path& source_path, std::string conflict_key) {
  if (source_path.empty()) {
    return std::unexpected("import source path must not be empty");
  }
  if (!IsSourceConfined(source_path)) {
    return std::unexpected(std::format(
        "import source '{}' is outside configured checkpoints/long_term store",
        source_path.string()));
  }
  std::filesystem::path stored_source = source_path;
  if (config_.enforce_source_confinement) {
    std::error_code ec;
    const auto canon = std::filesystem::weakly_canonical(source_path, ec);
    if (ec || canon.empty() || !IsSourceConfined(canon)) {
      return std::unexpected(std::format(
          "import source '{}' is outside configured checkpoints/long_term store",
          source_path.string()));
    }
    stored_source = canon;
  }

  std::vector<std::thread> to_join;
  JobRecord result;
  {
    std::lock_guard<std::mutex> lock(mu_);
    to_join.swap(finished_workers_);
    JobRecord rec;
    rec.id = "job-" + RandomHex12();
    rec.kind = "import";
    rec.status = JobStatus::kQueued;
    rec.target = stored_source.string();
    rec.conflict_key = conflict_key.empty() ? rec.target : std::move(conflict_key);
    rec.install_generation = next_generation_++;
    rec.created_at = UtcNowIso();
    rec.updated_at = rec.created_at;
    rec.progress.phase = "queued";
    rec.lock_file = (jobs_dir_ / (rec.id + ".lock")).string();

    if (auto saved = PersistLocked(rec); !saved) {
      return std::unexpected(saved.error());
    }
    jobs_[rec.id] = rec;

    if (!active_by_key_.contains(rec.conflict_key)) {
      LaunchLocked(rec.id);
      result = jobs_[rec.id];
    } else {
      result = std::move(rec);
    }
  }
  for (auto& t : to_join) {
    if (t.joinable()) t.join();
  }
  return result;
}

void JobManager::LaunchLocked(const std::string& job_id) {
  auto it = jobs_.find(job_id);
  if (it == jobs_.end()) return;
  JobRecord& rec = it->second;
  rec.status = JobStatus::kRunning;
  rec.updated_at = UtcNowIso();
  rec.progress.phase = "running";
  (void)PersistLocked(rec);
  active_by_key_[rec.conflict_key] = rec.id;

  auto run = std::make_shared<ActiveRun>();
  runs_[rec.id] = run;
  run->worker = std::thread([this, id = rec.id, run]() { RunWorker(id, run); });
}

void JobManager::ScheduleNextLocked(const std::string& conflict_key) {
  if (active_by_key_.contains(conflict_key)) return;
  // Pick the queued job for this conflict_key with the smallest install_generation.
  std::string next_id;
  std::uint64_t best_gen = UINT64_MAX;
  for (const auto& [id, rec] : jobs_) {
    if (rec.status == JobStatus::kQueued && rec.conflict_key == conflict_key &&
        rec.install_generation < best_gen) {
      best_gen = rec.install_generation;
      next_id = id;
    }
  }
  if (!next_id.empty()) {
    LaunchLocked(next_id);
  }
}

void JobManager::RunWorker(std::string job_id, std::shared_ptr<ActiveRun> run) {
  JobRecord snapshot;
  {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = jobs_.find(job_id);
    if (it == jobs_.end()) return;
    snapshot = it->second;
  }

  std::expected<JobExecutionResult, std::string> outcome;
  if (executor_) {
    JobExecutionContext ctx{
        .record = snapshot,
        .cancel_requested = run->cancel_requested,
        .report_progress =
            [this, job_id](const JobProgress& prog) {
              std::lock_guard<std::mutex> lock(mu_);
              if (auto it = jobs_.find(job_id);
                  it != jobs_.end() && it->second.status == JobStatus::kRunning) {
                it->second.progress = prog;
                it->second.updated_at = UtcNowIso();
                (void)PersistLocked(it->second);
              }
            },
    };
    outcome = executor_(ctx);
  } else {
    // Default confined execution via `llmp import --strict-links`:
    // uses delegated cgroup if available, otherwise Landlock + seccomp
    // confinement (D-074) for non-systemd runs.
    auto exe = ResolveCliExecutable();
    if (!exe) {
      outcome = std::unexpected(exe.error());
    } else {
      const std::vector<std::string> argv = {exe->string(), "import", snapshot.target, "--store",
                                             config_.installed_dir.string(), "--strict-links"};
      platform::StartJobOptions start_opts{
          .claim_pid = true,
          .capture_output = true,
          .confinement = std::nullopt,
      };
      std::expected<platform::ManagedJob, std::string> started;
      if (config_.jobs_cgroup_root) {
        started = platform::StartManagedJob(*config_.jobs_cgroup_root, snapshot.id,
                                            snapshot.lock_file, argv, start_opts);
      } else {
        std::error_code ec;
        std::filesystem::create_directories(config_.installed_dir, ec);
        std::vector<std::filesystem::path> read_roots;
        auto add_read_if_exists = [&](const std::filesystem::path& p) {
          if (p.empty()) return;
          std::error_code check_ec;
          if (std::filesystem::exists(p, check_ec) && !check_ec) {
            if (std::ranges::find(read_roots, p) == read_roots.end()) {
              read_roots.push_back(p);
            }
          }
        };
        const std::filesystem::path target_path(snapshot.target);
        if (std::filesystem::is_regular_file(target_path, ec) && !ec) {
          add_read_if_exists(target_path.parent_path());
        } else {
          add_read_if_exists(target_path);
        }
        add_read_if_exists(config_.checkpoints_dir);
        if (config_.long_term_dir) add_read_if_exists(*config_.long_term_dir);
        add_read_if_exists(exe->parent_path());
        for (const char* sys_dir : {"/usr", "/lib", "/lib64", "/etc", "/bin"}) {
          add_read_if_exists(sys_dir);
        }
        const std::vector<std::filesystem::path> write_roots = {config_.installed_dir};
        start_opts.confinement = platform::Confinement{
            .read = read_roots,
            .write = write_roots,
            .allow_fd_reopen = true,
        };
        started = platform::StartManagedJob(std::nullopt, snapshot.id, snapshot.lock_file, argv,
                                            start_opts);
      }
      if (!started) {
        outcome = std::unexpected(started.error());
      } else {
        if (!started->cgroup.empty()) {
          std::lock_guard<std::mutex> lock(mu_);
          if (auto it = jobs_.find(job_id); it != jobs_.end()) {
            it->second.cgroup_path = started->cgroup.string();
            it->second.updated_at = UtcNowIso();
            (void)PersistLocked(it->second);
          }
        }
        constexpr std::size_t kMaxCapturedOutput = std::size_t{256} << 10U;
        std::string captured_output;
        int out_fd = started->output_fd;
        auto close_out = [&]() {
          if (out_fd >= 0) {
            (void)::close(out_fd);
            out_fd = -1;
          }
        };
        auto read_available = [&]() {
          if (out_fd < 0) return;
          std::array<char, 4096> buf{};
          const ssize_t n = ::read(out_fd, buf.data(), buf.size());
          if (n > 0) {
            const auto count = static_cast<std::size_t>(n);
            // Retain the trailing kMaxCapturedOutput bytes so `published <id>`
            // and final error messages at the end of verbose imports are never
            // lost while still draining the pipe without deadlock.
            captured_output.append(buf.data(), count);
            if (captured_output.size() > kMaxCapturedOutput * 2) {
              captured_output.erase(0, captured_output.size() - kMaxCapturedOutput);
            }
          } else if (n == 0 || (n < 0 && errno != EINTR && errno != EAGAIN)) {
            close_out();
          }
        };

        int wstatus = 0;
        bool reaped = false;
        while (!run->cancel_requested.load()) {
          if (out_fd >= 0) {
            struct pollfd pfd {.fd = out_fd, .events = POLLIN, .revents = 0};
            const int pr = ::poll(&pfd, 1, 50);
            if (pr > 0 && (pfd.revents & (POLLIN | POLLHUP | POLLERR))) {
              read_available();
            }
          } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
          }
          if (!reaped && started->pid > 0) {
            const pid_t wr = ::waitpid(started->pid, &wstatus, WNOHANG);
            if (wr == started->pid) {
              reaped = true;
            }
          }
          if (!started->cgroup.empty()) {
            auto ended = platform::JobEnded(started->cgroup, snapshot.lock_file);
            if ((!ended || *ended) && out_fd < 0) break;
          } else if (reaped && out_fd < 0) {
            break;
          }
        }
        if (run->cancel_requested.load()) {
          if (!started->cgroup.empty()) {
            (void)platform::KillCgroup(started->cgroup);
          } else if (started->pid > 0) {
            (void)::kill(started->pid, SIGKILL);
          }
          close_out();
          if (!reaped && started->pid > 0) {
            while (::waitpid(started->pid, &wstatus, 0) < 0 && errno == EINTR) {}
            reaped = true;
          }
          outcome = std::unexpected("cancelled");
        } else {
          // Drain any remaining output bytes after the child exited.
          while (out_fd >= 0) {
            struct pollfd pfd {.fd = out_fd, .events = POLLIN, .revents = 0};
            const int pr = ::poll(&pfd, 1, 50);
            if (pr <= 0) break;
            read_available();
          }
          close_out();
          if (!reaped && started->pid > 0) {
            pid_t wr = -1;
            do {
              wr = ::waitpid(started->pid, &wstatus, 0);
            } while (wr < 0 && errno == EINTR);
            if (wr == started->pid) {
              reaped = true;
            }
          }
          if (reaped && WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0) {
            const auto parsed_id = ParsePublishedArtifactId(captured_output);
            outcome = JobExecutionResult{.result_artifact_id = parsed_id.value_or("")};
          } else if (reaped && WIFEXITED(wstatus)) {
            std::string msg =
                std::format("import job exited with status {}", WEXITSTATUS(wstatus));
            if (!captured_output.empty()) {
              std::string_view excerpt(captured_output);
              while (!excerpt.empty() &&
                     (excerpt.back() == '\n' || excerpt.back() == '\r' || excerpt.back() == ' ')) {
                excerpt.remove_suffix(1);
              }
              if (excerpt.size() > 256) excerpt = excerpt.substr(excerpt.size() - 256);
              if (!excerpt.empty()) msg += std::format(": {}", excerpt);
            }
            outcome = std::unexpected(std::move(msg));
          } else if (reaped && WIFSIGNALED(wstatus)) {
            outcome = std::unexpected(
                std::format("import job terminated by signal {}", WTERMSIG(wstatus)));
          } else {
            outcome = std::unexpected("import job ended without a verified exit status");
          }
        }
        started->claim.Release();
      }
    }
  }

  std::lock_guard<std::mutex> lock(mu_);
  const auto it = jobs_.find(job_id);
  if (it != jobs_.end()) {
    JobRecord& rec = it->second;
    const std::string conflict_key = rec.conflict_key;
    if (rec.status == JobStatus::kRunning) {
      if (run->cancel_requested.load()) {
        rec.status = JobStatus::kCancelled;
        rec.error = "cancelled";
        rec.progress.phase = "cancelled";
      } else if (outcome) {
        rec.status = JobStatus::kSucceeded;
        rec.result_artifact_id = outcome->result_artifact_id;
        rec.error.clear();
        rec.progress.phase = "completed";
      } else {
        rec.status = JobStatus::kFailed;
        rec.error = outcome.error();
        rec.progress.phase = "failed";
      }
      rec.updated_at = UtcNowIso();
      rec.completed_at = rec.updated_at;
      (void)PersistLocked(rec);
    }

    if (const auto ait = active_by_key_.find(conflict_key);
        ait != active_by_key_.end() && ait->second == job_id) {
      active_by_key_.erase(ait);
    }
    if (const auto rit = runs_.find(job_id); rit != runs_.end()) {
      finished_workers_.push_back(std::move(rit->second->worker));
      runs_.erase(rit);
    }
    ScheduleNextLocked(conflict_key);
  }
  cv_.notify_all();
}

std::vector<JobRecord> JobManager::ListJobs() const {
  std::lock_guard<std::mutex> lock(mu_);
  std::vector<JobRecord> out;
  out.reserve(jobs_.size());
  for (const auto& [id, rec] : jobs_) {
    out.push_back(rec);
  }
  std::ranges::sort(out, [](const JobRecord& a, const JobRecord& b) {
    return a.install_generation < b.install_generation;
  });
  return out;
}

std::optional<JobRecord> JobManager::GetJob(std::string_view job_id) const {
  std::lock_guard<std::mutex> lock(mu_);
  const auto it = jobs_.find(job_id);
  if (it == jobs_.end()) return std::nullopt;
  return it->second;
}

std::expected<JobRecord, std::string> JobManager::CancelJob(std::string_view job_id) {
  std::lock_guard<std::mutex> lock(mu_);
  const auto it = jobs_.find(job_id);
  if (it == jobs_.end()) {
    return std::unexpected(std::format("job '{}' not found", job_id));
  }
  JobRecord& rec = it->second;
  if (rec.status == JobStatus::kSucceeded || rec.status == JobStatus::kFailed ||
      rec.status == JobStatus::kCancelled) {
    return std::unexpected(
        std::format("job '{}' is already terminal ({})", job_id, ToString(rec.status)));
  }

  if (rec.status == JobStatus::kQueued) {
    rec.status = JobStatus::kCancelled;
    rec.error = "cancelled";
    rec.progress.phase = "cancelled";
    rec.updated_at = UtcNowIso();
    rec.completed_at = rec.updated_at;
    if (auto saved = PersistLocked(rec); !saved) {
      return std::unexpected(saved.error());
    }
    return rec;
  }

  // Running job: request cancellation and kill cgroup if present.
  if (const auto rit = runs_.find(rec.id); rit != runs_.end()) {
    rit->second->cancel_requested.store(true);
  }
  if (!rec.cgroup_path.empty()) {
    (void)platform::KillCgroup(rec.cgroup_path);
  }
  rec.status = JobStatus::kCancelled;
  rec.error = "cancelled";
  rec.progress.phase = "cancelled";
  rec.updated_at = UtcNowIso();
  rec.completed_at = rec.updated_at;
  if (auto saved = PersistLocked(rec); !saved) {
    return std::unexpected(saved.error());
  }
  return rec;
}

std::expected<JobRecord, std::string> JobManager::RetryJob(std::string_view job_id) {
  std::lock_guard<std::mutex> lock(mu_);
  const auto it = jobs_.find(job_id);
  if (it == jobs_.end()) {
    return std::unexpected(std::format("job '{}' not found", job_id));
  }
  JobRecord& rec = it->second;
  if (rec.status != JobStatus::kFailed && rec.status != JobStatus::kCancelled) {
    return std::unexpected(
        std::format("job '{}' cannot be retried in state '{}'", job_id, ToString(rec.status)));
  }
  if (runs_.contains(rec.id)) {
    return std::unexpected(
        std::format("job '{}' is still stopping; retry once it exits", job_id));
  }
  if (rec.kind == "import" && !IsSourceConfined(rec.target)) {
    return std::unexpected(std::format(
        "import source '{}' is outside configured checkpoints/long_term store", rec.target));
  }
  rec.status = JobStatus::kQueued;
  rec.error.clear();
  rec.completed_at.clear();
  rec.progress = JobProgress{.bytes_done = 0, .bytes_total = 0, .phase = "queued"};
  rec.install_generation = next_generation_++;
  ++rec.retries;
  rec.updated_at = UtcNowIso();
  if (auto saved = PersistLocked(rec); !saved) {
    return std::unexpected(saved.error());
  }
  if (!active_by_key_.contains(rec.conflict_key)) {
    LaunchLocked(rec.id);
  }
  return rec;
}

void JobManager::WaitAll() {
  std::vector<std::thread> to_join;
  {
    std::unique_lock<std::mutex> lock(mu_);
    cv_.wait(lock, [&]() { return runs_.empty() && active_by_key_.empty(); });
    to_join.swap(finished_workers_);
  }
  for (auto& t : to_join) {
    if (t.joinable()) t.join();
  }
}

std::expected<void, std::string> ApplyImportConfinement(
    const std::vector<std::filesystem::path>& read_roots,
    const std::filesystem::path& staging_dir) {
  std::vector<std::filesystem::path> write_roots = {staging_dir};
  platform::Confinement conf{
      .read = read_roots,
      .write = write_roots,
      .allow_fd_reopen = true,
  };
  return platform::ConfineSelf(conf);
}

std::expected<std::filesystem::path, std::string> ResolveCliExecutable() {
  auto is_executable_file = [](const std::filesystem::path& p) -> bool {
    std::error_code ec;
    return p.is_absolute() && std::filesystem::is_regular_file(p, ec) && !ec &&
           ::access(p.c_str(), X_OK) == 0;
  };

  // 1. Explicit environment override (tests and custom deployments).
  // NOLINTNEXTLINE(concurrency-mt-unsafe): read-only lookup of process environment
  if (const char* override_env = std::getenv("LLMP_CLI_PROGRAM");
      override_env != nullptr && override_env[0] != '\0') {
    std::filesystem::path p(override_env);
    std::error_code ec;
    auto canon = std::filesystem::weakly_canonical(p, ec);
    if (!ec && !canon.empty()) p = std::move(canon);
    if (!is_executable_file(p)) {
      return std::unexpected(
          std::format("LLMP_CLI_PROGRAM '{}' is not an executable absolute path", override_env));
    }
    return p;
  }

  // 2. Sibling paths relative to the running executable (never llmp-runtime).
  std::vector<std::filesystem::path> candidates;
  if (auto self = platform::RunningExecutablePath(); self) {
    if (self->filename() == "llmp") {
      candidates.push_back(*self);
    }
    const std::filesystem::path dir = self->parent_path();
    candidates.push_back(dir / "llmp");
    candidates.push_back(dir / ".." / "cli" / "llmp");
    candidates.push_back(dir / ".." / ".." / "bin" / "llmp");
  }
  candidates.emplace_back("/usr/bin/llmp");
  candidates.emplace_back("/usr/local/bin/llmp");

  for (const auto& cand : candidates) {
    std::error_code ec;
    const auto canon = std::filesystem::weakly_canonical(cand, ec);
    if (ec || canon.empty()) continue;
    if (canon.filename() == "llmp-runtime") continue;
    if (is_executable_file(canon)) {
      return canon;
    }
  }
  return std::unexpected(
      "cannot resolve llmp CLI executable (checked sibling ../cli/llmp, /usr/bin/llmp; "
      "set LLMP_CLI_PROGRAM to override)");
}

std::optional<std::string> ParsePublishedArtifactId(std::string_view output) {
  std::optional<std::string> found;
  std::size_t pos = 0;
  while (pos < output.size()) {
    const std::size_t nl = output.find('\n', pos);
    std::string_view line =
        nl == std::string_view::npos ? output.substr(pos) : output.substr(pos, nl - pos);
    while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) {
      line.remove_suffix(1);
    }
    while (!line.empty() && (line.front() == ' ' || line.front() == '\t')) {
      line.remove_prefix(1);
    }
    for (const std::string_view prefix : {"published ", "verified "}) {
      if (line.starts_with(prefix)) {
        std::string_view rest = line.substr(prefix.size());
        while (!rest.empty() && (rest.front() == ' ' || rest.front() == '\t')) {
          rest.remove_prefix(1);
        }
        const std::size_t sp = rest.find_first_of(" \t");
        const std::string_view token =
            sp == std::string_view::npos ? rest : rest.substr(0, sp);
        if (IsValidArtifactId(token)) {
          found = std::string(token);
        }
      }
    }
    if (nl == std::string_view::npos) break;
    pos = nl + 1;
  }
  return found;
}

std::expected<std::vector<ArtifactLeaseTracker::Lease>, std::string>
AcquireConfiguredArtifactLeases(std::span<const config::ModelEntry> models,
                                ArtifactLeaseTracker& leases) {
  std::set<std::string> ids;
  for (const config::ModelEntry& entry : models) {
    if (entry.artifact && !entry.artifact->empty()) ids.insert(*entry.artifact);
    if (entry.composition && !entry.composition->empty()) ids.insert(*entry.composition);
    if (entry.drafter && !entry.drafter->empty()) ids.insert(*entry.drafter);
    for (const std::string& enc : entry.encoders) {
      if (!enc.empty()) ids.insert(enc);
    }
  }
  std::vector<ArtifactLeaseTracker::Lease> held;
  held.reserve(ids.size());
  for (const std::string& id : ids) {
    auto lease = leases.Acquire(id);
    if (!lease) {
      return std::unexpected(lease.error());
    }
    held.push_back(std::move(*lease));
  }
  return held;
}

}  // namespace llmp::management
