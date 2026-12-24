// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "import/writer.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <cstdlib>
#include <deque>
#include <format>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "artifact/composition.h"
#include "artifact/engram_map.h"
#include "artifact/external_table.h"
#include "artifact/format_json.h"
#include "artifact/identity.h"
#include "artifact/schema.h"
#include "base/gguf.h"
#include "base/json.h"
#include "components/component.h"
#include "components/step.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "import/engram_token_map.h"
#include "import/external_engram.h"
#include "import/indexed_parts.h"
#include "import/part_slicer.h"
#include "import/route.h"
#include "import/space_check.h"
#include "import/stream.h"
#include "planner/cell_placement.h"
#include "planner/partition.h"
#include "platform/files.h"
#include "platform/job.h"
#include "platform/lock_file.h"
#include "platform/sockets.h"
#include "spec/mapping.h"
#include "spec/stored.h"

namespace llmp::import {
namespace {
// A table group's member read by rows: a matrix of addressable rows. A
// stack of tables (embedding.sum's, three-dimensional) is one whole weight.
bool RowTable(const format::TensorFormat& f, format::PartRole part) {
  return f.shape.rank <= 2 && format::RowBytes(f, part).has_value();
}
namespace fs = std::filesystem;
using FD = artifact::FileDescriptor;
constexpr std::uint64_t kShardTarget = std::uint64_t{4} << 30U;
constexpr std::uint64_t kMaxOutput = std::uint64_t{1} << 50U;
std::unexpected<Error> Bad(std::string_view reason, Rule rule = Rule::kIo) {
  return std::unexpected(Error{.rule = rule, .reason = reason});
}
std::string Q(std::string_view value) {
  std::string result;
  base::json::AppendQuoted(value, result);
  return result;
}
std::string N(std::uint64_t value) { return std::to_string(value); }
std::string A(const std::vector<std::string>& values) {
  std::string text = "[";
  for (const auto& value : values) {
    if (text.size() > 1) text += ',';
    text += value;
  }
  return text + ']';
}
std::string O(const std::map<std::string, std::string>& values) {
  std::string text = "{";
  for (const auto& [key, value] : values) {
    if (text.size() > 1) text += ',';
    text += Q(key) + ':' + value;
  }
  return text + '}';
}
std::string Hex(std::string_view bytes) {
  return base::ToHex(base::Sha256().Update(bytes).Finish());
}
std::uint64_t Align(std::uint64_t n, std::uint64_t alignment) {
  return (n + alignment - 1) / alignment * alignment;
}
bool SafeName(std::string_view name) { return artifact::schema::IsFileName(name); }
std::expected<void, Error> Write(int fd, std::uint64_t at, std::span<const std::byte> bytes) {
  while (!bytes.empty()) {
    const auto n = ::pwrite(fd, bytes.data(), bytes.size(), static_cast<off_t>(at));
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return Bad("cannot write an artifact file");
    at += static_cast<std::uint64_t>(n);
    bytes = bytes.subspan(static_cast<std::size_t>(n));
  }
  return {};
}
// The names directly beneath `staging` that some process holds open or
// mapped: a scan of /proc/*/fd and /proc/*/maps for paths under its real
// path (a renamed directory's open descriptors follow it). It sees the
// caller's own processes, and others' only with the privilege to read their
// /proc entries: the runtime and imports run as one service user (D-054).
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
  // Explicit increments with an error code: a process that exits during
  // the scan makes its fd directory's next read fail (ENOENT), which the
  // throwing increment of a range-for would turn into an abort
  // (-fno-exceptions, D-066).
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
constexpr std::string_view kReplaceBackupPrefix = "replace-backup-";
constexpr std::string_view kRetiredBackupPrefix = "retired-backup-";

bool IsHexId64(std::string_view sv) {
  if (sv.size() != 64U) return false;
  return std::ranges::all_of(
      sv, [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
}

std::optional<std::string> ParseReplaceBackupId(std::string_view name) {
  if (!name.starts_with(kReplaceBackupPrefix)) return std::nullopt;
  const std::string_view rest = name.substr(kReplaceBackupPrefix.size());
  if (rest.size() == 64U) {
    return IsHexId64(rest) ? std::optional<std::string>(std::string(rest)) : std::nullopt;
  }
  if (rest.size() > 64U && (rest[64] == '-' || rest[64] == '.') && IsHexId64(rest.substr(0, 64U))) {
    return std::string(rest.substr(0, 64U));
  }
  return std::nullopt;
}

std::expected<void, Error> Sync(const fs::path& path) {
  FD file(::open(path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
  if (!file.valid() || ::fsync(file.get()) != 0) return Bad("cannot sync an artifact directory");
  return {};
}

// Restores any interrupted non-RENAME_EXCHANGE replacement backup
// (`replace-backup-<64-hex>*`) back into `store/<id>` if `store/<id>` is
// missing. Must run before `SweepOrphanedStagingJobs` under the store lock so
// a crash or SIGKILL between `old -> backup` and `staged -> final` never
// destroys a working installation.
std::expected<void, Error> RecoverInterruptedReplacements(const fs::path& store,
                                                          const fs::path& staging) {
  std::error_code error;
  std::vector<std::pair<std::string, fs::path>> backups;
  for (fs::directory_iterator entry(staging, error), end; !error && entry != end;
       entry.increment(error)) {
    const auto name = entry->path().filename().string();
    auto id = ParseReplaceBackupId(name);
    if (!id) continue;
    std::error_code st_err;
    const auto st = fs::symlink_status(entry->path(), st_err);
    if (st_err) {
      return Bad("cannot inspect replacement backup in staging directory");
    }
    if (fs::is_symlink(st) || !fs::is_directory(st)) continue;
    backups.emplace_back(std::move(*id), entry->path());
  }
  if (error) {
    return Bad("cannot scan staging directory for interrupted replacements");
  }
  if (backups.empty()) return {};
  std::ranges::sort(backups, [](const auto& a, const auto& b) {
    return a.second.filename().string() < b.second.filename().string();
  });
  for (const auto& [id, backup_path] : backups) {
    const fs::path dest = store / id;
    std::error_code dest_err;
    const auto dest_st = fs::symlink_status(dest, dest_err);
    if (!dest_err) {
      if (!fs::is_symlink(dest_st) && fs::is_directory(dest_st)) continue;
      return Bad("destination path is not a regular directory while restoring replacement backup");
    }
    if (dest_err != std::errc::no_such_file_or_directory) {
      return Bad("cannot inspect destination while restoring replacement backup");
    }
    if (auto moved = platform::RenameNoReplace(backup_path, dest); !moved) {
      if (moved.error() == std::errc::file_exists ||
          moved.error() == std::errc::directory_not_empty) {
        std::error_code recheck_err;
        const auto recheck_st = fs::symlink_status(dest, recheck_err);
        if (!recheck_err && !fs::is_symlink(recheck_st) && fs::is_directory(recheck_st)) continue;
      }
      return Bad("cannot restore interrupted replacement backup");
    }
    if (auto ok = Sync(store); !ok) return std::unexpected(ok.error());
    if (auto ok = Sync(staging); !ok) return std::unexpected(ok.error());
  }
  return {};
}

// Abandoned jobs and replaced artifacts moved aside (D-138), unless a
// process still holds them: a runtime that opened the replaced artifact
// keeps reading it (it reopens shards beneath its directory descriptor).
void SweepOrphanedStagingJobs(const fs::path& store, const fs::path& staging) {
  std::error_code error;
  std::vector<fs::path> candidates;
  for (fs::directory_iterator entry(staging, error), end; !error && entry != end;
       entry.increment(error)) {
    const auto name = entry->path().filename().string();
    std::error_code kind_error;
    const auto st = fs::symlink_status(entry->path(), kind_error);
    if (kind_error || fs::is_symlink(st) || !fs::is_directory(st)) continue;
    if (name.starts_with("job-") || name.starts_with("replaced-") || name.starts_with("removed-") ||
        name.starts_with(kRetiredBackupPrefix)) {
      candidates.push_back(entry->path());
    } else if (auto id = ParseReplaceBackupId(name); id) {
      // Only remove a replacement backup when the published destination
      // already exists as a real directory (meaning replacement succeeded and
      // only backup cleanup was interrupted). Never delete a backup while
      // `store/<id>` is absent or obstructed by a symlink/non-directory.
      std::error_code dest_err;
      const auto dest_st = fs::symlink_status(store / *id, dest_err);
      if (!dest_err && !fs::is_symlink(dest_st) && fs::is_directory(dest_st)) {
        candidates.push_back(entry->path());
      }
    }
  }
  if (candidates.empty()) return;
  const auto held = HeldStagingEntries(staging);
  for (const auto& path : candidates) {
    if (held.contains(path.filename().string())) continue;
    std::error_code remove_err;
    fs::remove_all(path, remove_err);
  }
}
std::expected<FD, Error> Create(const fs::path& path) {
  FD file(::open(path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600));
  if (!file.valid()) return Bad("cannot create an artifact staging file");
  if (::fchmod(file.get(), 0600) != 0) return Bad("cannot set artifact file permissions");
  return file;
}
std::expected<void, Error> Save(const fs::path& path, std::string_view text) {
  auto file = Create(path);
  if (!file) return std::unexpected(file.error());
  if (auto ok = Write(file->get(), 0, std::as_bytes(std::span(text))); !ok) return ok;
  if (::fsync(file->get()) != 0) return Bad("cannot sync an artifact file");
  return {};
}
struct Cleanup {
  fs::path path{};
  explicit Cleanup(fs::path p) : path(std::move(p)) {}
  Cleanup(const Cleanup&) = delete;
  Cleanup& operator=(const Cleanup&) = delete;
  Cleanup(Cleanup&&) = delete;
  Cleanup& operator=(Cleanup&&) = delete;
  ~Cleanup() {
    std::error_code ignored;
    if (!path.empty()) fs::remove_all(path, ignored);
  }
};
std::expected<void, Error> RequestEnvPublishGrant(std::string_view id,
                                                  std::span<const std::string> refs) {
  // NOLINTNEXTLINE(concurrency-mt-unsafe): read-only lookup of inherited job env
  const char* req_env = std::getenv(std::string(platform::kPublishGrantReqFdVariable).c_str());
  // NOLINTNEXTLINE(concurrency-mt-unsafe): read-only lookup of inherited job env
  const char* rep_env = std::getenv(std::string(platform::kPublishGrantRepFdVariable).c_str());
  if ((req_env == nullptr || req_env[0] == '\0') && (rep_env == nullptr || rep_env[0] == '\0')) {
    return {};
  }
  if (req_env == nullptr || rep_env == nullptr) {
    return Bad("incomplete publication grant channel environment", Rule::kConfig);
  }
  int req_fd = -1;
  int rep_fd = -1;
  const std::string_view req_sv(req_env);
  const std::string_view rep_sv(rep_env);
  const auto r1 = std::from_chars(req_sv.data(), req_sv.data() + req_sv.size(), req_fd);
  const auto r2 = std::from_chars(rep_sv.data(), rep_sv.data() + rep_sv.size(), rep_fd);
  if (r1.ec != std::errc{} || r1.ptr != req_sv.data() + req_sv.size() || req_fd < 0 ||
      r2.ec != std::errc{} || r2.ptr != rep_sv.data() + rep_sv.size() || rep_fd < 0) {
    return Bad("invalid publication grant channel descriptor", Rule::kConfig);
  }
  std::string line = "GRANT " + std::string(id);
  for (const std::string& ref : refs) {
    line.push_back(' ');
    line.append(ref);
  }
  line.push_back('\n');
  std::size_t off = 0;
  while (off < line.size()) {
    const ssize_t n = ::write(req_fd, line.data() + off, line.size() - off);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return Bad("publication grant request failed");
    off += static_cast<std::size_t>(n);
  }
  std::string reply;
  char ch = 0;
  while (reply.size() < 512) {
    const ssize_t n = ::read(rep_fd, &ch, 1);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) break;
    if (ch == '\n') break;
    if (ch != '\r') reply.push_back(ch);
  }
  if (reply == "OK") return {};
  return std::unexpected(Error{.rule = Rule::kIo,
                               .reason = "publication grant denied",
                               .detail = reply.empty() ? ErrorDetail{} : ErrorDetail(reply)});
}

// Publishes the verified staged `job` as `store/id` (D-138), under the held
// import lock. A new ID is renamed in. An existing directory of the ID that
// `same` accepts (it opens as this ID with this content) is reused and the
// job dropped. Any other one, an earlier import of the same identity or a
// damaged one, is replaced: the job and it swap names atomically
// (RENAME_EXCHANGE, so the ID never disappears), the previous directory
// moves to `.staging/replaced-<id>-<job>` and is deleted unless a process
// holds it, which the next import's sweep retries. `what` names the kind.
template <typename Same>
std::expected<WriteResult, Error> PublishStaged(const fs::path& store, const fs::path& staging,
                                                Cleanup& cleanup, const std::string& id,
                                                const std::string& content, Same same,
                                                std::string_view what,
                                                const PublishGrantHook& publish_grant = {},
                                                std::span<const std::string> referenced = {}) {
  const fs::path& job = cleanup.path;
  const auto destination = store / id;
  WriteResult result{.id = id, .path = destination, .content = content};
  if (same(destination)) {
    std::error_code remove_err;
    fs::remove_all(job, remove_err);
    cleanup.path.clear();
    result.reused = true;
    return result;
  }
  if (publish_grant) {
    if (auto granted = publish_grant(id, referenced); !granted) {
      return std::unexpected(granted.error());
    }
  } else {
    if (auto granted = RequestEnvPublishGrant(id, referenced); !granted) {
      return std::unexpected(granted.error());
    }
  }
  const auto durable = [&]() -> std::expected<WriteResult, Error> {
    if (auto ok = Sync(staging); !ok)
      return Bad(std::format("{} published; staging directory durability sync failed", what));
    if (auto ok = Sync(store); !ok)
      return Bad(std::format("{} published; store directory durability sync failed", what));
    return result;
  };
  auto renamed = platform::RenameNoReplace(job, destination);
  if (renamed) {
    cleanup.path.clear();
    return durable();
  }
  if (renamed.error() != std::errc::file_exists &&
      renamed.error() != std::errc::directory_not_empty)
    return Bad(std::format("cannot publish {}", what));
  if (same(destination)) {
    std::error_code remove_err;
    fs::remove_all(job, remove_err);
    cleanup.path.clear();
    result.reused = true;
    return result;
  }
  const std::string job_name = job.filename().string();
  fs::path moved_aside = staging / ("replaced-" + id + "-" + job_name);
  if (auto exchanged = platform::RenameExchange(job, destination); exchanged) {
    // `job` now names the previous directory; nothing below may delete the
    // new one.
    if (::rename(job.c_str(), moved_aside.c_str()) != 0) {
      // The previous one stays as a job directory the next sweep removes.
      cleanup.path.clear();
      result.replaced = true;
      return durable();
    }
    cleanup.path.clear();
  } else if (exchanged.error() == std::errc::invalid_argument ||
             exchanged.error() == std::errc::function_not_supported ||
             exchanged.error() == std::errc::operation_not_supported) {
    // No atomic exchange: move the previous installation to a crash-recoverable
    // backup path in staging and sync parent directories before renaming the
    // new one in. If the process is killed between the two renames, the next
    // `StoreLock::Acquire` restores `backup` back to `destination`.
    const fs::path backup = staging / (std::string(kReplaceBackupPrefix) + id + "-" + job_name);
    if (!platform::RenameNoReplace(destination, backup))
      return Bad(std::format("cannot move the previous {} aside", what));
    (void)Sync(staging);
    (void)Sync(store);
    if (!platform::RenameNoReplace(job, destination)) {
      if (platform::RenameNoReplace(backup, destination)) {
        (void)Sync(store);
        (void)Sync(staging);
      }
      return Bad(std::format("cannot publish {}", what));
    }
    cleanup.path.clear();
    // Replacement is complete in `store/<id>`. Sync `store` first, then retire
    // the backup name before checking open readers or deleting so a later
    // removal of `store/<id>` can never resurrect the previous version.
    (void)Sync(store);
    const fs::path retired = staging / (std::string(kRetiredBackupPrefix) + id + "-" + job_name);
    if (platform::RenameNoReplace(backup, retired)) {
      (void)Sync(staging);
      moved_aside = retired;
    } else {
      moved_aside = backup;
    }
  } else {
    return Bad(std::format("cannot replace the previous {}", what));
  }
  result.replaced = true;
  auto published = durable();
  if (!published) return published;
  if (HeldStagingEntries(staging).contains(moved_aside.filename().string())) {
    result.previous_in_use = true;
  } else {
    std::error_code remove_err;
    fs::remove_all(moved_aside, remove_err);
  }
  return result;
}
// The lock a publication holds: the caller's on this store, or its own.
std::expected<std::optional<StoreLock>, Error> HeldLock(const fs::path& store,
                                                        const StoreLock* lock) {
  if (lock != nullptr) {
    if (lock->store() != store)
      return Bad("the held import lock is another store's", Rule::kConfig);
    return std::optional<StoreLock>{};
  }
  auto own = StoreLock::Acquire(store);
  if (!own) return std::unexpected(own.error());
  return std::optional<StoreLock>(std::move(*own));
}
// NOLINTBEGIN(readability-redundant-member-init)
struct Member {
  std::uint32_t tensor = 0;
  std::optional<std::uint32_t> expert{};
  std::uint64_t offset = 0, bytes = 0, readable = 0;
  format::TensorFormat format{};
};
struct Group {
  std::string kind{};
  std::optional<std::uint32_t> layer{}, expert{};
  std::uint32_t shard = 0;
  std::uint64_t offset = 0, used = 0, stored = 0, first_chunk = 0;
  std::vector<Member> members{};
};
struct Shard {
  std::string path{}, header{};
  artifact::CellRecord cell{};
  std::uint64_t bytes = 0;
};
// Borrowed only from private owned normalization products. This type and its
// construction stay inside the common writer; it is not normalization authority.
struct PublicationView {
  const Checkpoint& checkpoint;
  const spec::Source& canonical_source;
  const spec::ModelSpec& model_spec;
  std::uint64_t payload = 0;
  const NormalizedPlan* copy = nullptr;
  const IndexedPartPlan* parts = nullptr;
  std::span<const CopyRoute> copy_routes{};
  std::span<const NormalizedPartBinding> bindings{};
  std::span<const SemanticReceipt> semantic{};
  std::span<const PlannedPartFold> planned_folds{};
  std::span<const AppliedSourceFold> source_folds{};
  // The trailing canonical tensors, each one whole part the importer derived
  // from one source file whose whole content is its parsed receipt.
  std::span<const GeneratedPart> generated{};
  // Each canonical tensor's group where the spec's bindings do not say
  // (ComponentPlan::groups); empty: by the spec.
  std::span<const ComponentGroup> groups{};
  std::string_view mapping_architecture{};
  std::uint16_t mapping_version = 0;
  // NOLINTEND(readability-redundant-member-init)
  const Checkpoint& source() const { return checkpoint; }
  const spec::Source* rank_source = nullptr;
  const spec::Source& canonical() const { return rank_source ? *rank_source : canonical_source; }
  const spec::ModelSpec& spec() const { return model_spec; }
  std::size_t members() const {
    if (copy) return copy->routes().size();
    if (!copy_routes.empty()) return copy_routes.size();
    return parts ? parts->members().size() : 0;
  }
};
// An artifact of a composition's second stage (its tensors alone, beside
// the first stage's artifact): a drafter beside its target, or a decision
// head beside its backbone (import/decision_pipeline.h), whose bindings to
// the first stage (spec::WeightBinding::stage) name that artifact's tensors.
bool IsSecondStageArtifact(const spec::ModelSpec& model) {
  return model.stages.size() == 2 && model.stages[1].artifact == 1 &&
         (model.stages[1].role == spec::StageRole::kDrafter ||
          (model.pipeline == spec::PipelineKind::kDecision &&
           model.stages[0].role == spec::StageRole::kTarget &&
           model.stages[1].role == spec::StageRole::kEncoder));
}
bool ValidatePublicationSpec(const spec::ModelSpec& model,
                             std::span<const spec::SourceTensor> tensors) {
  if (!IsSecondStageArtifact(model)) {
    return components::ValidateSpec(model, tensors, components::ValidationPurpose::kImport)
        .has_value();
  }
  if (!spec::Validate(model)) return false;
  const spec::Stage& drafter = model.stages[1];
  const auto check_component = [&](const spec::ComponentRef& c) {
    for (const auto& w : c.weights) {
      if (!w.stage.empty() && w.stage != drafter.name) continue;
      if (!std::ranges::any_of(tensors, [&](const spec::SourceTensor& t) {
            return t.name == w.tensor && t.part == w.part && t.experts == w.experts;
          }))
        return false;
    }
    return true;
  };
  if (drafter.embedding && !check_component(*drafter.embedding)) return false;
  if (drafter.stream.mixing && !check_component(*drafter.stream.mixing)) return false;
  if (!std::ranges::all_of(drafter.side,
                           [&](const auto& side) { return check_component(side.source); }))
    return false;
  if (!std::ranges::all_of(drafter.layers, [&](const auto& layer) {
        return std::ranges::all_of(layer.components, check_component);
      }))
    return false;
  if (drafter.heads.final_norm && !check_component(*drafter.heads.final_norm)) return false;
  if (drafter.heads.output && !check_component(*drafter.heads.output)) return false;
  return std::ranges::all_of(drafter.heads.mtp, check_component);
}
// NOLINTBEGIN(readability-redundant-member-init)
struct Copy {
  // `source_tensor`: the checkpoint's tensor it streams, whose block scales
  // are checked as they stream (format::FirstUndefinedScale).
  std::uint32_t file = 0, tensor = 0, source_tensor = 0;
  // `span`: the output range its writes lie in (an interleaved lane's rows,
  // beside its sibling lanes; otherwise its output bytes).
  std::uint64_t source = 0, destination = 0, bytes = 0, output_bytes = 0, span = 0;
  std::optional<PartRouteExecution> route{};
};
struct Destination {
  std::uint32_t tensor = 0, shard = 0;
  std::uint64_t begin = 0, end = 0, output = 0;
};
struct SemanticCheck {
  const SemanticReceipt* receipt = nullptr;
  std::uint64_t received = 0;
  base::Sha256 hash{};
};
// A Copy holds its route's cursor (a kv_b split's geometry included: 320).
static_assert(format::PartList::kMax <= 4);
static_assert(sizeof(Copy) <= 320 && sizeof(Destination) <= 64 && sizeof(SemanticCheck) <= 256);
struct Layout {
  std::uint64_t metadata_bytes = 0;
  std::vector<Group> groups{};
  std::vector<Shard> shards{};
  std::map<std::uint32_t, std::uint32_t> mirrors{};
  std::map<std::uint32_t, components::RoleSplit> cuts{};
  // All route cursors borrow this stable allocation; destruction retires the
  // cursors first. Serial source callbacks share it without payload retention.
  std::vector<std::byte> workspace{};
  std::vector<Copy> copies{};
  std::vector<Destination> destinations{};
  std::vector<std::size_t> first_destination{};
  std::vector<SemanticCheck> semantic{};
  std::vector<artifact::AppliedFold> folds{};
  std::vector<artifact::AppliedFold> source_folds{};
  std::vector<artifact::Relayout> relayouts{};
  std::vector<artifact::Transcode> transcodes{};
  // Shared input orders (SharedInputOrders): each canonical tensor's tied
  // aliases, sorted by name, and the SHA-256 of the bytes they share.
  std::vector<std::vector<std::uint32_t>> aliases{};
  std::vector<base::Sha256Digest> alias_sha256{};
  std::uint32_t experts = 0;
  // Validated external row tables (not copied into `data/NNNNN.safetensors`).
  struct ExternalBinding {
    std::uint32_t table_index = 0;
    artifact::ExternalTablePart part = artifact::ExternalTablePart::kNone;
  };
  std::vector<artifact::ExternalTableRef> external_tables{};
  std::map<std::uint32_t, ExternalBinding> external_by_source{};
  std::vector<std::optional<ExternalBinding>> external_resources{};
};
// NOLINTEND(readability-redundant-member-init)
struct GroupKey {
  // Table, global, each layer followed by its experts, head.
  std::uint32_t order = 0, layer = 0;
  auto operator<=>(const GroupKey&) const = default;
};
// The shared workspace every route cursor borrows (one route streams at a
// time): 64 KiB covers the folds and permuted folds; a scale-atom route
// needs two of its 128-row bands, so a wide table (NVFP4 at hidden 7168:
// 448 scales a row, 112 KiB) sizes it. A permuted MXFP8 scale plane
// needs that plane plus one atom band. Place funds it before Transfers
// allocates it.
std::uint64_t PublicationWorkspaceBytes(const PublicationView& plan) {
  constexpr std::uint64_t kFoldWorkspace = 65536;
  return plan.parts != nullptr ? std::max(kFoldWorkspace, plan.parts->route_workspace_bytes())
                               : kFoldWorkspace;
}
// The same elements in the same order (a role's squeeze drops a unit axis).
bool SameElements(const format::Shape& a, const format::Shape& b) {
  std::uint64_t x = 1;
  std::uint64_t y = 1;
  for (std::size_t d = 0; d < a.rank; ++d)
    if (__builtin_mul_overflow(x, a.ne[d], &x)) return false;
  for (std::size_t d = 0; d < b.rank; ++d)
    if (__builtin_mul_overflow(y, b.ne[d], &y)) return false;
  return x == y;
}
std::expected<void, Error> Transfers(const PublicationView& plan, Layout& layout) {
  const auto& source = plan.source();
  const auto& tensors = plan.canonical().tensors;
  const auto valid_extent = [&](const Extent& e) {
    return e.file < source.files.size() && e.bytes != 0 && e.offset <= source.files[e.file].bytes &&
           e.bytes <= source.files[e.file].bytes - e.offset;
  };
  std::map<std::pair<std::uint32_t, format::PartRole>, std::uint32_t> binding;
  std::vector<std::uint8_t> used(source.tensors.size(), 0);
  const std::size_t bound = tensors.size() - std::min(tensors.size(), plan.generated.size());
  if (!plan.generated.empty() && (!plan.parts || bound + plan.generated.size() != tensors.size()))
    return Bad("generated parts need a part publication", Rule::kConfig);
  for (std::size_t g = 0; g < plan.generated.size(); ++g) {
    const auto& gen = plan.generated[g];
    const auto parts = format::PartsOf(tensors[bound + g].format);
    const auto part = parts ? parts->Find(tensors[bound + g].part) : std::nullopt;
    if (gen.tensor != bound + g || tensors[gen.tensor].experts || !part ||
        part->bytes != gen.bytes.size() || gen.file >= source.files.size() ||
        source.files[gen.file].parsed.bytes != source.files[gen.file].bytes ||
        std::ranges::any_of(source.tensors,
                            [&](const Tensor& t) { return t.extent.file == gen.file; }))
      return Bad("generated part identity, size or source file", Rule::kConfig);
  }
  if (plan.parts) {
    if (plan.bindings.size() != bound || plan.parts->dispositions().size() != source.tensors.size())
      return Bad("part publication binding or disposition count", Rule::kConfig);
    for (std::size_t i = 0; i < bound; ++i) {
      const auto& b = plan.bindings[i];
      if (b.output >= plan.parts->outputs().size())
        return Bad("part publication binding index", Rule::kConfig);
      const auto& output = plan.parts->outputs()[b.output];
      if (tensors[i].format != output.format || tensors[i].part != b.part ||
          !output.parts.Find(b.part) ||
          !binding.emplace(std::pair(b.output, b.part), static_cast<std::uint32_t>(i)).second)
        return Bad("part publication binding geometry or duplicate", Rule::kConfig);
    }
    std::set<std::string_view> fold_names;
    std::size_t folded_parts = 0;
    for (const auto& receipt : plan.planned_folds) {
      if (!spec::FindFold(receipt.fold) || !fold_names.insert(receipt.fold).second ||
          receipt.outputs.empty())
        return Bad("publication fold name or duplicate", Rule::kConfig);
      // The stages that run from this artifact: a drafter's alone (stage 1,
      // artifact 1), beside its target's carrier.
      const bool drafter = IsSecondStageArtifact(plan.spec());
      for (const auto& stage : plan.spec().stages)
        if (stage.artifact == (drafter ? 1U : 0U) &&
            !std::ranges::contains(stage.folds, receipt.fold))
          return Bad("publication fold absent from stage", Rule::kConfig);
      artifact::AppliedFold fold{.name = receipt.fold, .tensors = {}};
      std::set<std::uint32_t> folded_outputs;
      for (const auto output : receipt.outputs) {
        if (output >= plan.parts->outputs().size() || !folded_outputs.insert(output).second)
          return Bad("publication fold output index or duplicate", Rule::kConfig);
        for (const auto& part : plan.parts->outputs()[output].parts.parts()) {
          const auto at = binding.find({output, part.role});
          if (at == binding.end() || ++folded_parts > artifact::kMaxEntries)
            return Bad("publication fold part coverage", Rule::kBounds);
          fold.tensors.push_back(tensors[at->second].name);
        }
      }
      std::ranges::sort(fold.tensors);
      layout.folds.push_back(std::move(fold));
    }
    // Relayouts (D-113): every part of each relaid-out output, by the
    // layout its sources held.
    for (std::uint32_t o = 0; o < plan.parts->outputs().size(); ++o) {
      const auto& output = plan.parts->outputs()[o];
      if (!output.relayout_from) continue;
      auto found =
          std::ranges::find(layout.relayouts, *output.relayout_from, &artifact::Relayout::from);
      if (found == layout.relayouts.end()) {
        layout.relayouts.push_back({.from = *output.relayout_from, .tensors = {}});
        found = std::prev(layout.relayouts.end());
      }
      for (const auto& part : output.parts.parts()) {
        const auto at = binding.find({o, part.role});
        if (at == binding.end()) return Bad("publication relayout part coverage", Rule::kConfig);
        found->tensors.push_back(tensors[at->second].name);
      }
    }
    for (auto& relayout : layout.relayouts) std::ranges::sort(relayout.tensors);
    // Opt-in transcodes (D-108 Clause 4): every transcoded output grouped by
    // (from, to) encoding pair.
    for (std::uint32_t o = 0; o < plan.parts->outputs().size(); ++o) {
      const auto& output = plan.parts->outputs()[o];
      if (!output.transcode_from) continue;
      const format::Encoding from = *output.transcode_from;
      const format::Encoding to = output.format.encoding;
      auto found = std::ranges::find_if(layout.transcodes, [&](const artifact::Transcode& tc) {
        return tc.from == from && tc.to == to;
      });
      if (found == layout.transcodes.end()) {
        layout.transcodes.push_back({.from = from, .to = to, .tensors = {}});
        found = std::prev(layout.transcodes.end());
      }
      for (const auto& part : output.parts.parts()) {
        const auto at = binding.find({o, part.role});
        if (at == binding.end()) return Bad("publication transcode part coverage", Rule::kConfig);
        found->tensors.push_back(tensors[at->second].name);
      }
    }
    for (auto& transcode : layout.transcodes) std::ranges::sort(transcode.tensors);
    std::size_t required = 0;
    for (const auto& output : plan.parts->outputs()) required += output.parts.size();
    if (binding.size() != required)
      return Bad("part publication omits an output part", Rule::kConfig);
  }
  if (!plan.parts) {
    // A route-copy publication's folds (a configured spatial component's):
    // each fold's outputs are canonical tensor indices.
    std::set<std::string_view> fold_names;
    for (const auto& receipt : plan.planned_folds) {
      if (!spec::FindFold(receipt.fold) || !fold_names.insert(receipt.fold).second ||
          receipt.outputs.empty())
        return Bad("publication fold name or duplicate", Rule::kConfig);
      for (const auto& stage : plan.spec().stages)
        if (!std::ranges::contains(stage.folds, receipt.fold))
          return Bad("publication fold absent from stage", Rule::kConfig);
      artifact::AppliedFold fold{.name = receipt.fold, .tensors = {}};
      std::set<std::uint32_t> folded_outputs;
      for (const auto output : receipt.outputs) {
        if (output >= tensors.size() || !folded_outputs.insert(output).second ||
            tensors[output].part != format::PartRole::kData)
          return Bad("publication fold output index or duplicate", Rule::kConfig);
        fold.tensors.push_back(tensors[output].name);
      }
      std::ranges::sort(fold.tensors);
      layout.folds.push_back(std::move(fold));
    }
  }
  layout.workspace.resize(static_cast<std::size_t>(PublicationWorkspaceBytes(plan)));
  layout.copies.reserve(plan.members());
  std::vector<std::uint64_t> expected_part_bytes(tensors.size(), 0);
  if (plan.parts) {
    for (std::size_t i = 0; i < bound; ++i) {
      const auto& b = plan.bindings[i];
      if (b.output >= plan.parts->outputs().size()) continue;
      const auto& output = plan.parts->outputs()[b.output];
      if (!output.slice_formats.empty()) {
        std::uint64_t sum = 0;
        for (const auto& sf : output.slice_formats) {
          const auto sp = format::PartsOf(sf);
          const auto pe = sp ? sp->Find(tensors[i].part) : std::nullopt;
          if (!pe) return Bad("heterogeneous expert slice lacks its part", Rule::kConfig);
          sum += pe->bytes;
        }
        expected_part_bytes[i] = sum;
      }
    }
  }
  const auto add = [&](std::uint32_t si, std::uint32_t ti, Extent extent, std::uint64_t destination,
                       const PartRoutePlan& route) -> std::expected<void, Error> {
    // A kv_b split's pair (route.kvb_split) both read their one source: the
    // first marks it used, the second only itself (bit 2 K, bit 4 V).
    if (si >= source.tensors.size() || ti >= tensors.size())
      return Bad("part publication source identity or duplicate", Rule::kConfig);
    const auto& kvb = route.kvb_split();
    std::uint8_t pair = 0U;
    if (kvb) pair = kvb->values ? 4U : 2U;
    const bool used_conflict = kvb ? ((used[si] & (pair | 1U)) != 0) : (used[si] != 0);
    if (used_conflict || source.tensors[si].extent != extent || !valid_extent(extent) ||
        route.input_bytes() != extent.bytes ||
        (plan.parts && plan.parts->dispositions()[si].kind != SourceDispositionKind::kRouted))
      return Bad("part publication source identity or duplicate", Rule::kConfig);
    std::uint64_t part_bytes = expected_part_bytes[ti];
    if (part_bytes == 0) {
      const auto parts = format::PartsOf(tensors[ti].format);
      const auto part = parts ? parts->Find(tensors[ti].part) : std::nullopt;
      if (!part) return Bad("part publication route destination bounds", Rule::kConfig);
      part_bytes = part->bytes;
    }
    used[si] |= pair != 0 ? pair : 1U;
    if (ti < layout.external_resources.size() && layout.external_resources[ti].has_value()) {
      if (!layout.external_by_source.contains(si))
        return Bad("external resource must be sourced from an external_row_table tensor",
                   Rule::kConfig);
      return {};
    }
    if (destination > part_bytes || route.span() > part_bytes - destination)
      return Bad("part publication route destination bounds", Rule::kConfig);
    auto cursor = route.Start(layout.workspace);
    if (!cursor) return std::unexpected(cursor.error());
    layout.copies.push_back({extent.file, ti, si, extent.offset, destination, extent.bytes,
                             route.output_bytes(), route.span(), std::move(*cursor)});
    return {};
  };
  const auto routes = plan.copy ? plan.copy->routes() : plan.copy_routes;
  if (!routes.empty()) {
    if (routes.size() != tensors.size()) return Bad("copy publication route count", Rule::kConfig);
    for (std::size_t i = 0; i < tensors.size(); ++i) {
      const auto& route = routes[i];
      if (!route.stacked.empty()) {
        if (route.fold) return Bad("copy publication stacked route cannot fold", Rule::kConfig);
        std::uint64_t destination = 0;
        for (const auto& [si, ext] : route.stacked) {
          auto checked = PartRoutePlan::Copy(ext.bytes);
          if (!checked) return std::unexpected(checked.error());
          if (auto ok = add(si, static_cast<std::uint32_t>(i), ext, destination, *checked); !ok)
            return ok;
          destination += ext.bytes;
        }
        continue;
      }
      std::expected<PartRoutePlan, Error> checked = std::unexpected(Error{});
      if (route.fold) {
        // A widening route: the canonical tensor is the F32 of the source's
        // elements (a single dense data part), no other fold or relayout.
        const auto& out = tensors[i];
        const std::uint64_t elem = route.source_encoding == format::Encoding::kF32 ? 4 : 2;
        if (out.format.encoding != format::Encoding::kF32 || out.part != format::PartRole::kData ||
            out.experts || route.extent.bytes % elem != 0 ||
            route.source_tensor >= source.tensors.size() ||
            source.tensors[route.source_tensor].format.encoding != route.source_encoding ||
            !SameElements(source.tensors[route.source_tensor].format.shape, out.format.shape))
          return Bad("copy publication fold route is not a dense F32 tensor", Rule::kConfig);
        checked =
            PartRoutePlan::Fold(*route.fold, route.extent.bytes / elem, route.source_encoding);
      } else {
        checked = PartRoutePlan::Copy(route.extent.bytes);
      }
      if (!checked) return std::unexpected(checked.error());
      if (auto ok =
              add(route.source_tensor, static_cast<std::uint32_t>(i), route.extent, 0, *checked);
          !ok)
        return ok;
    }
  } else {
    for (const auto& member : plan.parts->members()) {
      const auto at = binding.find({member.output, member.part});
      if (at == binding.end()) return Bad("part publication member lacks binding", Rule::kConfig);
      if (auto ok = add(member.source, at->second, member.extent, member.destination, member.route);
          !ok)
        return ok;
    }
    layout.semantic.reserve(plan.semantic.size());
    for (const auto& receipt : plan.semantic) {
      if (receipt.source >= source.tensors.size() || used[receipt.source]++ != 0 ||
          source.tensors[receipt.source].extent != receipt.extent ||
          !valid_extent(receipt.extent) ||
          plan.parts->dispositions()[receipt.source].kind != SourceDispositionKind::kSemantic)
        return Bad("semantic publication source receipt", Rule::kConfig);
      layout.semantic.push_back({.receipt = &receipt});
    }
    for (std::size_t i = 0; i < used.size(); ++i) {
      const auto kind = plan.parts->dispositions()[i].kind;
      // 1, or 6: both halves of a kv_b split (their source's one use).
      if (used[i] != (kind == SourceDispositionKind::kAuxiliary ? 0 : 1) && used[i] != 6)
        return std::unexpected(Error{.rule = Rule::kConfig,
                                     .reason = "part publication source disposition coverage",
                                     .kind = ItemKind::kTensor,
                                     .item = i});
    }
  }
  // Independent complete destination coverage. Whole route executions retain
  // their own permutation/scalar state through every expert destination slice.
  std::vector<std::size_t> order(layout.copies.size());
  std::ranges::iota(order, std::size_t{0});
  std::ranges::sort(order, [&](auto a, auto b) {
    const auto& x = layout.copies[a];
    const auto& y = layout.copies[b];
    return std::tie(x.tensor, x.destination) < std::tie(y.tensor, y.destination);
  });
  std::size_t next = 0;
  for (std::size_t ti = 0; ti < bound; ++ti) {
    if (ti < layout.external_resources.size() && layout.external_resources[ti].has_value()) {
      continue;
    }
    const auto parts = format::PartsOf(tensors[ti].format);
    const auto part = parts ? parts->Find(tensors[ti].part) : std::nullopt;
    if (!part) return Bad("part publication output format", Rule::kConfig);
    const std::uint64_t expected_bytes =
        expected_part_bytes[ti] > 0 ? expected_part_bytes[ti] : part->bytes;
    std::uint64_t at = 0;
    while (next < order.size() && layout.copies[order[next]].tensor == ti) {
      // Copies at one destination are lanes of one span (an interleaved
      // table's codes and scales), their writes covering it exactly.
      const auto& c = layout.copies[order[next++]];
      if (c.destination != at || c.span > expected_bytes - at)
        return Bad("part publication output gap or overlap", Rule::kConfig);
      std::uint64_t written = c.output_bytes;
      while (next < order.size() && layout.copies[order[next]].tensor == ti &&
             layout.copies[order[next]].destination == at) {
        const auto& lane = layout.copies[order[next++]];
        if (lane.span != c.span || lane.output_bytes > c.span - written)
          return Bad("part publication lanes disagree on their span", Rule::kConfig);
        written += lane.output_bytes;
      }
      if (written != c.span) return Bad("part publication output gap or overlap", Rule::kConfig);
      at += c.span;
    }
    if (at != expected_bytes) return Bad("part publication incomplete output", Rule::kConfig);
  }
  if (next != order.size()) return Bad("part publication extra output", Rule::kConfig);
  // Cursors that read one source run together (a fused projection's gate and
  // up halves) hold their own buffers at once: count them against a bound.
  {
    constexpr std::uint64_t kMaxHeldBytes = std::uint64_t{512} << 20;
    std::map<std::pair<std::uint32_t, std::uint64_t>, std::uint64_t> held;
    for (const auto& c : layout.copies) {
      if (!c.route) continue;
      auto& sum = held[{c.file, c.source}];
      sum += c.route->held_bytes();
      if (sum > kMaxHeldBytes)
        return Bad("cursor buffers of one source run exceed the importer's bound", Rule::kBounds);
    }
  }
  std::ranges::sort(layout.copies, {}, [](const Copy& c) { return std::tie(c.file, c.source); });
  const auto artifact_index = IsSecondStageArtifact(plan.spec()) ? 1U : 0U;
  std::set<std::string_view> source_names;
  for (const auto& receipt : plan.source_folds) {
    if (receipt.container != plan.source().container || !source_names.insert(receipt.fold).second)
      return Bad("source fold declaration is not the selected dialect", Rule::kConfig);
    auto names = components::FoldTensors(plan.spec(), artifact_index, receipt.fold);
    if (!names || names->empty())
      return Bad("source fold has no component tensor closure", Rule::kConfig);
    layout.source_folds.push_back({.name = receipt.fold, .tensors = std::move(*names)});
  }
  spec::Source checked{.tensors = plan.canonical().tensors, .folds = plan.canonical().folds};
  for (const auto& receipt : layout.folds)
    checked.preprocessing.push_back({.name = receipt.name, .tensors = receipt.tensors});
  for (const auto& receipt : layout.source_folds)
    checked.preprocessing.push_back(
        {.name = receipt.name, .tensors = receipt.tensors, .source = true});
  if (auto valid = components::ValidateFoldReceipts(plan.spec(), artifact_index, checked); !valid)
    return Bad("publication preprocessing does not cover its component tensor roles",
               Rule::kConfig);
  std::ranges::sort(layout.semantic, {}, [](const SemanticCheck& c) {
    return std::tie(c.receipt->extent.file, c.receipt->extent.offset);
  });
  return {};
}
// Shared input orders (docs/artifact-format.md): act-order weights of one
// group whose input orders (format::PartRole::kInputOrder) are equal entry
// for entry, at one format, store the order once. The tensor first by name
// keeps it; each other is a tied alias of that resource (a
// dedupe-identical record), so every weight binding it reads one extent,
// which the selected GLU product sees as one address (kernels/decode/
// products.cc RunVectorGlu gathers its input once). Equality is the two
// routes' whole outputs compared, never names, shapes or architectures.
// An alias's route still runs, re-checking its own g_idx against the
// order, and writes the same bytes over the shared range. Outputs that a
// fold or relayout record names, expert arrays and row tables never share.
void SharedInputOrders(const PublicationView& plan,
                       const std::map<GroupKey, std::vector<std::uint32_t>>& batches, Layout& out) {
  const auto& tensors = plan.canonical().tensors;
  out.aliases.assign(tensors.size(), {});
  out.alias_sha256.assign(tensors.size(), {});
  if (plan.parts == nullptr) return;
  const std::size_t bound = tensors.size() - std::min(tensors.size(), plan.generated.size());
  if (plan.bindings.size() != bound) return;  // Transfers refuses it
  std::map<std::pair<std::uint32_t, format::PartRole>, std::uint32_t> tensor_of;
  for (std::uint32_t i = 0; i < bound; ++i)
    tensor_of.emplace(std::pair(plan.bindings[i].output, plan.bindings[i].part), i);
  std::set<std::uint32_t> folded;
  for (const auto& receipt : plan.planned_folds)
    folded.insert(receipt.outputs.begin(), receipt.outputs.end());
  std::vector<const std::vector<std::uint32_t>*> order(tensors.size(), nullptr);
  std::vector<std::uint32_t> routes(tensors.size(), 0);
  for (const auto& member : plan.parts->members()) {
    const auto at = tensor_of.find({member.output, member.part});
    if (at == tensor_of.end()) continue;
    const auto ti = at->second;
    ++routes[ti];
    const auto* entries = member.route.input_order();
    const auto& t = tensors[ti];
    const auto parts = format::PartsOf(t.format);
    const auto part = parts ? parts->Find(t.part) : std::nullopt;
    if (entries == nullptr || t.part != format::PartRole::kInputOrder || t.experts ||
        member.destination != 0 || !part ||
        member.route.output_bytes() != entries->size() * sizeof(std::uint32_t) ||
        part->bytes != member.route.output_bytes() || folded.contains(member.output) ||
        member.output >= plan.parts->outputs().size() ||
        plan.parts->outputs()[member.output].relayout_from)
      continue;
    order[ti] = entries;
  }
  for (const auto& [key, indices] : batches) {
    if (key.order == 0) continue;  // a table's parts are row-paged groups of their own
    std::vector<std::uint32_t> named = indices;
    std::ranges::sort(named, [&](auto a, auto b) { return tensors[a].name < tensors[b].name; });
    std::vector<std::uint32_t> kept;
    for (const auto i : named) {
      if (order[i] == nullptr || routes[i] != 1) continue;
      const auto same = std::ranges::find_if(kept, [&](auto c) {
        return tensors[c].format == tensors[i].format && *order[c] == *order[i] &&
               out.aliases[c].size() < artifact::kMaxAliases;
      });
      if (same == kept.end()) {
        kept.push_back(i);
        continue;
      }
      if (out.aliases[*same].empty()) {
        std::vector<std::byte> bytes(order[*same]->size() * sizeof(std::uint32_t));
        for (std::size_t e = 0; e < order[*same]->size(); ++e)
          for (std::size_t b = 0; b < 4; ++b)
            bytes[(4 * e) + b] = static_cast<std::byte>((*order[*same])[e] >> (8U * b));
        out.alias_sha256[*same] = base::Sha256().Update(bytes).Finish();
      }
      out.aliases[*same].push_back(i);  // in name order
    }
  }
}
std::expected<Layout, Error> Place(
    const PublicationView& plan, std::uint64_t funding,
    const std::map<std::uint32_t, components::RoleSplit>& cuts = {}) {
  const auto& tensors = plan.canonical().tensors;
  if (tensors.empty() || tensors.size() > artifact::kMaxEntries ||
      plan.source().tensors.size() > kMaxTensors || plan.source().files.empty() ||
      plan.source().files.size() > kMaxSourceFiles || plan.members() > kMaxTensors ||
      plan.semantic.size() > plan.source().tensors.size() ||
      plan.planned_folds.size() > spec::Folds().size() ||
      plan.source_folds.size() > spec::Folds().size() ||
      plan.canonical().folds.size() > spec::Folds().size())
    return Bad("invalid normalized output count", Rule::kBounds);
  for (const auto& fold : plan.canonical().folds)
    if (!spec::FindFold(fold)) return Bad("unknown canonical fold", Rule::kConfig);
  std::uint64_t fold_outputs = 0;
  for (const auto& fold : plan.planned_folds) {
    if (fold.outputs.size() > artifact::kMaxEntries - fold_outputs)
      return Bad("publication fold metadata exceeds cap", Rule::kBounds);
    fold_outputs += fold.outputs.size();
  }
  std::uint64_t expanded = 0;
  std::uint64_t output_bytes = 0;
  std::uint64_t tensor_name_bytes = 0;
  for (const auto& t : tensors) {
    if (t.name.size() > spec::kMaxText)
      return Bad("tensor name exceeds spec text cap", Rule::kBounds);
    tensor_name_bytes += t.name.size() + 1;
    const auto count = t.experts ? t.format.shape.ne[2] : 1;
    if (count > artifact::kMaxExpandedEntries - expanded)
      return Bad("expert expansion exceeds the artifact entry cap", Rule::kBounds);
    expanded += count;
    const auto parts = format::PartsOf(t.format);
    const auto part = parts ? parts->Find(t.part) : std::nullopt;
    if (!part || part->bytes > kMaxOutput - output_bytes)
      return Bad("normalized output byte bound", Rule::kBounds);
    output_bytes += part->bytes;
  }
  // Explicit conservative storage ceiling includes JSON serialization, layout,
  // maps, parsed-prefix buffers, stream buffers and the artifact reader.
  const std::uint64_t payload = std::max(plan.payload, output_bytes);
  if (payload > kMaxOutput) return Bad("source payload exceeds output cap", Rule::kBounds);
  const std::uint64_t chunk_bound = (payload / artifact::kChunkBytes) + (expanded * 2);
  // This conservative workspace bound counts padding per part. Apply the
  // index limit below to the actual chunks of the assembled groups.
  const std::uint64_t workspace = PublicationWorkspaceBytes(plan);
  if (workspace > kMaxOutput) return Bad("publication route workspace bound", Rule::kBounds);
  const std::uint64_t bound =
      (std::uint64_t{256} << 20U) + (expanded * 8192) + (chunk_bound * 512) +
      (plan.source().files.size() * 1024) + (plan.members() * 512) +
      (plan.source().tensors.size() * 32) + (plan.semantic.size() * 256) + (fold_outputs * 8192) +
      workspace +
      ((plan.source_folds.size() + plan.planned_folds.size()) *
       ((tensors.size() * ((4 * sizeof(spec::FoldReceipt)) + (8 * sizeof(std::string)) + 256)) +
        (tensor_name_bytes * 8))) +
      (tensors.size() * sizeof(spec::SourceTensor)) + tensor_name_bytes;
  if (funding < bound) return Bad("artifact metadata has not been funded", Rule::kBounds);
  const bool is_drafter = IsSecondStageArtifact(plan.spec());
  if (!plan.rank_source && !ValidatePublicationSpec(plan.spec(), tensors))
    return Bad("publication spec does not bind canonical tensors", Rule::kConfig);
  std::map<std::string, GroupKey, std::less<>> owners;
  // Each stage layer's bound tensors, sorted (filled for the stage bound).
  std::vector<std::vector<std::string_view>> layer_tensors;
  // The stage binding now, and the stage that first bound each tensor (the
  // visit rule compares layers of one stage only).
  std::size_t binding_stage = 0;
  std::map<std::string_view, std::size_t> first_stage;
  // Two stage layers that are visits of one stored layer (D-141): one's
  // tensors include the other's (a later pass adds its own gates).
  const auto visits_of_one = [&](std::uint32_t a, std::uint32_t b) {
    if (a >= layer_tensors.size() || b >= layer_tensors.size()) return false;
    const auto& x = layer_tensors[a];
    const auto& y = layer_tensors[b];
    return !x.empty() && !y.empty() && (std::ranges::includes(x, y) || std::ranges::includes(y, x));
  };
  const auto bind = [&](const spec::ComponentRef& component, GroupKey key) {
    for (const auto& w : component.weights) {
      if (is_drafter && !w.stage.empty()) continue;
      auto [it, inserted] = owners.try_emplace(w.tensor, key);
      if (inserted) first_stage.try_emplace(it->first, binding_stage);
      if (!inserted && it->second != key) {
        // A looped layer's tensors stay in its first visit's layer group.
        const auto first = first_stage.find(it->first);
        if (key.order == 2 && it->second.order == 2 && first != first_stage.end() &&
            first->second == binding_stage && visits_of_one(key.layer, it->second.layer)) {
          it->second.layer = std::min(it->second.layer, key.layer);
          continue;
        }
        // A tied embedding remains a row table; other shared weights are global.
        if (key.order == 0 || it->second.order == 0)
          it->second = {0, 0};
        else
          it->second = {1, 0};
      }
    }
  };
  const std::span<const spec::Stage> stages_to_bind =
      is_drafter ? std::span<const spec::Stage>(&plan.spec().stages[1], 1)
                 : std::span<const spec::Stage>(plan.spec().stages);
  if (!plan.groups.empty()) {
    if (plan.groups.size() != tensors.size())
      return Bad("component groups do not name every tensor", Rule::kConfig);
    for (std::size_t i = 0; i < tensors.size(); ++i) {
      const auto& g = plan.groups[i];
      owners.try_emplace(tensors[i].name,
                         GroupKey{static_cast<std::uint32_t>(g.kind),
                                  g.kind == ComponentGroup::Kind::kLayer ? g.layer : 0U});
    }
  }
  for (const auto& stage : stages_to_bind) {
    if (!plan.groups.empty()) break;
    binding_stage = static_cast<std::size_t>(&stage - stages_to_bind.data());
    layer_tensors.assign(stage.layers.size(), {});
    for (std::size_t i = 0; i < stage.layers.size(); ++i) {
      for (const auto& c : stage.layers[i].components)
        for (const auto& w : c.weights)
          if (!is_drafter || w.stage.empty()) layer_tensors[i].push_back(w.tensor);
      std::ranges::sort(layer_tensors[i]);
      const auto [first, last] = std::ranges::unique(layer_tensors[i]);
      layer_tensors[i].erase(first, last);
    }
    if (const auto& emb = stage.embedding) {
      const auto* def = components::Find(emb->kind, emb->version);
      const bool rows =
          def && std::ranges::any_of(def->roles, &components::WeightRole::rows_on_demand);
      if (!rows) {
        bind(*emb, {0U, 0U});
      } else {
        spec::ComponentRef table = *emb;
        spec::ComponentRef others = *emb;
        const auto paged = [&](const spec::WeightBinding& w) {
          return std::ranges::any_of(def->roles, [&](const components::WeightRole& r) {
            return r.rows_on_demand && r.name == w.role;
          });
        };
        std::erase_if(table.weights, [&](const auto& w) { return !paged(w); });
        std::erase_if(others.weights, paged);
        bind(table, {0U, 0U});
        bind(others, {1U, 0U});
      }
    }
    if (const auto& mix = stage.stream.mixing) bind(*mix, {1, 0});
    for (std::size_t i = 0; i < stage.side.size(); ++i) {
      const auto& side = stage.side[i];
      // On-demand side rows must not share an unbacked group with the ordinary
      // token embedding (or another table). Keep each side's ownership intact.
      // A table read by rows is its group's only resource (the runtime
      // pages that group by rows); the source's other weights (per-layer
      // inputs' projection and norm) are global.
      const auto* def = components::Find(side.source.kind, side.source.version);
      const bool rows =
          def && std::ranges::any_of(def->roles, &components::WeightRole::rows_on_demand);
      if (!rows) {
        bind(side.source, {1U, 0U});
        continue;
      }
      spec::ComponentRef table = side.source;
      spec::ComponentRef others = side.source;
      const auto paged = [&](const spec::WeightBinding& w) {
        return std::ranges::any_of(def->roles, [&](const components::WeightRole& r) {
          return r.rows_on_demand && r.name == w.role;
        });
      };
      std::erase_if(table.weights, [&](const auto& w) { return !paged(w); });
      std::erase_if(others.weights, paged);
      bind(table, {0U, static_cast<std::uint32_t>(i + 1)});
      bind(others, {1U, 0U});
    }
    for (std::size_t i = 0; i < stage.layers.size(); ++i)
      for (const auto& c : stage.layers[i].components) bind(c, {2, static_cast<std::uint32_t>(i)});
    if (const auto& norm = stage.heads.final_norm) bind(*norm, {3, 0});
    if (const auto& out = stage.heads.output) bind(*out, {3, 0});
    for (const auto& c : stage.heads.mtp) bind(c, {3, 0});
  }
  const spec::Mapping* mapping_ptr =
      !plan.mapping_architecture.empty()
          ? spec::FindMapping(plan.mapping_architecture, plan.source().container,
                              plan.mapping_version ? plan.mapping_version : 1)
          : nullptr;
  if (!mapping_ptr && !plan.mapping_architecture.empty())
    mapping_ptr = spec::FindMapping(plan.mapping_architecture);
  if (!mapping_ptr)
    mapping_ptr = spec::FindMapping(plan.source().architecture, plan.source().container);
  if (!mapping_ptr) mapping_ptr = spec::FindMapping(plan.source().architecture);
  if (mapping_ptr) {
    const auto& mapping = *mapping_ptr;
    auto wire_tensors = mapping.tensors;
    if (!mapping.dialects.empty()) {
      const auto* dialect =
          spec::FindSourceDialect(mapping, plan.source().architecture, plan.source().container);
      if (!dialect) return Bad("publication has no selected source dialect", Rule::kConfig);
      if (!dialect->tensors.empty()) wire_tensors = dialect->tensors;
    }
    for (const auto& r : wire_tensors) {
      if (!r.unbound) continue;
      GroupKey key{3, 0};
      for (const auto& slot : mapping.slots) {
        if (slot.slot == r.slot) {
          switch (slot.site) {
            case spec::Site::kEmbedding:
              key = {0, 0};
              break;
            case spec::Site::kMixing:
            case spec::Site::kSide:
              key = {1, 0};
              break;
            case spec::Site::kFinalNorm:
            case spec::Site::kOutput:
              key = {3, 0};
              break;
            case spec::Site::kLayer:
              key = {2, 0};
              break;
          }
          break;
        }
      }
      if (r.pattern.contains("{layer}")) {
        const std::size_t layers =
            stages_to_bind.empty() ? 0 : stages_to_bind.front().layers.size();
        for (std::uint32_t l = 0; l < layers; ++l) {
          std::string name = std::string(r.pattern);
          const auto pos = name.find("{layer}");
          if (pos != std::string::npos) name.replace(pos, 7, std::to_string(l));
          owners.try_emplace(std::move(name), GroupKey{key.order == 2 ? 2U : key.order,
                                                       key.order == 2 ? l : key.layer});
        }
      } else {
        owners.try_emplace(std::string(r.pattern), key);
      }
    }
  }
  std::vector<artifact::ExternalTableRef> ext_tables;
  std::map<std::uint32_t, Layout::ExternalBinding> ext_by_source;
  {
    struct PairedExt {
      std::uint32_t data_idx = UINT32_MAX;
      std::uint32_t scale_idx = UINT32_MAX;
      const Tensor* data = nullptr;
      const Tensor* scale = nullptr;
    };
    std::map<std::string, PairedExt, std::less<>> paired;
    for (std::uint32_t si = 0; si < plan.source().tensors.size(); ++si) {
      const auto& t = plan.source().tensors[si];
      if (!t.external_row_table) continue;
      if (t.name.ends_with(".weight")) {
        auto& p = paired[t.name.substr(0, t.name.size() - 7)];
        p.data_idx = si;
        p.data = &t;
      } else if (t.name.ends_with(".scale")) {
        auto& p = paired[t.name.substr(0, t.name.size() - 6)];
        p.scale_idx = si;
        p.scale = &t;
      } else {
        return Bad("external_row_table tensor must end in .weight or .scale", Rule::kConfig);
      }
    }
    for (const auto& [stem, pair] : paired) {
      if (pair.data == nullptr || pair.scale == nullptr)
        return Bad("external_row_table requires paired .weight and .scale tensors", Rule::kConfig);
      if (pair.data->extent.file != pair.scale->extent.file ||
          pair.data->extent.file >= plan.source().files.size())
        return Bad("external_row_table pair must live in one valid external file", Rule::kConfig);
      const auto& ext_file = plan.source().files[pair.data->extent.file];
      if (!ext_file.external || !ext_file.expected_sha256)
        return Bad("external_row_table file lacks external SHA-256 identity", Rule::kConfig);
      const bool raw_mxfp8_pair = pair.data->format.encoding == format::Encoding::kMxfp8 &&
                                  pair.data->format.layout == format::Layout::kSplit &&
                                  pair.scale->format.encoding == format::Encoding::kMxfp8 &&
                                  pair.scale->format.layout == format::Layout::kSplit;
      std::uint64_t rows = pair.data->format.shape.ne[1];
      std::uint64_t data_row_bytes = pair.data->format.shape.ne[0];
      std::uint64_t scale_row_bytes = pair.scale->format.shape.ne[0];
      format::Encoding data_encoding = pair.data->format.encoding;
      format::Encoding scale_encoding = pair.scale->format.encoding;
      if (raw_mxfp8_pair) {
        if (pair.data->dtype != "F8_E4M3" || pair.scale->dtype != "F8_E8M0" ||
            pair.data->dims.size() != 2 || pair.scale->dims.size() != 2 ||
            pair.data->dims[0] != pair.scale->dims[0]) {
          return Bad("external_row_table MXFP8 pair has invalid raw dtype or dims", Rule::kConfig);
        }
        rows = pair.data->dims[0];
        data_row_bytes = pair.data->dims[1];
        scale_row_bytes = pair.scale->dims[1];
        data_encoding = format::Encoding::kF8E4M3;
        scale_encoding = format::Encoding::kE8M0;
      } else if (pair.scale->format.shape.ne[1] != rows) {
        return Bad("external_row_table pair has mismatched shape geometry", Rule::kConfig);
      }
      if (scale_row_bytes == 0 || data_row_bytes % scale_row_bytes != 0)
        return Bad("external_row_table pair has mismatched shape geometry", Rule::kConfig);
      const std::uint64_t block_size = data_row_bytes / scale_row_bytes;
      if (block_size > UINT32_MAX)
        return Bad("external_row_table block_size exceeds u32", Rule::kBounds);
      artifact::ExternalTableRef ref{
          .name = stem,
          .shard_filename = ext_file.name,
          .file_bytes = artifact::Bytes(ext_file.bytes),
          .file_sha256 = *ext_file.expected_sha256,
          .rows = rows,
          .row_data_offset = pair.data->extent.offset,
          .row_data_bytes = pair.data->extent.bytes,
          .data_encoding = data_encoding,
          .data_row_bytes = data_row_bytes,
          .scale_offset = pair.scale->extent.offset,
          .scale_bytes = pair.scale->extent.bytes,
          .scale_encoding = scale_encoding,
          .scale_row_bytes = scale_row_bytes,
          .block_size = static_cast<std::uint32_t>(block_size),
      };
      if (auto ok = artifact::ValidateExternalTableRef(ref); !ok)
        return Bad("external_row_table failed validation", Rule::kConfig);
      const auto table_index = static_cast<std::uint32_t>(ext_tables.size());
      ext_tables.push_back(std::move(ref));
      ext_by_source.emplace(
          pair.data_idx, Layout::ExternalBinding{table_index, artifact::ExternalTablePart::kData});
      ext_by_source.emplace(pair.scale_idx, Layout::ExternalBinding{
                                                table_index, artifact::ExternalTablePart::kScales});
    }
  }
  Layout out{.metadata_bytes = bound,
             .external_tables = std::move(ext_tables),
             .external_by_source = std::move(ext_by_source)};
  out.external_resources.resize(tensors.size());
  if (!out.external_by_source.empty()) {
    const auto routes = plan.copy ? plan.copy->routes() : plan.copy_routes;
    if (!routes.empty()) {
      for (std::size_t ti = 0; ti < tensors.size() && ti < routes.size(); ++ti) {
        if (!routes[ti].stacked.empty() || routes[ti].fold) continue;
        if (const auto it = out.external_by_source.find(routes[ti].source_tensor);
            it != out.external_by_source.end()) {
          out.external_resources[ti] = it->second;
        }
      }
    } else if (plan.parts != nullptr) {
      const std::size_t n_bound = tensors.size() - std::min(tensors.size(), plan.generated.size());
      std::map<std::pair<std::uint32_t, format::PartRole>, std::uint32_t> ti_of;
      for (std::uint32_t ti = 0; ti < n_bound && ti < plan.bindings.size(); ++ti) {
        ti_of.emplace(std::pair(plan.bindings[ti].output, plan.bindings[ti].part), ti);
      }
      for (const auto& member : plan.parts->members()) {
        const auto ext_it = out.external_by_source.find(member.source);
        if (ext_it == out.external_by_source.end()) continue;
        const auto ti_it = ti_of.find({member.output, member.part});
        if (ti_it != ti_of.end()) out.external_resources[ti_it->second] = ext_it->second;
      }
    }
  }
  std::map<GroupKey, std::vector<std::uint32_t>> batches;
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    if (!SafeName(tensors[i].name))
      return Bad("a tensor name is outside the artifact vocabulary", Rule::kUnsupported);
    if (out.external_resources[i].has_value()) {
      if (!RowTable(tensors[i].format, tensors[i].part))
        return Bad("external resource must be a row-addressable table", Rule::kConfig);
      continue;
    }
    const auto found = owners.find(tensors[i].name);
    if (found == owners.end()) return Bad("a normalized tensor is unbound", Rule::kConfig);
    batches[found->second].push_back(static_cast<std::uint32_t>(i));
  }
  SharedInputOrders(plan, batches, out);
  std::vector<bool> aliased(tensors.size(), false);
  for (const auto& list : out.aliases)
    for (const auto a : list) aliased[a] = true;
  std::uint64_t total = 0;
  std::uint64_t next_chunk = 0;
  for (auto& [key, indices] : batches) {
    std::ranges::sort(indices, [&](auto a, auto b) { return tensors[a].name < tensors[b].name; });
    std::vector<std::uint32_t> dense;
    std::vector<std::uint32_t> experts;
    for (auto i : indices) (tensors[i].experts ? experts : dense).push_back(i);
    // In an expert group a stacked table (a MoE's gate and up) precedes its
    // other tables, each table's parts in name order: the slot the block-
    // scaled grouped GEMM reads at fixed offsets (kernels/ggml/moe_layout.h
    // ExpertLayout; the runtime's admission checks them).
    std::ranges::stable_sort(experts, [&](auto a, auto b) {
      return tensors[a].format.stacked > tensors[b].format.stacked;
    });
    std::uint32_t layer_experts = 0;
    if (!experts.empty()) {
      if (key.order != 2) return Bad("an expert array has no unique layer", Rule::kUnsupported);
      const auto count = tensors[experts.front()].format.shape.ne[2];
      if (count == 0 || count > artifact::kMaxExperts)
        return Bad("expert counts disagree", Rule::kConfig);
      layer_experts = static_cast<std::uint32_t>(count);
      out.experts = std::max(out.experts, layer_experts);
    }
    const auto add = [&](const std::vector<std::uint32_t>& members,
                         std::optional<std::uint32_t> expert) -> std::expected<void, Error> {
      if (members.empty()) return {};
      std::string group_kind = "head";
      if (expert)
        group_kind = "expert";
      else if (key.order == 0)
        group_kind = "table";
      else if (key.order == 1)
        group_kind = "global";
      else if (key.order == 2)
        group_kind = "layer";
      Group g{.kind = std::move(group_kind),
              .layer = key.order == 2 ? std::optional(key.layer) : std::nullopt,
              .expert = expert};
      for (auto i : members) {
        if (aliased[i]) continue;  // stored as its canonical tensor's resource
        const auto& t = tensors[i];
        auto format = t.format;
        if (expert) {
          if (format.shape.rank != 3 || format.shape.ne[2] != layer_experts)
            return Bad("an expert array has inconsistent geometry", Rule::kConfig);
          if (plan.parts && i < plan.bindings.size()) {
            const auto& out_info = plan.parts->outputs()[plan.bindings[i].output];
            if (!out_info.slice_formats.empty()) {
              if (*expert >= out_info.slice_formats.size())
                return Bad("heterogeneous expert slice index out of range", Rule::kConfig);
              format = out_info.slice_formats[*expert];
            } else {
              format.shape.rank = 2;
              format.shape.ne[2] = 1;
            }
          } else {
            format.shape.rank = 2;
            format.shape.ne[2] = 1;
          }
        }
        const auto parts = format::PartsOf(format);
        if (!parts) return Bad("an output format is invalid", Rule::kConfig);
        const auto part = parts->Find(t.part);
        if (!part) return Bad("an output format lacks its part", Rule::kConfig);
        if (g.used > kMaxOutput - 256 || part->readable > kMaxOutput - g.used - 256)
          return Bad("artifact output exceeds its byte cap", Rule::kBounds);
        const auto offset = Align(g.used, artifact::kMemberAlignment);
        g.members.push_back({i, expert, offset, part->bytes, part->readable, format});
        g.used = offset + part->readable;
      }
      g.stored = Align(g.used, artifact::kFileAlignment);
      if (g.stored > kMaxOutput - total)
        return Bad("artifact output exceeds its byte cap", Rule::kBounds);
      total += g.stored;
      const auto half = expert
                            ? std::optional<std::uint32_t>(*expert >= layer_experts / 2 ? 1U : 0U)
                            : std::nullopt;
      const auto band =
          cuts.contains(members.front()) ? std::optional<std::uint32_t>(0) : std::nullopt;
      if (out.shards.empty() || out.shards.back().cell.layer != g.layer ||
          out.shards.back().cell.band != band || out.shards.back().cell.expert_half != half ||
          (out.shards.back().bytes && out.shards.back().bytes + g.stored > kShardTarget)) {
        if (out.shards.size() >= 99999) return Bad("too many artifact shards", Rule::kBounds);
        out.shards.push_back({.path = std::format("data/{:05}.safetensors", out.shards.size())});
      }
      out.shards.back().cell = {.layer = g.layer,
                                .kind = expert ? "moe"
                                        : band ? "dense"
                                               : "shared",
                                .band = band,
                                .expert_half = half};
      g.shard = static_cast<std::uint32_t>(out.shards.size() - 1);
      g.offset = out.shards.back().bytes;
      out.shards.back().bytes += g.stored;
      g.first_chunk = next_chunk;
      next_chunk += (g.stored + artifact::kChunkBytes - 1) / artifact::kChunkBytes;
      if (next_chunk > artifact::kMaxIndexBytes / 128)
        return Bad("output chunk metadata exceeds index cap", Rule::kBounds);
      out.groups.push_back(std::move(g));
      return {};
    };
    // A row table of several parts (a split encoding's codes, scales and
    // tensor scale): each part its own group, since a row-paged part owns
    // its group alone (engine/model_runner.h RowTable). One-part tables and
    // every other kind keep one group.
    std::vector<std::uint32_t> cut;
    for (auto i : dense)
      if (cuts.contains(i)) cut.push_back(i);
    std::erase_if(dense, [&](auto i) { return cuts.contains(i); });
    if (key.order == 0 && dense.size() > 1 && std::ranges::any_of(dense, [&](auto i) {
          return tensors[i].part != format::PartRole::kData;
        })) {
      for (const auto i : dense)
        if (auto ok = add({i}, std::nullopt); !ok) return std::unexpected(ok.error());
    } else if (auto ok = add(dense, std::nullopt); !ok) {
      return std::unexpected(ok.error());
    }
    if (auto ok = add(cut, std::nullopt); !ok) return std::unexpected(ok.error());
    if (!experts.empty())
      for (std::uint32_t e = 0; e < layer_experts; ++e)
        if (auto ok = add(experts, e); !ok) return std::unexpected(ok.error());
  }
  if (out.groups.size() > artifact::kMaxEntries)
    return Bad("too many artifact groups", Rule::kBounds);
  // Shard headers have the exact byte order reconstructed by Artifact::Open.
  std::vector<std::uint64_t> pads(out.shards.size(), 0);
  for (auto& shard : out.shards)
    shard.header =
        std::string(8, '\0') + R"({"__metadata__":{"format":"llmp-shard","format_version":"1"})";
  const auto entry = [&](std::uint32_t s, std::string_view name, std::string_view dtype,
                         const std::vector<std::uint64_t>& shape, std::uint64_t begin,
                         std::uint64_t end) {
    std::vector<std::string> dims;
    dims.reserve(shape.size());
    for (auto n : shape) dims.push_back(N(n));
    out.shards[s].header += ',' + Q(name) + ":{\"dtype\":" + Q(dtype) + ",\"shape\":" + A(dims) +
                            ",\"data_offsets\":[" + N(begin) + ',' + N(end) + "]}";
  };
  std::vector<std::uint64_t> expert_cursor(tensors.size(), 0);
  for (const auto& g : out.groups) {
    auto at = g.offset;
    const auto pad = [&](std::uint64_t end) {
      if (at < end) entry(g.shard, "~pad." + N(pads[g.shard]++), "U8", {end - at}, at, end);
    };
    for (const auto& m : g.members) {
      const auto& t = tensors[m.tensor];
      const auto target = g.offset + m.offset;
      pad(target);
      const auto view = artifact::ContainerViewOf(m.format, t.part, m.bytes);
      entry(g.shard, t.name + (m.expert ? "#" + N(*m.expert) : ""), view.dtype, view.shape, target,
            target + m.bytes);
      at = target + m.bytes;
      const auto begin = m.expert ? expert_cursor[m.tensor] : 0;
      if (m.expert) expert_cursor[m.tensor] += m.bytes;
      out.destinations.push_back({m.tensor, g.shard, begin, begin + m.bytes, target});
      // A shared input order's aliases write the same bytes to the same range.
      for (const auto a : out.aliases[m.tensor])
        out.destinations.push_back({a, g.shard, 0, m.bytes, target});
    }
    pad(g.offset + g.stored);
  }
  for (auto& shard : out.shards) {
    shard.header += '}';
    if (shard.header.size() > artifact::kMaxShardHeader - 4096)
      return Bad("shard header exceeds cap", Rule::kBounds);
    shard.header.resize(Align(shard.header.size(), 4096), ' ');
    const auto size = shard.header.size() - 8;
    for (std::size_t i = 0; i < 8; ++i)
      shard.header[i] = static_cast<char>((size >> (8U * i)) & 255U);
  }
  std::ranges::sort(out.destinations, {},
                    [](const Destination& d) { return std::tie(d.tensor, d.begin); });
  out.first_destination.resize(tensors.size() + 1);
  std::size_t next = 0;
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    out.first_destination[i] = next;
    if (out.external_resources[i].has_value()) continue;
    std::uint64_t end = 0;
    while (next < out.destinations.size() && out.destinations[next].tensor == i) {
      const auto& d = out.destinations[next++];
      if (d.begin != end || d.end <= d.begin)
        return Bad("publication destination overlap or gap", Rule::kConfig);
      end = d.end;
    }
    std::uint64_t expected_bytes = 0;
    if (plan.parts && i < plan.bindings.size() &&
        !plan.parts->outputs()[plan.bindings[i].output].slice_formats.empty()) {
      for (const auto& sf : plan.parts->outputs()[plan.bindings[i].output].slice_formats) {
        const auto sp = format::PartsOf(sf);
        const auto pe = sp ? sp->Find(tensors[i].part) : std::nullopt;
        if (!pe) return Bad("heterogeneous expert slice lacks its part", Rule::kConfig);
        expected_bytes += pe->bytes;
      }
    } else {
      const auto parts = format::PartsOf(tensors[i].format);
      const auto part = parts ? parts->Find(tensors[i].part) : std::nullopt;
      if (!part)
        return Bad("publication expert slices do not cover the logical part", Rule::kConfig);
      expected_bytes = part->bytes;
    }
    if (end != expected_bytes)
      return Bad("publication expert slices do not cover the logical part", Rule::kConfig);
  }
  out.first_destination.back() = next;
  if (next != out.destinations.size()) return Bad("publication extra destination", Rule::kConfig);
  if (!plan.rank_source)
    if (auto ok = Transfers(plan, out); !ok) return std::unexpected(ok.error());
  out.cuts = cuts;
  const auto count = out.groups.size();
  for (std::size_t i = 0; i < count; ++i) {
    auto group = out.groups[i];
    if (!out.shards[group.shard].cell.band) continue;
    auto [it, added] =
        out.mirrors.emplace(group.shard, static_cast<std::uint32_t>(out.shards.size()));
    if (added) {
      if (out.shards.size() >= 99999) return Bad("too many cells", Rule::kBounds);
      auto mirror = out.shards[group.shard];
      mirror.cell.band = 1;
      mirror.path = std::format("data/{:05}.safetensors", it->second);
      out.shards.push_back(std::move(mirror));
    }
    group.shard = it->second;
    group.first_chunk = next_chunk;
    next_chunk += (group.stored + artifact::kChunkBytes - 1) / artifact::kChunkBytes;
    group.members.clear();
    out.groups.push_back(std::move(group));
  }
  if (out.groups.size() > artifact::kMaxEntries || next_chunk > artifact::kMaxIndexBytes / 128)
    return Bad("cell metadata exceeds index cap", Rule::kBounds);
  return out;
}
std::string FileJson(std::string_view path, std::string_view role, std::uint64_t bytes,
                     std::string_view hash) {
  return O({{"bytes", N(bytes)}, {"path", Q(path)}, {"role", Q(role)}, {"sha256", Q(hash)}});
}
// The one read of the written shards after their streams: each shard's
// SHA-256 and, as the same bytes pass, the SHA-256 of every chunk of the
// groups it holds, which tile it after its header in group order (Place).
// Shards are read and synced in parallel, each by one worker with its own
// chunk-sized buffer; each chunk digest has one writer.
struct ShardDigests {
  std::vector<base::Sha256Digest> files, chunks;
};
constexpr std::size_t kMaxHashWorkers = 8;
std::expected<ShardDigests, Error> HashShards(const fs::path& job, const Layout& layout) {
  ShardDigests out;
  out.files.resize(layout.shards.size());
  std::vector<std::pair<std::size_t, std::size_t>> groups(layout.shards.size(), {0, 0});
  std::uint64_t chunk_count = 0;
  for (std::size_t gi = 0, at = 0; gi < layout.groups.size(); ++gi) {
    const auto& g = layout.groups[gi];
    if (g.shard >= layout.shards.size() || g.first_chunk != chunk_count ||
        (gi == 0 && g.shard != 0) ||
        (gi != 0 && g.shard != layout.groups[gi - 1].shard &&
         g.shard != layout.groups[gi - 1].shard + 1))
      return Bad("publication groups do not tile their shards", Rule::kConfig);
    if (gi == 0 || g.shard != layout.groups[gi - 1].shard) {
      groups[g.shard].first = gi;
      at = 0;
    }
    if (g.offset != at) return Bad("publication groups do not tile their shards", Rule::kConfig);
    at += g.stored;
    groups[g.shard].second = gi + 1;
    chunk_count += (g.stored + artifact::kChunkBytes - 1) / artifact::kChunkBytes;
    if (gi + 1 == layout.groups.size() || layout.groups[gi + 1].shard != g.shard)
      if (at != layout.shards[g.shard].bytes)
        return Bad("publication groups do not tile their shards", Rule::kConfig);
  }
  // Every shard holds groups: none after the last group's goes unhashed.
  if (layout.groups.empty() ? !layout.shards.empty()
                            : layout.groups.back().shard + 1 != layout.shards.size())
    return Bad("publication groups do not tile their shards", Rule::kConfig);
  out.chunks.resize(static_cast<std::size_t>(chunk_count));
  std::vector<std::optional<Error>> failures(layout.shards.size());
  std::atomic<std::size_t> next{0};
  const auto work = [&]() {
    std::vector<std::byte> buffer(artifact::kChunkBytes);
    for (std::size_t s = next++; s < layout.shards.size(); s = next++) {
      const auto& shard = layout.shards[s];
      const auto fail = [&](std::string_view reason) {
        failures[s] = Error{.rule = Rule::kIo, .reason = reason};
      };
      FD file(::open((job / shard.path).c_str(), O_RDWR | O_CLOEXEC));
      if (!file.valid()) {
        fail("cannot reopen a written shard");
        continue;
      }
      base::Sha256 hash;
      const auto read = [&](std::uint64_t at,
                            std::uint64_t bytes) -> std::optional<std::span<const std::byte>> {
        auto piece = std::span(buffer).first(static_cast<std::size_t>(bytes));
        if (auto ok = ReadExactly(file.get(), at, piece, kNoItem); !ok) {
          failures[s] = ok.error();
          return std::nullopt;
        }
        hash.Update(piece);
        return piece;
      };
      bool ok = true;
      for (std::uint64_t at = 0; ok && at < shard.header.size();) {
        const auto bytes = std::min<std::uint64_t>(buffer.size(), shard.header.size() - at);
        ok = read(at, bytes).has_value();
        at += bytes;
      }
      for (std::size_t gi = groups[s].first; ok && gi < groups[s].second; ++gi) {
        const auto& g = layout.groups[gi];
        for (std::uint64_t at = 0, k = 0; ok && at < g.stored; at += artifact::kChunkBytes, ++k) {
          const auto bytes = std::min<std::uint64_t>(artifact::kChunkBytes, g.stored - at);
          const auto piece = read(shard.header.size() + g.offset + at, bytes);
          ok = piece.has_value();
          if (ok)
            out.chunks[static_cast<std::size_t>(g.first_chunk + k)] =
                base::Sha256().Update(*piece).Finish();
        }
      }
      if (!ok) continue;
      if (::fsync(file.get()) != 0) {
        fail("cannot sync a written shard");
        continue;
      }
      out.files[s] = hash.Finish();
    }
  };
  const std::size_t workers =
      std::min({layout.shards.size(), kMaxHashWorkers,
                std::max<std::size_t>(1, std::thread::hardware_concurrency())});
  std::vector<std::thread> threads;
  threads.reserve(workers > 0 ? workers - 1 : 0);
  for (std::size_t w = 1; w < workers; ++w) threads.emplace_back(work);
  work();
  for (auto& thread : threads) thread.join();
  for (auto& failure : failures)
    if (failure) return std::unexpected(std::move(*failure));
  return out;
}

struct RankOutput {
  Cleanup cleanup;
  std::uint32_t rank;
  spec::Source canonical{};
  Layout local{};
  std::vector<std::optional<PartStripes>> stripes{};
  std::vector<std::string> slices{};
  FD fd{};
  std::optional<std::uint32_t> shard{};
  RankOutput(fs::path path, std::uint32_t r) : cleanup(std::move(path)), rank(r) {}
};

std::string SliceJson(const format::TensorFormat& f, std::uint8_t dim, std::uint32_t rank,
                      std::uint32_t ways) {
  std::vector<std::string> shape;
  for (std::uint8_t i = 0; i < f.shape.rank; ++i) shape.push_back(N(f.shape.ne.at(i)));
  return O({{"dim", N(dim)},
            {"band", N(rank)},
            {"bands", N(ways)},
            {"stacked", N(f.stacked)},
            {"global_shape", A(shape)}});
}

struct RankPlan {
  std::string assignment{};
  std::map<std::string, std::uint64_t> padded_rows{};
  std::map<std::string, components::RoleSplit> splits{};
  std::map<std::string, std::vector<std::uint64_t>> heads{};
};
// Bind the planner to uniform rank-sized row intervals. The packed hash map
// and source rows stay in global order, including unequal prime buckets.
std::expected<void, Error> PrepareHeadSplits(const PublicationView& plan, const Layout& global,
                                             std::size_t ways, spec::ModelSpec& spec,
                                             std::vector<spec::SourceTensor>& tensors,
                                             RankPlan& result) {
  if (global.external_tables.empty()) return {};
  auto map_file = std::ranges::find(plan.source().files, "engram-token-map.bin", &SourceFile::name);
  std::optional<EngramTokenMap> map;
  if (map_file != plan.source().files.end()) {
    EngramMapExpectations expect{.packed_sha256 = map_file->expected_sha256};
    auto parsed = map_file->embedded_bytes.empty()
                      ? ReadEngramTokenMap(map_file->path, expect)
                      : ParseEngramTokenMap(map_file->embedded_bytes, expect);
    if (!parsed) return std::unexpected(parsed.error());
    map = std::move(*parsed);
  }
  for (auto& side : spec.stages.front().side) {
    auto& c = side.source;
    if (c.kind != "side.ngram") continue;
    std::vector<std::size_t> indices;
    for (auto& b : c.weights) {
      if (b.role != "table") continue;
      auto it = std::ranges::find(tensors, b.tensor, &spec::SourceTensor::name);
      if (it == tensors.end()) return Bad("unbound side table", Rule::kConfig);
      auto index = static_cast<std::size_t>(it - tensors.begin());
      if (global.external_resources[index]) indices.push_back(index);
    }
    if (indices.empty()) continue;
    if (!c.Find("offsets") && map && side.layers.size() == 1) {
      auto layer = std::ranges::find(map->layers, side.layers.front(), &EngramLayerMap::layer_id);
      if (layer == map->layers.end())
        return Bad("missing layer in external token map", Rule::kConfig);
      c.params.push_back({"multipliers", std::vector<std::int64_t>(layer->multipliers.begin(),
                                                                   layer->multipliers.end())});
      c.params.push_back(
          {"offsets", std::vector<std::int64_t>(layer->offsets.begin(), layer->offsets.end())});
      c.params.push_back(
          {"vocab", std::vector<std::int64_t>(layer->primes.begin(), layer->primes.end())});
      std::ranges::sort(c.params, {}, &spec::Param::name);
    }
    auto offsets = std::ranges::find(c.params, "offsets", &spec::Param::name);
    auto vocab = std::ranges::find(c.params, "vocab", &spec::Param::name);
    if (offsets == c.params.end() || vocab == c.params.end())
      return Bad("external head partition needs the hash map", Rule::kConfig);
    auto* starts = std::get_if<std::vector<std::int64_t>>(&offsets->value);
    auto* sizes = std::get_if<std::vector<std::int64_t>>(&vocab->value);
    if (!starts || !sizes || starts->empty() || starts->size() != sizes->size() ||
        starts->size() % ways)
      return Bad("external head count cannot split evenly", Rule::kConfig);
    std::vector<std::uint64_t> rows{0};
    for (std::size_t i = 0; i < starts->size(); ++i) {
      if ((*starts)[i] < 0 || static_cast<std::uint64_t>((*starts)[i]) != rows.back() ||
          (*sizes)[i] <= 0 || (*sizes)[i] > INT32_MAX)
        return Bad("noncontiguous external head ranges", Rule::kConfig);
      rows.push_back(rows.back() + static_cast<std::uint64_t>((*sizes)[i]));
    }
    auto rebased = artifact::RebaseEngramHeads(rows, ways);
    if (!rebased) return Bad("invalid Engram head ranges", Rule::kBounds);
    const auto longest = rebased->stride;
    for (auto i : indices) {
      auto& t = tensors[i];
      if (rows.back() > t.format.shape.ne[1] || longest * ways > INT32_MAX)
        return Bad("external head bounds", Rule::kBounds);
      result.heads.emplace(t.name, rows);
      t.format.shape.ne[1] = longest * ways;
      result.padded_rows.emplace(t.name, longest * ways);
    }
    *starts = std::move(rebased->offsets);
  }
  return {};
}
std::expected<RankPlan, Error> PlanRanks(const PublicationView& plan, const Layout& global,
                                         const planner::Topology& topology,
                                         const std::string& placement, bool physical = false,
                                         std::span<const planner::PlacementPin> pins = {}) {
  if (plan.spec().stages.size() != 1 || topology.devices.size() < 2 || !planner::Validate(topology))
    return Bad("invalid parallel stage", Rule::kConfig);
  auto spec = plan.spec();
  auto tensors = plan.canonical().tensors;
  RankPlan result;
  if (auto ok = PrepareHeadSplits(plan, global, topology.devices.size(), spec, tensors, result);
      !ok)
    return std::unexpected(ok.error());
  auto model = planner::ModelOf(spec, 0, tensors);
  if (!model) return Bad("invalid parallel model", Rule::kConfig);
  planner::Pipeline pipeline{.stages = {{}}, .first_layer = {0}};
  std::vector<std::string> devices, choices;
  for (auto& d : topology.devices) {
    pipeline.stages.front().push_back(d.id);
    devices.push_back(N(d.id));
  }
  auto assignment = planner::ResolvePlacement(
      *model, topology,
      {.mode = placement, .pipeline = pipeline, .pins = {pins.begin(), pins.end()}}, {});
  if (!assignment)
    return std::unexpected(Error{.rule = Rule::kUnsupported,
                                 .reason = "parallel assignment failed",
                                 .detail = ErrorDetail(assignment.error())});
  auto add = [&](const components::Instance& in) {
    auto* p = assignment->Find(in.index);
    if (!p) return false;
    std::vector<std::string> ids;
    for (auto id : p->devices) ids.push_back(N(id));
    choices.push_back(
        O({{"component", N(in.index)}, {"option", N(p->option)}, {"devices", A(ids)}}));
    for (auto& b : in.ref->weights) {
      auto role = components::RoleIndex(*in.def, b.role);
      if (!role) return false;
      components::RoleSplit split{.dim = 255};
      if (p->option != planner::kWhole) {
        for (auto r : in.def->splits[p->option].weights)
          if (r.role == *role) split = r;
      }
      auto [it, added] = result.splits.emplace(b.tensor, split);
      if (!added && (it->second.dim != split.dim || it->second.stacked != split.stacked)) {
        if (!physical) return false;
        it->second = {.dim = 255};
      }
      if (!physical && result.heads.contains(b.tensor) && split.dim != 1) return false;
    }
    return true;
  };
  auto& instances = model->instances;
  std::map<std::uint16_t, const components::Instance*> ordered;
  auto take = [&](auto& in) { ordered.emplace(in.index, &in); };
  if (instances.embedding) take(*instances.embedding);
  for (auto& in : instances.side) take(in);
  if (instances.mixing) take(*instances.mixing);
  for (auto& layer : instances.layers)
    for (auto& in : layer) take(in);
  if (instances.final_norm) take(*instances.final_norm);
  if (instances.output) take(*instances.output);
  for (auto& [index, in] : ordered)
    if (!add(*in)) return Bad("inconsistent partition bindings", Rule::kUnsupported);
  result.assignment = O({{"choices", A(choices)},
                         {"devices", A(devices)},
                         {"plan", Q(base::ToHex(planner::PartitionDigest(*assignment, 0)))}});
  return result;
}

// Intersect a transformed source run with the destination rank's stripes.
// The route may deliver partial rows or visit tiles out of order.
std::expected<void, Error> Scatter(RankOutput& output, const Layout& layout, std::uint32_t tensor,
                                   std::uint64_t at, std::span<const std::byte> payload) {
  std::uint32_t band = 0;
  auto first = layout.first_destination[tensor], last = layout.first_destination[tensor + 1];
  auto targets = std::span(layout.destinations).subspan(first, last - first);
  auto emit = [&](std::uint64_t destination,
                  std::span<const std::byte> piece) -> std::expected<void, Error> {
    auto found = std::ranges::upper_bound(targets, destination, {}, &Destination::end);
    while (!piece.empty()) {
      if (found == targets.end() || destination < found->begin || destination >= found->end)
        return Bad("publication scatter outside destination", Rule::kBounds);
      auto count = std::min<std::uint64_t>(piece.size(), found->end - destination);
      auto shard_index = band ? layout.mirrors.at(found->shard) : found->shard;
      auto& shard = layout.shards[shard_index];
      if (output.shard != shard_index) {
        output.fd = FD(::open((output.cleanup.path / shard.path).c_str(), O_RDWR | O_CLOEXEC));
        if (!output.fd.valid()) return Bad("cannot reopen a staging shard");
        output.shard = shard_index;
      }
      if (auto ok = Write(output.fd.get(),
                          shard.header.size() + found->output + destination - found->begin,
                          piece.first(count));
          !ok)
        return ok;
      piece = piece.subspan(count);
      destination += count;
      ++found;
    }
    return {};
  };
  if (auto it = layout.cuts.find(tensor); it != layout.cuts.end()) {
    auto stripe = *output.stripes[tensor];
    for (; band < 2; ++band) {
      stripe.skip = stripe.period == stripe.width ? 0 : band * stripe.width;
      if (!stripe.Visit(at, payload, [&](std::uint64_t offset, std::span<const std::byte> bytes) {
            return emit(offset, bytes).has_value();
          }))
        return Bad("cannot scatter cell stripe");
    }
    return {};
  }
  if (output.stripes.empty() || !output.stripes[tensor]) return emit(at, payload);
  std::expected<void, Error> status;
  if (!output.stripes[tensor]->Visit(at, payload,
                                     [&](std::uint64_t offset, std::span<const std::byte> piece) {
                                       status = emit(offset, piece);
                                       return status.has_value();
                                     }) &&
      status)
    return Bad("parallel source range", Rule::kBounds);
  return status;
}

std::expected<WriteResult, Error> PublishCells(const fs::path& source,
                                               const artifact::Artifact& artifact,
                                               const WriteOptions& options, std::string manifest) {
  if (!options.topology || options.topology->devices.size() != 2 ||
      (options.rank && *options.rank >= 2) || artifact.cells().empty() ||
      artifact.coverage().contains('0'))
    return Bad("invalid prune request", Rule::kConfig);
  auto spec = spec::StoredSpec(artifact);
  auto tensors = spec::SourceOf(artifact);
  if (!spec || !tensors || spec->stages.size() != 1)
    return Bad("invalid placement source", Rule::kConfig);
  auto model = planner::CellModelOf(artifact, *spec, 0, tensors->tensors);
  if (!model) return Bad("invalid placement model", Rule::kConfig);
  auto assignment = planner::ResolvePlacement(*model, *options.topology,
                                              {.mode = options.placement}, artifact.index_digest());
  if (!assignment)
    return std::unexpected(Error{.rule = Rule::kUnsupported,
                                 .reason = "placement refused",
                                 .detail = ErrorDetail(assignment.error())});
  WriteResult result;
  for (std::uint32_t rank = 0; rank < 2; ++rank) {
    if (options.rank && *options.rank != rank) continue;
    auto closure =
        planner::CellClosure(artifact, *model, *assignment, options.topology->devices[rank].id);
    if (!closure) return Bad("invalid cell closure", Rule::kConfig);
    const auto& mask = *closure;
    auto doc = artifact::json::Parse(manifest, true);
    if (!doc || artifact::ContentDigestHex(doc->root()) != artifact.content_digest())
      return Bad("changed cell manifest", Rule::kConfig);
    std::map<std::string, std::string> fields;
    for (std::size_t j = 0; j < doc->root().size(); ++j) {
      std::string entry;
      artifact::json::Serialize(doc->root().member(j), entry);
      fields.emplace(doc->root().key(j), std::move(entry));
    }
    fields["coverage"] = Q(mask);
    const auto body = O(fields) + "\n";
    auto parsed = artifact::json::Parse(body, true);
    if (!parsed || !parsed->canonical()) return Bad("invalid coverage manifest", Rule::kConfig);
    auto content = artifact::ContentDigestHex(parsed->root());
    auto staging = options.store / ".staging";
    std::array<std::byte, 32> random{};
    if (!platform::FillRandom(random)) return Bad("cannot generate staging name");
    auto job = staging / ("job-" + base::ToHex(base::Sha256().Update(random).Finish()));
    if (::mkdir(job.c_str(), 0700) != 0) return Bad("cannot stage cell subset");
    Cleanup cleanup(job);
    for (auto dir : {"data", "meta"})
      if (::mkdir((job / dir).c_str(), 0700) != 0) return Bad("cannot stage cell files");
    std::size_t shard = 0;
    for (const auto& file : artifact.files()) {
      if (file.role == artifact::FileRole::kShard && mask[shard++] == '0') continue;
      auto input = OpenCheckpointFile(source / file.path, 0);
      if (!input) return Bad("cannot open cell file");
      const bool linked = ::link((source / file.path).c_str(), (job / file.path).c_str()) == 0;
      auto output = linked ? std::expected<FD, Error>(FD{}) : Create(job / file.path);
      if (!output) return Bad("cannot open cell file");
      std::vector<std::byte> buffer(
          std::min<std::uint64_t>(file.bytes.value(), artifact::kChunkBytes));
      base::Sha256 hash;
      for (std::uint64_t at = 0; at < file.bytes.value();) {
        auto chunk = std::span(buffer).first(
            std::min<std::uint64_t>(buffer.size(), file.bytes.value() - at));
        if (!ReadExactly(input->fd.get(), at, chunk, 0) ||
            (!linked && !Write(output->get(), at, chunk)))
          return Bad("cannot copy cell file");
        hash.Update(chunk);
        at += chunk.size();
      }
      if (hash.Finish() != file.sha256 || (!linked && ::fsync(output->get()) != 0))
        return Bad("cell digest or sync failed");
    }
    if (!Save(job / "manifest.json", body) ||
        !Save(job / artifact::kContentRecord, artifact::ContentRecord(content)))
      return Bad("cannot seal cell subset");
    auto same = [&](const fs::path& path) {
      return artifact::Artifact::Open(path,
                                      {.expected_id = artifact.id(), .expected_content = content})
          .has_value();
    };
    if (!same(job)) return Bad("invalid staged cell subset", Rule::kConfig);
    for (const auto& directory : {job / "data", job / "meta", job})
      if (!Sync(directory)) return Bad("cannot sync cell subset");
    auto published = PublishStaged(options.store, staging, cleanup, content, content, same,
                                   "artifact", options.publish_grant);
    if (!published) return std::unexpected(published.error());
    result = *published;
    result.id = artifact.id();
    if (options.results) options.results->push_back(result);
  }
  return result;
}

std::expected<WriteResult, Error> SealRank(const PublicationView& plan, const WriteOptions& options,
                                           const WriteOptions& requested, RankOutput& output,
                                           const Layout* layout, const Layout& global,
                                           const RankPlan& ranks,
                                           std::map<std::string, std::string> files,
                                           const std::map<std::string, std::string>& sources) {
  auto& cleanup = output.cleanup;
  const auto& job = cleanup.path;
  const auto& source = plan.source();
  auto staging = options.store / ".staging";
  std::vector<std::string> chunks;
  std::vector<std::string> groups;
  std::vector<std::string> resources;
  std::vector<std::string> arrays;
  std::vector<std::string> shards;
  std::vector<std::string> transformations;
  auto digests = HashShards(job, *layout);
  if (!digests) return std::unexpected(digests.error());
  for (std::size_t s = 0; s < layout->shards.size(); ++s) {
    const auto& shard = layout->shards[s];
    const auto size = shard.header.size() + shard.bytes;
    files.emplace(shard.path, FileJson(shard.path, "shard", size, base::ToHex(digests->files[s])));
    shards.push_back(O({{"data_bytes", N(shard.bytes)},
                        {"data_offset", N(shard.header.size())},
                        {"header_sha256", Q(Hex(shard.header))},
                        {"path", Q(shard.path)}}));
  }
  chunks.reserve(digests->chunks.size());
  for (const auto& digest : digests->chunks) chunks.push_back(Q(base::ToHex(digest)));
  for (std::size_t gi = 0; gi < layout->groups.size(); ++gi) {
    const auto& g = layout->groups[gi];
    groups.push_back(O({{"expert", g.expert ? N(*g.expert) : "null"},
                        {"first_chunk", N(g.first_chunk)},
                        {"kind", Q(g.kind)},
                        {"layer", g.layer ? N(*g.layer) : "null"},
                        {"offset", N(g.offset)},
                        {"shard", N(g.shard)},
                        {"stored_bytes", N(g.stored)},
                        {"used_bytes", N(g.used)}}));
    for (const auto& m : g.members) {
      const auto& tensor = plan.canonical().tensors[m.tensor];
      std::string format;
      artifact::AppendFormatJson(m.format, format);
      if (!m.expert) {
        std::vector<std::string> roles{Q(tensor.name)};
        for (const auto a : layout->aliases[m.tensor]) {
          const auto& alias = plan.canonical().tensors[a].name;
          roles.push_back(Q(alias));
          transformations.push_back(
              O({{"kind", Q("dedupe-identical")},
                 {"resource", Q(tensor.name)},
                 {"role", Q(alias)},
                 {"sha256", Q(base::ToHex(layout->alias_sha256[m.tensor]))}}));
        }
        std::map<std::string, std::string> r{{"bytes", N(m.bytes)},
                                             {"format", format},
                                             {"group", N(gi)},
                                             {"name", Q(tensor.name)},
                                             {"offset", N(m.offset)},
                                             {"part", Q(format::PartRoleName(tensor.part))},
                                             {"readable_bytes", N(m.readable)},
                                             {"roles", A(roles)}};
        if (g.kind == "table" && RowTable(m.format, tensor.part)) r.emplace("access", Q("rows"));
        if (!output.slices.empty() && !output.slices[m.tensor].empty())
          r.emplace("slice", output.slices[m.tensor]);
        resources.push_back(O(r));
      } else if (*m.expert == 0) {
        if (!g.layer) return Bad("expert array group has no layer");
        const auto layer_experts = tensor.format.shape.ne[2];
        // Detect heterogeneous per-expert slices (mixed bit-widths/formats without widening).
        std::map<std::string, std::size_t> unique_formats;
        struct SliceRef {
          std::string fmt_json;
          std::uint64_t offset = 0;
          std::uint64_t bytes = 0;
          std::uint64_t readable = 0;
        };
        std::vector<SliceRef> slice_refs;
        slice_refs.reserve(static_cast<std::size_t>(layer_experts));
        bool heterogeneous = false;
        for (std::uint64_t e = 0; e < layer_experts; ++e) {
          if (gi + e >= layout->groups.size()) break;
          const auto& ge = layout->groups[gi + e];
          const auto found = std::ranges::find_if(ge.members, [&](const Member& cand) {
            return cand.tensor == m.tensor && cand.expert == static_cast<std::uint32_t>(e);
          });
          if (found == ge.members.end()) break;
          std::string fj;
          artifact::AppendFormatJson(found->format, fj);
          unique_formats.try_emplace(fj, 0);
          if (found->format != m.format || found->offset != m.offset || found->bytes != m.bytes ||
              found->readable != m.readable) {
            heterogeneous = true;
          }
          slice_refs.push_back(SliceRef{.fmt_json = std::move(fj),
                                        .offset = found->offset,
                                        .bytes = found->bytes,
                                        .readable = found->readable});
        }
        std::map<std::string, std::string> entry{{"count", N(layer_experts)},
                                                 {"first_group", N(gi)},
                                                 {"format", format},
                                                 {"group_offset", N(m.offset)},
                                                 {"layer", N(*g.layer)},
                                                 {"name", Q(tensor.name)},
                                                 {"part", Q(format::PartRoleName(tensor.part))},
                                                 {"readable_bytes", N(m.readable)},
                                                 {"slice_bytes", N(m.bytes)}};
        if (options.topology) {
          auto total = plan.canonical_source.tensors[m.tensor].format.shape.ne[2];
          entry.emplace("global_expert_count", N(total));
          entry.emplace("first_expert",
                        N(total == layer_experts ? 0 : output.rank * layer_experts));
          if (!output.slices[m.tensor].empty()) entry.emplace("slice", output.slices[m.tensor]);
        }
        if (!options.topology && layout->cuts.contains(m.tensor))
          entry.emplace("slice", output.slices[m.tensor]);
        if (heterogeneous && slice_refs.size() == layer_experts && !unique_formats.empty()) {
          std::vector<std::string> fmt_list;
          fmt_list.reserve(unique_formats.size());
          std::size_t fidx = 0;
          for (auto& [fj, idx] : unique_formats) {
            idx = fidx++;
            fmt_list.push_back(fj);
          }
          std::vector<std::string> sl_list;
          sl_list.reserve(slice_refs.size());
          for (const auto& sr : slice_refs) {
            sl_list.push_back(O({{"format", N(unique_formats[sr.fmt_json])},
                                 {"group_offset", N(sr.offset)},
                                 {"readable_bytes", N(sr.readable)},
                                 {"slice_bytes", N(sr.bytes)}}));
          }
          entry.emplace("slice_formats", A(fmt_list));
          entry.emplace("slices", A(sl_list));
        }
        arrays.push_back(O(entry));
        transformations.push_back(O({{"count", N(layer_experts)},
                                     {"kind", Q("expert-slice")},
                                     {"tensor", Q(tensor.name)}}));
      }
    }
  }
  // Emit shard-less `external_tables`-backed resources after shard resources,
  // ordered strictly by `(external_table, external_part)`.
  std::vector<std::uint32_t> ext_order;
  for (std::uint32_t ti = 0; ti < layout->external_resources.size(); ++ti) {
    if (layout->external_resources[ti].has_value()) ext_order.push_back(ti);
  }
  std::ranges::sort(ext_order, [&](std::uint32_t a, std::uint32_t b) {
    const auto& ea = *layout->external_resources[a];
    const auto& eb = *layout->external_resources[b];
    return std::pair(ea.table_index, static_cast<std::uint8_t>(ea.part)) <
           std::pair(eb.table_index, static_cast<std::uint8_t>(eb.part));
  });
  for (const std::uint32_t ti : ext_order) {
    const auto& ext_bind = *layout->external_resources[ti];
    const auto& ext_ref = layout->external_tables[ext_bind.table_index];
    const auto& tensor = plan.canonical().tensors[ti];
    const bool is_scale = ext_bind.part == artifact::ExternalTablePart::kScales;
    const std::uint64_t ext_bytes = is_scale ? ext_ref.scale_bytes : ext_ref.row_data_bytes;
    std::string format;
    artifact::AppendFormatJson(tensor.format, format);
    std::vector<std::string> roles{Q(tensor.name)};
    std::map<std::string, std::string> external{{"access", Q("rows")},
                                                {"bytes", N(ext_bytes)},
                                                {"external_part", Q(is_scale ? "scales" : "data")},
                                                {"external_table", Q(ext_ref.name)},
                                                {"format", format},
                                                {"group", "null"},
                                                {"name", Q(tensor.name)},
                                                {"offset", "0"},
                                                {"part", Q(format::PartRoleName(tensor.part))},
                                                {"readable_bytes", N(ext_bytes)},
                                                {"roles", A(roles)}};
    if (options.topology && !output.slices[ti].empty())
      external.emplace("slice", output.slices[ti]);
    resources.push_back(O(external));
  }
  // Emit optional `external_tables` references for huge external paired
  // row tables (`embed.weight` F8_E4M3 + `embed.scale` F8_E8M0) so their
  // 189 GiB payload stays content-addressed and shared without duplication.
  std::vector<std::string> external_tables_json;
  external_tables_json.reserve(layout->external_tables.size());
  for (const auto& ref : layout->external_tables) {
    std::map<std::string, std::string> table{
        {"block_size", N(ref.block_size)},
        {"data_encoding", Q(format::Info(ref.data_encoding).name)},
        {"data_row_bytes", N(ref.data_row_bytes)},
        {"file_bytes", N(ref.file_bytes.value())},
        {"file_sha256", Q(base::ToHex(ref.file_sha256))},
        {"name", Q(ref.name)},
        {"row_data_bytes", N(ref.row_data_bytes)},
        {"row_data_offset", N(ref.row_data_offset)},
        {"rows", N(ref.rows)},
        {"scale_bytes", N(ref.scale_bytes)},
        {"scale_encoding", Q(format::Info(ref.scale_encoding).name)},
        {"scale_offset", N(ref.scale_offset)},
        {"scale_row_bytes", N(ref.scale_row_bytes)},
        {"shard_filename", Q(ref.shard_filename)},
    };
    if (!ref.segments.empty()) {
      std::vector<std::string> segments;
      for (const auto& segment : ref.segments) {
        std::vector<std::string> offsets;
        for (auto v : segment.offsets) offsets.push_back(N(v));
        segments.push_back(O({{"first_head", N(segment.first_head)},
                              {"head_count", N(segment.head_count)},
                              {"first_row", N(segment.first_row)},
                              {"valid_rows", N(segment.valid_rows)},
                              {"sha256", Q(base::ToHex(segment.sha256))},
                              {"offsets", A(offsets)}}));
      }
      table.emplace("segments", A(segments));
    }
    external_tables_json.push_back(O(table));
  }
  std::map<std::string, std::string> index_fields{
      {"chunk_bytes", N(artifact::kChunkBytes)},
      {"chunk_sha256", A(chunks)},
      {"expert_arrays", A(arrays)},
      {"file_alignment", N(artifact::kFileAlignment)},
      {"format", Q("llmp-index")},
      {"format_version", "1"},
      {"groups", A(groups)},
      {"member_alignment", N(artifact::kMemberAlignment)},
      {"resources", A(resources)},
      {"shards", A(shards)},
  };
  if (!options.topology) {
    std::vector<std::string> cells;
    for (const auto& shard : layout->shards) {
      const auto& cell = shard.cell;
      cells.push_back(O({{"layer", cell.layer ? N(*cell.layer) : "null"},
                         {"kind", Q(cell.kind)},
                         {"band", cell.band ? N(*cell.band) : "null"},
                         {"expert_half", cell.expert_half ? N(*cell.expert_half) : "null"},
                         {"shards", A({N(cells.size())})}}));
    }
    std::vector<std::string> mirrors;
    for (auto [a, b] : layout->mirrors) mirrors.push_back(A({N(a), N(b)}));
    index_fields.emplace("mirrors", A(mirrors));
    index_fields["format_version"] = "2";
    index_fields.emplace("cells", A(cells));
  }
  if (!external_tables_json.empty()) {
    index_fields.emplace("external_tables", A(external_tables_json));
  }
  const std::string index = O(index_fields) + '\n';
  const bool is_drafter = IsSecondStageArtifact(plan.spec());
  // Component selection changes the artifact's execution role. Keep the raw
  // checkpoint identity in its authenticated source/config receipts, while the
  // drafter manifest names the selected mapping rather than its parent model.
  const std::string_view architecture =
      is_drafter ? plan.canonical().architecture : source.architecture;
  const auto spec = spec::ToJson(plan.spec());
  if (spec.size() > artifact::kMaxSpecBytes)
    return Bad("an artifact document exceeds its cap", Rule::kBounds);
  if (auto ok = Save(job / "spec.json", spec); !ok) return std::unexpected(ok.error());
  files.emplace("spec.json", FileJson("spec.json", "spec", spec.size(), Hex(spec)));
  if (index.size() > artifact::kMaxIndexBytes)
    return Bad("an artifact document exceeds its cap", Rule::kBounds);
  if (auto ok = Save(job / "index.json", index); !ok) return std::unexpected(ok.error());
  files.emplace("index.json", FileJson("index.json", "index", index.size(), Hex(index)));
  std::vector<std::string> file_list;
  std::vector<std::string> source_list;
  file_list.reserve(files.size());
  source_list.reserve(sources.size());
  for (const auto& [path, json] : files) file_list.push_back(json);
  for (const auto& [path, json] : sources) source_list.push_back(json);
  // Only reached after all source streams, semantic receipts and whole route
  // cursors completed. Source folds attest prior conversion, never new native work.
  for (const auto& fold : layout->folds) {
    std::vector<std::string> names;
    names.reserve(fold.tensors.size());
    for (const auto& name : fold.tensors) names.push_back(Q(name));
    transformations.push_back(
        O({{"kind", Q("fold")}, {"fold", Q(fold.name)}, {"tensors", A(names)}}));
  }
  for (const auto& fold : layout->source_folds) {
    std::vector<std::string> names;
    names.reserve(fold.tensors.size());
    for (const auto& name : fold.tensors) names.push_back(Q(name));
    transformations.push_back(
        O({{"kind", Q("source-fold")}, {"fold", Q(fold.name)}, {"tensors", A(names)}}));
  }
  for (const auto& relayout : layout->relayouts) {
    std::vector<std::string> names;
    names.reserve(relayout.tensors.size());
    for (const auto& name : relayout.tensors) names.push_back(Q(name));
    transformations.push_back(O({{"kind", Q("relayout")},
                                 {"from", Q(format::Info(relayout.from).name)},
                                 {"tensors", A(names)}}));
  }
  for (const auto& transcode : layout->transcodes) {
    std::vector<std::string> names;
    names.reserve(transcode.tensors.size());
    for (const auto& name : transcode.tensors) names.push_back(Q(name));
    transformations.push_back(O({{"from", Q(format::Info(transcode.from).name)},
                                 {"kind", Q("transcode")},
                                 {"tensors", A(names)},
                                 {"to", Q(format::Info(transcode.to).name)}}));
  }
  std::ranges::sort(transformations);
  std::map<std::string, std::string> importer{{"build", Q(options.build)},
                                              {"name", Q("llmp-import")},
                                              {"options_sha256", Q(Hex(options.options))},
                                              {"version", Q("1")}};
  if (!plan.mapping_architecture.empty() && plan.mapping_version != 0) {
    importer.emplace("mapping_architecture", Q(plan.mapping_architecture));
    importer.emplace("mapping_version", N(plan.mapping_version));
  }
  if (!options.variant.empty()) {
    if (!artifact::schema::IsName(options.variant))
      return Bad("an import variant tag is not a plain name", Rule::kConfig);
    importer.emplace("variant", Q(options.variant));
  }
  std::map<std::string, std::string> fields{
      {"experimental", "true"},
      {"files", A(file_list)},
      {"format", Q("llmp-artifact")},
      {"format_version", "1"},
      {"importer", O(importer)},
      {"layout", O({{"byte_order", Q("little")},
                    {"chunk_bytes", N(artifact::kChunkBytes)},
                    {"container", Q("safetensors")},
                    {"file_alignment", N(artifact::kFileAlignment)},
                    {"member_alignment", N(artifact::kMemberAlignment)},
                    {"profile", Q("spark")},
                    {"profile_version", "1"}})},
      {"model", O({{"architecture", Q(architecture)},
                   {"container", Q(source.container)},
                   {"expert_count", N(global.experts)}})},
      {"source", A(source_list)},
      {"transformations", A(transformations)}};
  if (options.topology) {
    auto m = artifact::json::Parse(O(fields) + "\n", true);
    if (!m) return Bad("invalid base identity");
    auto id = artifact::StableId(m->root());
    if (!id) return Bad("missing base identity");
    fields.emplace("partition", O({{"assignment", ranks.assignment},
                                   {"assignment_sha256", Q(Hex(ranks.assignment))},
                                   {"base_model_id", Q(*id)},
                                   {"rank", N(output.rank)},
                                   {"world_size", N(options.topology->devices.size())}}));
  }
  if (!options.topology) fields.emplace("coverage", Q(std::string(layout->shards.size(), '1')));
  const auto manifest = O(fields) + "\n";
  if (manifest.size() > artifact::kMaxManifestBytes)
    return Bad("artifact manifest exceeds its cap", Rule::kBounds);
  if (auto ok = Save(job / "manifest.json", manifest); !ok) return std::unexpected(ok.error());
  const auto identity = artifact::json::Parse(manifest, true);
  if (!identity || !identity->canonical()) return Bad("invalid canonical manifest", Rule::kConfig);
  const auto stable = artifact::StableId(identity->root());
  if (!stable) return Bad("the manifest has no identity", Rule::kConfig);
  const std::string& id = *stable;
  const std::string content = artifact::ContentDigestHex(identity->root());
  if (auto ok = Save(job / std::string(artifact::kContentRecord), artifact::ContentRecord(content));
      !ok)
    return std::unexpected(ok.error());
  auto opened = artifact::Artifact::Open(job, {.expected_id = id, .expected_content = content});
  if (!opened)
    return std::unexpected(Error{.rule = Rule::kConfig,
                                 .reason = "the produced artifact failed structural verification",
                                 .detail = ErrorDetail(opened.error().ToString())});
  auto stored = spec::StoredSpec(*opened);
  if (!stored || *stored != plan.spec())
    return Bad("the produced artifact has an invalid embedded spec", Rule::kConfig);
  auto stored_source = spec::SourceOf(*opened);
  if (stored_source && options.topology) {
    // The embedded spec is global. Validate each stored part against the local
    // plan before restoring its global format for component binding checks.
    std::map<std::string_view, std::size_t> indices;
    for (std::size_t i = 0; i < plan.canonical().tensors.size(); ++i)
      indices.emplace(plan.canonical().tensors[i].name, i);
    for (auto& t : stored_source->tensors) {
      auto it = indices.find(t.name);
      if (it == indices.end() || plan.canonical().tensors[it->second].format != t.format)
        return Bad("stored rank format disagrees with placement", Rule::kConfig);
      t.format = plan.canonical_source.tensors[it->second].format;
    }
  }
  if (!stored_source || !ValidatePublicationSpec(*stored, stored_source->tensors))
    return Bad("the produced artifact does not bind its embedded spec", Rule::kConfig);
  for (const auto& directory : {job / "data", job / "meta", job}) {
    if (auto ok = Sync(directory); !ok) return std::unexpected(ok.error());
  }
  if (requested.placement != "auto") return PublishCells(job, *opened, requested, manifest);
  // An existing artifact of this ID and content: its manifest lists exactly
  // the file and chunk digests this import computed from the bytes it just
  // wrote, so its payload is not re-read (deep verification is
  // install-time work, D-054). Structural opening checks its listed files'
  // sizes, its shard headers byte for byte and its documents (spec.json
  // included, by the digest the content digest covers).
  const auto same = [&](const fs::path& existing) {
    return artifact::Artifact::Open(existing, {.expected_id = id, .expected_content = content})
        .has_value();
  };
  auto published = PublishStaged(options.store, staging, cleanup, options.topology ? content : id,
                                 content, same, "artifact", options.publish_grant);
  if (published) published->id = id;
  return published;
}
std::expected<WriteResult, Error> Publish(const PublicationView& plan,
                                          const WriteOptions& requested,
                                          std::span<const planner::PlacementPin> pins = {}) {
  auto options = requested;
  if (requested.placement != "auto") {
    if (!requested.topology) return Bad("missing placement topology", Rule::kConfig);
    options.topology = nullptr;
  }
  const auto& source = plan.source();
  if (options.store.empty() || !SafeName(options.build) ||
      (!options.expected.empty() && options.expected.size() != source.files.size()))
    return Bad("invalid writer options", Rule::kConfig);
  auto layout = Place(plan, options.metadata_bytes);
  if (!layout) return std::unexpected(layout.error());
  std::set<std::string_view> source_names;
  for (const auto& file : source.files) {
    if (!artifact::schema::IsKeptName(file.name) || !source_names.insert(file.name).second ||
        (file.path.empty() && file.embedded_bytes.empty()) ||
        (file.parsed.bytes == 0 && file.bytes != 0) || file.parsed.bytes > file.bytes)
      return Bad("a parsed source lacks a valid identity receipt", Rule::kConfig);
  }
  std::error_code error;
  auto held = HeldLock(options.store, options.lock);
  if (!held) return std::unexpected(held.error());
  const auto staging = options.store / ".staging";
  std::deque<RankOutput> outputs;
  RankPlan ranks;
  std::uint32_t world = 1;
  if (options.topology) {
    auto assigned = PlanRanks(plan, *layout, *options.topology, options.placement);
    if (!assigned) return std::unexpected(assigned.error());
    ranks = std::move(*assigned);
    world = static_cast<std::uint32_t>(options.topology->devices.size());
  } else if (!layout->external_tables.empty() && plan.spec().stages.size() == 1) {
    // Whole tables stay in the original content-addressed shard. Segment
    // offsets are relative to their real first row, never to planning padding.
    auto spec = plan.spec();
    auto tensors = plan.canonical().tensors;
    RankPlan heads;
    if (auto ok = PrepareHeadSplits(plan, *layout, 1, spec, tensors, heads); !ok)
      return std::unexpected(ok.error());
    for (std::size_t i = 0; i < tensors.size(); ++i) {
      const auto& binding = layout->external_resources[i];
      if (!binding || binding->part != artifact::ExternalTablePart::kData) continue;
      auto it = heads.heads.find(tensors[i].name);
      if (it == heads.heads.end()) continue;
      auto& ref = layout->external_tables.at(binding->table_index);
      const auto& rows = it->second;
      const auto count = rows.size() - 1;
      const auto width = count % 2 ? count : count / 2;
      for (std::size_t first = 0; first < count; first += width) {
        auto& segment = ref.segments.emplace_back();
        segment.first_head = static_cast<std::uint32_t>(first);
        segment.head_count = static_cast<std::uint32_t>(width);
        segment.first_row = rows[first];
        segment.valid_rows = rows[first + width] - rows[first];
        segment.sha256 = ref.file_sha256;
        for (auto h = first; h <= first + width; ++h)
          segment.offsets.push_back(rows[h] - rows[first]);
      }
    }
  }
  if (options.rank && options.placement == "auto" && (!options.topology || *options.rank >= world))
    return Bad("invalid rank", Rule::kConfig);
  std::uint64_t required = 0, max_slice = 0;
  for (std::uint32_t r = 0; r < world; ++r) {
    if (options.topology && options.rank && r != *options.rank) continue;
    std::array<std::byte, 32> random{};
    if (!platform::FillRandom(random)) return Bad("cannot generate a private staging name");
    const auto job = staging / ("job-" + base::ToHex(base::Sha256().Update(random).Finish()));
    if (::mkdir(job.c_str(), 0700) != 0) return Bad("cannot create private staging directory");
    auto& output = outputs.emplace_back(job, r);
    if (::chmod(job.c_str(), 0700) != 0) return Bad("cannot protect staging directory");
    for (auto& directory : {job / "data", job / "meta"})
      if (auto ok = CreateImportDirectory(directory, false); !ok)
        return std::unexpected(ok.error());
    // Select file geometry once, independently of the requested subset.
    // Stripe only groups with a representable inverse in the shared format.
    if (!options.topology && plan.spec().stages.size() == 1) {
      auto tp = PlanRanks(plan, *layout,
                          {.devices = {{0, UINT64_MAX}, {1, UINT64_MAX}},
                           .links = {{1, 0, 25e9, 2e-6}},
                           .prefer_columns = true},
                          "tp2", true, pins);
      if (tp) {
        std::map<std::uint32_t, components::RoleSplit> cuts;
        auto local = plan.canonical();
        auto& tensors = local.tensors;
        output.slices.resize(tensors.size());
        output.stripes.resize(tensors.size());
        for (const auto& group : layout->groups) {
          if (!group.layer || group.expert.value_or(0) != 0) continue;
          std::map<std::uint32_t, components::RoleSplit> candidates;
          for (const auto& m : group.members) {
            const auto& t = tensors[m.tensor];
            auto split = tp->splits.find(t.name);
            if (split == tp->splits.end() || split->second.dim > 2 ||
                (group.expert && split->second.dim == 2) || !layout->aliases[m.tensor].empty() ||
                t.format.layout == format::Layout::kRowInterleaved ||
                t.format.layout == format::Layout::kPermutedSplit ||
                (plan.parts && m.tensor < plan.bindings.size() &&
                 !plan.parts->outputs()[plan.bindings[m.tensor].output].slice_formats.empty()))
              continue;
            auto s = split->second;
            auto stripe = SlicePartStripes(t.format, t.part, s.dim, 0, 2, s.stacked);
            if (!stripe || !stripe->width || (!group.expert && stripe->width == stripe->period) ||
                (stripe->source_stride && (stripe->source_stride % stripe->period ||
                                           stripe->local_stride * 2 != stripe->source_stride)))
              continue;
            candidates.emplace(m.tensor, s);
          }
          if (group.expert && candidates.size() != group.members.size()) continue;
          cuts.merge(candidates);
        }
        for (auto [i, s] : cuts) {
          auto& t = tensors[i];
          output.stripes[i] = SlicePartStripes(t.format, t.part, s.dim, 0, 2, s.stacked);
          // The split can describe logical projections (e.g. KDA Q/K/V)
          // beyond the stored format. Keep the canonical format on every
          // part, including shared signs that have no physical cut.
          auto projection = t.format;
          if (s.dim == 1) projection.stacked = std::max(projection.stacked, s.stacked);
          output.slices[i] = SliceJson(projection, s.dim, 0, 2);
          auto sliced = format::SliceFormat(t.format, s.dim, 2);
          if (!sliced) return Bad("unsupported cell slice", Rule::kUnsupported);
          t.format = *sliced;
        }
        if (!cuts.empty()) {
          auto view = plan;
          view.rank_source = &local;
          auto physical = Place(view, options.metadata_bytes, cuts);
          if (!physical) return std::unexpected(physical.error());
          physical->external_tables = layout->external_tables;
          physical->folds = layout->folds;
          physical->relayouts = layout->relayouts;
          physical->transcodes = layout->transcodes;
          physical->source_folds = layout->source_folds;
          output.local = std::move(*physical);
        }
      }
    }
    if (options.topology) {
      output.canonical = plan.canonical();
      auto& tensors = output.canonical.tensors;
      output.stripes.resize(tensors.size());
      output.slices.resize(tensors.size());
      for (std::size_t i = 0; i < tensors.size(); ++i) {
        auto& t = tensors[i];
        auto found = ranks.splits.find(t.name);
        if (found == ranks.splits.end() || found->second.dim == 255) continue;
        if (plan.parts && i < plan.bindings.size() &&
            !plan.parts->outputs()[plan.bindings[i].output].slice_formats.empty())
          return Bad("mixed per-expert formats need independent split geometry",
                     Rule::kUnsupported);
        auto split = found->second;
        if (auto row = ranks.padded_rows.find(t.name); row != ranks.padded_rows.end())
          t.format.shape.ne[1] = row->second;
        auto stripes = SlicePartStripes(t.format, t.part, split.dim, r, world, split.stacked);
        if (!stripes) return Bad("unsupported part slice", Rule::kUnsupported);
        output.stripes[i] = *stripes;
        if (split.dim == 1) t.format.stacked = std::max(t.format.stacked, split.stacked);
        output.slices[i] = SliceJson(t.format, split.dim, r, world);
        t.format = *format::SliceFormat(t.format, split.dim, world);
      }
      auto local = plan;
      local.rank_source = &output.canonical;
      auto placed = Place(local, options.metadata_bytes);
      if (!placed) return std::unexpected(placed.error());
      output.local = std::move(*placed);
      output.local.folds = layout->folds;
      output.local.source_folds = layout->source_folds;
      output.local.relayouts = layout->relayouts;
      output.local.transcodes = layout->transcodes;
      for (auto& ref : output.local.external_tables) {
        auto row = std::ranges::find_if(output.local.external_resources, [&](const auto& binding) {
          return binding && &output.local.external_tables[binding->table_index] == &ref;
        });
        if (row == output.local.external_resources.end())
          return Bad("unbound external table", Rule::kConfig);
        const auto index = static_cast<std::size_t>(row - output.local.external_resources.begin());
        if (output.stripes[index] && ref.segments.empty()) {
          std::uint64_t stride = 0, bytes = 0;
          if (__builtin_add_overflow(ref.data_row_bytes, ref.scale_row_bytes, &stride) ||
              __builtin_mul_overflow(tensors[index].format.shape.ne[1], stride, &bytes))
            return Bad("external table size overflow", Rule::kBounds);
          max_slice = std::max(max_slice, bytes);
        }
      }
    }
    for (auto& shard :
         ((options.topology || !output.local.cuts.empty()) ? output.local : *layout).shards)
      if (__builtin_add_overflow(required, shard.header.size(), &required) ||
          __builtin_add_overflow(required, shard.bytes, &required))
        return Bad("partition shard size overflow", Rule::kBounds);
  }
  std::uint64_t peak = 0;
  if (__builtin_add_overflow(required, max_slice, &peak))
    return Bad("external table size overflow", Rule::kBounds);
  if (options.check_free_space)
    if (auto ok = CheckImportSpace(options.store, peak, options.space_reserve_bytes); !ok)
      return std::unexpected(ok.error());
  struct PendingTables {
    std::vector<fs::path> paths;
    ~PendingTables() {
      for (const auto& path : paths) (void)::unlink(path.c_str());
    }
  } pending;
  for (auto& output : outputs) {
    if (options.topology) {
      auto& tensors = output.canonical.tensors;
      auto r = output.rank;
      for (std::size_t i = 0; i < tensors.size(); ++i) {
        auto binding = output.local.external_resources[i];
        if (!binding || !output.stripes[i]) continue;
        auto& ref = output.local.external_tables[binding->table_index];
        if (ref.segments.empty()) {
          auto heads = ranks.heads.find(tensors[i].name);
          auto file = std::ranges::find(source.files, ref.shard_filename, &SourceFile::name);
          if (heads == ranks.heads.end() || file == source.files.end())
            return Bad("missing external head boundaries", Rule::kConfig);
          // Only one external slice is staged at a time. Its publication
          // may replace an identical content-addressed table. Recheck free
          // space for each slice plus all pending shards after the previous
          // rename, so a reused table is never charged a second time.
          std::uint64_t stride = 0, bytes = 0;
          if (__builtin_add_overflow(ref.data_row_bytes, ref.scale_row_bytes, &stride) ||
              __builtin_mul_overflow(tensors[i].format.shape.ne[1], stride, &bytes) ||
              __builtin_add_overflow(bytes, required, &bytes))
            return Bad("external table size overflow", Rule::kBounds);
          if (options.check_free_space)
            if (auto ok = CheckImportSpace(options.store, bytes, options.space_reserve_bytes); !ok)
              return std::unexpected(ok.error());
          auto sliced = WriteSlicedExternalEngramTable(ref, file->path, options.store,
                                                       heads->second, r, world, &pending.paths);
          if (!sliced) return std::unexpected(sliced.error());
          ref = std::move(*sliced);
        }
        if (tensors[i].format.shape.ne[1] != ref.rows)
          return Bad("external head rows disagree with assignment", Rule::kConfig);
      }
    }
    for (auto& shard :
         ((options.topology || !output.local.cuts.empty()) ? output.local : *layout).shards) {
      auto file = Create(output.cleanup.path / shard.path);
      if (!file) return std::unexpected(file.error());
      if (auto ok = Write(file->get(), 0, std::as_bytes(std::span(shard.header))); !ok)
        return std::unexpected(ok.error());
      if (::ftruncate(file->get(), static_cast<off_t>(shard.header.size() + shard.bytes)) != 0)
        return Bad("cannot size a staging shard");
    }
  }
  std::map<std::string, std::string> files;
  std::map<std::string, std::string> sources;
  std::uint64_t kept_bytes = 0;
  std::size_t next_copy = 0;
  std::size_t next_semantic = 0;
  std::optional<std::size_t> active_cursor;
  std::vector<FD> scale_fds(source.files.size());

  for (std::size_t f = 0; f < source.files.size(); ++f) {
    const auto& input = source.files[f];
    const std::size_t gguf_ext =
        source.container == "gguf"
            ? ((input.name.size() > 5 && input.name.ends_with(".gguf"))
                   ? 5
                   : ((input.name.size() > 10 && input.name.ends_with(".gguf_file")) ? 10 : 0))
            : 0;
    const bool gguf = gguf_ext != 0;
    const bool keep =
        gguf ||
        ((input.name.ends_with(".json") || input.name.ends_with(".jinja") ||
          input.name == "tokenizer.model" || input.name == "tiktoken.model" ||
          input.name == "engram-token-map.bin" || input.name == "README.md" ||
          // A slow tokenizer's merges (vocab.json is
          // kept as JSON): runtime ReadChatAssets.
          input.name == "merges.txt") &&
         (!input.embedded_bytes.empty() || ResolvesInside(input.path.parent_path(), input.path)));
    // External table-only shards (e.g. Mia's 203 GB Engram shards) have no
    // copy routes or semantic receipts and were already authenticated during
    // resolution; avoid streaming 203 GB unnecessarily.
    const bool has_copy_for_file =
        std::ranges::any_of(layout->copies, [&](const Copy& c) { return c.file == f; });
    const bool has_semantic_for_file = std::ranges::any_of(
        layout->semantic, [&](const SemanticCheck& s) { return s.receipt->extent.file == f; });
    if (input.external && !keep && !has_copy_for_file && !has_semantic_for_file) {
      if (!input.expected_sha256)
        return Bad("external source file lacks a pinned SHA-256 digest", Rule::kConfig);
      sources.emplace(input.name, O({{"bytes", N(input.bytes)},
                                     {"name", Q(input.name)},
                                     {"sha256", Q(base::ToHex(*input.expected_sha256))}}));
      continue;
    }
    // Source metadata copies must stay within the checkpoint (cache blobs
    // count); ordinary parsed weight files retain their usual symlink rules.
    const auto prefix_limit =
        gguf ? std::min(input.parsed.bytes, artifact::kMaxMetadataBytes) : input.bytes;
    if (keep && prefix_limit > artifact::kMaxMetadataBytes)
      return Bad("kept metadata exceeds its artifact cap", Rule::kBounds);
    std::string metadata;
    if (keep) metadata.reserve(static_cast<std::size_t>(prefix_limit));
    const auto streamed = StreamSource(
        input, f,
        [&](std::uint64_t at, std::span<const std::byte> bytes) -> std::expected<void, Error> {
          if (keep && at < prefix_limit) {
            const auto count =
                static_cast<std::size_t>(std::min<std::uint64_t>(bytes.size(), prefix_limit - at));
            metadata.append(reinterpret_cast<const char*>(bytes.data()), count);
          }
          const auto end = at + bytes.size();
          for (std::size_t si = next_semantic; si < layout->semantic.size(); ++si) {
            auto& semantic = layout->semantic[si];
            const auto& extent = semantic.receipt->extent;
            if (extent.file != f || extent.offset >= end) break;
            const auto first = std::max(at, extent.offset);
            const auto last = std::min(end, extent.offset + extent.bytes);
            if (first >= last) continue;
            if (first - extent.offset != semantic.received)
              return Bad("semantic source stream gap or duplicate", Rule::kConfig);
            semantic.hash.Update(bytes.subspan(static_cast<std::size_t>(first - at),
                                               static_cast<std::size_t>(last - first)));
            semantic.received += last - first;
            if (semantic.received == extent.bytes) next_semantic = si + 1;
          }
          for (std::size_t i = next_copy; i < layout->copies.size(); ++i) {
            auto& c = layout->copies[i];
            if (c.file != f || c.source >= end) break;
            const auto first = std::max(c.source, at);
            const auto last = std::min(c.source + c.bytes, end);
            if (first < last) {
              const auto piece = bytes.subspan(static_cast<std::size_t>(first - at),
                                               static_cast<std::size_t>(last - first));
              // A scale only some readers agree on (format::ScaleCode):
              // NVFP4's above 0x7E, an E8M0 0xFF.
              const Tensor& from = source.tensors[c.source_tensor];
              if (!from.csf) {
                if (const auto bad = format::FirstUndefinedScale(
                        format::ScaleBytesOf(from.format, from.part), first - c.source, piece))
                  return std::unexpected(
                      Error{.rule = Rule::kQuantization,
                            .reason = "a block scale is NaN or outside its code (UE4M3 "
                                      "0x00-0x7E, E8M0 0x00-0xFE), which readers decode apart",
                            .file = f,
                            .kind = ItemKind::kByte,
                            .item = first + *bad});
              }
              if (!c.route) return Bad("copy route lacks its checked cursor");
              // Lazily load per-expert Mistral MXFP4 E8M0 scale bytes right
              // before consuming this cursor and release them on Finish() so
              // all 29,696 scale tensors (~2.9 GB) are never held at once.
              if (c.route->needs_mistral_mxfp4_scales()) {
                if (!from.mistral_mxfp4_scale_extent) {
                  return Bad("Mistral MXFP4 deferred cursor lacks scale extent", Rule::kConfig);
                }
                const Extent sext = *from.mistral_mxfp4_scale_extent;
                if (sext.file >= source.files.size() || source.files[sext.file].path.empty()) {
                  return Bad("Mistral MXFP4 scale shard path is unavailable", Rule::kIo);
                }
                FD& sfd = scale_fds[sext.file];
                if (!sfd.valid()) {
                  sfd = FD(::open(source.files[sext.file].path.c_str(), O_RDONLY | O_CLOEXEC));
                  if (!sfd.valid()) {
                    return Bad("cannot open shard for Mistral MXFP4 expert scales", Rule::kIo);
                  }
                }
                auto scales = std::make_shared<std::vector<std::uint8_t>>(
                    static_cast<std::size_t>(sext.bytes));
                std::size_t got = 0;
                while (got < scales->size()) {
                  const ssize_t n = ::pread(sfd.get(), scales->data() + got, scales->size() - got,
                                            static_cast<off_t>(sext.offset + got));
                  if (n < 0 && errno == EINTR) continue;
                  if (n <= 0) {
                    return Bad("short read loading Mistral MXFP4 expert scales", Rule::kIo);
                  }
                  got += static_cast<std::size_t>(n);
                }
                if (auto ok = c.route->SetMistralMxfp4Scales(std::move(scales)); !ok) return ok;
              }
              // Cursors that borrow no workspace (copies, a deinterleave's
              // two halves reading one source run) may interleave.
              if (c.route->borrows_workspace()) {
                base::Check(!active_cursor || *active_cursor == i,
                            "only one publication cursor may borrow the shared workspace");
                active_cursor = i;
              }
              if (auto ok = c.route->Consume(
                      first - c.source, piece,
                      [&](std::uint64_t offset,
                          std::span<const std::byte> payload) -> std::expected<void, Error> {
                        if (offset > UINT64_MAX - c.destination)
                          return Bad("publication scatter offset overflow", Rule::kBounds);
                        for (auto& rank : outputs)
                          if (auto ok = Scatter(rank,
                                                (options.topology || !rank.local.cuts.empty())
                                                    ? rank.local
                                                    : *layout,
                                                c.tensor, c.destination + offset, payload);
                              !ok)
                            return ok;
                        return std::expected<void, Error>{};
                      });
                  !ok)
                return ok;
            }
            if (c.route && c.route->Finish()) {
              c.route->ClearMistralMxfp4Scales();
              if (active_cursor && *active_cursor == i) active_cursor.reset();
              while (next_copy < layout->copies.size() && layout->copies[next_copy].route &&
                     layout->copies[next_copy].route->Finish()) {
                ++next_copy;
              }
            }
          }
          return {};
        },
        (!options.expected.empty() && options.expected[f]) ? options.expected[f]
                                                           : input.expected_sha256);
    if (!streamed) return std::unexpected(streamed.error());
    sources.emplace(input.name, O({{"bytes", N(input.bytes)},
                                   {"name", Q(input.name)},
                                   {"sha256", Q(base::ToHex(*streamed))}}));
    if (keep) {
      std::string name = input.name;
      if (gguf) {
        auto header = base::gguf::ParseMetadata(std::as_bytes(std::span(metadata)));
        if (!header || header->metadata_end > artifact::kMaxMetadataBytes)
          return Bad("GGUF metadata cannot be kept within artifact bounds", Rule::kBounds);
        metadata.resize(static_cast<std::size_t>(header->metadata_end));
        std::fill(metadata.begin() + 8, metadata.begin() + 16, '\0');
        metadata[4] = '\3';  // Kept metadata uses GGUF v3; v2 has the same parsed fields.
        name = input.name.substr(0, input.name.size() - gguf_ext) + ".kv.gguf";
      }
      if (metadata.size() > artifact::kMaxMetadataTotal - kept_bytes)
        return Bad("kept metadata total exceeds artifact cap", Rule::kBounds);
      kept_bytes += metadata.size();
      const std::string path = "meta/" + name;
      for (auto& rank : outputs)
        if (auto ok = Save(rank.cleanup.path / path, metadata); !ok)
          return std::unexpected(ok.error());
      files.emplace(path, FileJson(path, "source-metadata", metadata.size(), Hex(metadata)));
    }
  }

  for (const auto& copy : layout->copies)
    if (!copy.route || !copy.route->Finish())
      return Bad("a source stream left an output range unwritten");

  for (auto& semantic : layout->semantic)
    if (semantic.received != semantic.receipt->extent.bytes ||
        semantic.hash.Finish() != semantic.receipt->sha256)
      return Bad("semantic source bytes changed before publication", Rule::kConfig);
  // Every source, each generated part's whole file included, has streamed
  // against its parsed receipt: the derived bytes are the authenticated
  // content's.
  for (const auto& gen : plan.generated) {
    for (auto& rank : outputs)
      if (auto ok =
              Scatter(rank, (options.topology || !rank.local.cuts.empty()) ? rank.local : *layout,
                      gen.tensor, 0, gen.bytes);
          !ok)
        return std::unexpected(ok.error());
  }
  WriteResult result;
  for (auto& rank : outputs) {
    rank.fd = FD();
    auto view = plan;
    if (options.topology) view.rank_source = &rank.canonical;
    auto sealed = SealRank(view, options, requested, rank,
                           (options.topology || !rank.local.cuts.empty()) ? &rank.local : &*layout,
                           *layout, ranks, files, sources);
    // Each rank publishes independently. Once visible (even on a later
    // directory sync error), its tables must survive a subsequent failure.
    if (rank.cleanup.path.empty())
      for (const auto& ref : rank.local.external_tables)
        std::erase(pending.paths,
                   artifact::SharedExternalTablePath(options.store, ref.file_sha256));
    if (!sealed) return std::unexpected(sealed.error());
    result = *sealed;
    if (options.results && options.placement == "auto") options.results->push_back(result);
  }
  return result;
}

}  // namespace

std::expected<WriteResult, Error> PruneArtifact(const fs::path& source,
                                                const WriteOptions& options) {
  auto held = HeldLock(options.store, options.lock);
  if (!held) return std::unexpected(held.error());
  auto artifact = artifact::Artifact::Open(source);
  if (!artifact) return Bad("invalid flexible artifact", Rule::kConfig);
  auto input = OpenCheckpointFile(source / "manifest.json", 0);
  if (!input) return std::unexpected(input.error());
  auto manifest = ReadDocument(*input, artifact::kMaxManifestBytes, 0);
  if (!manifest) return std::unexpected(manifest.error());
  return PublishCells(source, *artifact, options, *manifest);
}
std::expected<StoreLock, Error> StoreLock::Acquire(const fs::path& store) {
  if (store.empty()) return Bad("invalid import store", Rule::kConfig);
  std::error_code error;
  if (auto ok = CreateImportDirectory(store, true); !ok) return std::unexpected(ok.error());
  const fs::path staging = store / ".staging";
  auto status = fs::symlink_status(staging, error);
  if (error && error != std::errc::no_such_file_or_directory)
    return Bad("cannot examine staging directory");
  if (fs::is_symlink(status)) return Bad("artifact staging must not be a symlink");
  if (auto ok = CreateImportDirectory(staging, false); !ok) return std::unexpected(ok.error());
  auto lock = platform::LockFile::Acquire(staging / "native-import.lock");
  if (!lock) return Bad("another import owns this store or its lock cannot be opened");
  if (auto recovered = RecoverInterruptedReplacements(store, staging); !recovered) {
    return std::unexpected(recovered.error());
  }
  SweepOrphanedStagingJobs(store, staging);
  return StoreLock(store, std::move(*lock));
}

std::expected<publication_detail::PlacementSummary, Error> publication_detail::InspectPlacement(
    const NormalizedPlan& plan, std::uint64_t metadata_bytes) {
  auto layout = Place({.checkpoint = plan.source(),
                       .canonical_source = plan.canonical(),
                       .model_spec = plan.spec(),
                       .payload = plan.cost().payload_bytes,
                       .copy = plan.is_indexed() ? nullptr : &plan,
                       .parts = plan.is_indexed() ? &plan.parts() : nullptr,
                       .bindings = plan.bindings(),
                       .semantic = plan.semantic(),
                       .planned_folds = plan.planned_folds(),
                       .source_folds = plan.applied_folds(),
                       .generated = plan.generated(),
                       .groups = plan.groups(),
                       .mapping_architecture = plan.mapping_architecture(),
                       .mapping_version = plan.architecture_version()},
                      metadata_bytes);
  if (!layout) return std::unexpected(layout.error());
  PlacementSummary out{.metadata_bytes = layout->metadata_bytes,
                       .copies = layout->copies.size(),
                       .destinations = layout->destinations.size()};
  for (const auto& group : layout->groups) {
    out.tables += group.kind == "table";
    out.globals += group.kind == "global";
    out.layers += group.kind == "layer";
    out.heads += group.kind == "head";
    out.expert_groups += group.kind == "expert";
    if (group.kind == "table")
      for (const auto& member : group.members)
        out.row_tables += RowTable(member.format, plan.canonical().tensors[member.tensor].part);
  }
  return out;
}

std::expected<WriteResult, Error> WriteArtifact(const NormalizedPlan& plan,
                                                const WriteOptions& options) {
  if (plan.has_options() && options.options != plan.options())
    return Bad("drafter publication options differ from its plan's", Rule::kConfig);
  return Publish({.checkpoint = plan.source(),
                  .canonical_source = plan.canonical(),
                  .model_spec = plan.spec(),
                  .payload = plan.cost().payload_bytes,
                  .copy = plan.is_indexed() ? nullptr : &plan,
                  .parts = plan.is_indexed() ? &plan.parts() : nullptr,
                  .bindings = plan.bindings(),
                  .semantic = plan.semantic(),
                  .planned_folds = plan.planned_folds(),
                  .source_folds = plan.applied_folds(),
                  .generated = plan.generated(),
                  .groups = plan.groups(),
                  .mapping_architecture = plan.mapping_architecture(),
                  .mapping_version = plan.architecture_version()},
                 options);
}
std::expected<WriteResult, Error> WriteArtifact(const ComponentPlan& plan,
                                                const WriteOptions& options) {
  return publication_detail::WriteCells(plan, options, {});
}
std::expected<WriteResult, Error> publication_detail::WriteCells(
    const ComponentPlan& plan, const WriteOptions& options,
    std::span<const planner::PlacementPin> pins) {
  return Publish({.checkpoint = plan.checkpoint,
                  .canonical_source = plan.canonical,
                  .model_spec = plan.spec,
                  .payload = plan.payload_bytes,
                  .copy_routes = plan.routes,
                  .planned_folds = plan.folds,
                  .groups = plan.groups,
                  .mapping_architecture = plan.mapping_architecture,
                  .mapping_version = plan.mapping_version},
                 options, pins);
}

std::expected<WriteResult, Error> publication_detail::WriteIndexed(
    const IndexedPartPlan& parts, const spec::Source& source, const spec::ModelSpec& model,
    std::uint64_t payload, std::span<const NormalizedPartBinding> bindings,
    std::span<const SemanticReceipt> semantic, std::span<const PlannedPartFold> folds,
    std::span<const GeneratedPart> generated, const WriteOptions& options) {
  return Publish({.checkpoint = parts.source(),
                  .canonical_source = source,
                  .model_spec = model,
                  .payload = payload,
                  .parts = &parts,
                  .bindings = bindings,
                  .semantic = semantic,
                  .planned_folds = folds,
                  .generated = generated},
                 options);
}

std::expected<void, Error> ValidateCompositionFiles(std::span<const SourceFile> files) {
  if (files.size() > 256) return Bad("too many kept composition files", Rule::kBounds);
  std::set<std::string_view> names;
  std::uint64_t total = 0;
  for (const auto& file : files) {
    if (!artifact::schema::IsKeptName(file.name) || !names.insert(file.name).second)
      return Bad("invalid or duplicate metadata path in composition", Rule::kConfig);
    if (file.bytes > artifact::kMaxMetadataBytes ||
        file.bytes > artifact::kMaxMetadataTotal - total)
      return Bad("composition metadata exceeds its cap", Rule::kBounds);
    total += file.bytes;
  }
  return {};
}

std::expected<WriteResult, Error> WriteComposition(const CompositionWriteOptions& options) {
  if (options.store.empty() || !SafeName(options.build) || options.architecture.empty() ||
      options.components.empty() || options.components.size() > artifact::kMaxComponents) {
    return Bad("invalid composition write options", Rule::kConfig);
  }
  if (auto valid = ValidateCompositionFiles(options.files); !valid)
    return std::unexpected(valid.error());
  const bool scoped =
      std::ranges::any_of(options.files, [](const auto& f) { return f.name.contains('/'); });
  if (!options.expected.empty() && options.expected.size() != options.files.size()) {
    return Bad("expected identities count disagrees with composition files", Rule::kConfig);
  }
  for (std::size_t i = 0; i < options.components.size(); ++i) {
    const auto& c = options.components[i];
    if (c.role.empty() || c.role.size() > 64 || c.artifact.size() != 64 || c.architecture.empty()) {
      return Bad("invalid component descriptor in composition", Rule::kConfig);
    }
    if (i > 0 && options.components[i - 1].role >= c.role) {
      return Bad("components must be sorted uniquely by role in composition", Rule::kConfig);
    }
  }

  std::error_code error;
  auto held = HeldLock(options.store, options.lock);
  if (!held) return std::unexpected(held.error());
  if (options.check_free_space) {
    std::uint64_t required_bytes = 0;
    for (const auto& file : options.files) required_bytes += file.bytes;
    if (auto space = CheckImportSpace(options.store, required_bytes, options.space_reserve_bytes);
        !space) {
      return std::unexpected(space.error());
    }
  }
  const fs::path staging = options.store / ".staging";
  std::array<std::byte, 32> random{};
  if (!platform::FillRandom(random)) return Bad("cannot generate a private staging name");
  const fs::path job = staging / ("job-" + base::ToHex(base::Sha256().Update(random).Finish()));
  if (::mkdir(job.c_str(), 0700) != 0) return Bad("cannot create private staging directory");
  Cleanup cleanup{job};
  if (::chmod(job.c_str(), 0700) != 0) return Bad("cannot protect staging directory");
  if (!options.files.empty()) {
    if (auto ok = CreateImportDirectory(job / "meta", false); !ok)
      return std::unexpected(ok.error());
  }

  struct KeptFileEntry {
    std::string name;
    std::uint64_t bytes = 0;
    std::string sha256;
  };
  std::vector<KeptFileEntry> kept_entries;
  std::set<fs::path> metadata_dirs;
  for (std::size_t f = 0; f < options.files.size(); ++f) {
    const auto& file = options.files[f];
    const std::string& name = file.name;
    const fs::path out_path = job / "meta" / name;
    if (auto ok = CreateImportDirectory(out_path.parent_path(), false); !ok)
      return std::unexpected(ok.error());
    metadata_dirs.insert(out_path.parent_path());
    auto out = Create(out_path);
    if (!out) return std::unexpected(out.error());
    const auto digest = StreamSource(
        file, f,
        [&](std::uint64_t at, std::span<const std::byte> chunk) {
          return Write(out->get(), at, chunk);
        },
        (!options.expected.empty() && options.expected[f]) ? options.expected[f]
                                                           : file.expected_sha256);
    if (!digest) return std::unexpected(digest.error());
    if (::fsync(out->get()) != 0) return Bad("cannot sync metadata file");
    kept_entries.push_back({.name = name, .bytes = file.bytes, .sha256 = base::ToHex(*digest)});
  }
  for (const auto& directory : metadata_dirs) {
    if (auto ok = Sync(directory); !ok) return std::unexpected(ok.error());
  }
  std::ranges::sort(kept_entries, {}, &KeptFileEntry::name);

  // spec.json, listed last (its path sorts after every meta/ one).
  if (options.spec) {
    if (auto valid = spec::Validate(*options.spec); !valid)
      return Bad("composition spec is not valid", Rule::kConfig);
    for (const auto& stage : options.spec->stages)
      if (stage.artifact >= options.components.size())
        return Bad("composition spec names a component it does not have", Rule::kConfig);
    const auto json = spec::ToJson(*options.spec);
    if (json.size() > artifact::kMaxSpecBytes)
      return Bad("composition spec exceeds its cap", Rule::kBounds);
    if (auto ok = Save(job / "spec.json", json); !ok) return std::unexpected(ok.error());
  }
  std::vector<std::string> comp_jsons;
  comp_jsons.reserve(options.components.size());
  for (const auto& c : options.components) {
    comp_jsons.push_back(
        O({{"architecture", Q(c.architecture)}, {"artifact", Q(c.artifact)}, {"role", Q(c.role)}}));
  }
  std::vector<std::string> source_jsons;
  std::vector<std::string> file_jsons;
  for (const auto& k : kept_entries) {
    source_jsons.push_back(
        O({{"bytes", N(k.bytes)}, {"name", Q(k.name)}, {"sha256", Q(k.sha256)}}));
    file_jsons.push_back(O({{"bytes", N(k.bytes)},
                            {"path", Q("meta/" + k.name)},
                            {"role", Q("source-metadata")},
                            {"sha256", Q(k.sha256)}}));
  }
  if (options.spec) {
    const auto json = spec::ToJson(*options.spec);
    file_jsons.push_back(FileJson("spec.json", "spec", json.size(), Hex(json)));
  }
  std::map<std::string, std::string> importer{{"build", Q(options.build)},
                                              {"name", Q("llmp-import")},
                                              {"options_sha256", Q(Hex(""))},
                                              {"version", Q("1")}};
  if (!options.variant.empty()) {
    if (!artifact::schema::IsName(options.variant))
      return Bad("an import variant tag is not a plain name", Rule::kConfig);
    importer.emplace("variant", Q(options.variant));
  }
  const auto manifest = O({{"components", A(comp_jsons)},
                           {"experimental", "true"},
                           {"files", A(file_jsons)},
                           {"format", Q("llmp-composition")},
                           {"format_version", scoped ? "2" : "1"},
                           {"importer", O(importer)},
                           {"model", O({{"architecture", Q(options.architecture)}})},
                           {"source", A(source_jsons)}}) +
                        '\n';
  if (manifest.size() > artifact::kMaxManifestBytes) {
    return Bad("composition manifest exceeds its cap", Rule::kBounds);
  }
  if (auto ok = Save(job / "manifest.json", manifest); !ok) return std::unexpected(ok.error());
  const auto identity = artifact::json::Parse(manifest, true);
  if (!identity || !identity->canonical()) return Bad("invalid canonical manifest", Rule::kConfig);
  const auto stable = artifact::StableId(identity->root());
  if (!stable) return Bad("the composition manifest has no identity", Rule::kConfig);
  const std::string& id = *stable;
  const std::string content = artifact::ContentDigestHex(identity->root());
  if (auto ok = Save(job / std::string(artifact::kContentRecord), artifact::ContentRecord(content));
      !ok)
    return std::unexpected(ok.error());

  auto opened = artifact::OpenComposition(job, id, content);
  if (!opened) return Bad("the produced composition failed verification", Rule::kConfig);
  if (options.spec) {
    const auto stored = opened->spec_json();
    auto parsed = stored ? spec::FromJson(*stored)
                         : std::expected<spec::ModelSpec, std::string>(std::unexpected("none"));
    if (!parsed || *parsed != *options.spec)
      return Bad("the produced composition has an invalid spec", Rule::kConfig);
  }

  if (!options.files.empty()) {
    if (auto ok = Sync(job / "meta"); !ok) return std::unexpected(ok.error());
  }
  if (auto ok = Sync(job); !ok) return std::unexpected(ok.error());

  const auto same = [&](const fs::path& existing) {
    return artifact::OpenComposition(existing, id, content).has_value();
  };
  std::vector<std::string> referenced;
  referenced.reserve(options.components.size());
  for (const auto& c : options.components) {
    referenced.push_back(c.artifact);
  }
  return PublishStaged(options.store, staging, cleanup, id, content, same, "composition",
                       options.publish_grant, referenced);
}
}  // namespace llmp::import
