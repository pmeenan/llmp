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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <format>
#include <limits>
#include <queue>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>

#include "artifact/artifact.h"
#include "artifact/composition.h"
#include "artifact/schema.h"
#include "base/json.h"
#include "import/archive_input.h"
#include "import/checkpoint.h"
#include "import/files.h"
#include "import/reader.h"
#include "import/writer.h"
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
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' ||
           c == '_';
  });
}

bool IsValidArtifactId(std::string_view id) {
  if (id.size() != 64) return false;
  return std::ranges::all_of(
      id, [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
}

bool HasControlOrWhitespace(std::string_view s) {
  return std::ranges::any_of(s, [](char ch) {
    const auto c = static_cast<unsigned char>(ch);
    return c <= 0x20 || c == 0x7F;
  });
}

bool HasControl(std::string_view s) {
  return std::ranges::any_of(s, [](char ch) {
    const auto c = static_cast<unsigned char>(ch);
    return c < 0x20 || c == 0x7F;
  });
}

bool IsValidInstallRepoSpec(std::string_view spec) {
  if (spec.empty() || spec.size() > 256 || spec.front() == '-') return false;
  if (HasControlOrWhitespace(spec)) return false;
  if (spec.find('\\') != std::string_view::npos || spec.find('?') != std::string_view::npos ||
      spec.find('#') != std::string_view::npos) {
    return false;
  }
  std::string_view repo_part = spec;
  if (const std::size_t at = spec.find('@'); at != std::string_view::npos) {
    const std::string_view rev = spec.substr(at + 1);
    if (rev.empty() || rev.find('/') != std::string_view::npos ||
        rev.find('@') != std::string_view::npos || rev == "." || rev == ".." ||
        rev.find("..") != std::string_view::npos) {
      return false;
    }
    repo_part = spec.substr(0, at);
  }
  const std::size_t slash = repo_part.find('/');
  if (slash == std::string_view::npos || slash == 0 || slash + 1 >= repo_part.size()) return false;
  if (repo_part.find('/', slash + 1) != std::string_view::npos) return false;
  const std::string_view org = repo_part.substr(0, slash);
  const std::string_view repo = repo_part.substr(slash + 1);
  if (org == "." || org == ".." || repo == "." || repo == "..") return false;
  if (org.find(':') != std::string_view::npos || repo.find(':') != std::string_view::npos) {
    return false;
  }
  return true;
}

std::atomic<bool> g_dir_sync_hook_active{false};
std::mutex g_dir_sync_hook_mu;
detail::DirSyncHook g_dir_sync_hook;

std::expected<void, std::string> SyncDirectory(const std::filesystem::path& dir) {
  if (g_dir_sync_hook_active.load(std::memory_order_acquire)) {
    detail::DirSyncHook hook;
    {
      std::lock_guard<std::mutex> lock(g_dir_sync_hook_mu);
      hook = g_dir_sync_hook;
    }
    if (hook) {
      if (auto injected = hook(dir); injected) {
        return std::unexpected(std::move(*injected));
      }
    }
  }
  int dfd = -1;
  do {
    dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  } while (dfd < 0 && errno == EINTR);
  if (dfd < 0) {
    const int err = errno;
    return std::unexpected(
        std::format("cannot open directory '{}' for fsync: {}", dir.string(), std::strerror(err)));
  }
  while (::fsync(dfd) != 0) {
    if (errno == EINTR) continue;
    const int err = errno;
    (void)::close(dfd);
    return std::unexpected(
        std::format("fsync failed on directory '{}': {}", dir.string(), std::strerror(err)));
  }
  if (::close(dfd) != 0) {
    const int err = errno;
    return std::unexpected(
        std::format("close failed on directory '{}': {}", dir.string(), std::strerror(err)));
  }
  return {};
}

std::expected<void, std::string> AtomicWriteFile(const std::filesystem::path& path,
                                                 std::string_view content) {
  const std::filesystem::path parent_dir =
      path.parent_path().empty() ? std::filesystem::path(".") : path.parent_path();
  std::error_code ec;
  std::filesystem::create_directories(parent_dir, ec);
  if (ec) {
    return std::unexpected(
        std::format("cannot create directory '{}': {}", parent_dir.string(), ec.message()));
  }
  const std::filesystem::path tmp =
      parent_dir / (path.filename().string() + ".tmp." + RandomHex12());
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
      (void)::close(fd);
      std::filesystem::remove(tmp, ec);
      return std::unexpected(
          std::format("write failed on '{}': {}", tmp.string(), std::strerror(err)));
    }
    off += static_cast<std::size_t>(n);
  }
  while (::fsync(fd) != 0) {
    if (errno == EINTR) continue;
    const int err = errno;
    (void)::close(fd);
    std::filesystem::remove(tmp, ec);
    return std::unexpected(
        std::format("fsync failed on '{}': {}", tmp.string(), std::strerror(err)));
  }
  if (::close(fd) != 0) {
    const int err = errno;
    std::filesystem::remove(tmp, ec);
    return std::unexpected(
        std::format("close failed on '{}': {}", tmp.string(), std::strerror(err)));
  }
  if (::rename(tmp.c_str(), path.c_str()) != 0) {
    const int err = errno;
    std::filesystem::remove(tmp, ec);
    return std::unexpected(std::format("rename '{}' -> '{}' failed: {}", tmp.string(),
                                       path.string(), std::strerror(err)));
  }
  if (auto synced = SyncDirectory(parent_dir); !synced) {
    return std::unexpected(synced.error());
  }
  return {};
}

constexpr std::string_view kRemovalGenerationsFilename = "removal_generations.json";

std::string SerializeRemovalGenerations(
    const std::map<std::string, std::uint64_t, std::less<>>& gens) {
  std::ostringstream out;
  out << '{';
  bool first = true;
  for (const auto& [id, gen] : gens) {
    if (!first) out << ',';
    first = false;
    out << JsonEscape(id) << ':' << gen;
  }
  out << "}\n";
  return out.str();
}

std::expected<void, std::string> LoadRemovalGenerationsFromFile(
    const std::filesystem::path& path, std::map<std::string, std::uint64_t, std::less<>>& out,
    std::uint64_t& next_generation) {
  if (path.empty()) return {};
  std::error_code ec;
  const auto st = std::filesystem::symlink_status(path, ec);
  if (ec == std::errc::no_such_file_or_directory) {
    return {};
  }
  if (ec) {
    return std::unexpected(
        std::format("cannot inspect removal generations '{}': {}", path.string(), ec.message()));
  }
  if (std::filesystem::is_symlink(st) || !std::filesystem::is_regular_file(st)) {
    return std::unexpected(
        std::format("removal generations '{}' is not a regular file", path.string()));
  }
  auto text = platform::ReadSmallFile(path, std::size_t{4} << 20U);
  if (!text) {
    return std::unexpected(std::format("cannot read removal generations '{}': {}", path.string(),
                                       text.error().message()));
  }
  auto doc = base::json::Parse(*text);
  if (!doc || !doc->root().is_object()) {
    return std::unexpected(std::format("corrupt removal generations '{}'", path.string()));
  }
  const base::json::Value& root = doc->root();
  for (std::size_t i = 0; i < root.size(); ++i) {
    const std::string_view key = root.key(i);
    const auto val = root.member(i).uint64();
    if (key.empty() || !val) continue;
    auto& slot = out[std::string(key)];
    if (*val > slot) slot = *val;
    if (*val >= next_generation) {
      next_generation = *val < std::numeric_limits<std::uint64_t>::max() ? *val + 1 : *val;
    }
  }
  return {};
}

// Reconciles any interrupted fallback replacement (`replace-backup-*`) left in
// `<installed_store>/.staging` by acquiring and immediately releasing
// `StoreLock`. Best-effort when another active import holds `StoreLock` (that
// importer already reconciled orphaned backups on lock acquisition).
void ReconcileInterruptedReplacementsIfPresent(const std::filesystem::path& installed_store) {
  (void)ReconcileStoreBeforeStartup(installed_store);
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

void ExtractCompositionComponentIds(const base::json::Value& root, std::vector<std::string>& out) {
  if (!root.is_object()) return;
  auto collect_array = [&](std::string_view key) {
    const auto arr = root.find(key);
    if (!arr || !arr->is_array()) return;
    for (std::size_t i = 0; i < arr->size(); ++i) {
      const auto item = arr->at(i);
      if (!item.is_object()) continue;
      for (const std::string_view field : {"artifact", "id"}) {
        if (const auto val = item.find(field);
            val && val->is_string() && IsValidArtifactId(val->string())) {
          out.emplace_back(val->string());
        }
      }
    }
  };
  collect_array("components");
  collect_array("stages");
}

void RecordParentArchiveImportEvent(const std::filesystem::path& source_target,
                                    const std::filesystem::path& installed_dir,
                                    std::string_view artifact_id) {
  if (artifact_id.empty()) return;
  auto archive = import::FindArchiveInput(source_target);
  if (!archive) {
    std::fprintf(stderr, "llmp management: warning: archive lookup failed for '%s': %s\n",
                 source_target.c_str(), archive.error().ToString().c_str());
    return;
  }
  if (!*archive || (*archive)->root.empty()) return;

  auto selected = import::SelectArchiveSource(**archive, source_target);
  if (!selected) {
    std::fprintf(stderr, "llmp management: warning: archive source selection failed for '%s': %s\n",
                 source_target.c_str(), selected.error().ToString().c_str());
    return;
  }
  std::filesystem::path ckpt_path = *selected;
  if (ckpt_path.extension() == ".safetensors") {
    ckpt_path = ckpt_path.parent_path();
  }
  auto checkpoint = import::ReadCheckpoint(ckpt_path);
  if (!checkpoint) {
    std::fprintf(stderr, "llmp management: warning: archive checkpoint read failed for '%s': %s\n",
                 ckpt_path.c_str(), checkpoint.error().ToString().c_str());
    return;
  }

  const std::filesystem::path art_path = installed_dir / artifact_id;
  std::expected<void, import::Error> recorded;
  if (auto opened = artifact::Artifact::Open(art_path); opened) {
    recorded = import::RecordArchiveImport(**archive, *checkpoint, *opened);
  } else if (auto comp = artifact::OpenComposition(art_path); comp) {
    if (!checkpoint->components.empty()) {
      recorded = import::RecordArchiveImport(**archive, *checkpoint, *comp);
    } else {
      // Single-checkpoint multi-stage compositions (Whisper, Kokoro, Breeze)
      // group weight files under `components` and list only kept composition
      // files in `files`, matching `src/cli/import.cc`.
      import::Checkpoint catalog_source{};
      for (const auto& src : comp->sources()) {
        const std::filesystem::path src_path = ckpt_path / src.name;
        if (import::ResolvesInside(ckpt_path, src_path)) {
          catalog_source.files.push_back({
              .name = src.name,
              .path = src_path,
              .bytes = src.bytes.value(),
          });
        }
      }
      import::Checkpoint weights_part{};
      weights_part.files = checkpoint->files;
      catalog_source.components.push_back(std::move(weights_part));
      if (checkpoint->architecture == "breeze") {
        const std::filesystem::path codec_dir = ckpt_path / "audio_tokenizer";
        if (import::ResolvesInside((*archive)->revision, codec_dir)) {
          if (auto codec_source = import::SelectArchiveSource(**archive, codec_dir); codec_source) {
            if (auto codec_ckpt = import::ReadCheckpoint(*codec_source); codec_ckpt) {
              std::error_code ec;
              const bool in_variant = std::ranges::any_of(codec_ckpt->files, [&](const auto& f) {
                const auto resolved = std::filesystem::canonical(f.path, ec);
                if (ec) return false;
                const auto rel = resolved.lexically_relative((*archive)->revision).generic_string();
                return rel.ends_with(".safetensors") &&
                       std::ranges::any_of((*archive)->variants, [&](const auto& v) {
                         return std::ranges::contains(v.files, rel);
                       });
              });
              if (in_variant) catalog_source.components.push_back(std::move(*codec_ckpt));
            }
          }
        }
      }
      recorded = import::RecordArchiveImport(**archive, catalog_source, *comp);
    }
  } else {
    std::fprintf(
        stderr,
        "llmp management: warning: published artifact '%.*s' could not reopen for catalog event\n",
        static_cast<int>(artifact_id.size()), artifact_id.data());
    return;
  }
  if (!recorded) {
    std::fprintf(stderr,
                 "llmp management: warning: archive catalog import event failed for '%.*s': %s\n",
                 static_cast<int>(artifact_id.size()), artifact_id.data(),
                 recorded.error().ToString().c_str());
  }
}

}  // namespace

namespace detail {

void SetDirSyncHookForTesting(DirSyncHook hook) {
  std::lock_guard<std::mutex> lock(g_dir_sync_hook_mu);
  g_dir_sync_hook = std::move(hook);
  g_dir_sync_hook_active.store(static_cast<bool>(g_dir_sync_hook), std::memory_order_release);
}

}  // namespace detail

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
  out << "{\"args\":[";
  for (std::size_t i = 0; i < rec.args.size(); ++i) {
    if (i > 0) out << ',';
    out << JsonEscape(rec.args[i]);
  }
  out << "],\"cgroup_path\":" << JsonEscape(rec.cgroup_path)
      << ",\"completed_at\":" << JsonEscape(rec.completed_at)
      << ",\"conflict_key\":" << JsonEscape(rec.conflict_key)
      << ",\"created_at\":" << JsonEscape(rec.created_at) << ",\"error\":" << JsonEscape(rec.error)
      << ",\"granted_artifact_ids\":[";
  for (std::size_t i = 0; i < rec.granted_artifact_ids.size(); ++i) {
    if (i > 0) out << ',';
    out << JsonEscape(rec.granted_artifact_ids[i]);
  }
  out << "],\"id\":" << JsonEscape(rec.id) << ",\"install_generation\":" << rec.install_generation
      << ",\"kind\":" << JsonEscape(rec.kind) << ",\"leased_artifact_ids\":[";
  for (std::size_t i = 0; i < rec.leased_artifact_ids.size(); ++i) {
    if (i > 0) out << ',';
    out << JsonEscape(rec.leased_artifact_ids[i]);
  }
  out << "],\"lock_file\":" << JsonEscape(rec.lock_file)
      << ",\"progress\":{\"bytes_done\":" << rec.progress.bytes_done
      << ",\"bytes_total\":" << rec.progress.bytes_total
      << ",\"phase\":" << JsonEscape(rec.progress.phase) << "}"
      << ",\"publication_granted\":" << (rec.publication_granted ? "true" : "false")
      << ",\"result_artifact_id\":" << JsonEscape(rec.result_artifact_id)
      << ",\"retries\":" << rec.retries << ",\"status\":" << JsonEscape(ToString(rec.status))
      << ",\"submit_generation\":" << rec.submit_generation
      << ",\"target\":" << JsonEscape(rec.target)
      << ",\"updated_at\":" << JsonEscape(rec.updated_at) << "}\n";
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
  if (const auto args = root.find("args"); args && args->is_array()) {
    for (std::size_t i = 0; i < args->size(); ++i) {
      if (const auto elem = args->at(i); elem.is_string()) {
        rec.args.emplace_back(elem.string());
      }
    }
  }
  rec.conflict_key = get_str("conflict_key");
  if (const auto gen = root.find("install_generation"); gen) {
    if (const auto v = gen->uint64()) rec.install_generation = *v;
  }
  if (const auto sgen = root.find("submit_generation"); sgen) {
    if (const auto v = sgen->uint64()) rec.submit_generation = *v;
  }
  if (const auto granted = root.find("granted_artifact_ids"); granted && granted->is_array()) {
    for (std::size_t i = 0; i < granted->size(); ++i) {
      if (const auto elem = granted->at(i); elem.is_string()) {
        rec.granted_artifact_ids.emplace_back(elem.string());
      }
    }
  }
  if (const auto leased = root.find("leased_artifact_ids"); leased && leased->is_array()) {
    for (std::size_t i = 0; i < leased->size(); ++i) {
      if (const auto elem = leased->at(i); elem.is_string()) {
        rec.leased_artifact_ids.emplace_back(elem.string());
      }
    }
  }
  if (const auto retries = root.find("retries"); retries) {
    if (const auto v = retries->uint64()) rec.retries = static_cast<std::uint32_t>(*v);
  }
  rec.created_at = get_str("created_at");
  rec.updated_at = get_str("updated_at");
  rec.completed_at = get_str("completed_at");
  rec.error = get_str("error");
  rec.result_artifact_id = get_str("result_artifact_id");
  if (const auto pg = root.find("publication_granted"); pg && pg->is_bool()) {
    rec.publication_granted = pg->boolean();
  }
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
    return std::unexpected(std::format("artifact '{}' is draining for removal", artifact_id));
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
    return std::unexpected(
        std::format("timed out waiting for quiescence on artifact '{}' ({} active lease(s) remain)",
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

std::uint64_t ArtifactLeaseTracker::NextGeneration() {
  std::lock_guard<std::mutex> lock(mu_);
  return next_generation_++;
}

void ArtifactLeaseTracker::EnsureGenerationAtLeast(std::uint64_t min_gen) {
  std::lock_guard<std::mutex> lock(mu_);
  if (next_generation_ < min_gen) {
    next_generation_ = min_gen;
  }
}

std::expected<void, std::string> ArtifactLeaseTracker::AttachRemovalGenerationFile(
    const std::filesystem::path& path) {
  std::lock_guard<std::mutex> lock(mu_);
  removal_generation_file_ = path;
  return LoadRemovalGenerationsFromFile(removal_generation_file_, removal_generation_,
                                        next_generation_);
}

std::expected<ArtifactLeaseTracker::RemovalRollback, std::string>
ArtifactLeaseTracker::RecordRemovalDurable(std::string_view artifact_id) {
  std::lock_guard<std::mutex> lock(mu_);
  const std::string key(artifact_id);
  const std::uint64_t prev_next_generation = next_generation_;
  const auto prev_it = removal_generation_.find(key);
  const bool had_prev = prev_it != removal_generation_.end();
  const std::uint64_t prev_gen = had_prev ? prev_it->second : 0;

  const std::uint64_t gen = next_generation_++;
  removal_generation_[key] = gen;
  if (!removal_generation_file_.empty()) {
    if (auto saved = AtomicWriteFile(removal_generation_file_,
                                     SerializeRemovalGenerations(removal_generation_));
        !saved) {
      next_generation_ = prev_next_generation;
      if (had_prev) {
        removal_generation_[key] = prev_gen;
      } else {
        removal_generation_.erase(key);
      }
      return std::unexpected(saved.error());
    }
  }
  return RemovalRollback{
      .artifact_id = key,
      .recorded_generation = gen,
      .prev_next_generation = prev_next_generation,
      .had_prev = had_prev,
      .prev_gen = prev_gen,
  };
}

std::expected<void, std::string> ArtifactLeaseTracker::RollbackRemovalDurable(
    const RemovalRollback& rollback) {
  std::lock_guard<std::mutex> lock(mu_);
  const auto it = removal_generation_.find(rollback.artifact_id);
  if (it == removal_generation_.end() || it->second != rollback.recorded_generation) {
    return {};
  }
  const std::uint64_t saved_next_generation = next_generation_;
  if (rollback.had_prev) {
    it->second = rollback.prev_gen;
  } else {
    removal_generation_.erase(it);
  }
  if (next_generation_ == rollback.recorded_generation + 1) {
    next_generation_ = rollback.prev_next_generation;
  }
  if (!removal_generation_file_.empty()) {
    if (auto saved = AtomicWriteFile(removal_generation_file_,
                                     SerializeRemovalGenerations(removal_generation_));
        !saved) {
      removal_generation_[rollback.artifact_id] = rollback.recorded_generation;
      next_generation_ = saved_next_generation;
      return std::unexpected(saved.error());
    }
  }
  return {};
}

std::uint64_t ArtifactLeaseTracker::RecordRemoval(std::string_view artifact_id) {
  if (auto recorded = RecordRemovalDurable(artifact_id); recorded) {
    return recorded->recorded_generation;
  }
  return RemovalGeneration(artifact_id);
}

std::uint64_t ArtifactLeaseTracker::RemovalGeneration(std::string_view artifact_id) const {
  std::lock_guard<std::mutex> lock(mu_);
  const auto it = removal_generation_.find(artifact_id);
  return it == removal_generation_.end() ? 0 : it->second;
}

std::size_t ArtifactLeaseTracker::ActiveLeases(std::string_view artifact_id) const {
  std::lock_guard<std::mutex> lock(mu_);
  const auto it = active_.find(artifact_id);
  return it == active_.end() ? 0 : it->second;
}

std::string CgroupAttemptName(std::string_view job_id, std::uint32_t retries) {
  return std::format("{}-a{}", job_id, retries + 1);
}

std::expected<std::optional<std::string>, std::string> FindDependentArtifact(
    const std::filesystem::path& installed_store, std::string_view artifact_id) {
  std::error_code ec;
  const auto store_st = std::filesystem::status(installed_store, ec);
  if (ec == std::errc::no_such_file_or_directory) {
    return std::optional<std::string>{std::nullopt};
  }
  if (ec) {
    return std::unexpected(std::format("cannot inspect installed store '{}': {}",
                                       installed_store.string(), ec.message()));
  }
  if (!std::filesystem::is_directory(store_st)) {
    return std::unexpected(
        std::format("installed store '{}' is not a directory", installed_store.string()));
  }

  std::error_code iter_ec;
  const std::filesystem::directory_iterator end;
  for (std::filesystem::directory_iterator it(installed_store, iter_ec); !iter_ec && it != end;
       it.increment(iter_ec)) {
    const std::filesystem::path entry_path = it->path();
    const std::string other_id = entry_path.filename().string();
    if (other_id == artifact_id || other_id.starts_with('.')) continue;
    std::error_code entry_ec;
    const auto entry_st = std::filesystem::symlink_status(entry_path, entry_ec);
    if (entry_ec) {
      return std::unexpected(
          std::format("cannot stat store entry '{}': {}", entry_path.string(), entry_ec.message()));
    }
    if (std::filesystem::is_symlink(entry_st)) {
      return std::unexpected(std::format("store entry '{}' is a symlink", entry_path.string()));
    }
    if (!std::filesystem::is_directory(entry_st)) {
      continue;
    }

    bool found_manifest = false;
    for (const char* manifest_name : {"manifest.json", "composition.json"}) {
      const std::filesystem::path mp = entry_path / manifest_name;
      std::error_code probe_ec;
      const auto mst = std::filesystem::symlink_status(mp, probe_ec);
      if (probe_ec == std::errc::no_such_file_or_directory) {
        continue;
      }
      if (probe_ec) {
        return std::unexpected(
            std::format("cannot inspect manifest '{}': {}", mp.string(), probe_ec.message()));
      }
      if (std::filesystem::is_symlink(mst) || !std::filesystem::is_regular_file(mst)) {
        return std::unexpected(std::format("manifest '{}' is not a regular file", mp.string()));
      }
      found_manifest = true;
      auto text = platform::ReadSmallFile(mp, std::size_t{4} << 20U);
      if (!text) {
        return std::unexpected(
            std::format("cannot read manifest '{}': {}", mp.string(), text.error().message()));
      }
      auto doc = base::json::Parse(*text);
      if (!doc) {
        return std::unexpected(
            std::format("corrupt manifest '{}': {}", mp.string(), doc.error().ToString()));
      }
      if (JsonValueReferencesArtifact(doc->root(), artifact_id)) {
        return std::optional<std::string>(other_id);
      }
    }
    if (IsValidArtifactId(other_id) && !found_manifest) {
      return std::unexpected(std::format(
          "installed artifact '{}' is missing both manifest.json and composition.json", other_id));
    }
  }
  if (iter_ec) {
    return std::unexpected(std::format("failed scanning installed store '{}': {}",
                                       installed_store.string(), iter_ec.message()));
  }
  return std::optional<std::string>{std::nullopt};
}

std::expected<void, std::string> RemoveArtifactQuiesced(
    const std::filesystem::path& installed_store, std::string_view artifact_id,
    ArtifactLeaseTracker& leases, std::chrono::milliseconds quiescence_timeout) {
  if (!IsValidArtifactId(artifact_id)) {
    return std::unexpected(std::format("invalid artifact ID '{}'", artifact_id));
  }

  std::error_code ec;
  const auto store_st = std::filesystem::symlink_status(installed_store, ec);
  if (ec == std::errc::no_such_file_or_directory) {
    return std::unexpected(std::format("artifact '{}' not found in store", artifact_id));
  }
  if (ec || std::filesystem::is_symlink(store_st) || !std::filesystem::is_directory(store_st)) {
    return std::unexpected(
        std::format("cannot inspect installed store '{}'", installed_store.string()));
  }

  const std::filesystem::path target = installed_store / artifact_id;
  const std::filesystem::path staging = installed_store / ".staging";
  {
    std::error_code tgt_ec;
    std::error_code stg_ec;
    const auto tgt_st = std::filesystem::symlink_status(target, tgt_ec);
    (void)std::filesystem::symlink_status(staging, stg_ec);
    const bool target_absent = tgt_ec == std::errc::no_such_file_or_directory;
    const bool staging_absent = stg_ec == std::errc::no_such_file_or_directory;
    if (target_absent && staging_absent) {
      return std::unexpected(std::format("artifact '{}' not found in store", artifact_id));
    }
    if (!tgt_ec &&
        (std::filesystem::is_symlink(tgt_st) || !std::filesystem::is_directory(tgt_st))) {
      return std::unexpected(std::format("artifact '{}' not found in store", artifact_id));
    }
  }

  // 1. Fast-path refusal if another artifact or composition already references
  //    this artifact, or if dependency manifests cannot be checked. Re-checked
  //    authoritatively under StoreLock below.
  auto dep1 = FindDependentArtifact(installed_store, artifact_id);
  if (!dep1) {
    return std::unexpected(
        std::format("cannot verify dependents of artifact '{}': {}", artifact_id, dep1.error()));
  }
  if (*dep1) {
    return std::unexpected(std::format(
        "cannot remove artifact '{}': referenced by dependent artifact '{}'", artifact_id, **dep1));
  }

  // 2. Block new leases and wait for active leases/I/O to drain BEFORE taking
  //    StoreLock so DELETE cannot deadlock with an active importer holding a
  //    publish/dependency lease.
  if (auto waited = leases.BeginRemovalAndWaitQuiescence(artifact_id, quiescence_timeout);
      !waited) {
    return std::unexpected(waited.error());
  }
  struct RemovalGuard {
    ArtifactLeaseTracker& tracker;
    std::string id;
    ~RemovalGuard() { tracker.FinishRemoval(id); }
  } guard{leases, std::string(artifact_id)};

  // 3. Acquire exclusive StoreLock (which reconciles any interrupted
  //    `replace-backup-*` entries) and hold it across existence verification,
  //    the authoritative dependent check, backup retirement, rename into
  //    staging, and durable removal-generation persistence. If another import
  //    currently owns the store (e.g. publishing or restoring a backup), refuse
  //    with a retryable conflict error rather than proceeding unlocked.
  auto store_lock = import::StoreLock::Acquire(installed_store);
  if (!store_lock) {
    return std::unexpected(std::format("cannot remove artifact '{}': store is busy ({})",
                                       artifact_id, store_lock.error().ToString()));
  }

  const auto st = std::filesystem::symlink_status(target, ec);
  if (ec && ec != std::errc::no_such_file_or_directory) {
    return std::unexpected(
        std::format("cannot inspect artifact '{}': {}", artifact_id, ec.message()));
  }
  if (ec == std::errc::no_such_file_or_directory || std::filesystem::is_symlink(st) ||
      !std::filesystem::is_directory(st)) {
    return std::unexpected(std::format("artifact '{}' not found in store", artifact_id));
  }

  auto dep2 = FindDependentArtifact(installed_store, artifact_id);
  if (!dep2) {
    return std::unexpected(
        std::format("cannot verify dependents of artifact '{}': {}", artifact_id, dep2.error()));
  }
  if (*dep2) {
    return std::unexpected(std::format(
        "cannot remove artifact '{}': referenced by dependent artifact '{}'", artifact_id, **dep2));
  }

  // 4. Retire any leftover `replace-backup-<artifact_id>*` entry before
  //    removing `target` (e.g. if an earlier non-RENAME_EXCHANGE replacement
  //    crashed after publishing `store/<artifact_id>` but before retiring its
  //    backup) so a subsequent `StoreLock::Acquire` cannot resurrect the old
  //    version.
  {
    constexpr std::string_view kReplacePrefix = "replace-backup-";
    const std::string backup_prefix = std::string(kReplacePrefix) + std::string(artifact_id);
    std::vector<std::filesystem::path> stale_backups;
    std::error_code scan_ec;
    for (std::filesystem::directory_iterator it(staging, scan_ec), end; !scan_ec && it != end;
         it.increment(scan_ec)) {
      const std::string name = it->path().filename().string();
      if (!name.starts_with(backup_prefix)) continue;
      if (name.size() > backup_prefix.size() && name[backup_prefix.size()] != '-' &&
          name[backup_prefix.size()] != '.') {
        continue;
      }
      std::error_code st_ec;
      const auto bst = std::filesystem::symlink_status(it->path(), st_ec);
      if (st_ec || std::filesystem::is_symlink(bst) || !std::filesystem::is_directory(bst)) {
        continue;
      }
      stale_backups.push_back(it->path());
    }
    if (scan_ec) {
      return std::unexpected(std::format("cannot scan staging dir '{}' before removing '{}': {}",
                                         staging.string(), artifact_id, scan_ec.message()));
    }
    bool retired_any = false;
    for (const auto& backup_path : stale_backups) {
      const std::string name = backup_path.filename().string();
      const std::filesystem::path retired =
          staging / ("retired-backup-" + name.substr(kReplacePrefix.size()) + "-" + RandomHex12());
      auto renamed = platform::RenameNoReplace(backup_path, retired);
      if (!renamed) {
        if (renamed.error() == std::errc::no_such_file_or_directory) {
          continue;
        }
        return std::unexpected(
            std::format("cannot retire replacement backup '{}' before removing '{}': {}",
                        backup_path.string(), artifact_id, renamed.error().message()));
      }
      retired_any = true;
    }
    if (retired_any) {
      if (auto synced = SyncDirectory(staging); !synced) {
        return std::unexpected(
            std::format("failed to sync staging dir after retiring backups for '{}': {}",
                        artifact_id, synced.error()));
      }
    }
  }
  // 5. Linearization point: record and durably persist the removal generation
  //    BEFORE moving `target` into `.staging/removed-*`, while still holding
  //    both StoreLock and the exclusive removal gate so earlier-submitted
  //    imports cannot undo this DELETE (even across restarts).
  //    - If persisting fails, `target` is untouched (zero rollback needed and
  //      zero stranded files in `.staging`).
  //    - If moving `target` into `.staging/removed-*` fails, `target` is still
  //      installed at `store/<id>`, so roll back the removal generation (both
  //      in memory and on disk) so earlier-queued replacements are not falsely
  //      invalidated.
  //    - Once `target` is moved to `.staging/removed-*`, the removal is
  //      committed (never roll back the removal generation); both directories
  //      must fsync cleanly before deleting `tomb` and returning success.
  auto recorded = leases.RecordRemovalDurable(artifact_id);
  if (!recorded) {
    return std::unexpected(std::format("failed to persist removal generation for artifact '{}': {}",
                                       artifact_id, recorded.error()));
  }
  const std::filesystem::path tomb =
      staging / ("removed-" + std::string(artifact_id) + "-" + RandomHex12());
  if (auto moved = platform::RenameNoReplace(target, tomb); !moved) {
    std::string err = std::format("cannot move artifact '{}' to staging: {}", artifact_id,
                                  moved.error().message());
    if (auto rolled_back = leases.RollbackRemovalDurable(*recorded); !rolled_back) {
      err += std::format(" (and failed to roll back removal generation: {})", rolled_back.error());
    }
    return std::unexpected(std::move(err));
  }
  if (auto synced = SyncDirectory(installed_store); !synced) {
    return std::unexpected(
        std::format("artifact '{}' moved to staging, installed store sync failed: {}", artifact_id,
                    synced.error()));
  }
  if (auto synced = SyncDirectory(staging); !synced) {
    return std::unexpected(std::format("artifact '{}' moved to staging, staging sync failed: {}",
                                       artifact_id, synced.error()));
  }
  std::filesystem::remove_all(tomb, ec);
  if (ec) {
    return std::unexpected(std::format("artifact '{}' moved to staging, cleanup failed: {}",
                                       artifact_id, ec.message()));
  }
  return {};
}

// JobManager ---------------------------------------------------------------------------

JobManager::JobManager(JobRunnerConfig config, JobExecutor executor)
    : config_(std::move(config)),
      executor_(std::move(executor)),
      jobs_dir_(config_.state_dir / "jobs") {
  if (!config_.state_dir.empty()) {
    const std::filesystem::path gen_file = jobs_dir_ / kRemovalGenerationsFilename;
    if (config_.leases != nullptr) {
      (void)config_.leases->AttachRemovalGenerationFile(gen_file);
    } else {
      (void)LoadRemovalGenerationsFromFile(gen_file, removal_generation_, next_generation_);
    }
  }
}

JobManager::~JobManager() {
  {
    std::lock_guard<std::mutex> lock(mu_);
    stop_monitors_.store(true);
  }
  cv_.notify_all();
  WaitAll();
}

std::uint64_t JobManager::NextGenerationLocked() {
  if (config_.leases != nullptr) {
    config_.leases->EnsureGenerationAtLeast(next_generation_);
    const std::uint64_t gen = config_.leases->NextGeneration();
    next_generation_ = gen + 1;
    return gen;
  }
  return next_generation_++;
}

std::uint64_t JobManager::RemovalGenerationLocked(std::string_view artifact_id) const {
  std::uint64_t gen = 0;
  if (config_.leases != nullptr) {
    gen = std::max(gen, config_.leases->RemovalGeneration(artifact_id));
  }
  if (const auto it = removal_generation_.find(artifact_id); it != removal_generation_.end()) {
    gen = std::max(gen, it->second);
  }
  return gen;
}

std::uint64_t JobManager::RecordArtifactRemoval(std::string_view artifact_id) {
  std::lock_guard<std::mutex> lock(mu_);
  const std::uint64_t gen =
      config_.leases != nullptr ? config_.leases->RecordRemoval(artifact_id) : next_generation_++;
  if (gen >= next_generation_) {
    next_generation_ = gen + 1;
  }
  removal_generation_[std::string(artifact_id)] = gen;
  if (config_.leases == nullptr && !config_.state_dir.empty()) {
    (void)AtomicWriteFile(jobs_dir_ / kRemovalGenerationsFilename,
                          SerializeRemovalGenerations(removal_generation_));
  }
  return gen;
}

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
  std::size_t settled = 0;
  std::set<std::string> queued_keys;
  {
    std::lock_guard<std::mutex> lock(mu_);
    std::error_code ec;
    if (!std::filesystem::is_directory(jobs_dir_, ec) || ec) {
      // Fall through outside `mu_` to reconcile any orphaned `replace-backup-*`
      // in `installed_dir` before returning.
    } else {
      const std::filesystem::path gen_file = jobs_dir_ / kRemovalGenerationsFilename;
      if (config_.leases != nullptr) {
        if (auto attached = config_.leases->AttachRemovalGenerationFile(gen_file); !attached) {
          return std::unexpected(attached.error());
        }
      } else {
        if (auto loaded =
                LoadRemovalGenerationsFromFile(gen_file, removal_generation_, next_generation_);
            !loaded) {
          return std::unexpected(loaded.error());
        }
      }

      for (const auto& entry : std::filesystem::directory_iterator(jobs_dir_, ec)) {
        if (ec) break;
        if (!entry.is_regular_file(ec) || ec) continue;
        if (entry.path().extension() != ".json") continue;
        if (entry.path().filename() == kRemovalGenerationsFilename) continue;
        auto text = platform::ReadSmallFile(entry.path(), std::size_t{1} << 20U);
        if (!text) continue;
        auto parsed = ParseJobRecord(*text);
        if (!parsed) continue;

        JobRecord rec = std::move(*parsed);
        if (rec.install_generation >= next_generation_) {
          next_generation_ = rec.install_generation + 1;
        }
        if (rec.submit_generation >= next_generation_) {
          next_generation_ = rec.submit_generation + 1;
        }

        bool monitor_running = false;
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
            if (rec.status == JobStatus::kQueued) {
              queued_keys.insert(rec.conflict_key);
            } else {
              if (!rec.cgroup_path.empty() && config_.jobs_cgroup_root &&
                  PathWithinRoot(*config_.jobs_cgroup_root, rec.cgroup_path) &&
                  rec.cgroup_path != config_.jobs_cgroup_root->string()) {
                (void)platform::RemoveCgroup(rec.cgroup_path);
              }
              rec.status = JobStatus::kFailed;
              rec.error = "job process exited unexpectedly (settled on startup recovery)";
              rec.updated_at = UtcNowIso();
              rec.completed_at = rec.updated_at;
              if (auto saved = PersistLocked(rec); !saved) {
                return std::unexpected(saved.error());
              }
              ++settled;
            }
          } else {
            if (rec.status == JobStatus::kQueued) {
              rec.status = JobStatus::kRunning;
              rec.updated_at = UtcNowIso();
              if (auto saved = PersistLocked(rec); !saved) {
                return std::unexpected(saved.error());
              }
            }
            monitor_running = true;
          }
        }
        const std::string rec_id = rec.id;
        jobs_[rec_id] = std::move(rec);
        if (monitor_running) {
          SpawnRecoveredMonitorLocked(jobs_.at(rec_id));
        }
      }
      if (config_.leases != nullptr) {
        config_.leases->EnsureGenerationAtLeast(next_generation_);
      }
    }
  }

  // Reconcile any interrupted `replace-backup-*` from crashed/already-exited
  // jobs BEFORE exposing the store or scheduling queued jobs.
  ReconcileInterruptedReplacementsIfPresent(config_.installed_dir);

  if (!queued_keys.empty()) {
    std::lock_guard<std::mutex> lock(mu_);
    for (const std::string& key : queued_keys) {
      ScheduleNextLocked(key);
    }
  }
  return settled;
}

std::expected<JobRecord, std::string> JobManager::SubmitImportJob(
    const std::filesystem::path& source_path, std::string conflict_key) {
  if (source_path.empty()) {
    return std::unexpected("import source path must not be empty");
  }
  if (!IsSourceConfined(source_path)) {
    return std::unexpected(
        std::format("import source '{}' is outside configured checkpoints/long_term store",
                    source_path.string()));
  }
  std::filesystem::path stored_source = source_path;
  if (config_.enforce_source_confinement) {
    std::error_code ec;
    const auto canon = std::filesystem::weakly_canonical(source_path, ec);
    if (ec || canon.empty() || !IsSourceConfined(canon)) {
      return std::unexpected(
          std::format("import source '{}' is outside configured checkpoints/long_term store",
                      source_path.string()));
    }
    stored_source = canon;
  }

  struct JoinGuard {
    std::vector<std::thread> threads;
    ~JoinGuard() {
      for (auto& t : threads) {
        if (t.joinable()) t.join();
      }
    }
  } to_join;
  JobRecord result;
  {
    std::lock_guard<std::mutex> lock(mu_);
    to_join.threads.swap(finished_workers_);
    JobRecord rec;
    rec.id = "job-" + RandomHex12();
    rec.kind = "import";
    rec.status = JobStatus::kQueued;
    rec.target = stored_source.string();
    rec.conflict_key = conflict_key.empty() ? rec.target : std::move(conflict_key);
    const std::uint64_t gen = NextGenerationLocked();
    rec.submit_generation = gen;
    rec.install_generation = gen;
    rec.created_at = UtcNowIso();
    rec.updated_at = rec.created_at;
    rec.progress.phase = "queued";
    rec.lock_file = (jobs_dir_ / (rec.id + ".lock")).string();

    if (auto saved = PersistLocked(rec); !saved) {
      std::error_code rm_ec;
      std::filesystem::remove(jobs_dir_ / (rec.id + ".json"), rm_ec);
      (void)SyncDirectory(jobs_dir_);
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
  return result;
}

std::expected<JobRecord, std::string> JobManager::SubmitInstallJob(
    const InstallJobRequest& request) {
  if (!IsValidInstallRepoSpec(request.repo_spec)) {
    return std::unexpected(
        "install request requires a valid <org>/<repo>[@<rev>] repository specification");
  }
  std::vector<std::string> extra_args;
  if (request.quant && !request.quant->empty()) {
    if (request.quant->front() == '-' || HasControl(*request.quant) ||
        request.quant->size() > 128) {
      return std::unexpected("invalid install 'quant' pattern");
    }
    extra_args.emplace_back("--quant");
    extra_args.push_back(*request.quant);
  }
  if (request.endpoint && !request.endpoint->empty()) {
    const std::string_view ep = *request.endpoint;
    if (ep.front() == '-' || HasControlOrWhitespace(ep) ||
        (!ep.starts_with("http://") && !ep.starts_with("https://")) || ep.size() > 512) {
      return std::unexpected("invalid install 'endpoint' URL");
    }
    extra_args.emplace_back("--endpoint");
    extra_args.emplace_back(ep);
  }
  if (request.archive_dir && !request.archive_dir->empty()) {
    const std::string archive_str = request.archive_dir->string();
    if (!request.archive_dir->is_absolute() || HasControl(archive_str)) {
      return std::unexpected("install 'archive_dir' must be an absolute path");
    }
    extra_args.emplace_back("--archive");
    extra_args.push_back(archive_str);
  }
  if (request.config_path && !request.config_path->empty()) {
    const std::string cfg_str = request.config_path->string();
    if (!request.config_path->is_absolute() || HasControl(cfg_str)) {
      return std::unexpected("install 'config_path' must be an absolute path");
    }
    extra_args.emplace_back("--config");
    extra_args.push_back(cfg_str);
  }
  if (!request.conflict_key.empty() && HasControl(request.conflict_key)) {
    return std::unexpected("invalid install 'conflict_key'");
  }

  struct JoinGuard {
    std::vector<std::thread> threads;
    ~JoinGuard() {
      for (auto& t : threads) {
        if (t.joinable()) t.join();
      }
    }
  } to_join;
  JobRecord result;
  {
    std::lock_guard<std::mutex> lock(mu_);
    to_join.threads.swap(finished_workers_);
    JobRecord rec;
    rec.id = "job-" + RandomHex12();
    rec.kind = "install";
    rec.status = JobStatus::kQueued;
    rec.target = request.repo_spec;
    rec.args = std::move(extra_args);
    rec.conflict_key = request.conflict_key.empty() ? rec.target : request.conflict_key;
    const std::uint64_t gen = NextGenerationLocked();
    rec.submit_generation = gen;
    rec.install_generation = gen;
    rec.created_at = UtcNowIso();
    rec.updated_at = rec.created_at;
    rec.progress.phase = "queued";
    rec.lock_file = (jobs_dir_ / (rec.id + ".lock")).string();

    if (auto saved = PersistLocked(rec); !saved) {
      std::error_code rm_ec;
      std::filesystem::remove(jobs_dir_ / (rec.id + ".json"), rm_ec);
      (void)SyncDirectory(jobs_dir_);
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
  return result;
}

std::expected<void, std::string> JobManager::RequestPublishGrant(
    const std::string& job_id, const std::shared_ptr<ActiveRun>& run, std::string_view artifact_id,
    std::span<const std::string> referenced_artifacts) {
  if (!IsValidArtifactId(artifact_id)) {
    return std::unexpected(
        std::format("invalid artifact ID '{}' in publication grant", artifact_id));
  }
  std::set<std::string> lease_ids;
  lease_ids.emplace(artifact_id);
  for (const std::string& ref : referenced_artifacts) {
    if (!IsValidArtifactId(ref)) {
      return std::unexpected(
          std::format("invalid referenced artifact ID '{}' in publication grant", ref));
    }
    lease_ids.insert(ref);
  }

  std::lock_guard<std::mutex> lock(mu_);
  const auto it = jobs_.find(job_id);
  if (it == jobs_.end()) {
    return std::unexpected(std::format("job '{}' not found", job_id));
  }
  JobRecord& rec = it->second;
  if (rec.status != JobStatus::kRunning || run->cancel_requested.load()) {
    return std::unexpected(std::format("job '{}' is not running or was cancelled", job_id));
  }

  std::vector<ArtifactLeaseTracker::Lease> held;
  std::vector<std::string> newly_leased;
  if (config_.leases != nullptr) {
    held.reserve(lease_ids.size());
    newly_leased.reserve(lease_ids.size());
    for (const std::string& lid : lease_ids) {
      if (run->leased_ids.contains(lid)) continue;
      auto lease = config_.leases->Acquire(lid);
      if (!lease) {
        return std::unexpected(lease.error());
      }
      held.push_back(std::move(*lease));
      newly_leased.push_back(lid);
    }
  }

  // Check stale-DELETE generation AFTER acquiring the target lease so a
  // concurrent removal that finished just before Acquire is guaranteed visible.
  if (RemovalGenerationLocked(artifact_id) > rec.submit_generation) {
    return std::unexpected(
        std::format("artifact '{}' was removed after job '{}' was submitted", artifact_id, job_id));
  }

  // While holding leases on every referenced artifact, verify each referenced
  // component actually exists on disk in the installed store so a composition
  // cannot publish with a deleted dependency.
  if (!config_.installed_dir.empty()) {
    for (const std::string& ref : referenced_artifacts) {
      std::error_code ec;
      const auto st = std::filesystem::symlink_status(config_.installed_dir / ref, ec);
      if (ec || std::filesystem::is_symlink(st) || !std::filesystem::is_directory(st)) {
        return std::unexpected(
            std::format("referenced artifact '{}' does not exist in installed store", ref));
      }
    }
  }

  const JobRecord prev = rec;
  rec.install_generation = NextGenerationLocked();
  rec.publication_granted = true;
  rec.result_artifact_id = std::string(artifact_id);
  if (std::ranges::find(rec.granted_artifact_ids, artifact_id) == rec.granted_artifact_ids.end()) {
    rec.granted_artifact_ids.emplace_back(artifact_id);
  }
  for (const std::string& lid : lease_ids) {
    if (std::ranges::find(rec.leased_artifact_ids, lid) == rec.leased_artifact_ids.end()) {
      rec.leased_artifact_ids.push_back(lid);
    }
  }
  rec.progress.phase = "publishing";
  rec.updated_at = UtcNowIso();
  if (auto saved = PersistLocked(rec); !saved) {
    rec = prev;
    return std::unexpected(saved.error());
  }
  for (auto& lease : held) {
    run->publish_leases.push_back(std::move(lease));
  }
  for (auto& lid : newly_leased) {
    run->leased_ids.insert(std::move(lid));
  }
  return {};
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

void JobManager::SpawnRecoveredMonitorLocked(const JobRecord& rec) {
  if (runs_.contains(rec.id)) return;
  auto run = std::make_shared<ActiveRun>();
  if (rec.progress.phase == "cancelling") {
    run->cancel_requested.store(true);
  }
  if (config_.leases != nullptr) {
    auto try_lease = [&](std::string_view aid) {
      if (!IsValidArtifactId(aid) || run->leased_ids.contains(aid)) return;
      if (auto lease = config_.leases->Acquire(aid); lease) {
        run->publish_leases.push_back(std::move(*lease));
        run->leased_ids.emplace(aid);
      }
    };
    for (const std::string& aid : rec.leased_artifact_ids) {
      try_lease(aid);
    }
    for (const std::string& aid : rec.granted_artifact_ids) {
      try_lease(aid);
    }
    if (!rec.result_artifact_id.empty()) {
      try_lease(rec.result_artifact_id);
    }
  }
  active_by_key_[rec.conflict_key] = rec.id;
  runs_[rec.id] = run;
  run->worker = std::thread([this, id = rec.id, run]() { MonitorRecoveredJob(id, run); });
}

void JobManager::MonitorRecoveredJob(std::string job_id, std::shared_ptr<ActiveRun> run) {
  std::string cgroup_path;
  std::string lock_file;
  bool pub_granted = false;
  {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = jobs_.find(job_id);
    if (it == jobs_.end()) return;
    cgroup_path = it->second.cgroup_path;
    lock_file = it->second.lock_file;
    pub_granted = it->second.publication_granted;
  }

  auto external_job_ended = [&]() -> bool {
    if (!cgroup_path.empty() && !lock_file.empty()) {
      auto check = platform::JobEnded(cgroup_path, lock_file);
      return !check || *check;
    }
    if (!lock_file.empty()) {
      auto check = platform::LockIsFree(lock_file);
      return !check || *check;
    }
    return true;
  };

  constexpr auto kPostGrantCancelGrace = std::chrono::seconds(2);
  std::optional<std::chrono::steady_clock::time_point> cancel_grace_deadline;
  bool killed_cgroup = false;
  while (!stop_monitors_.load()) {
    if (external_job_ended()) {
      break;
    }
    if (run->cancel_requested.load() && !cgroup_path.empty() && !killed_cgroup) {
      if (!pub_granted) {
        killed_cgroup = true;
        (void)platform::KillCgroup(cgroup_path);
      } else if (!cancel_grace_deadline) {
        cancel_grace_deadline = std::chrono::steady_clock::now() + kPostGrantCancelGrace;
      } else if (std::chrono::steady_clock::now() >= *cancel_grace_deadline) {
        killed_cgroup = true;
        (void)platform::KillCgroup(cgroup_path);
      }
    }
    std::unique_lock<std::mutex> lock(mu_);
    const bool watch_cancel =
        !cgroup_path.empty() && !killed_cgroup && !cancel_grace_deadline.has_value();
    cv_.wait_for(lock, std::chrono::milliseconds(25), [&]() {
      return stop_monitors_.load() || (watch_cancel && run->cancel_requested.load());
    });
    if (stop_monitors_.load()) {
      break;
    }
  }

  const bool stopping = stop_monitors_.load();
  if (!stopping && !cgroup_path.empty() && config_.jobs_cgroup_root &&
      PathWithinRoot(*config_.jobs_cgroup_root, cgroup_path) &&
      cgroup_path != config_.jobs_cgroup_root->string()) {
    (void)platform::RemoveCgroup(cgroup_path);
  }

  const bool should_reconcile_store = !stopping && pub_granted && !config_.installed_dir.empty();
  if (should_reconcile_store) {
    // Reconcile any interrupted fallback replacement (`replace-backup-*`)
    // BEFORE releasing `active_by_key_` / scheduling a queued successor and
    // BEFORE releasing dependency leases, so:
    // 1) a queued successor cannot collide with our `StoreLock` during cleanup;
    // 2) a restored composition is visible in `installed_dir` before any
    //    DELETE on its referenced components.
    ReconcileInterruptedReplacementsIfPresent(config_.installed_dir);
  }
  std::vector<ArtifactLeaseTracker::Lease> leases_to_release;
  {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = jobs_.find(job_id);
    if (it != jobs_.end()) {
      JobRecord& rec = it->second;
      const std::string conflict_key = rec.conflict_key;
      if (!stopping && rec.status == JobStatus::kRunning) {
        if (run->cancel_requested.load() || rec.progress.phase == "cancelling") {
          rec.status = JobStatus::kCancelled;
          rec.result_artifact_id.clear();
          rec.error = "cancelled";
          rec.progress.phase = "cancelled";
        } else {
          rec.status = JobStatus::kFailed;
          rec.error = "recovered import exited without reporting result";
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
        leases_to_release = std::move(rit->second->publish_leases);
        finished_workers_.push_back(std::move(rit->second->worker));
        runs_.erase(rit);
      }
      if (!stopping) {
        ScheduleNextLocked(conflict_key);
      }
    }
    cv_.notify_all();
  }
  leases_to_release.clear();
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
            [this, job_id, run](const JobProgress& prog) {
              std::lock_guard<std::mutex> lock(mu_);
              if (auto it = jobs_.find(job_id);
                  it != jobs_.end() && it->second.status == JobStatus::kRunning) {
                const bool cancelling = run->cancel_requested.load();
                it->second.progress = prog;
                if (cancelling) it->second.progress.phase = "cancelling";
                it->second.updated_at = UtcNowIso();
                (void)PersistLocked(it->second);
              }
            },
        .request_publish_grant =
            [this, job_id, run](std::string_view artifact_id,
                                std::span<const std::string> referenced_artifacts) {
              return RequestPublishGrant(job_id, run, artifact_id, referenced_artifacts);
            },
    };
    outcome = executor_(ctx);
  } else {
    // Default execution via `ResolveCliExecutable()` (never `llmp-runtime`,
    // keeping it curl-free per D-005):
    // - `import`: confined `llmp import --strict-links --no-archive-event`
    // - `install`: delegated `llmp install <repo> --store <installed> ...`
    auto exe = ResolveCliExecutable();
    if (!exe) {
      outcome = std::unexpected(exe.error());
    } else {
      const bool is_install = snapshot.kind == "install";
      std::vector<std::string> argv;
      if (is_install) {
        argv = {exe->string(), "install", snapshot.target};
        if (!config_.installed_dir.empty()) {
          argv.emplace_back("--store");
          argv.push_back(config_.installed_dir.string());
        }
        for (const std::string& extra : snapshot.args) {
          argv.push_back(extra);
        }
      } else {
        argv = {exe->string(),
                "import",
                snapshot.target,
                "--store",
                config_.installed_dir.string(),
                "--strict-links",
                "--no-archive-event"};
      }
      const std::string cgroup_name = CgroupAttemptName(snapshot.id, snapshot.retries);
      platform::StartJobOptions start_opts{
          .claim_pid = true,
          .capture_output = true,
          .confinement = std::nullopt,
          .grant_channel = !is_install,
      };
      std::expected<platform::ManagedJob, std::string> started;
      if (config_.jobs_cgroup_root) {
        started = platform::StartManagedJob(*config_.jobs_cgroup_root, cgroup_name,
                                            snapshot.lock_file, argv, start_opts);
      } else if (is_install) {
        // Install jobs download from Hugging Face Hub over HTTPS and write
        // to the archive/installed stores; run them via the CLI subprocess
        // without Landlock filesystem/network stripping when no delegated
        // cgroup root is present.
        std::error_code ec;
        if (!config_.installed_dir.empty()) {
          std::filesystem::create_directories(config_.installed_dir, ec);
        }
        started = platform::StartManagedJob(std::nullopt, cgroup_name, snapshot.lock_file, argv,
                                            start_opts);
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
        started = platform::StartManagedJob(std::nullopt, cgroup_name, snapshot.lock_file, argv,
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
        int grant_req_fd = started->grant_req_fd;
        int grant_rep_fd = started->grant_rep_fd;
        std::string grant_buf;
        auto close_out = [&]() {
          if (out_fd >= 0) {
            (void)::close(out_fd);
            out_fd = -1;
          }
        };
        auto close_grant = [&]() {
          if (grant_req_fd >= 0) {
            (void)::close(grant_req_fd);
            grant_req_fd = -1;
          }
          if (grant_rep_fd >= 0) {
            (void)::close(grant_rep_fd);
            grant_rep_fd = -1;
          }
        };
        auto write_grant_reply = [&](std::string_view reply) {
          if (grant_rep_fd < 0) return;
          std::size_t off = 0;
          while (off < reply.size()) {
            const ssize_t n = ::write(grant_rep_fd, reply.data() + off, reply.size() - off);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) break;
            off += static_cast<std::size_t>(n);
          }
        };
        auto handle_grant_line = [&](std::string_view line) {
          while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) {
            line.remove_suffix(1);
          }
          if (!line.starts_with("GRANT ")) {
            write_grant_reply("DENY malformed grant request\n");
            return;
          }
          std::string_view rest = line.substr(6);
          std::vector<std::string> tokens;
          while (!rest.empty()) {
            while (!rest.empty() && rest.front() == ' ') rest.remove_prefix(1);
            if (rest.empty()) break;
            const std::size_t sp = rest.find(' ');
            if (sp == std::string_view::npos) {
              tokens.emplace_back(rest);
              break;
            }
            tokens.emplace_back(rest.substr(0, sp));
            rest.remove_prefix(sp + 1);
          }
          if (tokens.empty()) {
            write_grant_reply("DENY missing artifact ID\n");
            return;
          }
          std::span<const std::string> refs;
          if (tokens.size() > 1) {
            refs = std::span<const std::string>(tokens.data() + 1, tokens.size() - 1);
          }
          if (auto granted = RequestPublishGrant(job_id, run, tokens.front(), refs); granted) {
            write_grant_reply("OK\n");
          } else {
            std::string reason = granted.error();
            for (char& c : reason) {
              if (c == '\n' || c == '\r') c = ' ';
            }
            write_grant_reply("DENY " + reason + "\n");
          }
        };
        auto read_grant_available = [&]() {
          if (grant_req_fd < 0) return;
          std::array<char, 512> buf{};
          const ssize_t n = ::read(grant_req_fd, buf.data(), buf.size());
          if (n > 0) {
            grant_buf.append(buf.data(), static_cast<std::size_t>(n));
            for (auto nl = grant_buf.find('\n'); nl != std::string::npos;
                 nl = grant_buf.find('\n')) {
              handle_grant_line(std::string_view(grant_buf).substr(0, nl));
              grant_buf.erase(0, nl + 1);
            }
            if (grant_buf.size() > 4096) {
              write_grant_reply("DENY grant request too large\n");
              close_grant();
            }
          } else if (n == 0 || (n < 0 && errno != EINTR && errno != EAGAIN)) {
            close_grant();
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
        constexpr auto kPostGrantCancelGrace = std::chrono::seconds(2);
        std::optional<std::chrono::steady_clock::time_point> cancel_grace_deadline;
        while (true) {
          if (run->cancel_requested.load()) {
            bool pub_granted = false;
            {
              std::lock_guard<std::mutex> lock(mu_);
              if (const auto it = jobs_.find(job_id); it != jobs_.end()) {
                pub_granted = it->second.publication_granted;
              }
            }
            if (!pub_granted) {
              break;
            }
            // A publication grant was already issued: keep servicing the grant
            // pipe (so any subsequent component grant is cleanly denied) and
            // give the in-flight rename a brief grace window to finish cleanly
            // before escalating to SIGKILL / KillCgroup.
            if (!cancel_grace_deadline) {
              cancel_grace_deadline = std::chrono::steady_clock::now() + kPostGrantCancelGrace;
            } else if (std::chrono::steady_clock::now() >= *cancel_grace_deadline) {
              break;
            }
          }
          std::array<struct pollfd, 2> pfds{};
          nfds_t nfds = 0;
          int out_idx = -1;
          int grant_idx = -1;
          if (out_fd >= 0) {
            out_idx = static_cast<int>(nfds);
            pfds[nfds++] = {.fd = out_fd, .events = POLLIN, .revents = 0};
          }
          if (grant_req_fd >= 0) {
            grant_idx = static_cast<int>(nfds);
            pfds[nfds++] = {.fd = grant_req_fd, .events = POLLIN, .revents = 0};
          }
          if (nfds > 0) {
            const int pr = ::poll(pfds.data(), nfds, 50);
            if (pr > 0) {
              if (grant_idx >= 0 && (pfds[static_cast<std::size_t>(grant_idx)].revents &
                                     (POLLIN | POLLHUP | POLLERR))) {
                read_grant_available();
              }
              if (out_idx >= 0 && (pfds[static_cast<std::size_t>(out_idx)].revents &
                                   (POLLIN | POLLHUP | POLLERR))) {
                read_available();
              }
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
        close_grant();
        if (run->cancel_requested.load()) {
          if (!started->cgroup.empty()) {
            (void)platform::KillCgroup(started->cgroup);
          } else if (!reaped && started->pid > 0) {
            (void)::kill(started->pid, SIGKILL);
          }
          if (!reaped && started->pid > 0) {
            while (::waitpid(started->pid, &wstatus, 0) < 0 && errno == EINTR) {
            }
            reaped = true;
          }
          bool pub_granted = false;
          {
            std::lock_guard<std::mutex> lock(mu_);
            if (const auto it = jobs_.find(job_id); it != jobs_.end()) {
              pub_granted = it->second.publication_granted;
            }
          }
          if (pub_granted && reaped && WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0) {
            // The child completed its already-granted final publication and
            // exited cleanly before cancellation terminated it; settle as
            // succeeded with its published artifact ID.
            while (out_fd >= 0) {
              struct pollfd pfd{.fd = out_fd, .events = POLLIN, .revents = 0};
              const int pr = ::poll(&pfd, 1, 50);
              if (pr <= 0) break;
              read_available();
            }
            close_out();
            const auto parsed_id = ParsePublishedArtifactId(captured_output);
            const std::string art_id = parsed_id.value_or("");
            if (snapshot.kind != "install") {
              RecordParentArchiveImportEvent(snapshot.target, config_.installed_dir, art_id);
            }
            outcome = JobExecutionResult{.result_artifact_id = art_id};
          } else {
            close_out();
            outcome = std::unexpected("cancelled");
          }
        } else {
          // Drain any remaining output bytes after the child exited.
          while (out_fd >= 0) {
            struct pollfd pfd{.fd = out_fd, .events = POLLIN, .revents = 0};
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
            const std::string art_id = parsed_id.value_or("");
            // Record the archive `import` catalog event from the unconfined
            // parent process so read-only archive confinement in the child
            // cannot fail an already-published import (Finding #12).
            if (snapshot.kind != "install") {
              RecordParentArchiveImportEvent(snapshot.target, config_.installed_dir, art_id);
            }
            outcome = JobExecutionResult{.result_artifact_id = art_id};
          } else if (reaped && WIFEXITED(wstatus)) {
            std::string msg = std::format("{} job exited with status {}", snapshot.kind,
                                          WEXITSTATUS(wstatus));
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
                std::format("{} job terminated by signal {}", snapshot.kind, WTERMSIG(wstatus)));
          } else {
            outcome = std::unexpected(
                std::format("{} job ended without a verified exit status", snapshot.kind));
          }
        }
        if (!started->cgroup.empty()) {
          for (int attempt = 0; attempt < 20; ++attempt) {
            auto ended = platform::JobEnded(started->cgroup, snapshot.lock_file);
            if (!ended || *ended) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
          }
          (void)platform::RemoveCgroup(started->cgroup);
        }
        started->claim.Release();
      }
    }
  }

  bool should_reconcile_store = false;
  if (!config_.installed_dir.empty()) {
    std::lock_guard<std::mutex> lock(mu_);
    if (const auto it = jobs_.find(job_id); it != jobs_.end()) {
      should_reconcile_store = it->second.publication_granted;
    }
  }
  if (should_reconcile_store) {
    // Reconcile any interrupted fallback replacement (`replace-backup-*`)
    // BEFORE releasing `active_by_key_` / scheduling a queued successor and
    // BEFORE releasing publication/dependency leases, so:
    // 1) a queued successor cannot collide with our `StoreLock` during cleanup;
    // 2) a restored composition is visible in `installed_dir` before any
    //    DELETE on its components.
    ReconcileInterruptedReplacementsIfPresent(config_.installed_dir);
  }

  std::vector<ArtifactLeaseTracker::Lease> leases_to_release;
  {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = jobs_.find(job_id);
    if (it != jobs_.end()) {
      JobRecord& rec = it->second;
      const std::string conflict_key = rec.conflict_key;
      if (rec.status == JobStatus::kRunning) {
        if (outcome && (!run->cancel_requested.load() || rec.publication_granted)) {
          rec.status = JobStatus::kSucceeded;
          if (!outcome->result_artifact_id.empty()) {
            rec.result_artifact_id = outcome->result_artifact_id;
          }
          rec.error.clear();
          rec.progress.phase = "completed";
        } else if (run->cancel_requested.load()) {
          rec.status = JobStatus::kCancelled;
          rec.result_artifact_id.clear();
          rec.error = "cancelled";
          rec.progress.phase = "cancelled";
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
        leases_to_release = std::move(rit->second->publish_leases);
        finished_workers_.push_back(std::move(rit->second->worker));
        runs_.erase(rit);
      }
      ScheduleNextLocked(conflict_key);
    }
    cv_.notify_all();
  }
  leases_to_release.clear();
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
  std::unique_lock<std::mutex> lock(mu_);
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

  const JobRecord prev = rec;
  if (rec.status == JobStatus::kQueued) {
    rec.status = JobStatus::kCancelled;
    rec.error = "cancelled";
    rec.progress.phase = "cancelled";
    rec.updated_at = UtcNowIso();
    rec.completed_at = rec.updated_at;
    if (auto saved = PersistLocked(rec); !saved) {
      rec = prev;
      return std::unexpected(saved.error());
    }
    return rec;
  }

  // Running job: persist the cancellation state first (while holding `mu_`,
  // which also serializes against RequestPublishGrant) so a persistence error
  // rolls back cleanly without signalling the worker or killing its cgroup.
  if (rec.publication_granted) {
    // At least one component grant has already been issued. Preserve
    // `granted_artifact_ids` and keep status `running` (phase `cancelling`) so
    // the worker settles the final outcome on reap without blocking here.
    rec.progress.phase = "cancelling";
    rec.updated_at = UtcNowIso();
  } else {
    rec.status = JobStatus::kCancelled;
    rec.error = "cancelled";
    rec.progress.phase = "cancelled";
    rec.updated_at = UtcNowIso();
    rec.completed_at = rec.updated_at;
  }
  if (auto saved = PersistLocked(rec); !saved) {
    rec = prev;
    return std::unexpected(saved.error());
  }
  // Signal cancellation immediately so no further publication grants can be
  // issued and the worker/subprocess terminates promptly without blocking the
  // caller (or ManagementServer's single HTTP loop). When a publication grant
  // is already in flight, avoid killing the cgroup mid-rename from the HTTP
  // thread; the worker/monitor denies further grants and escalates after a
  // brief grace window if the subprocess does not exit on its own.
  if (const auto rit = runs_.find(rec.id); rit != runs_.end()) {
    rit->second->cancel_requested.store(true);
  }
  cv_.notify_all();
  if (!rec.publication_granted && !rec.cgroup_path.empty()) {
    (void)platform::KillCgroup(rec.cgroup_path);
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
    return std::unexpected(std::format("job '{}' is still stopping; retry once it exits", job_id));
  }
  if (rec.kind == "import" && !IsSourceConfined(rec.target)) {
    return std::unexpected(std::format(
        "import source '{}' is outside configured checkpoints/long_term store", rec.target));
  }
  const JobRecord prev = rec;
  rec.status = JobStatus::kQueued;
  rec.error.clear();
  rec.completed_at.clear();
  rec.cgroup_path.clear();
  rec.result_artifact_id.clear();
  rec.granted_artifact_ids.clear();
  rec.leased_artifact_ids.clear();
  rec.publication_granted = false;
  rec.progress = JobProgress{.bytes_done = 0, .bytes_total = 0, .phase = "queued"};
  const std::uint64_t gen = NextGenerationLocked();
  rec.submit_generation = gen;
  rec.install_generation = gen;
  ++rec.retries;
  rec.updated_at = UtcNowIso();
  if (auto saved = PersistLocked(rec); !saved) {
    rec = prev;
    (void)PersistLocked(rec);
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
        const std::string_view token = sp == std::string_view::npos ? rest : rest.substr(0, sp);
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

std::expected<void, std::string> ReconcileStoreBeforeStartup(
    const std::filesystem::path& installed_store) {
  if (installed_store.empty()) return {};
  const std::filesystem::path staging = installed_store / ".staging";
  std::error_code ec;
  const auto st = std::filesystem::symlink_status(staging, ec);
  if (ec == std::errc::no_such_file_or_directory) return {};
  if (ec) {
    return std::unexpected(
        std::format("cannot inspect staging dir '{}': {}", staging.string(), ec.message()));
  }
  if (std::filesystem::is_symlink(st) || !std::filesystem::is_directory(st)) {
    return std::unexpected(std::format("staging path '{}' is not a directory", staging.string()));
  }
  auto lock = import::StoreLock::Acquire(installed_store);
  if (!lock) {
    return std::unexpected(lock.error().ToString());
  }
  return {};
}

std::expected<std::vector<ArtifactLeaseTracker::Lease>, std::string>
AcquireConfiguredArtifactLeases(std::span<const config::ModelEntry> models,
                                ArtifactLeaseTracker& leases,
                                const std::filesystem::path& installed_store) {
  std::set<std::string> ids;
  std::queue<std::string> pending_compositions;
  std::set<std::string> visited_compositions;
  for (const config::ModelEntry& entry : models) {
    if (entry.artifact && !entry.artifact->empty()) ids.insert(*entry.artifact);
    if (entry.composition && !entry.composition->empty()) {
      ids.insert(*entry.composition);
      if (visited_compositions.insert(*entry.composition).second) {
        pending_compositions.push(*entry.composition);
      }
    }
    if (entry.drafter && !entry.drafter->empty()) ids.insert(*entry.drafter);
    for (const std::string& enc : entry.encoders) {
      if (!enc.empty()) ids.insert(enc);
    }
  }

  if (!installed_store.empty()) {
    while (!pending_compositions.empty()) {
      const std::string comp_id = std::move(pending_compositions.front());
      pending_compositions.pop();
      const std::filesystem::path comp_dir = installed_store / comp_id;
      std::error_code dir_ec;
      const auto dir_st = std::filesystem::symlink_status(comp_dir, dir_ec);
      if (dir_ec == std::errc::no_such_file_or_directory) {
        continue;
      }
      if (dir_ec) {
        return std::unexpected(std::format("cannot inspect configured composition '{}': {}",
                                           comp_dir.string(), dir_ec.message()));
      }
      if (std::filesystem::is_symlink(dir_st) || !std::filesystem::is_directory(dir_st)) {
        return std::unexpected(std::format("configured composition '{}' is not a regular directory",
                                           comp_dir.string()));
      }
      for (const char* manifest_name : {"manifest.json", "composition.json"}) {
        const std::filesystem::path mp = comp_dir / manifest_name;
        std::error_code probe_ec;
        const auto mst = std::filesystem::symlink_status(mp, probe_ec);
        if (probe_ec == std::errc::no_such_file_or_directory) {
          continue;
        }
        if (probe_ec) {
          return std::unexpected(std::format("cannot inspect composition manifest '{}': {}",
                                             mp.string(), probe_ec.message()));
        }
        if (std::filesystem::is_symlink(mst) || !std::filesystem::is_regular_file(mst)) {
          return std::unexpected(
              std::format("composition manifest '{}' is not a regular file", mp.string()));
        }
        auto text = platform::ReadSmallFile(mp, std::size_t{4} << 20U);
        if (!text) {
          return std::unexpected(std::format("cannot read composition manifest '{}': {}",
                                             mp.string(), text.error().message()));
        }
        auto doc = base::json::Parse(*text);
        if (!doc) {
          return std::unexpected(std::format("corrupt composition manifest '{}': {}", mp.string(),
                                             doc.error().ToString()));
        }
        std::vector<std::string> refs;
        ExtractCompositionComponentIds(doc->root(), refs);
        for (const std::string& ref_id : refs) {
          ids.insert(ref_id);
          if (visited_compositions.insert(ref_id).second) {
            pending_compositions.push(ref_id);
          }
        }
      }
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
