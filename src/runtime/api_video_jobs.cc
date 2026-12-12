// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "base/json.h"
#include "platform/sockets.h"
#include "runtime/api.h"

namespace llmp::runtime::api {
namespace {

namespace json = base::json;

bool IsTerminalVideoJobState(VideoJobState state) noexcept {
  return state == VideoJobState::kCompleted || state == VideoJobState::kFailed ||
         state == VideoJobState::kCancelled || state == VideoJobState::kExpired;
}

std::optional<std::string> GenerateVideoJobId() {
  std::array<std::byte, 16> raw{};
  for (int attempt = 0; attempt < 4; ++attempt) {
    if (platform::FillRandom(raw)) {
      static constexpr std::string_view kHex = "0123456789abcdef";
      std::string id;
      id.reserve(6 + raw.size() * 2);
      id.append("video_");
      for (const std::byte b : raw) {
        const auto v = static_cast<unsigned int>(std::to_integer<std::uint8_t>(b));
        id.push_back(kHex[(v >> 4U) & 0x0FU]);
        id.push_back(kHex[v & 0x0FU]);
      }
      return id;
    }
  }
  return std::nullopt;
}

std::expected<std::filesystem::path, std::string> WriteSpillAtomic(
    const std::filesystem::path& spill_dir, std::string_view job_id,
    std::span<const std::byte> bytes) {
  static std::atomic<std::uint64_t> tmp_seq{1};
  std::error_code ec;
  std::filesystem::create_directories(spill_dir, ec);
  if (ec) {
    return std::unexpected(
        std::format("cannot create video spill dir {}: {}", spill_dir.string(), ec.message()));
  }
  (void)::chmod(spill_dir.c_str(), 0700);
  std::filesystem::path final_path = spill_dir / std::format("{}.mp4", job_id);
  const std::uint64_t seq = tmp_seq.fetch_add(1, std::memory_order_relaxed);
  const std::filesystem::path tmp_path =
      spill_dir / std::format(".{}.{}.{}.tmp", job_id, static_cast<long>(::getpid()), seq);
  const int fd =
      ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_NOFOLLOW, 0600);
  if (fd < 0) {
    return std::unexpected(std::format("cannot open video spill file {}: {}", tmp_path.string(),
                                       std::error_code(errno, std::generic_category()).message()));
  }
  const auto* ptr = reinterpret_cast<const char*>(bytes.data());
  std::size_t remaining = bytes.size();
  while (remaining > 0) {
    const ssize_t n = ::write(fd, ptr, remaining);
    if (n < 0) {
      if (errno == EINTR) continue;
      const int err = errno;
      ::close(fd);
      ::unlink(tmp_path.c_str());
      return std::unexpected(std::format("video spill write failed: {}",
                                         std::error_code(err, std::generic_category()).message()));
    }
    ptr += n;
    remaining -= static_cast<std::size_t>(n);
  }
  if (::close(fd) != 0) {
    const int err = errno;
    ::unlink(tmp_path.c_str());
    return std::unexpected(std::format("video spill close failed: {}",
                                       std::error_code(err, std::generic_category()).message()));
  }
  if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
    const int err = errno;
    ::unlink(tmp_path.c_str());
    return std::unexpected(std::format("video spill rename failed: {}",
                                       std::error_code(err, std::generic_category()).message()));
  }
  return final_path;
}

std::expected<std::vector<std::byte>, std::string> ReadSpillFile(const std::filesystem::path& path,
                                                                 std::uint64_t expected_size) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
  if (fd < 0) {
    return std::unexpected(std::format("cannot open video spill file {}: {}", path.string(),
                                       std::error_code(errno, std::generic_category()).message()));
  }
  struct stat st{};
  if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
    ::close(fd);
    return std::unexpected("video spill file is missing or not a regular file");
  }
  const auto file_size = static_cast<std::uint64_t>(st.st_size);
  if (expected_size > 0 && file_size != expected_size) {
    ::close(fd);
    return std::unexpected("video spill file size changed unexpectedly");
  }
  std::vector<std::byte> out(static_cast<std::size_t>(file_size));
  auto* ptr = reinterpret_cast<char*>(out.data());
  std::size_t remaining = out.size();
  while (remaining > 0) {
    const ssize_t n = ::read(fd, ptr, remaining);
    if (n < 0) {
      if (errno == EINTR) continue;
      ::close(fd);
      return std::unexpected("video spill read failed");
    }
    if (n == 0) {
      ::close(fd);
      return std::unexpected("video spill file truncated during read");
    }
    ptr += n;
    remaining -= static_cast<std::size_t>(n);
  }
  ::close(fd);
  return out;
}

}  // namespace

VideoJobStore::~VideoJobStore() {
  const std::scoped_lock lock(mutex_);
  for (auto& [id, entry] : jobs_) {
    RemoveSpillLocked(entry);
  }
  jobs_.clear();
}

void VideoJobStore::set_max_stored_jobs(std::size_t max_jobs) {
  const std::scoped_lock lock(mutex_);
  max_stored_jobs_ = max_jobs;
}

std::size_t VideoJobStore::max_stored_jobs() const noexcept {
  const std::scoped_lock lock(mutex_);
  return max_stored_jobs_;
}

void VideoJobStore::set_retention_seconds(std::int64_t retention_seconds) noexcept {
  const std::scoped_lock lock(mutex_);
  retention_seconds_ = retention_seconds > 0 ? retention_seconds : kRetentionSeconds;
}

std::int64_t VideoJobStore::retention_seconds() const noexcept {
  const std::scoped_lock lock(mutex_);
  return retention_seconds_;
}

void VideoJobStore::set_spill_dir(std::filesystem::path dir) {
  const std::scoped_lock lock(mutex_);
  spill_dir_ = std::move(dir);
  if (spill_dir_.empty()) return;
  std::error_code ec;
  std::filesystem::create_directories(spill_dir_, ec);
  if (!ec) {
    (void)::chmod(spill_dir_.c_str(), 0700);
    // Sweep orphaned spill/temp files left by a prior process crash (D-014).
    for (const auto& entry : std::filesystem::directory_iterator(spill_dir_, ec)) {
      if (ec) break;
      if (!entry.is_regular_file(ec)) continue;
      const std::string name = entry.path().filename().string();
      const bool orphan_mp4 = name.starts_with("video_") && name.ends_with(".mp4");
      const bool orphan_tmp = name.starts_with('.') && name.ends_with(".tmp");
      if (!orphan_mp4 && !orphan_tmp) continue;
      bool live = false;
      for (const auto& [id, job] : jobs_) {
        if (job.spill_path == entry.path()) {
          live = true;
          break;
        }
      }
      if (!live) {
        std::error_code rm_ec;
        std::filesystem::remove(entry.path(), rm_ec);
      }
    }
  }
}

std::filesystem::path VideoJobStore::spill_dir() const {
  const std::scoped_lock lock(mutex_);
  return spill_dir_;
}

void VideoJobStore::set_spill_budget_bytes(std::uint64_t bytes) noexcept {
  const std::scoped_lock lock(mutex_);
  spill_budget_bytes_ = bytes;
}

std::uint64_t VideoJobStore::spill_budget_bytes() const noexcept {
  const std::scoped_lock lock(mutex_);
  return spill_budget_bytes_;
}

std::uint64_t VideoJobStore::spilled_bytes() const noexcept {
  const std::scoped_lock lock(mutex_);
  return spilled_bytes_;
}

void VideoJobStore::RemoveSpillLocked(Entry& entry) {
  if (!entry.spill_path.empty()) {
    std::error_code ec;
    std::filesystem::remove(entry.spill_path, ec);
    entry.spill_path.clear();
  }
  if (entry.spilled_bytes > 0) {
    spilled_bytes_ =
        spilled_bytes_ >= entry.spilled_bytes ? spilled_bytes_ - entry.spilled_bytes : 0;
    entry.spilled_bytes = 0;
  }
}

void VideoJobStore::EnforceSpillBudgetLocked(std::string_view keep_id) {
  if (spill_budget_bytes_ == 0 || spilled_bytes_ <= spill_budget_bytes_) {
    return;
  }
  // Evict least-recently-used completed spilled jobs until within budget.
  std::vector<std::pair<std::int64_t, std::string>> victims;
  for (const auto& [id, entry] : jobs_) {
    if (id != keep_id && entry.spilled_bytes > 0 &&
        entry.status.state == VideoJobState::kCompleted) {
      victims.emplace_back(entry.last_accessed_at, id);
    }
  }
  std::ranges::sort(victims);
  for (const auto& [ts, id] : victims) {
    if (spilled_bytes_ <= spill_budget_bytes_) break;
    auto it = jobs_.find(id);
    if (it != jobs_.end()) {
      RemoveSpillLocked(it->second);
      it->second.status.content_available = false;
      it->second.status.state = VideoJobState::kExpired;
    }
  }
}

std::size_t VideoJobStore::size() const noexcept {
  const std::scoped_lock lock(mutex_);
  return jobs_.size();
}

bool IsValidVideoJobId(std::string_view id) {
  if (id.empty() || id.size() > 128) {
    return false;
  }
  return std::ranges::all_of(id, [](char ch) {
    const auto c = static_cast<unsigned char>(ch);
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' ||
           c == '-';
  });
}

std::string FormatVideoJobStatus(const VideoJobStatus& status) {
  std::string state_str;
  switch (status.state) {
    case VideoJobState::kQueued:
      state_str = "queued";
      break;
    case VideoJobState::kRunning:
      state_str = "running";
      break;
    case VideoJobState::kCompleted:
      state_str = "completed";
      break;
    case VideoJobState::kFailed:
      state_str = "failed";
      break;
    case VideoJobState::kCancelled:
      state_str = "cancelled";
      break;
    case VideoJobState::kExpired:
      state_str = "expired";
      break;
  }
  std::string out;
  out.reserve(256);
  out += "{\"id\":";
  json::AppendQuoted(status.id, out);
  out += ",\"model\":";
  json::AppendQuoted(status.model, out);
  out += ",\"status\":";
  json::AppendQuoted(state_str, out);
  out += ",\"created_at\":";
  out += std::to_string(status.created_at);
  if (status.completed_at > 0) {
    out += ",\"completed_at\":";
    out += std::to_string(status.completed_at);
  }
  out += ",\"expires_at\":";
  out += std::to_string(status.expires_at);
  out += ",\"width\":";
  out += std::to_string(status.width);
  out += ",\"height\":";
  out += std::to_string(status.height);
  out += ",\"num_frames\":";
  out += std::to_string(status.num_frames);
  out += ",\"fps\":";
  out += std::to_string(status.fps);
  out += ",\"content_available\":";
  out += status.content_available ? "true" : "false";
  if (!status.error_message.empty()) {
    out += ",\"error\":";
    json::AppendQuoted(status.error_message, out);
  }
  out += "}";
  return out;
}

void VideoJobStore::SetErrorLocked(Entry& entry, std::string_view message) {
  entry.status.error_message.clear();
  entry.status.error_message.shrink_to_fit();
  if (RequestMemory* pool = entry.meta_charge.pool(); pool != nullptr) {
    // The error text is job metadata and is charged, within the grant (this
    // runs under the store's lock, where growth must not); if it cannot be
    // funded the job still records that it failed, in a string too short to
    // allocate.
    if (!entry.meta_charge.Add(*pool, message.size(), /*granted=*/true)) {
      entry.status.error_message = "failed";
      return;
    }
  }
  entry.status.error_message = std::string(message);
}

std::uint64_t VideoJobStore::QueuedRequestBytes() const {
  const std::scoped_lock lock(mutex_);
  std::uint64_t bytes = 0;
  for (const auto& [id, entry] : jobs_) {
    // A running job's request is held by the executor, as a running chat
    // request's is; only those still waiting count as queued.
    if (entry.request && entry.status.state == VideoJobState::kQueued) {
      bytes += entry.request->charge.bytes();
    }
  }
  return bytes;
}

std::expected<VideoJobStatus, Error> VideoJobStore::CreateJob(VideoJobRequest req,
                                                              std::int64_t now_epoch_s,
                                                              std::int64_t ttl_s,
                                                              MemoryCharge charge) {
  const std::scoped_lock lock(mutex_);
  PruneExpiredLocked(now_epoch_s);
  if (max_stored_jobs_ > 0 && jobs_.size() >= max_stored_jobs_) {
    return std::unexpected(
        Error{.status = 429,
              .type = "rate_limit_error",
              .message = "too many stored video generation jobs; retry after existing jobs expire",
              .param = {},
              .code = "video_job_store_full"});
  }
  const std::int64_t effective_ttl = ttl_s > 0 ? ttl_s : retention_seconds_;
  std::string id;
  for (int attempt = 0; attempt < 8; ++attempt) {
    auto candidate = GenerateVideoJobId();
    if (!candidate) {
      return std::unexpected(Error{.status = 500,
                                   .type = "server_error",
                                   .message = "failed to generate unpredictable video job id",
                                   .param = {},
                                   .code = "video_job_id_failed"});
    }
    if (IsValidVideoJobId(*candidate) && !jobs_.contains(*candidate)) {
      id = std::move(*candidate);
      break;
    }
  }
  if (id.empty()) {
    return std::unexpected(Error{.status = 500,
                                 .type = "server_error",
                                 .message = "failed to allocate a unique video job id",
                                 .param = {},
                                 .code = "video_job_id_collision"});
  }
  VideoJobStatus status{
      .id = id,
      .model = req.model,
      .state = VideoJobState::kQueued,
      .created_at = now_epoch_s,
      .completed_at = 0,
      .expires_at = 0,
      .width = req.adjusted_width,
      .height = req.adjusted_height,
      .num_frames = req.num_frames,
      .fps = req.fps,
      .error_message = {},
      .content_available = false,
  };
  MemoryCharge meta;
  if (RequestMemory* pool = charge.pool(); pool != nullptr) {
    const std::uint64_t meta_bytes = sizeof(Entry) + (id.capacity() * 2) + status.model.capacity();
    if (!meta.Add(*pool, meta_bytes)) {
      return std::unexpected(Error{.status = 503,
                                   .type = "server_error",
                                   .message = "the request memory cannot hold another video job",
                                   .param = {},
                                   .code = "request_memory_busy"});
    }
  }
  auto funded = std::make_shared<FundedRequest>(
      FundedRequest{.request = std::move(req), .charge = std::move(charge)});
  jobs_[id] = Entry{.status = status,
                    .ttl_s = effective_ttl,
                    .request = std::move(funded),
                    .content = nullptr,
                    .content_charge = nullptr,
                    .spill_path = {},
                    .meta_charge = std::move(meta)};
  return status;
}

bool VideoJobStore::StartJob(std::string_view job_id, std::int64_t now_epoch_s) {
  if (!IsValidVideoJobId(job_id)) {
    return false;
  }
  const std::scoped_lock lock(mutex_);
  PruneExpiredLocked(now_epoch_s);
  auto it = jobs_.find(std::string(job_id));
  if (it == jobs_.end() || it->second.status.state != VideoJobState::kQueued) {
    return false;
  }
  it->second.status.state = VideoJobState::kRunning;
  return true;
}

std::shared_ptr<const VideoJobRequest> VideoJobStore::GetJobRequest(std::string_view job_id) const {
  if (!IsValidVideoJobId(job_id)) {
    return nullptr;
  }
  const std::scoped_lock lock(mutex_);
  auto it = jobs_.find(std::string(job_id));
  if (it == jobs_.end() || !it->second.request) {
    return nullptr;
  }
  return {it->second.request, &it->second.request->request};
}

bool VideoJobStore::CompleteJob(std::string_view job_id, std::vector<std::byte> mp4_bytes,
                                std::int64_t now_epoch_s, RequestMemory* memory) {
  if (!IsValidVideoJobId(job_id)) {
    std::vector<std::byte>().swap(mp4_bytes);
    return false;
  }
  const auto fail = [&](Entry& entry, std::int64_t ttl, std::string_view message) {
    std::vector<std::byte>().swap(mp4_bytes);
    entry.status.state = VideoJobState::kFailed;
    entry.status.completed_at = now_epoch_s;
    entry.status.expires_at = now_epoch_s + ttl;
    entry.status.content_available = false;
    entry.content.reset();
    RemoveSpillLocked(entry);
    SetErrorLocked(entry, message);
  };
  const auto find_live = [&]() {
    PruneExpiredLocked(now_epoch_s);
    auto it = jobs_.find(std::string(job_id));
    if (it != jobs_.end() && IsTerminalVideoJobState(it->second.status.state)) {
      it = jobs_.end();
    }
    return it;
  };
  std::filesystem::path spill_dir;
  {
    const std::scoped_lock lock(mutex_);
    auto it = find_live();
    if (it == jobs_.end()) {
      std::vector<std::byte>().swap(mp4_bytes);
      return false;
    }
    const std::int64_t ttl = it->second.ttl_s > 0 ? it->second.ttl_s : kRetentionSeconds;
    // The store's reference to the request goes first, so its bytes (once
    // the executor has dropped its own) fund the result.
    it->second.request.reset();
    it->second.content_charge.reset();
    RemoveSpillLocked(it->second);
    if (mp4_bytes.empty()) {
      fail(it->second, ttl, "generated video output is empty");
      return false;
    }
    if (!spill_dir_.empty() && spill_budget_bytes_ > 0 && mp4_bytes.size() > spill_budget_bytes_) {
      fail(it->second, ttl,
           std::format("generated video ({} bytes) exceeds video spill budget ({} bytes)",
                       mp4_bytes.size(), spill_budget_bytes_));
      return false;
    }
    spill_dir = spill_dir_;
  }
  // When a spill directory is configured, spill the completed MP4 to disk
  // outside the store's lock so retained results never stay pinned in RAM
  // across retention_hours (M3.5 P8 / MediaAPI).
  if (!spill_dir.empty()) {
    const std::uint64_t bytes_written = mp4_bytes.size();
    auto spilled = WriteSpillAtomic(spill_dir, job_id, mp4_bytes);
    std::vector<std::byte>().swap(mp4_bytes);
    const std::scoped_lock lock(mutex_);
    auto it = find_live();
    if (it == jobs_.end()) {
      if (spilled) {
        std::error_code ec;
        std::filesystem::remove(*spilled, ec);
      }
      return false;
    }
    const std::int64_t ttl = it->second.ttl_s > 0 ? it->second.ttl_s : kRetentionSeconds;
    if (!spilled) {
      fail(it->second, ttl, spilled.error());
      return false;
    }
    if (spill_budget_bytes_ > 0 && bytes_written > spill_budget_bytes_) {
      std::error_code ec;
      std::filesystem::remove(*spilled, ec);
      fail(it->second, ttl,
           std::format("generated video ({} bytes) exceeds video spill budget ({} bytes)",
                       bytes_written, spill_budget_bytes_));
      return false;
    }
    it->second.content.reset();
    it->second.content_charge.reset();
    RemoveSpillLocked(it->second);
    it->second.spill_path = std::move(*spilled);
    it->second.spilled_bytes = bytes_written;
    it->second.last_accessed_at = now_epoch_s;
    spilled_bytes_ += bytes_written;
    it->second.status.state = VideoJobState::kCompleted;
    it->second.status.completed_at = now_epoch_s;
    it->second.status.expires_at = now_epoch_s + ttl;
    it->second.status.content_available = true;
    EnforceSpillBudgetLocked(job_id);
    return true;
  }
  // Charged outside the store's lock: on the driver's thread the charge may
  // grow the request memory through the reclaim order (GPU and disk work),
  // and intake takes the store's lock under the server's.
  std::shared_ptr<MemoryCharge> content_charge;
  bool funded = true;
  std::uint64_t held_bytes = 0;
  if (memory != nullptr && mp4_bytes.capacity() > 0) {
    content_charge = std::make_shared<MemoryCharge>();
    held_bytes = std::max<std::uint64_t>(mp4_bytes.size(), mp4_bytes.capacity());
    funded = content_charge->Add(*memory, held_bytes);
  }
  const std::scoped_lock lock(mutex_);
  auto it = find_live();
  if (it == jobs_.end()) {
    std::vector<std::byte>().swap(mp4_bytes);
    return false;
  }
  const std::int64_t ttl = it->second.ttl_s > 0 ? it->second.ttl_s : kRetentionSeconds;
  if (!funded) {
    // The job fails with a recorded error rather than holding bytes past
    // capacity: the result is not persisted, so the reclaim order cannot
    // spill it, and a job that cannot be served must say so (D-102).
    fail(it->second, ttl,
         std::format("the request memory cannot hold the {}-byte generated video", held_bytes));
    return false;
  }
  it->second.content_charge = std::move(content_charge);
  it->second.status.state = VideoJobState::kCompleted;
  it->second.status.completed_at = now_epoch_s;
  it->second.status.expires_at = now_epoch_s + ttl;
  it->second.status.content_available = true;
  it->second.content = std::make_shared<const std::vector<std::byte>>(std::move(mp4_bytes));
  return true;
}

bool VideoJobStore::FailJob(std::string_view job_id, std::string_view error_message,
                            std::int64_t now_epoch_s) {
  if (!IsValidVideoJobId(job_id)) {
    return false;
  }
  const std::scoped_lock lock(mutex_);
  PruneExpiredLocked(now_epoch_s);
  auto it = jobs_.find(std::string(job_id));
  if (it == jobs_.end() || it->second.status.state == VideoJobState::kExpired) {
    return false;
  }
  const std::int64_t ttl = it->second.ttl_s > 0 ? it->second.ttl_s : kRetentionSeconds;
  it->second.status.state = VideoJobState::kFailed;
  it->second.status.completed_at = now_epoch_s;
  it->second.status.expires_at = now_epoch_s + ttl;
  it->second.status.content_available = false;
  SetErrorLocked(it->second, error_message);
  it->second.content.reset();
  it->second.content_charge.reset();
  RemoveSpillLocked(it->second);
  it->second.request.reset();
  return true;
}

bool VideoJobStore::CancelJob(std::string_view job_id, std::int64_t now_epoch_s) {
  if (!IsValidVideoJobId(job_id)) {
    return false;
  }
  const std::scoped_lock lock(mutex_);
  PruneExpiredLocked(now_epoch_s);
  auto it = jobs_.find(std::string(job_id));
  if (it == jobs_.end() || it->second.status.state == VideoJobState::kExpired) {
    return false;
  }
  const std::int64_t ttl = it->second.ttl_s > 0 ? it->second.ttl_s : kRetentionSeconds;
  it->second.status.state = VideoJobState::kCancelled;
  it->second.status.completed_at = now_epoch_s;
  it->second.status.expires_at = now_epoch_s + ttl;
  it->second.status.content_available = false;
  it->second.content.reset();
  it->second.content_charge.reset();
  RemoveSpillLocked(it->second);
  it->second.request.reset();
  return true;
}

std::optional<VideoJobStatus> VideoJobStore::GetJob(std::string_view job_id,
                                                    std::int64_t now_epoch_s) {
  if (!IsValidVideoJobId(job_id)) {
    return std::nullopt;
  }
  const std::scoped_lock lock(mutex_);
  PruneExpiredLocked(now_epoch_s);
  auto it = jobs_.find(std::string(job_id));
  if (it == jobs_.end()) {
    return std::nullopt;
  }
  return it->second.status;
}

std::expected<VideoJobStore::FundedContent, Error> VideoJobStore::GetContentResult(
    std::string_view job_id, std::int64_t now_epoch_s, RequestMemory* memory) {
  const auto not_found = []() {
    return std::unexpected(Error{.status = 404,
                                 .type = "not_found_error",
                                 .message = "video content not found or already retrieved",
                                 .param = {},
                                 .code = "content_not_found"});
  };
  if (!IsValidVideoJobId(job_id)) {
    return not_found();
  }
  std::filesystem::path spill_path;
  std::uint64_t expected_size = 0;
  {
    const std::scoped_lock lock(mutex_);
    PruneExpiredLocked(now_epoch_s);
    auto it = jobs_.find(std::string(job_id));
    if (it == jobs_.end() || it->second.status.state != VideoJobState::kCompleted) {
      return not_found();
    }
    it->second.last_accessed_at = std::max(it->second.last_accessed_at, now_epoch_s);
    if (it->second.content) {
      return FundedContent{
          .body = {},
          .charge = {},
          .shared_body = it->second.content,
          .shared_charge = it->second.content_charge,
      };
    }
    if (it->second.spill_path.empty()) {
      return not_found();
    }
    spill_path = it->second.spill_path;
    expected_size = it->second.spilled_bytes;
  }
  // Load spilled MP4 outside the mutex; charge RequestMemory only for the
  // duration of this content response.
  MemoryCharge charge;
  if (memory != nullptr && expected_size > 0) {
    if (!charge.Add(*memory, expected_size)) {
      return std::unexpected(
          Error{.status = 503,
                .type = "server_error",
                .message = "the request memory is busy and cannot load the spilled video",
                .param = {},
                .code = "request_memory_busy"});
    }
  }
  auto loaded = ReadSpillFile(spill_path, expected_size);
  if (!loaded) {
    return not_found();
  }
  return FundedContent{
      .body = std::move(*loaded),
      .charge = std::move(charge),
      .shared_body = nullptr,
      .shared_charge = nullptr,
  };
}

std::optional<VideoJobStore::FundedContent> VideoJobStore::GetContent(std::string_view job_id,
                                                                      std::int64_t now_epoch_s,
                                                                      RequestMemory* memory) {
  auto result = GetContentResult(job_id, now_epoch_s, memory);
  if (!result) return std::nullopt;
  return std::move(*result);
}

bool VideoJobStore::DeleteJob(std::string_view job_id) {
  if (!IsValidVideoJobId(job_id)) {
    return false;
  }
  const std::scoped_lock lock(mutex_);
  auto it = jobs_.find(std::string(job_id));
  if (it == jobs_.end()) {
    return false;
  }
  RemoveSpillLocked(it->second);
  jobs_.erase(it);
  return true;
}

std::size_t VideoJobStore::PruneExpired(std::int64_t now_epoch_s) {
  const std::scoped_lock lock(mutex_);
  return PruneExpiredLocked(now_epoch_s);
}

std::size_t VideoJobStore::PruneExpiredLocked(std::int64_t now_epoch_s) {
  std::size_t pruned = 0;
  for (auto it = jobs_.begin(); it != jobs_.end();) {
    const auto state = it->second.status.state;
    const bool terminal = IsTerminalVideoJobState(state);
    if (terminal && it->second.status.expires_at > 0 &&
        it->second.status.expires_at <= now_epoch_s) {
      RemoveSpillLocked(it->second);
      it = jobs_.erase(it);
      ++pruned;
    } else {
      ++it;
    }
  }
  return pruned;
}

void VideoJobStore::ExpireBeforeLocked(std::int64_t now_epoch_s) {
  static_cast<void>(PruneExpiredLocked(now_epoch_s));
}

}  // namespace llmp::runtime::api
