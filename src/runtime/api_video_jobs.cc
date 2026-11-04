// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/json.h"
#include "runtime/api.h"

namespace llmp::runtime::api {
namespace {

namespace json = base::json;

bool IsTerminalVideoJobState(VideoJobState state) noexcept {
  return state == VideoJobState::kCompleted || state == VideoJobState::kFailed ||
         state == VideoJobState::kCancelled || state == VideoJobState::kExpired;
}

}  // namespace

VideoJobStore::~VideoJobStore() {
  const std::scoped_lock lock(mutex_);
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

std::size_t VideoJobStore::size() const noexcept {
  const std::scoped_lock lock(mutex_);
  return jobs_.size();
}

bool IsValidVideoJobId(std::string_view id) {
  if (id.empty() || id.size() > 128) {
    return false;
  }
  for (const char ch : id) {
    const auto c = static_cast<unsigned char>(ch);
    const bool valid = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                       c == '_' || c == '-';
    if (!valid) {
      return false;
    }
  }
  return true;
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
  std::string id = std::format("video_{:016x}", next_id_++);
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
    const std::uint64_t meta_bytes = sizeof(Entry) + id.capacity() * 2 + status.model.capacity();
    if (!meta.Add(*pool, meta_bytes)) {
      --next_id_;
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
  return std::shared_ptr<const VideoJobRequest>(it->second.request, &it->second.request->request);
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
    SetErrorLocked(entry, message);
  };
  const auto find_live = [&]() {
    PruneExpiredLocked(now_epoch_s);
    auto it = jobs_.find(std::string(job_id));
    if (it != jobs_.end() && (it->second.status.state == VideoJobState::kExpired ||
                              it->second.status.state == VideoJobState::kCancelled)) {
      it = jobs_.end();
    }
    return it;
  };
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
    if (mp4_bytes.empty()) {
      fail(it->second, ttl, "generated video output is empty");
      return false;
    }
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

std::optional<VideoJobStore::FundedContent> VideoJobStore::GetContent(std::string_view job_id,
                                                                      std::int64_t now_epoch_s) {
  if (!IsValidVideoJobId(job_id)) {
    return std::nullopt;
  }
  const std::scoped_lock lock(mutex_);
  PruneExpiredLocked(now_epoch_s);
  auto it = jobs_.find(std::string(job_id));
  if (it == jobs_.end() || it->second.status.state != VideoJobState::kCompleted ||
      !it->second.content) {
    return std::nullopt;
  }
  return FundedContent{
      .body = {},
      .charge = {},
      .shared_body = it->second.content,
      .shared_charge = it->second.content_charge,
  };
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
