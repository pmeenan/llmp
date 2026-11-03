// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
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

}  // namespace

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

std::expected<VideoJobStatus, Error> VideoJobStore::CreateJob(VideoJobRequest req,
                                                              std::int64_t now_epoch_s,
                                                              std::int64_t ttl_s,
                                                              MemoryCharge charge) {
  const std::scoped_lock lock(mutex_);
  PruneExpiredLocked(now_epoch_s);
  const std::int64_t effective_ttl = ttl_s > 0 ? ttl_s : kRetentionSeconds;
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
  auto funded = std::make_shared<FundedRequest>(
      FundedRequest{.request = std::move(req), .charge = std::move(charge)});
  jobs_[id] = Entry{.status = status,
                    .ttl_s = effective_ttl,
                    .request = std::move(funded),
                    .content = nullptr,
                    .content_charge = nullptr};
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
  const std::scoped_lock lock(mutex_);
  PruneExpiredLocked(now_epoch_s);
  auto it = jobs_.find(std::string(job_id));
  if (it == jobs_.end() || it->second.status.state == VideoJobState::kExpired ||
      it->second.status.state == VideoJobState::kCancelled) {
    std::vector<std::byte>().swap(mp4_bytes);
    return false;
  }
  const std::int64_t ttl = it->second.ttl_s > 0 ? it->second.ttl_s : kRetentionSeconds;
  it->second.request.reset();
  it->second.content_charge.reset();
  if (mp4_bytes.empty()) {
    std::vector<std::byte>().swap(mp4_bytes);
    it->second.status.state = VideoJobState::kFailed;
    it->second.status.completed_at = now_epoch_s;
    it->second.status.expires_at = now_epoch_s + ttl;
    it->second.status.error_message = "generated video output is empty";
    it->second.status.content_available = false;
    it->second.content.reset();
    return false;
  }
  if (memory != nullptr && mp4_bytes.capacity() > 0) {
    auto content_charge = std::make_shared<MemoryCharge>();
    const std::uint64_t held_bytes =
        std::max<std::uint64_t>(mp4_bytes.size(), mp4_bytes.capacity());
    if (!content_charge->Add(*memory, held_bytes)) {
      std::vector<std::byte>().swap(mp4_bytes);
      it->second.status.state = VideoJobState::kFailed;
      it->second.status.completed_at = now_epoch_s;
      it->second.status.expires_at = now_epoch_s + ttl;
      it->second.status.error_message =
          "generated video output exceeds the server's request-memory capacity";
      it->second.status.content_available = false;
      it->second.content.reset();
      return false;
    }
    it->second.content_charge = std::move(content_charge);
  }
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
  it->second.status.error_message = std::string(error_message);
  it->second.status.content_available = false;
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

std::optional<VideoJobStore::FundedContent> VideoJobStore::TakeJobContent(
    std::string_view job_id, std::int64_t now_epoch_s) {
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
  it->second.status.content_available = false;
  auto shared_body = std::move(it->second.content);
  auto shared_charge = std::move(it->second.content_charge);
  return FundedContent{
      .body = {},
      .charge = {},
      .shared_body = std::move(shared_body),
      .shared_charge = std::move(shared_charge),
  };
}

bool VideoJobStore::DeleteJob(std::string_view job_id) {
  if (!IsValidVideoJobId(job_id)) {
    return false;
  }
  const std::scoped_lock lock(mutex_);
  return jobs_.erase(std::string(job_id)) > 0;
}

std::size_t VideoJobStore::PruneExpired(std::int64_t now_epoch_s) {
  const std::scoped_lock lock(mutex_);
  return PruneExpiredLocked(now_epoch_s);
}

std::size_t VideoJobStore::PruneExpiredLocked(std::int64_t now_epoch_s) {
  std::size_t pruned = 0;
  for (auto it = jobs_.begin(); it != jobs_.end();) {
    const auto state = it->second.status.state;
    const bool terminal = state == VideoJobState::kCompleted || state == VideoJobState::kFailed ||
                          state == VideoJobState::kCancelled || state == VideoJobState::kExpired;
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
