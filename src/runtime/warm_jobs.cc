// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/warm_jobs.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <expected>
#include <format>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/json.h"
#include "runtime/api.h"

namespace llmp::runtime {
namespace {

constexpr std::string_view kSubmit = "warm";
constexpr std::string_view kJobs = "warm-jobs";

api::Error Refused(int status, std::string message) {
  return api::Error{.status = status,
                    .type = status >= 500 ? "server_error" : "invalid_request_error",
                    .message = std::move(message),
                    .param = {},
                    .code = {}};
}

}  // namespace

WarmPlan PlanWarmStep(std::span<const WarmExtent> extents, std::uint64_t free_bytes,
                      std::uint64_t evicting_bytes, std::uint64_t chunk_bytes) {
  WarmPlan plan;
  WarmStepReport& report = plan.report;
  report.free_bytes = free_bytes;
  bool absent = false;
  bool stopped = chunk_bytes == 0;
  bool in_flight = false;  // the batch ended, empty, at an extent in flight
  for (std::size_t i = 0; i < extents.size(); ++i) {
    const WarmExtent& extent = extents[i];
    ++report.weight_extents;
    report.weight_bytes += extent.bytes;
    if (extent.state == WarmExtent::State::kResident) {
      ++report.resident_extents;
      report.resident_bytes += extent.bytes;
      continue;
    }
    absent = true;
    if (stopped) continue;
    if (extent.state == WarmExtent::State::kInFlight) {
      stopped = true;
      if (plan.batch.empty()) {
        report.next_bytes = extent.bytes;
        in_flight = true;
      }
      continue;
    }
    const bool fits = plan.batch_bytes + extent.bytes <= free_bytes;
    const bool within = plan.batch.empty() || plan.batch_bytes + extent.bytes <= chunk_bytes;
    if (!fits || !within) {
      stopped = true;
      if (plan.batch.empty()) report.next_bytes = extent.bytes;
      continue;
    }
    plan.batch.push_back(i);
    plan.batch_bytes += extent.bytes;
  }
  using Outcome = WarmStepReport::Outcome;
  if (!absent) {
    report.outcome = Outcome::kResident;
  } else if (chunk_bytes == 0 || !plan.batch.empty()) {
    report.outcome = Outcome::kProgress;
  } else if (in_flight || report.next_bytes <= free_bytes + evicting_bytes) {
    // The next extent is moving already (another reader's load, or its own
    // eviction), or the releases in flight make its room: wait for them.
    report.outcome = Outcome::kWaiting;
  } else {
    report.outcome = Outcome::kNoRoom;
  }
  return plan;
}

std::string_view ToString(WarmStatus status) {
  switch (status) {
    case WarmStatus::kQueued:
      return "queued";
    case WarmStatus::kRunning:
      return "running";
    case WarmStatus::kDone:
      return "done";
    case WarmStatus::kFailed:
      return "failed";
    case WarmStatus::kCancelled:
      return "cancelled";
  }
  return "unknown";
}

bool WarmJobs::Handles(std::string_view query) {
  return query == kSubmit || query == kJobs ||
         (query.starts_with(kJobs) && query.size() > kJobs.size() && query[kJobs.size()] == '/');
}

WarmJob* WarmJobs::Find(std::string_view id) {
  for (auto& [model, job] : jobs_) {
    if (job.id == id) return &job;
  }
  return nullptr;
}

std::optional<WarmJob> WarmJobs::Get(std::string_view id) const {
  for (const auto& [model, job] : jobs_) {
    if (job.id == id) return job;
  }
  return std::nullopt;
}

std::vector<WarmJob> WarmJobs::List() const {
  std::vector<WarmJob> out;
  out.reserve(jobs_.size());
  for (const auto& [model, job] : jobs_) out.push_back(job);
  // By submission: "warm-N" by N.
  std::ranges::sort(out, [](const WarmJob& a, const WarmJob& b) {
    return a.id.size() != b.id.size() ? a.id.size() < b.id.size() : a.id < b.id;
  });
  return out;
}

void WarmJobs::Apply(WarmJob& job, const WarmStepReport& report) {
  job.weight_bytes = report.weight_bytes;
  job.resident_bytes = report.resident_bytes;
  job.weight_extents = report.weight_extents;
  job.resident_extents = report.resident_extents;
  job.free_bytes = report.free_bytes;
}

void WarmJobs::Finish(WarmJob& job, WarmStatus status, std::string reason) {
  job.status = status;
  job.reason = std::move(reason);
  const bool head = !queue_.empty() && queue_.front() == job.model;
  std::erase(queue_, job.model);
  if (head) wait_until_ = {};
}

std::expected<WarmJob, api::Error> WarmJobs::Start(WarmJob& job, WarmNode& node) {
  // An attempt afresh: its own work counted from zero, its progress sized
  // now (reading nothing), so a model already resident is done at once.
  job.status = WarmStatus::kQueued;
  job.reason.clear();
  ++job.attempts;
  job.warmed_bytes = 0;
  job.steps = 0;
  job.step_seconds = 0;
  job.yields = 0;
  job.conversation_warmed = false;
  queue_.push_back(job.model);
  auto sized = node.Step(job.model, 0);
  if (!sized) {
    Finish(job, WarmStatus::kFailed, sized.error());
    return job;
  }
  Apply(job, *sized);
  if (sized->outcome == WarmStepReport::Outcome::kResident) {
    bool warmed_any = false;
    bool found_any = true;
    if (!job.conversation_handle.empty()) {
      auto conv = node.WarmConversation(job.model, job.conversation_handle, job.principal_scope);
      if (!conv) {
        Finish(job, WarmStatus::kFailed, conv.error());
        return job;
      }
      job.conversation_warmed = *conv;
      warmed_any = true;
      found_any = *conv;
    }
    while (!job.pending_conversations.empty()) {
      const WarmJob::PendingConversation pending = std::move(job.pending_conversations.front());
      job.pending_conversations.erase(job.pending_conversations.begin());
      auto conv = node.WarmConversation(job.model, pending.handle, pending.principal_scope);
      if (!conv) {
        Finish(job, WarmStatus::kFailed, conv.error());
        return job;
      }
      warmed_any = true;
      found_any = found_any && *conv;
    }
    if (warmed_any) {
      Finish(job, WarmStatus::kDone,
             found_any ? "resident: every weight extent and conversation state are in"
                       : "resident: every weight extent is in (conversation handle not found)");
    } else {
      Finish(job, WarmStatus::kDone, "resident: every weight extent is in");
    }
  }
  return job;
}

std::expected<WarmJob, api::Error> WarmJobs::Submit(std::string_view model, WarmNode& node) {
  return Submit(WarmRequest{.model = std::string(model),
                            .conversation_handle = std::nullopt,
                            .principal_scope = {}},
                node);
}

std::expected<WarmJob, api::Error> WarmJobs::Submit(const WarmRequest& request, WarmNode& node) {
  if (auto refusal = node.Refusal(request.model)) return std::unexpected(std::move(*refusal));
  auto found = jobs_.find(request.model);
  if (found == jobs_.end()) {
    WarmJob job;
    job.id = std::format("warm-{}", next_id_++);
    job.model = request.model;
    if (request.conversation_handle && !request.conversation_handle->empty()) {
      job.conversation_handle = *request.conversation_handle;
    }
    job.principal_scope = request.principal_scope;
    found = jobs_.emplace(job.model, std::move(job)).first;
  } else if (found->second.active()) {
    if (request.conversation_handle && !request.conversation_handle->empty()) {
      const bool matches_primary = found->second.principal_scope == request.principal_scope &&
                                   found->second.conversation_handle == *request.conversation_handle;
      const bool matches_pending = std::ranges::any_of(
          found->second.pending_conversations, [&](const WarmJob::PendingConversation& p) {
            return p.principal_scope == request.principal_scope &&
                   p.handle == *request.conversation_handle;
          });
      if (!matches_primary && !matches_pending) {
        if (found->second.conversation_handle.empty() &&
            found->second.pending_conversations.empty()) {
          found->second.principal_scope = request.principal_scope;
          found->second.conversation_handle = *request.conversation_handle;
          found->second.conversation_warmed = false;
        } else {
          found->second.pending_conversations.push_back(
              {.principal_scope = request.principal_scope,
               .handle = *request.conversation_handle});
        }
      }
    }
    return found->second;  // idempotent: the job under way, as it is
  } else {
    found->second.conversation_handle = request.conversation_handle.value_or(std::string{});
    found->second.principal_scope = request.principal_scope;
    found->second.conversation_warmed = false;
    found->second.pending_conversations.clear();
  }
  return Start(found->second, node);
}

std::expected<WarmJob, api::Error> WarmJobs::Retry(std::string_view id, WarmNode& node) {
  WarmJob* job = Find(id);
  if (job == nullptr) return std::unexpected(Refused(404, "no such warm job"));
  if (job->active()) return *job;
  if (auto refusal = node.Refusal(job->model)) return std::unexpected(std::move(*refusal));
  return Start(*job, node);
}

std::expected<WarmJob, api::Error> WarmJobs::Cancel(std::string_view id) {
  WarmJob* job = Find(id);
  if (job == nullptr) return std::unexpected(Refused(404, "no such warm job"));
  if (job->status == WarmStatus::kCancelled) return *job;
  if (!job->active()) {
    return std::unexpected(
        Refused(409, std::format("the warm job has ended ({})", ToString(job->status))));
  }
  // What it read stays resident as any other cache: a cancellation releases
  // the job, it evicts nothing (D-007).
  Finish(*job, WarmStatus::kCancelled, "cancelled");
  return *job;
}

std::optional<std::chrono::milliseconds> WarmJobs::Due(Clock::time_point now) const {
  if (queue_.empty()) return std::nullopt;
  if (now >= wait_until_) return std::chrono::milliseconds{0};
  return std::chrono::ceil<std::chrono::milliseconds>(wait_until_ - now);
}

void WarmJobs::Step(WarmNode& node, Clock::time_point now) {
  if (!Ready(now)) return;
  WarmJob& job = jobs_.at(queue_.front());
  job.status = WarmStatus::kRunning;
  auto step = node.Step(job.model, chunk_bytes_);
  if (!step) {
    Finish(job, WarmStatus::kFailed, step.error());
    return;
  }
  Apply(job, *step);
  if (step->read) ++job.steps;
  job.warmed_bytes += step->loaded_bytes;
  job.step_seconds += step->seconds;
  switch (step->outcome) {
    case WarmStepReport::Outcome::kResident: {
      bool warmed_any = false;
      bool found_any = true;
      if (!job.conversation_handle.empty() && !job.conversation_warmed) {
        auto conv = node.WarmConversation(job.model, job.conversation_handle, job.principal_scope);
        if (!conv) {
          Finish(job, WarmStatus::kFailed, conv.error());
          return;
        }
        job.conversation_warmed = *conv;
        warmed_any = true;
        found_any = *conv;
      }
      while (!job.pending_conversations.empty()) {
        const WarmJob::PendingConversation pending = std::move(job.pending_conversations.front());
        job.pending_conversations.erase(job.pending_conversations.begin());
        auto conv = node.WarmConversation(job.model, pending.handle, pending.principal_scope);
        if (!conv) {
          Finish(job, WarmStatus::kFailed, conv.error());
          return;
        }
        warmed_any = true;
        found_any = found_any && *conv;
      }
      if (warmed_any) {
        Finish(job, WarmStatus::kDone,
               found_any ? "resident: every weight extent and conversation state are in"
                         : "resident: every weight extent is in (conversation handle not found)");
        return;
      }
      Finish(job, WarmStatus::kDone, "resident: every weight extent is in");
      return;
    }
    case WarmStepReport::Outcome::kNoRoom:
      Finish(job, WarmStatus::kFailed,
             std::format("no free room: the next weight extent needs {} bytes, {} are free",
                         step->next_bytes, step->free_bytes));
      return;
    case WarmStepReport::Outcome::kWaiting:
      // Its next extent or the room for it is in flight (another reader's
      // load, releases under way): it steps again kWaitRetry on.
      wait_until_ = now + kWaitRetry;
      return;
    case WarmStepReport::Outcome::kProgress:
      if (step->loaded_bytes == 0) {
        // A step that read nothing would only spin the driver.
        Finish(job, WarmStatus::kFailed, "a warm step made no progress");
        return;
      }
      wait_until_ = {};
      return;
  }
}

void WarmJobs::Yielded() {
  if (queue_.empty()) return;
  ++jobs_.at(queue_.front()).yields;
}

std::string WarmJobs::Render(const WarmJob& job, std::string_view viewer_scope) {
  std::string out = "{\"id\":";
  base::json::AppendQuoted(job.id, out);
  out += ",\"model\":";
  base::json::AppendQuoted(job.model, out);
  out += std::format(",\"status\":\"{}\",\"reason\":", ToString(job.status));
  if (job.reason.empty()) {
    out += "null";
  } else {
    base::json::AppendQuoted(job.reason, out);
  }
  const std::uint64_t needed =
      job.weight_bytes > job.resident_bytes ? job.weight_bytes - job.resident_bytes : 0;
  out += std::format(
      ",\"attempts\":{},\"weight_bytes\":{},\"resident_bytes\":{},\"needed_bytes\":{},"
      "\"weight_extents\":{},\"resident_extents\":{},\"free_bytes\":{},\"warmed_bytes\":{},"
      "\"steps\":{},\"step_seconds\":{:.6f},\"yields\":{},\"conversation_handle\":",
      job.attempts, job.weight_bytes, job.resident_bytes, needed, job.weight_extents,
      job.resident_extents, job.free_bytes, job.warmed_bytes, job.steps, job.step_seconds,
      job.yields);
  std::string_view visible_handle;
  bool visible_warmed = false;
  if (!job.conversation_handle.empty() && viewer_scope == job.principal_scope) {
    visible_handle = job.conversation_handle;
    visible_warmed = job.conversation_warmed;
  } else {
    for (const WarmJob::PendingConversation& pending : job.pending_conversations) {
      if (pending.principal_scope == viewer_scope && !pending.handle.empty()) {
        visible_handle = pending.handle;
        break;
      }
    }
  }
  if (visible_handle.empty()) {
    out += "null";
  } else {
    base::json::AppendQuoted(visible_handle, out);
  }
  out += std::format(",\"conversation_warmed\":{}}}", visible_warmed ? "true" : "false");
  return out;
}

std::string WarmJobs::RenderList(std::string_view viewer_scope) const {
  std::string out = "{\"jobs\":[";
  bool first = true;
  for (const WarmJob& job : List()) {
    if (!first) out += ',';
    first = false;
    out += Render(job, viewer_scope);
  }
  out += "]}\n";
  return out;
}

std::expected<std::string, api::Error> WarmJobs::Answer(std::string_view query,
                                                        std::string_view body, WarmNode& node,
                                                        std::string_view principal_scope) {
  const auto rendered =
      [principal_scope](
          const std::expected<WarmJob, api::Error>& job) -> std::expected<std::string, api::Error> {
    if (!job) return std::unexpected(job.error());
    return Render(*job, principal_scope) + "\n";
  };
  if (query == kSubmit) {
    auto doc = base::json::Parse(body);
    if (!doc || !doc->root().is_object()) {
      return std::unexpected(Refused(400, "the body must be a JSON object"));
    }
    const auto root = doc->root();
    for (std::size_t i = 0; i < root.size(); ++i) {
      const std::string_view key = root.key(i);
      if (key != "model" && key != "conversation_handle" && key != "continuation_id") {
        return std::unexpected(Refused(400, "unknown field in a warm"));
      }
    }
    const auto model = root.find("model");
    if (!model || !model->is_string() || model->string().empty()) {
      return std::unexpected(Refused(400, "a warm names its \"model\""));
    }
    WarmRequest req{.model = std::string(model->string()),
                    .conversation_handle = std::nullopt,
                    .principal_scope = std::string(principal_scope)};
    const auto ch = root.find("conversation_handle");
    const auto cid = root.find("continuation_id");
    if (ch && !ch->is_null()) {
      if (!ch->is_string() || ch->string().empty()) {
        return std::unexpected(Refused(400, "\"conversation_handle\" must be a non-empty string"));
      }
      req.conversation_handle = std::string(ch->string());
    }
    if (cid && !cid->is_null()) {
      if (!cid->is_string() || cid->string().empty()) {
        return std::unexpected(Refused(400, "\"continuation_id\" must be a non-empty string"));
      }
      if (req.conversation_handle && *req.conversation_handle != cid->string()) {
        return std::unexpected(
            Refused(400, "\"conversation_handle\" and \"continuation_id\" must match"));
      }
      req.conversation_handle = std::string(cid->string());
    }
    return rendered(Submit(req, node));
  }
  if (query == kJobs) return RenderList(principal_scope);
  if (!Handles(query)) return std::unexpected(Refused(404, "no such route"));
  std::string_view rest = query.substr(kJobs.size() + 1);
  const std::size_t slash = rest.find('/');
  const std::string_view id = rest.substr(0, slash);
  const std::string_view action =
      slash == std::string_view::npos ? std::string_view{} : rest.substr(slash + 1);
  if (action.empty() && slash == std::string_view::npos) {
    auto job = Get(id);
    if (!job) return std::unexpected(Refused(404, "no such warm job"));
    return Render(*job, principal_scope) + "\n";
  }
  if (action == "cancel") return rendered(Cancel(id));
  if (action == "retry") return rendered(Retry(id, node));
  return std::unexpected(Refused(404, "no such route"));
}

}  // namespace llmp::runtime
