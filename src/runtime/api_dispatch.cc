// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include <poll.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <expected>
#include <format>
#include <functional>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "base/json.h"
#include "base/trace.h"
#include "runtime/api_server_internal.h"
#include "runtime/decision_record.h"
#include "runtime/metrics.h"
#include "scheduler/cohort_policy.h"

namespace llmp::runtime::api {
using server_detail::kListenerTag;
using server_detail::kMaxEmptyPauses;
using server_detail::kStopTag;
using server_detail::kTrimAfterBytes;
using server_detail::kWakeTag;
using server_detail::Readable;
using server_detail::Refusal;
using server_detail::Seconds;

namespace {
// A request's breakdown (M6 S2) as two spans over its life on the request
// track: its times in microseconds, then its paging's bytes. Counts only
// (D-014); a negative remainder (a part counted twice: a defect) shows as 0
// here and signed in the log.
void TraceBreakdown(std::string_view model, std::uint64_t queued, std::uint64_t ended,
                    const RequestBreakdown::Report& parts) {
  namespace trace = base::trace;
  const auto us = [](double seconds) {
    return seconds > 0 ? static_cast<std::uint64_t>(seconds * 1e6) : std::uint64_t{0};
  };
  trace::RecordSpan(trace::Track::kRequest, "breakdown", model, queued, ended,
                    {{.key = "queue_us", .value = us(parts.queue)},
                     {.key = "paging_us", .value = us(parts.paging)},
                     {.key = "first_token_us", .value = us(parts.first_token)},
                     {.key = "compute_us", .value = us(parts.compute)},
                     {.key = "paused_us", .value = us(parts.paused)},
                     {.key = "other_us", .value = us(parts.other)},
                     {.key = "pauses", .value = parts.pauses},
                     {.key = "swaps", .value = parts.swaps}});
  trace::RecordSpan(trace::Track::kRequest, "paged", model, queued, ended,
                    {{.key = "restore_us", .value = us(parts.restore)},
                     {.key = "read_bytes", .value = parts.read_bytes},
                     {.key = "written_bytes", .value = parts.written_bytes},
                     {.key = "ttft_us", .value = us(parts.time_to_first_token.value_or(0))}});
}
}  // namespace
// ---------------------------------------------------------------- driver

void Server::AdjustSpeechInflight(int delta) {
  const std::scoped_lock lock(mutex_);
  if (delta > 0) {
    speech_inflight_ += static_cast<std::size_t>(delta);
  } else {
    const auto dec = static_cast<std::size_t>(-delta);
    speech_inflight_ = speech_inflight_ > dec ? speech_inflight_ - dec : 0;
    drained_.notify_all();
  }
}

void Server::ReleaseSpeechInflightLocked() {
  if (speech_inflight_ > 0) {
    --speech_inflight_;
  }
}

void Server::AdjustSystemOneInflight(int delta) {
  const std::scoped_lock lock(mutex_);
  if (delta > 0) {
    systemone_inflight_ += static_cast<std::size_t>(delta);
  } else if (delta < 0) {
    const auto dec = static_cast<std::size_t>(-delta);
    systemone_inflight_ = systemone_inflight_ > dec ? systemone_inflight_ - dec : 0;
  }
  drained_.notify_all();
}

void Server::ReleaseSystemOneInflightLocked() {
  if (systemone_inflight_ > 0) {
    --systemone_inflight_;
  }
}

void Server::AdjustCoopInflight(int delta) {
  const std::scoped_lock lock(mutex_);
  if (delta > 0) {
    coop_inflight_ += static_cast<std::size_t>(delta);
  } else {
    const auto dec = static_cast<std::size_t>(-delta);
    coop_inflight_ = coop_inflight_ > dec ? coop_inflight_ - dec : 0;
    drained_.notify_all();
  }
}

void Server::ReleaseCoopInflightLocked() {
  if (coop_inflight_ > 0) {
    --coop_inflight_;
  }
}

void Server::AdjustHeadReading(int delta) {
  const std::scoped_lock lock(mutex_);
  if (delta > 0) {
    reading_head_ += static_cast<std::size_t>(delta);
  } else {
    const auto dec = static_cast<std::size_t>(-delta);
    reading_head_ = reading_head_ > dec ? reading_head_ - dec : 0;
    drained_.notify_all();
  }
}

Server::CoalesceState Server::coalesce_state() const {
  const std::scoped_lock lock(mutex_);
  return {.queued = queue_.size(),
          .reading_head = reading_head_,
          .speech = speech_inflight_,
          .systemone = systemone_inflight_,
          .cooperative = coop_inflight_,
          .armed = coalesce_armed_,
          .expired = coalesce_expired_};
}

void Server::ProcessPendingRelease() {
  std::vector<PendingRelease> releases;
  bool idle = false;
  {
    const std::scoped_lock lock(mutex_);
    if (!ReleaseWaitingLocked()) return;  // none, or their clients all left
    releases.swap(pending_releases_);
    // Idle: nothing runs and nothing queued would start (a request parked
    // until its client reads would not). Queued work is never held back
    // for a release (the starvation bound comes first, D-102): it is
    // answered busy instead.
    idle = running_.empty() && dispatching_ == 0 && queue_.empty() && suspended_.empty();
  }
  // The backend may still find state held: a continuation parked until its
  // client reads, which may be never; the release does not wait for it.
  auto report = idle ? backend_.ReleaseWorkingSet("http")
                     : std::expected<ReleaseReport, std::string>(std::unexpected("busy"));
  {
    const std::scoped_lock lock(mutex_);
    AnswerReleasesLocked(releases, report);
  }
  WakeIo();
}

void Server::RefusePendingReleases() {
  {
    const std::scoped_lock lock(mutex_);
    if (!ReleaseWaitingLocked()) return;
    std::vector<PendingRelease> releases;
    releases.swap(pending_releases_);
    AnswerReleasesLocked(releases, std::unexpected("busy"));
  }
  WakeIo();
}

void Server::AnswerReleasesLocked(std::span<const PendingRelease> releases,
                                  const std::expected<ReleaseReport, std::string>& report) {
  const bool busy = !report && report.error() == "busy";
  std::string body;
  if (report) {
    std::string quoted_model;
    base::json::AppendQuoted(report->evicted_model, quoted_model);
    std::string models = "[";
    for (std::size_t i = 0; i < report->evicted_models.size(); ++i) {
      if (i != 0) models += ',';
      base::json::AppendQuoted(report->evicted_models[i], models);
    }
    models += ']';
    body = std::format(
        R"({{"evicted_model":{},"evicted_models":{},"spilled_bytes":{},"reclaimed_bytes":{},)"
        R"("released_backings":{}}})",
        quoted_model, models, report->spilled_bytes, report->reclaimed_bytes,
        report->released_backings);
  }
  for (const PendingRelease& release : releases) {
    Channel& ch = *release.channel;
    if (ch.gone) {
      continue;  // its client left while it waited
    }
    if (!report) {
      // Anything other than work in flight is the runtime's own failure
      // to release, reported as such.
      ch.PutError(busy ? server_detail::Refusal(409, "server is busy with active work", "busy")
                       : server_detail::Refusal(500, report.error(), "release_failed"));
    } else {
      ch.PutHead(200, server_detail::kJson, body.size());
      ch.PutBody(body);
      ch.PutEnd();
    }
    if (!ch.dirty) {
      ch.dirty = true;
      dirty_.push_back(ch.connection);
    }
  }
}

void Server::ProcessPendingCloses() {
  std::vector<std::variant<std::weak_ptr<const Arrival>, PendingClose>> events;
  {
    const std::scoped_lock lock(mutex_);
    if (pending_closes_.empty()) return;
    events.swap(pending_closes_);
  }
  // In arrival order, so a close covers the requests queued before it and
  // none queued after. A close is applied whether or not its client is
  // still there; an arrival only while its request waits. Neither lock is
  // held across the backend's bookkeeping (D-007).
  std::vector<PendingClose> closes;
  for (auto& event : events) {
    if (auto* close = std::get_if<PendingClose>(&event)) {
      backend_.CloseContinuation(close->scope, close->handle);
      closes.push_back(std::move(*close));
    } else if (auto arrival = std::get<std::weak_ptr<const Arrival>>(event).lock()) {
      backend_.Arrived(arrival);
    }
  }
  if (closes.empty()) return;
  // Every close is answered alike: it reveals nothing about the handle.
  static constexpr std::string_view kClosed = R"({"status":"ok"})";
  {
    const std::scoped_lock lock(mutex_);
    for (const PendingClose& close : closes) {
      Channel& ch = *close.channel;
      if (ch.gone || ch.ended) continue;
      ch.PutHead(200, server_detail::kJson, kClosed.size());
      ch.PutBody(kClosed);
      ch.PutEnd();
      if (!ch.dirty) {
        ch.dirty = true;
        dirty_.push_back(ch.connection);
      }
    }
  }
  WakeIo();
}

std::expected<std::string, Error> Server::AskNode(std::string_view query, std::string_view body,
                                                  std::string_view principal_scope) {
  auto answer = std::make_shared<NodeAnswer>();
  answer->mutation = query == "priority" || query == "memory" || query == "warm" ||
                     query == "unload" ||
                     (query.starts_with("warm-jobs/") &&
                      (query.ends_with("/cancel") || query.ends_with("/retry")));
  {
    const std::scoped_lock lock(mutex_);
    if (stopping_ || node_closed_) {
      return std::unexpected(server_detail::Refusal(503, "the runtime is stopping"));
    }
    if (options_.stall_fails && !watchdog_.health().healthy)
      return std::unexpected(server_detail::Unresponsive());
    if (node_queries_.size() >= kMaxNodeQueries) {
      return std::unexpected(
          server_detail::Refusal(503, "node queries are waiting for the driver: retry"));
    }
    node_queries_.push_back({.query = std::string(query),
                             .body = std::string(body),
                             .principal_scope = std::string(principal_scope),
                             .answer = answer});
  }
  ready_.Signal();
  drained_.notify_all();  // a cohort paused for its readers answers it now
  std::unique_lock lock(answer->mutex);
  answer->answered.wait(lock, [&] { return answer->reply.has_value(); });
  if (!answer->reply)
    return std::unexpected(server_detail::Refusal(500, "no answer"));  // unreached
  return std::move(*answer->reply);
}

void Server::CloseNodeQueries() {
  const std::scoped_lock lock(mutex_);
  node_closed_ = true;
  RefuseNodeQueriesLocked(server_detail::Refusal(503, "the runtime is stopping"));
}

void Server::ProcessNodeQueries() {
  std::vector<NodeQuery> queries;
  {
    const std::scoped_lock lock(mutex_);
    if (node_queries_.empty()) return;
    queries.swap(node_queries_);
    for (const NodeQuery& q : queries) node_answering_.push_back(q.answer);
  }
  // Neither lock is held across the backend's work (D-007). Each query in
  // turn, so a status after a priority in the same batch sees it.
  std::vector<ModelPriority> priorities;
  for (NodeQuery& q : queries) {
    if (!q.answer->Claim()) continue;  // refused meanwhile: never run
    if (q.query == "ollama-ps") {
      PublishMetrics();
      auto weights = backend_.ResidentWeights();
      std::vector<ModelInfo> active;
      for (const auto& model : models_) {
        auto found = weights.find(model.name);
        auto* row = options_.metrics ? options_.metrics->Find(model.name) : nullptr;
        if (found == weights.end() && (!row || !row->resident)) continue;
        active.push_back(model);
        if (found != weights.end()) active.back().resident_weight_bytes = found->second;
      }
      std::erase_if(ollama_expiry_, [&](const auto& item) {
        return item.second <= std::time(nullptr) ||
               std::ranges::find(active, item.first, &ModelInfo::name) == active.end();
      });
      q.answer->Put(OllamaTagsJson(active, created_, &ollama_expiry_));
      continue;
    }
    if (q.query == "priority") {
      q.answer->Put(SetPriority(q.body));
      continue;
    }
    priorities.clear();
    priorities.reserve(models_.size());
    for (const ModelInfo& model : models_) {
      priorities.push_back({.alias = model.name,
                            .background = options_.background_models.contains(model.name),
                            .configured_background = configured_background_.contains(model.name)});
    }
    q.answer->Put(backend_.DiagnoseScoped(q.query, q.body, priorities, q.principal_scope));
  }
  const std::scoped_lock lock(mutex_);
  node_answering_.clear();
}

void Server::RefuseNodeQueriesLocked(const Error& error) {
  for (NodeQuery& q : node_queries_) q.answer->Refuse(error);
  node_queries_.clear();
  // The batch under way: its reads end refused now; a mutation it has
  // taken up is answered as it ran.
  for (const auto& answer : node_answering_) answer->Refuse(error);
}

std::expected<std::string, Error> Server::SetPriority(std::string_view body) {
  auto doc = base::json::Parse(body);
  if (!doc || !doc->root().is_object()) {
    return std::unexpected(server_detail::Refusal(400, "the body must be a JSON object"));
  }
  const auto root = doc->root();
  for (std::size_t i = 0; i < root.size(); ++i) {
    if (root.key(i) != "model" && root.key(i) != "max_request_class") {
      return std::unexpected(server_detail::Refusal(400, "unknown field in a priority"));
    }
  }
  const auto model = root.find("model");
  if (!model || !model->is_string()) {
    return std::unexpected(server_detail::Refusal(400, "a priority names its \"model\""));
  }
  const std::string name(model->string());
  if (std::ranges::none_of(models_, [&](const ModelInfo& m) { return m.name == name; })) {
    return std::unexpected(server_detail::Refusal(404, "no such model"));
  }
  const auto ceiling = root.find("max_request_class");
  if (!ceiling) {
    return std::unexpected(
        server_detail::Refusal(400, "a priority sets \"max_request_class\" (null: as configured)"));
  }
  bool background = configured_background_.contains(name);
  if (ceiling->is_string() && ceiling->string() == "background") {
    background = true;
  } else if (ceiling->is_string() && ceiling->string() == "interactive") {
    background = false;
  } else if (!ceiling->is_null()) {
    return std::unexpected(server_detail::Refusal(
        400, R"("max_request_class" is "background", "interactive" or null)"));
  }
  const std::scoped_lock lock(mutex_);
  if (background) {
    options_.background_models.insert(name);
  } else {
    options_.background_models.erase(name);
  }
  std::string out = R"({"model":)";
  base::json::AppendQuoted(name, out);
  out += std::format(R"(,"max_request_class":"{}","configured_max_request_class":"{}"}})",
                     background ? "background" : "interactive",
                     configured_background_.contains(name) ? "background" : "interactive");
  out += '\n';
  return out;
}

void Server::RefusePendingClosesLocked(const Error& error, std::vector<std::string>& lines,
                                       std::vector<std::uint64_t>* ended) {
  for (const auto& event : pending_closes_) {
    // An arrival's request is refused with the queue it waits in.
    const auto* close = std::get_if<PendingClose>(&event);
    if (close == nullptr) continue;
    Channel& ch = *close->channel;
    ch.keep_alive = false;
    lines.push_back(std::format("request {}: {}, {}", ch.id, error.status, error.message));
    ch.PutError(error);
    if (ended != nullptr) {
      ended->push_back(ch.connection);
    } else if (!ch.dirty) {
      ch.dirty = true;
      dirty_.push_back(ch.connection);
    }
  }
  pending_closes_.clear();
}

void Server::Respond(Pending& pending, int status, std::string_view content_type, std::string body,
                     std::vector<std::uint8_t> audio, const Error* failure,
                     MemoryCharge resp_charge) {
  Channel& channel = *pending.channel;
  const auto retained = audio.empty() ? body.capacity() : audio.capacity();
  if (resp_charge.bytes() >= retained) {
    resp_charge.ReduceTo(retained);
  } else if (memory_ != nullptr && (!body.empty() || !audio.empty())) {
    resp_charge.Force(*memory_, retained - resp_charge.bytes());
  }
  {
    const std::scoped_lock lock(mutex_);
    blocked_ = false;
    RemoveRunning(pending.channel);
    if (channel.gone || channel.ended) return;
    if (status == 200 && pending.audio_speech && pending.audio_speech->stream) {
      if (!channel.head_sent) channel.PutHead(status, content_type, std::nullopt);
      channel.speech_sent = true;
      channel.audio_offset = 0;
      channel.audio = std::move(audio);
      channel.response = std::move(resp_charge);
      if (pending.audio_speech->MoreSpeech()) {
        // Flush requeues when it frames the last 16 KiB block. With no
        // bytes to frame, the next sentence is ready immediately.
        channel.parked = true;
        parked_.push_back(std::move(pending));
        if (channel.audio.empty()) {
          channel.response.Reset();
          UnparkLocked(channel);
        }
      } else if (channel.audio.empty()) {
        channel.PutEnd();
      }
    } else if (channel.head_sent) {
      if (status == 200)
        channel.PutEnd();
      else
        channel.PutError(failure ? *failure
                                 : server_detail::Refusal(status, "media stream interrupted"));
    } else {
      channel.PutHead(status, content_type, body.size());
      channel.body = std::move(body);
      channel.response = std::move(resp_charge);
      channel.PutEnd();
    }
    if (!channel.dirty) {
      channel.dirty = true;
      dirty_.push_back(channel.connection);
    }
  }
  WakeIo();
}

void Server::Serve(Pending& pending, int wake_fd, const std::function<bool()>& on_wake) {
  const auto started = Clock::now();
  Channel& channel = *pending.channel;
  std::optional<std::string> recovered;
  bool gone = false;
  {
    const std::scoped_lock lock(mutex_);
    if (dispatching_ > 0) {
      --dispatching_;
    }
    gone = channel.gone || channel.ended;
    if (!gone) {
      running_.push_back(pending.channel);
      // Whatever is queued now waits for this request alone: a paused
      // stream yields its place to it (YieldDueLocked).
      blocked_ = true;
      recovered = BeatLocked(Phase::kStarting, 0);
    }
  }
  if (gone) {
    Log(std::format("request {}: the client left while it was queued", channel.id));
    return;
  }
  Recovered(recovered);
  if (channel.realtime) {
    Stream stream(*this, pending, wake_fd, on_wake, started);
    ServeRealtime(pending, stream);
    backend_.AfterResponse();
    Progress(Phase::kIdle, 0);
    return;
  }
  if (pending.route == Route::kCountTokens || pending.route == Route::kGeminiCountTokens) {
    auto tokens = backend_.CountTokens(pending.request);
    const int status = tokens ? 200 : tokens.error().status;
    std::string body = tokens ? (pending.route == Route::kGeminiCountTokens
                                     ? GeminiCountTokensJson(*tokens)
                                     : std::format(R"({{"input_tokens":{}}})", *tokens))
                              : channel.encoder.ErrorBody(tokens.error());
    Respond(pending, status, server_detail::kJson, std::move(body));
    Log(std::format("request {}: {} {} (count_tokens), {} tokens, {:.3f} s", channel.id,
                    pending.request.model, status, tokens ? *tokens : 0,
                    Seconds(Clock::now() - started)));
    backend_.AfterResponse();
    Progress(Phase::kIdle, 0);
    return;
  }
  if (pending.systemone) {
    // Decisions to one model batch (rule 11): the queued requests to this
    // request's model join it, up to what the backend joins in one batch.
    // A decision is single-shot (one prefill and the head), so the batch
    // needs no cohort: it runs once and every member is answered.
    // When concurrent /v1/systemone requests are still reading their HTTP
    // head/body or parsing off-thread, wait up to systemone_coalesce_window
    // for them to land in queue_ so they coalesce into one DecideBatch.
    // When no other systemone request or HTTP head is in flight, this does
    // not wait (zero C1 penalty).
    std::deque<Pending> peers;
    const auto capacity = backend_.DecisionBatchCapacity(pending.systemone->model);
    std::vector<std::optional<std::string>> peer_recovered;
    {
      std::unique_lock lock(mutex_);
      const auto collect_peers = [&] {
        for (auto at = queue_.begin(); at != queue_.end() && 1 + peers.size() < capacity;) {
          if (at->systemone && at->systemone->model == pending.systemone->model &&
              !at->channel->gone) {
            at->channel->queued = false;
            running_.push_back(at->channel);
            // Each peer taken up now: its own start (its deadline and its
            // logged time) and its starting beat, as the first member's.
            at->started = Clock::now();
            peer_recovered.push_back(BeatLocked(Phase::kStarting, 0));
            peers.push_back(std::move(*at));
            at = queue_.erase(at);
          } else {
            ++at;
          }
        }
      };
      collect_peers();
      // Catch concurrent TCP bursts whose subsequent connections haven't
      // completed accept/head read yet without arming the full coalesce wait
      // on truly solo C1 requests (preserves coalesce_state().armed == 0).
      if (capacity > 1 && 1 + peers.size() < capacity &&
          options_.systemone_coalesce_window > std::chrono::milliseconds::zero()) {
        const auto wait_start = Clock::now();
        const auto coalesce_deadline = wait_start + options_.systemone_coalesce_window;
        if (systemone_inflight_ == 0 && reading_head_ == 0) {
          const auto micro_deadline =
              std::min(wait_start + std::chrono::microseconds(750), coalesce_deadline);
          while (!stopping_ && !pending.channel->gone && 1 + peers.size() < capacity &&
                 systemone_inflight_ == 0 && reading_head_ == 0) {
            if (Clock::now() >= micro_deadline) break;
            drained_.wait_until(lock, micro_deadline);
            collect_peers();
          }
        }
        if (!stopping_ && !pending.channel->gone && 1 + peers.size() < capacity &&
            (systemone_inflight_ > 0 || reading_head_ > 0)) {
          ++coalesce_armed_;
          while (!stopping_ && !pending.channel->gone && 1 + peers.size() < capacity &&
                 (systemone_inflight_ > 0 || reading_head_ > 0)) {
            if (Clock::now() >= coalesce_deadline) {
              ++coalesce_expired_;
              break;
            }
            drained_.wait_until(lock, coalesce_deadline);
            collect_peers();
          }
        }
      }
    }
    for (auto& one : peer_recovered) Recovered(one);
    std::vector<Pending*> members{&pending};
    for (auto& peer : peers) members.push_back(&peer);
    std::deque<Stream> streams;
    std::vector<const SystemOneRequest*> requests;
    std::vector<Exchange*> exchanges;
    std::vector<Clock::time_point> starts;
    for (auto* member : members) {
      if (!member->systemone) continue;
      if (member->systemone->decision_attention_layout &&
          !backend_.SupportsDecisionAttentionLayout(member->systemone->model)) {
        if (!std::ranges::contains(member->systemone->ignored, "decision_attention_layout")) {
          member->systemone->ignored.emplace_back("decision_attention_layout");
        }
      }
      starts.push_back(member->started.value_or(started));
      streams.emplace_back(*this, *member, wake_fd, on_wake, starts.back());
      requests.push_back(&*member->systemone);
      exchanges.push_back(&streams.back());
    }
    auto results = backend_.DecideBatch(requests, exchanges);
    for (std::size_t i = 0; i < members.size(); ++i) {
      auto& member = *members[i];
      if (!member.systemone) continue;
      const auto result =
          i < results.size()
              ? std::move(results[i])
              : std::expected<SystemOneResult, Error>(std::unexpected(server_detail::Refusal(
                    500, "the decision batch returned no result", "server_error")));
      const int status = result ? 200 : result.error().status;
      std::string body =
          result ? DecisionJson(result->model.empty() ? member.systemone->model : result->model,
                                *member.systemone, *result)
                 : ErrorJson(result.error());
      Respond(member, status, server_detail::kJson, std::move(body));
      Log(std::format("request {}: {} {} (systemone, a batch of {}), {} answers, {:.3f} s",
                      member.channel->id, member.systemone->model, status, members.size(),
                      result ? result->answers.size() : 0, Seconds(Clock::now() - starts[i])));
    }
    backend_.AfterResponse();
    Progress(Phase::kIdle, 0);
    return;
  }
  // Gather only peers for the same operation and model. Each member retains
  // its own protocol, cancellation state and response.
  const auto text_batch = [&]<class Request>(std::optional<Request> Pending::* field,
                                             std::size_t capacity, auto batch,
                                             std::string_view operation) {
    std::deque<Pending> peers;
    const auto& model = (pending.*field)->model;
    std::vector<std::optional<std::string>> peer_recovered;
    {
      const std::scoped_lock lock(mutex_);
      for (auto at = queue_.begin(); at != queue_.end() && 1 + peers.size() < capacity;) {
        if ((*at).*field && ((*at).*field)->model == model && !at->channel->gone) {
          at->channel->queued = false;
          running_.push_back(at->channel);
          at->started = Clock::now();
          peer_recovered.push_back(BeatLocked(Phase::kStarting, 0));
          peers.push_back(std::move(*at));
          at = queue_.erase(at);
        } else {
          ++at;
        }
      }
    }
    for (auto& one : peer_recovered) Recovered(one);
    std::vector<Pending*> members{&pending};
    for (auto& peer : peers) members.push_back(&peer);
    std::deque<Stream> streams;
    std::vector<const Request*> requests;
    std::vector<Exchange*> exchanges;
    std::vector<Clock::time_point> starts;
    for (auto* member : members) {
      starts.push_back(member->started.value_or(started));
      streams.emplace_back(*this, *member, wake_fd, on_wake, starts.back());
      requests.push_back(&*(member->*field));
      exchanges.push_back(&streams.back());
    }
    auto results = (backend_.*batch)(requests, exchanges);
    for (std::size_t i = 0; i < members.size(); ++i) {
      auto& member = *members[i];
      const auto& request = *(member.*field);
      auto result =
          i < results.size()
              ? std::move(results[i])
              : typename decltype(results)::value_type(std::unexpected(server_detail::Refusal(
                    500, "the backend batch returned no result", "server_error")));
      if (!exchanges[i]->Continue())
        result = std::unexpected(server_detail::Refusal(499, "request cancelled", "cancelled"));
      int status = result ? 200 : result.error().status;
      std::string body;
      MemoryCharge serialization;
      if constexpr (std::is_same_v<Request, EmbeddingRequest>) {
        if (result) {
          auto serialized = EmbeddingJson(member.embedding->ollama ? member.channel->requested_model
                                          : result->model.empty()  ? member.embedding->model
                                                                   : result->model,
                                          *member.embedding, *result, member.channel->id,
                                          memory_.get(), &serialization);
          if (serialized) {
            body = std::move(*serialized);
            if (member.embedding->ollama) {
              const auto parts = member.breakdown.Finish(member.channel->queued_at, Clock::now());
              body.pop_back();
              body += std::format(R"(,"total_duration":{:.0f},"load_duration":{:.0f}}})",
                                  parts.wall * 1e9, parts.paging * 1e9);
            }
          } else {
            status = serialized.error().status;
            body = member.embedding->ollama ? OllamaErrorJson(serialized.error().message)
                                            : ErrorJson(serialized.error());
          }
        } else {
          body = member.embedding->ollama ? OllamaErrorJson(result.error().message)
                                          : ErrorJson(result.error());
        }
        RecordKeepAlive(*member.channel, status);
      } else {
        auto serialized = [&]() -> std::expected<std::string, Error> {
          if (!result) return std::unexpected(result.error());
          if constexpr (std::is_same_v<Request, RerankRequest>)
            return RerankJson(member.channel->id, request, *result);
          else
            return ModerationJson(member.channel->id, request, *result);
        }();
        status = serialized ? 200 : serialized.error().status;
        body = serialized ? std::move(*serialized) : ErrorJson(serialized.error());
      }
      Respond(member, status, server_detail::kJson, std::move(body));
      const auto count = [&]() -> std::size_t {
        if (!result) return 0;
        if constexpr (std::is_same_v<Request, EmbeddingRequest>)
          return result->embeddings.size();
        else if constexpr (std::is_same_v<Request, RerankRequest>)
          return result->scores.size();
        else
          return result->results.size();
      }();
      Log(std::format("request {}: {} {} ({}, a batch of {}), {} {}, {:.3f} s", member.channel->id,
                      model, status, operation, members.size(), count,
                      std::is_same_v<Request, EmbeddingRequest> ? "vectors" : "results",
                      Seconds(Clock::now() - starts[i])));
    }
    backend_.AfterResponse();
    Progress(Phase::kIdle, 0);
  };
  if (pending.rerank)
    return text_batch(&Pending::rerank, backend_.RerankBatchCapacity(pending.rerank->model),
                      &Backend::RerankBatch, "rerank");
  if (pending.moderation)
    return text_batch(&Pending::moderation,
                      backend_.ModerationBatchCapacity(pending.moderation->model),
                      &Backend::ModerateBatch, "moderation");
  if (pending.embedding)
    return text_batch(&Pending::embedding,
                      backend_.EmbeddingBatchCapacity(pending.embedding->model),
                      &Backend::EmbedBatch, "embeddings");
  if (pending.image_gen) {
    // Image requests to one model batch (rule 11, slice IMGB), as decisions
    // do: the queued requests to this request's model join it, up to what
    // the backend joins in one batch; the backend runs their images in waves.
    std::deque<Pending> peers;
    const auto capacity = backend_.ImageBatchCapacity(pending.image_gen->model);
    std::vector<std::optional<std::string>> peer_recovered;
    {
      const std::scoped_lock lock(mutex_);
      for (auto at = queue_.begin(); at != queue_.end() && 1 + peers.size() < capacity;) {
        if (at->image_gen && at->image_gen->model == pending.image_gen->model &&
            !at->channel->gone) {
          at->channel->queued = false;
          running_.push_back(at->channel);
          at->started = Clock::now();
          peer_recovered.push_back(BeatLocked(Phase::kStarting, 0));
          peers.push_back(std::move(*at));
          at = queue_.erase(at);
        } else {
          ++at;
        }
      }
    }
    for (auto& one : peer_recovered) Recovered(one);
    std::vector<Pending*> members{&pending};
    for (auto& peer : peers) members.push_back(&peer);
    std::deque<Stream> streams;
    std::vector<const ImageGenerationRequest*> requests;
    std::vector<Exchange*> exchanges;
    std::vector<Clock::time_point> starts;
    for (auto* member : members) {
      if (!member->image_gen) continue;
      starts.push_back(member->started.value_or(started));
      streams.emplace_back(*this, *member, wake_fd, on_wake, starts.back());
      requests.push_back(&*member->image_gen);
      exchanges.push_back(&streams.back());
    }
    {
      const std::scoped_lock lock(mutex_);
      for (auto* member : members) {
        if (!member->image_gen) continue;
        if (server_detail::DescribeRoute(member->route).is_sd_webui) {
          member->channel->sd_active = true;
          member->channel->sd_steps = member->image_gen->num_inference_steps * member->image_gen->n;
        }
      }
    }
    auto results = backend_.GenerateImagesBatch(requests, exchanges);
    {
      const std::scoped_lock lock(mutex_);
      for (auto* member : members) member->channel->sd_active = false;
    }
    for (std::size_t i = 0; i < members.size(); ++i) {
      auto& member = *members[i];
      if (!member.image_gen) continue;
      const auto& member_desc = server_detail::DescribeRoute(member.route);
      auto result =
          i < results.size()
              ? std::move(results[i])
              : std::expected<ImageGenerationResult, Error>(std::unexpected(server_detail::Refusal(
                    500, "the image batch returned no result", "server_error")));
      const int status = result ? 200 : result.error().status;
      std::string body;
      if (result) {
        body = member_desc.is_sd_webui ? FormatSdWebUiResponse(*member.image_gen, *result)
                                       : FormatImageGenerationResponse(*result);
      } else {
        body = ErrorJson(result.error());
      }
      Respond(member, status, server_detail::kJson, std::move(body));
      Log(std::format("request {}: {} {} ({}, a batch of {}), {} images, {:.3f} s",
                      member.channel->id, member.image_gen->model, status,
                      member_desc.is_sd_webui ? "sdapi" : "images", members.size(),
                      result ? result->b64_images.size() : 0, Seconds(Clock::now() - starts[i])));
    }
    backend_.AfterResponse();
    Progress(Phase::kIdle, 0);
    return;
  }
  if (pending.audio_speech) {
    // Speech to one model batches (rule 11), as decisions do: the queued
    // requests to this request's model join it, up to what one batch takes.
    // When concurrent /v1/audio/speech requests are still reading their HTTP
    // head/body or parsing off-thread (e.g. large base64 reference_audio
    // payloads), wait up to speech_coalesce_window for them to land in queue_
    // so they coalesce into one SynthesizeSpeechBatch. When no other speech
    // request or HTTP head is in flight, this does not wait (zero C1 penalty).
    std::deque<Pending> peers;
    const auto capacity = backend_.SpeechBatchCapacity(pending.audio_speech->model);
    std::vector<std::optional<std::string>> peer_recovered;
    {
      std::unique_lock lock(mutex_);
      const auto collect_peers = [&] {
        for (auto at = queue_.begin(); at != queue_.end() && 1 + peers.size() < capacity;) {
          if (at->audio_speech && at->audio_speech->model == pending.audio_speech->model &&
              !at->channel->gone) {
            at->channel->queued = false;
            running_.push_back(at->channel);
            if (!at->started) at->started = Clock::now();
            peer_recovered.push_back(BeatLocked(Phase::kStarting, 0));
            peers.push_back(std::move(*at));
            at = queue_.erase(at);
          } else {
            ++at;
          }
        }
      };
      collect_peers();
      if (capacity > 1 && 1 + peers.size() < capacity &&
          options_.speech_coalesce_window > std::chrono::milliseconds::zero() &&
          (speech_inflight_ > 0 || reading_head_ > 0)) {
        const auto deadline = Clock::now() + options_.speech_coalesce_window;
        ++coalesce_armed_;
        while (!stopping_ && !pending.channel->gone && 1 + peers.size() < capacity &&
               (speech_inflight_ > 0 || reading_head_ > 0)) {
          if (Clock::now() >= deadline) {
            ++coalesce_expired_;
            break;
          }
          drained_.wait_until(lock, deadline);
          collect_peers();
        }
      }
    }
    for (auto& one : peer_recovered) Recovered(one);
    std::vector<Pending*> members{&pending};
    for (auto& peer : peers) members.push_back(&peer);
    std::deque<Stream> streams;
    std::vector<const AudioSpeechRequest*> requests;
    std::vector<Exchange*> exchanges;
    std::vector<Clock::time_point> starts;
    for (auto* member : members) {
      if (!member->audio_speech) continue;
      // A requeued sentence has already cleared the queue deadline.
      if (!member->started) member->started = started;
      starts.push_back(*member->started);
      streams.emplace_back(*this, *member, wake_fd, on_wake, starts.back());
      member->audio_speech->NextSentence();
      requests.push_back(&*member->audio_speech);
      exchanges.push_back(&streams.back());
    }
    auto results = backend_.SynthesizeSpeechBatch(requests, exchanges);
    for (std::size_t i = 0; i < members.size(); ++i) {
      auto& member = *members[i];
      if (!member.audio_speech) continue;
      auto result = i < results.size()
                        ? std::move(results[i])
                        : std::expected<std::vector<std::uint8_t>, Error>(
                              std::unexpected(server_detail::Refusal(
                                  500, "the speech batch returned no result", "server_error")));
      int status = 200;
      std::string content_type(SpeechMime(member.audio_speech->response_format));
      std::string body;
      std::vector<std::uint8_t> audio;
      std::size_t speech_bytes = 0;
      if (result) {
        speech_bytes = result->size();
        if (member.audio_speech->stream) {
          audio = std::move(*result);
        } else
          body.assign(reinterpret_cast<const char*>(result->data()), speech_bytes);
        std::vector<std::uint8_t>().swap(*result);
      } else {
        status = result.error().status;
        content_type = server_detail::kJson;
        body = ErrorJson(result.error());
      }
      Log(std::format("request {}: {} {} (audio, a batch of {}), {} bytes, {:.3f} s",
                      member.channel->id, member.audio_speech->model, status, members.size(),
                      speech_bytes, Seconds(Clock::now() - starts[i])));
      Respond(member, status, content_type, std::move(body), std::move(audio), nullptr,
              std::move(streams[i].speech_charge));
    }
    backend_.AfterResponse();
    Progress(Phase::kIdle, 0);
    return;
  }
  if (pending.audio_transcription) {
    std::deque<Pending> peers;
    const auto capacity = backend_.TranscriptionBatchCapacity(pending.audio_transcription->model);
    std::vector<std::optional<std::string>> peer_recovered;
    {
      const std::scoped_lock lock(mutex_);
      for (auto at = queue_.begin(); at != queue_.end() && 1 + peers.size() < capacity;) {
        if (at->audio_transcription &&
            at->audio_transcription->model == pending.audio_transcription->model &&
            !at->channel->gone) {
          at->channel->queued = false;
          running_.push_back(at->channel);
          at->started = Clock::now();
          peer_recovered.push_back(BeatLocked(Phase::kStarting, 0));
          peers.push_back(std::move(*at));
          at = queue_.erase(at);
        } else {
          ++at;
        }
      }
    }
    for (auto& one : peer_recovered) Recovered(one);
    std::vector<Pending*> members{&pending};
    for (auto& peer : peers) members.push_back(&peer);
    std::deque<Stream> streams;
    std::vector<const AudioTranscriptionRequest*> requests;
    std::vector<Exchange*> exchanges;
    std::vector<Clock::time_point> starts;
    for (auto* member : members) {
      if (!member->audio_transcription) continue;
      starts.push_back(member->started.value_or(started));
      streams.emplace_back(*this, *member, wake_fd, on_wake, starts.back());
      requests.push_back(&*member->audio_transcription);
      exchanges.push_back(&streams.back());
    }
    auto results = backend_.TranscribeAudioBatch(requests, exchanges);
    for (std::size_t i = 0; i < members.size(); ++i) {
      auto& member = *members[i];
      if (!member.audio_transcription) continue;
      auto result =
          i < results.size()
              ? std::move(results[i])
              : std::expected<AudioTranscriptionResult, Error>(
                    std::unexpected(server_detail::Refusal(
                        500, "the transcription batch returned no result", "server_error")));
      int status = 200;
      std::string content_type;
      std::string body;
      if (result) {
        if (member.audio_transcription->stream) {
          if (!streams[i].FinishTranscript(result->text)) status = 499;
        } else {
          auto [type, payload] =
              FormatAudioTranscriptionResponse(*member.audio_transcription, *result);
          content_type = std::move(type);
          body = std::move(payload);
        }
      } else {
        status = result.error().status;
        content_type = server_detail::kJson;
        body = ErrorJson(result.error());
      }
      Respond(member, status, content_type, std::move(body), {},
              result ? nullptr : &result.error());
      Log(std::format("request {}: {} {} (transcription, a batch of {}), {} characters, {:.3f} s",
                      member.channel->id, member.audio_transcription->model, status, members.size(),
                      result ? result->text.size() : 0, Seconds(Clock::now() - starts[i])));
    }
    backend_.AfterResponse();
    Progress(Phase::kIdle, 0);
    return;
  }
  if (pending.route == Route::kVideoJob) {
    const auto now_s = static_cast<std::int64_t>(std::time(nullptr));
    if (!video_jobs_.StartJob(pending.video_job_id, now_s)) {
      {
        const std::scoped_lock lock(mutex_);
        blocked_ = false;
        RemoveRunning(pending.channel);
      }
      Log(std::format("request {}: video job was deleted or expired before start",
                      pending.video_job_id));
      Progress(Phase::kIdle, 0);
      return;
    }
    auto job_req = video_jobs_.GetJobRequest(pending.video_job_id);
    if (!job_req) {
      {
        const std::scoped_lock lock(mutex_);
        blocked_ = false;
        RemoveRunning(pending.channel);
      }
      Log(std::format("request {}: video job was deleted before execution", pending.video_job_id));
      Progress(Phase::kIdle, 0);
      return;
    }
    Stream stream(*this, pending, wake_fd, on_wake, started);
    auto result = backend_.GenerateVideo(*job_req, stream);
    const auto end_s = static_cast<std::int64_t>(std::time(nullptr));
    {
      const std::scoped_lock lock(mutex_);
      blocked_ = false;
      RemoveRunning(pending.channel);
    }
    const std::size_t video_bytes = result.has_value() ? result->size() : 0;
    // The request is done with: dropping it here lets its charge fund the
    // result once the store drops its reference too (CompleteJob).
    job_req.reset();
    bool completed = false;
    if (result.has_value()) {
      completed =
          video_jobs_.CompleteJob(pending.video_job_id, std::move(*result), end_s, memory_.get());
    } else if (result.error().status == 499) {
      video_jobs_.CancelJob(pending.video_job_id, end_s);
    } else {
      video_jobs_.FailJob(pending.video_job_id, result.error().message, end_s);
    }
    Log(std::format("request {}: {} {} (video), {} bytes, {:.3f} s", pending.video_job_id,
                    pending.request.model, completed ? "200" : "error", completed ? video_bytes : 0,
                    Seconds(Clock::now() - started)));
    backend_.AfterResponse();
    Progress(Phase::kIdle, 0);
    return;
  }
  if (pending.route == Route::kChatImage || pending.route == Route::kGeminiGenerateImage) {
    // Batch concurrent chat/completions or Gemini image generation requests to
    // the same model (rule 11), matching pending.image_gen.
    std::deque<Pending> peers;
    const auto capacity = backend_.ImageBatchCapacity(pending.request.model);
    std::vector<std::optional<std::string>> peer_recovered;
    {
      const std::scoped_lock lock(mutex_);
      for (auto at = queue_.begin(); at != queue_.end() && 1 + peers.size() < capacity;) {
        if ((at->route == Route::kChatImage || at->route == Route::kGeminiGenerateImage) &&
            at->request.model == pending.request.model && !at->channel->gone) {
          at->channel->queued = false;
          running_.push_back(at->channel);
          at->started = Clock::now();
          peer_recovered.push_back(BeatLocked(Phase::kStarting, 0));
          peers.push_back(std::move(*at));
          at = queue_.erase(at);
        } else {
          ++at;
        }
      }
    }
    for (auto& one : peer_recovered) Recovered(one);
    std::vector<Pending*> members{&pending};
    for (auto& peer : peers) members.push_back(&peer);

    std::vector<Pending*> valid_members;
    std::deque<ImageGenerationRequest> img_reqs;
    std::deque<Stream> streams;
    std::vector<const ImageGenerationRequest*> requests;
    std::vector<Exchange*> exchanges;
    std::vector<Clock::time_point> starts;

    const auto fail_member = [&](Pending& member, const Error& err) {
      Channel& member_channel = *member.channel;
      {
        const std::scoped_lock lock(mutex_);
        blocked_ = false;
        std::erase(running_, member.channel);
        if (!member_channel.gone && !member_channel.stalled && !member_channel.ended) {
          member_channel.PutError(err);
          if (memory_ != nullptr && member_channel.out.capacity() > member_channel.unread.bytes()) {
            member_channel.unread.Force(
                *memory_, member_channel.out.capacity() - member_channel.unread.bytes());
          }
          if (!member_channel.dirty) {
            member_channel.dirty = true;
            dirty_.push_back(member_channel.connection);
          }
        }
      }
      WakeIo();
    };

    for (auto* member : members) {
      std::optional<Error> media_err;
      for (const auto& message : member->request.messages) {
        if (const auto* parts = message.content.parts()) {
          for (const auto& part : *parts) {
            if (!std::holds_alternative<chat::TextPart>(part)) {
              media_err = Error{.status = 400,
                                .type = "invalid_request_error",
                                .message =
                                    "image generation via chat/completions does not support "
                                    "non-text media parts",
                                .param = "messages",
                                .code = "unsupported_content_type"};
              break;
            }
          }
          if (media_err) break;
        }
      }
      if (media_err) {
        fail_member(*member, *media_err);
        continue;
      }

      std::string prompt;
      for (const auto& message : std::views::reverse(member->request.messages)) {
        if (message.role == Role::kUser) {
          if (message.content.text().has_value()) {
            prompt = *message.content.text();
          } else if (const auto* parts = message.content.parts()) {
            for (const auto& part : *parts) {
              if (const auto* tp = std::get_if<chat::TextPart>(&part)) {
                prompt += tp->text;
              }
            }
          }
          break;
        }
      }
      if (prompt.empty()) {
        Error err{.status = 400,
                  .type = "invalid_request_error",
                  .message = "the last user message must contain a text prompt",
                  .param = "messages",
                  .code = "missing_prompt"};
        fail_member(*member, err);
        continue;
      }

      ImageGenerationRequest img_req;
      img_req.model = member->request.model;
      img_req.prompt = std::move(prompt);
      img_req.seed = member->request.seed;
      img_reqs.push_back(std::move(img_req));
      starts.push_back(member->started.value_or(started));
      streams.emplace_back(*this, *member, wake_fd, on_wake, starts.back());
      valid_members.push_back(member);
      requests.push_back(&img_reqs.back());
      exchanges.push_back(&streams.back());
    }

    if (!requests.empty()) {
      auto results = backend_.GenerateImagesBatch(requests, exchanges);
      for (std::size_t i = 0; i < valid_members.size(); ++i) {
        auto& member = *valid_members[i];
        Channel& member_channel = *member.channel;
        auto result = i < results.size()
                          ? std::move(results[i])
                          : std::expected<ImageGenerationResult, Error>(
                                std::unexpected(server_detail::Refusal(
                                    500, "the image batch returned no result", "server_error")));
        if (!result) {
          fail_member(member, result.error());
          Log(std::format("request {}: {} {} (chat_images, a batch of {}), 0 images, {:.3f} s",
                          member_channel.id, member.request.model, result.error().status,
                          valid_members.size(), Seconds(Clock::now() - starts[i])));
          continue;
        }

        const std::size_t image_count = result->b64_images.size();
        if (member.route == Route::kGeminiGenerateImage) {
          std::string gem_body = GeminiGenerateImageJson(member.request.model, result->b64_images);
          result->b64_images.clear();
          result->b64_images.shrink_to_fit();
          if (member.request.stream) {
            {
              const std::scoped_lock lock(mutex_);
              blocked_ = false;
              std::erase(running_, member.channel);
              if (!member_channel.gone && !member_channel.stalled && !member_channel.ended) {
                if (!member_channel.head_sent) {
                  member_channel.PutHead(200, "text/event-stream", std::nullopt);
                }
                member_channel.PutBody(std::format("data: {}\n\n", gem_body));
                member_channel.PutEnd();
                if (memory_ != nullptr &&
                    member_channel.out.capacity() > member_channel.unread.bytes()) {
                  member_channel.unread.Force(
                      *memory_, member_channel.out.capacity() - member_channel.unread.bytes());
                }
                if (!member_channel.dirty) {
                  member_channel.dirty = true;
                  dirty_.push_back(member_channel.connection);
                }
              }
            }
            WakeIo();
          } else {
            Respond(member, 200, server_detail::kJson, std::move(gem_body));
          }
          Log(std::format("request {}: {} 200 (gemini_images, a batch of {}), {} images, {:.3f} s",
                          member_channel.id, member.request.model, valid_members.size(),
                          image_count, Seconds(Clock::now() - starts[i])));
          continue;
        }

        for (auto& b64 : result->b64_images) {
          b64.insert(0, "data:image/png;base64,");
        }

        if (member.request.stream) {
          {
            const std::scoped_lock lock(mutex_);
            blocked_ = false;
            std::erase(running_, member.channel);
            if (!member_channel.gone && !member_channel.stalled && !member_channel.ended) {
              if (!member_channel.head_sent) {
                member_channel.PutHead(200, "text/event-stream", std::nullopt);
                member_channel.PutBody(std::format(
                    "data: {}\n\n",
                    ChunkJson(member_channel.id, member_channel.created, member.request.model,
                              Delta::kRole, "", Finish::kStop, {}, 0, member_channel.tier)));
              }
              member_channel.PutBody(std::format(
                  "data: {}\n\n",
                  ImageChunkJson(member_channel.id, member_channel.created, member.request.model,
                                 result->b64_images, member_channel.tier)));
              result->b64_images.clear();
              result->b64_images.shrink_to_fit();
              member_channel.PutBody(std::format(
                  "data: {}\n\n",
                  ChunkJson(member_channel.id, member_channel.created, member.request.model,
                            Delta::kFinish, "", Finish::kStop, {}, 0, member_channel.tier)));
              member_channel.PutBody("data: [DONE]\n\n");
              member_channel.PutEnd();
              if (memory_ != nullptr &&
                  member_channel.out.capacity() > member_channel.unread.bytes()) {
                member_channel.unread.Force(
                    *memory_, member_channel.out.capacity() - member_channel.unread.bytes());
              }
              if (!member_channel.dirty) {
                member_channel.dirty = true;
                dirty_.push_back(member_channel.connection);
              }
            }
          }
          WakeIo();
        } else {
          Usage usage{.tier = member_channel.tier};
          std::string body =
              CompletionJson(member_channel.id, member_channel.created, member.request.model, "",
                             std::nullopt, Finish::kStop, usage, {}, result->b64_images);
          result->b64_images.clear();
          result->b64_images.shrink_to_fit();
          Respond(member, 200, server_detail::kJson, std::move(body));
        }
        Log(std::format("request {}: {} 200 (chat_images, a batch of {}), {} images, {:.3f} s",
                        member_channel.id, member.request.model, valid_members.size(), image_count,
                        Seconds(Clock::now() - starts[i])));
      }
    }
    backend_.AfterResponse();
    Progress(Phase::kIdle, 0);
    return;
  }
  // A chat turn's own arrival and the closes before it reach the release
  // ledger before its admission, as a cohort member's do (M6 B2c).
  if (pending.arrival != nullptr) ProcessPendingCloses();
  pending.breakdown.TakenUp(pending.channel->queued_at, Clock::now());  // M6 S2
  Stream stream(*this, pending, wake_fd, on_wake, started);
  std::expected<Completion, Error> result;
  if (pending.literal) {
    if (const std::shared_ptr<Yielded> from = std::move(pending.resume); from != nullptr) {
      result = backend_.Resume(*pending.literal, stream, *from);
    } else {
      result = backend_.Complete(*pending.literal, stream);
    }
  } else if (const std::shared_ptr<Yielded> from = std::move(pending.resume); from != nullptr) {
    result = backend_.Resume(pending.request, stream, *from);
  } else {
    result = backend_.Complete(pending.request, stream);
  }
  {
    const std::scoped_lock lock(mutex_);
    blocked_ = false;
  }
  if (result && result->yielded != nullptr) {
    Requeue(pending, stream, std::move(result->yielded));
    Progress(Phase::kIdle, 0);
    return;
  }
  FinishResponse(pending, stream, result, started);
  Progress(Phase::kIdle, 0);
}

bool Server::ReleaseWaitingLocked() {
  // A release whose client left is answered to no one: it neither runs nor
  // keeps a cohort draining for it.
  std::erase_if(pending_releases_, [](const PendingRelease& r) { return r.channel->gone; });
  return !pending_releases_.empty();
}

bool Server::WaitersLocked() const {
  // A pending release is not one: a member that yielded its place to it
  // would keep its state as a continuation, which only leaves the release
  // busy.
  return !queue_.empty() || !suspended_.empty();
}

bool Server::YieldDueLocked(const Channel& channel, Clock::time_point now) const {
  return !channel.realtime && blocked_ && WaitersLocked() && channel.paused && !channel.gone &&
         !channel.stalled && now - channel.paused_at >= options_.yield_after;
}

void Server::Requeue(Pending& pending, Stream& stream, std::shared_ptr<Yielded> yielded) {
  stream.Carry(pending, true);
  pending.breakdown.SetAside(Clock::now());
  pending.set_aside = Clock::now();
  pending.resume = std::move(yielded);
  std::optional<std::string> recovered;
  std::string line;
  {
    const std::scoped_lock lock(mutex_);
    RemoveRunning(pending.channel);
    recovered = BeatLocked(Phase::kFinishing, 0);
    Channel& channel = *pending.channel;
    if (channel.gone || channel.stalled) {
      line = std::format("request {}: {} as it yielded its place", channel.id,
                         channel.gone ? "499, the client left" : "504, the backend stalled");
    } else {
      // Positions and counts only (D-014).
      line = std::format(
          "request {}: its client has read nothing for {:.1f} s while {} requests wait; it "
          "yields its place and continues once its client reads",
          channel.id, Seconds(Clock::now() - channel.paused_at), queue_.size() + suspended_.size());
      if (channel.paused) {
        // Parked until its client reads (Flush, UnparkLocked): taken up
        // while it still could not send, it would only yield again (after
        // its model was swapped back in).
        channel.parked = true;
        parked_.push_back(std::move(pending));
      } else {
        channel.queued = true;
        queue_.push_back(std::move(pending));
        ++enqueued_;
        ready_.Signal();
      }
      CountYield();
    }
  }
  Log(line);
  Recovered(recovered);
}

void Server::CountYield() {
  if (options_.metrics != nullptr) ++options_.metrics->node().request_yields;
}

void Server::RecordKeepAlive(const Channel& channel, int status) {
  if (status != 200 || !channel.keep_hint) return;
  const auto seconds = *channel.keep_hint;
  constexpr std::int64_t last = 253402300799LL;
  const auto until =
      seconds ? std::min(last, static_cast<std::int64_t>(std::time(nullptr)) + seconds) : 0;
  if (until)
    ollama_expiry_[channel.model] = until;
  else
    ollama_expiry_.erase(channel.model);
  backend_.PreferResident(channel.model, until);
}

void Server::PublishMetrics() {
  if (options_.metrics == nullptr) return;
  metrics::Metrics& m = *options_.metrics;
  // The backend's values first: it registers the aliases it serves, so a
  // new alias's running request is tallied below.
  backend_.SampleMetrics(m);
  if (!ollama_expiry_.empty()) {
    const auto now = std::time(nullptr);
    std::erase_if(ollama_expiry_, [&](const auto& item) {
      auto* row = m.Find(item.first);
      return item.second <= now ||
             (!(row && row->resident) && std::ranges::find(m.node().active_pipelines, item.first) ==
                                             m.node().active_pipelines.end());
    });
  }
  for (metrics::ModelSeries& series : m.models()) {
    series.requests_running = 0;
    series.requests_waiting = 0;
  }
  // Model names only, under the lock every queue change takes (held for a
  // pass over the requests, never across the backend's work). A model that
  // is not a registered LLM alias finds no series.
  const auto waiting = [&m](const Channel& channel) {
    if (metrics::ModelSeries* series = m.Find(channel.model)) ++series->requests_waiting;
  };
  {
    const std::scoped_lock lock(mutex_);
    for (const auto& channel : running_) {
      if (metrics::ModelSeries* series = m.Find(channel->model)) ++series->requests_running;
    }
    // Waiting: queued, parked until its client reads, or set aside for
    // another model's turn (a yield to a pending switch).
    for (const Pending& p : queue_) waiting(*p.channel);
    for (const Pending& p : parked_) waiting(*p.channel);
    for (const Channel* channel : suspended_) waiting(*channel);
  }
  m.Publish();
}

void Server::UnparkLocked(Channel& channel) {
  if (!channel.parked) return;
  for (auto it = parked_.begin(); it != parked_.end();) {
    if (it->channel.get() != &channel) {
      ++it;
      continue;
    }
    queue_.push_back(std::move(*it));
    it = parked_.erase(it);
    ++enqueued_;
  }
  channel.parked = false;
  channel.queued = true;
  ready_.Signal();
}

void Server::Progress(Phase next, double expected, std::string_view model) {
  std::optional<std::string> recovered;
  {
    const std::scoped_lock lock(mutex_);
    recovered = BeatLocked(next, expected, model);
  }
  Recovered(recovered);
}

bool Server::AwaitReaders(const std::function<bool()>& paused, int wake_fd,
                          const std::function<bool()>& on_wake) {
  Phase before = Phase::kDecode;
  {
    const std::scoped_lock lock(mutex_);
    before = watchdog_.health().phase;
  }
  // A pause is not a stall: the watchdog watches nothing until it ends.
  // `/metrics` follows the pass that paused (arrivals and admissions since
  // the last unit) before a wait no unit ends (D-044).
  PublishMetrics();
  Progress(Phase::kPaused, 0);
  bool stopped = false;
  {
    std::unique_lock lock(mutex_);
    while (paused() && !stopping_) {
      // The runtime's signals are the driver's to read: woken every 100 ms
      // to look, or at once when the I/O thread hands output on or a client
      // leaves.
      (void)drained_.wait_for(lock, std::chrono::milliseconds(100));
      lock.unlock();
      const bool wake = Readable(wake_fd) && on_wake();
      // The driver waits here, so it settles the request memory here too:
      // a body or a parse waiting for it is not held up by a stuck reader.
      memory_->Settle();
      lock.lock();
      if (wake) {
        stopping_ = true;
      }
    }
    stopped = stopping_;
  }
  Progress(before == Phase::kPaused ? Phase::kDecode : before, 0);
  return !stopped;
}

// Each choice adds one active entry for its shared connection.
void Server::RemoveRunning(const std::shared_ptr<Channel>& channel) {
  if (auto it = std::ranges::find(running_, channel); it != running_.end()) running_.erase(it);
}

void Server::FinishResponse(Pending& pending, Stream& stream,
                            const std::expected<Completion, Error>& result,
                            Clock::time_point started) {
  Channel& channel = *pending.channel;
  const int status = stream.End(result);
  RecordKeepAlive(channel, status);
  bool stalled = false;
  std::optional<std::string> recovered;
  {
    const std::scoped_lock lock(mutex_);
    stalled = channel.stalled;
    RemoveRunning(pending.channel);
    // The backend returned: progress, and what follows the response.
    recovered = BeatLocked(Phase::kFinishing, 0);
  }
  Recovered(recovered);
  const Usage& u = stream.usage();
  // Where its time went (M6 S2): logged when a switch, paging or a pause
  // touched it; traced and counted always.
  const Clock::time_point ended = Clock::now();
  const RequestBreakdown::Report parts = pending.breakdown.Finish(channel.queued_at, ended);
  if (options_.metrics != nullptr && status == 200) {
    if (metrics::ModelSeries* series = options_.metrics->Find(channel.model)) {
      using P = metrics::RequestPart;
      series->request_part(P::kQueue).Observe(parts.queue);
      series->request_part(P::kPaging).Observe(parts.paging);
      series->request_part(P::kFirstToken).Observe(parts.first_token);
      series->request_part(P::kPaused).Observe(parts.paused);
    }
  }
  std::string_view why;
  if (stalled) {
    why = " (the backend made no progress)";
  } else if (status == 499) {
    why = " (the client left)";
  }
  Log(std::format(
      "request {}: {} {}{}, {} prompt tokens ({} cached), {} generated, {:.3f} s "
      "({:.3f} s queued){}{}",
      channel.id, pending.request.model, status, why, u.prompt_tokens, u.cached_tokens,
      u.completion_tokens, Seconds(ended - started), Seconds(started - channel.queued_at),
      stream.pauses() == 0
          ? std::string()
          : std::format(", paused {} times for its client to read", stream.pauses()),
      parts.involved() ? "; " + Describe(parts) : std::string()));
  if (base::trace::Enabled()) {  // queued, then served (D-147); counts only (D-014)
    namespace trace = base::trace;
    const std::uint64_t queued = trace::Ns(channel.queued_at);
    const std::uint64_t began = trace::Ns(started);
    const std::uint64_t end = trace::Ns(ended);
    const std::string_view model = pending.request.model;
    trace::RecordSpan(trace::Track::kRequest, "request", model, queued, end,
                      {{.key = "status", .value = static_cast<std::uint64_t>(status)},
                       {.key = "prompt_tokens", .value = u.prompt_tokens},
                       {.key = "cached_tokens", .value = u.cached_tokens},
                       {.key = "completion_tokens", .value = u.completion_tokens}});
    trace::RecordSpan(trace::Track::kRequest, "queued", model, queued, began);
    trace::RecordSpan(trace::Track::kRequest, "served", model, began, end);
    TraceBreakdown(model, queued, end, parts);
  }
  // A large request's many small allocations, freed with it, go back to
  // the system once it is gone (TrimIfOwed).
  trim_owed_ = trim_owed_ || pending.charge.bytes() >= kTrimAfterBytes;
  backend_.AfterResponse();
}

void Server::TrimIfOwed() {
  if (trim_owed_) {
    trim_owed_ = false;
    platform::ReleaseFreeHeap();
  }
}

namespace {
// A cooperative cohort's models (M6 P4b), as CohortPolicy::Look compares a
// request's: its own, and while it runs, every model the backend runs as a
// concurrent lane beside it (CooperativeBackend::Concurrent), whose
// requests join it rather than wait for its turn to end.
struct Lanes {
  std::string_view model;
  const CooperativeBackend* concurrent;  // null: this model alone
  friend bool operator==(std::string_view key, const Lanes& lanes) {
    return key == lanes.model || (lanes.concurrent != nullptr && lanes.concurrent->Concurrent(key));
  }
};
// The models of a cohort's set-aside continuations (several when its lanes
// paused together): a fresh request for any of them waits for its model's
// held slots, so none is a substitute.
template <typename Pending>
struct SuspendedModels {
  const std::deque<Pending>* suspended;
  friend bool operator==(std::string_view key, const SuspendedModels& models) {
    return std::ranges::any_of(*models.suspended,
                               [&](const Pending& p) { return p.request.model == key; });
  }
};
}  // namespace

// Freeze the class at enqueue. Keepalives can publish a stream's tier before
// the driver selects it, and later ceiling changes apply to new requests.
void Server::AdmitTierLocked(Pending& pending) const {
  if (pending.request.tier != ServiceTier::kRealtime &&
      (pending.channel->batch || options_.background_models.contains(pending.request.model)))
    pending.request.tier = ServiceTier::kBackground;
  pending.channel->tier = pending.request.tier;
  if (pending.literal) pending.literal->options.tier = pending.request.tier;
}

void Server::OrderQueueLocked() {
  scheduler::CohortPolicy::Order(
      queue_, Clock::now(), options_.switching.starvation_bound,
      [](const Pending& p) -> std::string_view { return p.request.model; },
      [](const Pending& p) { return !!p.resume; }, [](const Pending& p) { return p.request.tier; },
      [](const Pending& p) { return p.set_aside.value_or(p.channel->queued_at); });
}

std::expected<void, std::string> Server::ServeCooperative(
    Pending first, CooperativeBackend& cooperative, int wake_fd,
    const std::function<bool()>& on_wake, std::optional<scheduler::RequestClass> substitute_for) {
  std::vector<std::unique_ptr<Active>> active;
  active.reserve(kMaxActiveRequests);
  std::deque<Pending> suspended;
  using Policy = scheduler::CohortPolicy;
  using scheduler::RequestClass;
  // The cohort's model (its kSwap units load it; `first` moves below).
  const std::string first_model = first.request.model;
  // The running model's switching rules (its [models.<name>] overrides).
  const auto rules = options_.model_switching.find(first.request.model);
  Policy policy(rules == options_.model_switching.end() ? options_.switching : rules->second,
                Clock::now(), substitute_for ? Policy::Role::kSubstitute : Policy::Role::kPrimary,
                substitute_for.value_or(RequestClass::kInteractive));
  const auto class_of = [](const Pending& p) { return p.request.tier; };
  const auto running_class = [&] {
    auto highest = RequestClass::kBackground;
    for (const auto& frame : active) highest = std::max(highest, class_of(frame->pending));
    return highest;
  };
  // The most times a member was set aside for a switch: the cohort pauses
  // as a unit, so its pause cap is its most-paused member's.
  const auto most_pauses = [&] {
    std::uint32_t most = 0;
    for (const auto& frame : active) most = std::max(most, frame->pending.switch_pauses);
    return most;
  };
  std::string fatal;
  // The queue as this cohort sees it (CohortPolicy::Look), under mutex_,
  // as `models` compare: the cohort's own, and as a primary's, every model
  // running beside it as a lane. A substitute runs alone: the lanes paused
  // for it hold their models' slots (their continuations), which no fresh
  // request of theirs may take.
  const auto look_as = [&](const auto& models) {
    // An unaged batch item waits for the live cohort to drain.
    // Keep the observed ordered prefix identical to the one admission pops.
    OrderQueueLocked();
    auto end = queue_.end();
    auto batch = std::ranges::find_if(queue_, [](const Pending& p) { return p.channel->batch; });
    const auto bound = options_.switching.starvation_bound;
    if (batch != end &&
        !(bound && *bound > Clock::duration::zero() &&
          Clock::now() - batch->set_aside.value_or(batch->channel->queued_at) >= *bound)) {
      end = std::stable_partition(batch, end, [](const Pending& p) { return !p.channel->batch; });
    }
    auto seen = Policy::Look(
        std::ranges::subrange(queue_.begin(), end), models,
        [](const Pending& p) -> std::string_view { return p.request.model; },
        [&](const Pending& head) {
          if (!server_detail::DescribeRoute(head.route).cooperative) {
            return false;
          }
          return cooperative.Supports({.options = head.request,
                                       .literal = head.literal ? &*head.literal : nullptr,
                                       .resume = head.resume.get()});
        },
        class_of);
    if (seen.other) {
      const auto& waiter = queue_[*seen.other];
      seen.other_since = waiter.set_aside.value_or(waiter.channel->queued_at);
    }
    if (!queue_.empty()) {
      const auto& head = queue_.front();
      const auto running = suspended.empty()
                               ? running_class()
                               : class_of(*std::ranges::max_element(suspended, {}, class_of));
      policy.ConsiderHead(seen, class_of(head), running,
                          head.set_aside.value_or(head.channel->queued_at), Clock::now());
    }
    return seen;
  };
  const auto look = [&](std::string_view model) {
    return look_as(Lanes{.model = model, .concurrent = substitute_for ? nullptr : &cooperative});
  };
  // False means deferred with no effects. The caller still owns the frame
  // and either restores it to the FIFO or uses the serial path alone.
  const auto start = [&](std::unique_ptr<Active>& frame) {
    bool gone = false;
    {
      const std::scoped_lock lock(mutex_);
      if (dispatching_ > 0) {
        --dispatching_;
      }
      gone = frame->pending.channel->gone || frame->pending.channel->ended;
      if (!gone) {
        running_.push_back(frame->pending.channel);
      }
    }
    if (gone) {
      Log(std::format("request {}: the client left while it was queued",
                      frame->pending.channel->id));
      return true;
    }
    // Its own arrival and the closes before its admission reach the
    // release ledger first (Backend::Arrived).
    ProcessPendingCloses();
    Progress(Phase::kStarting, 0);
    // Taken up here unless Start defers it (M6 S2: its queue wait or pause ends).
    const Clock::time_point taken = Clock::now();
    auto created = cooperative.Start(frame->request, frame->exchange);
    if (!created) {
      frame->pending.breakdown.TakenUp(frame->pending.channel->queued_at, taken);
      FinishResponse(frame->pending, frame->exchange, std::unexpected(created.error()),
                     frame->started);
      return true;
    }
    if (!*created) {
      const std::scoped_lock lock(mutex_);
      ++dispatching_;
      RemoveRunning(frame->pending.channel);
      return false;
    }
    frame->pending.breakdown.TakenUp(frame->pending.channel->queued_at, taken);
    frame->work = std::move(*created);
    active.push_back(std::move(frame));
    return true;
  };

  auto initial = std::make_unique<Active>(*this, std::move(first), wake_fd, on_wake);
  if (!start(initial)) {
    // A request that cannot join an empty cohort must not wait forever.
    // Start's no-effects contract makes one serial fallback safe.
    // A yielded request's response so far.
    initial->exchange.Carry(initial->pending, initial->pending.resume != nullptr);
    Serve(initial->pending, wake_fd, on_wake);
    Progress(Phase::kIdle, 0);
    return {};
  }
  const auto retire = [&](bool stop) {
    std::erase_if(active, [&](const std::unique_ptr<Active>& frame) {
      // A member yielding its place (Work::Yield) ends at its completed
      // step; it is not cancelled unless the runtime stops or fails.
      const bool yielding = frame->exchange.Yielding();
      const bool go_on = frame->exchange.Continue();
      if ((!go_on && !yielding) || stop || !fatal.empty()) {
        frame->work->Cancel();
      } else if (!frame->work->terminal()) {
        return false;
      }
      Progress(Phase::kFinishing, 0);
      auto retired = cooperative.Retire(*frame->work);
      if (!retired.references_retired) {
        (void)std::fputs("cooperative backend did not retire its references: aborting\n", stderr);
        std::abort();
      }
      if (!fatal.empty()) {
        retired.result = std::unexpected(
            Refusal(500, "the model backend failed; the runtime is stopping", "backend_failed"));
      }
      if (retired.result && retired.result->yielded != nullptr) {
        if (frame->model_paused) {
          frame->pending.set_aside = Clock::now();
          ++frame->pending.switch_pauses;
          frame->pending.breakdown.SetAside(Clock::now());
          frame->exchange.Carry(frame->pending, true);
          frame->pending.resume = std::move(retired.result->yielded);
          {
            const std::scoped_lock lock(mutex_);
            RemoveRunning(frame->pending.channel);
            frame->pending.channel->queued = true;
            suspended_.push_back(frame->pending.channel.get());
          }
          CountYield();
          suspended.push_back(std::move(frame->pending));
          policy.ContinuationRetired();
          return true;
        }
        Requeue(frame->pending, frame->exchange, std::move(retired.result->yielded));
        return true;
      }
      FinishResponse(frame->pending, frame->exchange, retired.result, frame->started);
      return true;
    });
    TrimIfOwed();
  };
  int empty_pauses = 0;  // consecutive kPaused units with no member paused (M1's race)
  // Coalesce concurrent cooperative arrivals at most once per cohort (before
  // the first unit runs) so active decode waves are never stalled by an
  // unrelated slow HTTP connection.
  bool cohort_coalesce_open = true;
  while (!active.empty()) {
    if (Readable(wake_fd) && on_wake()) {
      const std::scoped_lock lock(mutex_);
      stopping_ = true;
    }
    if (!backend_.healthy() && fatal.empty()) {
      fatal = backend_.failure();
      if (fatal.empty()) {
        fatal = "the cooperative backend failed";
      }
    }
    bool stop = false;
    {
      const std::scoped_lock lock(mutex_);
      stop = stopping_;
    }
    // Between units: a close covers the cohort's requests before they retire.
    ProcessPendingCloses();
    ProcessNodeQueries();
    // Retire before admitting a replacement. The exchange and parsed
    // inputs survive even after their socket disappeared.
    retire(stop);
    if (!backend_.healthy() && fatal.empty()) {
      fatal = backend_.failure().empty() ? "the cooperative backend failed" : backend_.failure();
    }
    if (active.empty()) {
      break;
    }
    if (stop || !fatal.empty()) {
      continue;
    }

    // Failed or departed starters do not grow active.size(). Bound attempts
    // as well as live works so an endless invalid FIFO cannot starve decode.
    std::size_t attempts = 0;
    std::uint64_t seen = 0;
    bool releasing = false;
    std::expected<Policy::Action, std::string> pass;
    {
      const std::scoped_lock lock(mutex_);
      // Capture arrivals with the queue observation. Taking this later could
      // hide a competing arrival during refill from an all-reader-paused wait;
      // a release that arrives ends such a wait too (the turn's end then
      // bounds the wait, where the release is answered).
      seen = enqueued_;
      releasing = ReleaseWaitingLocked();
      pass = policy.Decide({.point = Policy::Point::kPass,
                            .queue = look(active.front()->pending.request.model),
                            .release_pending = releasing,
                            .running = running_class(),
                            .pauses = most_pauses(),
                            .now = Clock::now()});
    }
    if (!pass) {
      fatal = pass.error();  // the executor's own fault: the cohort ends
      continue;
    }
    if (pass->release_busy) {
      RefusePendingReleases();  // the turn ended, its members still busy
      releasing = false;
    }
    if (pass->yield_for_switch) {
      for (const auto& frame : active) {
        if (!frame->exchange.Yielding() && frame->work->YieldForSwitch()) {
          frame->model_paused = true;
          frame->exchange.SetYielding();
        }
      }
      policy.SwitchAttempted(Clock::now());
      retire(false);
      if (active.empty()) {
        break;
      }
    }
    std::optional<Clock::time_point> coalesce_deadline;
    for (;;) {
      std::optional<Pending> pending;
      bool first_candidate = false;
      {
        std::unique_lock lock(mutex_);
        if (stopping_) {
          break;
        }
        // Coalesce concurrent cooperative arrivals (e.g. C2/C4 bursts still
        // reading their HTTP head/body or parsing) into one joined_prefill
        // wave instead of back-to-back weight-DRAM passes. Bounded to the
        // initial arrival pass so active decode waves never wait on slow peers.
        if (cohort_coalesce_open && queue_.empty() && active.size() < kMaxActiveRequests &&
            attempts < kMaxActiveRequests &&
            options_.coop_coalesce_window > std::chrono::milliseconds::zero() &&
            !ReleaseWaitingLocked() && (coop_inflight_ > 0 || reading_head_ > 0)) {
          if (!coalesce_deadline) {
            coalesce_deadline = Clock::now() + options_.coop_coalesce_window;
            ++coalesce_armed_;
          }
          while (!stopping_ && queue_.empty() && !ReleaseWaitingLocked() &&
                 (coop_inflight_ > 0 || reading_head_ > 0)) {
            if (Clock::now() >= *coalesce_deadline) {
              ++coalesce_expired_;
              break;
            }
            drained_.wait_until(lock, *coalesce_deadline);
          }
        }
        if (stopping_) {
          break;
        }
        const auto admit = policy.Decide({.point = Policy::Point::kAdmit,
                                          .queue = look(active.front()->pending.request.model),
                                          .active = active.size(),
                                          .capacity = kMaxActiveRequests,
                                          .attempts = attempts,
                                          .release_pending = ReleaseWaitingLocked(),
                                          .now = Clock::now()});
        if (!admit) {
          fatal = admit.error();
          break;
        }
        if (!admit->admit) {
          break;
        }
        pending.emplace(std::move(queue_.front()));
        queue_.pop_front();
        pending->channel->queued = false;
        // Protect siblings while Start runs outside the lock. A deferral
        // without any prior admission restores the original deadline.
        if (auto& group = pending->channel->candidates)
          first_candidate = !std::exchange(group->started, true);
        ++dispatching_;
      }
      ++attempts;
      auto frame = std::make_unique<Active>(*this, std::move(*pending), wake_fd, on_wake);
      if (!start(frame)) {
        // Restored to the queue's head as it came: its carried response
        // (a yielded request's) goes back with it.
        frame->exchange.Carry(frame->pending, frame->pending.resume != nullptr);
        const std::scoped_lock lock(mutex_);
        if (dispatching_ > 0) {
          --dispatching_;
        }
        if (first_candidate) frame->pending.channel->candidates->started = false;
        if (frame->pending.channel->gone || frame->pending.channel->ended) continue;
        frame->pending.channel->queued = true;
        queue_.push_front(std::move(frame->pending));
        policy.Deferred();
        break;
      }
    }
    cohort_coalesce_open = false;
    // Backpressure that blocks others (D-102): the queue waits on this
    // cohort (it must drain for another model, or is full) while a member
    // waits for its client. Such a member yields its place once paused for
    // yield_after (Work::Yield); one that cannot yet goes on.
    std::vector<Active*> yielding;
    Clock::time_point turn_ends;
    {
      const std::scoped_lock lock(mutex_);
      const auto wait = policy.Decide({.point = Policy::Point::kWait,
                                       .active = active.size(),
                                       .capacity = kMaxActiveRequests,
                                       .suspended_elsewhere = !suspended_.empty(),
                                       .running = running_class(),
                                       .pauses = most_pauses()});
      if (!wait) fatal = wait.error();
      blocked_ = wait && wait->blocks_waiters;
      turn_ends = wait ? wait->wake : Clock::time_point::max();
      const auto now = Clock::now();
      for (const auto& frame : active) {
        if (!frame->exchange.Yielding() && YieldDueLocked(*frame->pending.channel, now)) {
          yielding.push_back(frame.get());
        }
      }
    }
    bool yielded = false;
    for (Active* frame : yielding) {
      if (frame->work->Yield()) {
        frame->exchange.SetYielding();
        yielded = true;
      }
    }
    if (!backend_.healthy() && fatal.empty()) {
      fatal = backend_.failure().empty() ? "the cooperative backend failed" : backend_.failure();
    }
    {
      const std::scoped_lock lock(mutex_);
      stop = stopping_;
    }
    // A new work can already be terminal, and intake may have consumed a
    // shutdown signal. Recheck without starting another admission cycle.
    retire(stop);
    if (active.empty()) {
      break;
    }
    if (stop || !fatal.empty() || yielded) {
      continue;  // a member yielding its place retires first
    }

    // Between completed units: the backend's housekeeping (it leaves every
    // active Work's resources alone).
    backend_.Maintain();
    std::array<CooperativeBackend::Work*, kMaxActiveRequests> work{};
    for (std::size_t i = 0; i < active.size(); ++i) {
      work[i] = active[i]->work.get();
    }
    const std::span<CooperativeBackend::Work* const> wave(work.data(), active.size());
    // Any arrival since this pass observed the head ends a pause's wait,
    // including arrivals during admission, housekeeping or unit selection.
    auto next = cooperative.NextUnit(wave);
    if (!next) {
      fatal = next.error().empty() ? "no cooperative backend unit" : next.error();
      continue;
    }
    if (next->phase == Phase::kPaused) {
      // Every runnable request waits for its client to read (backpressure,
      // D-102): wait until one of them reads or leaves, a request arrives
      // (it may join), one is due to yield its place, or the runtime stops;
      // the next pass then retires, admits, yields or advances.
      std::vector<const Channel*> waiting;
      Clock::time_point yield_due = turn_ends;
      {
        const std::scoped_lock lock(mutex_);
        for (const auto& frame : active) {
          const Channel& ch = *frame->pending.channel;
          if (ch.paused && !ch.gone && !ch.stalled) {
            waiting.push_back(&ch);
            if (blocked_ && WaitersLocked()) {
              yield_due = std::min(yield_due, ch.paused_at + options_.yield_after);
            }
          }
        }
      }
      if (waiting.empty()) {
        // A reader caught up (or left) between the backend's look and this
        // one: only resume. The same with nothing paused, pass after pass,
        // is the backend's fault.
        if (++empty_pauses > kMaxEmptyPauses) {
          fatal = "the cooperative backend keeps pausing while no request waits for its client";
        }
        continue;
      }
      empty_pauses = 0;
      // A continuation close ends the wait too: the next pass applies it.
      std::ignore = AwaitReaders(
          [this, &waiting, seen, releasing, yield_due] {
            return enqueued_ == seen && pending_releases_.empty() != releasing &&
                   pending_closes_.empty() && node_queries_.empty() && Clock::now() < yield_due &&
                   std::ranges::all_of(
                       waiting,
                       [](const Channel* ch) { return ch->paused && !ch->gone && !ch->stalled; });
          },
          wake_fd, on_wake);
      continue;
    }
    empty_pauses = 0;
    if (next->phase == Phase::kIdle || !std::isfinite(next->expected_seconds) ||
        next->expected_seconds < 0) {
      fatal = "invalid cooperative backend unit";
      continue;
    }
    Progress(next->phase, next->expected_seconds, next->model.empty() ? first_model : next->model);
    auto advanced = cooperative.Advance(wave);
    // This is an actual unit's return, including failure. Exchange polling
    // and output from its members never renew a hung unit's allowance.
    Progress(Phase::kFinishing, 0);
    PublishMetrics();  // at each completed unit (D-044)
    if (!advanced) {
      fatal = advanced.error().empty() ? "the cooperative backend unit failed" : advanced.error();
    }
    if (advanced) {
      const auto unit = [&] {
        if (next->phase == Phase::kSwap) return Policy::Unit::kSwap;
        return next->advances_request ? Policy::Unit::kProgress : Policy::Unit::kReadiness;
      }();
      policy.UnitCompleted(Clock::now(), unit);
    }
  }
  if (!suspended.empty()) {
    std::optional<Pending> replacement;
    {
      const std::scoped_lock lock(mutex_);
      // Recheck after retirement. An urgent incompatible head runs here,
      // before Restore puts the held continuations ahead of fresh peers.
      const auto seen = look_as(SuspendedModels<Pending>{.suspended = &suspended});
      const auto end = policy.Decide(
          {.point = Policy::Point::kEnd, .queue = seen, .stopped = stopping_ || !fatal.empty()});
      if (!end) fatal = end.error();
      if (end && end->run_substitute) {
        const auto at = queue_.begin() + static_cast<std::ptrdiff_t>(*seen.other);
        replacement.emplace(std::move(*at));
        replacement->channel->queued = false;
        if (auto& group = replacement->channel->candidates) group->started = true;
        queue_.erase(at);
        ++dispatching_;
      }
    }
    if (replacement) {
      if (server_detail::DescribeRoute(replacement->route).cooperative &&
          cooperative.Supports({.options = replacement->request,
                                .literal = replacement->literal ? &*replacement->literal : nullptr,
                                .resume = replacement->resume.get()})) {
        auto ran = ServeCooperative(std::move(*replacement), cooperative, wake_fd, on_wake,
                                    class_of(*std::ranges::max_element(suspended, {}, class_of)));
        if (!ran) {
          fatal = ran.error();
        }
      } else {
        Serve(*replacement, wake_fd, on_wake);
      }
    }
    // Ownership moves only after every native reference retired. The policy
    // chooses ordering, including continuations' precedence over fresh peers.
    {
      const std::scoped_lock lock(mutex_);
      const auto count = suspended.size();
      for (const Pending& p : suspended) std::erase(suspended_, p.channel.get());
      policy.Restore(queue_, suspended, [](const Pending& pending) -> std::string_view {
        return pending.request.model;
      });
      enqueued_ += count;
      ready_.Signal();
    }
  }
  Progress(Phase::kIdle, 0);
  return fatal.empty() ? std::expected<void, std::string>{} : std::unexpected(std::move(fatal));
}

std::expected<void, std::string> Server::Run(int wake_fd, const std::function<bool()>& on_wake) {
  if (listeners_.empty()) {
    return std::unexpected("the chat route is not listening");
  }
  std::expected<void, std::error_code> added =
      loop_.Add(stop_.descriptor(), kStopTag, platform::kReadable);
  added = added ? loop_.Add(io_wake_.descriptor(), kWakeTag, platform::kReadable) : added;
  for (std::size_t i = 0; i < listeners_.size(); ++i) {
    added = added ? loop_.Add(listeners_[i].get(), kListenerTag | i, platform::kReadable) : added;
  }
  if (!added) {
    return std::unexpected(std::format("the event loop: {}", added.error().value()));
  }
  parser_ = std::jthread([this](const std::stop_token& stop) { ParseLoop(stop); });
  const std::size_t pdf_workers = std::max<std::size_t>(1, options_.pdf_parse_workers);
  pdf_parsers_.reserve(pdf_workers);
  for (std::size_t i = 0; i < pdf_workers; ++i) {
    pdf_parsers_.emplace_back([this](const std::stop_token& stop) { PdfParseLoop(stop); });
  }
  io_ = std::jthread([this] { Loop(); });
  CooperativeBackend* const cooperative = backend_.cooperative();
  std::expected<void, std::string> result;
  for (;;) {
    {
      const std::scoped_lock lock(mutex_);
      if (stopping_) {
        break;
      }
    }
    // Idle, the backend's housekeeping runs between waits (Backend::Maintain:
    // retention, the spill budget, memory pressure from outside), and the
    // `/metrics` snapshot follows what the requests left.
    backend_.Maintain();
    // Idle work stops for anything the poll below would wake for: a
    // request, a node query, a close, a release, or the caller's wake (a
    // shutdown is not held up by the work's remaining items).
    backend_.WhileIdle([this, wake_fd] {
      if (Readable(wake_fd)) return true;
      const std::scoped_lock lock(mutex_);
      return stopping_ || !queue_.empty() || !node_queries_.empty() || !pending_closes_.empty() ||
             ReleaseWaitingLocked();
    });
    PublishMetrics();
    // An explicit warm job (D-041, M6 W2) steps only here, idle: the poll
    // waits no longer than its next step is due (not at all while one is
    // ready), and anything that arrived (a request, a node query, a close,
    // a release) is taken before its next step, so a request waits at most
    // for the step under way.
    const std::optional<std::chrono::milliseconds> warm = backend_.WarmDue();
    const int timeout = warm ? static_cast<int>(std::min<std::int64_t>(
                                   warm->count(), static_cast<std::int64_t>(kMaintenanceMs)))
                             : static_cast<int>(kMaintenanceMs);
    std::array<pollfd, 2> fds{{{.fd = wake_fd, .events = POLLIN, .revents = 0},
                               {.fd = ready_.descriptor(), .events = POLLIN, .revents = 0}}};
    const int n = ::poll(fds.data(), fds.size(), timeout);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      result = std::unexpected(std::format("poll: {}", errno));
      break;
    }
    if ((fds[0].revents & POLLIN) != 0 && on_wake()) {
      break;
    }
    if ((fds[1].revents & POLLIN) == 0) {
      if (warm && n == 0) {
        bool queued = false;
        {
          const std::scoped_lock lock(mutex_);
          queued = stopping_ || !queue_.empty() || !node_queries_.empty() ||
                   !pending_closes_.empty() || !pending_releases_.empty();
        }
        if (!queued) {
          backend_.WarmStep();
          // A step's failure (a read hung past its drain, a fatal device
          // error) leaves the backend unable to serve: Run returns, as it
          // does after a request's.
          if (!backend_.healthy()) {
            result = std::unexpected(backend_.failure());
            break;
          }
        }
      }
      continue;
    }
    ready_.Drain();
    ProcessPendingRelease();
    for (;;) {
      ProcessPendingCloses();
      ProcessNodeQueries();
      ProcessPendingRelease();
      std::optional<Pending> next;
      {
        const std::scoped_lock lock(mutex_);
        if (stopping_ || queue_.empty()) {
          break;
        }
        OrderQueueLocked();
        next.emplace(std::move(queue_.front()));
        next->channel->queued = false;
        if (auto& group = next->channel->candidates) group->started = true;
        queue_.pop_front();
        ++dispatching_;
      }
      backend_.WarmYielded();  // a warm job pending waits for it
      if (cooperative != nullptr && server_detail::DescribeRoute(next->route).cooperative &&
          cooperative->Supports({.options = next->request,
                                 .literal = next->literal ? &*next->literal : nullptr,
                                 .resume = next->resume.get()})) {
        result = ServeCooperative(std::move(*next), *cooperative, wake_fd, on_wake);
      } else {
        Serve(*next, wake_fd, on_wake);
      }
      next.reset();
      PublishMetrics();
      ProcessPendingCloses();
      ProcessNodeQueries();
      ProcessPendingRelease();
      TrimIfOwed();
      if (!result) {
        break;
      }
      if (!backend_.healthy()) {
        result = std::unexpected(backend_.failure());
        break;
      }
      if (Readable(wake_fd) && on_wake()) {
        const std::scoped_lock lock(mutex_);
        stopping_ = true;
      }
    }
    if (!result) {
      break;
    }
  }
  // Whatever still waits is refused; the I/O thread writes it out.
  std::vector<std::string> lines;
  {
    const std::scoped_lock lock(mutex_);
    stopping_ = true;
    for (Pending& p : parked_) {
      p.channel->parked = false;
      queue_.push_back(std::move(p));
    }
    parked_.clear();
    for (Pending& p : queue_) {
      Channel& channel = *p.channel;
      channel.queued = false;
      channel.keep_alive = false;
      lines.push_back(std::format("request {}: 503, the runtime is stopping", channel.id));
      channel.PutError(Refusal(503, "the runtime is stopping"));
      if (!channel.dirty) {
        channel.dirty = true;
        dirty_.push_back(channel.connection);
      }
    }
    for (const PendingRelease& release : pending_releases_) {
      Channel& channel = *release.channel;
      channel.keep_alive = false;
      lines.push_back(std::format("request {}: 503, the runtime is stopping", channel.id));
      channel.PutError(server_detail::Refusal(503, "the runtime is stopping"));
      if (!channel.dirty) {
        channel.dirty = true;
        dirty_.push_back(channel.connection);
      }
    }
    pending_releases_.clear();
    RefusePendingClosesLocked(server_detail::Refusal(503, "the runtime is stopping"), lines,
                              nullptr);
    RefuseNodeQueriesLocked(server_detail::Refusal(503, "the runtime is stopping"));
    queue_.clear();
  }
  for (const std::string& line : lines) {
    Log(line);
  }
  WakeIo();
  stop_.Signal();
  io_.join();
  // An event-loop error can bypass the normal per-socket shutdown.
  if (!realtime_clients_.empty()) {
    realtime_clients_.clear();
    backend_.SetRealtimePinnedModels({});
  }
  parser_.request_stop();
  parser_.join();
  for (std::jthread& worker : pdf_parsers_) {
    worker.request_stop();
  }
  pdf_parse_ready_.notify_all();
  for (std::jthread& worker : pdf_parsers_) {
    if (worker.joinable()) {
      worker.join();
    }
  }
  pdf_parsers_.clear();
  batch_connection_.reset();
  local_.reset();
  return result;
}

}  // namespace llmp::runtime::api
