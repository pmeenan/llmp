// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "runtime/api_server.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <expected>
#include <format>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

#include "base/build_info.h"
#include "base/report.h"
#include "base/surface_versions.h"
#include "platform/crash_policy.h"
#include "platform/event_loop.h"
#include "platform/mdns.h"
#include "platform/memory_pressure.h"
#include "platform/sockets.h"
#include "runtime/api_server_internal.h"

namespace llmp::runtime::api {
namespace server_detail {
// Empties a buffer, giving back its allocation when that is large.
void Release(std::string& buffer) {
  if (buffer.capacity() > kKeptBufferBytes) {
    std::string().swap(buffer);
  } else {
    buffer.clear();
  }
}

Error Refusal(int status, std::string message, std::string code) {
  std::string type = "invalid_request_error";
  if (status == 429) {
    type = "rate_limit_error";
  } else if (status == 403) {
    type = "permission_error";
  } else if (status == 409) {
    type = "conflict_error";
  } else if (status >= 500) {
    type = "server_error";
  }
  return Error{.status = status,
               .type = std::move(type),
               .message = std::move(message),
               .param = {},
               .code = std::move(code)};
}

// While the backend is unhealthy (watchdog.h): what is queued, and what
// arrives, until its next progress.
Error Unresponsive() {
  return Refusal(503, "the model backend has stopped making progress; retry later",
                 "backend_unresponsive");
}

// The running request's end when its backend stalled, `idle` after its
// last progress.
Error Stalled(Clock::duration idle) {
  return Refusal(504,
                 std::format("the model backend made no progress for {} s",
                             std::chrono::duration_cast<std::chrono::seconds>(idle).count()),
                 "backend_stalled");
}

bool Readable(int fd) {
  pollfd p{.fd = fd, .events = POLLIN, .revents = 0};
  return ::poll(&p, 1, 0) > 0 && (p.revents & POLLIN) != 0;
}

std::string RequestId() {
  std::array<std::uint8_t, 12> bytes{};
  if (!platform::FillRandom(std::as_writable_bytes(std::span(bytes)))) {
    // Unique within the process is enough for an opaque ID.
    static std::atomic<std::uint64_t> counter{0};
    const std::uint64_t n = ++counter;
    for (std::size_t i = 0; i < 8; ++i) {
      bytes[i] = static_cast<std::uint8_t>(n >> (8 * i));
    }
  }
  std::string id = "chatcmpl-";
  for (const std::uint8_t b : bytes) {
    id += std::format("{:02x}", b);
  }
  return id;
}

double Seconds(Clock::duration d) { return std::chrono::duration<double>(d).count(); }

bool PeerIsLoopback(const sockaddr_storage& peer) {
  if (peer.ss_family == AF_INET) {
    sockaddr_in four{};
    std::memcpy(&four, &peer, sizeof four);
    return (ntohl(four.sin_addr.s_addr) >> 24U) == 127U;
  }
  if (peer.ss_family == AF_INET6) {
    sockaddr_in6 six{};
    std::memcpy(&six, &peer, sizeof six);
    if (std::memcmp(&six.sin6_addr, &in6addr_loopback, sizeof six.sin6_addr) == 0) {
      return true;
    }
    return IN6_IS_ADDR_V4MAPPED(&six.sin6_addr) && six.sin6_addr.s6_addr[12] == 127;
  }
  return false;
}

}  // namespace server_detail
using server_detail::Seconds;
using server_detail::Stalled;
using server_detail::Unresponsive;
// ---------------------------------------------------------------- Server

// Only the I/O thread publishes catalogs. In-flight parses retain their snapshot.
void Server::RefreshCompanions() {
  auto catalog = models_;
  const auto registered = catalog.size();
  for (std::size_t i = 0; i < registered; ++i) {
    if (catalog[i].name.ends_with(kFastSuffix) || !catalog[i].chat ||
        !catalog[i].verified_fast_profile)
      continue;
    auto companion = catalog[i];
    companion.name += kFastSuffix;
    if (options_.model_aliases.contains(companion.name) ||
        std::ranges::find(catalog, companion.name, &ModelInfo::name) != catalog.end())
      continue;
    companion.fast_base = catalog[i].name;
    companion.aliases.clear();
    catalog.push_back(std::move(companion));
  }
  catalog_ = std::make_shared<const std::vector<ModelInfo>>(std::move(catalog));
}

Server::Server(Backend& backend, ServerOptions options)
    : backend_(backend),
      options_(std::move(options)),
      memory_(options_.memory != nullptr
                  ? options_.memory
                  : std::make_shared<RequestMemory>(options_.intake.request_capacity,
                                                    options_.intake.request_capacity)),
      models_(backend.Models()),
      created_(static_cast<std::int64_t>(std::time(nullptr))),
      loop_(platform::EventLoop::Open()),
      stop_(platform::Waker::Open()),
      io_wake_(platform::Waker::Open()),
      ready_(platform::Waker::Open()),
      watchdog_(options_.stall, Clock::now()) {
  RefreshCompanions();
  configured_background_ = options_.background_models;
  video_jobs_.set_retention_seconds(options_.video_job_retention.count());
  if (!options_.video_job_spill_dir.empty()) {
    video_jobs_.set_spill_dir(options_.video_job_spill_dir);
    video_jobs_.set_spill_budget_bytes(options_.video_job_spill_budget_bytes);
  }
  if (options_.ladder != nullptr) {
    ladder_ = options_.ladder;
    return;
  }
  // A ladder of the server's own (the tests'): `hang`, or its default, and
  // `on_hang` its last resort.
  own_ladder_ = std::make_unique<HangLadder>(options_.hang.value_or(DefaultHang(options_.stall)),
                                             Clock::now());
  own_ladder_->set_log([this](std::string_view line) { Log(line); });
  if (options_.on_hang) {
    own_ladder_->set_last_resort(options_.on_hang);
  }
  ladder_ = own_ladder_.get();
}

std::chrono::milliseconds DefaultHang(std::chrono::milliseconds stall) {
  return std::max<std::chrono::milliseconds>(kHangFloor, kHangStalls * stall);
}

Server::~Server() {
  {
    const std::scoped_lock lock(mutex_);
    stopping_ = true;
  }
  if (io_.joinable()) {
    stop_.Signal();
    io_.join();
  }
  CloseNodeQueries();
  ReapControlWorkers(/*all=*/true);
  if (parser_.joinable()) {
    parser_.request_stop();
    parser_.join();
  }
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
  // Destroy connections and pending parses while mutex_ and drained_ are still
  // alive, since Connection/Parse guards (HeadReadingGuard, SpeechInflightGuard,
  // CoopInflightGuard) lock mutex_ in their destructors (connections_ is
  // declared before mutex_).
  pdf_parse_in_.clear();
  parse_in_.clear();
  parse_out_.clear();
  connections_.clear();
}

std::expected<std::vector<std::uint16_t>, std::string> Server::Listen() {
  if (!loop_.valid() || !stop_.valid() || !io_wake_.valid() || !ready_.valid()) {
    return std::unexpected("the event loop or a waker failed");
  }
  if (options_.bind.empty()) {
    return std::unexpected("there is nothing to listen on");
  }
  bool loopback_only = true;
  const auto is_loopback_endpoint = [](const config::ClientEndpoint& ep) -> bool {
    if (!ep.ipv6) {
      struct in_addr v4{};
      return ::inet_pton(AF_INET, ep.address.c_str(), &v4) == 1 &&
             (ntohl(v4.s_addr) >> 24U) == 127U;
    }
    struct in6_addr v6{};
    return ::inet_pton(AF_INET6, ep.address.c_str(), &v6) == 1 &&
           std::memcmp(&v6, &in6addr_loopback, sizeof v6) == 0;
  };
  std::vector<std::uint16_t> ports;
  listener_tls_.clear();
  for (const config::ClientEndpoint& endpoint : options_.bind) {
    if (endpoint.address != "127.0.0.1" && endpoint.address != "::1") {
      loopback_only = false;
    }
    auto listener = http::Listen(endpoint);
    if (!listener) {
      listeners_.clear();
      listener_tls_.clear();
      return std::unexpected(listener.error());
    }
    const bool use_tls =
        options_.tls != nullptr && (options_.tls_on_loopback || !is_loopback_endpoint(endpoint));
    listeners_.push_back(std::move(listener->fd));
    listener_tls_.push_back(use_tls);
    ports.push_back(listener->port);
    options_.hosts.AddPort(listener->port);
  }
  if (options_.mdns) {
    auto interfaces = platform::ReadInterfaceAddresses();
    if (!interfaces) {
      Log(std::format("mDNS disabled: {}", interfaces.error()));
    } else {
      for (std::size_t i = 0; i < ports.size(); ++i) {
        const auto& endpoint = options_.bind[i];
        if (endpoint.ipv6 || is_loopback_endpoint(endpoint)) continue;
        for (const auto& address : *interfaces) {
          if (!address.up || address.ipv6 || address.loopback ||
              (endpoint.address != "0.0.0.0" && endpoint.address != address.Text()))
            continue;
          platform::MdnsService service{
              address, ports[i], std::string(base::GetBuildInfo().version), listener_tls_[i]};
          if (auto worker = platform::Advertise(service)) {
            options_.hosts.AddName(service.Host());
            advertisements_.push_back(std::move(*worker));
          } else {
            Log(std::format("mDNS on {} failed: {}", address.Text(), worker.error()));
          }
        }
      }
      if (advertisements_.empty()) Log("mDNS inactive: no usable non-loopback IPv4 listener");
    }
  }
  options_.hosts.SetAllowWildcardOrigin(loopback_only && AuthConfigured());
  return ports;
}

void Server::Log(std::string_view line) const {
  if (options_.log == nullptr) {
    return;
  }
  const std::string text = std::format("llmp-runtime: {}\n", line);
  (void)std::fwrite(text.data(), 1, text.size(), options_.log);
  (void)std::fflush(options_.log);
}

void Server::WakeIo() const { io_wake_.Signal(); }

Health Server::health() const {
  const std::scoped_lock lock(mutex_);
  return watchdog_.health();
}

void Server::HealthChanged() const {
  if (!options_.on_health) {
    return;
  }
  // Serialized, each with the health as it is then: the last report is
  // the current state whichever thread noticed the change last.
  const std::scoped_lock lock(health_mutex_);
  options_.on_health(health());
}

std::optional<std::string> Server::BeatLocked(Phase next, double expected, std::string_view model) {
  const auto now = Clock::now();
  // A kSwap beat names the model it loads; a beat that keeps the phase
  // without naming one (a serial stream's poll) keeps it.
  if (next != Phase::kSwap) {
    loading_model_.clear();
  } else if (!model.empty()) {
    loading_model_ = model;
  }
  const Health before = watchdog_.health();
  // The hang ladder (hang_ladder.h) sees the same beat: the unit that
  // follows and the allowance the watchdog gives it.
  ladder_->Unit(next != Phase::kIdle && next != Phase::kPaused,
                Allowance(watchdog_.stall(), expected), PhaseName(next), now);
  if (!watchdog_.Beat(next, expected, now)) {
    return std::nullopt;
  }
  return std::format(
      "the model backend made progress again ({}), {:.1f} s after its last; requests are "
      "accepted again",
      PhaseName(before.phase), Seconds(now - before.last_progress));
}

void Server::Recovered(const std::optional<std::string>& line) const {
  if (line) {
    Log(*line);
    HealthChanged();
  }
}

// ---------------------------------------------------------------- I/O thread

void Server::WatchBackend(Clock::time_point now, std::vector<std::uint64_t>& ended) {
  std::vector<std::string> lines;  // logged once mutex_ is released
  {
    const std::scoped_lock lock(mutex_);
    if (!watchdog_.Check(now)) {
      return;
    }
    const Health& health = watchdog_.health();
    const Clock::duration idle = now - health.last_progress;
    if (!options_.stall_fails) {
      // Detection is not a limit (D-102): reported, while the requests go
      // on (a hang that never returns is the node's to end).
      lines.push_back(std::format(
          "the model backend made no progress for {:.1f} s ({}; stall {}); it is reported "
          "unhealthy until it makes progress; its {} active and {} queued requests go on",
          Seconds(idle), PhaseName(health.phase), health.stalls, running_.size(), queue_.size()));
    } else {
      FailStalledLocked(idle, ended, lines);
    }
  }
  for (const std::string& line : lines) {
    Log(line);
  }
  HealthChanged();
}

void Server::WatchHang(Clock::time_point now) {
  // Progress of any kind: a unit's beat (the ladder sees each, BeatLocked)
  // or the backend's own activity moving (the node's progress count). The
  // ladder logs each rung it enters; entering rung 3 runs its last resort
  // here, on the I/O thread, which never waits on the model.
  if (options_.activity) {
    ladder_->Activity(options_.activity(), now);
  }
  (void)ladder_->Check(now);
}

void Server::FailStalledLocked(Clock::duration idle, std::vector<std::uint64_t>& ended,
                               std::vector<std::string>& lines) {
  const Health& health = watchdog_.health();
  {
    std::string which = "no request";
    for (const auto& running : running_) {
      if (running->ended || running->gone) {
        continue;
      }
      // Ended as a client that leaves ends it: the generation stops at the
      // backend's next step, and the lease is released as it returns.
      Channel& ch = *running;
      which = std::format("request {} ends with 504", ch.id);
      ch.PutError(Stalled(idle));
      ch.stalled = true;  // not `gone`: the connection stays to carry the error
      ended.push_back(ch.connection);
    }
    lines.push_back(
        std::format("the model backend made no progress for {:.1f} s ({}; stall {}): {}; it is "
                    "unhealthy, and requests get 503 until it makes progress",
                    Seconds(idle), PhaseName(health.phase), health.stalls, which));
    // Nothing queued (or parked) would run before the backend moves again.
    for (Pending& p : parked_) {
      p.channel->parked = false;
      queue_.push_back(std::move(p));
    }
    parked_.clear();
    for (Pending& p : queue_) {
      Channel& ch = *p.channel;
      ch.queued = false;
      lines.push_back(std::format("request {}: 503, the backend is not making progress", ch.id));
      ch.PutError(Unresponsive());
      ended.push_back(ch.connection);
    }
    queue_.clear();
    for (const PendingRelease& release : pending_releases_) {
      Channel& ch = *release.channel;
      lines.push_back(std::format("request {}: 503, the backend is not making progress", ch.id));
      ch.PutError(Unresponsive());
      ended.push_back(ch.connection);
    }
    pending_releases_.clear();
    RefusePendingClosesLocked(Unresponsive(), lines, &ended);
    RefuseNodeQueriesLocked(Unresponsive());
  }
  drained_.notify_all();  // a paused request ends too
}

std::string Server::DefaultSdModel() const {
  const std::scoped_lock lock(sd_mutex_);
  if (!sd_model_checkpoint_.empty()) {
    return sd_model_checkpoint_;
  }
  for (const auto& m : models_) {
    if (m.image || (!m.chat && !m.audio && !m.speech && !m.transcription && !m.video)) {
      return m.name;
    }
  }
  return {};
}

void Server::SetSdModelCheckpoint(std::string checkpoint) {
  const std::scoped_lock lock(sd_mutex_);
  sd_model_checkpoint_ = std::move(checkpoint);
}

void Server::ReloadDynamicOptions(DynamicOptions next) {
  {
    const std::scoped_lock lock(dynamic_options_mutex_);
    pending_dynamic_options_ = std::move(next);
    dynamic_options_dirty_.store(true, std::memory_order_release);
  }
  WakeIo();
}

std::string Server::ReloadTls() {
  if (!options_.tls) {
    return "tls not active";
  }
  tls_reload_now_.store(true, std::memory_order_release);
  const tls::ReloadReport report = options_.tls->ReloadIfChanged();
  tls_reload_now_.store(false, std::memory_order_release);
  return std::format("reloaded={}, failed={}, expiry_warnings={}", report.reloaded, report.failed,
                     report.expiry_warnings);
}

void Server::ClearControlCallbacks() {
  {
    const std::scoped_lock lock(control_workers_mutex_);
    control_callbacks_cleared_.store(true, std::memory_order_release);
  }
  CloseNodeQueries();
  ReapControlWorkers(/*all=*/true);
  const std::scoped_lock lock(control_callbacks_mutex_);
  options_.unload_model = {};
  options_.submit_install_job = {};
  options_.list_jobs = {};
  options_.get_job = {};
  options_.delete_model = {};
  options_.reload_config = {};
  options_.local_ca_pem_provider = {};
}

void Server::ReapControlWorkers(bool all) {
  std::vector<std::jthread> to_join;
  {
    const std::scoped_lock lock(control_workers_mutex_);
    for (auto it = control_workers_.begin(); it != control_workers_.end();) {
      if (all || it->done->load(std::memory_order_acquire)) {
        if (all) it->thread.request_stop();
        to_join.push_back(std::move(it->thread));
        it = control_workers_.erase(it);
      } else {
        ++it;
      }
    }
  }
  to_join.clear();
}

}  // namespace llmp::runtime::api
