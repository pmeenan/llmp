// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "base/build_info.h"
#include "base/check.h"
#include "base/report.h"
#include "base/sha256.h"
#include "base/work_pulse.h"
#include "chat/chat.h"
#include "config/node_config.h"
#include "config/storage_roles.h"
#include "management/jobs.h"
#include "management/server.h"
#include "platform/event_loop.h"
#include "platform/host_probe.h"
#include "platform/interfaces.h"
#include "platform/job.h"
#include "platform/sd_notify.h"
#include "platform/sockets.h"
#include "runtime/api.h"
#include "runtime/api_server.h"
#include "runtime/binding.h"
#include "runtime/cohort_capacity.h"
#include "runtime/commands.h"
#include "runtime/completion_tokens.h"
#include "runtime/hang_ladder.h"
#include "runtime/intake_limits.h"
#include "runtime/metrics.h"
#include "runtime/prefill.h"
#include "runtime/reasoning_sig.h"
#include "runtime/runtime.h"
#include "runtime/service_backend.h"
#include "runtime/serving.h"
#include "runtime/watchdog.h"
#include "scheduler/cohort_schedule.h"
#include "tls/context.h"
#include "tokenizer/tokenizer.h"

namespace llmp::runtime {
namespace {
using service_detail::Say;
// D-105 at the process's end. A hang's last resort writes the conversation
// records already queued for at most this long (best effort, bounded:
// recovery comes first). A graceful stop keeps conversations for at most
// kPersistLongest, giving up sooner only when nothing moves (Server::
// Persist), and asks the service manager each second for kStopExtension
// more.
constexpr auto kLastResortKeep = std::chrono::seconds(10);
// Past kLastResortKeep, the last resort exits however far it got.
constexpr auto kLastResortExitSlack = std::chrono::seconds(2);
constexpr auto kPersistLongest = std::chrono::hours(1);
constexpr std::chrono::microseconds kStopExtension = std::chrono::seconds(15);
// A start step's extension of the start timeout: llmp.service's
// TimeoutStartSec.
constexpr std::chrono::microseconds kStartExtension = std::chrono::minutes(5);
// The node's waits under the hang ladder (D-102): each wait counts as work
// under way while it lasts, feeds the ladder the node's progress as it
// polls, and cancels its request at rung 1 when it began before the hang
// was confirmed (a later wait is new work). Rung 3 is the ladder's last
// resort, run by whichever thread entered it: the wait itself never gives
// up.
class LadderPatience final : public engine::Patience {
 public:
  explicit LadderPatience(HangLadder& ladder) : ladder_(ladder) {}
  void Begin() override { ladder_.BeginWait(); }
  void End() override { ladder_.EndWait(); }
  engine::WaitVerdict Check(const engine::WaitState& wait, std::uint64_t progress) override {
    const auto now = Clock::now();
    ladder_.Activity(progress, now);
    (void)ladder_.Check(now);
    if (ladder_.rung() == HangLadder::Rung::kCancel && !wait.cancelled &&
        wait.began <= ladder_.cancelled_at()) {
      return engine::WaitVerdict::kCancel;
    }
    return engine::WaitVerdict::kWait;
  }

 private:
  HangLadder& ladder_;
};

// The reverse lookups' time at startup, all of them together: MagicDNS
// answers in milliseconds, and a resolver that does not answer costs no
// more than this (its names are then not accepted; the start log says
// which are).
constexpr auto kLookupBudget = std::chrono::seconds(5);

// `[client] bind` against the node's addresses (binding.h), its notes
// logged (its unauthenticated listeners are, once it listens).
std::expected<api::Listening, std::string> ResolveBind(const config::ClientConfig& client,
                                                       std::FILE* log) {
  auto addresses = platform::ReadInterfaceAddresses();
  if (!addresses) {
    return std::unexpected("the chat route cannot read the node's addresses: " + addresses.error());
  }
  const auto by = std::chrono::steady_clock::now() + kLookupBudget;
  const api::ReverseLookup reverse =
      [by](const platform::InterfaceAddress& a) -> std::optional<std::string> {
    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
        by - std::chrono::steady_clock::now());
    if (left.count() <= 0) {
      return std::nullopt;
    }
    return platform::ReverseName(a, left);
  };
  api::Listening listening =
      api::ResolveListening(client, *addresses, platform::HostName(), reverse);
  for (const std::string& note : listening.notes) {
    Say(log, note);
  }
  if (listening.endpoints.empty()) {
    return std::unexpected("[client] bind resolves to no address to listen on");
  }
  return listening;
}

std::string HostNames(const api::HostGuard& hosts) {
  std::string names;
  for (const std::string& name : hosts.names()) {
    names += (names.empty() ? "" : ", ") + name;
  }
  return names.empty() ? "(none)" : names;
}

std::expected<api::Listening, std::string> ResolveManagementBind(
    const config::ManagementConfig& mgmt, std::FILE* log) {
  auto addresses = platform::ReadInterfaceAddresses();
  if (!addresses) {
    return std::unexpected("the management route cannot read the node's addresses: " +
                           addresses.error());
  }
  config::ClientConfig synthetic;
  synthetic.bind = mgmt.bind;
  synthetic.port = mgmt.port;
  const auto by = std::chrono::steady_clock::now() + kLookupBudget;
  const api::ReverseLookup reverse =
      [by](const platform::InterfaceAddress& a) -> std::optional<std::string> {
    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
        by - std::chrono::steady_clock::now());
    if (left.count() <= 0) {
      return std::nullopt;
    }
    return platform::ReverseName(a, left);
  };
  api::Listening listening =
      api::ResolveListening(synthetic, *addresses, platform::HostName(), reverse);
  for (const std::string& note : listening.notes) {
    Say(log, "management: " + note);
  }
  if (listening.endpoints.empty()) {
    return std::unexpected("[management] bind resolves to no address to listen on");
  }
  return listening;
}

std::expected<std::string, std::string> ReadManagementAuthToken(
    const std::filesystem::path& path) {
  std::ifstream tf(path);
  if (!tf) {
    return std::unexpected(
        std::format("could not open [management] auth_token_file {}", path.string()));
  }
  std::string line;
  while (std::getline(tf, line)) {
    while (!line.empty() &&
           (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) {
      line.pop_back();
    }
    std::size_t start = 0;
    while (start < line.size() && (line[start] == ' ' || line[start] == '\t')) {
      ++start;
    }
    const std::string_view trimmed = std::string_view(line).substr(start);
    if (!trimmed.empty() && trimmed.front() != '#') {
      if (trimmed.size() > config::kMaxApiKeyBytes || base::Printable(trimmed) != trimmed) {
        return std::unexpected(
            std::format("[management] auth_token_file {} contains an invalid token",
                        path.string()));
      }
      return std::string(trimmed);
    }
  }
  return std::unexpected(
      std::format("[management] auth_token_file {} contains no bearer token", path.string()));
}

}  // namespace
using service_detail::NodeBackend;
using service_detail::Say;
int RunService(const config::NodeConfig& config, const config::RuntimeRoles& roles,
               ServingOptions serving, std::FILE* log) {
  // Speculative where there is a drafter; no image prompt; conversations
  // kept across a restart (D-105).
  serving.keep_conversations = true;
  if (auto configured = ApplyServiceDiagnosticEnvironment(serving); !configured) {
    Say(log, configured.error());
    return kExitFailure;
  }
  int status = kExitOk;
  // Hang recovery (D-102; hang_ladder.h): one ladder for the chat route's
  // watch and the node's waits, outliving both (the teardown's waits are
  // watched too). Its last resort exits for the supervisor; nothing is torn
  // down (the driver may be the thread that hangs).
  const config::ClientConfig& client_limits = config.client;
  const std::chrono::milliseconds hang =
      client_limits.hang_seconds
          ? std::chrono::milliseconds(std::chrono::seconds(*client_limits.hang_seconds))
          : api::DefaultHang(std::chrono::seconds(client_limits.stall_seconds));
  HangLadder ladder(hang, Clock::now());
  ladder.set_log([log](std::string_view line) { Say(log, std::string(line)); });
  // What can be kept is kept first, briefly (D-105): the conversation
  // records already queued are written (their spill files are whole on
  // disk); nothing new is spilled, since the device may be what hangs.
  std::atomic<Server*> running{nullptr};
  ladder.set_last_resort([log, &running](const std::string& why) {
    // The exit at the deadline, whatever blocks below (a drive that holds
    // a record's write, a log that cannot be written): the keeping is
    // bounded, never a wait on the hang itself.
    std::thread([] {
      std::this_thread::sleep_for(kLastResortKeep + kLastResortExitSlack);
      std::_Exit(kExitFailure);
    }).detach();
    Say(log, why);
    std::ignore = platform::NotifyServiceManager("STATUS=exiting after a confirmed hang");
    if (Server* server = running.load(); server != nullptr) {
      const bool kept = server->DrainKept(Clock::now() + kLastResortKeep);
      Say(log, kept ? "the conversation records queued were written"
                    : "some conversation records queued were not written in time");
    }
    Say(log, "exiting for the supervisor to restart the runtime (hang recovery's last resort)");
    std::_Exit(kExitFailure);
  });
  LadderPatience patience(ladder);
  // This thread is the driver: its long CPU work beats the ladder's pulse
  // and stops when rung 1 asks it to (base/work_pulse.h).
  base::SetThreadPulse(&ladder.pulse());
  // SampSpec's measurement arms (ServingOptions::diagnostic_sampled_
  // speculation; a diagnostic, never in configuration).
  // NOLINTNEXTLINE(concurrency-mt-unsafe): read before any thread starts
  if (const char* mode = std::getenv("LLMP_DIAGNOSTIC_SAMPLED_SPECULATION"); mode != nullptr)
    serving.diagnostic_sampled_speculation = mode;
  // M3.6's speed gate's diagnostic (ServingOptions::diagnostic_skip_turn_
  // checkpoints; temporary, never in configuration).
  // NOLINTNEXTLINE(concurrency-mt-unsafe): read before any thread starts
  if (const char* skip = std::getenv("LLMP_DIAGNOSTIC_SKIP_TURN_CHECKPOINTS");
      skip != nullptr && std::string_view(skip) == "1") {
    serving.diagnostic_skip_turn_checkpoints = true;
  }
  // The image batching measurement's arms (ServingOptions::diagnostic_
  // image_batch; a diagnostic, never in configuration).
  // NOLINTNEXTLINE(concurrency-mt-unsafe): read before any thread starts
  if (const char* cap = std::getenv("LLMP_DIAGNOSTIC_IMAGE_BATCH"); cap != nullptr) {
    std::uint32_t value = 0;
    const std::string_view text(cap);
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size())
      serving.diagnostic_image_batch = value;
  }
  // The drafter calibration screen's records (ServingOptions::
  // diagnostic_draft_calibration; a diagnostic, never in configuration).
  // NOLINTNEXTLINE(concurrency-mt-unsafe): read before any thread starts
  if (const char* dir = std::getenv("LLMP_DIAGNOSTIC_DRAFT_CALIBRATION");
      dir != nullptr && dir[0] != '\0') {
    serving.diagnostic_draft_calibration = dir;
  }
  // HDraft-b's history probe (ServingOptions::diagnostic_history_probe; a
  // diagnostic, never in configuration).
  // NOLINTNEXTLINE(concurrency-mt-unsafe): read before any thread starts
  if (const char* dir = std::getenv("LLMP_DIAGNOSTIC_HISTORY_PROBE");
      dir != nullptr && dir[0] != '\0') {
    serving.diagnostic_history_probe = dir;
  }
  // The history-copy quality gate's measurement of an unqualified verify
  // (ServingOptions::diagnostic_unqualified_history_rows; never in configuration).
  // NOLINTNEXTLINE(concurrency-mt-unsafe): read before any thread starts
  if (const char* asked = std::getenv("LLMP_DIAGNOSTIC_UNQUALIFIED_HISTORY_ROWS");
      asked != nullptr && std::string_view(asked) == "1") {
    serving.diagnostic_unqualified_history_rows = true;
  }
  // NOLINTNEXTLINE(concurrency-mt-unsafe): read before any thread starts
  if (const char* costs = std::getenv("LLMP_DIAGNOSTIC_CONFIDENCE_BUDGET");
      costs != nullptr && costs[0] != '\0') {
    serving.diagnostic_confidence_budget = costs;
  }
  {
    Server server(config, roles, serving, log);
    server.SetPatience(&patience);
    // Each step of the start that made progress extends the service
    // manager's start timeout (llmp.service's TimeoutStartSec).
    server.set_start_progress([] {
      std::ignore = platform::NotifyServiceManager(
          std::format("EXTEND_TIMEOUT_USEC={}", kStartExtension.count()));
    });
    running.store(&server);
    if (auto reconciled = management::ReconcileStoreBeforeStartup(roles.installed); !reconciled) {
      Say(log, std::format("warning: store startup reconciliation did not complete ({})",
                           reconciled.error()));
    }
    auto started = server.Start(false);
    // A cancellation drains only once nothing submitted before it is still
    // in flight (a read a drive holds does not end when cancelled).
    ladder.set_operations([&server] { return server.node().oldest_io(); });
    // `/metrics` (D-044): the driver's registry, which the chat route fills
    // (its own counts and Backend::SampleMetrics'), publishes and renders.
    metrics::Metrics node_metrics(std::string(base::GetBuildInfo().version));
    std::optional<NodeBackend> backend;
    std::optional<api::Server> http;
    std::optional<management::ArtifactLeaseTracker> mgmt_leases;
    std::vector<management::ArtifactLeaseTracker::Lease> active_artifact_leases;
    std::optional<management::JobManager> mgmt_jobs;
    std::optional<management::ManagementServer> mgmt_server;
    if (started) {
      if (!roles.spill.empty()) {
        if (auto key_ok = api::InitPersistentReasoningSigningKey(roles.spill); !key_ok) {
          Say(log, std::format("warning: persistent reasoning signing key unavailable ({}); "
                               "using process-ephemeral key",
                               key_ok.error()));
        }
      }
      // The limits that follow memory (D-102), or what [client] sets: the
      // request memory the start reserved beside the guard's margin, a
      // body's most within it and the largest configured context's bytes.
      const IntakeLimits intake =
          DeriveIntakeLimits(server.request_memory(), server.request_capacity(),
                             server.context_body_bytes(), config.client);
      auto memory = std::make_shared<RequestMemory>(intake.request_floor, intake.request_capacity);
      // This thread is the driver: its charges grow the request memory at
      // once, through the reclaim order; the I/O and parse threads' wait
      // for Maintain to grow it (RequestMemory::Settle).
      memory->SetDriver(std::this_thread::get_id(),
                        [&server](std::uint64_t to) { return server.SetRequestMemory(to); });
      backend.emplace(server, config, memory, log, &ladder);
      api::ServerOptions options;
      options.intake = intake;
      options.memory = memory;
      options.metrics = &node_metrics;
      std::vector<std::string> unauthenticated;
      if (auto listening = ResolveBind(config.client, log); !listening) {
        started = std::unexpected(listening.error());
      } else {
        options.bind = std::move(listening->endpoints);
        options.hosts = std::move(listening->hosts);
        unauthenticated = std::move(listening->unauthenticated);
      }
      const std::vector<config::ClientEndpoint> endpoints = options.bind;
      const std::string names = HostNames(options.hosts);
      const config::ClientConfig& client = config.client;
      const auto seconds = [](std::optional<std::uint32_t> s) {
        return s ? std::optional<std::chrono::milliseconds>(std::chrono::seconds(*s))
                 : std::nullopt;
      };
      options.max_queued = client.max_queued;
      options.queue_wait = seconds(client.queue_wait_seconds);
      options.stall = std::chrono::seconds(client.stall_seconds);
      options.stall_fails = client.stall_action == config::StallAction::kFail;
      options.deadline_cap = seconds(client.deadline_cap_seconds);
      options.idle_timeout = std::chrono::seconds(client.idle_seconds);
      options.request_inactivity = std::chrono::seconds(client.request_inactivity_seconds);
      options.write_inactivity = seconds(client.write_inactivity_seconds);
      // Model switching (D-069): [client]'s rules, and each model's own.
      const auto rules = [&](const config::Switching& switching) {
        const auto policy = [&] {
          switch (switching.policy) {
            case config::SwitchingPolicy::kRunToCompletion:
              return scheduler::SwitchingPolicy::kRunToCompletion;
            case config::SwitchingPolicy::kTimeSlicing:
              return scheduler::SwitchingPolicy::kTimeSlicing;
            case config::SwitchingPolicy::kPriorityAware:
              break;
          }
          return scheduler::SwitchingPolicy::kPriorityAware;
        }();
        return scheduler::SwitchingRules<std::chrono::steady_clock::duration>{
            .policy = policy,
            .quantum = std::chrono::seconds(switching.model_turn_seconds),
            .minimum_run = std::chrono::seconds(switching.minimum_run_seconds),
            .pause_cap = switching.max_switch_pauses,
            .starvation_bound = std::chrono::seconds(client.starvation_bound_seconds)};
      };
      options.switching = rules(client.switching);
      for (const config::ModelEntry& model : config.models) {
        options.model_switching.insert_or_assign(model.name, rules(model.switching));
        if (model.background_only()) {
          options.background_models.insert(model.name);
        }
      }
      options.api_keys = client.api_keys;
      if (started && client.api_key_file) {
        std::ifstream kf(*client.api_key_file);
        if (!kf) {
          started = std::unexpected(
              std::format("could not open [client] api_key_file {}", client.api_key_file->string()));
        } else {
          std::size_t loaded = 0;
          std::string line;
          while (std::getline(kf, line)) {
            while (!line.empty() &&
                   (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) {
              line.pop_back();
            }
            std::size_t start = 0;
            while (start < line.size() && (line[start] == ' ' || line[start] == '\t')) {
              ++start;
            }
            const std::string_view trimmed = std::string_view(line).substr(start);
            if (!trimmed.empty() && trimmed.front() != '#') {
              if (trimmed.size() > config::kMaxApiKeyBytes || base::Printable(trimmed) != trimmed) {
                started = std::unexpected(std::format(
                    "[client] api_key_file {} contains an invalid key",
                    client.api_key_file->string()));
                break;
              }
              if (options.api_keys.size() >= config::kMaxApiKeys) {
                started = std::unexpected(std::format(
                    "[client] api_key_file {} exceeds maximum of {} API keys",
                    client.api_key_file->string(), config::kMaxApiKeys));
                break;
              }
              options.api_keys.emplace_back(trimmed);
              ++loaded;
            }
          }
          if (started && loaded == 0) {
            started = std::unexpected(
                std::format("[client] api_key_file {} contains no API keys",
                            client.api_key_file->string()));
          }
        }
      }
      for (const std::string& origin : client.cors_allowed_origins) {
        options.hosts.AddCorsOrigin(origin);
      }
      options.video_job_retention = std::chrono::hours(config.memory.retention_hours);
      if (config.memory.spill_budget_gib > 0 && !config.storage.spill.empty()) {
        options.video_job_spill_dir = config.storage.spill / "videos";
        options.video_job_spill_budget_bytes =
            static_cast<std::uint64_t>(config.memory.spill_budget_gib) << 30U;
      }
      // A genuine hang is recovered (D-102): the I/O thread feeds the ladder
      // the node's progress (any lane's completion, any wait of the
      // driver's ending) and escalates it; the node's waits cancel at its
      // rung 1, and its last resort restarts the process.
      options.ladder = &ladder;
      options.activity = [&server] { return server.progress(); };
      // The server logs each change of the backend's health; the service
      // manager's status line says it too (`systemctl status`).
      const std::size_t served = backend->Models().size();
      const bool fails = options.stall_fails;
      options.on_health = [log, served, fails](const Health& health) {
        std::string status = std::format("STATUS=serving {} models on the chat route", served);
        if (!health.healthy) {
          status = std::format("STATUS=the model backend is not making progress ({}); {}",
                               PhaseName(health.phase),
                               fails ? "refusing requests until it does" : "requests wait for it");
        }
        if (auto notified = platform::NotifyServiceManager(status); !notified) {
          Say(log, notified.error());
        }
      };
      // Each connection is a descriptor; the rest (model files, the
      // node's own) fit in kReservedFiles. Without max_connections the
      // route keeps what the open-file hard limit allows (D-102).
      const std::uint64_t want = client.max_connections
                                     ? std::uint64_t{*client.max_connections} + kReservedFiles
                                     : std::numeric_limits<std::uint64_t>::max();
      const std::uint64_t files = platform::RaiseOpenFileLimit(want);
      const std::uint64_t fits = ConnectionsFor(files);
      if (client.max_connections && fits < *client.max_connections) {
        Say(log, std::format("the open-file limit is {}: the chat route keeps at most {} "
                             "connections, not the {} configured",
                             files, fits, *client.max_connections));
      }
      options.max_connections = static_cast<std::size_t>(
          client.max_connections ? std::min<std::uint64_t>(*client.max_connections, fits) : fits);
      Say(log, std::format("the chat route's limits: request memory {} bytes set apart, growing "
                           "within the budget to {} bytes{} (bodies, parses, renderings, unread "
                           "output, responses); bodies up to {} bytes; a stream pauses past {} "
                           "unread bytes; {} connections; queue {}; stalls reported after {} s{}; "
                           "a hang confirmed after {} s without progress is recovered (cancel, "
                           "reset the model, restart)",
                           intake.request_floor, intake.request_capacity,
                           client.request_memory_bytes ? " ([client] request_memory_bytes)" : "",
                           intake.max_body, intake.stream_buffer, options.max_connections,
                           client.max_queued ? std::format("at most {}", *client.max_queued)
                                             : std::string("unbounded"),
                           client.stall_seconds, fails ? " (and fail requests)" : "",
                           std::chrono::duration_cast<std::chrono::seconds>(hang).count()));
      options.log = log;
      for (const config::TlsCertificateConfig& cert_cfg : config.tls.certificates) {
        for (const std::string& cert_name : cert_cfg.names) {
          options.hosts.AddName(cert_name);
        }
      }
      if (started) {
        std::vector<std::string> non_loopback_ips;
        bool has_non_loopback = false;
        for (const config::ClientEndpoint& ep : options.bind) {
          if (!api::IsLoopbackHost(ep.address)) {
            has_non_loopback = true;
            if (ep.address != "0.0.0.0" && ep.address != "::") {
              non_loopback_ips.push_back(ep.address);
            }
          }
        }
        if (has_non_loopback) {
          auto tls_log = [log](tls::LogSeverity sev, std::string_view msg) {
            const char* tag = sev == tls::LogSeverity::kError
                                  ? "TLS ERROR"
                                  : (sev == tls::LogSeverity::kWarn ? "TLS WARN" : "TLS");
            Say(log, std::format("{}: {}", tag, msg));
          };
          auto tls_ctx = tls::ServerContext::Create(config.tls, config.storage.state,
                                                    options.hosts.names(), non_loopback_ips,
                                                    std::move(tls_log));
          if (!tls_ctx) {
            started = std::unexpected(
                std::format("front-door TLS initialization failed: {}", tls_ctx.error()));
          } else {
            options.tls = std::move(*tls_ctx);
          }
        }
      }
      if (started) {
        http.emplace(*backend, std::move(options));
        if (auto ports = http->Listen(); !ports) {
          started = std::unexpected(std::format("the chat route cannot listen: {}", ports.error()));
        } else {
          std::string where;
          for (std::size_t i = 0; i < endpoints.size() && i < ports->size(); ++i) {
            const config::ClientEndpoint& e = endpoints[i];
            where += std::format("{}{}{}{}:{}", where.empty() ? "" : ", ", e.ipv6 ? "[" : "",
                                 e.address, e.ipv6 ? "]" : "", (*ports)[i]);
          }
          Say(log, std::format("the chat route listens on {} (/v1/chat/completions, /v1/models); "
                               "Host names accepted besides loopback: {}",
                               where, names));
          for (const std::string& line : unauthenticated) {
            Say(log, line);
          }
        }
      }
      if (started && !config.management.bind.empty()) {
        mgmt_leases.emplace();
        if (auto leases = management::AcquireConfiguredArtifactLeases(config.models, *mgmt_leases,
                                                                      roles.installed);
            !leases) {
          started = std::unexpected(
              std::format("management artifact lease setup failed: {}", leases.error()));
        } else {
          active_artifact_leases = std::move(*leases);
        }
      }
      if (started && !config.management.bind.empty()) {
        management::JobRunnerConfig job_cfg;
        job_cfg.state_dir = roles.state;
        job_cfg.installed_dir = roles.installed;
        job_cfg.checkpoints_dir = config.storage.checkpoints;
        job_cfg.long_term_dir = config.storage.long_term;
        job_cfg.leases = &*mgmt_leases;
        if (auto cg = platform::JobsCgroupRoot(); cg) {
          job_cfg.jobs_cgroup_root = *cg;
        }
        mgmt_jobs.emplace(std::move(job_cfg));
        if (auto recovered = mgmt_jobs->RecoverOnStartup(); !recovered) {
          started = std::unexpected(
              std::format("management job recovery failed: {}", recovered.error()));
        } else if (*recovered > 0) {
          Say(log, std::format("management: settled {} crashed job(s) on startup recovery",
                               *recovered));
        }
      }
      if (started && !config.management.bind.empty()) {
        auto mgmt_listening = ResolveManagementBind(config.management, log);
        if (!mgmt_listening) {
          started = std::unexpected(mgmt_listening.error());
        } else {
          management::ManagementServerConfig mgmt_cfg;
          mgmt_cfg.endpoints = mgmt_listening->endpoints;
          if (!mgmt_cfg.endpoints.empty()) {
            mgmt_cfg.bind_address = mgmt_cfg.endpoints.front().address;
            mgmt_cfg.port = mgmt_cfg.endpoints.front().port;
          }
          mgmt_cfg.installed_dir = roles.installed;
          mgmt_cfg.trace_dir = roles.state / config::kTracesDirectory;
          if (config.management.auth_token_file) {
            auto token = ReadManagementAuthToken(*config.management.auth_token_file);
            if (!token) {
              started = std::unexpected(token.error());
            } else {
              mgmt_cfg.bearer_token = std::move(*token);
            }
          }
          for (const std::string& host_name : mgmt_listening->hosts.names()) {
            mgmt_cfg.allowed_hosts.push_back(host_name);
          }
          for (const std::string& host_name : config.management.allowed_hosts) {
            mgmt_cfg.allowed_hosts.push_back(host_name);
          }
          mgmt_cfg.health_provider = [&http, &server, served]() -> management::ManagementHealth {
            const Health h = http->health();
            const ModelLifecycleTelemetry t = server.lifecycle_telemetry();
            const std::size_t pending = server.lifecycle().PendingCount();
            const std::size_t failed =
                static_cast<std::size_t>(t.shallow_failures + t.background_failed);
            const std::size_t registered =
                static_cast<std::size_t>(t.cache_hits + t.background_registered);
            return management::ManagementHealth{
                .healthy = h.healthy,
                .phase = std::string(PhaseName(h.phase)),
                .models_served = served,
                .models_registered = std::max(registered, served),
                .models_pending = pending,
                .models_failed = failed,
            };
          };
          // The node's diagnostics and controls (M6 D1): answered by the
          // driver at its next unit boundary, however long the unit runs
          // (D-102), on a management worker of the query's own; refused
          // once the runtime stops (CloseNodeQueries below).
          mgmt_cfg.node = [&http](std::string_view route,
                                  std::string_view body) -> management::NodeReply {
            auto answered = http->AskNode(route, body);
            if (!answered) {
              return std::unexpected(management::NodeRefusal{.status = answered.error().status,
                                                             .message = answered.error().message});
            }
            return std::move(*answered);
          };
          if (started) {
            mgmt_server.emplace(std::move(mgmt_cfg), *mgmt_jobs, *mgmt_leases);
            if (auto ms = mgmt_server->Start(); !ms) {
              started = std::unexpected(
                  std::format("the management route cannot listen: {}", ms.error()));
              mgmt_server.reset();
            } else {
              std::string where;
              const auto& eps = mgmt_listening->endpoints;
              const auto& ports = mgmt_server->ports();
              for (std::size_t i = 0; i < eps.size() && i < ports.size(); ++i) {
                const config::ClientEndpoint& e = eps[i];
                where += std::format("{}{}{}{}:{}", where.empty() ? "" : ", ", e.ipv6 ? "[" : "",
                                     e.address, e.ipv6 ? "]" : "", ports[i]);
              }
              Say(log, std::format("the management route listens on {} (/llmp/v1/health, "
                                   "/llmp/v1/models, /llmp/v1/jobs, /llmp/v1/trace, /llmp/v1/node)",
                                   where));
            }
          }
        }
      }
    }
    if (!started) {
      Say(log, "refusing to serve: " + started.error());
      status = kExitFailure;
    } else if (!backend.has_value() || !http.has_value()) {
      Say(log, "refusing to serve: the chat route was not set up");  // not reached
      status = kExitFailure;
    } else {
      constexpr std::array kWatched = {SIGTERM, SIGINT, SIGHUP, SIGCHLD};
      const platform::SignalWatch signals = platform::SignalWatch::Open(kWatched);
      if (!signals.valid()) {
        Say(log, "cannot watch signals");
        status = kExitFailure;
      } else {
        if (auto notified = platform::NotifyServiceManager(std::format(
                "READY=1\nSTATUS=serving {} models on the chat route", backend->Models().size()));
            !notified) {
          Say(log, notified.error());
        }
        Say(log, "ready");
        const auto on_wake = [&]() {
          bool stop = false;
          for (int signo = signals.Take(); signo != 0; signo = signals.Take()) {
            if (signo == SIGCHLD) {
              (void)platform::ReapExited();
            } else if (signo == SIGHUP) {
              Say(log,
                  "the configuration is read only at startup; restart the runtime to apply a "
                  "change");
            } else {
              stop = true;
            }
          }
          return stop;
        };
        auto ran = http->Run(signals.descriptor(), on_wake);
        if (mgmt_server) {
          http->CloseNodeQueries();  // no node worker outlives the driver
          mgmt_server->Stop();
          mgmt_server.reset();
        }
        mgmt_jobs.reset();
        active_artifact_leases.clear();
        if (auto notified = platform::NotifyServiceManager("STOPPING=1"); !notified) {
          Say(log, notified.error());
        }
        if (!ran) {
          Say(log, "stopping after a failure: " + ran.error());
          status = kExitFailure;
        } else {
          Say(log, "stopping");
          // A graceful stop keeps the conversations for the next start
          // (D-105): spilled and recorded, telling the service manager it is
          // still working (each extension a few seconds past the last), so
          // its stop timeout never cuts a stop that makes progress.
          const auto extend = [] {
            std::ignore = platform::NotifyServiceManager(
                std::format("EXTEND_TIMEOUT_USEC={}", kStopExtension.count()));
          };
          extend();
          server.Persist(Clock::now() + kPersistLongest, extend);
          extend();  // and the teardown that follows
        }
      }
    }
    if (mgmt_server) {
      // A path where Run never ran (no signal watch): its node workers end.
      if (http) http->CloseNodeQueries();
      mgmt_server->Stop();
      mgmt_server.reset();
    }
    mgmt_jobs.reset();
    active_artifact_leases.clear();
    http.reset();
    for (const auto& model : server.models())
      if (model->llm())
        Say(log, std::format("serving final {}: {}", model->name(), model->extra()));
    if (auto stopped = server.TearDown(); !stopped) {
      Say(log, "stopping: " + stopped.error());
      status = kExitFailure;
    }
    ladder.set_operations({});  // the server goes
    running.store(nullptr);
  }
  base::SetThreadPulse(nullptr);  // the ladder goes
  return status;
}

}  // namespace llmp::runtime
