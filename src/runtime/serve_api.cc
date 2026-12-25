// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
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
#include <mutex>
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
#include "base/json.h"
#include "base/report.h"
#include "base/sha256.h"
#include "base/work_pulse.h"
#include "chat/chat.h"
#include "config/api_keys.h"
#include "config/node_config.h"
#include "config/storage_roles.h"
#include "management/jobs.h"
#include "management/server.h"
#include "platform/event_loop.h"
#include "platform/files.h"
#include "platform/host_probe.h"
#include "platform/interfaces.h"
#include "platform/job.h"
#include "platform/process.h"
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
#include "runtime/pair_service.h"
#include "runtime/prefill.h"
#include "runtime/reasoning_sig.h"
#include "runtime/runtime.h"
#include "runtime/service_backend.h"
#include "runtime/serving.h"
#include "runtime/watchdog.h"
#include "scheduler/cohort_schedule.h"
#include "tls/context.h"
#include "tokenizer/tokenizer.h"

extern char** environ;  // NOLINT(readability-redundant-declaration)

namespace llmp::runtime {
namespace {
using service_detail::Say;

std::optional<std::filesystem::path> FindMcpBinary() {
  std::error_code ec;
  if (const auto self = platform::RunningExecutablePath()) {
    const std::filesystem::path beside = self->parent_path() / "llmp-mcp";
    if (std::filesystem::is_regular_file(beside, ec) && ::access(beside.c_str(), X_OK) == 0) {
      return beside;
    }
    const std::filesystem::path dev = self->parent_path().parent_path() / "mcp/llmp-mcp";
    if (std::filesystem::is_regular_file(dev, ec) && ::access(dev.c_str(), X_OK) == 0) {
      return dev;
    }
  }
  const std::filesystem::path packaged = "/usr/libexec/llmp/llmp-mcp";
  if (std::filesystem::is_regular_file(packaged, ec) && ::access(packaged.c_str(), X_OK) == 0) {
    return packaged;
  }
  return std::nullopt;
}

std::optional<std::uint16_t> PickLoopbackPort() {
  const int fd = platform::OpenStreamSocket(AF_INET);
  if (fd < 0) return std::nullopt;
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  std::optional<std::uint16_t> port;
  if (::bind(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0) {
    socklen_t len = sizeof(addr);
    if (::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) == 0) {
      port = ntohs(addr.sin_port);
    }
  }
  (void)::close(fd);
  return port;
}

class ScopedMcpProcess {
 public:
  ScopedMcpProcess() = default;
  ScopedMcpProcess(const ScopedMcpProcess&) = delete;
  ScopedMcpProcess& operator=(const ScopedMcpProcess&) = delete;
  ScopedMcpProcess(ScopedMcpProcess&& other) noexcept : pid_(std::exchange(other.pid_, -1)) {}
  ScopedMcpProcess& operator=(ScopedMcpProcess&& other) noexcept {
    if (this != &other) {
      Stop();
      pid_ = std::exchange(other.pid_, -1);
    }
    return *this;
  }
  ~ScopedMcpProcess() { Stop(); }

  bool Start(const std::filesystem::path& binary, std::uint16_t listen_port,
             const std::string& upstream_url, const std::filesystem::path& ca_cert_path,
             std::FILE* log) {
    Stop();
    std::vector<std::string> args = {
        binary.string(), "--listen",   std::format("127.0.0.1:{}", listen_port),
        "--upstream",    upstream_url,
    };
    if (!ca_cert_path.empty()) {
      args.emplace_back("--ca-cert");
      args.push_back(ca_cert_path.string());
    }
    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (std::string& a : args) argv.push_back(a.data());
    argv.push_back(nullptr);

    posix_spawn_file_actions_t actions;
    if (::posix_spawn_file_actions_init(&actions) != 0) {
      Say(log, "mcp: posix_spawn_file_actions_init failed");
      return false;
    }
    (void)::posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
    (void)::posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, "/dev/null", O_WRONLY, 0);

    posix_spawnattr_t attr;
    if (::posix_spawnattr_init(&attr) != 0) {
      (void)::posix_spawn_file_actions_destroy(&actions);
      Say(log, "mcp: posix_spawnattr_init failed");
      return false;
    }
    sigset_t empty_mask;
    sigemptyset(&empty_mask);
    (void)::posix_spawnattr_setsigmask(&attr, &empty_mask);
    (void)::posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETSIGMASK);

    pid_t child = -1;
    const int rc = ::posix_spawn(&child, binary.c_str(), &actions, &attr, argv.data(), environ);
    (void)::posix_spawnattr_destroy(&attr);
    (void)::posix_spawn_file_actions_destroy(&actions);
    if (rc != 0 || child <= 0) {
      Say(log, std::format("mcp: failed to start {} (errno {})", binary.string(), rc));
      return false;
    }
    platform::ClaimPid(child);
    int start_status = 0;
    pid_t exited = 0;
    do {
      exited = ::waitpid(child, &start_status, WNOHANG);
    } while (exited < 0 && errno == EINTR);
    if (exited == child || (exited < 0 && errno == ECHILD)) {
      platform::ReleasePid(child);
      Say(log, std::format("mcp: {} exited immediately after start", binary.string()));
      return false;
    }
    pid_ = child;
    return true;
  }

  void Stop() noexcept {
    if (pid_ <= 0) return;
    const pid_t pid = pid_;
    pid_ = -1;
    (void)::kill(pid, SIGTERM);
    int status = 0;
    bool reaped = false;
    for (int i = 0; i < 80; ++i) {
      pid_t r = 0;
      do {
        r = ::waitpid(pid, &status, WNOHANG);
      } while (r < 0 && errno == EINTR);
      if (r == pid || (r < 0 && errno == ECHILD)) {
        reaped = true;
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    if (!reaped) {
      (void)::kill(pid, SIGKILL);
      pid_t r = 0;
      do {
        r = ::waitpid(pid, &status, 0);
      } while (r < 0 && errno == EINTR);
    }
    platform::ReleasePid(pid);
  }

  pid_t pid() const noexcept { return pid_; }

 private:
  pid_t pid_ = -1;
};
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

std::expected<std::vector<config::ApiKeyEntry>, std::string> LoadClientKeyEntries(
    const config::ClientConfig& client) {
  std::vector<config::ApiKeyEntry> entries;
  entries.reserve(client.api_keys.size());
  for (const std::string& inline_key : client.api_keys) {
    if (entries.size() >= config::kMaxApiKeys) {
      return std::unexpected(
          std::format("[client] api_keys exceeds maximum of {} API keys", config::kMaxApiKeys));
    }
    entries.push_back(config::ApiKeyEntry{
        .id = {}, .role = config::KeyRole::kInference, .secret = inline_key, .label = {}});
  }
  if (!client.api_key_file) {
    return entries;
  }
  auto file_entries = config::LoadApiKeyEntries(*client.api_key_file);
  if (!file_entries) {
    return std::unexpected(std::format("[client] api_key_file {}: {}",
                                       client.api_key_file->string(), file_entries.error()));
  }
  if (entries.size() + file_entries->size() > config::kMaxApiKeys) {
    return std::unexpected(std::format("[client] api_key_file {} exceeds maximum of {} API keys",
                                       client.api_key_file->string(), config::kMaxApiKeys));
  }
  for (config::ApiKeyEntry& entry : *file_entries) {
    entries.push_back(std::move(entry));
  }
  return entries;
}

api::KeyScopeResolver MakeKeyScopeResolver(std::vector<config::ApiKeyEntry> entries,
                                           bool auth_required) {
  if (entries.empty()) {
    if (!auth_required) {
      return {};
    }
    // Keep auth enabled and reject every credential (e.g. after revoking the
    // last key in api_key_file).
    return [](std::string_view) -> std::optional<api::AuthScope> { return std::nullopt; };
  }
  auto shared = std::make_shared<const std::vector<config::ApiKeyEntry>>(std::move(entries));
  return [shared](std::string_view presented_key) -> std::optional<api::AuthScope> {
    const auto matched = config::MatchApiKey(*shared, presented_key);
    if (!matched) {
      return std::nullopt;
    }
    return *matched == config::KeyRole::kAdmin ? api::AuthScope::kAdmin
                                               : api::AuthScope::kInference;
  };
}

void AppendUnique(std::vector<std::string>& out, std::string_view value) {
  if (value.empty()) return;
  if (std::ranges::find(out, value) == out.end()) {
    out.emplace_back(value);
  }
}

std::optional<std::string> TailnetDomainFromNames(std::span<const std::string> names) {
  constexpr std::string_view kTsNet = ".ts.net";
  for (const std::string& raw : names) {
    std::string lower = raw;
    std::ranges::transform(lower, lower.begin(), [](unsigned char c) {
      return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : static_cast<char>(c);
    });
    while (lower.ends_with('.')) lower.pop_back();
    if (!lower.ends_with(kTsNet)) continue;
    const std::string_view stem = std::string_view(lower).substr(0, lower.size() - kTsNet.size());
    const std::size_t prev_dot = stem.rfind('.');
    const std::string_view tailnet =
        prev_dot == std::string_view::npos ? stem : stem.substr(prev_dot + 1);
    if (!tailnet.empty()) {
      return std::format("{}.ts.net", tailnet);
    }
  }
  return std::nullopt;
}

std::expected<management::InstallJobRequest, api::Error> ParseInstallJobRequest(
    std::string_view body) {
  const auto bad = [](std::string message) -> api::Error {
    return api::Error{.status = 400,
                      .type = "invalid_request_error",
                      .message = std::move(message),
                      .param = {},
                      .code = {}};
  };
  auto doc = base::json::Parse(body);
  if (!doc || !doc->root().is_object()) {
    return std::unexpected(bad("install request body must be a JSON object"));
  }
  const base::json::Value& root = doc->root();
  for (std::size_t i = 0; i < root.size(); ++i) {
    const std::string_view key = root.key(i);
    if (key == "endpoint" || key == "archive" || key == "config") {
      return std::unexpected(
          bad(std::format("field '{}' is not permitted on the front-door install route", key)));
    }
    if (key != "repo" && key != "quant" && key != "conflict_key") {
      return std::unexpected(bad(std::format("unknown field '{}' in install request", key)));
    }
  }
  const auto repo = root.find("repo");
  if (!repo || !repo->is_string() || repo->string().empty()) {
    return std::unexpected(bad("install request requires non-empty string 'repo'"));
  }
  management::InstallJobRequest req;
  req.repo_spec = std::string(repo->string());
  if (const auto q = root.find("quant"); q && !q->is_null()) {
    if (!q->is_string()) return std::unexpected(bad("install 'quant' must be a string"));
    req.quant = std::string(q->string());
  }
  if (const auto ck = root.find("conflict_key"); ck && !ck->is_null()) {
    if (!ck->is_string()) return std::unexpected(bad("install 'conflict_key' must be a string"));
    req.conflict_key = std::string(ck->string());
  }
  return req;
}

std::expected<std::string, std::string> ReadManagementAuthToken(const std::filesystem::path& path) {
  std::ifstream tf(path);
  if (!tf) {
    return std::unexpected(
        std::format("could not open [management] auth_token_file {}", path.string()));
  }
  std::string line;
  while (std::getline(tf, line)) {
    while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) {
      line.pop_back();
    }
    std::size_t start = 0;
    while (start < line.size() && (line[start] == ' ' || line[start] == '\t')) {
      ++start;
    }
    const std::string_view trimmed = std::string_view(line).substr(start);
    if (!trimmed.empty() && trimmed.front() != '#') {
      if (trimmed.size() > config::kMaxApiKeyBytes || base::Printable(trimmed) != trimmed) {
        return std::unexpected(std::format(
            "[management] auth_token_file {} contains an invalid token", path.string()));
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
  if (config.dev_pair.enabled) {
    if (serving.per_layer_swap_overlap || serving.deferred_drafter || serving.overlapped_lanes ||
        serving.coresident_switch_skip) {
      Say(log, "dev_pair requires synchronous single-resident activation");
      return kExitFailure;
    }
    serving.single_resident_control = true;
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
  // Hang recovery's last resort runs on the watchdog thread, which does not
  // own `SpillStore` or `spill_writes_` (driver-owned without a lock): nothing
  // new is spilled or persisted here, since both the device and the driver
  // may be what hangs.
  std::atomic<Server*> running{nullptr};
  ladder.set_last_resort([log, &running](const std::string& why) {
    // The exit at the deadline, whatever blocks below (a log that cannot be
    // written): exit is bounded, never a wait on the hang itself.
    std::thread([] {
      std::this_thread::sleep_for(kLastResortKeep + kLastResortExitSlack);
      std::_Exit(kExitFailure);
    }).detach();
    Say(log, why);
    std::ignore = platform::NotifyServiceManager("STATUS=exiting after a confirmed hang");
    if (running.load() != nullptr) {
      Say(log, "skipping entry-store persistence on hang recovery's watchdog thread");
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
    std::optional<pair::Service> paired;
    const bool follower = config.dev_pair.enabled && config.dev_pair.rank == 1;
    if (started && config.dev_pair.enabled) {
      paired.emplace(server, config.dev_pair);
      started = paired->Open();
      ladder.set_pair_reset(paired->ResetCallback());
    }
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
    ScopedMcpProcess mcp_child;
    const std::filesystem::path config_path = serving.config_path;
    const std::filesystem::path anchor_path = serving.anchor_path;
    const bool config_optional = serving.config_optional;
    std::mutex reload_mu;
    const auto do_reload = [&reload_mu, &http, &config, config_path, anchor_path, config_optional,
                            log]() -> management::NodeReply {
      const std::scoped_lock lock(reload_mu);
      if (!http.has_value()) {
        return std::unexpected(
            management::NodeRefusal{.status = 503, .message = "front-door server not running"});
      }
      const config::NodeConfig* active = &config;
      std::optional<config::NodeConfig> reloaded;
      if (!config_path.empty()) {
        auto loaded = config::LoadNodeConfig(config::LoadOptions{
            .main_file = config_path,
            .main_file_optional = config_optional,
            .anchor =
                anchor_path.empty() ? std::filesystem::path(config::kDefaultAnchor) : anchor_path});
        if (!loaded) {
          std::string msg = "failed to reload node config";
          if (!loaded.error().empty()) {
            msg += ": " + config::FormatDiagnostic(loaded.error().front());
          }
          Say(log, std::format("reload warning: {} (keeping previous config)", msg));
          return std::unexpected(management::NodeRefusal{.status = 400, .message = std::move(msg)});
        }
        reloaded = std::move(*loaded);
        active = &*reloaded;
      }
      const std::string tls_summary = http->ReloadTls();
      api::Server::DynamicOptions dyn;
      auto keys = LoadClientKeyEntries(active->client);
      if (!keys) {
        Say(log, std::format("reload warning: {} (keeping previous API keys)", keys.error()));
        return std::unexpected(management::NodeRefusal{.status = 500, .message = keys.error()});
      }
      const bool auth_required =
          !active->client.api_keys.empty() || active->client.api_key_file.has_value();
      const std::size_t key_count = keys->size();
      dyn.key_scope_resolver = MakeKeyScopeResolver(std::move(*keys), auth_required);
      dyn.cors_allowed_origins = active->client.cors_allowed_origins;
      std::vector<std::string> extra_hosts;
      for (const std::string& h : active->client.allowed_hosts) AppendUnique(extra_hosts, h);
      for (const std::string& h : active->tls.extra_names) AppendUnique(extra_hosts, h);
      dyn.allowed_hosts = std::move(extra_hosts);
      dyn.default_model = active->client.default_model;
      dyn.model_aliases = active->client.aliases;
      http->ReloadDynamicOptions(std::move(dyn));
      Say(log, std::format("reloaded live configuration (tls: {}, api_keys_reloaded={}, "
                           "cors_origins={})",
                           tls_summary, key_count, active->client.cors_allowed_origins.size()));
      std::string tls_quoted;
      base::json::AppendQuoted(tls_summary, tls_quoted);
      return std::format("{{\"status\":\"reloaded\",\"tls\":{},\"cors_origins\":{}}}\n", tls_quoted,
                         active->client.cors_allowed_origins.size());
    };
    if (started && !follower) {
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
      const config::ClientConfig& client = config.client;
      const auto seconds = [](std::optional<std::uint32_t> s) {
        return s ? std::optional<std::chrono::milliseconds>(std::chrono::seconds(*s))
                 : std::nullopt;
      };
      options.mdns = client.mdns;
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
      std::vector<config::ModelEntry> enabled_models;
      for (const config::ModelEntry& model : config.models) {
        if (!model.enabled) continue;
        enabled_models.push_back(model);
        options.model_switching.insert_or_assign(model.name, rules(model.switching));
        if (model.background_only()) {
          options.background_models.insert(model.name);
        }
      }
      const bool auth_required = !client.api_keys.empty() || client.api_key_file.has_value();
      if (auto loaded_keys = LoadClientKeyEntries(client); !loaded_keys) {
        started = std::unexpected(loaded_keys.error());
      } else {
        options.key_scope_resolver = MakeKeyScopeResolver(std::move(*loaded_keys), auth_required);
      }
      options.default_model = client.default_model;
      options.model_aliases = client.aliases;
      if (const char* path = std::getenv("LLMP_VAD_MODEL")) {  // NOLINT(concurrency-mt-unsafe)
        options.vad_model = path;
      }
      options.store_dir = config.storage.installed;
      options.archive_dir = config.storage.checkpoints;
      for (const std::string& origin : client.cors_allowed_origins) {
        options.hosts.AddCorsOrigin(origin);
      }
      options.file_spill_dir = config.storage.spill;
      options.file_retention = std::chrono::hours(config.memory.retention_hours);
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
      options.hosts.AddAllowedHosts(config.client.allowed_hosts);
      options.hosts.AddAllowedHosts(config.tls.extra_names);
      for (const config::TlsCertificateConfig& cert_cfg : config.tls.certificates) {
        for (const std::string& cert_name : cert_cfg.names) {
          options.hosts.AddName(cert_name);
        }
      }
      std::vector<std::string> non_loopback_ips;
      bool has_non_loopback = false;
      bool has_wildcard = false;
      for (const config::ClientEndpoint& ep : options.bind) {
        if (!api::IsLoopbackHost(ep.address)) {
          has_non_loopback = true;
          if (ep.address == "0.0.0.0" || ep.address == "::") {
            has_wildcard = true;
          } else {
            AppendUnique(non_loopback_ips, ep.address);
          }
        }
      }
      platform::NodeIdentity identity;
      const bool need_identity = has_non_loopback || !config.tailscale.service.empty();
      if (need_identity) {
        identity = platform::DiscoverNodeIdentity(kLookupBudget);
      }
      std::optional<std::string> tailscale_service_fqdn;
      if (!config.tailscale.service.empty()) {
        auto tailnet = TailnetDomainFromNames(identity.tailscale_dns_names);
        if (!tailnet) {
          tailnet = TailnetDomainFromNames(options.hosts.names());
        }
        if (tailnet) {
          tailscale_service_fqdn = std::format("{}.{}", config.tailscale.service, *tailnet);
          options.hosts.AddName(*tailscale_service_fqdn);
        }
      }
      if (started && has_non_loopback) {
        if (has_wildcard) {
          for (const std::string& ip : identity.non_loopback_ips) {
            AppendUnique(non_loopback_ips, ip);
          }
        }
        std::vector<std::string> local_ca_dns;
        for (const std::string& name : options.hosts.names()) AppendUnique(local_ca_dns, name);
        AppendUnique(local_ca_dns, identity.short_hostname);
        AppendUnique(local_ca_dns, identity.canonical_fqdn);
        for (const std::string& name : identity.ptr_fqdns) AppendUnique(local_ca_dns, name);
        for (const std::string& name : identity.search_domain_fqdns) {
          AppendUnique(local_ca_dns, name);
        }
        for (const std::string& name : identity.tailscale_dns_names) {
          AppendUnique(local_ca_dns, name);
        }
        for (const std::string& name : config.tls.extra_names) AppendUnique(local_ca_dns, name);
        if (tailscale_service_fqdn) AppendUnique(local_ca_dns, *tailscale_service_fqdn);
        auto tls_log = [log](tls::LogSeverity sev, std::string_view msg) {
          const char* tag = sev == tls::LogSeverity::kError
                                ? "TLS ERROR"
                                : (sev == tls::LogSeverity::kWarn ? "TLS WARN" : "TLS");
          Say(log, std::format("{}: {}", tag, msg));
        };
        auto tls_ctx = tls::ServerContext::Create(config.tls, config.storage.state, local_ca_dns,
                                                  non_loopback_ips, std::move(tls_log));
        if (!tls_ctx) {
          started = std::unexpected(
              std::format("front-door TLS initialization failed: {}", tls_ctx.error()));
        } else {
          options.tls = std::move(*tls_ctx);
          const std::weak_ptr<tls::ServerContext> tls_weak = options.tls;
          options.local_ca_pem_provider = [tls_weak]() -> std::string {
            const auto ctx = tls_weak.lock();
            if (!ctx) return {};
            const std::filesystem::path ca_path = ctx->LocalCaCertPath();
            if (ca_path.empty()) return {};
            if (auto pem = platform::ReadSmallFile(ca_path, std::size_t{256} << 10U)) {
              return *pem;
            }
            return ctx->LocalCaPem();
          };
        }
      }
      if (started && !config.management.bind.empty()) {
        mgmt_leases.emplace();
        if (auto leases = management::AcquireConfiguredArtifactLeases(enabled_models, *mgmt_leases,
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
          started =
              std::unexpected(std::format("management job recovery failed: {}", recovered.error()));
        } else if (*recovered > 0) {
          Say(log,
              std::format("management: settled {} crashed job(s) on startup recovery", *recovered));
        }
      }
      if (started) {
        options.unload_model =
            [&http](std::string_view model) -> std::expected<std::string, api::Error> {
          if (!http) {
            return std::unexpected(api::Error{.status = 503,
                                              .type = "server_error",
                                              .message = "front-door server not running",
                                              .param = {},
                                              .code = {}});
          }
          std::string body = "{\"model\":";
          base::json::AppendQuoted(model, body);
          body += "}";
          return http->AskNode("unload", body);
        };
        options.reload_config = [do_reload]() -> std::expected<std::string, api::Error> {
          auto reply = do_reload();
          if (!reply) {
            return std::unexpected(api::Error{
                .status = reply.error().status,
                .type = reply.error().status >= 500 ? "server_error" : "invalid_request_error",
                .message = reply.error().message,
                .param = {},
                .code = {}});
          }
          return std::move(*reply);
        };
        if (mgmt_jobs && mgmt_leases) {
          management::JobManager* const jobs_ptr = &*mgmt_jobs;
          management::ArtifactLeaseTracker* const leases_ptr = &*mgmt_leases;
          const std::filesystem::path installed_dir = roles.installed;
          options.submit_install_job =
              [jobs_ptr](std::string_view body) -> std::expected<std::string, api::Error> {
            auto parsed = ParseInstallJobRequest(body);
            if (!parsed) return std::unexpected(parsed.error());
            auto submitted = jobs_ptr->SubmitInstallJob(*parsed);
            if (!submitted) {
              return std::unexpected(api::Error{.status = 400,
                                                .type = "invalid_request_error",
                                                .message = submitted.error(),
                                                .param = {},
                                                .code = {}});
            }
            return management::SerializeJobRecord(*submitted);
          };
          options.list_jobs = [jobs_ptr]() -> std::expected<std::string, api::Error> {
            const auto all = jobs_ptr->ListJobs();
            std::string out = "{\"jobs\":[";
            for (std::size_t i = 0; i < all.size(); ++i) {
              if (i > 0) out += ',';
              std::string rec = management::SerializeJobRecord(all[i]);
              if (!rec.empty() && rec.back() == '\n') rec.pop_back();
              out += rec;
            }
            out += "]}\n";
            return out;
          };
          options.get_job =
              [jobs_ptr](std::string_view job_id) -> std::expected<std::string, api::Error> {
            auto job = jobs_ptr->GetJob(job_id);
            if (!job) {
              return std::unexpected(api::Error{.status = 404,
                                                .type = "not_found_error",
                                                .message = "job not found",
                                                .param = {},
                                                .code = {}});
            }
            return management::SerializeJobRecord(*job);
          };
          options.delete_model =
              [installed_dir,
               leases_ptr](std::string_view artifact_id) -> std::expected<std::string, api::Error> {
            auto removed = management::RemoveArtifactQuiesced(installed_dir, artifact_id,
                                                              *leases_ptr, std::chrono::seconds(5));
            if (!removed) {
              const int code = removed.error().ends_with("not found in store") ? 404 : 409;
              return std::unexpected(
                  api::Error{.status = code,
                             .type = code == 404 ? "not_found_error" : "conflict_error",
                             .message = removed.error(),
                             .param = {},
                             .code = {}});
            }
            std::string quoted_id;
            base::json::AppendQuoted(artifact_id, quoted_id);
            return std::format("{{\"removed\":{}}}\n", quoted_id);
          };
        }
        std::optional<std::filesystem::path> spawn_mcp_bin;
        std::uint16_t spawn_mcp_port = 0;
        std::filesystem::path spawn_mcp_ca;
        if (const char* env_mcp =
                std::getenv("LLMP_MCP_UPSTREAM");  // NOLINT(concurrency-mt-unsafe)
            env_mcp != nullptr && env_mcp[0] != '\0') {
          options.mcp_upstream_url = env_mcp;
          Say(log, std::format("mcp: using configured upstream {}", options.mcp_upstream_url));
        } else if (auto bin = FindMcpBinary()) {
          if (auto port = PickLoopbackPort()) {
            spawn_mcp_bin = std::move(bin);
            spawn_mcp_port = *port;
            options.mcp_upstream_url = std::format("http://127.0.0.1:{}", spawn_mcp_port);
            if (options.tls) {
              const std::filesystem::path ca = options.tls->LocalCaCertPath();
              if (!ca.empty()) spawn_mcp_ca = ca;
            }
          }
        }
        const bool has_tls = options.tls != nullptr;
        const bool tls_on_loopback = options.tls_on_loopback;
        const std::string accepted_hosts = HostNames(options.hosts);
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
                               where, accepted_hosts));
          for (const std::string& line : unauthenticated) {
            Say(log, line);
          }
          if (spawn_mcp_bin && !ports->empty()) {
            std::size_t selected = 0;
            for (std::size_t i = 0; i < endpoints.size() && i < ports->size(); ++i) {
              if (api::IsLoopbackHost(endpoints[i].address)) {
                selected = i;
                break;
              }
            }
            const auto& ep = endpoints[selected];
            const bool selected_loopback = api::IsLoopbackHost(ep.address);
            const bool selected_tls = has_tls && (tls_on_loopback || !selected_loopback);
            std::string up_addr = ep.address;
            if (up_addr == "0.0.0.0") up_addr = "127.0.0.1";
            if (up_addr == "::" || up_addr == "[::]") up_addr = "::1";
            const bool needs_brackets =
                (up_addr.find(':') != std::string::npos) && !up_addr.starts_with('[');
            const std::string up_host = needs_brackets ? std::format("[{}]", up_addr) : up_addr;
            const std::uint16_t up_port = (*ports)[selected];
            const std::string self_url =
                std::format("{}://{}:{}", selected_tls ? "https" : "http", up_host, up_port);
            const std::filesystem::path mcp_ca =
                selected_tls ? spawn_mcp_ca : std::filesystem::path{};
            if (mcp_child.Start(*spawn_mcp_bin, spawn_mcp_port, self_url, mcp_ca, log)) {
              Say(log,
                  std::format("mcp: started {} (pid {}) on 127.0.0.1:{} -> {}",
                              spawn_mcp_bin->string(), mcp_child.pid(), spawn_mcp_port, self_url));
            }
          }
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
          mgmt_cfg.reload_provider = do_reload;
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
    } else if (follower) {
      constexpr std::array watched = {SIGTERM, SIGINT};
      const auto signals = platform::SignalWatch::Open(watched);
      if (!signals.valid()) {
        Say(log, "cannot watch signals");
        status = kExitFailure;
      } else {
        if (auto notified =
                platform::NotifyServiceManager("READY=1\nSTATUS=following pair conductor");
            !notified)
          Say(log, notified.error());
        if (!paired->Follow(signals.descriptor()) && signals.Take() == 0) {
          Say(log, "pair follower disconnected without a clean stop");
          status = kExitFailure;
        }
      }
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
              (void)do_reload();
            } else {
              stop = true;
            }
          }
          return stop;
        };
        auto ran = http->Run(signals.descriptor(), on_wake);
        http->ClearControlCallbacks();
        http->CloseNodeQueries();  // no node worker outlives the driver
        if (mgmt_server) {
          mgmt_server->Stop();
          mgmt_server.reset();
        }
        mgmt_jobs.reset();
        active_artifact_leases.clear();
        mcp_child.Stop();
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
        if (paired && !paired->Shutdown()) status = kExitFailure;
      }
    }
    if (http) {
      http->ClearControlCallbacks();
      http->CloseNodeQueries();
    }
    if (mgmt_server) {
      // A path where Run never ran (no signal watch): its node workers end.
      mgmt_server->Stop();
      mgmt_server.reset();
    }
    mgmt_jobs.reset();
    active_artifact_leases.clear();
    mcp_child.Stop();
    http.reset();
    ladder.set_pair_reset({});
    paired.reset();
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
