// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "cli/doctor.h"

#include <pwd.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <cstddef>
#include <filesystem>
#include <format>
#include <functional>
#include <optional>
#include <string>
#include <string_view>

#include "base/build_info.h"
#include "base/json.h"
#include "base/report.h"
#include "cli/service.h"
#include "config/node_config.h"
#include "config/storage_roles.h"
#include "platform/diagnostics_probe.h"
#include "platform/host_probe.h"
#include "platform/paths.h"
#include "providers/device_probe.h"

namespace llmp::cli {
namespace {

// A local account's uid, if there is one.
std::optional<uid_t> AccountUid(const char* name) {
  std::array<char, 16384> buffer{};
  passwd entry{};
  passwd* found = nullptr;
  if (::getpwnam_r(name, &entry, buffer.data(), buffer.size(), &found) != 0 || found == nullptr) {
    return std::nullopt;
  }
  return entry.pw_uid;
}

std::string Count(std::size_t count, std::string_view noun) {
  return std::format("{} {}{}", count, noun, count == 1 ? "" : "s");
}

bool HasNonLoopbackBind(const config::ClientConfig& client) {
  for (const auto& b : client.bind) {
    if (b.kind == config::BindEntry::Kind::kTailscale) continue;
    if (b.kind == config::BindEntry::Kind::kAddress) {
      const std::string& addr = b.endpoint.address;
      if (addr != "127.0.0.1" && addr != "::1") return true;
    }
  }
  return false;
}

std::optional<config::NodeConfig> LoadDoctorConfig(const DoctorOptions& options) {
  config::LoadOptions load;
  load.main_file_optional = !options.config;
  if (options.config) load.main_file = *options.config;
  auto loaded = config::LoadNodeConfig(load);
  if (!loaded) return std::nullopt;
  return std::move(*loaded);
}

void DescribeMemoryBudget(base::Report& report) {
  base::ReportSection& sec = report.AddSection("memory");
  const auto host_total = platform::TotalMemoryBytes();
  const auto host_avail = platform::AvailableMemoryBytes();
  const auto telemetry = providers::ProbeDeviceTelemetry();
  bool any_unified = false;
  bool any_discrete = false;
  std::uint64_t discrete_vram_total = 0;
  for (const auto& dev : telemetry) {
    if (dev.unified_memory) {
      any_unified = true;
    } else {
      any_discrete = true;
      if (dev.mem_total_bytes) discrete_vram_total += *dev.mem_total_bytes;
    }
  }
  if (any_unified) {
    sec.Add("mode", "unified memory (host RAM and GPU share one budget)");
    if (host_total && host_avail) {
      sec.Add("shared budget", std::format("{} total, {} available", base::FormatBytes(*host_total),
                                           base::FormatBytes(*host_avail)));
    }
  } else if (any_discrete) {
    sec.Add("mode", "discrete GPU VRAM");
    if (discrete_vram_total > 0) {
      sec.Add("device VRAM total", base::FormatBytes(discrete_vram_total));
    }
    if (host_total && host_avail) {
      sec.Add("host RAM", std::format("{} total, {} available", base::FormatBytes(*host_total),
                                      base::FormatBytes(*host_avail)));
    }
  } else {
    sec.Add("mode", "host memory only (no GPU telemetry)");
    if (host_total && host_avail) {
      sec.Add("host RAM", std::format("{} total, {} available", base::FormatBytes(*host_total),
                                      base::FormatBytes(*host_avail)));
    }
  }
}

void DescribePorts(const std::optional<config::NodeConfig>& cfg, base::Report& report) {
  base::ReportSection& sec = report.AddSection("ports");
  const std::uint16_t client_port = cfg ? cfg->client.port : config::kDefaultClientPort;
  const std::uint16_t mgmt_port = cfg ? cfg->management.port : config::kDefaultManagementPort;
  const auto probe_one = [&](std::string_view label, std::uint16_t port) {
    const platform::PortProbeResult res = platform::ProbePort("127.0.0.1", port);
    const std::string key = std::format("{} ({})", label, port);
    if (res.state == platform::PortState::kFree) {
      sec.Add(key, "free");
      return;
    }
    if (res.state == platform::PortState::kListening) {
      const bool is_llmp = res.owner_summary.find("llmp-runtime") != std::string::npos ||
                           res.owner_summary.find("llmp") != std::string::npos;
      if (is_llmp) {
        sec.Add(key, std::format("listening (llmp-runtime: {})", res.owner_summary));
      } else if (res.owner_summary.empty()) {
        sec.Add(key, "listening (process owner unreadable; run as root or check `ss -tlnp`)");
      } else {
        sec.Add(key, std::format("in use by {}", res.owner_summary));
        report.warnings.push_back(
            std::format("port {} ({}) is already in use by {}", port, label, res.owner_summary));
      }
      return;
    }
    sec.Add(key, std::format("probe error ({})", res.error));
  };
  probe_one("client", client_port);
  probe_one("management", mgmt_port);
}

void DescribeFirewall(const std::optional<config::NodeConfig>& cfg, base::Report& report) {
  base::ReportSection& sec = report.AddSection("firewall");
  const std::uint16_t client_port = cfg ? cfg->client.port : config::kDefaultClientPort;
  const bool non_loopback = cfg ? HasNonLoopbackBind(cfg->client) : false;
  const platform::FirewallStatus fw = platform::ProbeFirewall(client_port);
  sec.Add("status", fw.summary.empty() ? (fw.active ? "active" : "inactive") : fw.summary);
  if (fw.active && !fw.port_allowed && !fw.allow_hint.empty()) {
    sec.Add("allow rule", fw.allow_hint);
    if (non_loopback) {
      report.warnings.push_back(std::format(
          "firewall is active while non-loopback bind is configured; allow port {} with: {}",
          client_port, fw.allow_hint));
    }
  }
}

void DescribeServiceAndUpdates(const std::optional<config::NodeConfig>& cfg, base::Report& report) {
  base::ReportSection& sec = report.AddSection("service");
  const bool in_container = platform::IsRunningInContainer();
  sec.Add("container", in_container ? "yes (auto-update disabled)" : "no");
  const platform::SystemdServiceStatus svc = platform::ProbeSystemdService("llmp.service");
  sec.Add("llmp.service", svc.summary.empty() ? svc.active_state : svc.summary);
  sec.Add("cgroup v2", svc.cgroup_v2
                           ? (svc.cgroup_delegated ? "available (delegated)" : "available")
                           : "unavailable");
  if (svc.failed) {
    report.warnings.push_back("service: llmp.service is in a failed state (check `llmp service logs`)");
  }
  const platform::SystemdServiceStatus timer = platform::ProbeSystemdService("llmp-update.timer");
  sec.Add("llmp-update.timer", timer.summary.empty() ? timer.active_state : timer.summary);
  const bool auto_update = cfg ? cfg->service.auto_update : true;
  const std::string_view channel =
      cfg ? config::ToString(cfg->service.update_channel) : std::string_view("beta");
  sec.Add("auto_update", std::format("{} (channel: {})", auto_update ? "true" : "false", channel));
  const std::filesystem::path state_dir =
      cfg ? cfg->storage.state : std::filesystem::path(config::kDefaultDataDir) / "state";
  if (const auto rec = ReadUpdateStatus(state_dir)) {
    std::string val = std::format("{} at {}", rec->status, rec->checked_at);
    if (!rec->message.empty()) val += std::format(" ({})", rec->message);
    sec.Add("last update", val);
  }
}

void DescribeTailscale(base::Report& report) {
  base::ReportSection& sec = report.AddSection("tailscale");
  const platform::TailscaleStatus ts = platform::ProbeTailscale();
  sec.Add("CLI", ts.binary_found ? "found" : "not found");
  sec.Add("tailscaled", ts.daemon_running ? ts.backend_state : "not running");
  if (!ts.magic_dns_name.empty()) {
    sec.Add("MagicDNS", ts.magic_dns_name);
  }
  if (!ts.tailnet_ipv4.empty()) {
    sec.Add("tailnet IPv4", ts.tailnet_ipv4);
  }
  if (!ts.service_status.empty()) {
    sec.Add("service status", ts.service_status);
    if (ts.service_status == "needs_approval") {
      report.warnings.push_back(
          "tailscale: Tailscale Service/Serve approval is pending in the tailnet admin console");
    }
  }
  for (const auto& route : ts.serve_routes) {
    sec.Add("serve route", std::format("https://{}:{} -> {}", route.host, route.port, route.target));
  }
}

}  // namespace

void DescribeBuild(const base::BuildInfo& info, base::Report& report) {
  base::ReportSection& build = report.AddSection("build");
  build.Add("version", std::string(info.version));
  std::string commit = info.commit.empty() ? std::string("unknown") : std::string(info.commit);
  if (info.modified) {
    commit += " (with uncommitted changes)";
  }
  build.Add("commit", commit);
  build.Add("license profile", std::string(info.license_profile));
  build.Add("SDK", std::string(info.sdk));
  build.Add("target", std::string(info.target));
  build.Add("compiler",
            std::format("Clang {}.{}.{}", __clang_major__, __clang_minor__, __clang_patchlevel__));
  build.Add("C++ runtime",
            std::format("libstdc++ from GCC {}, linked statically (D-060)", _GLIBCXX_RELEASE));
}

void DescribeConfiguration(const DoctorOptions& options, base::Report& report) {
  config::LoadOptions load;
  uid_t runtime = ::geteuid();
  std::filesystem::path writable;
  load.main_file_optional = !options.config;
  if (options.config) {
    load.main_file = *options.config;
  } else if (const auto service = AccountUid("llmp")) {
    // Packaged: the unit's sandbox lets the runtime write only its
    // StateDirectory (packaging/llmp.service).
    runtime = *service;
    writable = config::kDefaultDataDir;
  }
  base::ReportSection& section = report.AddSection("configuration");
  section.Add("runtime's user", std::format("uid {}", runtime));
  auto loaded = config::LoadNodeConfig(load);
  if (!loaded) {
    section.Add(
        "files",
        std::format("{} and {} (not valid)", load.main_file.string(),
                    std::filesystem::path(load.main_file).replace_extension(".d").string()));
    for (const config::Diagnostic& diagnostic : loaded.error()) {
      report.problems.emplace_back("configuration: " + config::FormatDiagnostic(diagnostic));
    }
    return;
  }
  if (loaded->files.empty()) {
    section.Add("files", "none: the built-in defaults, a standalone node");
  } else {
    for (const std::filesystem::path& file : loaded->files) {
      section.Add("file", file.string());
      // Never refused (D-073 as amended on 2026-10-09), but worth knowing.
      struct stat status{};
      if (::stat(file.c_str(), &status) == 0 && (status.st_mode & S_IWOTH) != 0) {
        report.warnings.push_back(
            std::format("configuration: {} can be written by any user (mode {})", file.string(),
                        platform::OctalMode(status.st_mode)));
      }
    }
  }
  section.Add("node", loaded->membership
                          ? std::format("cluster member {}", loaded->membership->node_id)
                          : std::string("standalone"));
  if (loaded->membership) {
    report.problems.emplace_back(
        "configuration: this build has no cluster support, so the runtime refuses a "
        "cluster member's configuration (cluster membership arrives in M6a)");
  }
  struct stat anchor{};
  if (::lstat(load.anchor.c_str(), &anchor) == 0) {
    section.Add("enrollment anchor", load.anchor.string() + " (present)");
    report.problems.push_back(
        std::format("the enrollment anchor {} exists, and this build, which has no cluster "
                    "support, refuses to start while it does (D-063)",
                    load.anchor.string()));
  } else {
    section.Add("enrollment anchor", load.anchor.string() + " (absent)");
  }
  config::DescribeStorage(loaded->storage, runtime, writable, report);
}

bool Doctor(const std::filesystem::path& root, const DoctorOptions& options, base::Report& report,
            const std::function<bool(std::string_view)>& write) {
  DescribeBuild(base::GetBuildInfo(), report);
  platform::DescribeHost(root, report);
  for (auto& section : report.sections) {
    if (section.title == "host") {
      rlimit memlock{};
      if (::getrlimit(RLIMIT_MEMLOCK, &memlock) == 0) {
        section.Add("locked memory limit",
                    memlock.rlim_cur == RLIM_INFINITY
                        ? "unlimited"
                        : base::FormatBytes(static_cast<std::uint64_t>(memlock.rlim_cur)));
      }
      break;
    }
  }
  DescribeConfiguration(options, report);
  // Out before the driver is touched: a wedged GPU can hang cuInit.
  if (!write(SectionsText(report, 0))) {
    return false;
  }
  const std::size_t printed = report.sections.size();
  providers::DescribeDevices(root, report);
  const auto cfg = LoadDoctorConfig(options);
  DescribeMemoryBudget(report);
  DescribePorts(cfg, report);
  DescribeFirewall(cfg, report);
  DescribeServiceAndUpdates(cfg, report);
  DescribeTailscale(report);
  return write(SectionsText(report, printed) + SummaryText(report));
}

std::string Printable(std::string_view text) { return base::Printable(text); }

std::string SectionsText(const base::Report& report, std::size_t first) {
  std::string text;
  for (std::size_t i = first; i < report.sections.size(); ++i) {
    const base::ReportSection& section = report.sections[i];
    text += Printable(section.title) + "\n";
    for (const base::ReportLine& line : section.lines) {
      text += std::format("  {}: {}\n", Printable(line.key), Printable(line.value));
    }
    text += "\n";
  }
  return text;
}

std::string SummaryText(const base::Report& report) {
  std::string text;
  for (const std::string& problem : report.problems) {
    text += std::format("problem: {}\n", Printable(problem));
  }
  for (const std::string& warning : report.warnings) {
    text += std::format("warning: {}\n", Printable(warning));
  }
  const std::string problems =
      report.problems.empty() ? "no problems" : Count(report.problems.size(), "problem");
  text += std::format("doctor: {}, {}\n", problems, Count(report.warnings.size(), "warning"));
  return text;
}

std::string DoctorText(const base::Report& report) {
  return SectionsText(report, 0) + SummaryText(report);
}

std::string DoctorJson(const base::Report& report) {
  std::string out = "{\"ok\":";
  out += report.problems.empty() ? "true" : "false";
  out += ",\"sections\":[";
  for (std::size_t i = 0; i < report.sections.size(); ++i) {
    if (i > 0) out.push_back(',');
    const base::ReportSection& section = report.sections[i];
    out += "{\"title\":";
    base::json::AppendQuoted(section.title, out);
    out += ",\"items\":[";
    for (std::size_t j = 0; j < section.lines.size(); ++j) {
      if (j > 0) out.push_back(',');
      out += "{\"key\":";
      base::json::AppendQuoted(section.lines[j].key, out);
      out += ",\"value\":";
      base::json::AppendQuoted(section.lines[j].value, out);
      out.push_back('}');
    }
    out += "]}";
  }
  out += "],\"problems\":[";
  for (std::size_t i = 0; i < report.problems.size(); ++i) {
    if (i > 0) out.push_back(',');
    base::json::AppendQuoted(report.problems[i], out);
  }
  out += "],\"warnings\":[";
  for (std::size_t i = 0; i < report.warnings.size(); ++i) {
    if (i > 0) out.push_back(',');
    base::json::AppendQuoted(report.warnings[i], out);
  }
  out += "]}\n";
  return out;
}

}  // namespace llmp::cli
