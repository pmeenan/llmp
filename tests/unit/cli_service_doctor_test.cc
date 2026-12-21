// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Unit tests for M3.11 Wave 3 Lane A:
// - `llmp help [topic]` and `llmp completion bash|zsh|fish`
// - `llmp --version --json`
// - `llmp doctor --json` (including memory, ports, firewall, service, tailscale)
// - `llmp client <target|config|skill>` (zero raw secrets, local_ca reminder)
// - `llmp service` (idle-only gating, status persistence, SHA256SUMS lookup,
//   install --dry-run, update --check --dry-run --json, status --json)
// - `packaging/llmp.1` presence and SPDX header

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "base/build_info.h"
#include "base/json.h"
#include "cli/cli.h"
#include "cli/client_cmd.h"
#include "cli/doctor.h"
#include "cli/help.h"
#include "cli/service.h"

namespace {

using ::testing::HasSubstr;
using ::testing::Not;

class Capture {
 public:
  Capture() : stream_(open_memstream(&buffer_, &size_)) {}
  Capture(const Capture&) = delete;
  Capture& operator=(const Capture&) = delete;
  Capture(Capture&&) = delete;
  Capture& operator=(Capture&&) = delete;
  ~Capture() {
    if (stream_ != nullptr) (void)std::fclose(stream_);
    std::free(buffer_);
  }
  std::FILE* stream() const { return stream_; }
  std::string text() {
    EXPECT_EQ(std::fflush(stream_), 0);
    return {buffer_, size_};
  }

 private:
  char* buffer_ = nullptr;
  std::size_t size_ = 0;
  std::FILE* stream_ = nullptr;
};

struct Result {
  int status;
  std::string out;
  std::string err;
};

Result RunWith(std::vector<std::string_view> args) {
  Capture out;
  Capture err;
  const int status = llmp::cli::Run(args, out.stream(), err.stream());
  return {.status = status, .out = out.text(), .err = err.text()};
}

class ScratchDir {
 public:
  ScratchDir() {
    const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
    const std::filesystem::path parent = base != nullptr ? base : ::testing::TempDir();
    std::error_code ec;
    std::filesystem::create_directories(parent, ec);
    std::string pattern = (parent / "cli-w3a-XXXXXX").string();
    if (::mkdtemp(pattern.data()) != nullptr) {
      path_ = pattern;
    } else {
      ADD_FAILURE() << "cannot create temp dir from " << pattern;
    }
  }
  ScratchDir(const ScratchDir&) = delete;
  ScratchDir& operator=(const ScratchDir&) = delete;
  ScratchDir(ScratchDir&&) = delete;
  ScratchDir& operator=(ScratchDir&&) = delete;
  ~ScratchDir() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }
  const std::filesystem::path& path() const { return path_; }

 private:
  std::filesystem::path path_;
};

TEST(HelpAndCompletion, AllTopicsAndUnknownTopic) {
  const Result list = RunWith({"help"});
  ASSERT_EQ(list.status, llmp::cli::kExitOk) << list.err;
  for (std::string_view topic : {"models", "config", "service", "tailscale", "tls", "mcp",
                                 "clients", "auth", "env", "exit-codes"}) {
    EXPECT_THAT(list.out, HasSubstr(std::string(topic)));
    const Result r = RunWith({"help", topic});
    ASSERT_EQ(r.status, llmp::cli::kExitOk) << topic << ": " << r.err;
    EXPECT_THAT(r.out, HasSubstr(std::format("Topic: {}", topic)));
    EXPECT_EQ(r.err, "");
  }
  const Result bad = RunWith({"help", "does-not-exist"});
  EXPECT_EQ(bad.status, llmp::cli::kExitUsage);
  EXPECT_THAT(bad.err, HasSubstr("unknown topic"));
}

TEST(HelpAndCompletion, ShellCompletionsAndUnknownShell) {
  for (const auto& [shell, marker] : std::vector<std::pair<std::string_view, std::string_view>>{
           {"bash", "complete -F _llmp_completions llmp"},
           {"zsh", "#compdef llmp"},
           {"fish", "complete -c llmp"},
       }) {
    const Result r = RunWith({"completion", shell});
    ASSERT_EQ(r.status, llmp::cli::kExitOk) << shell << ": " << r.err;
    EXPECT_THAT(r.out, HasSubstr(std::string(marker)));
    EXPECT_THAT(r.out, HasSubstr("service"));
    EXPECT_THAT(r.out, HasSubstr("client"));
    EXPECT_THAT(r.out, HasSubstr("doctor"));
    EXPECT_THAT(r.out, HasSubstr("completion"));
  }
  const Result bad = RunWith({"completion", "tcsh"});
  EXPECT_EQ(bad.status, llmp::cli::kExitUsage);
}

TEST(VersionJson, ContainsBuildAndCapabilities) {
  const Result r = RunWith({"--version", "--json"});
  ASSERT_EQ(r.status, llmp::cli::kExitOk) << r.err;
  EXPECT_EQ(r.err, "");
  const auto doc = llmp::base::json::Parse(r.out);
  ASSERT_TRUE(doc.has_value()) << r.out;
  const auto root = doc->root();
  ASSERT_TRUE(root.is_object());
  ASSERT_TRUE(root.find("version").has_value());
  ASSERT_TRUE(root.find("commit").has_value());
  ASSERT_TRUE(root.find("license_profile").has_value());
  ASSERT_TRUE(root.find("sdk").has_value());
  ASSERT_TRUE(root.find("target").has_value());
  ASSERT_TRUE(root.find("device").has_value());
  const auto caps = root.find("capabilities");
  ASSERT_TRUE(caps.has_value() && caps->is_object());
  ASSERT_TRUE(caps->find("gpu_available").has_value());
  ASSERT_TRUE(caps->find("l2_cache_bytes").has_value());
}

TEST(DoctorJson, EmitsExpandedSections) {
  const ScratchDir scratch;
  const std::filesystem::path cfg = scratch.path() / "llmp.toml";
  std::ofstream(cfg) << std::format(
      "schema_version = 2\n[storage]\ndata_dir = \"{}\"\n",
      (scratch.path() / "data").string());
  const Result r = RunWith({"doctor", "--config", cfg.c_str(), "--json"});
  EXPECT_EQ(r.err, "");
  const auto doc = llmp::base::json::Parse(r.out);
  ASSERT_TRUE(doc.has_value()) << r.out;
  const auto root = doc->root();
  ASSERT_TRUE(root.find("ok").has_value());
  EXPECT_EQ(r.status, root.find("ok")->boolean() ? llmp::cli::kExitOk : llmp::cli::kExitFailure);
  const auto sections = root.find("sections");
  ASSERT_TRUE(sections.has_value() && sections->is_array());
  std::set<std::string> titles;
  for (std::size_t i = 0; i < sections->size(); ++i) {
    const auto t = sections->at(i).find("title");
    if (t && t->is_string()) titles.emplace(t->string());
  }
  for (const char* expected :
       {"build", "host", "RDMA", "configuration", "storage", "memory", "ports", "firewall",
        "service", "tailscale"}) {
    EXPECT_TRUE(titles.contains(expected)) << "missing section: " << expected;
  }
}

TEST(ClientCmd, GeneratesSnippetsAndSkillsWithoutRawSecrets) {
  const ScratchDir scratch;
  const std::filesystem::path cfg = scratch.path() / "llmp.toml";
  const std::string raw_secret = "llmp_inf_must_never_appear_in_client_output";
  std::ofstream(cfg) << std::format(
      "schema_version = 2\n"
      "[storage]\n"
      "data_dir = \"{}\"\n"
      "[client]\n"
      "api_keys = [\"{}\"]\n"
      "[tls]\n"
      "local_ca = true\n",
      (scratch.path() / "data").string(), raw_secret);

  for (std::string_view target :
       {"opencode", "claude-code", "codex", "gemini", "antigravity", "cursor", "openai", "ollama",
        "env"}) {
    const Result r = RunWith(
        {"client", target, "--url", "https://spark.local:8114", "--config", cfg.c_str()});
    ASSERT_EQ(r.status, llmp::cli::kExitOk) << target << ": " << r.err;
    EXPECT_THAT(r.out, Not(HasSubstr(raw_secret))) << target;
    EXPECT_THAT(r.out, HasSubstr("LLMP_API_KEY")) << target;
    EXPECT_THAT(r.out, HasSubstr("llmp tls ca-install")) << target;
  }

  // Tailscale .ts.net URL should not emit the local_ca reminder.
  const Result ts_r = RunWith(
      {"client", "config", "--client", "opencode", "--url", "https://spark.tail1234.ts.net",
       "--config", cfg.c_str()});
  ASSERT_EQ(ts_r.status, llmp::cli::kExitOk) << ts_r.err;
  EXPECT_THAT(ts_r.out, Not(HasSubstr("llmp tls ca-install")));
  EXPECT_THAT(ts_r.out, Not(HasSubstr(raw_secret)));

  const Result skill_r = RunWith(
      {"client", "skill", "all", "--url", "https://spark.local:8114", "--os", "all",
       "--config", cfg.c_str(), "--json"});
  ASSERT_EQ(skill_r.status, llmp::cli::kExitOk) << skill_r.err;
  EXPECT_THAT(skill_r.out, Not(HasSubstr(raw_secret)));
  const auto doc = llmp::base::json::Parse(skill_r.out);
  ASSERT_TRUE(doc.has_value()) << skill_r.out;
  const auto targets = doc->root().find("targets");
  ASSERT_TRUE(targets.has_value() && targets->is_array());
  EXPECT_EQ(targets->size(), 7U);

  EXPECT_TRUE(llmp::cli::NeedsLocalCaReminder("https://192.168.1.10:8114", true));
  EXPECT_FALSE(llmp::cli::NeedsLocalCaReminder("https://192.168.1.10:8114", false));
  EXPECT_FALSE(llmp::cli::NeedsLocalCaReminder("https://spark.example.ts.net", true));
  EXPECT_FALSE(llmp::cli::NeedsLocalCaReminder("http://127.0.0.1:8114", true));
}

TEST(ServiceCmd, IdleCheckEvaluatesStatusAndJobsConservatively) {
  // Real RenderStatus() JSON shape (src/runtime/node_diagnostics.cc:134-207).
  const std::string idle_status =
      R"({"node":{"mode":"standalone","budget_bytes":1000,"configured_budget_bytes":1000,"free_bytes":500,"occupancy":{"total_bytes":500,"held_bytes":0,"retained_bytes":0,"idle_bytes":500,"pinned_bytes":0,"loading_bytes":0,"evicting_bytes":0,"quarantined_bytes":0,"by_class":{}}},"models":[{"model":"demo","llm":true,"active":false,"running":false,"written_back":false,"weight_bytes":500,"weight_resident_bytes":500,"slots":4,"busy":0,"held":0,"with_state":0,"state_resident_bytes":0,"state_spilled_bytes":0}]})";
  EXPECT_TRUE(llmp::cli::EvaluateUpdateIdle(idle_status, R"({"jobs":[]})").idle);
  EXPECT_TRUE(
      llmp::cli::EvaluateUpdateIdle(
          idle_status,
          R"({"jobs":[{"id":"j1","status":"succeeded"},{"id":"j2","state":"cancelled"}]})")
          .idle);

  // Missing `models` array must fail closed (unreadable).
  const auto missing_models = llmp::cli::EvaluateUpdateIdle(
      R"({"node":{"occupancy":{"loading_bytes":0,"evicting_bytes":0}}})", R"({"jobs":[]})");
  EXPECT_FALSE(missing_models.idle);
  EXPECT_THAT(missing_models.reason, HasSubstr("unreadable"));

  // Model busy > 0, held > 0, or running == true.
  const auto busy_model = llmp::cli::EvaluateUpdateIdle(
      R"({"node":{"occupancy":{"loading_bytes":0,"evicting_bytes":0}},"models":[{"model":"qwen","llm":true,"running":false,"busy":2,"held":0}]})",
      R"({"jobs":[]})");
  EXPECT_FALSE(busy_model.idle);
  EXPECT_THAT(busy_model.reason, HasSubstr("busy=2"));

  const auto held_model = llmp::cli::EvaluateUpdateIdle(
      R"({"node":{"occupancy":{"loading_bytes":0,"evicting_bytes":0}},"models":[{"model":"qwen","llm":true,"running":false,"busy":0,"held":1}]})",
      R"({"jobs":[]})");
  EXPECT_FALSE(held_model.idle);
  EXPECT_THAT(held_model.reason, HasSubstr("held=1"));

  const auto running_non_llm = llmp::cli::EvaluateUpdateIdle(
      R"({"node":{"occupancy":{"loading_bytes":0,"evicting_bytes":0}},"models":[{"model":"media","llm":false,"running":true}]})",
      R"({"jobs":[]})");
  EXPECT_FALSE(running_non_llm.idle);
  EXPECT_THAT(running_non_llm.reason, HasSubstr("running"));

  // node.occupancy.loading_bytes / evicting_bytes > 0.
  const auto loading_node = llmp::cli::EvaluateUpdateIdle(
      R"({"node":{"occupancy":{"loading_bytes":4096,"evicting_bytes":0}},"models":[]})",
      R"({"jobs":[]})");
  EXPECT_FALSE(loading_node.idle);
  EXPECT_THAT(loading_node.reason, HasSubstr("loading_bytes=4096"));

  const auto evicting_node = llmp::cli::EvaluateUpdateIdle(
      R"({"node":{"occupancy":{"loading_bytes":0,"evicting_bytes":8192}},"models":[]})",
      R"({"jobs":[]})");
  EXPECT_FALSE(evicting_node.idle);
  EXPECT_THAT(evicting_node.reason, HasSubstr("evicting_bytes=8192"));

  // Non-terminal jobs (queued/running/pending).
  for (std::string_view st : {"queued", "running", "pending"}) {
    const auto busy_job = llmp::cli::EvaluateUpdateIdle(
        idle_status, std::format(R"({{"jobs":[{{"id":"j2","status":"{}"}}]}})", st));
    EXPECT_FALSE(busy_job.idle) << st;
    EXPECT_THAT(busy_job.reason, HasSubstr(std::string(st))) << st;
  }

  // Malformed payloads must fail closed (unreadable), never allow blind auto-update.
  EXPECT_FALSE(llmp::cli::EvaluateUpdateIdle("not json", R"({"jobs":[]})").idle);
  EXPECT_FALSE(llmp::cli::EvaluateUpdateIdle(idle_status, "{}").idle);
  EXPECT_FALSE(
      llmp::cli::EvaluateUpdateIdle(idle_status, R"({"jobs":[{"id":"j3"}]})").idle);
}

TEST(ServiceCmd, StatusPersistenceMarkerAndSha256Lookup) {
  const ScratchDir scratch;
  const llmp::cli::UpdateStatusRecord rec{
      .checked_at = "2026-12-21T06:00:00Z",
      .status = "deferred_busy",
      .channel = "beta",
      .install_method = "apt",
      .current_version = "0.2.0",
      .target_version = "0.2.1",
      .message = "active workload detected",
  };
  ASSERT_TRUE(llmp::cli::WriteUpdateStatus(scratch.path(), rec).has_value());
  const auto loaded = llmp::cli::ReadUpdateStatus(scratch.path());
  ASSERT_TRUE(loaded.has_value());
  EXPECT_EQ(loaded->status, "deferred_busy");
  EXPECT_EQ(loaded->channel, "beta");
  EXPECT_EQ(loaded->target_version, "0.2.1");

  std::ofstream(scratch.path() / ".llmp-install-marker")
      << "llmpalooza\nversion=0.2.0-beta.1\nchannel=beta\nrepo=pmeenan/llmp\ninstall_dir="
      << scratch.path().string() << "\n";
  EXPECT_EQ(llmp::cli::DetectInstallMethod(scratch.path()), llmp::cli::InstallMethod::kTarball);

  // Legacy base_url markers continue to be recognized.
  const ScratchDir scratch_legacy;
  std::ofstream(scratch_legacy.path() / ".llmp-install-marker")
      << "base_url=https://example.invalid\n";
  EXPECT_EQ(llmp::cli::DetectInstallMethod(scratch_legacy.path()),
            llmp::cli::InstallMethod::kTarball);

  const std::string expected_hex(64, 'a');
  const std::string sums =
      std::format("{}  llmp-linux-x86_64.tar.gz\n{} *other.tar.gz\n",
                  expected_hex, std::string(64, 'b'));
  const auto found = llmp::cli::LookupSha256Sum(sums, "llmp-linux-x86_64.tar.gz");
  ASSERT_TRUE(found.has_value()) << found.error();
  EXPECT_EQ(*found, expected_hex);
  EXPECT_FALSE(llmp::cli::LookupSha256Sum(sums, "missing.tar.gz").has_value());
}

TEST(ServiceCmd, InstallDryRunUpdateDryRunAndStatusJson) {
  const ScratchDir scratch;
  const std::filesystem::path cfg = scratch.path() / "llmp.toml";
  std::ofstream(cfg) << std::format(
      "schema_version = 2\n[storage]\ndata_dir = \"{}\"\n[service]\nauto_update = true\n",
      (scratch.path() / "data").string());

  const Result inst_user =
      RunWith({"service", "install", "--user", "--config", cfg.c_str(), "--dry-run"});
  ASSERT_EQ(inst_user.status, llmp::cli::kExitOk) << inst_user.err;
  EXPECT_THAT(inst_user.out, HasSubstr("mode: user"));
  EXPECT_THAT(inst_user.out, HasSubstr("systemctl --user daemon-reload"));
  EXPECT_THAT(inst_user.out, HasSubstr("Type=notify"));

  const Result inst_sys =
      RunWith({"service", "install", "--config", cfg.c_str(), "--dry-run"});
  ASSERT_EQ(inst_sys.status, llmp::cli::kExitOk) << inst_sys.err;
  EXPECT_THAT(inst_sys.out, HasSubstr("llmp-update.timer"));
  EXPECT_THAT(inst_sys.out, HasSubstr("systemd-sysusers"));
  EXPECT_THAT(inst_sys.out, HasSubstr("Delegate=memory pids cpu io"));

  // ExecStart quoting for paths with spaces and `%` specifiers.
  const std::string quoted_unit = llmp::cli::RenderServiceUnit(
      true, "/opt/my llmp/llmp-runtime", std::filesystem::path("/home/u/100%/llmp.toml"));
  EXPECT_THAT(quoted_unit, HasSubstr("ExecStart=\"/opt/my llmp/llmp-runtime\" --config \"/home/u/100%%/llmp.toml\""));

  // Reject newlines in --config.
  const Result bad_cfg =
      RunWith({"service", "install", "--user", "--config", "/tmp/a\nb.toml", "--dry-run"});
  EXPECT_EQ(bad_cfg.status, llmp::cli::kExitUsage);

  // User-mode install without --config defaults to XDG/HOME llmp/llmp.toml.
  const Result inst_user_default = RunWith({"service", "install", "--user", "--dry-run"});
  ASSERT_EQ(inst_user_default.status, llmp::cli::kExitOk) << inst_user_default.err;
  EXPECT_THAT(inst_user_default.out, HasSubstr("--config /"));
  EXPECT_THAT(inst_user_default.out, HasSubstr("llmp/llmp.toml"));

  const Result upd =
      RunWith({"service", "update", "--check", "--dry-run", "--json", "--config", cfg.c_str()});
  ASSERT_EQ(upd.status, llmp::cli::kExitOk) << upd.err;
  const auto udoc = llmp::base::json::Parse(upd.out);
  ASSERT_TRUE(udoc.has_value()) << upd.out;
  ASSERT_TRUE(udoc->root().find("status").has_value());
  ASSERT_TRUE(udoc->root().find("install_method").has_value());

  const Result st = RunWith({"service", "status", "--config", cfg.c_str(), "--json"});
  ASSERT_EQ(st.status, llmp::cli::kExitOk) << st.err;
  const auto sdoc = llmp::base::json::Parse(st.out);
  ASSERT_TRUE(sdoc.has_value()) << st.out;
  ASSERT_TRUE(sdoc->root().find("service").has_value());
  ASSERT_TRUE(sdoc->root().find("update_timer").has_value());
}

TEST(PackagingManPage, ExistsWithSpdxHeaderAndCoreCommands) {
  const std::filesystem::path man =
      std::filesystem::path(LLMP_TEST_SOURCE_DIR) / "packaging/llmp.1";
  ASSERT_TRUE(std::filesystem::is_regular_file(man));
  std::ifstream in(man);
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  // REUSE-IgnoreStart
  EXPECT_THAT(text, HasSubstr("SPDX-FileCopyrightText:"));
  EXPECT_THAT(text, HasSubstr("SPDX-License-Identifier: Apache-2.0"));
  // REUSE-IgnoreEnd
  EXPECT_THAT(text, HasSubstr(".TH LLMP 1"));
  EXPECT_THAT(text, HasSubstr("service update"));
  EXPECT_THAT(text, HasSubstr("client skill"));
  EXPECT_THAT(text, HasSubstr("LLMP_MCP_UPSTREAM"));
  EXPECT_THAT(text, HasSubstr("EXIT CODES"));
}

}  // namespace
