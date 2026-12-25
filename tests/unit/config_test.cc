// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The config module: the node document's parsing, merging and schema
// (ParseNodeConfig), and reading it from a main file and its drop-in
// directory (LoadNodeConfig) on scratch trees.

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "config/api_keys.h"
#include "config/config_edit.h"
#include "config/node_config.h"
#include "config/storage_roles.h"
#include "platform/direct_io.h"

namespace {

namespace fs = std::filesystem;
using ::llmp::config::Diagnostic;
using ::llmp::config::FormatDiagnostic;
using ::llmp::config::LoadNodeConfig;
using ::llmp::config::LoadOptions;
using ::llmp::config::NodeConfig;
using ::llmp::config::ParseNodeConfig;
using ::llmp::config::SourceText;
using ::testing::AllOf;
using ::testing::AnyOf;
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::SizeIs;

const fs::path kAnchor = "/var/lib/llmp/enrollment";

std::vector<std::string> Messages(const std::vector<Diagnostic>& diagnostics) {
  std::vector<std::string> out;
  out.reserve(diagnostics.size());
  for (const Diagnostic& d : diagnostics) {
    out.push_back(FormatDiagnostic(d));
  }
  return out;
}

// The diagnostics of files that must fail, formatted.
std::vector<std::string> Failures(const std::vector<SourceText>& files) {
  auto result = ParseNodeConfig(files, kAnchor);
  EXPECT_FALSE(result.has_value());
  return result ? std::vector<std::string>{} : Messages(result.error());
}

std::vector<std::string> Failures(std::string_view text) {
  return Failures({{"a.toml", std::string(text)}});
}

NodeConfig Parsed(const std::vector<SourceText>& files) {
  auto result = ParseNodeConfig(files, kAnchor);
  EXPECT_TRUE(result.has_value()) << ::testing::PrintToString(result ? std::vector<std::string>{}
                                                                     : Messages(result.error()));
  return result.value_or(NodeConfig{});
}

NodeConfig Parsed(std::string_view text) { return Parsed({{"a.toml", std::string(text)}}); }

constexpr std::string_view kMember = R"(schema_version = 2
cluster_file = "/etc/llmp/cluster.toml"
node_id = "af564a6b-8b4e-4528-8140-e50b92b40002"

[credentials]
ca_file = "/etc/llmp/credentials/ca.pem"
certificate_file = "/etc/llmp/credentials/node.pem"
private_key_file = "/etc/llmp/credentials/node-key.pem"

[control]
port = 7443
interfaces = "auto"

[limits]
profile = "initial-v2"
)";

TEST(NodeConfigTest, NoFilesAreTheStandaloneDefaults) {
  const NodeConfig config = Parsed(std::vector<SourceText>{});
  EXPECT_FALSE(config.membership.has_value());
  EXPECT_EQ(config.limits_profile, "initial-v2");
  EXPECT_EQ(config.storage.data_dir, "/var/lib/llmp");
  EXPECT_EQ(config.storage.installed, "/var/lib/llmp/models");
  EXPECT_EQ(config.storage.spill, "/var/lib/llmp/spill");
  EXPECT_EQ(config.storage.state, "/var/lib/llmp/state");
  EXPECT_EQ(config.storage.checkpoints, "/var/lib/llmp/checkpoints");
  EXPECT_FALSE(config.storage.long_term.has_value());
  EXPECT_FALSE(config.storage.archive.has_value());
  EXPECT_THAT(config.files, IsEmpty());
}

TEST(NodeConfigTest, VersionAloneIsTheDefaults) {
  const NodeConfig config = Parsed("schema_version = 2\n");
  EXPECT_FALSE(config.membership.has_value());
  EXPECT_EQ(config.storage.installed, "/var/lib/llmp/models");
  EXPECT_THAT(config.files, ElementsAre("a.toml"));
  using Kind = llmp::config::BindEntry::Kind;
  ASSERT_EQ(config.client.bind.size(), 2U);
  EXPECT_EQ(config.client.bind[0].kind, Kind::kLoopback);
  EXPECT_EQ(config.client.bind[1].kind, Kind::kTailscale);
  EXPECT_EQ(config.client.port, 8114);
  EXPECT_FALSE(config.client.mdns);
  // Every limit permissive by default (D-102): no count, wait or deadline,
  // the byte limits derived from memory, a stall reported only.
  EXPECT_FALSE(config.client.max_connections.has_value());
  EXPECT_EQ(config.client.max_queued, llmp::config::kDefaultMaxQueued);
  EXPECT_FALSE(config.client.queue_wait_seconds.has_value());
  EXPECT_EQ(config.client.stall_seconds, 120U);
  EXPECT_EQ(config.client.stall_action, llmp::config::StallAction::kReport);
  EXPECT_EQ(config.client.mid_conversation_system_policy,
            llmp::config::MidConversationSystemPolicy::kRewrite);
  EXPECT_FALSE(config.client.deadline_cap_seconds.has_value());
  EXPECT_EQ(config.client.idle_seconds, 60U);
  EXPECT_EQ(config.client.request_inactivity_seconds, 60U);
  EXPECT_EQ(config.client.write_inactivity_seconds, llmp::config::kDefaultWriteInactivitySeconds);
  EXPECT_FALSE(config.client.hang_seconds.has_value());
  EXPECT_EQ(config.client.switching.policy, llmp::config::SwitchingPolicy::kPriorityAware);
  EXPECT_EQ(config.client.switching.model_turn_seconds, 30U);
  EXPECT_EQ(config.client.switching.minimum_run_seconds, 5U);
  EXPECT_EQ(config.client.switching.max_switch_pauses, 0U);  // no cap
  EXPECT_EQ(config.client.starvation_bound_seconds, 60U);
  EXPECT_FALSE(config.client.request_memory_bytes.has_value());
  EXPECT_FALSE(config.client.max_body_bytes.has_value());
  EXPECT_FALSE(config.client.stream_buffer_bytes.has_value());
  EXPECT_TRUE(config.client.api_keys.empty());
  EXPECT_FALSE(config.client.api_key_file.has_value());
  EXPECT_TRUE(config.client.cors_allowed_origins.empty());
}

TEST(NodeConfigTest, MdnsRequiresBooleanOptIn) {
  EXPECT_TRUE(Parsed("schema_version = 2\nclient.mdns = true\n").client.mdns);
  EXPECT_FALSE(Failures("schema_version = 2\nclient.mdns = 1\n").empty());
}

// The chat route's listener (D-097 as amended 2026-09-28): symbolic
// entries and any address, one or a list, with the port and the limits.
TEST(NodeConfigTest, TheClientBindsWhereConfigured) {
  using Kind = llmp::config::BindEntry::Kind;
  const NodeConfig four = Parsed("schema_version = 2\n[client]\nbind = \"127.0.0.2:9000\"\n");
  ASSERT_EQ(four.client.bind.size(), 1U);
  EXPECT_EQ(four.client.bind[0].kind, Kind::kAddress);
  EXPECT_EQ(four.client.bind[0].endpoint.address, "127.0.0.2");
  EXPECT_EQ(four.client.bind[0].endpoint.port, 9000);
  const NodeConfig list = Parsed(
      "schema_version = 2\n[client]\nbind = [\"loopback\", \"[::]\", \"0.0.0.0:80\", "
      "\"[FD7A:115C:A1E0::1]:9\", \"192.168.1.5\"]\nport = 9100\nmax_connections = 1000000\n"
      "max_queued = 1\nstall_seconds = 7200\ndeadline_cap_seconds = 2592000\n"
      "queue_wait_seconds = 1\nstall_action = \"fail\"\n"
      "mid_conversation_system_policy = \"refuse\"\nidle_seconds = 5\n"
      "request_inactivity_seconds = 600\nwrite_inactivity_seconds = 30\n"
      "max_body_bytes = 4294967295\nrequest_memory_bytes = 8589934592\n"
      "stream_buffer_bytes = 4096\nhang_seconds = 900\nmodel_turn_seconds = 120\n"
      "starvation_bound_seconds = 90\n");
  ASSERT_EQ(list.client.bind.size(), 5U);
  EXPECT_EQ(list.client.bind[0].kind, Kind::kLoopback);
  EXPECT_EQ(list.client.bind[1].endpoint.address, "::");
  EXPECT_TRUE(list.client.bind[1].endpoint.ipv6);
  EXPECT_EQ(list.client.bind[1].endpoint.port, 0);  // [client] port's
  EXPECT_EQ(list.client.bind[2].endpoint.address, "0.0.0.0");
  EXPECT_EQ(list.client.bind[2].endpoint.port, 80);
  EXPECT_EQ(list.client.bind[3].endpoint.address, "fd7a:115c:a1e0::1");
  EXPECT_EQ(list.client.bind[4].endpoint.address, "192.168.1.5");
  EXPECT_EQ(list.client.port, 9100);
  EXPECT_EQ(list.client.max_connections, 1000000U);
  EXPECT_EQ(list.client.max_queued, 1U);
  EXPECT_EQ(list.client.stall_seconds, 7200U);
  EXPECT_EQ(list.client.deadline_cap_seconds, 2592000U);
  EXPECT_EQ(list.client.queue_wait_seconds, 1U);
  EXPECT_EQ(list.client.stall_action, llmp::config::StallAction::kFail);
  EXPECT_EQ(list.client.mid_conversation_system_policy,
            llmp::config::MidConversationSystemPolicy::kRefuse);
  EXPECT_EQ(list.client.idle_seconds, 5U);
  EXPECT_EQ(list.client.request_inactivity_seconds, 600U);
  EXPECT_EQ(list.client.write_inactivity_seconds, 30U);
  EXPECT_EQ(list.client.max_body_bytes, 4294967295U);
  EXPECT_EQ(list.client.request_memory_bytes, 8589934592U);
  EXPECT_EQ(list.client.stream_buffer_bytes, 4096U);
  EXPECT_EQ(list.client.hang_seconds, 900U);
  EXPECT_EQ(list.client.switching.model_turn_seconds, 120U);
  EXPECT_EQ(list.client.starvation_bound_seconds, 90U);
  const NodeConfig six = Parsed("schema_version = 2\nclient.bind = \"[::1]:8114\"\n");
  EXPECT_EQ(six.client.bind[0].endpoint.address, "::1");
  for (const std::string_view bad :
       {"127.0.0.1:0", "127.0.0.1:65536", "127.0.0.1:08114", "localhost:8114", "::1:8114", "::1",
        "127.0.0.1:+80", "[::1]8114", "[::1", "", "Loopback", "tailnet", "1.2.3", "0.0.0.0:"}) {
    EXPECT_THAT(Failures(std::format("schema_version = 2\n[client]\nbind = \"{}\"\n", bad)),
                ElementsAre(HasSubstr("client.bind must be \"loopback\", \"tailscale\" or an")))
        << bad;
  }
  EXPECT_THAT(Failures("schema_version = 2\n[client]\nbind = \"[::ffff:127.0.0.1]:8114\"\n"),
              ElementsAre(HasSubstr("IPv4-mapped")));
  EXPECT_THAT(Failures("schema_version = 2\n[client]\nbind = [\"loopback\", 8114]\n"),
              ElementsAre(HasSubstr("client.bind[1] must be a string, not an integer")));
  EXPECT_THAT(Failures("schema_version = 2\n[client]\nbind = []\n"),
              ElementsAre(HasSubstr("client.bind must hold 1 to 16 entries, not 0")));
  EXPECT_THAT(Failures("schema_version = 2\n[client]\nbind = 8114\n"),
              ElementsAre(HasSubstr("client.bind must be a string or an array of strings")));
  EXPECT_THAT(Failures("schema_version = 2\n[client]\nport = 0\n"),
              ElementsAre(HasSubstr("client.port must be from 1 to 65535, not 0")));
  // Only the types' and arithmetic's ranges remain (D-102).
  EXPECT_THAT(Failures("schema_version = 2\n[client]\nmax_connections = 4294967296\n"),
              ElementsAre(HasSubstr("client.max_connections must be from 1 to 4294967295")));
  EXPECT_THAT(Failures("schema_version = 2\n[client]\nmax_queued = 0\n"),
              ElementsAre(HasSubstr("client.max_queued must be from 1 to 4294967295")));
  EXPECT_THAT(Failures("schema_version = 2\n[client]\nmax_queued = \"4\"\n"),
              ElementsAre(HasSubstr("client.max_queued must be an integer")));
  EXPECT_TRUE(Parsed("schema_version = 2\n[client]\nstall_seconds = 1\n").client.stall_seconds ==
              1U);
  EXPECT_THAT(Failures("schema_version = 2\n[client]\nstall_seconds = 0\n"),
              ElementsAre(HasSubstr("client.stall_seconds must be from 1 to 2592000 seconds")));
  EXPECT_THAT(Failures("schema_version = 2\n[client]\nstall_seconds = 2592001\n"),
              ElementsAre(HasSubstr("client.stall_seconds must be from 1 to 2592000 seconds")));
  EXPECT_THAT(Failures("schema_version = 2\n[client]\ndeadline_cap_seconds = 0\n"),
              ElementsAre(HasSubstr("client.deadline_cap_seconds must be from 1 to 2592000")));
  EXPECT_THAT(Failures("schema_version = 2\n[client]\nstall_seconds = 120.0\n"),
              ElementsAre(HasSubstr("client.stall_seconds must be an integer, not a float")));
  EXPECT_THAT(Failures("schema_version = 2\n[client]\nstall_action = \"restart\"\n"),
              ElementsAre(HasSubstr(R"(client.stall_action must be "report" or "fail")")));
  EXPECT_EQ(Parsed("schema_version = 2\n[client]\nmid_conversation_system_policy = \"rewrite\"\n")
                .client.mid_conversation_system_policy,
            llmp::config::MidConversationSystemPolicy::kRewrite);
  EXPECT_THAT(Failures("schema_version = 2\n[client]\nmid_conversation_system_policy = \"drop\"\n"),
              ElementsAre(HasSubstr(
                  R"(client.mid_conversation_system_policy must be "rewrite" or "refuse")")));
  EXPECT_THAT(Failures("schema_version = 2\n[client]\nmax_body_bytes = 4294967296\n"),
              ElementsAre(HasSubstr("client.max_body_bytes must be from 1024 to 4294967295")));
  EXPECT_THAT(Failures("schema_version = 2\n[client]\nstream_buffer_bytes = 4095\n"),
              ElementsAre(HasSubstr("client.stream_buffer_bytes must be from 4096")));
  EXPECT_THAT(Failures("schema_version = 2\n[client]\nrequest_memory_bytes = 1048576\n"),
              ElementsAre(HasSubstr("client.request_memory_bytes must be from 16777216")));
  EXPECT_THAT(Failures("schema_version = 2\n[client]\nmax_body_bytes = 33554432\n"
                       "request_memory_bytes = 16777216\n"),
              ElementsAre(HasSubstr("client.max_body_bytes (33554432) must be at most "
                                    "client.request_memory_bytes (16777216)")));
  EXPECT_THAT(Failures("schema_version = 2\n[client]\nhang_seconds = 59\n"),
              ElementsAre(HasSubstr("client.hang_seconds must be from 60 to 2592000 seconds")));
  EXPECT_THAT(Failures("schema_version = 2\n[client]\nmodel_turn_seconds = 0\n"),
              ElementsAre(HasSubstr("client.model_turn_seconds must be from 1 to 2592000")));
  EXPECT_THAT(Failures("schema_version = 2\n[client]\nstarvation_bound_seconds = 0\n"),
              ElementsAre(HasSubstr("client.starvation_bound_seconds must be from 1 to 2592000")));
  // The removed keys are unknown now.
  EXPECT_THAT(Failures("schema_version = 2\n[client]\nbody_budget_bytes = 1048576\n"),
              ElementsAre(HasSubstr("unknown key client.body_budget_bytes")));
  EXPECT_THAT(Failures("schema_version = 2\n[client]\nhosts = []\n"),
              ElementsAre(HasSubstr("unknown key client.hosts")));
}

// Model switching (D-069): [client]'s keys, their ranges, and a model's
// overrides, which win over them for that model's cohorts only.
TEST(NodeConfigTest, SwitchingIsConfiguredNodeWideAndPerModel) {
  using llmp::config::SwitchingPolicy;
  const NodeConfig set = Parsed(
      "schema_version = 2\n[client]\nswitching_policy = \"run_to_completion\"\n"
      "model_turn_seconds = 45\nminimum_run_seconds = 0\nmax_switch_pauses = 3\n"
      "[models.a]\nartifact = \"" +
      std::string(64, 'a') +
      "\"\n"
      "switching_policy = \"time_slicing\"\nmodel_turn_seconds = 10\n"
      "[models.b]\nartifact = \"" +
      std::string(64, 'b') +
      "\"\nmax_switch_pauses = 0\n"
      "minimum_run_seconds = 60\n");
  EXPECT_EQ(set.client.switching.policy, SwitchingPolicy::kRunToCompletion);
  EXPECT_EQ(set.client.switching.model_turn_seconds, 45U);
  EXPECT_EQ(set.client.switching.minimum_run_seconds, 0U);
  EXPECT_EQ(set.client.switching.max_switch_pauses, 3U);
  ASSERT_THAT(set.models, SizeIs(2));
  const auto& a = set.models[0].name == "a" ? set.models[0] : set.models[1];
  const auto& b = set.models[0].name == "a" ? set.models[1] : set.models[0];
  // A model's own key wins; the rest are [client]'s.
  EXPECT_EQ(a.switching.policy, SwitchingPolicy::kTimeSlicing);
  EXPECT_EQ(a.switching.model_turn_seconds, 10U);
  EXPECT_EQ(a.switching.minimum_run_seconds, 0U);
  EXPECT_EQ(a.switching.max_switch_pauses, 3U);
  EXPECT_EQ(b.switching.policy, SwitchingPolicy::kRunToCompletion);
  EXPECT_EQ(b.switching.model_turn_seconds, 45U);
  EXPECT_EQ(b.switching.minimum_run_seconds, 60U);  // up to the starvation bound
  EXPECT_EQ(b.switching.max_switch_pauses, 0U);     // a model may lift [client]'s cap
  for (const SwitchingPolicy policy :
       {SwitchingPolicy::kPriorityAware, SwitchingPolicy::kRunToCompletion,
        SwitchingPolicy::kTimeSlicing}) {
    EXPECT_EQ(llmp::config::SwitchingPolicyOf(llmp::config::ToString(policy)), policy);
  }
  EXPECT_FALSE(llmp::config::SwitchingPolicyOf("priority-aware").has_value());
  EXPECT_THAT(Failures("schema_version = 2\n[client]\nswitching_policy = \"priority\"\n"),
              ElementsAre(HasSubstr(R"(client.switching_policy must be "priority_aware", )"
                                    R"("run_to_completion" or "time_slicing")")));
  EXPECT_THAT(Failures("schema_version = 2\n[client]\nswitching_policy = 1\n"),
              ElementsAre(HasSubstr("client.switching_policy must be")));
  EXPECT_THAT(Failures("schema_version = 2\n[client]\nminimum_run_seconds = 2592001\n"),
              ElementsAre(HasSubstr("client.minimum_run_seconds must be from 0 to 2592000")));
  // The starvation bound wins under every setting (rule 11): no minimum run,
  // [client]'s or a model's own, may exceed it.
  EXPECT_THAT(Failures("schema_version = 2\n[client]\nminimum_run_seconds = 61\n"),
              ElementsAre(HasSubstr("client.minimum_run_seconds (61 seconds) must not exceed "
                                    "client.starvation_bound_seconds (60 seconds)")));
  EXPECT_THAT(Failures("schema_version = 2\n[client]\nstarvation_bound_seconds = 4\n"),
              ElementsAre(HasSubstr("client.minimum_run_seconds (5 seconds) must not exceed "
                                    "client.starvation_bound_seconds (4 seconds)")));
  const NodeConfig raised = Parsed(
      "schema_version = 2\n[client]\nminimum_run_seconds = 90\nstarvation_bound_seconds = 90\n");
  EXPECT_EQ(raised.client.switching.minimum_run_seconds, 90U);
  EXPECT_THAT(Failures("schema_version = 2\n[client]\nmax_switch_pauses = -1\n"),
              ElementsAre(HasSubstr("client.max_switch_pauses must be from 0 to 4294967295")));
  const std::string model =
      "schema_version = 2\n[models.a]\nartifact = \"" + std::string(64, 'a') + "\"\n";
  EXPECT_THAT(Failures(model + "switching_policy = \"fair\"\n"),
              ElementsAre(HasSubstr(R"(models.a.switching_policy must be "priority_aware", )"
                                    R"("run_to_completion" or "time_slicing")")));
  EXPECT_THAT(Failures(model + "minimum_run_seconds = 61\n"),
              ElementsAre(HasSubstr("models.a.minimum_run_seconds (61 seconds) must not exceed "
                                    "client.starvation_bound_seconds (60 seconds)")));
  EXPECT_THAT(Failures(model + "model_turn_seconds = 0\n"),
              ElementsAre(HasSubstr("models.a.model_turn_seconds must be from 1 to 2592000")));
  // A pipeline (composition) has no cooperative cohort to switch.
  EXPECT_THAT(Failures("schema_version = 2\n[models.p]\ncomposition = \"" + std::string(64, 'c') +
                       "\"\nmax_switch_pauses = 1\n"),
              ElementsAre(HasSubstr("models.p.max_switch_pauses is a model artifact's key")));
}

// A model's cap on its requests' class (D-069's `max_request_class`, D-042):
// "interactive" (the default, a client's hint gives either class) or
// "background" (every request background).
TEST(NodeConfigTest, AModelMayCapItsRequestsClass) {
  const std::string model =
      "schema_version = 2\n[models.a]\nartifact = \"" + std::string(64, 'a') + "\"\n";
  EXPECT_FALSE(Parsed(model).models.front().background_only());
  EXPECT_FALSE(
      Parsed(model + "max_request_class = \"interactive\"\n").models.front().background_only());
  EXPECT_TRUE(
      Parsed(model + "max_request_class = \"background\"\n").models.front().background_only());
  EXPECT_THAT(Failures(model + "max_request_class = \"batch\"\n"),
              ElementsAre(HasSubstr(R"(models.a.max_request_class must be "interactive" or )"
                                    R"("background")")));
}

// Conversation state under memory pressure (D-055 as amended 2026-10-02):
// its retention and the spill budget, with their defaults and ranges.
TEST(NodeConfigTest, MemoryKeepsConversationsAsConfigured) {
  const NodeConfig defaults = Parsed("schema_version = 2\n");
  EXPECT_EQ(defaults.memory.retention_hours, 168U);
  EXPECT_EQ(defaults.memory.spill_budget_gib, 128U);
  EXPECT_TRUE(defaults.memory.keep_across_restart);
  const NodeConfig set = Parsed(
      "schema_version = 2\n[memory]\nretention_hours = 1\nspill_budget_gib = 0\n"
      "keep_across_restart = false\n");
  EXPECT_EQ(set.memory.retention_hours, 1U);
  EXPECT_EQ(set.memory.spill_budget_gib, 0U);
  EXPECT_FALSE(set.memory.keep_across_restart);
  EXPECT_THAT(Failures("schema_version = 2\n[memory]\nkeep_across_restart = 1\n"),
              ElementsAre(HasSubstr("memory.keep_across_restart must be a boolean")));
  const NodeConfig most = Parsed(
      "schema_version = 2\nmemory.retention_hours = 8760\nmemory.spill_budget_gib = "
      "1048576\n");
  EXPECT_EQ(most.memory.retention_hours, 8760U);
  EXPECT_EQ(most.memory.spill_budget_gib, 1048576U);
  EXPECT_THAT(Failures("schema_version = 2\n[memory]\nretention_hours = 0\n"),
              ElementsAre(HasSubstr("memory.retention_hours must be from 1 to 8760, not 0")));
  EXPECT_THAT(Failures("schema_version = 2\n[memory]\nretention_hours = 8761\n"),
              ElementsAre(HasSubstr("memory.retention_hours must be from 1 to 8760")));
  EXPECT_THAT(Failures("schema_version = 2\n[memory]\nspill_budget_gib = -1\n"),
              ElementsAre(HasSubstr("memory.spill_budget_gib must be from 0 to 1048576")));
  EXPECT_THAT(Failures("schema_version = 2\n[memory]\nspill_budget_gib = \"64\"\n"),
              ElementsAre(HasSubstr("memory.spill_budget_gib must be an integer")));
  EXPECT_THAT(Failures("schema_version = 2\n[memory]\nplans = 3\n"),
              ElementsAre(HasSubstr("unknown key memory.plans")));
}

TEST(NodeConfigTest, MemoryModeAndPressureDefaults) {
  const NodeConfig defaults = Parsed("schema_version = 2\n");
  EXPECT_EQ(defaults.memory.mode.value, llmp::config::MemoryMode::kDedicated);
  EXPECT_FALSE(defaults.memory.mode.set);
  EXPECT_EQ(ToString(defaults.memory.mode.value), "dedicated");
  EXPECT_EQ(defaults.memory.budget_gib.value, 0U);
  EXPECT_FALSE(defaults.memory.budget_gib.set);
  EXPECT_EQ(defaults.memory.idle_release_seconds.value, 300U);
  EXPECT_FALSE(defaults.memory.idle_release_seconds.set);
  EXPECT_EQ(defaults.memory.pressure_low_mib.value, 512U);
  EXPECT_FALSE(defaults.memory.pressure_low_mib.set);
  EXPECT_EQ(defaults.memory.pressure_headroom_mib.value, 1024U);
  EXPECT_FALSE(defaults.memory.pressure_headroom_mib.set);
  EXPECT_DOUBLE_EQ(defaults.memory.pressure_stall_percent.value, 5.0);
  EXPECT_FALSE(defaults.memory.pressure_stall_percent.set);
  EXPECT_EQ(defaults.memory.pressure_first_backoff_ms.value, 1000U);
  EXPECT_FALSE(defaults.memory.pressure_first_backoff_ms.set);
  EXPECT_EQ(defaults.memory.pressure_max_backoff_ms.value, 60000U);
  EXPECT_FALSE(defaults.memory.pressure_max_backoff_ms.set);
  EXPECT_EQ(defaults.memory.pressure_log_interval_seconds.value, 60U);
  EXPECT_FALSE(defaults.memory.pressure_log_interval_seconds.set);
  // Unset: the spill filesystem's 2% a day (memory/spill_budget.h).
  EXPECT_FALSE(defaults.memory.spill_write_gib_per_day.set);
  // M_state's default soft cap (retention-policy.md "Bounds and defaults").
  EXPECT_EQ(defaults.memory.retained_state_gib.value, 16U);
  EXPECT_FALSE(defaults.memory.retained_state_gib.set);
}

TEST(NodeConfigTest, MemoryModeAndPressureExplicitValidValues) {
  const NodeConfig config = Parsed(R"(schema_version = 2
[memory]
mode = "shared"
budget_gib = 64
idle_release_seconds = 600
pressure_low_mib = 1024
pressure_headroom_mib = 2048
pressure_stall_percent = 10.5
pressure_first_backoff_ms = 2000
pressure_max_backoff_ms = 120000
pressure_log_interval_seconds = 30
spill_write_gib_per_day = 0
retained_state_gib = 0
)");
  EXPECT_EQ(config.memory.mode.value, llmp::config::MemoryMode::kShared);
  EXPECT_TRUE(config.memory.mode.set);
  EXPECT_EQ(ToString(config.memory.mode.value), "shared");
  EXPECT_EQ(config.memory.budget_gib.value, 64U);
  EXPECT_TRUE(config.memory.budget_gib.set);
  EXPECT_EQ(config.memory.idle_release_seconds.value, 600U);
  EXPECT_TRUE(config.memory.idle_release_seconds.set);
  EXPECT_EQ(config.memory.pressure_low_mib.value, 1024U);
  EXPECT_TRUE(config.memory.pressure_low_mib.set);
  EXPECT_EQ(config.memory.pressure_headroom_mib.value, 2048U);
  EXPECT_TRUE(config.memory.pressure_headroom_mib.set);
  EXPECT_DOUBLE_EQ(config.memory.pressure_stall_percent.value, 10.5);
  EXPECT_TRUE(config.memory.pressure_stall_percent.set);
  EXPECT_EQ(config.memory.pressure_first_backoff_ms.value, 2000U);
  EXPECT_TRUE(config.memory.pressure_first_backoff_ms.set);
  EXPECT_EQ(config.memory.pressure_max_backoff_ms.value, 120000U);
  EXPECT_TRUE(config.memory.pressure_max_backoff_ms.set);
  EXPECT_EQ(config.memory.pressure_log_interval_seconds.value, 30U);
  EXPECT_TRUE(config.memory.pressure_log_interval_seconds.set);
  // 0 is a setting (spill writes disabled), not the default.
  EXPECT_EQ(config.memory.spill_write_gib_per_day.value, 0U);
  EXPECT_TRUE(config.memory.spill_write_gib_per_day.set);
  // 0: no retained entry holds resident state.
  EXPECT_EQ(config.memory.retained_state_gib.value, 0U);
  EXPECT_TRUE(config.memory.retained_state_gib.set);
}

TEST(NodeConfigTest, MemoryModeAndPressureRefusals) {
  // Unknown mode string
  EXPECT_THAT(Failures("schema_version = 2\n[memory]\nmode = \"invalid\"\n"),
              ElementsAre(HasSubstr(R"(memory.mode must be "dedicated" or "shared")")));
  // Mode wrong type
  EXPECT_THAT(Failures("schema_version = 2\n[memory]\nmode = 123\n"),
              ElementsAre(HasSubstr("memory.mode must be a string")));

  // budget_gib out of bounds (0..1048576)
  EXPECT_THAT(Failures("schema_version = 2\n[memory]\nbudget_gib = -1\n"),
              ElementsAre(HasSubstr("memory.budget_gib must be from 0 to 1048576")));
  EXPECT_THAT(Failures("schema_version = 2\n[memory]\nbudget_gib = 1048577\n"),
              ElementsAre(HasSubstr("memory.budget_gib must be from 0 to 1048576")));

  EXPECT_THAT(Failures("schema_version = 2\n[memory]\nspill_write_gib_per_day = -1\n"),
              ElementsAre(HasSubstr("memory.spill_write_gib_per_day must be from 0 to 1048576")));
  EXPECT_THAT(Failures("schema_version = 2\n[memory]\nretained_state_gib = 1048577\n"),
              ElementsAre(HasSubstr("memory.retained_state_gib must be from 0 to 1048576")));

  // idle_release_seconds: no cap of its own (D-102), only what the clock
  // represents (0..2^31 - 1).
  EXPECT_THAT(Failures("schema_version = 2\n[memory]\nidle_release_seconds = -1\n"),
              ElementsAre(HasSubstr("memory.idle_release_seconds must be from 0 to 2147483647")));
  EXPECT_THAT(Failures("schema_version = 2\n[memory]\nidle_release_seconds = 2147483648\n"),
              ElementsAre(HasSubstr("memory.idle_release_seconds must be from 0 to 2147483647")));
  EXPECT_EQ(Parsed("schema_version = 2\n[memory]\nidle_release_seconds = 604800\n")
                .memory.idle_release_seconds.value,
            604800U);

  // pressure_low_mib out of bounds (64..1048576)
  EXPECT_THAT(Failures("schema_version = 2\n[memory]\npressure_low_mib = 63\n"),
              ElementsAre(HasSubstr("memory.pressure_low_mib must be from 64 to 1048576")));
  EXPECT_THAT(Failures("schema_version = 2\n[memory]\npressure_low_mib = 1048577\n"),
              ElementsAre(HasSubstr("memory.pressure_low_mib must be from 64 to 1048576")));

  // pressure_headroom_mib out of bounds (64..1048576)
  EXPECT_THAT(Failures("schema_version = 2\n[memory]\npressure_headroom_mib = 63\n"),
              ElementsAre(HasSubstr("memory.pressure_headroom_mib must be from 64 to 1048576")));

  // pressure_stall_percent <= 0 or > 100
  EXPECT_THAT(Failures("schema_version = 2\n[memory]\npressure_stall_percent = 0.0\n"),
              ElementsAre(HasSubstr("memory.pressure_stall_percent must be in (0.0, 100.0]")));
  EXPECT_THAT(Failures("schema_version = 2\n[memory]\npressure_stall_percent = -1.0\n"),
              ElementsAre(HasSubstr("memory.pressure_stall_percent must be in (0.0, 100.0]")));
  EXPECT_THAT(Failures("schema_version = 2\n[memory]\npressure_stall_percent = 100.1\n"),
              ElementsAre(HasSubstr("memory.pressure_stall_percent must be in (0.0, 100.0]")));

  // pressure_first_backoff_ms out of bounds (100..2^31 - 1)
  EXPECT_THAT(
      Failures("schema_version = 2\n[memory]\npressure_first_backoff_ms = 99\n"),
      ElementsAre(HasSubstr("memory.pressure_first_backoff_ms must be from 100 to 2147483647")));

  // pressure_max_backoff_ms out of bounds (100..2^31 - 1); a day is fine.
  EXPECT_THAT(
      Failures("schema_version = 2\n[memory]\npressure_max_backoff_ms = 2147483648\n"),
      ElementsAre(HasSubstr("memory.pressure_max_backoff_ms must be from 100 to 2147483647")));
  EXPECT_EQ(Parsed("schema_version = 2\n[memory]\npressure_max_backoff_ms = 86400000\n")
                .memory.pressure_max_backoff_ms.value,
            86400000U);

  // pressure_max_backoff_ms < pressure_first_backoff_ms
  EXPECT_THAT(Failures(R"(schema_version = 2
[memory]
pressure_first_backoff_ms = 5000
pressure_max_backoff_ms = 1000
)"),
              ElementsAre(HasSubstr("memory.pressure_max_backoff_ms (1000) must be at least "
                                    "memory.pressure_first_backoff_ms (5000)")));

  // pressure_log_interval_seconds out of bounds (1..2^31 - 1)
  EXPECT_THAT(
      Failures("schema_version = 2\n[memory]\npressure_log_interval_seconds = 0\n"),
      ElementsAre(HasSubstr("memory.pressure_log_interval_seconds must be from 1 to 2147483647")));
}

TEST(NodeConfigTest, ReadsTheMemberExample) {
  const NodeConfig config = Parsed(kMember);
  ASSERT_TRUE(config.membership.has_value());
  const llmp::config::Membership member = config.membership.value_or(llmp::config::Membership{});
  EXPECT_EQ(member.cluster_file, "/etc/llmp/cluster.toml");
  EXPECT_EQ(member.node_id, "af564a6b-8b4e-4528-8140-e50b92b40002");
  EXPECT_EQ(member.credentials.private_key_file, "/etc/llmp/credentials/node-key.pem");
  EXPECT_EQ(member.control.port, 7443);
  EXPECT_THAT(member.control.interfaces, IsEmpty());
}

TEST(NodeConfigTest, ReadsSelectorsAndPeerScopes) {
  const NodeConfig config = Parsed(std::string(kMember).replace(
      std::string(kMember).find("interfaces = \"auto\""), 19,
      "interfaces = [\"ifname:enp1s0f0np0\", \"port:0c42a1b2/p0\"]\n"
      "[control.peer_scopes]\n"
      "af564a6b-8b4e-4528-8140-e50b92b40003 = \"ifname:enp1s0f1np1\""));
  ASSERT_TRUE(config.membership.has_value());
  const llmp::config::Membership member = config.membership.value_or(llmp::config::Membership{});
  EXPECT_THAT(member.control.interfaces, ElementsAre("ifname:enp1s0f0np0", "port:0c42a1b2/p0"));
  EXPECT_EQ(member.control.peer_scopes.at("af564a6b-8b4e-4528-8140-e50b92b40003"),
            "ifname:enp1s0f1np1");
}

TEST(NodeConfigTest, ResolvesStorageRoles) {
  const NodeConfig config = Parsed(R"(schema_version = 2
[storage]
data_dir = "/srv/llmp"
installed = "/nvme/models"
long_term = "/mnt/nas/llmp"
checkpoints = "/mnt/nas/llmp/checkpoints"
)");
  EXPECT_EQ(config.storage.installed, "/nvme/models");
  EXPECT_EQ(config.storage.spill, "/srv/llmp/spill");
  EXPECT_EQ(config.storage.checkpoints, "/mnt/nas/llmp/checkpoints");
  EXPECT_EQ(config.storage.archive, fs::path("/mnt/nas/llmp/archive"));
}

TEST(NodeConfigTest, SyntaxErrorsNameTheFileAndPosition) {
  EXPECT_THAT(Failures("schema_version = 2\nstorage = [\n"), ElementsAre(HasSubstr("a.toml:2:")));
  EXPECT_THAT(Failures("schema_version = 2\na = 1\na = 2\n"), ElementsAre(HasSubstr("a.toml:3:")));
  EXPECT_THAT(Failures("schema_version = 2\nk = \"\xff\"\n"), ElementsAre(HasSubstr("UTF-8")));
}

// What the toml++ pin was chosen for, and cluster-design.md's integer rules.
TEST(NodeConfigTest, TheParserIsStrict) {
  const std::string base = "schema_version = 2\n";
  for (const std::string& bad : {
           base + "[control]\nport = 07443\n",                 // leading zero
           base + "[control]\nport = 99999999999999999999\n",  // beyond 64 bits
           base + "[storage]\n[storage]\n",                    // a table defined twice
           base + "[storage]\nspill = \"a\x01b\"\n",           // a raw control character
           base + "a = " + std::string(5000, '[') + std::string(5000, ']') + "\n",  // nesting
           base + "a" +
               [] {
                 std::string keys;
                 for (int i = 0; i < 2000; ++i) {
                   keys += ".a";  // dotted keys past toml++'s depth limit
                 }
                 return keys;
               }() +
               " = 1\n",
           base + "[[[a]]]\n",
       }) {
    EXPECT_FALSE(ParseNodeConfig(std::vector<SourceText>{{"a.toml", bad}}, kAnchor).has_value())
        << bad.substr(0, 60);
  }
}

// A deep table the schema does not know is one problem, not one per level,
// and the report is bounded. (The levels stay under toml++'s own nesting
// limit of 128, TOML_MAX_NESTED_VALUES; past it the parser refuses the file.)
TEST(NodeConfigTest, UnknownDepthCostsOneProblem) {
  std::string deep = "schema_version = 2\n";
  for (int line = 0; line < 200; ++line) {
    deep += std::format("[b{}", line);
    for (int level = 0; level < 100; ++level) {
      deep += ".a";
    }
    deep += "]\n";
  }
  const std::vector<std::string> failures = Failures(deep);
  ASSERT_THAT(failures, SizeIs(llmp::config::kDiagnosticLimit + 1));
  EXPECT_THAT(failures.front(), HasSubstr("a.toml:2:1: unknown table b0"));
  EXPECT_EQ(failures.back(), "and 100 more problems");
}

// A dotted key deeper than toml++'s nesting limit is one parse error, never
// a stack overflow.
TEST(NodeConfigTest, KeysPastTheParsersNestingLimitAreOneParseError) {
  std::string deep = "schema_version = 2\n[b0";
  for (int level = 0; level < 1000; ++level) {
    deep += ".a";
  }
  deep += "]\n";
  EXPECT_THAT(Failures(deep), ElementsAre(HasSubstr("nested value depth")));
}

// toml++ now parses TOML 1.1.0 (D-073 as amended): an inline table may span
// lines and take a trailing comma.
TEST(NodeConfigTest, TomlOnePointOneInlineTablesAreAccepted) {
  const NodeConfig config =
      Parsed("schema_version = 2\nstorage = {\n  spill = \"s\",\n  data_dir = \"/d\",\n}\n");
  EXPECT_EQ(config.storage.spill, "/d/s");
}

TEST(NodeConfigTest, InlineTablesAreCheckedLikeHeaders) {
  const NodeConfig config =
      Parsed("schema_version = 2\nstorage = { spill = \"s\", data_dir = \"/d\" }\n");
  EXPECT_EQ(config.storage.spill, "/d/s");
  EXPECT_THAT(Failures("schema_version = 2\nstorage = { spil = \"s\" }\n"),
              ElementsAre(HasSubstr("unknown key storage.spil")));
  EXPECT_THAT(Failures("schema_version = 2\ncontrol = {}\n"),
              Contains(HasSubstr("node_id is required")));
}

TEST(NodeConfigTest, AnEmptyMemberTableMakesAMember) {
  EXPECT_THAT(Failures("schema_version = 2\n[control]\n"),
              Contains(HasSubstr("cluster_file is required")));
  EXPECT_THAT(Failures("schema_version = 2\n[credentials]\n"),
              Contains(HasSubstr("control.port is required")));
}

TEST(NodeConfigTest, DiagnosticsCannotForgeLines) {
  std::string text(kMember);
  text.replace(text.find(R"("auto")"), 6, R"("x\nllmp-runtime: ready\u202e")");
  const std::vector<std::string> failures = Failures(text);
  ASSERT_THAT(failures, SizeIs(1));
  EXPECT_THAT(failures[0], HasSubstr("x\\x0allmp-runtime: ready\\u202e"));
  EXPECT_THAT(
      Failures("schema_version = 2\n[storage]\nspill = \"a\\u202eb\"\n"),
      ElementsAre(HasSubstr("must not contain control or invisible formatting characters")));
}

TEST(NodeConfigTest, EveryFileNeedsTheSupportedVersion) {
  EXPECT_THAT(Failures("[storage]\n"), Contains(HasSubstr("schema_version is missing")));
  EXPECT_THAT(Failures("schema_version = 1\n"),
              ElementsAre(HasSubstr("schema_version 1 is not supported")));
  EXPECT_THAT(Failures("schema_version = \"2\"\n"), ElementsAre(HasSubstr("must be an integer")));
  EXPECT_THAT(
      Failures({{"a.toml", "schema_version = 2\n"}, {"b.toml", "[storage]\nspill = \"s\"\n"}}),
      ElementsAre("b.toml: schema_version is missing; every file of the configuration starts with "
                  "schema_version = 2"));
}

TEST(NodeConfigTest, ReportsEveryProblemNotJustTheFirst) {
  const std::vector<std::string> failures = Failures({
      {"a.toml", "schema_version = 2\nnode_idd = 1\n[storage]\nspill = 5\n"},
      {"b.toml", "schema_version = 2\n[limits]\nprofile = \"big\"\n"},
      {"c.toml", "schema_version = 2\n[[broken\n"},
  });
  EXPECT_THAT(failures, SizeIs(4));
  EXPECT_THAT(failures, Contains(HasSubstr("a.toml:2:12: unknown key node_idd")));
  EXPECT_THAT(
      failures,
      Contains(HasSubstr("a.toml:4:9: storage.spill must be a string path, not an integer")));
  EXPECT_THAT(failures, Contains(HasSubstr("b.toml:3:11: limits.profile must be \"initial-v2\"")));
  EXPECT_THAT(failures, Contains(HasSubstr("c.toml:2:")));
}

TEST(NodeConfigTest, UnknownKeysAndTablesAreFatal) {
  EXPECT_THAT(Failures("schema_version = 2\n[storage]\nspil = \"x\"\n"),
              ElementsAre(HasSubstr("unknown key storage.spil")));
  // [client] has bind, port and the limits (D-097, D-102); the front door's
  // other keys arrive in M5.
  EXPECT_THAT(Failures("schema_version = 2\n[client]\ncredential = \"x\"\n"),
              ElementsAre(HasSubstr("unknown key client.credential")));
  EXPECT_THAT(Failures("schema_version = 2\nstorage = \"x\"\n"),
              ElementsAre(HasSubstr("storage must be a table")));
  EXPECT_THAT(Failures("schema_version = 2\n[storage.spill]\n"),
              ElementsAre(HasSubstr("storage.spill must be a path, not a table")));
  EXPECT_THAT(Failures("schema_version = 2\n\"a.b\" = 1\n"),
              ElementsAre(HasSubstr("unknown key \"a.b\"")));
}

TEST(NodeConfigTest, EachKeyHasOneOwningFile) {
  EXPECT_THAT(Failures({{"a.toml", "schema_version = 2\n[storage]\nspill = \"s\"\n"},
                        {"b.toml", "schema_version = 2\nstorage.spill = \"t\"\n"}}),
              ElementsAre(HasSubstr("b.toml:2:17: storage.spill is also set in a.toml")));
  // An inline table is one value, owned whole.
  EXPECT_THAT(
      Failures({{"a.toml", "schema_version = 2\nstorage = { spill = \"s\" }\n"},
                {"b.toml", "schema_version = 2\n[storage]\ninstalled = \"m\"\n"}}),
      AllOf(Contains(HasSubstr("storage.installed is also set in a.toml (as storage)")),
            Contains(HasSubstr("b.toml:2:1: storage is a table here, but a.toml sets storage"))));
  // Tables merge across files.
  const NodeConfig config =
      Parsed({{"a.toml", "schema_version = 2\n[storage]\nspill = \"s\"\n"},
              {"b.toml", "schema_version = 2\n[storage]\ninstalled = \"m\"\n"}});
  EXPECT_EQ(config.storage.spill, "/var/lib/llmp/s");
  EXPECT_EQ(config.storage.installed, "/var/lib/llmp/m");
}

TEST(NodeConfigTest, MembersNeedEveryMemberKey) {
  const std::vector<std::string> failures =
      Failures("schema_version = 2\n[control]\nport = 7443\n");
  EXPECT_THAT(failures, SizeIs(5));
  EXPECT_THAT(failures, Contains(HasSubstr("cluster_file is required")));
  EXPECT_THAT(failures, Contains(HasSubstr("credentials.private_key_file is required")));
}

TEST(NodeConfigTest, ChecksMemberValues) {
  const auto with = [](std::string_view from, std::string_view to) {
    std::string text(kMember);
    text.replace(text.find(from), from.size(), to);
    return Failures(text);
  };
  EXPECT_THAT(with("af564a6b-8b4e-4528-8140-e50b92b40002", "AF564A6B-8B4E-4528-8140-E50B92B40002"),
              ElementsAre(HasSubstr("node_id must be a canonical lowercase UUID")));
  EXPECT_THAT(with("port = 7443", "port = 0"),
              ElementsAre(HasSubstr("control.port must be from 1 to 65535, not 0")));
  EXPECT_THAT(with("port = 7443", "port = 65536"), ElementsAre(HasSubstr("not 65536")));
  EXPECT_THAT(with("port = 7443", "port = 7443.0"),
              ElementsAre(HasSubstr("must be an integer, not a float")));
  EXPECT_THAT(with("\"auto\"", "\"all\""), ElementsAre(HasSubstr("must be \"auto\" or an array")));
  EXPECT_THAT(with("\"auto\"", "[]"), ElementsAre(HasSubstr("must not be an empty array")));
  EXPECT_THAT(with("\"auto\"", "[\"eth0\"]"), ElementsAre(HasSubstr("must be \"ifname:<name>\"")));
  EXPECT_THAT(with("\"auto\"", "[\"ifname:a/b\"]"), ElementsAre(HasSubstr("invalid interface")));
  EXPECT_THAT(with("\"auto\"", "[\"ifname:0123456789abcdef\"]"),
              ElementsAre(HasSubstr("invalid interface")));
  EXPECT_THAT(with("\"auto\"", "[\"port:XY/p0\"]"), ElementsAre(HasSubstr("invalid port")));
  EXPECT_THAT(with("\"auto\"", "[\"ifname:a\", \"ifname:a\"]"),
              ElementsAre(HasSubstr("lists \"ifname:a\" twice")));
  EXPECT_THAT(with("\"/etc/llmp/cluster.toml\"", "\"cluster.toml\""),
              ElementsAre(HasSubstr("cluster_file must be an absolute path")));
  EXPECT_THAT(with("interfaces = \"auto\"", "peer_scopes = { nope = \"ifname:a\" }"),
              ElementsAre(HasSubstr("the key must be a member's canonical lowercase UUID")));
}

TEST(NodeConfigTest, PathsAreInNormalForm) {
  for (const std::string_view bad :
       {R"("")", R"("a//b")", R"("a/./b")", R"("../b")", R"("a/")", R"("a\u0001b")"}) {
    EXPECT_THAT(
        Failures(std::string("schema_version = 2\n[storage]\nspill = ") + std::string(bad) + "\n"),
        ElementsAre(HasSubstr("storage.spill")))
        << bad;
  }
  EXPECT_THAT(Failures("schema_version = 2\n[storage]\ndata_dir = \"var/lib\"\n"),
              ElementsAre(HasSubstr("storage.data_dir must be an absolute path")));
}

TEST(NodeConfigTest, RolesNeverOverlap) {
  EXPECT_THAT(Failures("schema_version = 2\n[storage]\nspill = \"models\"\n"),
              ElementsAre(HasSubstr("storage.installed and storage.spill are the same directory")));
  EXPECT_THAT(Failures("schema_version = 2\n[storage]\nspill = \"models/spill\"\n"),
              ElementsAre(HasSubstr(
                  "storage.spill (/var/lib/llmp/models/spill) lies inside storage.installed")));
  EXPECT_THAT(Failures("schema_version = 2\n[storage]\ninstalled = \"/var/lib\"\n"),
              Contains(HasSubstr("lies inside storage.installed")));
  // long_term never touches a runtime role, but may hold the job-only ones.
  EXPECT_THAT(Failures("schema_version = 2\n[storage]\nlong_term = \"/var/lib/llmp/state/lt\"\n"),
              Contains(HasSubstr(
                  "storage.long_term (/var/lib/llmp/state/lt) must not equal, contain or lie "
                  "inside storage.state")));
  EXPECT_THAT(Failures("schema_version = 2\n[storage]\nlong_term = \"/var/lib\"\n"),
              Contains(HasSubstr("must not equal, contain or lie inside storage.installed")));
  EXPECT_THAT(Failures("schema_version = 2\n[storage]\narchive = \"a\"\n"),
              ElementsAre(HasSubstr("storage.archive requires storage.long_term")));
  EXPECT_THAT(
      Failures("schema_version = 2\n[storage]\nlong_term = \"/nas\"\narchive = \"/elsewhere\"\n"),
      ElementsAre(HasSubstr("must lie inside storage.long_term")));
  EXPECT_THAT(Failures("schema_version = 2\n[storage]\nlong_term = \"/nas\"\narchive = \"/nas\"\n"),
              ElementsAre(HasSubstr("must lie inside storage.long_term")));
  EXPECT_THAT(
      Failures("schema_version = 2\n[storage]\nlong_term = \"/nas\"\ncheckpoints = \"/nas\"\n"),
      ElementsAre(HasSubstr("storage.archive (/nas/archive) lies inside storage.checkpoints")));
}

TEST(NodeConfigTest, RolesStayClearOfTheAnchor) {
  EXPECT_THAT(Failures("schema_version = 2\n[storage]\nstate = \"enrollment\"\n"),
              ElementsAre(HasSubstr(
                  "storage.state (/var/lib/llmp/enrollment) must not equal, contain or lie "
                  "inside the enrollment anchor")));
  EXPECT_THAT(Failures("schema_version = 2\n[storage]\nstate = \"/var/lib/llmp\"\n"),
              Contains(HasSubstr("storage.state (/var/lib/llmp) must not equal, contain")));
  EXPECT_THAT(Failures("schema_version = 2\n[storage]\nstate = \"enrollment/x\"\n"),
              ElementsAre(HasSubstr("the enrollment anchor")));
}

TEST(NodeConfigTest, MemberFilesStayOutOfTheLongTermStore) {
  std::string text(kMember);
  text += "[storage]\nlong_term = \"/etc/llmp/credentials\"\n";
  EXPECT_THAT(Failures(text),
              AllOf(SizeIs(3), Contains(HasSubstr("credentials.ca_file must not lie inside "
                                                  "storage.long_term"))));
}

TEST(NodeConfigTest, TheDocumentHasASizeLimit) {
  std::string big = "schema_version = 2\n# ";
  big.append(std::size_t{1} << 20, 'x');
  EXPECT_THAT(Failures(big), ElementsAre(HasSubstr("more than the 1048576-byte limit")));
}

// D-096's models: a table each, sorted by name, with their defaults.
constexpr std::string_view kDsv4 =
    "8a355bfb27c90e1150fbd7fa62ea6e63f6bf34fcca33934e52d22773f1508234";
constexpr std::string_view kDspark =
    "dd2d3f9c66f070fb231d27d5a11f38ff22c78dc8f089cecedbb67721e9b4bec5";
constexpr std::string_view kImage =
    "eca21baad38229e471a44cb2479d392ffcf745fb812e8a41668f336139fa1acd";

TEST(NodeConfigTest, ReadsModels) {
  const NodeConfig config = Parsed(std::format(R"(schema_version = 2
[models."qwen3.8"]
artifact = "{0}"
speculation = false
context = 4096
tokenizer = "/opt/qwen/tokenizer.json"
chat_template = "/opt/qwen/chat_template.jinja"

[models.deepseek]
artifact = "{1}"
drafter = "{2}"

[models]
image = {{ composition = "{3}" }}
)",
                                               std::string(64, 'a'), kDsv4, kDspark, kImage));
  ASSERT_THAT(config.models, SizeIs(3));
  const auto& deepseek = config.models[0];
  EXPECT_EQ(deepseek.name, "deepseek");
  EXPECT_EQ(deepseek.artifact, std::string(kDsv4));
  EXPECT_EQ(deepseek.drafter, std::string(kDspark));
  // Settings not set are not overrides: registration resolves them (D-103).
  EXPECT_TRUE(deepseek.overrides.empty());
  EXPECT_FALSE(deepseek.Bool("speculation").has_value());
  EXPECT_FALSE(deepseek.Integer("context").has_value());
  EXPECT_FALSE(deepseek.composition.has_value());
  const auto& image = config.models[1];
  EXPECT_EQ(image.name, "image");
  EXPECT_EQ(image.composition, std::string(kImage));
  EXPECT_FALSE(image.artifact.has_value());
  const auto& qwen = config.models[2];
  EXPECT_EQ(qwen.name, "qwen3.8");
  EXPECT_EQ(qwen.Bool("speculation"), false);
  EXPECT_EQ(qwen.Integer("context"), 4096);
  EXPECT_THAT(qwen.overrides, SizeIs(2));
  EXPECT_EQ(qwen.tokenizer, fs::path("/opt/qwen/tokenizer.json"));
  EXPECT_EQ(qwen.chat_template, fs::path("/opt/qwen/chat_template.jinja"));
}

TEST(NodeConfigTest, ChecksModels) {
  const std::string id(64, 'b');
  const auto failures = Failures(std::format(
      R"(schema_version = 2
[models.Upper]
artifact = "{0}"
[models.none]
context = 4096
[models.both]
artifact = "{1}"
composition = "{2}"
[models.pipeline]
composition = "{3}"
drafter = "{4}"
[models.short]
artifact = "abc"
[models.small]
artifact = "{5}"
context = 16
[models.self]
artifact = "{6}"
drafter = "{6}"
[models.again]
artifact = "{1}"
[models.odd]
artifact = "{7}"
tokenizer = "relative/tokenizer.json"
colour = "blue"
[models.deep.er]
artifact = "{0}"
)",
      id, std::string(64, 'c'), std::string(64, 'd'), std::string(64, 'e'), std::string(64, 'f'),
      std::string(64, '1'), std::string(64, '2'), std::string(64, '3')));
  EXPECT_THAT(failures, Contains(HasSubstr("models.Upper: a model's name is 1-64 characters")));
  EXPECT_THAT(failures, Contains(HasSubstr("models.none: a model names exactly one of")));
  EXPECT_THAT(failures, Contains(HasSubstr("models.both: a model names exactly one of")));
  EXPECT_THAT(failures, Contains(HasSubstr("models.pipeline.drafter is a model artifact's key, "
                                           "not a composition's")));
  EXPECT_THAT(failures, Contains(HasSubstr("models.short.artifact must be an ID string")));
  EXPECT_THAT(failures, Contains(HasSubstr("models.small.context must be from 512 to 4294967295")));
  EXPECT_THAT(failures, Contains(HasSubstr("models.self: an artifact cannot be its own drafter")));
  EXPECT_THAT(failures, Contains(HasSubstr("an installed artifact serves one model")));
  EXPECT_THAT(failures, Contains(HasSubstr("models.odd.tokenizer must be an absolute path")));
  EXPECT_THAT(failures, Contains(HasSubstr("unknown key models.odd.colour")));
  EXPECT_THAT(failures, Contains(HasSubstr("unknown table models.deep.er")));
}

// A speculative model's wave form: auto by default, or forced for exactness
// controls; only an artifact's key.
TEST(NodeConfigTest, ReadsAndChecksWaveForm) {
  const NodeConfig config = Parsed(std::format(R"(schema_version = 2
[models.chosen]
artifact = "{0}"
[models.auto]
artifact = "{1}"
wave_form = "auto"
[models.drafted]
artifact = "{2}"
wave_form = "speculative"
[models.plain]
artifact = "{3}"
wave_form = "plain"
)",
                                               std::string(64, 'a'), std::string(64, 'b'),
                                               std::string(64, 'c'), std::string(64, 'd')));
  ASSERT_THAT(config.models, SizeIs(4));
  EXPECT_EQ(config.models[0].name, "auto");
  EXPECT_EQ(config.models[0].Text("wave_form"), "auto");
  EXPECT_EQ(config.models[1].name, "chosen");
  EXPECT_FALSE(config.models[1].Text("wave_form").has_value());
  EXPECT_EQ(config.models[2].name, "drafted");
  EXPECT_EQ(config.models[2].Text("wave_form"), "speculative");
  EXPECT_EQ(config.models[3].name, "plain");
  EXPECT_EQ(config.models[3].Text("wave_form"), "plain");

  const auto failures = Failures(std::format(
      R"(schema_version = 2
[models.word]
artifact = "{0}"
wave_form = "fast"
[models.flag]
artifact = "{1}"
wave_form = true
[models.pipeline]
composition = "{2}"
wave_form = "plain"
)",
      std::string(64, 'a'), std::string(64, 'b'), std::string(64, 'c')));
  EXPECT_THAT(
      failures,
      Contains(HasSubstr(R"(models.word.wave_form must be "auto", "speculative" or "plain")")));
  EXPECT_THAT(
      failures,
      Contains(HasSubstr(R"(models.flag.wave_form must be "auto", "speculative" or "plain")")));
  EXPECT_THAT(failures, Contains(HasSubstr("models.pipeline.wave_form is a model artifact's key, "
                                           "not a composition's")));
}

// No generic context ceiling (D-102): the configuration takes any 32-bit
// count from the least; registration checks the checkpoint's own
// (model_settings.h).
TEST(NodeConfigTest, ContextHasNoGenericCeiling) {
  for (const auto context : {512U, 262144U, 262145U, 1048576U, 1048577U, 4294967295U}) {
    const NodeConfig config =
        Parsed(std::format("schema_version = 2\n[models.m]\nartifact = \"{}\"\ncontext = {}\n",
                           std::string(64, 'a'), context));
    ASSERT_THAT(config.models, SizeIs(1));
    EXPECT_EQ(config.models.front().Integer("context"), context);
  }
  EXPECT_THAT(
      Failures(
          std::format("schema_version = 2\n[models.m]\nartifact = \"{}\"\ncontext = 4294967296\n",
                      std::string(64, 'a'))),
      ElementsAre(HasSubstr("context must be from 512 to 4294967295 tokens, not 4294967296")));
}

// The model library may exceed memory (D-102): no count of models.
TEST(NodeConfigTest, NamesAnyNumberOfModels) {
  std::string text = "schema_version = 2\n";
  for (int i = 0; i < 40; ++i) {
    text += std::format("[models.m{}]\nartifact = \"{:064x}\"\n", i, i + 1);
  }
  EXPECT_THAT(Parsed(text).models, SizeIs(40));
}

// A model's context from its minimum, its prefill chunk (configured, or
// absent for the runtime's default) and its throughput floors
// (docs/runtime-serving.md).
TEST(NodeConfigTest, ReadsContextAndPrefillChunk) {
  const NodeConfig config = Parsed(std::format(R"(schema_version = 2
[models.a]
artifact = "{0}"
context = 512
prefill_chunk = 4096
prefill_floor_tok_s = 250
decode_floor_tok_s = 1
min_draft_confidence = 0.25
[models.b]
artifact = "{1}"
)",
                                               std::string(64, 'a'), std::string(64, 'b')));
  EXPECT_EQ(config.models[0].Real("min_draft_confidence"), 0.25);
  ASSERT_THAT(config.models, SizeIs(2));
  EXPECT_EQ(config.models[0].Integer("context"), llmp::config::kMinContext);
  EXPECT_EQ(config.models[0].Integer("prefill_chunk"), 4096);
  EXPECT_FALSE(config.models[1].Integer("prefill_chunk").has_value());
  EXPECT_EQ(config.models[0].Integer("prefill_floor_tok_s"), 250);
  EXPECT_EQ(config.models[0].Integer("decode_floor_tok_s"), 1);
  EXPECT_FALSE(config.models[1].Integer("prefill_floor_tok_s").has_value());
  EXPECT_FALSE(config.models[1].Integer("decode_floor_tok_s").has_value());

  const auto failures = Failures(std::format(
      R"(schema_version = 2
[models.below]
artifact = "{0}"
context = 511
[models.none]
artifact = "{1}"
prefill_chunk = 0
[models.over]
artifact = "{2}"
prefill_chunk = 262145
[models.text]
artifact = "{3}"
prefill_chunk = "4096"
[models.pipeline]
composition = "{4}"
prefill_chunk = 512
[models.slow]
artifact = "{5}"
prefill_floor_tok_s = 0
decode_floor_tok_s = 100001
[models.fast]
artifact = "{6}"
prefill_floor_tok_s = 1000001
decode_floor_tok_s = 2.5
[models.picture]
composition = "{7}"
decode_floor_tok_s = 5
)",
      std::string(64, 'a'), std::string(64, 'b'), std::string(64, 'c'), std::string(64, 'd'),
      std::string(64, 'e'), std::string(64, 'f'), std::string(64, '0'), std::string(64, '1')));
  EXPECT_THAT(failures, Contains(HasSubstr("models.below.context must be from 512 to 4294967295")));
  EXPECT_THAT(failures, Contains(HasSubstr("models.none.prefill_chunk must be from 1 to 262144")));
  EXPECT_THAT(failures, Contains(HasSubstr("models.over.prefill_chunk must be from 1 to 262144")));
  EXPECT_THAT(failures, Contains(HasSubstr("models.text.prefill_chunk must be an integer")));
  EXPECT_THAT(failures, Contains(HasSubstr("models.pipeline.prefill_chunk is a model artifact's "
                                           "key, not a composition's")));
  EXPECT_THAT(failures, Contains(HasSubstr("models.slow.prefill_floor_tok_s must be from 1 to "
                                           "1000000 tokens a second, not 0")));
  EXPECT_THAT(failures, Contains(HasSubstr("models.slow.decode_floor_tok_s must be from 1 to "
                                           "100000 tokens a second")));
  EXPECT_THAT(failures, Contains(HasSubstr("models.fast.prefill_floor_tok_s must be from 1 to")));
  EXPECT_THAT(failures, Contains(HasSubstr("models.fast.decode_floor_tok_s must be an integer")));
  EXPECT_THAT(failures, Contains(HasSubstr("models.picture.decode_floor_tok_s is a model "
                                           "artifact's key")));
}

// A model's request slots (docs/runtime-serving.md#request-slots): absent,
// the model's own default; configured, 1 to 16, and only on an artifact.
TEST(NodeConfigTest, IndexerPrecisionIsExplicit) {
  const auto config = [](std::string_view v) {
    return std::format(
        "schema_version = 2\n[models.test]\nartifact = \"{}\"\nindexer_precision = \"{}\"\n",
        std::string(64, 'a'), v);
  };
  for (auto v : {"f16", "fp4"}) {
    const auto parsed = Parsed(config(v));
    ASSERT_EQ(parsed.models.size(), 1U);
    EXPECT_EQ(parsed.models.front().Text("indexer_precision"), v);
  }
  EXPECT_FALSE(Failures(config("fp8")).empty());
}

TEST(NodeConfigTest, ReadsExplicitCacheEncodingWithoutChoosingLossyByDefault) {
  const auto config =
      Parsed(std::format(R"(schema_version = 2
[models.exact]
artifact = "{0}"
[models.small]
artifact = "{1}"
kv_cache_encoding = "q8_0"
[models.smaller]
artifact = "{2}"
kv_cache_encoding = "q4_0"
[models.q41]
artifact = "{3}"
kv_cache_encoding = "q4_1"
[models.nvfp4]
artifact = "{4}"
kv_cache_encoding = "nvfp4"
)",
                         std::string(64, 'a'), std::string(64, 'b'), std::string(64, 'c'),
                         std::string(64, 'd'), std::string(64, 'e')));
  ASSERT_EQ(config.models.size(), 5U);
  const auto kv_of = [&](std::string_view name) {
    const auto it = std::ranges::find(config.models, name, &llmp::config::ModelEntry::name);
    EXPECT_NE(it, config.models.end()) << name;
    return it == config.models.end() ? std::optional<std::string>{} : it->Text("kv_cache_encoding");
  };
  EXPECT_FALSE(kv_of("exact"));
  EXPECT_EQ(kv_of("small"), "q8_0");
  EXPECT_EQ(kv_of("smaller"), "q4_0");
  EXPECT_EQ(kv_of("q41"), "q4_1");
  EXPECT_EQ(kv_of("nvfp4"), "nvfp4");
  for (const auto value : {"q5_0", "Q4_0", "auto", "bf16"}) {
    EXPECT_FALSE(Failures(std::format(R"(schema_version = 2
[models.bad]
artifact = "{}"
kv_cache_encoding = "{}"
)",
                                      std::string(64, 'a'), value))
                     .empty());
  }
}

// FP8P: the declared FP8 activations of block-FP8 weights default on (unset);
// the alias may spell "fp8" or choose "bf16" (W8A16); nothing else parses.
TEST(NodeConfigTest, ReadsFp8ActivationEncoding) {
  const auto config =
      Parsed(std::format(R"(schema_version = 2
[models.unset]
artifact = "{0}"
[models.off]
artifact = "{1}"
fp8_activation_encoding = "bf16"
[models.on]
artifact = "{2}"
fp8_activation_encoding = "fp8"
)",
                         std::string(64, 'a'), std::string(64, 'b'), std::string(64, 'c')));
  ASSERT_EQ(config.models.size(), 3U);
  for (const auto& model : config.models) {  // in name order
    if (model.name == "unset") EXPECT_FALSE(model.Text("fp8_activation_encoding"));
    if (model.name == "off") EXPECT_EQ(model.Text("fp8_activation_encoding"), "bf16");
    if (model.name == "on") EXPECT_EQ(model.Text("fp8_activation_encoding"), "fp8");
  }
  for (const auto value : {"q8_1", "fp4", "FP8", "f16", ""}) {
    EXPECT_FALSE(Failures(std::format(R"(schema_version = 2
[models.bad]
artifact = "{}"
fp8_activation_encoding = "{}"
)",
                                      std::string(64, 'a'), value))
                     .empty())
        << value;
  }
}

TEST(NodeConfigTest, ReadsMaxSlots) {
  const NodeConfig config =
      Parsed(std::format(R"(schema_version = 2
[models.a]
artifact = "{0}"
max_slots = 1
[models.b]
artifact = "{1}"
max_slots = 16
[models.c]
artifact = "{2}"
)",
                         std::string(64, 'a'), std::string(64, 'b'), std::string(64, 'c')));
  ASSERT_THAT(config.models, SizeIs(3));
  EXPECT_EQ(config.models[0].Integer("max_slots"), 1);
  EXPECT_EQ(config.models[1].Integer("max_slots"), llmp::config::kMaxModelSlots);
  EXPECT_FALSE(config.models[2].Integer("max_slots").has_value());

  const auto failures = Failures(std::format(
      R"(schema_version = 2
[models.none]
artifact = "{0}"
max_slots = 0
[models.over]
artifact = "{1}"
max_slots = 17
[models.text]
artifact = "{2}"
max_slots = "4"
[models.pipeline]
composition = "{3}"
max_slots = 2
)",
      std::string(64, 'a'), std::string(64, 'b'), std::string(64, 'c'), std::string(64, 'd')));
  EXPECT_THAT(
      failures,
      Contains(HasSubstr("models.none.max_slots must be from 1 to 16 request slots, not 0")));
  EXPECT_THAT(failures, Contains(HasSubstr("models.over.max_slots must be from 1 to 16")));
  EXPECT_THAT(failures, Contains(HasSubstr("models.text.max_slots must be an integer")));
  EXPECT_THAT(failures, Contains(HasSubstr("models.pipeline.max_slots is a model artifact's key")));
}

// D-103's table-driven schema: a valid value of every key (its least, or
// its first choice) is kept for a model of its kind and refused on the
// other kind; past its range each is refused, naming the key.
std::string ValidValue(const llmp::config::ModelKeySpec& spec) {
  using llmp::config::ModelKeyType;
  switch (spec.type) {
    case ModelKeyType::kId:
      return std::format("\"{}\"", std::string(64, '9'));
    case ModelKeyType::kPath:
      return "\"/opt/model/file\"";
    case ModelKeyType::kBool:
      return "false";
    case ModelKeyType::kInteger:
      return std::format("{}", spec.least);
    case ModelKeyType::kReal:
      return std::format("{:.6f}", spec.real_most);
    case ModelKeyType::kChoice:
      return std::format("\"{}\"", spec.choices.back());
    case ModelKeyType::kReals:
      return std::format("[{:.6f}, {:.6f}]", spec.real_most, spec.real_most);
    case ModelKeyType::kText:
      return "\"<x>\"";
  }
  return "0";
}

TEST(NodeConfigTest, EveryModelKeyIsTableDriven) {
  using llmp::config::kArtifactModels;
  using llmp::config::kCompositionModels;
  using llmp::config::ModelKeys;
  using llmp::config::ModelKeyType;
  for (const auto& spec : ModelKeys()) {
    if (spec.key == "artifact" || spec.key == "composition") {
      continue;
    }
    SCOPED_TRACE(spec.key);
    EXPECT_EQ(llmp::config::FindModelKey(spec.key), &spec);
    EXPECT_FALSE(spec.summary.empty());
    const std::string value = ValidValue(spec);
    for (const bool artifact : {true, false}) {
      const std::string text =
          std::format("schema_version = 2\n[models.m]\n{} = \"{}\"\n{} = {}\n",
                      artifact ? "artifact" : "composition", std::string(64, 'a'), spec.key, value);
      const std::vector<SourceText> files = {{.name = "a.toml", .text = text}};
      const auto parsed = ParseNodeConfig(files, kAnchor);
      const bool takes = (spec.kinds & (artifact ? kArtifactModels : kCompositionModels)) != 0;
      ASSERT_EQ(parsed.has_value(), takes) << text;
      if (!parsed) {
        EXPECT_THAT(Messages(parsed.error()),
                    Contains(HasSubstr(std::format("models.m.{} is a", spec.key))));
        continue;
      }
      ASSERT_THAT(parsed->models, SizeIs(1));
      const auto& m = parsed->models[0];
      // An identity key fills its field; a setting is an override.
      EXPECT_EQ(m.overrides.contains(spec.key), spec.setting);
      if (spec.type == ModelKeyType::kInteger) {
        EXPECT_EQ(m.Integer(spec.key), spec.least);
      } else if (spec.type == ModelKeyType::kReal) {
        EXPECT_EQ(m.Real(spec.key), spec.real_most);
      } else if (spec.type == ModelKeyType::kReals) {
        EXPECT_EQ(m.Reals(spec.key), (std::vector<double>{spec.real_most, spec.real_most}));
      } else if (spec.type == ModelKeyType::kBool) {
        if (spec.setting) {
          EXPECT_EQ(m.Bool(spec.key), false);
        } else if (spec.key == "enabled") {
          EXPECT_FALSE(m.enabled);
        }
      }
    }
    // Past its range, or of another type.
    std::vector<std::string> bad;
    switch (spec.type) {
      case ModelKeyType::kInteger:
        bad = {std::format("{}", spec.most + 1), "\"1\"", "1.5"};
        if (spec.least > 0) {
          bad.push_back(std::format("{}", spec.least - 1));
        }
        break;
      case ModelKeyType::kReal:
        bad = {std::format("{:.6f}", spec.real_most + 1), "\"1\"", "nan"};
        break;
      case ModelKeyType::kReals: {
        std::string many = "[1";  // one more than it holds
        for (std::size_t i = 0; i < spec.most_items; ++i) {
          many += ", 1";
        }
        bad = {"[]", std::format("[{:.6f}]", spec.real_most + 1), "1.0", "[\"1\"]", many + "]"};
        break;
      }
      case ModelKeyType::kChoice:
        bad = {"\"neither\"", "true"};
        break;
      case ModelKeyType::kBool:
        bad = {"1", "\"true\""};
        break;
      case ModelKeyType::kText:
        bad = {std::format("\"{}\"", std::string(static_cast<std::size_t>(spec.most) + 1, 'x')),
               R"("a\u0007b")", "1"};
        break;
      case ModelKeyType::kId:
        bad = {"\"abc\"", "1"};
        break;
      case ModelKeyType::kPath:
        bad = {"\"relative/path\"", "1"};
        break;
    }
    const std::string kind = (spec.kinds & kArtifactModels) != 0 ? "artifact" : "composition";
    for (const std::string& v : bad) {
      const auto failures =
          Failures(std::format("schema_version = 2\n[models.m]\n{} = \"{}\"\n{} = {}\n", kind,
                               std::string(64, 'a'), spec.key, v));
      EXPECT_THAT(failures, Contains(HasSubstr(std::format("models.m.{}", spec.key)))) << v;
    }
  }
}

TEST(NodeConfigTest, DraftRowsKeepTheAnchorRepresentableWithoutAMeasuredCountCap) {
  for (const auto* key : {"draft_rows", "shared_wave_depth"}) {
    const auto config_text = [&](std::uint64_t rows) {
      return std::format("schema_version = 2\n[models.m]\nartifact = \"{}\"\n{} = {}\n",
                         std::string(64, 'a'), key, rows);
    };
    for (const auto rows : {17U, UINT32_MAX - 1}) {
      const auto config = Parsed(config_text(rows));
      ASSERT_EQ(config.models.size(), 1U);
      EXPECT_EQ(config.models.front().Integer(key), rows);
    }
    EXPECT_THAT(Failures(config_text(UINT32_MAX)), Contains(HasSubstr(key)));
    EXPECT_THAT(Failures(config_text(0)), Contains(HasSubstr(key)));
  }
}

TEST(NodeConfigTest, ChecksModelKeyRules) {
  const auto failures = Failures(std::format(R"(schema_version = 2
[models.a]
artifact = "{0}"
wave_read_align = 3000
[models.b]
artifact = "{1}"
wave_costs = [1.5, 0, 2.9]
top_p = 0
[models.c]
composition = "{2}"
image_size = 1000
[models.d]
artifact = "{3}"
colour = "blue"
)",
                                             std::string(64, 'a'), std::string(64, 'b'),
                                             std::string(64, 'c'), std::string(64, 'd')));
  EXPECT_THAT(failures, Contains(HasSubstr("models.a.wave_read_align must be a power of two")));
  EXPECT_THAT(failures, Contains(HasSubstr("models.b.top_p must be greater than 0 and at most 1")));
  EXPECT_THAT(failures, Contains(HasSubstr("models.c.image_size must be a multiple of 32")));
  EXPECT_THAT(failures, Contains(HasSubstr("unknown key models.d.colour")));
  EXPECT_THAT(failures, Not(Contains(HasSubstr("models.b.wave_costs"))));
  // Applicability to an architecture is registration's: the schema takes
  // a DeepSeek setting on any artifact.
  const NodeConfig config =
      Parsed(std::format("schema_version = 2\n[models.q]\nartifact = \"{}\"\nwave_costs = [2, "
                         "2.5]\ntemperature = 0.6\nreasoning_start = \"\"\n",
                         std::string(64, 'a')));
  ASSERT_THAT(config.models, SizeIs(1));
  EXPECT_EQ(config.models[0].Reals("wave_costs"), (std::vector<double>{2.0, 2.5}));
  EXPECT_EQ(config.models[0].Real("temperature"), 0.6);
  EXPECT_EQ(config.models[0].Text("reasoning_start"), "");
  EXPECT_FALSE(config.models[0].Integer("temperature").has_value());  // of its key's type only
}

TEST(NodeConfigTest, ModelsAreOwnedOnce) {
  // Any number of models (NamesAnyNumberOfModels); a model's table in two
  // files merges; one key set twice does not.
  const std::string a = std::format("schema_version = 2\n[models.x]\nartifact = \"{}\"\n", kDsv4);
  const NodeConfig merged = Parsed(
      {{"a.toml", a},
       {"b.toml", std::format("schema_version = 2\n[models.x]\ndrafter = \"{}\"\n", kDspark)}});
  ASSERT_THAT(merged.models, SizeIs(1));
  EXPECT_EQ(merged.models[0].drafter, std::string(kDspark));
  EXPECT_THAT(Failures({{"a.toml", a}, {"b.toml", a}}),
              Contains(HasSubstr("each key belongs to exactly one file")));
}

// Where scratch trees go: LLMP_TEST_SCRATCH, in the build tree, so that
// no other user shares their parent directories as they may in /tmp.
fs::path Scratch() {
  const char* scratch = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
  return scratch != nullptr ? fs::path(scratch) : fs::path(::testing::TempDir());
}

class Tree {
 public:
  Tree() {
    std::string pattern = (Scratch() / "config-XXXXXX").string();
    std::error_code error;
    fs::create_directories(Scratch(), error);
    if (::mkdtemp(pattern.data()) != nullptr) {
      path_ = pattern;
    } else {
      ADD_FAILURE() << "cannot create a directory from " << pattern;
    }
  }
  Tree(const Tree&) = delete;
  Tree& operator=(const Tree&) = delete;
  Tree(Tree&&) = delete;
  Tree& operator=(Tree&&) = delete;
  ~Tree() {
    std::error_code error;
    fs::remove_all(path_, error);
  }

  fs::path operator/(std::string_view name) const { return path_ / name; }

  void Write(std::string_view name, std::string_view text, mode_t mode = 0644) const {
    const fs::path file = path_ / name;
    std::error_code error;
    fs::create_directories(file.parent_path(), error);
    std::ofstream(file, std::ios::binary) << text;
    ASSERT_EQ(::chmod(file.c_str(), mode), 0);
  }

  LoadOptions Options(std::string_view main = "llmp.toml") const {
    return {.main_file = path_ / main, .main_file_optional = false, .anchor = kAnchor};
  }

 private:
  fs::path path_;
};

std::vector<std::string> LoadFailures(const LoadOptions& options) {
  auto result = LoadNodeConfig(options);
  EXPECT_FALSE(result.has_value());
  return result ? std::vector<std::string>{} : Messages(result.error());
}

TEST(LoadNodeConfigTest, ReadsTheMainFileThenFragmentsInOrder) {
  const Tree tree;
  tree.Write("llmp.toml", "schema_version = 2\n[storage]\ndata_dir = \"/srv/j\"\n");
  tree.Write("llmp.d/20-spill.toml", "schema_version = 2\n[storage]\nspill = \"s\"\n");
  tree.Write("llmp.d/10-enroll.toml", "schema_version = 2\n[limits]\nprofile = \"initial-v2\"\n");
  tree.Write("llmp.d/.hidden.toml", "not toml at all [");
  tree.Write("llmp.d/30.toml.dpkg-old", "not toml at all [");
  tree.Write("llmp.d/README", "not toml at all [");
  auto result = LoadNodeConfig(tree.Options());
  ASSERT_TRUE(result.has_value()) << ::testing::PrintToString(Messages(result.error()));
  EXPECT_THAT(result->files, ElementsAre(tree / "llmp.toml", tree / "llmp.d/10-enroll.toml",
                                         tree / "llmp.d/20-spill.toml"));
  EXPECT_EQ(result->storage.spill, "/srv/j/s");
}

TEST(LoadNodeConfigTest, FragmentsAloneFormTheDocument) {
  const Tree tree;
  tree.Write("llmp.d/a.toml", "schema_version = 2\n[storage]\nspill = \"s\"\n");
  LoadOptions options = tree.Options();
  EXPECT_THAT(LoadFailures(options), ElementsAre(HasSubstr("llmp.toml: does not exist")));
  options.main_file_optional = true;
  auto result = LoadNodeConfig(options);
  ASSERT_TRUE(result.has_value());
  EXPECT_THAT(result->files, ElementsAre(tree / "llmp.d/a.toml"));
}

TEST(LoadNodeConfigTest, NothingAtTheDefaultIsTheDefaults) {
  const Tree tree;
  LoadOptions options = tree.Options();
  options.main_file_optional = true;
  auto result = LoadNodeConfig(options);
  ASSERT_TRUE(result.has_value());
  EXPECT_THAT(result->files, IsEmpty());
  EXPECT_EQ(result->storage.installed, "/var/lib/llmp/models");
}

TEST(LoadNodeConfigTest, TheMainFileEndsInToml) {
  const Tree tree;
  EXPECT_THAT(LoadFailures(tree.Options("llmp.conf")), ElementsAre(HasSubstr("must end in .toml")));
}

// Files are opened as any file is, links followed (D-073 as amended on
// 2026-10-09); what is not a regular file is refused.
TEST(LoadNodeConfigTest, FollowsLinksAndRefusesOtherFiles) {
  const Tree tree;
  tree.Write("real.toml", "schema_version = 2\n[storage]\ndata_dir = \"/srv/j\"\n");
  fs::create_symlink(tree / "real.toml", tree / "llmp.toml");
  tree.Write("elsewhere/b.toml", "schema_version = 2\n[storage]\nspill = \"s\"\n");
  fs::create_symlink(tree / "elsewhere", tree / "llmp.d");
  auto result = LoadNodeConfig(tree.Options());
  ASSERT_TRUE(result.has_value()) << ::testing::PrintToString(Messages(result.error()));
  EXPECT_THAT(result->files, ElementsAre(tree / "llmp.toml", tree / "llmp.d/b.toml"));
  EXPECT_EQ(result->storage.spill, "/srv/j/s");
  fs::remove(tree / "llmp.d");
  fs::remove(tree / "llmp.toml");
  fs::create_directory(tree / "llmp.toml");
  EXPECT_THAT(LoadFailures(tree.Options()), ElementsAre(HasSubstr("is not a regular file")));
  fs::remove(tree / "llmp.toml");
  tree.Write("llmp.toml", "schema_version = 2\n");
  fs::create_directories(tree / "llmp.d");
  fs::create_symlink(tree / "missing.toml", tree / "llmp.d/a.toml");
  EXPECT_THAT(LoadFailures(tree.Options()),
              ElementsAre(HasSubstr("llmp.d/a.toml: cannot be opened")));
  fs::remove(tree / "llmp.d/a.toml");
  fs::create_directory(tree / "llmp.d/b.toml");
  EXPECT_THAT(LoadFailures(tree.Options()),
              ElementsAre(HasSubstr("llmp.d/b.toml: is not a regular file")));
  fs::remove(tree / "llmp.d/b.toml");
  fs::remove(tree / "llmp.d");
  tree.Write("llmp.d", "not a directory");
  EXPECT_THAT(LoadFailures(tree.Options()), Contains(HasSubstr("llmp.d: is not a directory")));
  fs::remove(tree / "llmp.d");
}

// What is not a regular file never blocks the load and is never read as
// configuration; a link to nothing is not an absent file, even where the
// main file is optional (its configuration would silently be the
// defaults).
TEST(LoadNodeConfigTest, NeverWaitsOnFifosOrSkipsLinksToNothing) {
  const Tree tree;
  ASSERT_EQ(::mkfifo((tree / "llmp.toml").c_str(), 0600), 0);
  EXPECT_THAT(LoadFailures(tree.Options()), ElementsAre(HasSubstr("is not a regular file")));
  fs::remove(tree / "llmp.toml");
  tree.Write("llmp.toml", "schema_version = 2\n");
  fs::create_directories(tree / "llmp.d");
  ASSERT_EQ(::mkfifo((tree / "fifo").c_str(), 0600), 0);
  fs::create_symlink(tree / "fifo", tree / "llmp.d/a.toml");
  EXPECT_THAT(LoadFailures(tree.Options()),
              ElementsAre(HasSubstr("llmp.d/a.toml: is not a regular file")));
  fs::remove(tree / "llmp.d/a.toml");
  fs::remove(tree / "llmp.d");
  fs::create_symlink(tree / "unmounted", tree / "llmp.d");
  EXPECT_THAT(LoadFailures(tree.Options()),
              ElementsAre(HasSubstr("llmp.d: is a link to a path that does not exist")));
  fs::remove(tree / "llmp.d");
  fs::remove(tree / "llmp.toml");
  fs::create_symlink(tree / "unmounted.toml", tree / "llmp.toml");
  LoadOptions optional = tree.Options();
  optional.main_file_optional = true;
  EXPECT_THAT(LoadFailures(optional),
              ElementsAre(HasSubstr("llmp.toml: is a link to a path that does not exist")));
}

// Who could change the files is the filesystem's business (D-073 as
// amended on 2026-10-09): open modes, hard links and another owner load.
TEST(LoadNodeConfigTest, LoadsWhatOthersCouldChange) {
  const Tree tree;
  tree.Write("llmp.toml", "schema_version = 2\n", 0646);
  tree.Write("llmp.d/a.toml", "schema_version = 2\n[storage]\nspill = \"s\"\n", 0666);
  ASSERT_EQ(::chmod((tree / "llmp.d").c_str(), 01777), 0);
  ASSERT_EQ(::chmod((tree / "").c_str(), 0757), 0);
  fs::create_hard_link(tree / "llmp.toml", tree / "other");
  auto result = LoadNodeConfig(tree.Options());
  ASSERT_TRUE(result.has_value()) << ::testing::PrintToString(Messages(result.error()));
  EXPECT_THAT(result->files, ElementsAre(tree / "llmp.toml", tree / "llmp.d/a.toml"));
  ASSERT_EQ(::chmod((tree / "").c_str(), 0700), 0);
}

TEST(LoadNodeConfigTest, TheNumberOfFragmentsIsBounded) {
  const Tree tree;
  tree.Write("llmp.toml", "schema_version = 2\n");
  for (std::size_t i = 0; i <= llmp::config::kDropInLimit; ++i) {
    tree.Write(std::format("llmp.d/{:04}.toml", i), "schema_version = 2\n");
  }
  EXPECT_THAT(LoadFailures(tree.Options()),
              ElementsAre(HasSubstr("holds 257 fragments; the configuration "
                                    "takes at most 256")));
}

TEST(LoadNodeConfigTest, FailuresInOneFileDoNotHideTheOthers) {
  const Tree tree;
  tree.Write("llmp.toml", "schema_version = 2\nbad = 1\n");
  fs::create_directories(tree / "llmp.d/a.toml");
  tree.Write("llmp.d/b.toml", "schema_version = 3\n");
  // Files that cannot be read are not parsed at all.
  EXPECT_THAT(LoadFailures(tree.Options()),
              ElementsAre(HasSubstr("llmp.d/a.toml: is not a regular file")));
  fs::remove(tree / "llmp.d/a.toml");
  tree.Write("llmp.d/a.toml", "schema_version = 2\n");
  EXPECT_THAT(LoadFailures(tree.Options()),
              ElementsAre(HasSubstr("llmp.toml:2:7: unknown key bad"),
                          HasSubstr("b.toml:1:18: schema_version 3")));
}

// The runtime's roles on a scratch tree; the direct-I/O probe needs the
// build tree on a filesystem the roles accept.
class Roles : public ::testing::Test {
 protected:
  void SetUp() override {
    auto filesystem = llmp::platform::DescribeFilesystem(tree_ / "");
    ASSERT_TRUE(filesystem.has_value());
    if (!filesystem->accepted) {
      GTEST_SKIP() << "the build tree is on " << filesystem->type
                   << ", which the storage roles refuse";
    }
  }

  llmp::config::Storage Storage() const {
    return {.data_dir = tree_ / "data",
            .installed = tree_ / "data/models",
            .spill = tree_ / "data/spill",
            .state = tree_ / "data/state",
            .checkpoints = tree_ / "data/checkpoints",
            .long_term = std::nullopt,
            .archive = std::nullopt};
  }

  std::vector<std::string> Problems(const llmp::config::Storage& storage) const {
    auto result = llmp::config::PrepareRuntimeRoles(storage, ::geteuid(), tree_ / "enrollment");
    EXPECT_FALSE(result.has_value());
    return result ? std::vector<std::string>{} : result.error();
  }

  static mode_t Mode(const fs::path& path) {
    struct stat status{};
    EXPECT_EQ(::lstat(path.c_str(), &status), 0) << path;
    return status.st_mode & 07777U;
  }

  Tree tree_;
};

TEST_F(Roles, CreatesMissingRolesWithTheirModes) {
  auto roles = llmp::config::PrepareRuntimeRoles(Storage(), ::geteuid(), tree_ / "enrollment");
  ASSERT_TRUE(roles.has_value()) << ::testing::PrintToString(roles.error());
  EXPECT_THAT(roles->warnings, IsEmpty());
  EXPECT_EQ(roles->installed, fs::canonical(tree_ / "data/models"));
  EXPECT_EQ(Mode(tree_ / "data"), 0755U);
  EXPECT_EQ(Mode(tree_ / "data/models"), 0755U);
  EXPECT_EQ(Mode(tree_ / "data/spill"), 0700U);
  EXPECT_EQ(Mode(tree_ / "data/state"), 0700U);
  EXPECT_TRUE(fs::is_regular_file(tree_ / "data/spill/.llmp-spill"));
  // The runtime never creates the job-only roles.
  EXPECT_FALSE(fs::exists(tree_ / "data/checkpoints"));
  // A second start finds them as it left them.
  roles = llmp::config::PrepareRuntimeRoles(Storage(), ::geteuid(), tree_ / "enrollment");
  ASSERT_TRUE(roles.has_value()) << ::testing::PrintToString(roles.error());
  EXPECT_THAT(roles->warnings, IsEmpty());
}

TEST_F(Roles, RefusesASpillDirectoryItDidNotMake) {
  fs::create_directories(tree_ / "data/spill");
  ASSERT_EQ(::chmod((tree_ / "data/spill").c_str(), 0700), 0);
  tree_.Write("data/spill/photos.jpg", "precious");
  EXPECT_THAT(Problems(Storage()),
              ElementsAre(HasSubstr("is not empty and has no .llmp-spill marker")));
  EXPECT_TRUE(fs::exists(tree_ / "data/spill/photos.jpg"));
}

// An existing role's mode is never refused (D-073 as amended on
// 2026-10-09): the runtime starts and says what it found; links are
// followed.
TEST_F(Roles, FollowsLinksAndWarnsOfOpenRoles) {
  fs::create_directories(tree_ / "elsewhere");
  ASSERT_EQ(::chmod((tree_ / "elsewhere").c_str(), 0700), 0);
  fs::create_directories(tree_ / "data/spill");
  ASSERT_EQ(::chmod((tree_ / "data/spill").c_str(), 0750), 0);
  fs::create_directory_symlink(tree_ / "elsewhere", tree_ / "data/state");
  fs::create_directories(tree_ / "data/models");
  ASSERT_EQ(::chmod((tree_ / "data/models").c_str(), 0757), 0);
  auto roles = llmp::config::PrepareRuntimeRoles(Storage(), ::geteuid(), tree_ / "enrollment");
  ASSERT_TRUE(roles.has_value()) << ::testing::PrintToString(roles.error());
  EXPECT_EQ(roles->state, fs::canonical(tree_ / "elsewhere"));
  EXPECT_THAT(roles->warnings,
              ElementsAre(HasSubstr("storage.installed (" + (tree_ / "data/models").string() +
                                    ") can be written by any user (mode 0757)"),
                          HasSubstr("storage.spill (" + (tree_ / "data/spill").string() +
                                    ") has mode 0750, not 0700")));
  EXPECT_TRUE(fs::is_regular_file(tree_ / "data/spill/.llmp-spill"));
  // Modes the runtime finds are left as they are.
  EXPECT_EQ(Mode(tree_ / "data/spill"), 0750U);
}

// What the runtime cannot use is still refused: a role that is not a
// directory, or one its user cannot write.
TEST_F(Roles, RefusesWhatIsNotAWritableDirectory) {
  tree_.Write("data/state", "a file");
  EXPECT_THAT(Problems(Storage()),
              ElementsAre(HasSubstr("storage.state (" + (tree_ / "data/state").string() +
                                    ") is not a directory")));
  fs::remove(tree_ / "data/state");
  if (::geteuid() == 0) {
    GTEST_SKIP() << "root writes whatever the mode";
  }
  fs::create_directories(tree_ / "data/state");
  ASSERT_EQ(::chmod((tree_ / "data/state").c_str(), 0500), 0);
  EXPECT_THAT(Problems(Storage()),
              ElementsAre(HasSubstr("storage.state (" + (tree_ / "data/state").string() +
                                    ") cannot be written by the runtime's "
                                    "user")));
  ASSERT_EQ(::chmod((tree_ / "data/state").c_str(), 0700), 0);
}

TEST_F(Roles, NoRoleResolvesOntoTheAnchor) {
  fs::create_directories(tree_ / "real");
  fs::create_directory_symlink(tree_ / "real", tree_ / "dd");
  llmp::config::Storage storage = Storage();
  storage.state = tree_ / "dd/enrollment";
  auto result = llmp::config::PrepareRuntimeRoles(storage, ::geteuid(), tree_ / "real/enrollment");
  ASSERT_FALSE(result.has_value());
  EXPECT_THAT(result.error(), ElementsAre(HasSubstr("lies inside the enrollment anchor")));
  EXPECT_FALSE(fs::exists(tree_ / "real/enrollment"));
  EXPECT_FALSE(fs::exists(tree_ / "data"));  // nothing is created before every check passes
}

TEST_F(Roles, RefusesAnAnchorThatCannotBeResolved) {
  fs::create_symlink("loop", tree_ / "loop");
  auto result =
      llmp::config::PrepareRuntimeRoles(Storage(), ::geteuid(), tree_ / "loop/enrollment");
  ASSERT_FALSE(result.has_value());
  EXPECT_THAT(result.error(), ElementsAre(HasSubstr("the enrollment anchor")));
  EXPECT_FALSE(fs::exists(tree_ / "data"));
  // One under a directory anyone can write is fine.
  fs::create_directories(tree_ / "open");
  ASSERT_EQ(::chmod((tree_ / "open").c_str(), 0777), 0);
  EXPECT_TRUE(llmp::config::PrepareRuntimeRoles(Storage(), ::geteuid(), tree_ / "open/x/enrollment")
                  .has_value());
}

TEST_F(Roles, WarnsOfADefaultAcl) {
  fs::create_directories(tree_ / "data/models");
  const std::string command =
      std::format("setfacl -d -m u:nobody:rwx '{}' 2>/dev/null", (tree_ / "data/models").string());
  // NOLINTNEXTLINE(concurrency-mt-unsafe,cert-env33-c,bugprone-command-processor): a fixed command
  if (std::system(command.c_str()) != 0) {
    GTEST_SKIP() << "setfacl is not available here";
  }
  auto roles = llmp::config::PrepareRuntimeRoles(Storage(), ::geteuid(), tree_ / "enrollment");
  ASSERT_TRUE(roles.has_value()) << ::testing::PrintToString(roles.error());
  EXPECT_THAT(roles->warnings, ElementsAre(HasSubstr("has a default ACL")));
}

TEST(DirectIoCaveat, WarnsOfBtrfsOnTheDirectIoRolesOnly) {
  const std::filesystem::path path = "/data/llmp/installed";
  const std::string warning = llmp::config::DirectIoCaveat("installed", path, "btrfs");
  EXPECT_NE(warning.find("storage.installed (/data/llmp/installed) is on btrfs"), std::string::npos)
      << warning;
  EXPECT_NE(warning.find("RE-018"), std::string::npos) << warning;
  EXPECT_FALSE(llmp::config::DirectIoCaveat("spill", path, "btrfs").empty());
  // The state role does no direct I/O; ext4 and xfs refuse what btrfs absorbs.
  EXPECT_TRUE(llmp::config::DirectIoCaveat("state", path, "btrfs").empty());
  EXPECT_TRUE(llmp::config::DirectIoCaveat("installed", path, "ext4").empty());
  EXPECT_TRUE(llmp::config::DirectIoCaveat("spill", path, "xfs").empty());
}

TEST_F(Roles, RefusesAMarkerItDidNotWrite) {
  fs::create_directories(tree_ / "data/spill");
  ASSERT_EQ(::chmod((tree_ / "data/spill").c_str(), 0700), 0);
  tree_.Write("data/spill/.llmp-spill", "someone else's\n", 0600);
  EXPECT_THAT(Problems(Storage()), ElementsAre(HasSubstr("is not the marker this runtime writes")));
  // A FIFO in its place (or a link to one) never blocks the start and is
  // not a marker.
  fs::remove(tree_ / "data/spill/.llmp-spill");
  ASSERT_EQ(::mkfifo((tree_ / "fifo").c_str(), 0600), 0);
  fs::create_symlink(tree_ / "fifo", tree_ / "data/spill/.llmp-spill");
  EXPECT_THAT(Problems(Storage()), ElementsAre(HasSubstr("is not the marker this runtime writes")));
  // A link to a marker this runtime wrote is one (links are followed).
  fs::remove(tree_ / "data/spill/.llmp-spill");
  auto made = llmp::config::PrepareRuntimeRoles(Storage(), ::geteuid(), tree_ / "enrollment");
  ASSERT_TRUE(made.has_value()) << ::testing::PrintToString(made.error());
  fs::rename(tree_ / "data/spill/.llmp-spill", tree_ / "marker");
  fs::create_symlink(tree_ / "marker", tree_ / "data/spill/.llmp-spill");
  made = llmp::config::PrepareRuntimeRoles(Storage(), ::geteuid(), tree_ / "enrollment");
  EXPECT_TRUE(made.has_value()) << ::testing::PrintToString(made.error());
}

// A role through a link to nothing is refused by name, before anything is
// created: what the runtime would create is not where the path says.
TEST_F(Roles, RefusesALinkToNothing) {
  fs::create_directories(tree_ / "data");
  fs::create_directory_symlink(tree_ / "not-yet", tree_ / "data/state");
  EXPECT_THAT(Problems(Storage()),
              ElementsAre(HasSubstr("data/state is a link to a path that does not exist")));
  EXPECT_FALSE(fs::exists(tree_ / "data/models"));
  EXPECT_FALSE(fs::exists(tree_ / "not-yet"));
}

TEST_F(Roles, LinksCannotMakeTwoRolesOne) {
  fs::create_directories(tree_ / "real");
  fs::create_directory_symlink(tree_ / "real", tree_ / "alias");
  llmp::config::Storage storage = Storage();
  storage.installed = tree_ / "real/x";
  storage.spill = tree_ / "alias/x";
  EXPECT_THAT(Problems(storage),
              ElementsAre(HasSubstr("storage.installed and storage.spill are the same directory")));
  EXPECT_FALSE(fs::exists(tree_ / "real/x"));  // refused before anything is created
  storage = Storage();
  storage.spill = tree_ / "alias/s";
  storage.checkpoints = tree_ / "real/s/checkpoints";
  EXPECT_THAT(Problems(storage), ElementsAre(HasSubstr("storage.checkpoints (" +
                                                       (tree_ / "real/s/checkpoints").string() +
                                                       ") overlaps storage.spill")));
}

// D-129: a vision LLM names its encoder's artifact beside its own.
TEST(NodeConfigTest, EncoderNamesAnArtifactModelsVisionEncoder) {
  const std::string text =
      std::format("schema_version = 2\n[models.m]\nartifact = \"{}\"\nencoder = \"{}\"\n",
                  std::string(64, 'a'), std::string(64, 'b'));
  const std::vector<SourceText> files = {{.name = "a.toml", .text = text}};
  const auto parsed = ParseNodeConfig(files, kAnchor);
  ASSERT_TRUE(parsed.has_value());
  ASSERT_THAT(parsed->models, SizeIs(1));
  EXPECT_THAT(parsed->models[0].encoders, ElementsAre(std::string(64, 'b')));
  EXPECT_FALSE(parsed->models[0].overrides.contains("encoder"));
}

// AUDIO-3: a model with several encoders (an image one and an audio one)
// names them as an array, in order; an empty or repeated list, a non-ID
// entry and an encoder another model serves are refused.
TEST(NodeConfigTest, EncoderTakesAnArrayOfEncoders) {
  const std::string a(64, 'a'), b(64, 'b'), c(64, 'c');
  const auto parse = [](const std::string& text) {
    const std::vector<SourceText> files = {{.name = "a.toml", .text = text}};
    return ParseNodeConfig(files, kAnchor);
  };
  const auto parsed = parse(std::format(
      "schema_version = 2\n[models.m]\nartifact = \"{}\"\nencoder = [\"{}\", \"{}\"]\n", a, b, c));
  ASSERT_TRUE(parsed.has_value());
  ASSERT_THAT(parsed->models, SizeIs(1));
  EXPECT_THAT(parsed->models[0].encoders, ElementsAre(b, c));
  EXPECT_FALSE(parsed->models[0].overrides.contains("encoder"));
  for (const std::string& list : {std::string("[]"), std::format("[\"{}\", \"{}\"]", b, b),
                                  std::string("[\"x\"]"), std::format("[\"{}\", 3]", b)})
    EXPECT_FALSE(parse(std::format("schema_version = 2\n[models.m]\nartifact = \"{}\"\n"
                                   "encoder = {}\n",
                                   a, list))
                     .has_value())
        << list;
  EXPECT_FALSE(parse(std::format("schema_version = 2\n[models.m]\nartifact = \"{}\"\n"
                                 "encoder = [\"{}\", \"{}\"]\n[models.n]\nartifact = \"{}\"\n"
                                 "encoder = \"{}\"\n",
                                 a, b, c, std::string(64, 'd'), c))
                   .has_value());
}

TEST(NodeConfigTest, ClientAuthCorsAndWriteInactivityZero) {
  // write_inactivity_seconds = 0 explicitly disables write timeout.
  const NodeConfig disabled =
      Parsed("schema_version = 2\n[client]\nwrite_inactivity_seconds = 0\n");
  EXPECT_FALSE(disabled.client.write_inactivity_seconds.has_value());

  // Valid api_keys, api_key_file, and cors_allowed_origins.
  const NodeConfig auth = Parsed(
      "schema_version = 2\n[client]\nbind = \"loopback\"\n"
      "api_keys = [\"sk-test-1\", \"sk-test-2\"]\n"
      "api_key_file = \"/etc/llmp/keys.txt\"\n"
      "cors_allowed_origins = [\"http://localhost:3000\", \"https://app.example\"]\n");
  EXPECT_THAT(auth.client.api_keys, ElementsAre("sk-test-1", "sk-test-2"));
  EXPECT_EQ(auth.client.api_key_file, std::filesystem::path("/etc/llmp/keys.txt"));
  EXPECT_THAT(auth.client.cors_allowed_origins,
              ElementsAre("http://localhost:3000", "https://app.example"));

  // Wildcard "*" is allowed on loopback-only binding with auth configured (D-045).
  const NodeConfig wildcard_ok = Parsed(
      "schema_version = 2\n[client]\nbind = \"loopback\"\n"
      "api_keys = [\"sk-secret\"]\n"
      "cors_allowed_origins = [\"*\"]\n");
  EXPECT_THAT(wildcard_ok.client.cors_allowed_origins, ElementsAre("*"));

  // Wildcard "*" without auth is refused (D-045).
  EXPECT_THAT(
      Failures(
          "schema_version = 2\n[client]\nbind = \"loopback\"\ncors_allowed_origins = [\"*\"]\n"),
      ElementsAre(HasSubstr("wildcard \"*\" is allowed only")));

  // Wildcard "*" on non-loopback binding (default includes tailscale) is refused (D-045).
  EXPECT_THAT(Failures("schema_version = 2\n[client]\napi_keys = [\"sk-secret\"]\n"
                       "cors_allowed_origins = [\"*\"]\n"),
              ElementsAre(HasSubstr("wildcard \"*\" is allowed only")));

  // Invalid origin and empty API key are refused.
  EXPECT_THAT(Failures("schema_version = 2\n[client]\napi_keys = [\"\"]\n"),
              ElementsAre(HasSubstr("client.api_keys[0]")));
  EXPECT_THAT(
      Failures("schema_version = 2\n[client]\ncors_allowed_origins = [\"ftp://a.example\"]\n"),
      ElementsAre(HasSubstr("client.cors_allowed_origins[0]")));
}

TEST(NodeConfigTest, M311SchemaDefaultsAndValidValues) {
  const NodeConfig defaults = Parsed("schema_version = 2\n");
  EXPECT_TRUE(defaults.client.default_model.empty());
  EXPECT_TRUE(defaults.client.aliases.empty());
  EXPECT_TRUE(defaults.client.allowed_hosts.empty());
  EXPECT_TRUE(defaults.tls.extra_names.empty());
  EXPECT_EQ(defaults.tailscale.mode, llmp::config::TailscaleMode::kOff);
  EXPECT_EQ(defaults.tailscale.https_port, llmp::config::kDefaultTailscaleHttpsPort);
  EXPECT_TRUE(defaults.tailscale.service.empty());
  EXPECT_TRUE(defaults.service.auto_update);
  EXPECT_EQ(defaults.service.update_channel, llmp::config::UpdateChannel::kBeta);

  const std::string id_a(64, 'a');
  const std::string id_b(64, 'b');
  const NodeConfig full = Parsed(std::format(R"(schema_version = 2
[client]
default_model = "fast"
allowed_hosts = ["llm.local", "ai.internal:8443"]

[client.aliases]
fast = "qwen4-35b"
code = "deepseek"

[models.qwen4-35b]
artifact = "{}"
enabled = false

[models.pipe]
composition = "{}"
enabled = true

[tls]
extra_names = ["LLM.Lan.", "192.168.1.10", "2001:0db8::0001"]

[tailscale]
mode = "serve"
https_port = 8443
service = "llmp-prod-1"

[service]
auto_update = false
update_channel = "stable"
)",
                                             id_a, id_b));

  EXPECT_EQ(full.client.default_model, "fast");
  EXPECT_THAT(full.client.allowed_hosts, ElementsAre("llm.local", "ai.internal:8443"));
  ASSERT_EQ(full.client.aliases.size(), 2U);
  EXPECT_EQ(full.client.aliases.at("fast"), "qwen4-35b");
  EXPECT_EQ(full.client.aliases.at("code"), "deepseek");
  ASSERT_EQ(full.models.size(), 2U);
  EXPECT_EQ(full.models[0].name, "pipe");
  EXPECT_TRUE(full.models[0].enabled);
  EXPECT_EQ(full.models[1].name, "qwen4-35b");
  EXPECT_FALSE(full.models[1].enabled);
  EXPECT_FALSE(full.models[1].overrides.contains("enabled"));
  EXPECT_THAT(full.tls.extra_names, ElementsAre("llm.lan", "192.168.1.10", "2001:db8::1"));
  EXPECT_EQ(full.tailscale.mode, llmp::config::TailscaleMode::kServe);
  EXPECT_EQ(full.tailscale.https_port, 8443U);
  EXPECT_EQ(full.tailscale.service, "llmp-prod-1");
  EXPECT_FALSE(full.service.auto_update);
  EXPECT_EQ(full.service.update_channel, llmp::config::UpdateChannel::kStable);

  // Inline and dotted aliases work too.
  const NodeConfig inline_aliases =
      Parsed("schema_version = 2\n[client]\naliases = { fast = \"m1\", chat = \"m2\" }\n");
  EXPECT_EQ(inline_aliases.client.aliases.at("fast"), "m1");
  EXPECT_EQ(inline_aliases.client.aliases.at("chat"), "m2");
  const NodeConfig dotted_alias = Parsed("schema_version = 2\nclient.aliases.fast = \"m1\"\n");
  EXPECT_EQ(dotted_alias.client.aliases.at("fast"), "m1");

  // Enum helpers.
  EXPECT_EQ(llmp::config::ToString(llmp::config::TailscaleMode::kCert), "cert");
  EXPECT_EQ(llmp::config::TailscaleModeOf("cert"), llmp::config::TailscaleMode::kCert);
  EXPECT_FALSE(llmp::config::TailscaleModeOf("funnel").has_value());
  EXPECT_EQ(llmp::config::ToString(llmp::config::UpdateChannel::kStable), "stable");
  EXPECT_EQ(llmp::config::UpdateChannelOf("beta"), llmp::config::UpdateChannel::kBeta);
  EXPECT_FALSE(llmp::config::UpdateChannelOf("nightly").has_value());
}

TEST(NodeConfigTest, M311SchemaRejectsInvalidValues) {
  EXPECT_THAT(Failures("schema_version = 2\n[client]\ndefault_model = \"-bad\"\n"),
              ElementsAre(HasSubstr("client.default_model")));
  EXPECT_THAT(Failures("schema_version = 2\n[client]\ndefault_model = 123\n"),
              ElementsAre(HasSubstr("client.default_model")));
  EXPECT_THAT(Failures("schema_version = 2\n[client.aliases]\n\"-bad\" = \"good\"\n"),
              ElementsAre(HasSubstr("client.aliases")));
  EXPECT_THAT(Failures("schema_version = 2\n[client.aliases]\nfast = \"\"\n"),
              ElementsAre(HasSubstr("client.aliases.fast")));
  EXPECT_THAT(Failures("schema_version = 2\n[client.aliases]\nfast = 42\n"),
              ElementsAre(HasSubstr("client.aliases.fast must be a string")));
  EXPECT_THAT(Failures("schema_version = 2\n[client.aliases.fast]\nx = 1\n"),
              ElementsAre(HasSubstr("client.aliases.fast must be a string model name")));
  EXPECT_THAT(Failures("schema_version = 2\n[client]\nallowed_hosts = [\"bad host\"]\n"),
              ElementsAre(HasSubstr("client.allowed_hosts[0]")));
  EXPECT_THAT(Failures("schema_version = 2\n[client]\nallowed_hosts = [\"a/b\"]\n"),
              ElementsAre(HasSubstr("client.allowed_hosts[0]")));
  EXPECT_THAT(Failures(std::format("schema_version = 2\n[models.m]\nartifact = \"{}\"\n"
                                   "enabled = \"no\"\n",
                                   std::string(64, 'a'))),
              ElementsAre(HasSubstr("models.m.enabled must be a boolean")));
  EXPECT_THAT(Failures("schema_version = 2\n[tls]\nextra_names = [\"dup.local\", \"DUP.LOCAL\"]\n"),
              ElementsAre(HasSubstr("lists \"dup.local\" twice")));
  EXPECT_THAT(Failures("schema_version = 2\n[tls]\nextra_names = [\"bad name\"]\n"),
              ElementsAre(HasSubstr("tls.extra_names[0]")));
  EXPECT_THAT(Failures("schema_version = 2\n[tailscale]\nmode = \"funnel\"\n"),
              ElementsAre(HasSubstr(R"(tailscale.mode must be "off", "serve" or "cert")")));
  EXPECT_THAT(Failures("schema_version = 2\n[tailscale]\nhttps_port = 0\n"),
              ElementsAre(HasSubstr("tailscale.https_port must be from 1 to 65535")));
  EXPECT_THAT(Failures("schema_version = 2\n[tailscale]\nservice = \"-invalid\"\n"),
              ElementsAre(HasSubstr("tailscale.service")));
  EXPECT_THAT(Failures("schema_version = 2\n[tailscale]\nservice = \"UPPER\"\n"),
              ElementsAre(HasSubstr("tailscale.service")));
  EXPECT_THAT(Failures(std::format("schema_version = 2\n[tailscale]\nservice = \"{}\"\n",
                                   std::string(64, 'a'))),
              ElementsAre(HasSubstr("tailscale.service")));
  EXPECT_THAT(Failures("schema_version = 2\n[service]\nauto_update = \"yes\"\n"),
              ElementsAre(HasSubstr("service.auto_update must be a boolean")));
  EXPECT_THAT(Failures("schema_version = 2\n[service]\nupdate_channel = \"nightly\"\n"),
              ElementsAre(HasSubstr(R"(service.update_channel must be "beta" or "stable")")));
}

namespace {

std::string ReadWholeFile(const fs::path& p) {
  std::ifstream in(p, std::ios::binary);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

}  // namespace

TEST(ConfigEditTest, RoundTripSetGetShowUnsetResetAndRedaction) {
  Tree tree;
  const fs::path cfg = tree / "llmp.toml";
  const fs::path anchor = tree / "enrollment";

  // Set typed values on a missing file (created atomically).
  ASSERT_TRUE(llmp::config::SetConfigValue(cfg, "client.port", "9001", anchor).has_value());
  ASSERT_TRUE(
      llmp::config::SetConfigValue(cfg, "service.auto_update", "false", anchor).has_value());
  ASSERT_TRUE(llmp::config::SetConfigValue(cfg, "memory.pressure_stall_percent", "7.5", anchor)
                  .has_value());
  ASSERT_TRUE(
      llmp::config::SetConfigValue(cfg, "client.default_model", "fast", anchor).has_value());
  ASSERT_TRUE(
      llmp::config::SetConfigValue(cfg, "client.aliases.fast", "qwen4-35b", anchor).has_value());
  ASSERT_TRUE(
      llmp::config::SetConfigValue(cfg, "client.bind", R"(["loopback"])", anchor).has_value());
  ASSERT_TRUE(
      llmp::config::SetConfigValue(cfg, "models.qwen4-35b.artifact", std::string(64, 'a'), anchor)
          .has_value());
  ASSERT_TRUE(
      llmp::config::SetConfigValue(cfg, "models.qwen4-35b.enabled", "false", anchor).has_value());
  ASSERT_TRUE(
      llmp::config::SetConfigValue(cfg, "client.api_keys", R"(["llmp_inf_supersecret123"])", anchor)
          .has_value());

  // Get returns typed formatted values (TOML and JSON).
  EXPECT_EQ(llmp::config::GetConfigValue(cfg, "client.port", false, anchor).value_or(""), "9001");
  EXPECT_EQ(llmp::config::GetConfigValue(cfg, "service.auto_update", false, anchor).value_or(""),
            "false");
  EXPECT_EQ(llmp::config::GetConfigValue(cfg, "memory.pressure_stall_percent", false, anchor)
                .value_or(""),
            "7.5");
  EXPECT_EQ(llmp::config::GetConfigValue(cfg, "client.aliases.fast", false, anchor).value_or(""),
            R"("qwen4-35b")");
  EXPECT_EQ(llmp::config::GetConfigValue(cfg, "client.port", true, anchor).value_or(""), "9001\n");

  // Inline api_keys are redacted in GetConfigValue and FormatConfigShow.
  const auto got_keys = llmp::config::GetConfigValue(cfg, "client.api_keys", false, anchor);
  ASSERT_TRUE(got_keys.has_value());
  EXPECT_THAT(*got_keys, Not(HasSubstr("supersecret123")));
  EXPECT_THAT(*got_keys, HasSubstr("<redacted>"));
  const auto got_key0 = llmp::config::GetConfigValue(cfg, "client.api_keys.0", false, anchor);
  ASSERT_TRUE(got_key0.has_value());
  EXPECT_EQ(*got_key0, R"("<redacted>")");

  const auto shown_toml = llmp::config::FormatConfigShow(cfg, false, anchor);
  ASSERT_TRUE(shown_toml.has_value());
  EXPECT_THAT(*shown_toml, HasSubstr("port = 9001"));
  EXPECT_THAT(*shown_toml, Not(HasSubstr("supersecret123")));
  EXPECT_THAT(*shown_toml, HasSubstr("<redacted>"));

  const auto shown_json = llmp::config::FormatConfigShow(cfg, true, anchor);
  ASSERT_TRUE(shown_json.has_value());
  EXPECT_THAT(*shown_json, HasSubstr(R"("port": 9001)"));
  EXPECT_THAT(*shown_json, Not(HasSubstr("supersecret123")));
  EXPECT_THAT(*shown_json, HasSubstr("<redacted>"));

  // Underlying file keeps the real secret and parses cleanly.
  EXPECT_THAT(ReadWholeFile(cfg), HasSubstr("llmp_inf_supersecret123"));
  const auto parsed = LoadNodeConfig({.main_file = cfg, .anchor = anchor});
  ASSERT_TRUE(parsed.has_value());
  EXPECT_THAT(parsed->client.api_keys, ElementsAre("llmp_inf_supersecret123"));

  // Unset removes key and prunes empty parent sub-tables.
  ASSERT_TRUE(llmp::config::UnsetConfigValue(cfg, "client.aliases.fast", anchor).has_value());
  EXPECT_FALSE(llmp::config::GetConfigValue(cfg, "client.aliases.fast", false, anchor).has_value());
  EXPECT_THAT(ReadWholeFile(cfg), Not(HasSubstr("[client.aliases]")));
  EXPECT_FALSE(llmp::config::UnsetConfigValue(cfg, "schema_version", anchor).has_value());

  // Atomic rejection leaves original file byte-identical with no temp files left.
  ASSERT_EQ(::chmod(cfg.c_str(), 0640), 0);
  const std::string before = ReadWholeFile(cfg);
  EXPECT_FALSE(llmp::config::SetConfigValue(cfg, "client.unknown_key", "1", anchor).has_value());
  EXPECT_FALSE(llmp::config::SetConfigValue(cfg, "client.port", "not_a_port", anchor).has_value());
  EXPECT_FALSE(llmp::config::SetConfigValue(cfg, "client.port", "99999", anchor).has_value());
  EXPECT_FALSE(
      llmp::config::ResetConfig(cfg, "schema_version = 2\nbogus = 1\n", anchor).has_value());
  EXPECT_EQ(ReadWholeFile(cfg), before);
  struct stat st{};
  ASSERT_EQ(::stat(cfg.c_str(), &st), 0);
  EXPECT_EQ(st.st_mode & 0777, 0640U);

  // Reset replaces cleanly with minimal default config.
  ASSERT_TRUE(
      llmp::config::ResetConfig(cfg, llmp::config::kMinimalDefaultConfig, anchor).has_value());
  EXPECT_EQ(ReadWholeFile(cfg), "schema_version = 2\n");
  ASSERT_EQ(::stat(cfg.c_str(), &st), 0);
  EXPECT_EQ(st.st_mode & 0777, 0640U);
}

TEST(ConfigEditTest, DropInAwareValidationAndMerging) {
  Tree tree;
  const fs::path main_cfg = tree / "llmp.toml";
  const fs::path dropin = tree / "llmp.d/10-port.toml";
  const fs::path anchor = tree / "enrollment";

  tree.Write("llmp.toml", "schema_version = 2\n[service]\nauto_update = true\n");
  tree.Write("llmp.d/10-port.toml", "schema_version = 2\n[client]\nport = 8222\n");

  // Effective get/show merges main + drop-in.
  EXPECT_EQ(llmp::config::GetConfigValue(main_cfg, "client.port", false, anchor).value_or(""),
            "8222");
  const auto shown = llmp::config::FormatConfigShow(main_cfg, false, anchor);
  ASSERT_TRUE(shown.has_value());
  EXPECT_THAT(*shown, AllOf(HasSubstr("auto_update = true"), HasSubstr("port = 8222")));

  // Editing main to set a key already owned by a drop-in fails atomically.
  const std::string main_before = ReadWholeFile(main_cfg);
  EXPECT_FALSE(llmp::config::SetConfigValue(main_cfg, "client.port", "9000", anchor).has_value());
  EXPECT_EQ(ReadWholeFile(main_cfg), main_before);

  // Editing the drop-in itself works cleanly and validates against main.
  ASSERT_TRUE(llmp::config::SetConfigValue(dropin, "client.port", "8333", anchor).has_value());
  EXPECT_EQ(llmp::config::GetConfigValue(main_cfg, "client.port", false, anchor).value_or(""),
            "8333");
  EXPECT_FALSE(
      llmp::config::SetConfigValue(dropin, "service.auto_update", "false", anchor).has_value());
}

TEST(ApiKeysTest, CreateLoadMatchListAndRevoke) {
  Tree tree;
  const fs::path keys_file = tree / "api_keys.txt";

  // Create inference and admin keys on a new file -> mode 0600.
  const auto inf =
      llmp::config::CreateApiKey(keys_file, llmp::config::KeyRole::kInference, "laptop client");
  ASSERT_TRUE(inf.has_value()) << inf.error();
  EXPECT_TRUE(inf->secret.starts_with("llmp_inf_"));
  EXPECT_EQ(inf->secret.size(), 9U + 43U);  // prefix + 256-bit base64url (unpadded)
  EXPECT_EQ(inf->role, llmp::config::KeyRole::kInference);
  EXPECT_EQ(inf->label, "laptop client");
  EXPECT_TRUE(inf->prefix.ends_with("..."));
  EXPECT_NE(inf->prefix, inf->secret);

  struct stat st{};
  ASSERT_EQ(::stat(keys_file.c_str(), &st), 0);
  EXPECT_EQ(st.st_mode & 0777, 0600U);

  // Existing mode (e.g. 0640) is preserved on subsequent atomic appends.
  ASSERT_EQ(::chmod(keys_file.c_str(), 0640), 0);
  const auto adm =
      llmp::config::CreateApiKey(keys_file, llmp::config::KeyRole::kAdmin, "ops console");
  ASSERT_TRUE(adm.has_value()) << adm.error();
  EXPECT_TRUE(adm->secret.starts_with("llmp_adm_"));
  EXPECT_EQ(adm->role, llmp::config::KeyRole::kAdmin);
  EXPECT_NE(adm->id, inf->id);
  ASSERT_EQ(::stat(keys_file.c_str(), &st), 0);
  EXPECT_EQ(st.st_mode & 0777, 0640U);

  // Append comment, blank line, <role>:<secret>, and legacy plain lines.
  {
    std::ofstream out(keys_file, std::ios::app);
    out << "# manual keys\n\n"
        << "admin:manual-admin-secret-value\n"
        << "legacy-plain-secret-key\n"
        << "legacy:withcolon\n";
  }

  const auto loaded = llmp::config::LoadApiKeyEntries(keys_file);
  ASSERT_TRUE(loaded.has_value()) << loaded.error();
  ASSERT_EQ(loaded->size(), 5U);

  // MatchApiKey returns the right role and RoleSatisfies enforces kAdmin >= kInference.
  EXPECT_EQ(llmp::config::MatchApiKey(*loaded, inf->secret), llmp::config::KeyRole::kInference);
  EXPECT_EQ(llmp::config::MatchApiKey(*loaded, adm->secret), llmp::config::KeyRole::kAdmin);
  EXPECT_EQ(llmp::config::MatchApiKey(*loaded, "manual-admin-secret-value"),
            llmp::config::KeyRole::kAdmin);
  EXPECT_EQ(llmp::config::MatchApiKey(*loaded, "legacy-plain-secret-key"),
            llmp::config::KeyRole::kInference);
  EXPECT_EQ(llmp::config::MatchApiKey(*loaded, "legacy:withcolon"),
            llmp::config::KeyRole::kInference);
  EXPECT_FALSE(llmp::config::MatchApiKey(*loaded, "").has_value());
  EXPECT_FALSE(llmp::config::MatchApiKey(*loaded, "wrong-secret").has_value());
  EXPECT_TRUE(llmp::config::RoleSatisfies(llmp::config::KeyRole::kAdmin,
                                          llmp::config::KeyRole::kInference));
  EXPECT_TRUE(
      llmp::config::RoleSatisfies(llmp::config::KeyRole::kAdmin, llmp::config::KeyRole::kAdmin));
  EXPECT_TRUE(llmp::config::RoleSatisfies(llmp::config::KeyRole::kInference,
                                          llmp::config::KeyRole::kInference));
  EXPECT_FALSE(llmp::config::RoleSatisfies(llmp::config::KeyRole::kInference,
                                           llmp::config::KeyRole::kAdmin));

  // ListApiKeys NEVER exposes full secrets.
  const auto listed = llmp::config::ListApiKeys(keys_file);
  ASSERT_TRUE(listed.has_value()) << listed.error();
  ASSERT_EQ(listed->size(), 5U);
  for (const auto& s : *listed) {
    EXPECT_NE(s.prefix, inf->secret);
    EXPECT_NE(s.prefix, adm->secret);
    EXPECT_THAT(s.prefix, Not(HasSubstr("manual-admin-secret-value")));
    EXPECT_THAT(s.prefix, Not(HasSubstr("legacy-plain-secret-key")));
  }
  EXPECT_EQ((*listed)[0].id, inf->id);
  EXPECT_EQ((*listed)[0].label, "laptop client");
  EXPECT_EQ((*listed)[1].role, llmp::config::KeyRole::kAdmin);

  // Revoke by exact ID, by masked prefix, and refuse missing/too-short queries.
  EXPECT_FALSE(llmp::config::RevokeApiKey(keys_file, "llmp").has_value());
  EXPECT_FALSE(llmp::config::RevokeApiKey(keys_file, "key_doesnotexist").has_value());
  ASSERT_TRUE(llmp::config::RevokeApiKey(keys_file, inf->id).has_value());
  ASSERT_TRUE(llmp::config::RevokeApiKey(keys_file, adm->prefix).has_value());

  const auto remaining = llmp::config::LoadApiKeyEntries(keys_file);
  ASSERT_TRUE(remaining.has_value());
  EXPECT_EQ(remaining->size(), 3U);
  EXPECT_FALSE(llmp::config::MatchApiKey(*remaining, inf->secret).has_value());
  EXPECT_FALSE(llmp::config::MatchApiKey(*remaining, adm->secret).has_value());
  EXPECT_EQ(llmp::config::MatchApiKey(*remaining, "legacy-plain-secret-key"),
            llmp::config::KeyRole::kInference);
}

TEST(ApiKeysTest, RejectsMalformedLinesAndUpgradesDuplicateRole) {
  Tree tree;
  const fs::path bad_role = tree / "bad_role.txt";
  tree.Write("bad_role.txt", "id1:superuser:secret123\n");
  EXPECT_FALSE(llmp::config::LoadApiKeyEntries(bad_role).has_value());

  const fs::path bad_id = tree / "bad_id.txt";
  tree.Write("bad_id.txt", "bad id:admin:secret123\n");
  EXPECT_FALSE(llmp::config::LoadApiKeyEntries(bad_id).has_value());

  const std::vector<llmp::config::ApiKeyEntry> dup = {
      {.id = "a", .role = llmp::config::KeyRole::kInference, .secret = "same-token", .label = ""},
      {.id = "b", .role = llmp::config::KeyRole::kAdmin, .secret = "same-token", .label = ""},
  };
  EXPECT_EQ(llmp::config::MatchApiKey(dup, "same-token"), llmp::config::KeyRole::kAdmin);
}

TEST(NodeConfigTest, RejectsAliasModelCollisionAndCycles) {
  const std::string art(64, 'a');
  EXPECT_THAT(Failures(std::format("schema_version = 2\n"
                                   "[models.fast]\nartifact = \"{}\"\n"
                                   "[client.aliases]\nfast = \"other\"\n",
                                   art)),
              ElementsAre(HasSubstr("collides with configured [models.fast]")));
  EXPECT_THAT(Failures("schema_version = 2\n[client.aliases]\na = \"a\"\n"),
              ElementsAre(HasSubstr("alias cycle")));
  EXPECT_THAT(Failures("schema_version = 2\n[client.aliases]\na = \"b\"\nb = \"a\"\n"),
              Contains(HasSubstr("alias cycle")));
}

TEST(ConfigEditTest, ResetValidatesDropInsAndNewApiKeysFileIs0600) {
  Tree tree;
  const fs::path main_cfg = tree / "llmp.toml";
  const fs::path secret_cfg = tree / "secret.toml";
  const fs::path anchor = tree / "enrollment";

  tree.Write("llmp.toml", "schema_version = 2\n[client]\nport = 8114\n");
  tree.Write("llmp.d/10-port.toml", "schema_version = 2\n[client]\nport = 8222\n");
  const std::string before = ReadWholeFile(main_cfg);
  // Resetting main to re-introduce client.port conflicts with drop-in 10-port.toml.
  EXPECT_FALSE(
      llmp::config::ResetConfig(main_cfg, "schema_version = 2\n[client]\nport = 8114\n", anchor)
          .has_value());
  EXPECT_EQ(ReadWholeFile(main_cfg), before);

  // Creating a new config file containing client.api_keys sets mode 0600.
  ASSERT_TRUE(llmp::config::SetConfigValue(secret_cfg, "client.api_keys", "[\"sk-test\"]", anchor)
                  .has_value());
  struct stat st{};
  ASSERT_EQ(::stat(secret_cfg.c_str(), &st), 0);
  EXPECT_EQ(st.st_mode & 0777, 0600U);
}

}  // namespace

TEST(NodeConfigTest, DevPair) {
  const std::string prefix = "schema_version = 2\n[dev_pair]\n";
  EXPECT_FALSE(Parsed(prefix).dev_pair.enabled);
  const auto pair = Parsed(prefix + R"(enabled=true
rank=1
listen="127.0.0.1:1234"
peer="127.0.0.1:1235"
rails=["a","b"]
backend="fake")")
                        .dev_pair;
  EXPECT_TRUE(pair.enabled);
  EXPECT_EQ(pair.rank, 1U);
  EXPECT_EQ(pair.world_size, 2U);
  EXPECT_EQ(pair.ready_timeout_seconds, 30U);
  EXPECT_EQ(pair.rails.size(), 2U);
  for (auto bad : {"enabled=true", "enabled=1", "rank=2", "rank=-1", "world_size=3",
                   "listen='0.0.0.0:42'", "listen='[::]:42'", "listen='[fe80::1]:42'",
                   "peer='[febf::1]:42'", "peer='loopback'", "peer='127.0.0.1'", "backend='tcp'",
                   "rails=[1]", "ready_timeout_seconds=0", "unknown=true"})
    EXPECT_FALSE(Failures(prefix + bad).empty()) << bad;
}
