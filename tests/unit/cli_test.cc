// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The `llmp` command's commands, options and output (D-062), and the
// surface versions it is built with.

#include "cli/cli.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "base/build_info.h"
#include "base/json.h"
#include "base/report.h"
#include "base/sha256.h"
#include "base/surface_versions.h"
#include "cli/catalog.h"
#include "cli/doctor.h"
#include "install/hf_cache.h"
#include "tls/local_ca.h"

namespace {

using ::testing::AllOf;
using ::testing::AnyOf;
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::MatchesRegex;
using ::testing::Not;
using ::testing::StartsWith;

// A FILE* that collects what is written to it.
class Capture {
 public:
  Capture() : stream_(open_memstream(&buffer_, &size_)) {}
  Capture(const Capture&) = delete;
  Capture& operator=(const Capture&) = delete;
  Capture(Capture&&) = delete;
  Capture& operator=(Capture&&) = delete;
  ~Capture() {
    if (stream_ != nullptr) {
      (void)std::fclose(stream_);
    }
    std::free(buffer_);  // open_memstream allocates it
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

TEST(Cli, VersionPrintsTheBuild) {
  const Result result = RunWith({"--version"});
  EXPECT_EQ(result.status, llmp::cli::kExitOk);
  EXPECT_EQ(result.out, llmp::cli::VersionText(llmp::base::GetBuildInfo()));
  EXPECT_EQ(result.err, "");
}

TEST(Cli, VersionTextFormat) {
  const llmp::base::BuildInfo info{.version = "0.2.0-dev.7+g0123456789ab.dirty",
                                   .commit = "0123456789abcdef0123456789abcdef01234567",
                                   .modified = true,
                                   .license_profile = "core",
                                   .sdk = "aarch64-0123456789abcdef",
                                   .target = "aarch64-linux-gnu"};
  EXPECT_EQ(llmp::cli::VersionText(info),
            "llmp 0.2.0-dev.7+g0123456789ab.dirty\n"
            "commit: 0123456789abcdef0123456789abcdef01234567 (with uncommitted changes)\n"
            "license profile: core\n"
            "SDK: aarch64-0123456789abcdef\n"
            "target: aarch64-linux-gnu\n");
}

TEST(Cli, VersionTextWithoutGit) {
  const llmp::base::BuildInfo info{.version = "0.2.0-dev+unknown",
                                   .commit = "",
                                   .modified = false,
                                   .license_profile = "core+example",
                                   .sdk = "x86_64-0123456789abcdef",
                                   .target = "x86_64-linux-gnu"};
  EXPECT_THAT(
      llmp::cli::VersionText(info),
      StartsWith("llmp 0.2.0-dev+unknown\ncommit: unknown\nlicense profile: core+example\n"));
}

TEST(Cli, Help) {
  for (const std::string_view option : {"--help", "-h"}) {
    const Result result = RunWith({option});
    EXPECT_EQ(result.status, llmp::cli::kExitOk) << option;
    EXPECT_THAT(result.out, StartsWith("Usage: llmp doctor [--config FILE]\n")) << option;
    EXPECT_THAT(result.out, HasSubstr("\n  doctor ")) << option;
    EXPECT_THAT(result.out, HasSubstr("llmp import SOURCE --store DIRECTORY [--metadata-mib N]\n"))
        << option;
    EXPECT_THAT(result.out, HasSubstr("\n  import ")) << option;
    EXPECT_THAT(result.out, HasSubstr("destination artifact store (required)")) << option;
    EXPECT_THAT(result.out, HasSubstr("llmp --version\n")) << option;
    EXPECT_EQ(result.err, "") << option;
  }
}

TEST(Cli, UsageErrors) {
  const std::vector<std::pair<std::vector<std::string_view>, std::string>> cases = {
      {{}, "llmp: no command or option given\n"},
      {{"--verison"}, "llmp: unknown command or option '--verison'\n"},
      {{"version"}, "llmp: unknown command or option 'version'\n"},
      {{"Doctor"}, "llmp: unknown command or option 'Doctor'\n"},
      {{"--version", "--help"}, "llmp: unexpected argument '--help' after --version\n"},
      {{"--help", "x"}, "llmp: unexpected argument 'x' after --help\n"},
      {{"doctor", "--help"}, "llmp: unexpected argument '--help' after doctor\n"},
      {{"doctor", "--config"}, "llmp: --config needs a file\n"},
      {{"doctor", "--config", ""}, "llmp: --config needs a file\n"},
      {{"doctor", "--config", "a.toml", "x"}, "llmp: unexpected argument 'x' after doctor\n"},
      {{"--version", "--config", "a.toml"},
       "llmp: unexpected argument '--config' after --version\n"},
  };
  for (const auto& [args, message] : cases) {
    const Result result = RunWith(args);
    EXPECT_EQ(result.status, llmp::cli::kExitUsage) << message;
    EXPECT_EQ(result.out, "") << message;
    EXPECT_THAT(result.err, StartsWith(message));
    EXPECT_THAT(result.err, HasSubstr("Usage: llmp doctor [--config FILE]\n")) << message;
  }
}

struct CloseFile {
  void operator()(std::FILE* stream) const { (void)std::fclose(stream); }
};

// A version nobody saw is a failure: the output is flushed and checked.
TEST(Cli, WriteFailureFails) {
  const std::unique_ptr<std::FILE, CloseFile> full(std::fopen("/dev/full", "w"));
  ASSERT_NE(full, nullptr);
  Capture err;
  const std::vector<std::string_view> args = {"--version"};
  EXPECT_EQ(llmp::cli::Run(args, full.get(), err.stream()), llmp::cli::kExitFailure);
  EXPECT_EQ(err.text(), "llmp: cannot write to standard output\n");
}

// Whatever this host is, doctor prints a report whose summary agrees with
// its exit status. smoke.doctor checks the binary on a GB10.
TEST(Doctor, ExitStatusFollowsTheReport) {
  const Result result = RunWith({"doctor"});
  EXPECT_EQ(result.err, "");
  EXPECT_THAT(result.out, StartsWith("build\n  version: "));
  const bool clean = result.out.contains("\ndoctor: no problems, ");
  EXPECT_EQ(result.status, clean ? llmp::cli::kExitOk : llmp::cli::kExitFailure) << result.out;
  EXPECT_EQ(clean, !result.out.contains("\nproblem: ")) << result.out;
}

TEST(Doctor, WriteFailureFails) {
  const std::unique_ptr<std::FILE, CloseFile> full(std::fopen("/dev/full", "w"));
  ASSERT_NE(full, nullptr);
  Capture err;
  const std::vector<std::string_view> args = {"doctor"};
  EXPECT_EQ(llmp::cli::Run(args, full.get(), err.stream()), llmp::cli::kExitFailure);
  EXPECT_EQ(err.text(), "llmp: cannot write to standard output\n");
}

TEST(Doctor, Build) {
  const llmp::base::BuildInfo info{.version = "0.2.0-dev.7+g0123456789ab.dirty",
                                   .commit = "0123456789abcdef0123456789abcdef01234567",
                                   .modified = true,
                                   .license_profile = "core",
                                   .sdk = "aarch64-0123456789abcdef",
                                   .target = "aarch64-linux-gnu"};
  llmp::base::Report report;
  llmp::cli::DescribeBuild(info, report);
  ASSERT_EQ(report.sections.size(), 1U);
  const llmp::base::ReportSection& build = report.sections[0];
  EXPECT_EQ(build.title, "build");
  std::string text;
  for (const auto& line : build.lines) {
    text += line.key + ": " + line.value + "\n";
  }
  EXPECT_THAT(text, StartsWith("version: 0.2.0-dev.7+g0123456789ab.dirty\n"
                               "commit: 0123456789abcdef0123456789abcdef01234567 (with uncommitted "
                               "changes)\n"
                               "license profile: core\n"
                               "SDK: aarch64-0123456789abcdef\n"
                               "target: aarch64-linux-gnu\n"));
  // The test is built by the compiler that built the command.
  EXPECT_THAT(text, HasSubstr(std::format("\ncompiler: Clang {}.{}.{}\n", __clang_major__,
                                          __clang_minor__, __clang_patchlevel__)));
  EXPECT_THAT(text, HasSubstr("C++ runtime: libstdc++ from GCC 16, linked statically (D-060)\n"));
  EXPECT_TRUE(report.problems.empty());
}

TEST(Doctor, ControlCharactersAreEscaped) {
  EXPECT_EQ(llmp::cli::Printable("a\nproblem: b\t\x7f\x1b[31m"),
            "a\\x0aproblem: b\\x09\\x7f\\x1b[31m");
  EXPECT_EQ(llmp::cli::Printable("GB10 caf\xc3\xa9"), "GB10 caf\xc3\xa9");
  llmp::base::Report report;
  report.AddSection("t\n").Add("k\n", "v\nproblem: forged");
  report.warnings = {"w\nproblem: forged"};
  EXPECT_EQ(llmp::cli::DoctorText(report),
            "t\\x0a\n  k\\x0a: v\\x0aproblem: forged\n\n"
            "warning: w\\x0aproblem: forged\ndoctor: no problems, 1 warning\n");
}

// The build and host sections go out before the device probe runs, and a
// failed write stops the run.
TEST(Doctor, WritesInStages) {
  std::vector<std::string> parts;
  llmp::base::Report report;
  const llmp::cli::DoctorOptions options{.config = "/nonexistent/llmp.toml"};
  ASSERT_TRUE(llmp::cli::Doctor("/nonexistent", options, report, [&](std::string_view text) {
    parts.emplace_back(text);
    return true;
  }));
  ASSERT_EQ(parts.size(), 2U);
  EXPECT_THAT(parts[0], StartsWith("build\n"));
  EXPECT_THAT(parts[0], HasSubstr("\nhost\n"));
  EXPECT_THAT(parts[0], HasSubstr("\nRDMA\n"));
  EXPECT_THAT(parts[0], HasSubstr("\nconfiguration\n"));
  EXPECT_THAT(parts[0], Not(HasSubstr("doctor: ")));
  EXPECT_THAT(parts[1], HasSubstr("\ndoctor: "));
  EXPECT_EQ(parts[0] + parts[1], llmp::cli::DoctorText(report));

  llmp::base::Report stopped;
  int calls = 0;
  EXPECT_FALSE(llmp::cli::Doctor("/nonexistent", options, stopped, [&](std::string_view) {
    ++calls;
    return false;
  }));
  EXPECT_EQ(calls, 1);
  // build, host, RDMA, configuration (which failed): no device probe
  EXPECT_EQ(stopped.sections.size(), 4U);
}

// Scratch trees in the build tree (LLMP_TEST_SCRATCH), whose parents no
// other user shares.
class Scratch {
 public:
  Scratch() {
    const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
    const std::filesystem::path parent = base != nullptr ? base : ::testing::TempDir();
    std::error_code error;
    std::filesystem::create_directories(parent, error);
    std::string pattern = (parent / "cli-XXXXXX").string();
    if (::mkdtemp(pattern.data()) != nullptr) {
      path_ = pattern;
    } else {
      ADD_FAILURE() << "cannot create a directory from " << pattern;
    }
  }
  Scratch(const Scratch&) = delete;
  Scratch& operator=(const Scratch&) = delete;
  Scratch(Scratch&&) = delete;
  Scratch& operator=(Scratch&&) = delete;
  ~Scratch() {
    std::error_code error;
    std::filesystem::remove_all(path_, error);
  }
  const std::filesystem::path& path() const { return path_; }

 private:
  std::filesystem::path path_;
};

TEST(Doctor, ReportsTheConfigurationAndStorage) {
  const Scratch scratch;
  const std::filesystem::path config = scratch.path() / "llmp.toml";
  std::ofstream(config) << std::format("schema_version = 2\n[storage]\ndata_dir = \"{}\"\n",
                                       (scratch.path() / "data").string());
  std::filesystem::create_directories(scratch.path() / "data/models");
  llmp::base::Report report;
  llmp::cli::DescribeConfiguration({.config = config}, report);
  const std::string text = llmp::cli::DoctorText(report);
  EXPECT_THAT(text, HasSubstr("configuration\n  runtime's user: uid "));
  EXPECT_THAT(text, HasSubstr("\n  file: " + config.string() + "\n  node: standalone\n"));
  EXPECT_THAT(text,
              HasSubstr("\nstorage\n  data_dir: " + (scratch.path() / "data").string() + "\n"));
  EXPECT_THAT(text, HasSubstr("  installed: " + (scratch.path() / "data/models").string() +
                              ", owner uid "));
  EXPECT_THAT(text, HasSubstr("  spill: " + (scratch.path() / "data/spill").string() +
                              ", not created yet"));
  EXPECT_THAT(text, HasSubstr("  checkpoints: " + (scratch.path() / "data/checkpoints").string() +
                              " (job processes only; not examined)"));
}

// What the runtime starts despite (D-073 as amended on 2026-10-09) is a
// warning: a configuration file anyone can write, a spill directory others
// may read, an installed one anyone can write.
TEST(Doctor, WarnsOfOpenFilesAndRoles) {
  const Scratch scratch;
  const std::filesystem::path config = scratch.path() / "llmp.toml";
  std::ofstream(config) << std::format("schema_version = 2\n[storage]\ndata_dir = \"{}\"\n",
                                       (scratch.path() / "data").string());
  ASSERT_EQ(::chmod(config.c_str(), 0646), 0);
  std::filesystem::create_directories(scratch.path() / "data/models");
  std::filesystem::create_directories(scratch.path() / "data/spill");
  ASSERT_EQ(::chmod((scratch.path() / "data/models").c_str(), 0757), 0);
  ASSERT_EQ(::chmod((scratch.path() / "data/spill").c_str(), 0750), 0);
  llmp::base::Report report;
  llmp::cli::DescribeConfiguration({.config = config}, report);
  EXPECT_THAT(report.problems, Not(Contains(AnyOf(HasSubstr("configuration"), HasSubstr("mode")))));
  EXPECT_THAT(report.warnings, Contains(HasSubstr("configuration: " + config.string() +
                                                  " can be written by any user (mode 0646)")));
  EXPECT_THAT(report.warnings,
              Contains(HasSubstr("storage.installed (" + (scratch.path() / "data/models").string() +
                                 ") can be written by any user (mode 0757)")));
  EXPECT_THAT(report.warnings,
              Contains(HasSubstr("storage.spill (" + (scratch.path() / "data/spill").string() +
                                 ") has mode 0750, not 0700")));
}

// The kept conversations, calibration records and trace captures already on
// disk with open modes are used as found (D-105, D-103 as amended on
// 2026-10-09, D-147) and reported.
TEST(Doctor, WarnsOfOpenKeptState) {
  const Scratch scratch;
  const std::filesystem::path config = scratch.path() / "llmp.toml";
  const std::filesystem::path data = scratch.path() / "data";
  std::ofstream(config) << std::format("schema_version = 2\n[storage]\ndata_dir = \"{}\"\n",
                                       data.string());
  for (const char* made : {"models", "spill", "state"}) {
    std::filesystem::create_directories(data / made);
    ASSERT_EQ(::chmod((data / made).c_str(), made == std::string("models") ? 0755 : 0700), 0);
  }
  std::filesystem::create_directories(data / "spill/conversations/artifact");
  std::filesystem::create_directories(data / "state/calibration");
  std::filesystem::create_directories(data / "state/traces");
  ASSERT_EQ(::chmod((data / "state/traces").c_str(), 0700), 0);
  std::ofstream(data / "state/traces/trace-20261215T120000.123Z.json") << "{}";
  ASSERT_EQ(::chmod((data / "state/traces/trace-20261215T120000.123Z.json").c_str(), 0644), 0);
  ASSERT_EQ(::chmod((data / "spill/conversations").c_str(), 0700), 0);
  ASSERT_EQ(::chmod((data / "spill/conversations/artifact").c_str(), 0755), 0);
  ASSERT_EQ(::chmod((data / "state/calibration").c_str(), 0750), 0);
  std::ofstream(data / "spill/conversations/artifact/slot-0.record") << "x";
  ASSERT_EQ(::chmod((data / "spill/conversations/artifact/slot-0.record").c_str(), 0644), 0);
  llmp::base::Report report;
  llmp::cli::DescribeConfiguration({.config = config}, report);
  EXPECT_THAT(report.problems, Not(Contains(HasSubstr("kept"))));
  EXPECT_THAT(
      report.warnings,
      Contains(AllOf(HasSubstr("storage.spill: kept conversations " +
                               (data / "spill/conversations/artifact").string()),
                     HasSubstr("mode 0755, not 0700"), HasSubstr("1 file with another owner"))));
  EXPECT_THAT(report.warnings, Contains(AllOf(HasSubstr("storage.state: calibration " +
                                                        (data / "state/calibration").string()),
                                              HasSubstr("mode 0750, not 0700"))));
  EXPECT_THAT(
      report.warnings,
      Contains(AllOf(HasSubstr("storage.state: trace captures " + (data / "state/traces").string()),
                     HasSubstr("1 file with another owner, a mode other than 0600"))));
  EXPECT_THAT(report.warnings, Not(Contains(HasSubstr("spill/conversations:"))));
}

TEST(Doctor, AnInvalidConfigurationIsAProblem) {
  const Scratch scratch;
  const std::filesystem::path config = scratch.path() / "llmp.toml";
  std::ofstream(config) << "schema_version = 2\nstorage.spil = 1\n";
  llmp::base::Report report;
  llmp::cli::DescribeConfiguration({.config = config}, report);
  EXPECT_THAT(report.problems,
              ElementsAre("configuration: " + config.string() + ":2:16: unknown key storage.spil"));
  llmp::base::Report missing;
  llmp::cli::DescribeConfiguration({.config = scratch.path() / "other.toml"}, missing);
  EXPECT_THAT(missing.problems, ElementsAre(HasSubstr("other.toml: does not exist")));
}

TEST(Doctor, Text) {
  llmp::base::Report report;
  llmp::base::ReportSection& first = report.AddSection("first");
  first.Add("a", "1");
  first.Add("b c", "two words");
  report.AddSection("empty");
  EXPECT_EQ(llmp::cli::DoctorText(report),
            "first\n  a: 1\n  b c: two words\n\nempty\n\ndoctor: no problems, 0 warnings\n");
  report.problems = {"p1", "p2"};
  report.warnings = {"w1"};
  EXPECT_EQ(llmp::cli::DoctorText(report),
            "first\n  a: 1\n  b c: two words\n\nempty\n\n"
            "problem: p1\nproblem: p2\nwarning: w1\ndoctor: 2 problems, 1 warning\n");
  report.problems = {"p1"};
  report.warnings = {"w1", "w2"};
  EXPECT_THAT(llmp::cli::DoctorText(report), testing::EndsWith("doctor: 1 problem, 2 warnings\n"));
}

// What the build generated: D-062's forms, for this checkout's project(VERSION).
TEST(BuildInfo, IsThisBuild) {
  const llmp::base::BuildInfo& info = llmp::base::GetBuildInfo();
  const std::string version(info.version);
  EXPECT_THAT(version, StartsWith(LLMP_TEST_PROJECT_VERSION));
  EXPECT_THAT(version,
              MatchesRegex(R"([0-9]+\.[0-9]+\.[0-9]+(-(alpha|beta|rc)\.[0-9]+)?)"
                           R"(([-.]dev\.[0-9]+\+g[0-9a-f]{12,}(\.dirty)?|-dev\+unknown)?)"));
  if (info.commit.empty()) {
    EXPECT_THAT(version, testing::EndsWith("-dev+unknown"));
    EXPECT_FALSE(info.modified);
  } else {
    EXPECT_THAT(std::string(info.commit), MatchesRegex("[0-9a-f]{40}|[0-9a-f]{64}"));
    EXPECT_EQ(info.modified, version.ends_with(".dirty"));
  }
  EXPECT_THAT(std::string(info.license_profile), MatchesRegex(R"(core(\+[a-z0-9_-]+)*)"));
  EXPECT_FALSE(info.sdk.empty());
  EXPECT_FALSE(info.target.empty());
}

// Surface versions change only deliberately: a bump comes with a CHANGELOG
// entry and a decisions.md entry (D-062), and with this test.
TEST(SurfaceVersions, Pinned) { EXPECT_EQ(llmp::surface::kReasoningSignatureVersion, 1U); }

TEST(Cli, DrafterTargetMustBeAnIdWithinTheStore) {
  for (const std::string& id :
       {std::string("../outside"), std::string(63, 'a'), std::string(64, 'A')}) {
    const Result result =
        RunWith({"import", "absent", "--store", "/tmp/llmp-absent-store", "--target", id});
    EXPECT_EQ(result.status, llmp::cli::kExitUsage);
  }
  const std::string missing_id(64, 'a');
  const Result missing =
      RunWith({"import", "absent", "--store", "/tmp/llmp-absent-store", "--target", missing_id});
  EXPECT_EQ(missing.status, llmp::cli::kExitFailure);
  EXPECT_THAT(missing.err, HasSubstr("--target"));
}

TEST(Cli, ImportTranscodeRejectsUnknownFormat) {
  const Result bad =
      RunWith({"import", "absent", "--store", "/tmp/llmp-absent-store", "--transcode", "q8_0"});
  EXPECT_EQ(bad.status, llmp::cli::kExitUsage);
  EXPECT_THAT(bad.err, HasSubstr("--transcode"));
  const Result accepted =
      RunWith({"import", "absent", "--store", "/tmp/llmp-absent-store", "--transcode", "q4_1"});
  EXPECT_EQ(accepted.status, llmp::cli::kExitFailure);
}

TEST(Catalog, BudgetSizingJsonAndShortNameResolution) {
  const auto resolved = llmp::cli::ResolveCatalogShortName("Qwen4-35B-A3B-NVFP4");
  ASSERT_TRUE(resolved.has_value());
  EXPECT_EQ(resolved->repo, "RadixArk/Qwen4-35B-A3B-NVFP4");
  EXPECT_EQ(resolved->drafter, "qwen4-35b-a3b-dflash2");
  EXPECT_EQ(resolved->format, "NVFP4");

  const Result small = RunWith({"catalog", "--budget-gib", "16", "--json"});
  ASSERT_EQ(small.status, llmp::cli::kExitOk) << small.err;
  const auto doc = llmp::base::json::Parse(small.out);
  ASSERT_TRUE(doc.has_value()) << small.out;
  const auto models = doc->root().find("models");
  ASSERT_TRUE(models && models->is_array());
  EXPECT_GT(models->size(), 0U);
  bool saw_decision = false;
  for (std::size_t i = 0; i < models->size(); ++i) {
    const auto m = models->at(i);
    const auto vram = m.find("approx_vram_gib");
    ASSERT_TRUE(vram && vram->uint64());
    EXPECT_LE(*vram->uint64(), 16U);
    EXPECT_NE(m.find("short_name")->string(), "deepseek-v4-flash");
    if (m.find("short_name")->string() == "nemotron-decision-8b-nvfp4") {
      saw_decision = true;
    }
  }
  EXPECT_TRUE(saw_decision);

  const Result all = RunWith({"catalog", "--budget-gib", "16", "--all", "--json"});
  ASSERT_EQ(all.status, llmp::cli::kExitOk);
  EXPECT_THAT(all.out, HasSubstr("deepseek-v4-flash"));

  const Result decision_only = RunWith({"catalog", "--modality", "decision", "--json"});
  ASSERT_EQ(decision_only.status, llmp::cli::kExitOk);
  const auto ddoc = llmp::base::json::Parse(decision_only.out);
  ASSERT_TRUE(ddoc.has_value());
  const auto dmodels = ddoc->root().find("models");
  ASSERT_TRUE(dmodels && dmodels->is_array() && dmodels->size() > 0U);
  for (std::size_t i = 0; i < dmodels->size(); ++i) {
    EXPECT_EQ(dmodels->at(i).find("modality")->string(), "decision");
  }

  const Result table = RunWith({"catalog", "--budget-gib", "128"});
  ASSERT_EQ(table.status, llmp::cli::kExitOk);
  EXPECT_THAT(table.out, HasSubstr("SHORT NAME"));
  EXPECT_THAT(table.out, HasSubstr("llmp install <short-name>"));
}

TEST(HfCache, SnapshotLookupMaterializeAndEscapeRejection) {
  const Scratch scratch;
  const std::filesystem::path cache_dir = scratch.path() / "hub";
  const std::filesystem::path model_dir = cache_dir / "models--acme--demo";
  const std::string commit(40, 'a');
  const std::filesystem::path snap_dir = model_dir / "snapshots" / commit;
  const std::filesystem::path blobs_dir = model_dir / "blobs";
  std::filesystem::create_directories(snap_dir);
  std::filesystem::create_directories(blobs_dir);

  const std::string config_bytes = "{\"model_type\":\"demo\"}\n";
  const std::string weights_bytes = "fake-weights-payload";
  const std::string weights_sha =
      llmp::base::ToHex(llmp::base::Sha256().Update(weights_bytes).Finish());
  std::ofstream(blobs_dir / "cfgblob") << config_bytes;
  std::ofstream(blobs_dir / weights_sha) << weights_bytes;
  std::filesystem::create_symlink("../../blobs/cfgblob", snap_dir / "config.json");
  std::filesystem::create_symlink("../../blobs/" + weights_sha, snap_dir / "model.safetensors");
  std::filesystem::create_directories(model_dir / "refs");
  std::ofstream(model_dir / "refs" / "main") << commit << "\n";

  const auto snap = llmp::install::FindHfCacheSnapshot("acme/demo", "main", cache_dir);
  ASSERT_TRUE(snap.has_value());
  EXPECT_EQ(snap->commit, commit);
  ASSERT_EQ(snap->files.size(), 2U);
  EXPECT_EQ(snap->files[0].rel_path, "config.json");
  EXPECT_EQ(snap->files[1].rel_path, "model.safetensors");
  ASSERT_TRUE(snap->files[1].sha256.has_value());
  EXPECT_EQ(*snap->files[1].sha256, weights_sha);

  const std::filesystem::path dest = scratch.path() / "dest";
  const auto mat = llmp::install::MaterializeHfCacheSnapshot(*snap, dest);
  ASSERT_TRUE(mat.has_value()) << mat.error();
  EXPECT_EQ(mat->files_copied, 2U);
  EXPECT_EQ(mat->files_reused, 0U);
  EXPECT_FALSE(std::filesystem::is_symlink(dest / "model.safetensors"));
  EXPECT_TRUE(std::filesystem::is_regular_file(dest / "model.safetensors"));

  // Second materialize reuses existing verified copies.
  const auto mat2 = llmp::install::MaterializeHfCacheSnapshot(*snap, dest);
  ASSERT_TRUE(mat2.has_value()) << mat2.error();
  EXPECT_EQ(mat2->files_copied, 0U);
  EXPECT_EQ(mat2->files_reused, 2U);

  // Symlink escaping the repo's cache subtree must be rejected.
  const std::filesystem::path outside = scratch.path() / "outside.safetensors";
  std::ofstream(outside) << "secret";
  std::filesystem::remove(snap_dir / "model.safetensors");
  std::filesystem::create_symlink(outside, snap_dir / "model.safetensors");
  const auto escaped = llmp::install::FindHfCacheSnapshot("acme/demo", "main", cache_dir);
  EXPECT_FALSE(escaped.has_value());

  // Symlinked snapshots/<commit> escaping model_dir must be rejected.
  std::filesystem::remove(snap_dir / "model.safetensors");
  std::filesystem::create_symlink("../../blobs/" + weights_sha, snap_dir / "model.safetensors");
  const std::filesystem::path ext_snap = scratch.path() / "ext_snap";
  std::filesystem::create_directories(ext_snap);
  std::ofstream(ext_snap / "config.json") << config_bytes;
  const std::string ext_commit(40, 'c');
  std::filesystem::create_symlink(ext_snap, model_dir / "snapshots" / ext_commit);
  std::ofstream(model_dir / "refs" / "escaped") << ext_commit << "\n";
  EXPECT_FALSE(llmp::install::FindHfCacheSnapshot("acme/demo", "escaped", cache_dir).has_value());
  std::filesystem::remove(model_dir / "snapshots" / ext_commit);
  std::filesystem::remove(model_dir / "refs" / "escaped");

  // When refs/main is absent, a sole snapshot must NOT be silently picked.
  std::filesystem::remove(model_dir / "refs" / "main");
  EXPECT_FALSE(llmp::install::FindHfCacheSnapshot("acme/demo", "main", cache_dir).has_value());
}

TEST(Auth, HfTokenRefusesArgvWrites0600AndNeverEchoes) {
  const Scratch scratch;
  const std::filesystem::path tok_file = scratch.path() / "creds" / "hf_token";
  const std::string argv_secret = "hf_super_secret_argv_value";

  const Result refused = RunWith({"auth", "hf", "set", argv_secret, "--file", tok_file.c_str()});
  EXPECT_EQ(refused.status, llmp::cli::kExitUsage);
  EXPECT_THAT(refused.err, HasSubstr("refusing token on command line"));
  EXPECT_THAT(refused.err, Not(HasSubstr(argv_secret)));
  EXPECT_THAT(refused.out, Not(HasSubstr(argv_secret)));
  EXPECT_FALSE(std::filesystem::exists(tok_file));

  // Feed secret via stdin pipe.
  const std::string stdin_secret = "hf_stdin_secret_token_12345";
  int fds[2]{-1, -1};
  ASSERT_EQ(::pipe(fds), 0);
  const std::string payload = stdin_secret + "\n";
  ASSERT_EQ(::write(fds[1], payload.data(), payload.size()), static_cast<ssize_t>(payload.size()));
  ::close(fds[1]);
  const int saved_stdin = ::dup(STDIN_FILENO);
  ASSERT_GE(saved_stdin, 0);
  ASSERT_EQ(::dup2(fds[0], STDIN_FILENO), STDIN_FILENO);
  ::close(fds[0]);
  const Result saved = RunWith({"auth", "hf", "set", "--stdin", "--file", tok_file.c_str()});
  ASSERT_EQ(::dup2(saved_stdin, STDIN_FILENO), STDIN_FILENO);
  ::close(saved_stdin);

  ASSERT_EQ(saved.status, llmp::cli::kExitOk) << saved.err;
  EXPECT_THAT(saved.out, Not(HasSubstr(stdin_secret)));
  EXPECT_THAT(saved.err, Not(HasSubstr(stdin_secret)));
  struct stat st{};
  ASSERT_EQ(::stat(tok_file.c_str(), &st), 0);
  EXPECT_EQ(st.st_mode & 0777, 0600);
  struct stat new_dir_st{};
  ASSERT_EQ(::stat(tok_file.parent_path().c_str(), &new_dir_st), 0);
  EXPECT_EQ(new_dir_st.st_mode & 0777, 0700);

  // Pre-existing parent directory must NOT have its permissions changed.
  const std::filesystem::path existing_dir = scratch.path() / "existing_dir";
  std::filesystem::create_directories(existing_dir);
  ASSERT_EQ(::chmod(existing_dir.c_str(), 0755), 0);
  const std::filesystem::path existing_tok = existing_dir / "hf_token";
  {
    int fds2[2]{-1, -1};
    ASSERT_EQ(::pipe(fds2), 0);
    ASSERT_EQ(::write(fds2[1], payload.data(), payload.size()), static_cast<ssize_t>(payload.size()));
    ::close(fds2[1]);
    const int saved_in2 = ::dup(STDIN_FILENO);
    ASSERT_GE(saved_in2, 0);
    ASSERT_EQ(::dup2(fds2[0], STDIN_FILENO), STDIN_FILENO);
    ::close(fds2[0]);
    const Result saved2 = RunWith({"auth", "hf", "set", "--stdin", "--file", existing_tok.c_str()});
    ASSERT_EQ(::dup2(saved_in2, STDIN_FILENO), STDIN_FILENO);
    ::close(saved_in2);
    ASSERT_EQ(saved2.status, llmp::cli::kExitOk) << saved2.err;
  }
  struct stat ex_dir_st{};
  ASSERT_EQ(::stat(existing_dir.c_str(), &ex_dir_st), 0);
  EXPECT_EQ(ex_dir_st.st_mode & 0777, 0755);
  struct stat ex_tok_st{};
  ASSERT_EQ(::stat(existing_tok.c_str(), &ex_tok_st), 0);
  EXPECT_EQ(ex_tok_st.st_mode & 0777, 0600);

  const Result status =
      RunWith({"auth", "hf", "status", "--file", tok_file.c_str(), "--json"});
  ASSERT_EQ(status.status, llmp::cli::kExitOk);
  EXPECT_THAT(status.out, HasSubstr("\"configured\":true"));
  EXPECT_THAT(status.out, HasSubstr("\"mode\":\"0600\""));
  EXPECT_THAT(status.out, Not(HasSubstr(stdin_secret)));

  const Result cleared = RunWith({"auth", "hf", "clear", "--file", tok_file.c_str()});
  ASSERT_EQ(cleared.status, llmp::cli::kExitOk);
  EXPECT_FALSE(std::filesystem::exists(tok_file));
}

TEST(Auth, ApiKeyCreateListAndRevoke) {
  const Scratch scratch;
  const std::filesystem::path key_file = scratch.path() / "api_keys";

  const Result created = RunWith({"auth", "key", "create", "--role", "admin", "--label", "laptop",
                                  "--file", key_file.c_str(), "--json"});
  ASSERT_EQ(created.status, llmp::cli::kExitOk) << created.err;
  const auto doc = llmp::base::json::Parse(created.out);
  ASSERT_TRUE(doc.has_value()) << created.out;
  const std::string id(doc->root().find("id")->string());
  const std::string secret(doc->root().find("secret")->string());
  EXPECT_EQ(doc->root().find("role")->string(), "admin");
  EXPECT_EQ(doc->root().find("label")->string(), "laptop");
  EXPECT_THAT(secret, StartsWith("llmp_adm_"));

  const Result listed = RunWith({"auth", "key", "list", "--file", key_file.c_str(), "--json"});
  ASSERT_EQ(listed.status, llmp::cli::kExitOk) << listed.err;
  EXPECT_THAT(listed.out, HasSubstr(id));
  EXPECT_THAT(listed.out, HasSubstr("laptop"));
  EXPECT_THAT(listed.out, Not(HasSubstr(secret)));

  const Result revoked = RunWith({"auth", "key", "revoke", id, "--file", key_file.c_str()});
  ASSERT_EQ(revoked.status, llmp::cli::kExitOk) << revoked.err;

  const Result listed2 = RunWith({"auth", "key", "list", "--file", key_file.c_str(), "--json"});
  ASSERT_EQ(listed2.status, llmp::cli::kExitOk);
  EXPECT_THAT(listed2.out, HasSubstr("\"keys\":[]"));
}

TEST(ConfigCmd, ConfigCrudModelSettingsAliasesAndTailscaleStatus) {
  const Scratch scratch;
  const std::filesystem::path cfg = scratch.path() / "llmp.toml";
  const std::string art_id(64, 'b');

  ASSERT_EQ(RunWith({"config", "reset", "--config", cfg.c_str()}).status, llmp::cli::kExitOk);
  ASSERT_EQ(RunWith({"config", "set", "client.port", "8120", "--config", cfg.c_str()}).status,
            llmp::cli::kExitOk);

  const Result got =
      RunWith({"config", "get", "client.port", "--config", cfg.c_str(), "--json"});
  ASSERT_EQ(got.status, llmp::cli::kExitOk) << got.err;
  EXPECT_THAT(got.out, HasSubstr("8120"));

  // Invalid port must fail without overwriting valid config.
  EXPECT_EQ(RunWith({"config", "set", "client.port", "99999", "--config", cfg.c_str()}).status,
            llmp::cli::kExitFailure);
  EXPECT_THAT(RunWith({"config", "get", "client.port", "--config", cfg.c_str()}).out,
              HasSubstr("8120"));

  EXPECT_EQ(RunWith({"config", "check", "--config", cfg.c_str(), "--json"}).status,
            llmp::cli::kExitOk);
  EXPECT_EQ(RunWith({"config", "show", "--config", cfg.c_str(), "--json"}).status,
            llmp::cli::kExitOk);

  // Model enable/disable/set/default/alias.
  const std::string quoted_art = "\"" + art_id + "\"";
  ASSERT_EQ(RunWith({"config", "set", "models.main.artifact", quoted_art, "--config", cfg.c_str()})
                .status,
            llmp::cli::kExitOk);
  ASSERT_EQ(RunWith({"model", "disable", "main", "--config", cfg.c_str()}).status,
            llmp::cli::kExitOk);
  ASSERT_EQ(RunWith({"model", "enable", "main", "--config", cfg.c_str()}).status,
            llmp::cli::kExitOk);
  ASSERT_EQ(RunWith({"model", "set", "main", "--context", "8192", "--slots", "4", "--kv-encoding",
                     "f16", "--config", cfg.c_str()})
                .status,
            llmp::cli::kExitOk);
  ASSERT_EQ(RunWith({"model", "default", "main", "--config", cfg.c_str()}).status,
            llmp::cli::kExitOk);
  ASSERT_EQ(RunWith({"model", "alias", "set", "fast", "main", "--config", cfg.c_str()}).status,
            llmp::cli::kExitOk);

  const Result alias_ls =
      RunWith({"model", "alias", "ls", "--config", cfg.c_str(), "--json"});
  ASSERT_EQ(alias_ls.status, llmp::cli::kExitOk);
  EXPECT_THAT(alias_ls.out, HasSubstr("\"fast\":\"main\""));
  ASSERT_EQ(RunWith({"model", "alias", "rm", "fast", "--config", cfg.c_str()}).status,
            llmp::cli::kExitOk);

  EXPECT_EQ(RunWith({"config", "unset", "client.port", "--config", cfg.c_str()}).status,
            llmp::cli::kExitOk);

  const Result ts = RunWith({"config", "tailscale", "status", "--config", cfg.c_str(), "--json"});
  ASSERT_EQ(ts.status, llmp::cli::kExitOk) << ts.err;
  EXPECT_THAT(ts.out, HasSubstr("\"mode\":\"off\""));

  // Setting client.api_keys must redact the secret value from confirmation output.
  const std::string secret_key = "llmp_inf_supersecret_redacted_test";
  const Result set_key = RunWith({"config", "set", "client.api_keys",
                                  std::format("[\"{}\"]", secret_key), "--config", cfg.c_str()});
  ASSERT_EQ(set_key.status, llmp::cli::kExitOk) << set_key.err;
  EXPECT_THAT(set_key.out, Not(HasSubstr(secret_key)));
  EXPECT_THAT(set_key.out, HasSubstr("<redacted>"));
}

TEST(TlsCli, CaInstallFingerprintInlineAndUninstall) {
  const Scratch scratch;
  const std::filesystem::path state_dir = scratch.path() / "state";
  llmp::tls::LocalCa ca(state_dir);
  const std::vector<std::string> dns = {"spark.local"};
  const std::vector<std::string> ips = {"127.0.0.1"};
  const auto info = ca.Ensure(dns, ips);
  ASSERT_TRUE(info.has_value()) << info.error();
  const auto fp = llmp::tls::CertSha256FingerprintHex(ca.CaCertPem());
  ASSERT_TRUE(fp.has_value()) << fp.error();

  const std::filesystem::path cfg = scratch.path() / "llmp.toml";
  std::ofstream(cfg) << std::format("schema_version = 2\n[storage]\ndata_dir = \"{}\"\nstate = "
                                    "\"{}\"\n",
                                    (scratch.path() / "data").string(), state_dir.string());

  const Result install_all = RunWith(
      {"tls", "ca-install", "--config", cfg.c_str(), "--os", "all", "--url",
       "https://spark.local:8114"});
  ASSERT_EQ(install_all.status, llmp::cli::kExitOk) << install_all.err;
  EXPECT_THAT(install_all.out, HasSubstr(fp->colon_upper));
  EXPECT_THAT(install_all.out, HasSubstr(fp->hex_lower));
  EXPECT_THAT(install_all.out, HasSubstr("Cert:\\CurrentUser\\Root"));
  EXPECT_THAT(install_all.out, HasSubstr("login.keychain-db"));
  EXPECT_THAT(install_all.out, HasSubstr("/usr/local/share/ca-certificates/llmp-local-ca.crt"));
  EXPECT_THAT(install_all.out, HasSubstr("update-ca-certificates"));
  EXPECT_THAT(install_all.out, HasSubstr("NODE_EXTRA_CA_CERTS"));
  EXPECT_THAT(install_all.out, HasSubstr("https://spark.local:8114/.well-known/llmp-ca.pem"));
  // Verify DER X.509 certificate SHA-256 fingerprint commands (not raw PEM file hash).
  EXPECT_THAT(install_all.out,
              HasSubstr("openssl x509 -in \"$CA\" -noout -fingerprint -sha256 | sed 's/.*=//;s/://g' | tr '[:upper:]' '[:lower:]'"));
  EXPECT_THAT(install_all.out,
              HasSubstr("X509Certificate2]::new($ca)).GetCertHashString('SHA256').ToLowerInvariant()"));
  EXPECT_THAT(install_all.out, Not(HasSubstr("sha256sum")));
  EXPECT_THAT(install_all.out, Not(HasSubstr("shasum -a 256")));
  EXPECT_THAT(install_all.out, Not(HasSubstr("Get-FileHash")));

  // --inline must emit only the clean BEGIN..END CERTIFICATE block.
  const std::filesystem::path dirty_ca = scratch.path() / "dirty_ca.pem";
  std::ofstream(dirty_ca) << "# leading comment\n" << ca.CaCertPem() << "\n# trailing junk\n";
  const Result inline_linux = RunWith(
      {"tls", "ca-install", "--config", cfg.c_str(), "--ca-file", dirty_ca.c_str(),
       "--os", "linux", "--inline"});
  ASSERT_EQ(inline_linux.status, llmp::cli::kExitOk) << inline_linux.err;
  EXPECT_THAT(inline_linux.out, HasSubstr("-----BEGIN CERTIFICATE-----"));
  EXPECT_THAT(inline_linux.out, HasSubstr("-----END CERTIFICATE-----"));
  EXPECT_THAT(inline_linux.out, Not(HasSubstr("leading comment")));
  EXPECT_THAT(inline_linux.out, Not(HasSubstr("trailing junk")));
  EXPECT_THAT(inline_linux.out, Not(HasSubstr("PRIVATE KEY")));
  EXPECT_THAT(inline_linux.out, Not(HasSubstr("curl -fsSLk")));

  const Result uninstall_all =
      RunWith({"tls", "ca-install", "--config", cfg.c_str(), "--os", "all", "--uninstall"});
  ASSERT_EQ(uninstall_all.status, llmp::cli::kExitOk) << uninstall_all.err;
  EXPECT_THAT(uninstall_all.out, HasSubstr("Remove-Item"));
  EXPECT_THAT(uninstall_all.out, HasSubstr("remove-trusted-cert"));
  EXPECT_THAT(uninstall_all.out, HasSubstr("openssl x509 -in \"$CA\" -noout -fingerprint -sha256"));
  EXPECT_THAT(uninstall_all.out, Not(HasSubstr("shasum -a 256")));
  EXPECT_THAT(uninstall_all.out, HasSubstr("update-ca-certificates --fresh"));

  const Result bad_url = RunWith(
      {"tls", "ca-install", "--config", cfg.c_str(), "--url", "https://evil;rm -rf /"});
  EXPECT_EQ(bad_url.status, llmp::cli::kExitUsage);
}

TEST(ManagementCli, PruneDryRunAndOfflineLsInfo) {
  const Scratch scratch;
  const std::filesystem::path data = scratch.path() / "data";
  const std::filesystem::path store = data / "models";
  const std::filesystem::path spill = data / "spill";
  const std::string ref_id(64, '1');
  const std::string pin_id(64, '2');
  const std::string orphan_id(64, '3');

  std::filesystem::create_directories(store / ".staging");
  std::filesystem::create_directories(store / ref_id);
  std::filesystem::create_directories(store / pin_id);
  std::filesystem::create_directories(store / orphan_id);
  std::filesystem::create_directories(spill);

  std::ofstream(store / ".staging" / "partial.bin") << "staging";
  std::ofstream(store / ref_id / "spec.json") << "{\"format\":\"nvfp4\"}";
  std::ofstream(store / pin_id / ".llmp-keep") << "keep";
  std::ofstream(store / orphan_id / "blob.bin") << "orphan";
  std::ofstream(spill / "expired.spill") << "old";
  std::ofstream(spill / "fresh.spill") << "new";
  const auto old_time =
      std::filesystem::file_time_type::clock::now() - std::chrono::hours(200);
  std::filesystem::last_write_time(spill / "expired.spill", old_time);

  const std::filesystem::path cfg = scratch.path() / "llmp.toml";
  std::ofstream(cfg) << std::format(
      "schema_version = 2\n"
      "[storage]\ndata_dir = \"{}\"\n"
      "[memory]\nretention_hours = 168\n"
      "[models.primary]\nartifact = \"{}\"\n",
      data.string(), ref_id);

  const Result dry = RunWith({"prune", "--dry-run", "--json", "--config", cfg.c_str()});
  ASSERT_EQ(dry.status, llmp::cli::kExitOk) << dry.err;
  EXPECT_THAT(dry.out, HasSubstr("\"dry_run\":true"));
  EXPECT_THAT(dry.out, HasSubstr("partial.bin"));
  EXPECT_THAT(dry.out, HasSubstr(orphan_id));
  EXPECT_THAT(dry.out, HasSubstr("expired.spill"));
  EXPECT_THAT(dry.out, Not(HasSubstr(ref_id)));
  EXPECT_THAT(dry.out, Not(HasSubstr(pin_id)));
  EXPECT_THAT(dry.out, Not(HasSubstr("fresh.spill")));
  // Dry-run must leave everything on disk.
  EXPECT_TRUE(std::filesystem::exists(store / orphan_id));
  EXPECT_TRUE(std::filesystem::exists(spill / "expired.spill"));

  const Result ls =
      RunWith({"ls", "--store", store.c_str(), "--config", cfg.c_str(), "--json"});
  ASSERT_EQ(ls.status, llmp::cli::kExitOk) << ls.err;
  EXPECT_THAT(ls.out, HasSubstr("primary"));
  EXPECT_THAT(ls.out, HasSubstr(ref_id));

  const Result info =
      RunWith({"info", "primary", "--store", store.c_str(), "--config", cfg.c_str(), "--json"});
  ASSERT_EQ(info.status, llmp::cli::kExitOk) << info.err;
  EXPECT_THAT(info.out, HasSubstr("\"format\":\"nvfp4\""));
  EXPECT_THAT(info.out, HasSubstr("\"enabled\":true"));

  const Result real_prune = RunWith({"prune", "--json", "--config", cfg.c_str()});
  ASSERT_EQ(real_prune.status, llmp::cli::kExitOk) << real_prune.err;
  EXPECT_FALSE(std::filesystem::exists(store / ".staging" / "partial.bin"));
  EXPECT_FALSE(std::filesystem::exists(store / orphan_id));
  EXPECT_FALSE(std::filesystem::exists(spill / "expired.spill"));
  EXPECT_TRUE(std::filesystem::exists(store / ref_id));
  EXPECT_TRUE(std::filesystem::exists(store / pin_id));
  EXPECT_TRUE(std::filesystem::exists(spill / "fresh.spill"));
}

TEST(ManagementCli, PruneFailsClosedProtectsCompositionsStagingSymlinksAndSpillDirs) {
  const Scratch scratch;
  const std::filesystem::path data = scratch.path() / "data";
  const std::filesystem::path store = data / "models";
  const std::filesystem::path spill = data / "spill";
  const std::string comp_id(64, 'a');
  const std::string comp_child_id(64, 'b');
  const std::string orphan_id(64, 'c');

  std::filesystem::create_directories(store / comp_id);
  std::filesystem::create_directories(store / comp_child_id);
  std::filesystem::create_directories(store / orphan_id);
  std::filesystem::create_directories(spill / "conversations");
  std::filesystem::create_directories(spill / "entries");
  std::ofstream(spill / "write-budget") << "{}";
  std::ofstream(spill / "conversations" / "conv.rec") << "keep";
  std::ofstream(spill / "entries" / "slab-0.spill") << "keep";
  std::ofstream(store / "native-import.lock") << "lock";
  std::filesystem::create_directories(store / "replace-backup-123");
  std::ofstream(store / comp_id / "composition.json")
      << std::format(R"({{"id":"{}","components":[{{"artifact":"{}"}}]}})", comp_id, comp_child_id);

  // Symlinked .staging must not be followed.
  const std::filesystem::path outside_dir = scratch.path() / "outside";
  std::filesystem::create_directories(outside_dir);
  std::ofstream(outside_dir / "precious.bin") << "do-not-delete";
  std::filesystem::create_symlink(outside_dir, store / ".staging");

  const auto old_time =
      std::filesystem::file_time_type::clock::now() - std::chrono::hours(200);
  std::filesystem::last_write_time(spill / "conversations", old_time);
  std::filesystem::last_write_time(spill / "entries", old_time);
  std::filesystem::last_write_time(spill / "write-budget", old_time);

  // 1. Corrupt config must fail closed without deleting orphan_id.
  const std::filesystem::path bad_cfg = scratch.path() / "bad.toml";
  std::ofstream(bad_cfg) << "not valid = [ toml\n";
  const Result bad_res = RunWith({"prune", "--config", bad_cfg.c_str(), "--store", store.c_str(),
                                  "--spill", spill.c_str()});
  EXPECT_NE(bad_res.status, llmp::cli::kExitOk);
  EXPECT_TRUE(std::filesystem::exists(store / orphan_id));

  // 2. Missing explicit config must fail closed.
  const Result missing_res =
      RunWith({"prune", "--config", (scratch.path() / "nope.toml").c_str(), "--store",
               store.c_str(), "--spill", spill.c_str()});
  EXPECT_NE(missing_res.status, llmp::cli::kExitOk);
  EXPECT_TRUE(std::filesystem::exists(store / orphan_id));

  // 3. Valid config referencing composition protects component, skips symlinked .staging,
  //    protected store entries, and top-level spill dirs/write-budget.
  const std::filesystem::path cfg = scratch.path() / "llmp.toml";
  std::ofstream(cfg) << std::format(
      "schema_version = 2\n"
      "[storage]\ndata_dir = \"{}\"\n"
      "[memory]\nretention_hours = 168\n"
      "[models.media]\ncomposition = \"{}\"\n",
      data.string(), comp_id);
  const Result ok_res = RunWith({"prune", "--json", "--config", cfg.c_str()});
  ASSERT_EQ(ok_res.status, llmp::cli::kExitOk) << ok_res.err;
  EXPECT_FALSE(std::filesystem::exists(store / orphan_id));
  EXPECT_TRUE(std::filesystem::exists(store / comp_id));
  EXPECT_TRUE(std::filesystem::exists(store / comp_child_id));
  EXPECT_TRUE(std::filesystem::exists(outside_dir / "precious.bin"));
  EXPECT_TRUE(std::filesystem::exists(store / "native-import.lock"));
  EXPECT_TRUE(std::filesystem::exists(store / "replace-backup-123"));
  EXPECT_TRUE(std::filesystem::exists(spill / "conversations" / "conv.rec"));
  EXPECT_TRUE(std::filesystem::exists(spill / "entries" / "slab-0.spill"));
  EXPECT_TRUE(std::filesystem::exists(spill / "write-budget"));
}

}  // namespace
