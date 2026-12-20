// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The runtime module's startup steps on scratch trees, and the platform
// module's process services it relies on: the crash policy, lock files and
// readiness notification; a prefill's chunks (prefill.h); the chat route's
// watchdog and scaled deadlines on a synthetic clock (watchdog.h); and the
// start's memory guard (memory_guard.h).

#include "runtime/runtime.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "expected_error.h"
#include "platform/crash_policy.h"
#include "platform/files.h"
#include "platform/lock_file.h"
#include "platform/sd_notify.h"
#include "runtime/commands.h"
#include "runtime/intake_limits.h"
#include "runtime/memory_guard.h"
#include "runtime/model_settings.h"
#include "runtime/prefill.h"
#include "runtime/watchdog.h"

namespace {

namespace fs = std::filesystem;
using ::testing::HasSubstr;

class Scratch {
 public:
  Scratch() {
    const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
    const fs::path parent = base != nullptr ? fs::path(base) : fs::path(::testing::TempDir());
    std::error_code error;
    fs::create_directories(parent, error);
    std::string pattern = (parent / "runtime-XXXXXX").string();
    if (::mkdtemp(pattern.data()) != nullptr) {
      path_ = pattern;
      (void)::chmod(path_.c_str(), 0755);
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
    fs::remove_all(path_, error);
  }
  const fs::path& path() const { return path_; }

  // A standalone configuration whose roles live here.
  llmp::runtime::Options Options(std::string_view extra = "") const {
    const fs::path config = path_ / "llmp.toml";
    std::ofstream(config) << std::format("schema_version = 2\n{}[storage]\ndata_dir = \"{}\"\n",
                                         extra, (path_ / "data").string());
    return {.config = config, .config_given = true, .anchor = path_ / "enrollment", .help = false};
  }

 private:
  fs::path path_;
};

// Start()'s log, and its exit status if it refused.
struct Outcome {
  std::string log;
  int status = -1;  // -1: started
};

Outcome StartWith(const llmp::runtime::Options& options) {
  char* buffer = nullptr;
  std::size_t size = 0;
  std::FILE* log = ::open_memstream(&buffer, &size);
  Outcome outcome;
  {
    auto started = llmp::runtime::Start(options, log);
    if (!started) {
      outcome.status = started.error();
    }
  }
  (void)std::fclose(log);
  outcome.log.assign(buffer, size);
  std::free(buffer);  // NOLINT(cppcoreguidelines-no-malloc)
  return outcome;
}

TEST(RuntimeArguments, Parse) {
  const std::vector<std::string_view> args = {"--config", "a.toml", "--anchor", "/x/anchor"};
  auto options = llmp::runtime::ParseArguments(args);
  ASSERT_TRUE(options.has_value()) << options.error();
  EXPECT_EQ(options->config, "a.toml");
  EXPECT_TRUE(options->config_given);
  EXPECT_EQ(options->anchor, "/x/anchor");
  auto defaults = llmp::runtime::ParseArguments({});
  ASSERT_TRUE(defaults.has_value());
  EXPECT_EQ(defaults->config, "/etc/llmp/llmp.toml");
  EXPECT_FALSE(defaults->config_given);
  EXPECT_EQ(defaults->anchor, "/var/lib/llmp/enrollment");
  for (const std::vector<std::string_view>& bad :
       {std::vector<std::string_view>{"--config"}, {"--anchor", ""}, {"serve"}}) {
    EXPECT_FALSE(llmp::runtime::ParseArguments(bad).has_value());
  }
  EXPECT_EQ(defaults->command.command, llmp::runtime::Command::kService);
}

TEST(RuntimeArguments, DebugPlansIsExplicitForServiceAndServingCommands) {
  const auto plain = llmp::runtime::ParseArguments({});
  ASSERT_TRUE(plain);
  EXPECT_FALSE(plain->command.serving.debug_plans);
  for (const std::vector<std::string_view>& args :
       {std::vector<std::string_view>{"--debug-plans"},
        {"--debug-plans", "chat", "--turn", "m", "secret prompt"},
        {"chat", "--debug-plans", "--turn", "m", "secret prompt"},
        {"swap-table", "--debug-plans"}}) {
    const auto parsed = llmp::runtime::ParseArguments(args);
    ASSERT_TRUE(parsed) << llmp::test_support::Failed(parsed).value_or("");
    EXPECT_TRUE(parsed->command.serving.debug_plans);
  }
}

// The serving commands (D-096): everything after the command's name is its.
TEST(RuntimeArguments, Commands) {
  using llmp::runtime::Command;
  const std::vector<std::string_view> chat = {
      "--config",      "a.toml", "chat",   "--max-tokens", "32",   "--ignore-stop",
      "--turn",        "ds",     "Hi",     "--turn",       "qwen", "--plain here stays text",
      "--image-noise", "n.bf16", "--plain"};
  auto options = llmp::runtime::ParseArguments(chat);
  ASSERT_TRUE(options.has_value()) << options.error();
  EXPECT_EQ(options->config, "a.toml");
  EXPECT_EQ(options->command.command, Command::kChat);
  EXPECT_EQ(options->command.chat.max_tokens, 32U);
  EXPECT_TRUE(options->command.chat.ignore_stop);
  EXPECT_FALSE(options->command.chat.fresh);
  ASSERT_EQ(options->command.chat.turns.size(), 2U);
  EXPECT_EQ(options->command.chat.turns[0].model, "ds");
  EXPECT_EQ(options->command.chat.turns[1].text, "--plain here stays text");
  EXPECT_TRUE(options->command.serving.plain);
  EXPECT_EQ(options->command.serving.image_noise, "n.bf16");

  const std::vector<std::string_view> table = {
      "swap-table", "--pairs",        "a:b,b:a", "--context-text", "t.md",  "--cycles",
      "1",          "--zero-context", "off",     "--report",       "r.json"};
  options = llmp::runtime::ParseArguments(table);
  ASSERT_TRUE(options.has_value()) << options.error();
  EXPECT_EQ(options->command.command, Command::kSwapTable);
  ASSERT_EQ(options->command.table.pairs.size(), 2U);
  EXPECT_EQ(options->command.table.pairs[1].first, "b");
  EXPECT_EQ(options->command.table.cycles, 1U);
  EXPECT_FALSE(options->command.table.zero_context);
  EXPECT_EQ(options->command.table.context_tokens, 8192U);
  EXPECT_EQ(options->command.serving.report, "r.json");

  options = llmp::runtime::ParseArguments(
      std::array<std::string_view, 3>{"swap-table", "--context-tokens", "1048576"});
  ASSERT_TRUE(options.has_value()) << options.error();
  EXPECT_EQ(options->command.table.context_tokens, 1048576U);

  // No generic context cap (D-102): the model's usable context decides.
  options = llmp::runtime::ParseArguments(
      std::array<std::string_view, 3>{"swap-table", "--context-tokens", "4294967295"});
  ASSERT_TRUE(options.has_value()) << options.error();
  EXPECT_EQ(options->command.table.context_tokens, 4294967295U);

  // The settings listing (D-103): --json only.
  options = llmp::runtime::ParseArguments(std::array<std::string_view, 1>{"settings"});
  ASSERT_TRUE(options.has_value()) << options.error();
  EXPECT_EQ(options->command.command, Command::kSettings);
  EXPECT_FALSE(options->command.json);
  options = llmp::runtime::ParseArguments(
      std::array<std::string_view, 4>{"--config", "a.toml", "settings", "--json"});
  ASSERT_TRUE(options.has_value()) << options.error();
  EXPECT_EQ(options->command.command, Command::kSettings);
  EXPECT_TRUE(options->command.json);
  EXPECT_FALSE(llmp::runtime::ParseArguments(std::array<std::string_view, 2>{"settings", "--plain"})
                   .has_value());

  const std::string long_image_prompt(llmp::runtime::kMaxImagePromptBytes + 1, 'x');
  const std::string upper_sha(64, 'A');  // hex, but not as the table prints it
  for (const std::vector<std::string_view>& bad : {
           std::vector<std::string_view>{"chat"},  // no turn
           {"chat", "--turn", "ds"},
           {"chat", "--turn", "ds", ""},
           {"chat", "--image-prompt", long_image_prompt, "--turn", "ds", "Hi"},
           {"chat", "--max-tokens", "0", "--turn", "ds", "Hi"},
           {"chat", "--max-tokens", "4294967296", "--turn", "ds", "Hi"},
           {"chat", "--cycles", "1", "--turn", "ds", "Hi"},  // swap-table's
           {"swap-table", "--turn", "ds", "Hi"},             // chat's
           {"swap-table", "--pairs", "a:a"},
           {"swap-table", "--pairs", "a"},
           {"swap-table", "--pairs", ""},
           {"swap-table", "--cycles", "9"},
           {"swap-table", "--cycles", "0"},
           {"swap-table", "--context-tokens", "4294967296"},
           {"swap-table", "--context-tokens", "31"},
           {"swap-table", "--image-expect", upper_sha},
           {"swap-table", "--zero-context", "yes"},
           {"swap-table", "--image-expect", "abc"},
           {"swap-table", "--report"},
       }) {
    EXPECT_FALSE(llmp::runtime::ParseArguments(bad).has_value()) << bad.front();
  }
  // Turns, a turn's text and --max-tokens have no caps of their own
  // (D-102): the command line bounds them, and the model's context
  // --max-tokens when each turn runs.
  const std::string long_text(std::size_t{256} << 10U, 'x');
  std::vector<std::string_view> many = {"chat", "--max-tokens", "4294967295"};
  for (std::size_t i = 0; i < 100; ++i) {
    many.insert(many.end(), {"--turn", "ds", i == 0 ? std::string_view(long_text) : "Hi"});
  }
  options = llmp::runtime::ParseArguments(many);
  ASSERT_TRUE(options.has_value()) << options.error();
  EXPECT_EQ(options->command.chat.turns.size(), 100U);
  EXPECT_EQ(options->command.chat.turns.front().text.size(), long_text.size());
  EXPECT_EQ(options->command.chat.max_tokens, 4294967295U);
  std::vector<std::string_view> pairs = {"swap-table", "--pairs"};
  std::string list;
  for (int i = 0; i < 100; ++i) {
    list += std::format("{}a{}:b{}", i == 0 ? "" : ",", i, i);
  }
  pairs.emplace_back(list);
  options = llmp::runtime::ParseArguments(pairs);
  ASSERT_TRUE(options.has_value()) << options.error();
  EXPECT_EQ(options->command.table.pairs.size(), 100U);
}

// A host without a GPU this build targets (or, as in the workstation
// presets' tests, without the driver: they load its stub) refuses at the
// platform step; the CPU-only build, a Spark and a targeted discrete GPU
// (D-082) get to readiness.
TEST(RuntimeStart, CreatesItsRolesAndTakesTheLock) {
  const Scratch scratch;
  const Outcome outcome = StartWith(scratch.Options());
  EXPECT_THAT(outcome.log,
              HasSubstr("storage: installed " + (scratch.path() / "data/models").string()));
  EXPECT_TRUE(fs::is_regular_file(scratch.path() / "data/spill/.llmp-spill"));
  EXPECT_TRUE(fs::is_regular_file(scratch.path() / "enrollment.lock"));
  if (outcome.status != -1) {
    EXPECT_EQ(outcome.status, llmp::runtime::kExitHostNotReady);
    EXPECT_THAT(outcome.log, HasSubstr("refusing to start: this host cannot run this build now"));
  }
}

TEST(RuntimeStart, RefusesWhileTheAnchorExists) {
  const Scratch scratch;
  const auto options = scratch.Options();
  std::ofstream(options.anchor) << "anchor";
  const Outcome outcome = StartWith(options);
  EXPECT_EQ(outcome.status, llmp::runtime::kExitRefused);
  EXPECT_THAT(outcome.log,
              HasSubstr("the enrollment anchor " + options.anchor.string() + " exists"));
  EXPECT_FALSE(fs::exists(scratch.path() / "data"));
}

TEST(RuntimeStart, RefusesAnInvalidOrMemberConfiguration) {
  const Scratch scratch;
  Outcome outcome = StartWith(scratch.Options("bogus = 1\n"));
  EXPECT_EQ(outcome.status, llmp::runtime::kExitRefused);
  EXPECT_THAT(outcome.log, HasSubstr(":2:9: unknown key bogus"));
  outcome = StartWith(scratch.Options(
      "cluster_file = \"/etc/llmp/cluster.toml\"\nnode_id = "
      "\"af564a6b-8b4e-4528-8140-e50b92b40002\"\n"
      "credentials.ca_file = \"/c/ca.pem\"\ncredentials.certificate_file = \"/c/n.pem\"\n"
      "credentials.private_key_file = \"/c/k.pem\"\ncontrol.port = 7443\n"));
  EXPECT_EQ(outcome.status, llmp::runtime::kExitRefused);
  EXPECT_THAT(outcome.log, HasSubstr("a cluster member's, and this build has no cluster support"));
  llmp::runtime::Options missing = scratch.Options();
  missing.config = scratch.path() / "missing.toml";
  outcome = StartWith(missing);
  EXPECT_EQ(outcome.status, llmp::runtime::kExitRefused);
  EXPECT_THAT(outcome.log, HasSubstr("missing.toml: does not exist"));
}

TEST(RuntimeStart, OneRuntimePerNode) {
  const Scratch scratch;
  const auto options = scratch.Options();
  fs::path lock_path = options.anchor;
  lock_path += ".lock";
  auto held = llmp::platform::LockFile::Acquire(lock_path);
  ASSERT_TRUE(held.has_value()) << held.error();
  const Outcome outcome = StartWith(options);
  EXPECT_EQ(outcome.status, llmp::runtime::kExitRefused);
  EXPECT_THAT(outcome.log, HasSubstr("enrollment.lock is locked: another process holds it"));
  EXPECT_FALSE(fs::exists(scratch.path() / "data"));
}

// Created 0600; an existing one is used whatever its mode, through a link
// too (D-073 as amended on 2026-10-09); only a regular file.
TEST(LockFile, CreatesPrivateAndTakesWhatExists) {
  const Scratch scratch;
  {
    auto created = llmp::platform::LockFile::Acquire(scratch.path() / "new.lock");
    ASSERT_TRUE(created.has_value()) << created.error();
    struct stat status{};
    ASSERT_EQ(::stat((scratch.path() / "new.lock").c_str(), &status), 0);
    EXPECT_EQ(status.st_mode & 07777U, 0600U);
  }
  std::ofstream(scratch.path() / "open.lock") << "";
  ASSERT_EQ(::chmod((scratch.path() / "open.lock").c_str(), 0644), 0);
  auto lock = llmp::platform::LockFile::Acquire(scratch.path() / "open.lock");
  EXPECT_TRUE(lock.has_value()) << lock.error();
  fs::create_symlink(scratch.path() / "open.lock", scratch.path() / "link.lock");
  auto through = llmp::platform::LockFile::Acquire(scratch.path() / "link.lock");
  ASSERT_FALSE(through.has_value());  // the same file, whose lock is held
  EXPECT_THAT(through.error(), HasSubstr("is locked"));
  fs::create_directory(scratch.path() / "dir.lock");
  lock = llmp::platform::LockFile::Acquire(scratch.path() / "dir.lock");
  ASSERT_FALSE(lock.has_value());
  // A FIFO, or a link to one, is refused without being opened (an open
  // for writing would otherwise wait for a reader or have effects).
  ASSERT_EQ(::mkfifo((scratch.path() / "fifo.lock").c_str(), 0600), 0);
  fs::create_symlink(scratch.path() / "fifo.lock", scratch.path() / "to-fifo.lock");
  for (const char* name : {"fifo.lock", "to-fifo.lock"}) {
    lock = llmp::platform::LockFile::Acquire(scratch.path() / name);
    ASSERT_FALSE(lock.has_value()) << name;
    EXPECT_THAT(lock.error(), HasSubstr("is not a regular file"));
  }
  // Through a link to nothing, its target is created, empty and private;
  // an existing file's bytes are left as they were.
  fs::create_symlink(scratch.path() / "target.lock", scratch.path() / "dangling.lock");
  {
    auto created = llmp::platform::LockFile::Acquire(scratch.path() / "dangling.lock");
    ASSERT_TRUE(created.has_value()) << created.error();
    EXPECT_EQ(fs::file_size(scratch.path() / "target.lock"), 0U);
  }
  std::ofstream(scratch.path() / "kept.lock") << "precious";
  {
    auto kept = llmp::platform::LockFile::Acquire(scratch.path() / "kept.lock");
    ASSERT_TRUE(kept.has_value()) << kept.error();
  }
  EXPECT_EQ(fs::file_size(scratch.path() / "kept.lock"), 8U);
  // Released with its last descriptor.
  {
    auto first = llmp::platform::LockFile::Acquire(scratch.path() / "a.lock");
    ASSERT_TRUE(first.has_value()) << first.error();
  }
  EXPECT_TRUE(llmp::platform::LockFile::Acquire(scratch.path() / "a.lock").has_value());
  // One the runtime cannot write (read-only here; another user's alike) is
  // used as found, warned about elsewhere, never refused: flock needs no
  // write access. Its lock still excludes a second holder.
  std::ofstream(scratch.path() / "read-only.lock") << "";
  ASSERT_EQ(::chmod((scratch.path() / "read-only.lock").c_str(), 0400), 0);
  {
    auto held = llmp::platform::LockFile::Acquire(scratch.path() / "read-only.lock");
    ASSERT_TRUE(held.has_value()) << held.error();
    auto again = llmp::platform::LockFile::Acquire(scratch.path() / "read-only.lock");
    ASSERT_FALSE(again.has_value());
    EXPECT_THAT(again.error(), HasSubstr("is locked"));
  }
  ASSERT_EQ(::chmod((scratch.path() / "read-only.lock").c_str(), 0600), 0);
}

// Runs body in a child with the crash policy installed; returns its wait
// status.
template <typename Body>
int CrashChild(Body body) {
  (void)std::fflush(nullptr);
  const pid_t child = ::fork();
  if (child == 0) {
    if (!llmp::platform::InstallCrashPolicy("crash-test")) {
      ::_exit(99);
    }
    body();
    ::_exit(98);
  }
  int status = 0;
  EXPECT_EQ(::waitpid(child, &status, 0), child);
  return status;
}

// D-014: a crash never becomes a core dump. The process ends with an exit
// status, so the kernel never starts one, whatever core_pattern says.
TEST(CrashPolicy, FatalSignalsExitWithoutACoreDump) {
  for (const int signal : {SIGABRT, SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGQUIT, SIGSYS, SIGTRAP}) {
    const int status = CrashChild([signal] { (void)std::raise(signal); });
    EXPECT_TRUE(WIFEXITED(status)) << signal << ": wait status " << status;
    EXPECT_EQ(WEXITSTATUS(status), llmp::platform::kFatalSignalExitBase + signal) << signal;
  }
  const int aborted = CrashChild([] { std::abort(); });
  EXPECT_TRUE(WIFEXITED(aborted));
  EXPECT_EQ(WEXITSTATUS(aborted), llmp::platform::kFatalSignalExitBase + SIGABRT);
}

TEST(CrashPolicy, StackOverflowStillExits) {
  const int status = CrashChild([] {
    // Recurses until the stack runs out; the flag keeps the compiler from
    // proving it never ends.
    struct Recurse {
      static int Deeper(int depth, const volatile bool& go_on) {
        std::array<volatile char, 4096> frame{};
        frame[0] = static_cast<char>(depth);
        return go_on ? Deeper(depth + 1, go_on) + frame[0] : 0;
      }
    };
    static volatile bool go_on = true;
    (void)Recurse::Deeper(0, go_on);
  });
  EXPECT_TRUE(WIFEXITED(status)) << "wait status " << status;
  EXPECT_EQ(WEXITSTATUS(status), llmp::platform::kFatalSignalExitBase + SIGSEGV);
}

// A thread that installs its own signal stack is covered too.
TEST(CrashPolicy, AThreadsStackOverflowStillExits) {
  const int status = CrashChild([] {
    std::thread worker([] {
      if (!llmp::platform::InstallThreadSignalStack()) {
        ::_exit(97);
      }
      struct Recurse {
        static int Deeper(int depth, const volatile bool& go_on) {
          std::array<volatile char, 4096> frame{};
          frame[0] = static_cast<char>(depth);
          return go_on ? Deeper(depth + 1, go_on) + frame[0] : 0;
        }
      };
      static volatile bool go_on = true;
      (void)Recurse::Deeper(0, go_on);
    });
    worker.join();
  });
  EXPECT_TRUE(WIFEXITED(status)) << "wait status " << status;
  EXPECT_EQ(WEXITSTATUS(status), llmp::platform::kFatalSignalExitBase + SIGSEGV);
}

// A stack the thread already has is kept, so a sanitizer that unmaps its
// own stack when the thread ends finds it there (RE-051); a thread with none
// gets one.
TEST(CrashPolicy, AThreadKeepsTheSignalStackItHas) {
  const int status = CrashChild([] {
    std::thread worker([] {
      alignas(16) static std::array<std::byte, std::size_t{64} * 1024> theirs{};
      stack_t none{};
      none.ss_flags = SS_DISABLE;
      stack_t given{};
      given.ss_sp = theirs.data();
      given.ss_size = theirs.size();
      stack_t after_none{};
      stack_t after_given{};
      // The child ends with _exit, before any sanitizer's thread teardown
      // could unmap these stacks.
      const bool ok =
          ::sigaltstack(&none, nullptr) == 0 && llmp::platform::InstallThreadSignalStack() &&
          ::sigaltstack(nullptr, &after_none) == 0 && (after_none.ss_flags & SS_DISABLE) == 0 &&
          ::sigaltstack(&given, nullptr) == 0 && llmp::platform::InstallThreadSignalStack() &&
          ::sigaltstack(nullptr, &after_given) == 0;
      ::_exit(ok && after_given.ss_sp == theirs.data() && after_none.ss_sp != theirs.data() ? 0
                                                                                            : 1);
    });
    worker.join();
  });
  ASSERT_TRUE(WIFEXITED(status)) << "wait status " << status;
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

TEST(CrashPolicy, MarkingTwiceIsFine) {
  const int status = CrashChild([] {
    ::_exit(llmp::platform::MarkNonDumpable() && llmp::platform::MarkNonDumpable() ? 0 : 1);
  });
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

TEST(CrashPolicy, MarksTheProcessNonDumpable) {
  const int status = CrashChild([] {
    auto filter = llmp::platform::ReadFirstLine("/proc/self/coredump_filter");
    const bool filtered = filter && std::strtoul(filter->c_str(), nullptr, 16) == 0;
    ::_exit(::prctl(PR_GET_DUMPABLE) == 0 && filtered ? 0 : 1);
  });
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

TEST(NotifyServiceManager, SendsToTheSocket) {
  const Scratch scratch;
  const fs::path socket_path = scratch.path() / "notify";
  const int fd = ::socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0);
  ASSERT_GE(fd, 0);
  sockaddr_un address{};
  address.sun_family = AF_UNIX;
  if (socket_path.string().size() >= sizeof(address.sun_path)) {
    (void)::close(fd);
    GTEST_SKIP() << "the scratch path is too long for a socket";
  }
  (void)socket_path.string().copy(address.sun_path, sizeof(address.sun_path) - 1);
  ASSERT_EQ(::bind(fd, reinterpret_cast<const sockaddr*>(&address), sizeof(address)), 0);  // NOLINT
  ASSERT_EQ(::setenv("NOTIFY_SOCKET", socket_path.c_str(), 1), 0);  // NOLINT(concurrency-mt-unsafe)
  auto sent = llmp::platform::NotifyServiceManager("READY=1");
  (void)::unsetenv("NOTIFY_SOCKET");  // NOLINT(concurrency-mt-unsafe)
  ASSERT_TRUE(sent.has_value()) << sent.error();
  EXPECT_TRUE(*sent);
  std::array<char, 64> received{};
  const ssize_t got = ::recv(fd, received.data(), received.size(), MSG_DONTWAIT);
  (void)::close(fd);
  EXPECT_EQ(std::string_view(received.data(), got > 0 ? static_cast<std::size_t>(got) : 0),
            "READY=1");
  auto unset = llmp::platform::NotifyServiceManager("READY=1");
  ASSERT_TRUE(unset.has_value());
  EXPECT_FALSE(*unset);
}

// A prefill's chunk (runtime/prefill.h): the configured or default rows,
// capped by the model and below the context.
TEST(PrefillChunk, TakesTheConfiguredOrDefaultRowsWithinTheModelAndContext) {
  using llmp::runtime::PrefillChunkRows;
  EXPECT_EQ(PrefillChunkRows(8704, std::nullopt, 2048, 8192), 2048U);
  EXPECT_EQ(PrefillChunkRows(8704, 4096U, 2048, 8192), 4096U);
  EXPECT_EQ(PrefillChunkRows(8704, 65536U, 2048, 8192), 8192U);  // the model's most
  EXPECT_EQ(PrefillChunkRows(1048576, std::nullopt, 2048, 4029), 2048U);
  // DeepSeek's default at its 1M ceiling: the model's 4,029, in whole tiles.
  EXPECT_EQ(PrefillChunkRows(1048576, std::nullopt, 4096, 4029), 4024U);
  EXPECT_EQ(PrefillChunkRows(262144, std::nullopt, 4096, 8192), 4096U);
  // The minimum context: a chunk below it, whatever the default.
  EXPECT_EQ(PrefillChunkRows(512, std::nullopt, 2048, 512), 504U);  // whole tiles
  EXPECT_EQ(PrefillChunkRows(512, std::nullopt, 2048, 384), 384U);
  EXPECT_EQ(PrefillChunkRows(512, 512U, 512, 512), 504U);
  EXPECT_EQ(PrefillChunkRows(8704, 1500U, 512, 8192), 1496U);
  EXPECT_EQ(PrefillChunkRows(8704, 5U, 512, 8192), 5U);
  EXPECT_EQ(PrefillChunkRows(2, std::nullopt, 512, 2), 1U);
  EXPECT_EQ(PrefillChunkRows(1, std::nullopt, 512, 1), 0U);
  EXPECT_EQ(PrefillChunkRows(0, std::nullopt, 512, 0), 0U);
  EXPECT_EQ(PrefillChunkRows(8704, std::nullopt, 512, 0), 0U);  // the model allows none
}

// The chunks run in order, in rows of at most the chunk, and `go_on` asked
// before each (with its rows) stops the loop between chunks, never inside
// one.
TEST(PrefillChunk, RunsChunksUntilToldToStop) {
  using llmp::runtime::RunPrefillChunks;
  std::vector<std::pair<std::uint32_t, std::uint32_t>> ran;
  const auto chunk = [&](std::uint32_t at, std::uint32_t rows) -> std::expected<void, std::string> {
    ran.emplace_back(at, rows);
    return {};
  };
  auto whole = RunPrefillChunks(100, 1300, 512, chunk, {});
  ASSERT_TRUE(whole.has_value()) << whole.error();
  EXPECT_EQ(ran, (std::vector<std::pair<std::uint32_t, std::uint32_t>>{
                     {100, 512}, {612, 512}, {1124, 176}}));
  EXPECT_EQ(whole->end, 1300U);
  EXPECT_EQ(whole->chunks, 3U);
  EXPECT_FALSE(whole->stopped);
  EXPECT_GE(whole->longest, 0.0);

  // Told to stop before the third chunk: the first two ran, and the end is
  // where they reached (what the state then holds).
  ran.clear();
  std::vector<std::uint32_t> asked;
  auto stopped = RunPrefillChunks(0, 1300, 512, chunk, [&](std::uint32_t rows) {
    asked.push_back(rows);
    return asked.size() < 3;
  });
  ASSERT_TRUE(stopped.has_value());
  EXPECT_EQ(asked, (std::vector<std::uint32_t>{512, 512, 276}));
  EXPECT_EQ(ran.size(), 2U);
  EXPECT_EQ(stopped->end, 1024U);
  EXPECT_EQ(stopped->chunks, 2U);
  EXPECT_TRUE(stopped->stopped);

  // Told before the first: nothing runs.
  ran.clear();
  auto none = RunPrefillChunks(40, 1300, 512, chunk, [](std::uint32_t) { return false; });
  ASSERT_TRUE(none.has_value());
  EXPECT_TRUE(ran.empty());
  EXPECT_EQ(none->end, 40U);
  EXPECT_TRUE(none->stopped);

  // Resumed from where it stopped, the chunks fall where an unstopped
  // prefill's would.
  ran.clear();
  auto resumed =
      RunPrefillChunks(stopped->end, 1300, 512, chunk, [](std::uint32_t) { return true; });
  ASSERT_TRUE(resumed.has_value());
  EXPECT_EQ(ran, (std::vector<std::pair<std::uint32_t, std::uint32_t>>{{1024, 276}}));
  EXPECT_FALSE(resumed->stopped);

  // Nothing to run is not a chunk.
  EXPECT_EQ(RunPrefillChunks(7, 7, 512, chunk, {})->chunks, 0U);
}

// Wide chunks take up to `rows` without splitting off a 1..7-token tail chunk
// (attention causal/sparse masks pad to 16/32 rows).
TEST(PrefillChunk, WideChunksRunWithoutTailSplit) {
  using llmp::runtime::RunPrefillChunks;
  std::vector<std::pair<std::uint32_t, std::uint32_t>> ran;
  const auto chunk = [&](std::uint32_t at, std::uint32_t rows) -> std::expected<void, std::string> {
    ran.emplace_back(at, rows);
    return {};
  };
  std::vector<std::uint32_t> asked;  // go_on hears the rows each chunk runs
  ASSERT_TRUE(RunPrefillChunks(0, 1500, 2048, chunk, [&](std::uint32_t rows) {
                asked.push_back(rows);
                return true;
              }).has_value());
  EXPECT_EQ(ran, (std::vector<std::pair<std::uint32_t, std::uint32_t>>{{0, 1500}}));
  EXPECT_EQ(asked, (std::vector<std::uint32_t>{1500}));
  ran.clear();
  ASSERT_TRUE(RunPrefillChunks(0, 1030, 2048, chunk, {}).has_value());
  EXPECT_EQ(ran, (std::vector<std::pair<std::uint32_t, std::uint32_t>>{{0, 1030}}));
  ran.clear();
  ASSERT_TRUE(RunPrefillChunks(0, 1040, 2048, chunk, {}).has_value());
  EXPECT_EQ(ran, (std::vector<std::pair<std::uint32_t, std::uint32_t>>{{0, 1040}}));
  ran.clear();
  ASSERT_TRUE(RunPrefillChunks(0, 8140, 8192, chunk, {}).has_value());
  EXPECT_EQ(ran, (std::vector<std::pair<std::uint32_t, std::uint32_t>>{{0, 8140}}));
  ran.clear();
  ASSERT_TRUE(RunPrefillChunks(0, 11685, 8192, chunk, {}).has_value());
  EXPECT_EQ(ran, (std::vector<std::pair<std::uint32_t, std::uint32_t>>{{0, 8192}, {8192, 3493}}));
  ran.clear();
  ASSERT_TRUE(RunPrefillChunks(3, 4100, 2048, chunk, {}).has_value());
  EXPECT_EQ(ran, (std::vector<std::pair<std::uint32_t, std::uint32_t>>{
                     {3, 2048}, {2051, 2048}, {4099, 1}}));
  // Under 1,024 rows a chunk is whatever is left.
  ran.clear();
  ASSERT_TRUE(RunPrefillChunks(0, 1023, 2048, chunk, {}).has_value());
  EXPECT_EQ(ran, (std::vector<std::pair<std::uint32_t, std::uint32_t>>{{0, 1023}}));
}

TEST(PrefillChunk, AFailedChunkIsTheError) {
  using llmp::runtime::RunPrefillChunks;
  int calls = 0;
  auto failed =
      RunPrefillChunks(0, 2048, 512,
                       [&](std::uint32_t at, std::uint32_t) -> std::expected<void, std::string> {
                         ++calls;
                         if (at == 1024) {
                           return std::unexpected("the device faulted");
                         }
                         return {};
                       },
                       {});
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(calls, 3);
  EXPECT_THAT(failed.error(), HasSubstr("the chunk at 1024: the device faulted"));
  EXPECT_FALSE(RunPrefillChunks(
                   0, 10, 0, [](auto, auto) -> std::expected<void, std::string> { return {}; }, {})
                   .has_value());
}

// ---------------------------------------------------------------- the watchdog

using llmp::runtime::Allowance;
using llmp::runtime::ExpectedSeconds;
using llmp::runtime::Floors;
using llmp::runtime::Phase;
using llmp::runtime::ScaledDeadline;
using llmp::runtime::WatchClock;
using llmp::runtime::Watchdog;
using std::chrono::milliseconds;
using std::chrono::minutes;
using std::chrono::seconds;

// A unit's expected time at the floors, and its allowance: the stall time
// plus three times that.
TEST(Watchdog, AllowsEachUnitItsExpectedTime) {
  const Floors floors{.prefill = 100, .decode = 5};
  EXPECT_DOUBLE_EQ(ExpectedSeconds(Phase::kPrefill, 2048, floors), 20.48);
  EXPECT_DOUBLE_EQ(ExpectedSeconds(Phase::kDecode, 10, floors), 2.0);
  EXPECT_DOUBLE_EQ(ExpectedSeconds(Phase::kSwap, 100'000'000'000ULL, floors), 100.0);
  EXPECT_DOUBLE_EQ(ExpectedSeconds(Phase::kStarting, 5, floors), 0.0);
  EXPECT_EQ(Allowance(seconds(120), 0), seconds(120));
  EXPECT_EQ(Allowance(seconds(120), 20.48), milliseconds(120'000 + 61'440));
  EXPECT_EQ(Allowance(seconds(120), -1), seconds(120));
  EXPECT_LE(Allowance(seconds(120), 1e30), std::chrono::hours(24 * 30));  // saturates
  // A floor of 0 (never configured: the bounds start at 1) counts as 1.
  EXPECT_DOUBLE_EQ(ExpectedSeconds(Phase::kPrefill, 7, Floors{.prefill = 0, .decode = 0}), 7.0);
}

// A non-streaming deadline: min(cap, stall + 3 × (swap + prompt + completion
// at the floors)). DeepSeek's 128K prompt at the default floors fits well
// inside the default cap; a completion as long as the context is capped.
TEST(Watchdog, ScalesANonStreamingDeadlineToItsWork) {
  const Floors floors;  // 100 and 5 tokens a second
  EXPECT_EQ(ScaledDeadline(seconds(120), seconds(14400), floors, 0, 131072, 4096),
            milliseconds(120'000 + (3 * (1'310'720 + 819'200))));
  EXPECT_EQ(ScaledDeadline(seconds(120), seconds(14400), floors, 0, 1000, 262144), seconds(14400));
  EXPECT_EQ(ScaledDeadline(seconds(120), seconds(14400), floors, 50'000'000'000ULL, 100, 10),
            milliseconds(120'000 + (3 * (50'000 + 1'000 + 2'000))));
  EXPECT_EQ(ScaledDeadline(seconds(30), seconds(60), floors, 0, 100'000, 0), seconds(60));
}

// Beats keep a request alive however long it runs: two hours of synthetic
// time (twelve times the old fixed 600 s deadline) with a chunk every
// minute never trips a 120 s stall.
TEST(Watchdog, ProgressKeepsALongRequestAlive) {
  auto now = WatchClock::time_point{} + std::chrono::hours(1);
  Watchdog dog(seconds(120), now);
  EXPECT_FALSE(dog.Check(now + std::chrono::hours(5)));  // idle: nothing watched
  EXPECT_FALSE(dog.due().has_value());
  EXPECT_FALSE(dog.Beat(Phase::kStarting, 0, now));
  for (int i = 0; i < 120; ++i) {
    now += minutes(1);
    EXPECT_FALSE(dog.Check(now)) << i;
    EXPECT_FALSE(dog.Beat(Phase::kPrefill, 0.5, now));
  }
  EXPECT_TRUE(dog.health().healthy);
  EXPECT_EQ(dog.health().stalls, 0U);
  EXPECT_EQ(dog.health().phase, Phase::kPrefill);
  EXPECT_EQ(dog.health().last_progress, now);
  EXPECT_FALSE(dog.Idle(now));
  EXPECT_FALSE(dog.due().has_value());
}

// No beat within the allowance is a stall, noticed once: the backend is
// unhealthy until its next beat, which recovers it.
TEST(Watchdog, AStallMarksTheBackendUnhealthyUntilItsNextBeat) {
  const auto start = WatchClock::time_point{} + std::chrono::hours(1);
  Watchdog dog(seconds(120), start);
  (void)dog.Beat(Phase::kDecode, 0, start);
  EXPECT_EQ(dog.due(), std::optional(start + seconds(120)));
  EXPECT_FALSE(dog.Check(start + seconds(119)));
  EXPECT_TRUE(dog.Check(start + seconds(120)));
  EXPECT_FALSE(dog.health().healthy);
  EXPECT_EQ(dog.health().stalls, 1U);
  EXPECT_EQ(dog.health().stalled_at, start + seconds(120));
  EXPECT_EQ(dog.health().phase, Phase::kDecode);  // where it hung
  EXPECT_EQ(dog.health().last_progress, start);
  EXPECT_FALSE(dog.Check(start + seconds(500)));  // once a stall
  EXPECT_FALSE(dog.due().has_value());
  EXPECT_TRUE(dog.Beat(Phase::kDecode, 0, start + seconds(600)));  // recovered
  EXPECT_TRUE(dog.health().healthy);
  EXPECT_FALSE(dog.Beat(Phase::kDecode, 0, start + seconds(601)));
  // A unit declared long is allowed its expected time: a 2,048-row chunk
  // at 100 tokens a second, 120 s + 3 × 20.48 s.
  const auto at = start + seconds(700);
  (void)dog.Beat(Phase::kPrefill, ExpectedSeconds(Phase::kPrefill, 2048, Floors{}), at);
  EXPECT_FALSE(dog.Check(at + seconds(181)));
  EXPECT_TRUE(dog.Check(at + seconds(182)));
  EXPECT_EQ(dog.health().stalls, 2U);
  EXPECT_TRUE(dog.Idle(at + seconds(300)));  // the request ended: recovered, idle
  EXPECT_FALSE(dog.Check(at + seconds(9000)));
}

// A request waiting for its client to read (backpressure, D-102) is not
// the backend stalling: nothing is watched while paused, however long.
TEST(Watchdog, APauseForAClientIsNotAStall) {
  const auto start = WatchClock::time_point{} + std::chrono::hours(1);
  Watchdog dog(seconds(120), start);
  (void)dog.Beat(Phase::kDecode, 0, start);
  EXPECT_FALSE(dog.Beat(Phase::kPaused, 0, start + seconds(10)));
  EXPECT_FALSE(dog.due().has_value());
  EXPECT_FALSE(dog.Check(start + std::chrono::hours(48)));
  EXPECT_TRUE(dog.health().healthy);
  EXPECT_EQ(dog.health().phase, Phase::kPaused);
  EXPECT_EQ(llmp::runtime::PhaseName(Phase::kPaused), "waiting for a client to read");
  // Resumed, the unit is watched again.
  const auto resumed = start + std::chrono::hours(48);
  (void)dog.Beat(Phase::kDecode, 0, resumed);
  EXPECT_FALSE(dog.Check(resumed + seconds(119)));
  EXPECT_TRUE(dog.Check(resumed + seconds(120)));
}

// The request memory (intake_limits.h, D-102): a 256 MiB floor set apart,
// growing within the budget to the floor and the state room (or [client]
// request_memory_bytes); a body a sixteenth of that and at most the largest
// context's bytes; a stream's unread output a sixty-fourth of the floor,
// 1 to 64 MiB. [client] replaces each.
TEST(IntakeLimits, FollowTheRequestMemoryUnlessConfigured) {
  using llmp::runtime::ContextBodyBytes;
  using llmp::runtime::DeriveIntakeLimits;
  using llmp::runtime::RequestFloor;
  constexpr std::uint64_t kMiB = std::uint64_t{1} << 20U;
  constexpr std::uint64_t kGiB = std::uint64_t{1} << 30U;
  EXPECT_EQ(RequestFloor({}), 256 * kMiB);
  llmp::config::ClientConfig capped;
  capped.request_memory_bytes = 64 * kMiB;
  EXPECT_EQ(RequestFloor(capped), 64 * kMiB);
  // About a Spark's beside DeepSeek V4 Flash: ~15 GiB of state room.
  const auto l = DeriveIntakeLimits(256 * kMiB, 16 * kGiB, 0, {});
  EXPECT_EQ(l.request_floor, 256 * kMiB);
  EXPECT_EQ(l.request_capacity, 16 * kGiB);
  EXPECT_EQ(l.max_body, kGiB);  // was 16 MiB
  EXPECT_EQ(l.stream_buffer, 4 * kMiB);
  // The largest context's bytes bound a body too: a 4,096-token model's
  // prompt of 16-byte tokens, escaped, is under 2 MiB.
  const std::uint64_t context = ContextBodyBytes(4096, 16);
  EXPECT_EQ(context, (std::uint64_t{4096} * 96) + kMiB);
  EXPECT_EQ(DeriveIntakeLimits(256 * kMiB, 16 * kGiB, context, {}).max_body, context);
  // DeepSeek V4 at 300,000 tokens of up to 128 bytes: its 221 MiB.
  EXPECT_EQ(DeriveIntakeLimits(256 * kMiB, 16 * kGiB, ContextBodyBytes(300'000, 128), {}).max_body,
            ContextBodyBytes(300'000, 128));
  // Unknown room: the nominal gigabyte; a huge one, the parser's ceiling.
  const auto nominal = DeriveIntakeLimits(256 * kMiB, 0, 0, {});
  EXPECT_EQ(nominal.request_capacity, kGiB);
  EXPECT_EQ(nominal.max_body, 64 * kMiB);
  const auto huge = DeriveIntakeLimits(256 * kMiB, std::uint64_t{1} << 40U, 0, {});
  EXPECT_EQ(huge.max_body, llmp::config::kMaxBodyCeiling);
  // Configured values replace the derived ones; request_memory_bytes caps
  // the capacity and, smaller than it, the floor.
  llmp::config::ClientConfig client;
  client.max_body_bytes = kGiB;
  client.stream_buffer_bytes = 4096;
  client.request_memory_bytes = 2 * kGiB;
  const auto set = DeriveIntakeLimits(256 * kMiB, 16 * kGiB, 0, client);
  EXPECT_EQ(set.request_capacity, 2 * kGiB);
  EXPECT_EQ(set.max_body, kGiB);
  EXPECT_EQ(set.stream_buffer, 4096U);
  const auto small = DeriveIntakeLimits(RequestFloor(capped), 16 * kGiB, 0, capped);
  EXPECT_EQ(small.request_floor, 64 * kMiB);
  EXPECT_EQ(small.request_capacity, 64 * kMiB);
  EXPECT_EQ(small.max_body, 4 * kMiB);
  EXPECT_EQ(small.stream_buffer, kMiB);
}

// The pool grows past its floor through the driver's grower: the driver's
// own charges ask it at once; others' are refused and wanted, and the
// driver grows to them between units (Settle), or counts a denial; the
// grant is given back toward what is used. Memory already built is
// charged past the grant (Force), and waits.
TEST(IntakeLimits, TheRequestMemoryGrowsThroughTheDriver) {
  using llmp::runtime::MemoryCharge;
  constexpr std::uint64_t kMiB = std::uint64_t{1} << 20U;
  llmp::runtime::RequestMemory pool(8 * kMiB, 64 * kMiB);
  EXPECT_FALSE(pool.grows());  // no driver yet
  std::uint64_t held = 8 * kMiB;
  bool allow = true;
  pool.SetDriver(
      std::this_thread::get_id(),
      [&](std::uint64_t to) {
        if (to > held && !allow) {
          return false;
        }
        held = to;
        return true;
      },
      4 * kMiB, std::chrono::seconds(10));
  EXPECT_TRUE(pool.grows());
  // The driver's charge grows the grant at once, in 2 MiB steps.
  MemoryCharge driver;
  EXPECT_TRUE(driver.Add(pool, 9 * kMiB));
  EXPECT_EQ(pool.grant(), 10 * kMiB);
  EXPECT_EQ(held, 10 * kMiB);
  // Another thread's charge is refused and wanted; Settle grows to it.
  bool other = true;
  std::thread([&] { other = pool.TryCharge(20 * kMiB); }).join();
  EXPECT_FALSE(other);
  std::uint64_t epoch = pool.epoch();
  pool.Settle();
  EXPECT_EQ(pool.grant(), 34 * kMiB);  // 29 wanted, 4 slack, rounded
  EXPECT_GT(pool.epoch(), epoch);      // its waiters try again
  std::thread([&] { other = pool.TryCharge(20 * kMiB); }).join();
  EXPECT_TRUE(other);
  // A release alone tells no waiter; a Settle that finds what was wanted
  // fits now does.
  std::thread([&] { other = pool.TryCharge(10 * kMiB); }).join();
  EXPECT_FALSE(other);  // 39 of 34
  epoch = pool.epoch();
  pool.Release(5 * kMiB);
  EXPECT_EQ(pool.epoch(), epoch);
  pool.Settle();
  EXPECT_GT(pool.epoch(), epoch);
  EXPECT_EQ(pool.grant(), 34 * kMiB);  // no growth: it fits
  pool.Force(5 * kMiB);                // as it was
  // Past the capacity: refused, never wanted.
  std::thread([&] { other = pool.TryCharge(64 * kMiB); }).join();
  EXPECT_FALSE(other);
  // A denial: the grower cannot take more.
  allow = false;
  std::thread([&] { other = pool.TryCharge(10 * kMiB); }).join();
  EXPECT_FALSE(other);
  const std::uint64_t denials = pool.denials();
  pool.Settle();
  EXPECT_EQ(pool.denials(), denials + 1);
  EXPECT_EQ(pool.grant(), 34 * kMiB);
  // Released, the grant is given back toward what is used (the floor), but
  // only once nothing has wanted more for a while: not under a request
  // growing in steps.
  pool.Release(20 * kMiB);
  driver.Reset();
  pool.Settle();
  EXPECT_EQ(pool.grant(), 34 * kMiB);
  pool.Settle(4 * kMiB, std::chrono::milliseconds(0));
  EXPECT_EQ(pool.grant(), 8 * kMiB);
  EXPECT_EQ(held, 8 * kMiB);
  // Forced past the grant: charged, and later charges wait.
  MemoryCharge built;
  built.Force(pool, 12 * kMiB);
  EXPECT_EQ(pool.used(), 12 * kMiB);
  EXPECT_FALSE(pool.TryChargeGranted(1));
  allow = true;
  pool.Settle(0, std::chrono::seconds(10));
  EXPECT_EQ(pool.grant(), 14 * kMiB);  // the byte that waited too, rounded
  built.Reset();
  EXPECT_EQ(pool.used(), 0U);
}

// The pool's accounting: charges fit or are refused whole, and release.
TEST(IntakeLimits, TheRequestMemoryChargesAndReleases) {
  using llmp::runtime::MemoryCharge;
  llmp::runtime::RequestMemory pool(1000);
  {
    MemoryCharge a;
    EXPECT_TRUE(a.Add(pool, 600));
    EXPECT_TRUE(a.Add(pool, 300));
    EXPECT_EQ(a.bytes(), 900U);
    MemoryCharge b;
    EXPECT_FALSE(b.Add(pool, 101));  // nothing charged
    EXPECT_EQ(pool.used(), 900U);
    EXPECT_TRUE(b.Add(pool, 100));
    MemoryCharge moved = std::move(b);
    EXPECT_EQ(pool.used(), 1000U);
    EXPECT_FALSE(pool.TryCharge(1));
  }
  EXPECT_EQ(pool.used(), 0U);
  EXPECT_FALSE(pool.TryCharge(1001));
}

// A rendering's most: what a prompt that fits the context could occupy
// (context × longest token, four times under NFC), at least 1 MiB;
// connections: the open-file limit less the runtime's own.
TEST(IntakeLimits, RenderingAndConnectionsFollowTheirResources) {
  using llmp::runtime::ConnectionsFor;
  using llmp::runtime::RenderBytes;
  constexpr std::uint64_t kMiB = std::uint64_t{1} << 20U;
  EXPECT_EQ(RenderBytes(262'144, 128, false), 32 * kMiB);  // DeepSeek V4
  EXPECT_EQ(RenderBytes(262'144, 128, true), 128 * kMiB);  // NFC: four times
  EXPECT_EQ(RenderBytes(512, 16, false), kMiB);            // the floor
  EXPECT_EQ(RenderBytes(0xFFFF'FFFFU, 1024, true), std::uint64_t{0xFFFF'FFFFU} * 4096);
  EXPECT_EQ(ConnectionsFor(524'288), 524'288U - 256);
  EXPECT_EQ(ConnectionsFor(1024), 768U);
  EXPECT_EQ(ConnectionsFor(100), 16U);
}

TEST(MemoryGuard, DiagnosticCapPreservesPhysicalAndRequiredFootprintBounds) {
  using llmp::runtime::CheckDiagnosticBudgetCap;
  constexpr std::uint64_t kGiB = std::uint64_t{1} << 30U;
  const llmp::runtime::MemoryGuard guard{
      .largest = 100 * kGiB, .available = 120 * kGiB, .fixed = 4 * kGiB};
  EXPECT_FALSE(llmp::runtime::ServingOptions{}.diagnostic_budget_cap_bytes.has_value());
  EXPECT_TRUE(CheckDiagnosticBudgetCap(guard, 110 * kGiB, 108 * kGiB, kGiB));
  EXPECT_TRUE(CheckDiagnosticBudgetCap(guard, 110 * kGiB, 105 * kGiB, kGiB));
  EXPECT_FALSE(CheckDiagnosticBudgetCap(guard, 110 * kGiB, 110 * kGiB + 1, kGiB));
  EXPECT_FALSE(CheckDiagnosticBudgetCap(guard, 110 * kGiB, 105 * kGiB - 1, kGiB));
  EXPECT_FALSE(CheckDiagnosticBudgetCap(guard, 110 * kGiB, 3 * kGiB, 0));
  EXPECT_FALSE(CheckDiagnosticBudgetCap({}, 110 * kGiB, 108 * kGiB, 0));
  auto overflow = guard;
  overflow.fixed = ~std::uint64_t{0};
  EXPECT_FALSE(CheckDiagnosticBudgetCap(overflow, ~std::uint64_t{0}, ~std::uint64_t{0}, kGiB));
}

// The request memory's floor is set apart beside the margin: the guard
// counts it, and only it (what passes it is charged inside the budget).
TEST(MemoryGuard, CountsTheRequestMemoryFloor) {
  using llmp::runtime::CheckMemoryGuard;
  using llmp::runtime::GuardReserve;
  using llmp::runtime::kRequestMemoryFloor;
  using llmp::runtime::kUncountedMargin;
  constexpr std::uint64_t kGiB = std::uint64_t{1} << 30U;
  const std::uint64_t weights = 90 * kGiB;
  const std::uint64_t exact = weights + kGiB + kUncountedMargin + kRequestMemoryFloor;
  const llmp::runtime::MemoryGuard guard{
      .largest = weights, .host_inputs = kGiB, .available = exact, .requests = kRequestMemoryFloor};
  EXPECT_TRUE(CheckMemoryGuard(guard).has_value());
  EXPECT_EQ(GuardReserve(guard), kGiB + kRequestMemoryFloor + kUncountedMargin);
  auto short_by_one = guard;
  short_by_one.available = exact - 1;
  const auto refused = CheckMemoryGuard(short_by_one);
  ASSERT_FALSE(refused.has_value());
  EXPECT_THAT(refused.error(), HasSubstr("request_memory_bytes"));
}

// The start's memory guard (memory_guard.h): the largest model's weights,
// the host-built chunk inputs and a 6 GiB margin against what is available.
TEST(MemoryGuard, CountsTheWeightsTheHostInputsAndTheMargin) {
  using llmp::runtime::CheckMemoryGuard;
  using llmp::runtime::kUncountedMargin;
  constexpr std::uint64_t kGiB = std::uint64_t{1} << 30U;
  EXPECT_EQ(kUncountedMargin, 6 * kGiB);
  // DeepSeek's 90.3 GiB of weights, 1 GiB of host inputs: 97.3 GiB needed.
  const std::uint64_t weights = (903 * kGiB) / 10;
  EXPECT_TRUE(CheckMemoryGuard({.largest = weights, .host_inputs = kGiB, .available = 100 * kGiB})
                  .has_value());
  // Exactly enough fits; a byte less does not.
  const std::uint64_t exact = weights + kGiB + kUncountedMargin;
  EXPECT_TRUE(
      CheckMemoryGuard({.largest = weights, .host_inputs = kGiB, .available = exact}).has_value());
  const auto short_by_one = CheckMemoryGuard(
      {.largest = weights, .host_inputs = kGiB, .available = exact - 1, .fixed = 12 * kGiB});
  ASSERT_FALSE(short_by_one.has_value());
  EXPECT_THAT(short_by_one.error(), HasSubstr("host-built chunk inputs (1.0 GiB)"));
  EXPECT_THAT(short_by_one.error(), HasSubstr("6 GiB margin"));
  EXPECT_THAT(short_by_one.error(), HasSubstr("fixed memory (12.0 GiB)"));
  // The host inputs count: what fits without them does not with them.
  const std::uint64_t without = weights + kUncountedMargin;
  EXPECT_TRUE(
      CheckMemoryGuard({.largest = weights, .host_inputs = 0, .available = without}).has_value());
  EXPECT_FALSE(CheckMemoryGuard({.largest = weights, .host_inputs = 3 * kGiB, .available = without})
                   .has_value());
  // The old 4 GiB margin's fit is refused now.
  EXPECT_FALSE(
      CheckMemoryGuard({.largest = weights, .available = weights + (4 * kGiB)}).has_value());
  // Terms past what is available are refused, never wrapped; an unknown
  // availability (0) passes.
  EXPECT_FALSE(
      CheckMemoryGuard(
          {.largest = ~std::uint64_t{0}, .host_inputs = ~std::uint64_t{0}, .available = 100 * kGiB})
          .has_value());
  EXPECT_TRUE(
      CheckMemoryGuard({.largest = weights, .host_inputs = kGiB, .available = 0}).has_value());
}

// The most plans one step of a model holds at once (Served::
// plan_floor_bytes) is set apart beside the margin, never taken from it.
TEST(MemoryGuard, CountsThePlansBesideTheMargin) {
  using llmp::runtime::CheckMemoryGuard;
  using llmp::runtime::GuardReserve;
  using llmp::runtime::kUncountedMargin;
  constexpr std::uint64_t kGiB = std::uint64_t{1} << 30U;
  const std::uint64_t weights = (903 * kGiB) / 10;
  const std::uint64_t plans = (3 * kGiB) / 2;
  const std::uint64_t exact = weights + kGiB + plans + kUncountedMargin;
  EXPECT_TRUE(CheckMemoryGuard(
                  {.largest = weights, .host_inputs = kGiB, .plans = plans, .available = exact})
                  .has_value());
  const auto short_by_one = CheckMemoryGuard(
      {.largest = weights, .host_inputs = kGiB, .plans = plans, .available = exact - 1});
  ASSERT_FALSE(short_by_one.has_value());
  EXPECT_THAT(short_by_one.error(), HasSubstr("a model step's plans (1.5 GiB)"));
  // What fits with the margin alone does not with the plans beside it.
  EXPECT_TRUE(
      CheckMemoryGuard({.largest = weights, .available = weights + kUncountedMargin}).has_value());
  EXPECT_FALSE(
      CheckMemoryGuard({.largest = weights, .plans = 1, .available = weights + kUncountedMargin})
          .has_value());
  EXPECT_FALSE(
      CheckMemoryGuard({.largest = weights, .plans = ~std::uint64_t{0}, .available = 100 * kGiB})
          .has_value());
  // The reserve the budget leaves out: host inputs, plans and the margin.
  EXPECT_EQ(GuardReserve({.host_inputs = kGiB, .plans = plans}), kGiB + plans + kUncountedMargin);
}

// One model is resident at a time and the shared workspace pages with it
// (engine/paged_node.h MapWorkspace): the guard sizes the largest of each
// model's weights plus its own workspace, never the largest weights beside
// another model's larger workspace. M3's table on `spark` (2026-10-16):
// DeepSeek V4 with DSpark beside Qwen3.8 with MTP at four slots.
TEST(MemoryGuard, SizesTheLargestActiveFootprintNotTheLargestOfEach) {
  using llmp::runtime::ActiveFootprint;
  using llmp::runtime::CheckMemoryGuard;
  using llmp::runtime::GuardReserve;
  constexpr std::uint64_t kExtent = std::uint64_t{2} << 20U;
  constexpr std::uint64_t kMost = ~std::uint64_t{0};
  // Each region in whole extents, at least one; saturating.
  EXPECT_EQ(ActiveFootprint(0, 0, 0), 2 * kExtent);
  EXPECT_EQ(ActiveFootprint(7, 1, kExtent), 7 + (2 * kExtent));
  EXPECT_EQ(ActiveFootprint(0, kExtent + 1, 0), 3 * kExtent);
  EXPECT_EQ(ActiveFootprint(kMost, 1, 1), kMost);
  EXPECT_EQ(ActiveFootprint(0, kMost, kMost), kMost);
  const std::uint64_t deepseek_weights = 107843944448, deepseek_activations = 2833252352,
                      deepseek_pool = 222298112;
  const std::uint64_t qwen_weights = 76902563840, qwen_activations = 8644460544,
                      qwen_pool = 222298112;
  const std::uint64_t deepseek =
      ActiveFootprint(deepseek_weights, deepseek_activations, deepseek_pool);
  const std::uint64_t qwen = ActiveFootprint(qwen_weights, qwen_activations, qwen_pool);
  EXPECT_EQ(deepseek, deepseek_weights + deepseek_activations + deepseek_pool);
  const std::uint64_t largest = std::max(deepseek, qwen);
  EXPECT_EQ(largest, deepseek);
  // What the guard sized before: DeepSeek's weights beside Qwen's workspace.
  const std::uint64_t of_each = deepseek_weights + qwen_activations + qwen_pool;
  EXPECT_GT(of_each - largest, std::uint64_t{5} << 30U);
  llmp::runtime::MemoryGuard guard{.largest = largest,
                                   .host_inputs = 107772672,
                                   .plans = 155377216,
                                   .fixed = 6 * (std::uint64_t{1} << 30U),
                                   .requests = 268435456};
  guard.available = largest + GuardReserve(guard);
  EXPECT_TRUE(CheckMemoryGuard(guard).has_value());
  // A refusal still comes when the active footprint itself does not fit.
  auto short_by_one = guard;
  short_by_one.available -= 1;
  const auto refused = CheckMemoryGuard(short_by_one);
  ASSERT_FALSE(refused.has_value());
  EXPECT_THAT(refused.error(), HasSubstr("the largest model's weights and workspace"));
  auto of_each_guard = guard;
  of_each_guard.largest = of_each;
  EXPECT_FALSE(CheckMemoryGuard(of_each_guard).has_value());
}

TEST(StartupHostAllowanceTest, ParserLoanIsIndependentOfMutableFileSizes) {
  using llmp::runtime::StartupBootstrapBytes;
  auto one = StartupBootstrapBytes(1);
  auto two = StartupBootstrapBytes(2);
  ASSERT_TRUE(one);
  ASSERT_TRUE(two);
  EXPECT_GT(*one, 0U);
  EXPECT_GE(*two, *one);
  EXPECT_EQ(*one % (2U << 20U), 0U);
  EXPECT_FALSE(StartupBootstrapBytes(0));
  EXPECT_FALSE(StartupBootstrapBytes(UINT64_MAX));
  EXPECT_FALSE(StartupBootstrapBytes(1, UINT64_MAX));
  auto configured = StartupBootstrapBytes(1, 2U << 20U);
  ASSERT_TRUE(configured);
  EXPECT_GT(*configured, *one);
}

TEST(StartupHostAllowanceTest, ChatReaderInventoryAndWeakProofCoverRealReaderStorage) {
  namespace rt = llmp::runtime;
  namespace cat = llmp::catalog;
  auto reader = rt::ChatReaderBytes();
  auto bootstrap = rt::StartupBootstrapBytes(1);
  ASSERT_TRUE(reader);
  ASSERT_TRUE(bootstrap);
  EXPECT_GT(*bootstrap, *reader);
  EXPECT_EQ(*reader % (2ULL << 20U), 0U);
  // Sparse HF config IDs and GGUF string arrays allocate output tables even
  // when source text is small. This is separate from serialized JSON storage.
  EXPECT_GT(*reader, (1ULL << 24U) * 64);
  cat::Catalog catalog;
  const auto domain = catalog.AddDomain("chat");
  const auto other = catalog.AddDomain("other");
  constexpr auto available = 128ULL << 30U;
  constexpr auto cap = 32ULL << 30U;
  EXPECT_FALSE(rt::StartupArtifactPayment::Admit(catalog, domain, *reader, *reader - 1, available));
  auto retained = rt::StartupArtifactPayment::Admit(catalog, domain, *reader, cap, available);
  ASSERT_TRUE(retained);
  EXPECT_FALSE((*retained)->reader_loan().Covers(catalog, domain, *reader));
  retained->reset();
  rt::StartupReaderLoan stale;
  {
    auto owner = rt::StartupArtifactPayment::AdmitReader(catalog, domain, *reader, cap, available);
    ASSERT_TRUE(owner);
    stale = (*owner)->reader_loan();
    EXPECT_TRUE(stale.Covers(catalog, domain, *reader));
    EXPECT_FALSE(stale.Covers(catalog, other, *reader));
    EXPECT_FALSE(stale.Covers(catalog, domain, (*owner)->bytes() + 1));
    cat::Catalog foreign;
    const auto foreign_domain = foreign.AddDomain("chat");
    EXPECT_FALSE(stale.Covers(foreign, foreign_domain, *reader));
  }
  EXPECT_FALSE(stale.Covers(catalog, domain, *reader));
  EXPECT_EQ(catalog.OccupancyOf(domain).Total().value(), 0U);
}

TEST(StartupHostAllowanceTest, RefusesBeforeNodeOrMetadataEffects) {
  using llmp::runtime::CheckStartupHostAllowance;
  constexpr std::uint64_t gib = std::uint64_t{1} << 30U;
  EXPECT_TRUE(CheckStartupHostAllowance(3 * gib, 110 * gib, 116 * gib));
  EXPECT_FALSE(CheckStartupHostAllowance(3 * gib, 110 * gib, 0));
  EXPECT_FALSE(CheckStartupHostAllowance(3 * gib, 110 * gib, 116 * gib - 1));
  EXPECT_FALSE(CheckStartupHostAllowance(3 * gib + 1, 110 * gib, 128 * gib));
  EXPECT_FALSE(CheckStartupHostAllowance(111 * gib, 110 * gib, 128 * gib));
  EXPECT_FALSE(CheckStartupHostAllowance(3 * gib, 0, 128 * gib));
  EXPECT_FALSE(CheckStartupHostAllowance(2 * gib, ~std::uint64_t{0}, ~std::uint64_t{0}));
}

TEST(StartupHostAllowanceTest, PendingArtifactPaymentsRespectLiveBudgetAndReleaseOnFailure) {
  namespace cat = llmp::catalog;
  using llmp::runtime::StartupArtifactPayment;
  constexpr std::uint64_t extent = 2ULL << 20U;
  constexpr std::uint64_t available = 128ULL << 30U;
  cat::Catalog catalog;
  const auto domain = catalog.AddDomain("startup");
  const auto occupancy = [&] { return catalog.OccupancyOf(domain).Total().value(); };
  EXPECT_FALSE(StartupArtifactPayment::Admit(catalog, domain, 0, extent, available));
  EXPECT_FALSE(StartupArtifactPayment::Admit(catalog, domain, UINT64_MAX, extent, available));
  EXPECT_FALSE(StartupArtifactPayment::Admit(catalog, domain, 1, extent - 1, available));
  EXPECT_FALSE(StartupArtifactPayment::Admit(catalog, domain, 1, extent, 0));
  EXPECT_EQ(occupancy(), 0U);
  {
    auto first = StartupArtifactPayment::Admit(catalog, domain, 1, 2 * extent, available);
    ASSERT_TRUE(first);
    EXPECT_EQ((*first)->bytes(), extent);
    EXPECT_EQ(occupancy(), extent);
    {
      auto second = StartupArtifactPayment::Admit(catalog, domain, 1, 2 * extent, available);
      ASSERT_TRUE(second);
      EXPECT_EQ(occupancy(), 2 * extent);
      EXPECT_FALSE(StartupArtifactPayment::Admit(catalog, domain, 1, 2 * extent, available));
      EXPECT_EQ(occupancy(), 2 * extent);  // failed admission changed no held payment
    }
    EXPECT_EQ(occupancy(), extent);
    auto transferred = std::move(*first);
    first->reset();
    EXPECT_EQ(occupancy(), extent);  // transfer does not repay a still-live owner
  }
  EXPECT_EQ(occupancy(), 0U);
}

TEST(StartupHostAllowanceTest, OrdinaryBudgetComesFromMeasuredMemory) {
  using llmp::runtime::OrdinaryStartupBudget;
  constexpr std::uint64_t gib = std::uint64_t{1} << 30U;
  constexpr std::uint64_t extent = std::uint64_t{2} << 20U;
  auto budget = OrdinaryStartupBudget(2, 116 * gib + extent + 5);
  ASSERT_TRUE(budget) << budget.error();
  EXPECT_EQ(budget->cap, 110 * gib + extent);  // the margin left, whole extents
  EXPECT_EQ(budget->parser_loan, *llmp::runtime::StartupBootstrapBytes(2));
  EXPECT_FALSE(OrdinaryStartupBudget(1, 0));  // unknown availability
  EXPECT_FALSE(OrdinaryStartupBudget(1, llmp::runtime::kUncountedMargin));
  EXPECT_FALSE(OrdinaryStartupBudget(1, llmp::runtime::kUncountedMargin + extent - 1));
  EXPECT_FALSE(OrdinaryStartupBudget(0, 116 * gib));
  EXPECT_EQ(llmp::runtime::MeasuredStartupCeiling(0), 0U);
  EXPECT_EQ(llmp::runtime::MeasuredStartupCeiling(llmp::runtime::kUncountedMargin + extent),
            extent);
}

}  // namespace

TEST(TokenStorage, GrowthFundsBothAllocationsAndRefusalChangesNothing) {
  using namespace llmp::runtime;
  RequestMemory memory(48);
  MemoryCharge charge;
  std::vector<std::int32_t> tokens;
  ASSERT_TRUE(ReserveTokenStorage(tokens, charge, memory, 4));
  tokens.assign({1, 2, 3, 4});
  EXPECT_EQ(charge.bytes(), tokens.capacity() * sizeof(std::int32_t));
  EXPECT_FALSE(ReserveTokenStorage(tokens, charge, memory, 9));
  EXPECT_EQ(tokens, (std::vector<std::int32_t>{1, 2, 3, 4}));
  EXPECT_EQ(memory.used(), 16U);
  ASSERT_TRUE(ReserveTokenStorage(tokens, charge, memory, 8));
  EXPECT_EQ(charge.bytes(), tokens.capacity() * sizeof(std::int32_t));
  EXPECT_EQ(memory.used(), 32U);
  tokens.clear();
  EXPECT_EQ(memory.used(), 32U);  // capacity remains owned until retirement
  ReleaseTokenStorage(tokens, charge);
  EXPECT_EQ(tokens.capacity(), 0U);
  EXPECT_EQ(memory.used(), 0U);
}

TEST(TokenStorage, OwnershipTransfersWithTheStorage) {
  using namespace llmp::runtime;
  RequestMemory memory(64);
  MemoryCharge first_charge;
  std::vector<std::int32_t> first;
  ASSERT_TRUE(ReserveTokenStorage(first, first_charge, memory, 8));
  first.assign(8, 1);
  MemoryCharge second_charge = std::move(first_charge);
  std::vector<std::int32_t> second = std::move(first);
  EXPECT_EQ(first_charge.bytes(), 0U);
  EXPECT_EQ(second_charge.bytes(), second.capacity() * sizeof(std::int32_t));
  EXPECT_EQ(memory.used(), 32U);
  ReleaseTokenStorage(second, second_charge);
  EXPECT_EQ(memory.used(), 0U);
}

TEST(TokenStorage, ExactGrowthRecomputesAfterNestedReclaimAndShrinksImmediately) {
  using namespace llmp::runtime;
  RequestMemory memory(0, 1024, true);
  std::uint64_t held = 0;
  MemoryCharge idle_charge;
  std::vector<std::int32_t> idle;
  unsigned reclaimed = 0;
  memory.SetDriver(std::this_thread::get_id(), [&](std::uint64_t incoming) {
    if (memory.used() + incoming > 64 && reclaimed == 0) {
      ++reclaimed;
      ReleaseTokenStorage(idle, idle_charge);
      memory.Settle();  // shrink inside the grower's reclaim
    }
    if (memory.used() + incoming > 64) {
      return false;
    }
    held = memory.used() + incoming;
    return true;
  });
  ASSERT_TRUE(ReserveTokenStorage(idle, idle_charge, memory, 8));
  MemoryCharge active_charge;
  std::vector<std::int32_t> active;
  ASSERT_TRUE(ReserveTokenStorage(active, active_charge, memory, 12));
  EXPECT_EQ(reclaimed, 1U);
  EXPECT_EQ(memory.grant(), 48U);
  EXPECT_EQ(memory.used(), 48U);
  EXPECT_EQ(held, 48U);
  ReleaseTokenStorage(active, active_charge);
  memory.Settle();
  EXPECT_EQ(memory.grant(), 0U);
  EXPECT_EQ(held, 0U);
}

TEST(TokenStorage, WorkerReleaseDoesNotCallTheDriversCatalog) {
  using namespace llmp::runtime;
  RequestMemory memory(0, 1024, true);
  unsigned calls = 0;
  memory.SetDriver(std::this_thread::get_id(), [&](std::uint64_t) {
    ++calls;
    return true;
  });
  MemoryCharge charge;
  std::vector<std::int32_t> tokens;
  ASSERT_TRUE(ReserveTokenStorage(tokens, charge, memory, 8));
  const auto before = calls;
  std::thread worker([&] {
    ReleaseTokenStorage(tokens, charge);
    memory.Settle();
  });
  worker.join();
  EXPECT_EQ(calls, before);
  EXPECT_EQ(memory.used(), 0U);
  memory.Settle();
  EXPECT_EQ(memory.grant(), 0U);
  EXPECT_GT(calls, before);
}

TEST(TokenStorage, ReclaimCreditsTinyAndCombinedHistoriesAtCatalogBoundaries) {
  using namespace llmp::runtime;
  constexpr std::uint64_t extent = 2U << 20U;
  const std::array<std::uint64_t, 1> tiny{32};
  const auto one = GroupTokenReclaim(tiny, extent + 32, extent);
  ASSERT_EQ(one.size(), 1U);
  EXPECT_EQ(one[0].end, 1U);
  EXPECT_EQ(one[0].catalog_bytes, extent);
  EXPECT_TRUE(GroupTokenReclaim(tiny, extent, extent).empty());
  const std::array<std::uint64_t, 2> halves{extent / 2, extent / 2};
  const auto combined = GroupTokenReclaim(halves, extent, extent);
  ASSERT_EQ(combined.size(), 1U);
  EXPECT_EQ(combined[0].end, 2U);
  EXPECT_EQ(combined[0].catalog_bytes, extent);
}

TEST(TokenStorage, ReclaimGroupsDoNotCreditCapacityThatDependsOnAnEarlierVictim) {
  using namespace llmp::runtime;
  constexpr std::uint64_t extent = 2U << 20U;
  constexpr std::uint64_t used = 3 * extent + 8;
  const std::array<std::uint64_t, 2> capacities{3 * extent + 4, 4};
  const auto groups = GroupTokenReclaim(capacities, used, extent);
  const auto rounded = [](std::uint64_t bytes) { return ((bytes + extent - 1) / extent) * extent; };
  std::size_t first = 0;
  for (const auto& group : groups) {
    std::uint64_t freed = 0;
    for (std::size_t i = first; i < group.end; ++i) {
      freed += capacities[i];
    }
    // Reclaim selection may skip a large oldest group for a smaller later
    // one. Each candidate must therefore work without an earlier victim.
    EXPECT_LE(group.catalog_bytes, rounded(used) - rounded(used - freed));
    first = group.end;
  }
}

TEST(TokenStorage, OnePrefixCreditsProspectiveBoundaryWithoutDuplicatingItsBonus) {
  using namespace llmp::runtime;
  constexpr std::uint64_t extent = 2U << 20U;
  const std::array<std::uint64_t, 1> tiny{32};
  EXPECT_TRUE(GroupTokenReclaim(tiny, extent, extent, extent).empty());
  const auto avoided = GroupTokenReclaim(tiny, extent + 32, extent, extent);
  ASSERT_EQ(avoided.size(), 1U);
  EXPECT_EQ(avoided[0].end, 1U);
  EXPECT_EQ(avoided[0].catalog_bytes, extent);
  const std::array<std::uint64_t, 4> pieces{16, 16, 16, 16};
  const auto combined = GroupTokenReclaim(pieces, extent + 32, extent, 2 * extent);
  ASSERT_EQ(combined.size(), 1U);
  EXPECT_EQ(combined[0].end, 2U);
  EXPECT_EQ(combined[0].catalog_bytes, extent);
}

TEST(TokenStorage, AdmissionCreditsTheProspectiveBoundaryAndOtherCatalogRelease) {
  using namespace llmp::runtime;
  constexpr std::uint64_t extent = 2U << 20U;
  // Existing usage 2E+32, incoming E-32, idle capacity E+32: its deletion
  // frees two currently charged extents but reduces the admission target
  // by only one. Resident state released with it counts independently.
  const std::array<std::uint64_t, 1> idle{extent + 32};
  const auto group = GroupTokenReclaim(idle, 3 * extent, extent, 2 * extent);
  ASSERT_EQ(group.size(), 1U);
  EXPECT_EQ(group[0].catalog_bytes, extent);
  EXPECT_EQ(TokenReclaimCredit(2 * extent, 2 * extent, group[0].catalog_bytes), extent);
  EXPECT_EQ(TokenReclaimCredit(5 * extent, 2 * extent, group[0].catalog_bytes), 4 * extent);
  // Conversely, an idle tiny allocation can avoid new backing while
  // leaving current catalog occupancy unchanged.
  EXPECT_EQ(TokenReclaimCredit(0, 0, extent), extent);
}

// The retention sweep a token admission's reclaim runs first (M6 R6) is
// credited against what the admission meets: the rounded prospective
// target, not the token charge's own drop, in either rounding direction.
TEST(TokenStorage, ASweepUnderATokenAdmissionCreditsTheProspectiveTarget) {
  using namespace llmp::runtime;
  constexpr std::uint64_t e = 2U << 20U;
  // The charge stays (used 1.6E -> 1.2E: 2E either way) while the target
  // drops an extent (used + 0.6E: 3E -> 2E): the sweep made room the
  // catalog's occupancy does not show.
  EXPECT_EQ(TokenFundingCredit(0, 2 * e, 2 * e, 16 * e / 10, 12 * e / 10, 6 * e / 10, e), e);
  // The charge drops an extent (used 1.1E -> 0.95E: 2E -> 1E) while the
  // target does not (used + 0.5E: 2E either way): that drop makes the
  // admission no room, and other memory freed with it still counts.
  EXPECT_EQ(TokenFundingCredit(e, 2 * e, e, 11 * e / 10, 95 * e / 100, e / 2, e), 0U);
  EXPECT_EQ(TokenFundingCredit(5 * e, 2 * e, e, 11 * e / 10, 95 * e / 100, e / 2, e), 4 * e);
  // Without an admission, the measured drop.
  EXPECT_EQ(TokenFundingCredit(3 * e, 2 * e, e, 11 * e / 10, 95 * e / 100, 0, e), 3 * e);
}

TEST(ServiceDiagnostics, CompletePaymentIsRequiredBeforeOptionsChange) {
  using llmp::runtime::ApplyServiceDiagnostics;
  llmp::runtime::ServingOptions options;
  EXPECT_TRUE(ApplyServiceDiagnostics(options, std::nullopt, std::nullopt));
  EXPECT_EQ(options.diagnostic_startup_host_bytes, 0);
  const auto refused = [&](std::optional<std::string_view> bytes,
                           std::optional<std::string_view> cap) {
    EXPECT_FALSE(ApplyServiceDiagnostics(options, bytes, cap));
    EXPECT_EQ(options.diagnostic_startup_host_bytes, 0);
    EXPECT_FALSE(options.diagnostic_budget_cap_bytes.has_value());
  };
  refused(std::nullopt, "8388608");
  refused("2097152", std::nullopt);
  for (const std::string_view value :
       {"", "0", "-1", "+2097152", " 2097152", "2097152x", "18446744073709551616", "2097153"}) {
    refused(value, "8388608");
    refused("2097152", value);
  }
  refused("8388608", "2097152");
  ASSERT_TRUE(ApplyServiceDiagnostics(options, "2097152", "8388608"));
  EXPECT_EQ(options.diagnostic_startup_host_bytes, 2097152);
  EXPECT_EQ(options.diagnostic_budget_cap_bytes, 8388608);
}

TEST(ServiceDiagnostics, AutoKeepsStrictTupleAndNumericCompatibility) {
  using namespace llmp::runtime;
  ServingOptions options;
  EXPECT_FALSE(ApplyServiceDiagnostics(options, "auto", std::nullopt));
  EXPECT_FALSE(ApplyServiceDiagnostics(options, "auto", "2097153"));
  EXPECT_FALSE(options.diagnostic_auto_startup);
  ASSERT_TRUE(ApplyServiceDiagnostics(options, "auto", "8388608"));
  EXPECT_TRUE(options.diagnostic_auto_startup);
  EXPECT_EQ(options.diagnostic_startup_host_bytes, 0U);
  ASSERT_TRUE(ApplyServiceDiagnostics(options, "2097152", "8388608"));
  EXPECT_FALSE(options.diagnostic_auto_startup);
  EXPECT_EQ(options.diagnostic_startup_host_bytes, 2097152U);
}

TEST(ServiceDiagnostics, FirstVerifyCaptureRequiresTheCompletePaidOptIn) {
  using namespace llmp::runtime;
  ServingOptions options;
  EXPECT_FALSE(ApplyServiceDiagnostics(options, std::nullopt, std::nullopt, "1"));
  for (const std::string_view invalid : {"", "0", "true", " 1"})
    EXPECT_FALSE(ApplyServiceDiagnostics(options, "auto", "8388608", invalid));
  EXPECT_FALSE(options.diagnostic_auto_startup);
  EXPECT_FALSE(options.diagnostic_capture_first_verify);
  ASSERT_TRUE(ApplyServiceDiagnostics(options, "auto", "8388608", "1"));
  EXPECT_TRUE(options.diagnostic_capture_first_verify);
  ASSERT_TRUE(ApplyServiceDiagnostics(options, "auto", "8388608"));
  EXPECT_FALSE(options.diagnostic_capture_first_verify);
}

TEST(ServiceDiagnostics, EnvironmentPreservesLocalCommandOptionsAndRefusesPartialTuple) {
  const int status = CrashChild([] {
    // This isolated child changes its environment before starting any threads.
    // NOLINTBEGIN(concurrency-mt-unsafe)
    if (::setenv("LLMP_DIAGNOSTIC_STARTUP_HOST_BYTES", "auto", 1) != 0 ||
        ::setenv("LLMP_DIAGNOSTIC_NODE_CAP_BYTES", "8388608", 1) != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_CAPTURE_FIRST_VERIFY") != 0)
      std::_Exit(2);
    llmp::runtime::ServingOptions options;
    options.plain = true;
    options.report = "swap.json";
    if (!llmp::runtime::ApplyServiceDiagnosticEnvironment(options) ||
        !options.diagnostic_auto_startup || options.diagnostic_budget_cap_bytes != 8388608 ||
        !options.plain || options.report != "swap.json" || options.keep_conversations)
      std::_Exit(3);
    if (::unsetenv("LLMP_DIAGNOSTIC_NODE_CAP_BYTES") != 0) std::_Exit(4);
    // NOLINTEND(concurrency-mt-unsafe)
    llmp::runtime::ServingOptions refused;
    refused.plain = true;
    if (llmp::runtime::ApplyServiceDiagnosticEnvironment(refused) ||
        refused.diagnostic_auto_startup || refused.diagnostic_budget_cap_bytes || !refused.plain)
      std::_Exit(5);
    std::_Exit(0);
  });
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

// Slice J1b's matched A/B: LLMP_DIAGNOSTIC_PROMPTS_ALONE is 1 (alone) or 0
// (joined) and nothing else; unset leaves the admitted rule's choice.
TEST(ServiceDiagnostics, PromptsAloneArmIsZeroOrOne) {
  const int status = CrashChild([] {
    // NOLINTBEGIN(concurrency-mt-unsafe): isolated child before serving threads
    if (::unsetenv("LLMP_DIAGNOSTIC_STARTUP_HOST_BYTES") != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_NODE_CAP_BYTES") != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_TARGET_POLICY") != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_CAPTURE_FIRST_VERIFY") != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_PROMPTS_ALONE") != 0)
      std::_Exit(2);
    llmp::runtime::ServingOptions unset;
    if (!llmp::runtime::ApplyServiceDiagnosticEnvironment(unset) ||
        unset.diagnostic_prompts_alone.has_value())
      std::_Exit(3);
    for (const auto& [text, alone] : {std::pair{"1", true}, std::pair{"0", false}}) {
      if (::setenv("LLMP_DIAGNOSTIC_PROMPTS_ALONE", text, 1) != 0) std::_Exit(4);
      llmp::runtime::ServingOptions options;
      if (!llmp::runtime::ApplyServiceDiagnosticEnvironment(options) ||
          options.diagnostic_prompts_alone != alone)
        std::_Exit(5);
    }
    for (const char* bad : {"", "2", "yes", " 1"}) {
      if (::setenv("LLMP_DIAGNOSTIC_PROMPTS_ALONE", bad, 1) != 0) std::_Exit(6);
      llmp::runtime::ServingOptions options;
      if (llmp::runtime::ApplyServiceDiagnosticEnvironment(options) ||
          options.diagnostic_prompts_alone.has_value())
        std::_Exit(7);
    }
    // NOLINTEND(concurrency-mt-unsafe)
    std::_Exit(0);
  });
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

// Slice K1's cap study: LLMP_DIAGNOSTIC_JOINED_PROMPT_ROWS is a row count (0:
// unbounded) and nothing else; unset leaves the admitted rule's bound.
TEST(ServiceDiagnostics, JoinedPromptRowsArmIsARowCount) {
  const int status = CrashChild([] {
    // NOLINTBEGIN(concurrency-mt-unsafe): isolated child before serving threads
    if (::unsetenv("LLMP_DIAGNOSTIC_STARTUP_HOST_BYTES") != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_NODE_CAP_BYTES") != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_TARGET_POLICY") != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_CAPTURE_FIRST_VERIFY") != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_PROMPTS_ALONE") != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_JOINED_PROMPT_ROWS") != 0)
      std::_Exit(2);
    llmp::runtime::ServingOptions unset;
    if (!llmp::runtime::ApplyServiceDiagnosticEnvironment(unset) ||
        unset.diagnostic_joined_prompt_rows.has_value())
      std::_Exit(3);
    for (const auto& [text, rows] :
         {std::pair{"0", std::uint32_t{0}}, std::pair{"2048", std::uint32_t{2048}},
          std::pair{"4294967295", std::uint32_t{UINT32_MAX}}}) {
      if (::setenv("LLMP_DIAGNOSTIC_JOINED_PROMPT_ROWS", text, 1) != 0) std::_Exit(4);
      llmp::runtime::ServingOptions options;
      if (!llmp::runtime::ApplyServiceDiagnosticEnvironment(options) ||
          options.diagnostic_joined_prompt_rows != rows)
        std::_Exit(5);
    }
    for (const char* bad : {"", "-1", "4294967296", "2k", " 4096"}) {
      if (::setenv("LLMP_DIAGNOSTIC_JOINED_PROMPT_ROWS", bad, 1) != 0) std::_Exit(6);
      llmp::runtime::ServingOptions options;
      if (llmp::runtime::ApplyServiceDiagnosticEnvironment(options) ||
          options.diagnostic_joined_prompt_rows.has_value())
        std::_Exit(7);
    }
    // NOLINTEND(concurrency-mt-unsafe)
    std::_Exit(0);
  });
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

// M6 P5b2: the deferred prewarm is the default; LLMP_DIAGNOSTIC_DEFERRED_PREWARM
// is 0 (the matched arm, a swap prewarms inside it) or 1 and nothing else, so a
// mistyped arm cannot run the default and pass a gate as the other.
TEST(ServiceDiagnostics, DeferredPrewarmIsTheDefaultAndItsArmIsZeroOrOne) {
  const int status = CrashChild([] {
    // NOLINTBEGIN(concurrency-mt-unsafe): isolated child before serving threads
    if (::unsetenv("LLMP_DIAGNOSTIC_STARTUP_HOST_BYTES") != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_NODE_CAP_BYTES") != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_TARGET_POLICY") != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_CAPTURE_FIRST_VERIFY") != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_PROMPTS_ALONE") != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_JOINED_PROMPT_ROWS") != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_MMQ_COLUMN_GROUP") != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_DEFERRED_PREWARM") != 0)
      std::_Exit(2);
    llmp::runtime::ServingOptions unset;
    if (!llmp::runtime::ApplyServiceDiagnosticEnvironment(unset) || !unset.deferred_prewarm)
      std::_Exit(3);
    for (const auto& [text, deferred] : {std::pair{"0", false}, std::pair{"1", true}}) {
      if (::setenv("LLMP_DIAGNOSTIC_DEFERRED_PREWARM", text, 1) != 0) std::_Exit(4);
      llmp::runtime::ServingOptions options;
      if (!llmp::runtime::ApplyServiceDiagnosticEnvironment(options) ||
          options.deferred_prewarm != deferred)
        std::_Exit(5);
    }
    for (const char* bad : {"", "2", "on", "off", " 0", "0 "}) {
      if (::setenv("LLMP_DIAGNOSTIC_DEFERRED_PREWARM", bad, 1) != 0) std::_Exit(6);
      llmp::runtime::ServingOptions options;
      if (llmp::runtime::ApplyServiceDiagnosticEnvironment(options)) std::_Exit(7);
    }
    if (::unsetenv("LLMP_DIAGNOSTIC_DEFERRED_PREWARM") != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_DEFERRED_DRAFTER") != 0)
      std::_Exit(8);
    llmp::runtime::ServingOptions drafter_unset;
    if (!llmp::runtime::ApplyServiceDiagnosticEnvironment(drafter_unset) ||
        drafter_unset.deferred_drafter)
      std::_Exit(9);
    for (const auto& [text, deferred] : {std::pair{"0", false}, std::pair{"1", true}}) {
      if (::setenv("LLMP_DIAGNOSTIC_DEFERRED_DRAFTER", text, 1) != 0) std::_Exit(10);
      llmp::runtime::ServingOptions options;
      if (!llmp::runtime::ApplyServiceDiagnosticEnvironment(options) ||
          options.deferred_drafter != deferred)
        std::_Exit(11);
    }
    for (const char* bad : {"", "2", "on", "off", " 0", "0 "}) {
      if (::setenv("LLMP_DIAGNOSTIC_DEFERRED_DRAFTER", bad, 1) != 0) std::_Exit(12);
      llmp::runtime::ServingOptions options;
      if (llmp::runtime::ApplyServiceDiagnosticEnvironment(options)) std::_Exit(13);
    }
    if (::unsetenv("LLMP_DIAGNOSTIC_DEFERRED_DRAFTER") != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_WHOLE_MODEL_CONTROL") != 0)
      std::_Exit(14);
    llmp::runtime::ServingOptions whole_unset;
    if (!llmp::runtime::ApplyServiceDiagnosticEnvironment(whole_unset) ||
        whole_unset.whole_model_control)
      std::_Exit(15);
    for (const auto& [text, whole] : {std::pair{"0", false}, std::pair{"1", true}}) {
      if (::setenv("LLMP_DIAGNOSTIC_WHOLE_MODEL_CONTROL", text, 1) != 0) std::_Exit(16);
      llmp::runtime::ServingOptions options;
      if (!llmp::runtime::ApplyServiceDiagnosticEnvironment(options) ||
          options.whole_model_control != whole)
        std::_Exit(17);
    }
    for (const char* bad : {"", "2", "on", "off", " 0", "0 "}) {
      if (::setenv("LLMP_DIAGNOSTIC_WHOLE_MODEL_CONTROL", bad, 1) != 0) std::_Exit(18);
      llmp::runtime::ServingOptions options;
      if (llmp::runtime::ApplyServiceDiagnosticEnvironment(options)) std::_Exit(19);
    }
    // NOLINTEND(concurrency-mt-unsafe)
    std::_Exit(0);
  });
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

// Slice K1's MMQ tile-order arm: LLMP_DIAGNOSTIC_MMQ_COLUMN_GROUP is 0 or a
// group of 1-65535 tiles; anything else refuses the service, so a mistyped
// old arm cannot run the default order and pass a gate as grouped against
// grouped.
TEST(ServiceDiagnostics, MmqColumnGroupArmIsRefusedWhenMalformed) {
  const int status = CrashChild([] {
    // NOLINTBEGIN(concurrency-mt-unsafe): isolated child before serving threads
    if (::unsetenv("LLMP_DIAGNOSTIC_STARTUP_HOST_BYTES") != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_NODE_CAP_BYTES") != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_TARGET_POLICY") != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_CAPTURE_FIRST_VERIFY") != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_PROMPTS_ALONE") != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_JOINED_PROMPT_ROWS") != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_MMQ_COLUMN_GROUP") != 0)
      std::_Exit(2);
    llmp::runtime::ServingOptions unset;
    if (!llmp::runtime::ApplyServiceDiagnosticEnvironment(unset)) std::_Exit(3);
    for (const char* good : {"0", "1", "8", "65535"}) {
      if (::setenv("LLMP_DIAGNOSTIC_MMQ_COLUMN_GROUP", good, 1) != 0) std::_Exit(4);
      llmp::runtime::ServingOptions options;
      if (!llmp::runtime::ApplyServiceDiagnosticEnvironment(options)) std::_Exit(5);
    }
    for (const char* bad : {"", "O", "-1", "0x0", " 0", "0 ", "65536", "8k"}) {
      if (::setenv("LLMP_DIAGNOSTIC_MMQ_COLUMN_GROUP", bad, 1) != 0) std::_Exit(6);
      llmp::runtime::ServingOptions options;
      if (llmp::runtime::ApplyServiceDiagnosticEnvironment(options)) std::_Exit(7);
    }
    // NOLINTEND(concurrency-mt-unsafe)
    std::_Exit(0);
  });
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

// Slice MLA-MHA's A/B arm: LLMP_DIAGNOSTIC_MLA_PREFILL is absorbed, measured
// or expanded and nothing else; unset leaves the measured table, and a
// mistyped arm refuses the service rather than running the default form.
TEST(ServiceDiagnostics, MlaPrefillArmIsAFormName) {
  const int status = CrashChild([] {
    // NOLINTBEGIN(concurrency-mt-unsafe): isolated child before serving threads
    if (::unsetenv("LLMP_DIAGNOSTIC_STARTUP_HOST_BYTES") != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_NODE_CAP_BYTES") != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_TARGET_POLICY") != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_CAPTURE_FIRST_VERIFY") != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_PROMPTS_ALONE") != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_JOINED_PROMPT_ROWS") != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_MMQ_COLUMN_GROUP") != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_MLA_PREFILL") != 0)
      std::_Exit(2);
    llmp::runtime::ServingOptions unset;
    if (!llmp::runtime::ApplyServiceDiagnosticEnvironment(unset) ||
        unset.diagnostic_mla_prefill.has_value())
      std::_Exit(3);
    for (const char* good : {"absorbed", "measured", "expanded"}) {
      if (::setenv("LLMP_DIAGNOSTIC_MLA_PREFILL", good, 1) != 0) std::_Exit(4);
      llmp::runtime::ServingOptions options;
      if (!llmp::runtime::ApplyServiceDiagnosticEnvironment(options) ||
          options.diagnostic_mla_prefill != good)
        std::_Exit(5);
    }
    for (const char* bad : {"", "Expanded", "expand", " absorbed", "measured ", "1"}) {
      if (::setenv("LLMP_DIAGNOSTIC_MLA_PREFILL", bad, 1) != 0) std::_Exit(6);
      llmp::runtime::ServingOptions options;
      if (llmp::runtime::ApplyServiceDiagnosticEnvironment(options) ||
          options.diagnostic_mla_prefill.has_value())
        std::_Exit(7);
    }
    // NOLINTEND(concurrency-mt-unsafe)
    std::_Exit(0);
  });
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

// The retired per-architecture selector (LLMP_DIAGNOSTIC_COMPONENT_QWEN) no
// longer narrows or funds anything: the funded pair alone decides.
TEST(ServiceDiagnostics, TargetNumericalCandidatePolicyNeedsPaymentAndCanonicalText) {
  const int status = CrashChild([] {
    // NOLINTBEGIN(concurrency-mt-unsafe): isolated child before serving threads
    constexpr const char* policy = "max_decode_rows 16\ncandidate_numerics q8_vector_reduction\n";
    if (::setenv("LLMP_DIAGNOSTIC_TARGET_POLICY", policy, 1) != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_STARTUP_HOST_BYTES") != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_NODE_CAP_BYTES") != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_CAPTURE_FIRST_VERIFY") != 0)
      std::_Exit(2);
    llmp::runtime::ServingOptions options;
    options.plain = true;
    if (llmp::runtime::ApplyServiceDiagnosticEnvironment(options) ||
        options.diagnostic_target_policy || !options.plain)
      std::_Exit(3);
    if (::setenv("LLMP_DIAGNOSTIC_STARTUP_HOST_BYTES", "auto", 1) != 0 ||
        ::setenv("LLMP_DIAGNOSTIC_NODE_CAP_BYTES", "8388608", 1) != 0)
      std::_Exit(4);
    if (!llmp::runtime::ApplyServiceDiagnosticEnvironment(options) ||
        options.diagnostic_target_policy != policy || !options.diagnostic_auto_startup ||
        !options.plain)
      std::_Exit(5);
    if (::setenv("LLMP_DIAGNOSTIC_TARGET_POLICY", "max_decode_rows 16\ncandidate_numerics all\n",
                 1) != 0)
      std::_Exit(6);
    llmp::runtime::ServingOptions refused;
    if (llmp::runtime::ApplyServiceDiagnosticEnvironment(refused) ||
        refused.diagnostic_target_policy || refused.diagnostic_auto_startup)
      std::_Exit(7);
    // NOLINTEND(concurrency-mt-unsafe)
    std::_Exit(0);
  });
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

// D3a-h: the drafter stage's diagnostic policy, as the target's: it needs the
// paid startup tuple and canonical text, and sets only the drafter's policy.
TEST(ServiceDiagnostics, DrafterNumericalCandidatePolicyNeedsPaymentAndCanonicalText) {
  const int status = CrashChild([] {
    // NOLINTBEGIN(concurrency-mt-unsafe): isolated child before serving threads
    constexpr const char* policy =
        "max_decode_rows 16\nproduct vector_floats\ncandidate_numerics "
        "block32_i16_product_input\n";
    if (::setenv("LLMP_DIAGNOSTIC_DRAFTER_POLICY", policy, 1) != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_TARGET_POLICY") != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_STARTUP_HOST_BYTES") != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_NODE_CAP_BYTES") != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_CAPTURE_FIRST_VERIFY") != 0)
      std::_Exit(2);
    llmp::runtime::ServingOptions options;
    if (llmp::runtime::ApplyServiceDiagnosticEnvironment(options) ||
        options.diagnostic_drafter_policy)
      std::_Exit(3);
    if (::setenv("LLMP_DIAGNOSTIC_STARTUP_HOST_BYTES", "auto", 1) != 0 ||
        ::setenv("LLMP_DIAGNOSTIC_NODE_CAP_BYTES", "8388608", 1) != 0)
      std::_Exit(4);
    if (!llmp::runtime::ApplyServiceDiagnosticEnvironment(options) ||
        options.diagnostic_drafter_policy != policy || options.diagnostic_target_policy)
      std::_Exit(5);
    if (::setenv("LLMP_DIAGNOSTIC_DRAFTER_POLICY", "candidate_numerics all\n", 1) != 0)
      std::_Exit(6);
    llmp::runtime::ServingOptions refused;
    if (llmp::runtime::ApplyServiceDiagnosticEnvironment(refused) ||
        refused.diagnostic_drafter_policy || refused.diagnostic_auto_startup)
      std::_Exit(7);
    // NOLINTEND(concurrency-mt-unsafe)
    std::_Exit(0);
  });
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

TEST(ServiceDiagnostics, TheRetiredComponentSelectorIsIgnored) {
  const int status = CrashChild([] {
    // NOLINTBEGIN(concurrency-mt-unsafe): isolated child before serving threads
    if (::setenv("LLMP_DIAGNOSTIC_COMPONENT_QWEN", "1", 1) != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_STARTUP_HOST_BYTES") != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_NODE_CAP_BYTES") != 0 ||
        ::unsetenv("LLMP_DIAGNOSTIC_CAPTURE_FIRST_VERIFY") != 0)
      std::_Exit(2);
    llmp::runtime::ServingOptions options;
    if (!llmp::runtime::ApplyServiceDiagnosticEnvironment(options) ||
        options.diagnostic_auto_startup || options.diagnostic_budget_cap_bytes)
      std::_Exit(3);
    if (::setenv("LLMP_DIAGNOSTIC_STARTUP_HOST_BYTES", "auto", 1) != 0 ||
        ::setenv("LLMP_DIAGNOSTIC_NODE_CAP_BYTES", "8388608", 1) != 0)
      std::_Exit(4);
    llmp::runtime::ServingOptions funded;
    if (!llmp::runtime::ApplyServiceDiagnosticEnvironment(funded) ||
        !funded.diagnostic_auto_startup || funded.diagnostic_budget_cap_bytes != 8388608)
      std::_Exit(5);
    // NOLINTEND(concurrency-mt-unsafe)
    std::_Exit(0);
  });
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

TEST(ServiceRetirement, FailedFenceExitsBeforeOwnerDestruction) {
  std::FILE* log = std::tmpfile();
  ASSERT_NE(log, nullptr);
  llmp::runtime::RetireServiceOrExit({}, log);
  const int status = CrashChild([&] {
    struct Owner {
      ~Owner() { std::_Exit(97); }
    } owner;
    llmp::runtime::RetireServiceOrExit(std::unexpected("injected incomplete fence"), log);
  });
  EXPECT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), llmp::runtime::kExitFailure);
  std::rewind(log);
  std::array<char, 512> message{};
  const auto bytes = std::fread(message.data(), 1, message.size(), log);
  EXPECT_THAT(std::string_view(message.data(), bytes), HasSubstr("injected incomplete fence"));
  EXPECT_EQ(std::fclose(log), 0);
}
