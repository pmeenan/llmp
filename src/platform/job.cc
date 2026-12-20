// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "platform/job.h"

#include <fcntl.h>
#include <sys/file.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "platform/files.h"
#include "platform/reaper_internal.h"

namespace llmp::platform {
namespace {

namespace fs = std::filesystem;

constexpr std::string_view kCgroupMount = "/sys/fs/cgroup";

std::string Errno(int error) { return std::strerror(error); }  // NOLINT(concurrency-mt-unsafe)

std::expected<void, std::string> WriteFile(const fs::path& path, std::string_view text) {
  const int fd = ::open(path.c_str(), O_WRONLY | O_CLOEXEC);
  if (fd < 0) {
    return std::unexpected(std::format("cannot open {}: {}", path.string(), Errno(errno)));
  }
  const ssize_t wrote = ::write(fd, text.data(), text.size());
  const int error = errno;
  if (::close(fd) != 0 || std::cmp_not_equal(wrote, text.size())) {
    return std::unexpected(std::format("cannot write {}: {}", path.string(), Errno(error)));
  }
  return {};
}

}  // namespace

std::expected<fs::path, std::string> OwnCgroup() {
  auto line = ReadFirstLine("/proc/self/cgroup");
  if (!line) {
    return std::unexpected("cannot read /proc/self/cgroup: " + line.error().message());
  }
  // cgroup v2 only: one line, "0::<path>".
  if (!line->starts_with("0::/")) {
    return std::unexpected(
        std::format("not in a cgroup v2 hierarchy (/proc/self/cgroup: {})", *line));
  }
  return fs::path(kCgroupMount) / fs::path(line->substr(4)).relative_path();
}

std::expected<fs::path, std::string> JobsCgroupRoot() {
  auto own = OwnCgroup();
  if (!own) {
    return own;
  }
  // Only where llmp.service put the runtime (DelegateSubgroup=runtime):
  // anywhere else, the parent is a cgroup systemd manages, not ours.
  if (own->filename() != "runtime") {
    return std::unexpected(
        std::format("{} is not a delegated service's `runtime` subgroup "
                    "(Delegate=, DelegateSubgroup=runtime)",
                    own->string()));
  }
  fs::path root = own->parent_path() / "jobs";
  if (::mkdir(root.c_str(), 0755) != 0 && errno != EEXIST) {
    return std::unexpected(std::format("cannot create {}: {}", root.string(), Errno(errno)));
  }
  return root;
}

std::expected<void, std::string> BecomeSubreaper() {
  if (::prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0) {
    return std::unexpected("cannot become a child subreaper: " + Errno(errno));
  }
  return {};
}

std::expected<ManagedJob, std::string> StartManagedJob(const std::optional<fs::path>& jobs_root,
                                                       std::string_view id,
                                                       const fs::path& lock_file,
                                                       std::span<const std::string> argv,
                                                       StartJobOptions options) {
  if (argv.empty() || !fs::path(argv.front()).is_absolute()) {
    return std::unexpected("a job needs an absolute program path");
  }
  if (id.empty() || id.contains('/') || id.starts_with('.')) {
    return std::unexpected(std::format("'{}' is not a job id", id));
  }
  fs::path cgroup;
  if (jobs_root) {
    cgroup = *jobs_root / id;
    if (::mkdir(cgroup.c_str(), 0755) != 0) {
      return std::unexpected(
          std::format("cannot create the job's cgroup {}: {}", cgroup.string(), Errno(errno)));
    }
  }
  auto cleanup_cgroup = [&]() {
    if (!cgroup.empty()) {
      (void)::rmdir(cgroup.c_str());
    }
  };
  // Close-on-exec until the job's own child clears it, so no other job
  // started meanwhile, by any thread, inherits this lock.
  const int lock = ::open(lock_file.c_str(), O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600);
  if (lock < 0) {
    cleanup_cgroup();
    return std::unexpected(
        std::format("cannot open the job lock {}: {}", lock_file.string(), Errno(errno)));
  }
  if (::flock(lock, LOCK_EX | LOCK_NB) != 0) {
    const int error = errno;
    (void)::close(lock);
    cleanup_cgroup();
    return std::unexpected(
        error == EWOULDBLOCK
            ? std::format("the job lock {} is held: that job has not ended", lock_file.string())
            : std::format("cannot lock {}: {}", lock_file.string(), Errno(error)));
  }
  int procs = -1;
  if (!cgroup.empty()) {
    procs = ::open((cgroup / "cgroup.procs").c_str(), O_WRONLY | O_CLOEXEC);
    if (procs < 0) {
      const int error = errno;
      (void)::close(lock);
      cleanup_cgroup();
      return std::unexpected(
          std::format("cannot open {}/cgroup.procs: {}", cgroup.string(), Errno(error)));
    }
  }
  std::array<int, 2> grant_req_pipe{-1, -1};
  std::array<int, 2> grant_rep_pipe{-1, -1};
  auto close_grant_pipes = [&]() {
    for (int& fd : grant_req_pipe) {
      if (fd >= 0) {
        (void)::close(fd);
        fd = -1;
      }
    }
    for (int& fd : grant_rep_pipe) {
      if (fd >= 0) {
        (void)::close(fd);
        fd = -1;
      }
    }
  };
  if (options.grant_channel) {
    if (::pipe2(grant_req_pipe.data(), O_CLOEXEC) != 0 ||
        ::pipe2(grant_rep_pipe.data(), O_CLOEXEC) != 0) {
      const int error = errno;
      close_grant_pipes();
      if (procs >= 0) (void)::close(procs);
      (void)::close(lock);
      cleanup_cgroup();
      return std::unexpected("cannot create job grant pipes: " + Errno(error));
    }
  }
  // Everything the child needs, prepared before fork().
  std::vector<std::string> args(argv.begin(), argv.end());
  std::vector<char*> args_c;
  args_c.reserve(args.size() + 1);
  for (std::string& arg : args) {
    args_c.push_back(arg.data());
  }
  args_c.push_back(nullptr);
  std::vector<std::string> env = {std::format("{}={}", kJobLockFdVariable, lock)};
  if (options.grant_channel) {
    env.push_back(std::format("{}={}", kPublishGrantReqFdVariable, grant_req_pipe[1]));
    env.push_back(std::format("{}={}", kPublishGrantRepFdVariable, grant_rep_pipe[0]));
  }
  const std::string lock_prefix = std::format("{}=", kJobLockFdVariable);
  const std::string req_prefix = std::format("{}=", kPublishGrantReqFdVariable);
  const std::string rep_prefix = std::format("{}=", kPublishGrantRepFdVariable);
  for (char** entry = environ; *entry != nullptr;
       ++entry) {  // NOLINT(cppcoreguidelines-pro-bounds-pointer-arithmetic)
    const std::string_view sv(*entry);
    if (!sv.starts_with(lock_prefix) && !sv.starts_with(req_prefix) &&
        !sv.starts_with(rep_prefix)) {
      env.emplace_back(sv);
    }
  }
  std::vector<char*> env_c;
  env_c.reserve(env.size() + 1);
  for (std::string& entry : env) {
    env_c.push_back(entry.data());
  }
  env_c.push_back(nullptr);

  std::optional<PreparedConfinement> prepared_confinement;
  if (options.confinement) {
    auto prepared = PrepareConfinement(*options.confinement);
    if (!prepared) {
      close_grant_pipes();
      if (procs >= 0) (void)::close(procs);
      (void)::close(lock);
      cleanup_cgroup();
      return std::unexpected(
          std::format("the job could not confine {}: {}", args.front(), prepared.error()));
    }
    prepared_confinement = std::move(*prepared);
  }
  // The child reports a failure on this pipe; its end closes on exec, so
  // end of file means the job runs its program inside its cgroup/confinement,
  // and StartJob returns only then: a kill right after cannot miss it.
  std::array<int, 2> report{-1, -1};
  if (::pipe2(report.data(), O_CLOEXEC) != 0) {
    const int error = errno;
    close_grant_pipes();
    if (procs >= 0) (void)::close(procs);
    (void)::close(lock);
    cleanup_cgroup();
    return std::unexpected("cannot start the job: " + Errno(error));
  }
  std::array<int, 2> output_pipe{-1, -1};
  if (options.capture_output && ::pipe2(output_pipe.data(), O_CLOEXEC) != 0) {
    const int error = errno;
    (void)::close(report[0]);
    (void)::close(report[1]);
    close_grant_pipes();
    if (procs >= 0) (void)::close(procs);
    (void)::close(lock);
    cleanup_cgroup();
    return std::unexpected("cannot create job output pipe: " + Errno(error));
  }
  pid_t pid = -1;
  int fork_error = 0;
  {
    reaper_detail::ScopedClaimLock claim_lock;
    pid = ::fork();
    if (pid == 0) {
      // In the child: the default signal mask and SIGPIPE (the runtime blocks
      // its stop signals and ignores SIGPIPE, which exec would pass on),
      // redirect output if requested, into the job's cgroup (if any), keep the
      // lock across exec, apply confinement (if any), exec. The child never
      // touches claim_lock.
      sigset_t none;
      (void)::sigemptyset(&none);
      // The forked child has one thread.
      (void)::sigprocmask(SIG_SETMASK, &none, nullptr);  // NOLINT(concurrency-mt-unsafe)
      (void)::signal(SIGPIPE, SIG_DFL);
      char stage = 'e';
      int child_error = 0;
      if (output_pipe[1] >= 0) {
        if ((output_pipe[1] == STDOUT_FILENO ? ::fcntl(STDOUT_FILENO, F_SETFD, 0) < 0
                                             : ::dup2(output_pipe[1], STDOUT_FILENO) < 0) ||
            (output_pipe[1] == STDERR_FILENO ? ::fcntl(STDERR_FILENO, F_SETFD, 0) < 0
                                             : ::dup2(output_pipe[1], STDERR_FILENO) < 0)) {
          stage = 'o';
          child_error = errno;
        }
      }
      if (stage == 'e' && procs >= 0 && ::write(procs, "0\n", 2) != 2) {
        stage = 'c';
        child_error = errno;
      }
      if (stage == 'e' && ::fcntl(lock, F_SETFD, 0) != 0) {
        stage = 'l';
        child_error = errno;
      }
      if (stage == 'e' && grant_req_pipe[1] >= 0 &&
          (::fcntl(grant_req_pipe[1], F_SETFD, 0) != 0 ||
           ::fcntl(grant_rep_pipe[0], F_SETFD, 0) != 0)) {
        stage = 'l';
        child_error = errno;
      }
      if (stage == 'e' && prepared_confinement) {
        if (const int err = prepared_confinement->ApplyInChild(); err != 0) {
          stage = 's';
          child_error = err;
        }
      }
      if (stage == 'e') {
        ::execve(args_c.front(), args_c.data(), env_c.data());
        child_error = errno;
      }
      const std::array<char, 1 + sizeof child_error> message = [&] {
        std::array<char, 1 + sizeof child_error> m{stage};
        std::memcpy(m.data() + 1, &child_error, sizeof child_error);
        return m;
      }();
      (void)::write(report[1], message.data(), message.size());
      ::_exit(127);
    }
    fork_error = errno;
    if (pid > 0) {
      claim_lock.Claim(pid);
    }
  }
  (void)::close(report[1]);
  if (output_pipe[1] >= 0) (void)::close(output_pipe[1]);
  if (grant_req_pipe[1] >= 0) {
    (void)::close(grant_req_pipe[1]);
    grant_req_pipe[1] = -1;
  }
  if (grant_rep_pipe[0] >= 0) {
    (void)::close(grant_rep_pipe[0]);
    grant_rep_pipe[0] = -1;
  }
  prepared_confinement.reset();
  if (procs >= 0) (void)::close(procs);
  (void)::close(lock);  // the job holds it now
  if (pid < 0) {
    (void)::close(report[0]);
    if (output_pipe[0] >= 0) (void)::close(output_pipe[0]);
    close_grant_pipes();
    cleanup_cgroup();
    return std::unexpected("cannot start the job: " + Errno(fork_error));
  }
  std::array<char, 1 + sizeof(int)> message{};
  ssize_t got = 0;
  do {
    got = ::read(report[0], message.data(), message.size());
  } while (got < 0 && errno == EINTR);
  const int read_error = errno;
  (void)::close(report[0]);
  if (got < 0) {
    // Whether the job runs is unknown: end it rather than hand back a job
    // that may not be in its cgroup/confinement.
    (void)::kill(pid, SIGKILL);
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
    reaper_detail::ReleaseClaim(pid);
    (void)ReapExited();
    if (output_pipe[0] >= 0) (void)::close(output_pipe[0]);
    close_grant_pipes();
    cleanup_cgroup();
    return std::unexpected("cannot learn whether the job started: " + Errno(read_error));
  }
  if (got > 0) {
    int child_error = 0;
    std::memcpy(&child_error, message.data() + 1, sizeof child_error);
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
    reaper_detail::ReleaseClaim(pid);
    (void)ReapExited();
    if (output_pipe[0] >= 0) (void)::close(output_pipe[0]);
    close_grant_pipes();
    cleanup_cgroup();
    const char* what = "run";
    if (message[0] == 'c') {
      what = "join its cgroup";
    } else if (message[0] == 'l') {
      what = "keep its lock";
    } else if (message[0] == 's') {
      what = "confine";
    } else if (message[0] == 'o') {
      what = "redirect output for";
    }
    return std::unexpected(
        std::format("the job could not {} {}: {}", what, args.front(), Errno(child_error)));
  }
  if (options.claim_pid) {
    return ManagedJob{.pid = pid,
                      .cgroup = std::move(cgroup),
                      .claim = ScopedChildClaim::AdoptClaimed(pid),
                      .output_fd = output_pipe[0],
                      .grant_req_fd = grant_req_pipe[0],
                      .grant_rep_fd = grant_rep_pipe[1]};
  }
  // The child has exec'd inside its cgroup: transfer reaping to ReapExited().
  reaper_detail::ReleaseClaim(pid);
  (void)ReapExited();
  return ManagedJob{.pid = pid,
                    .cgroup = std::move(cgroup),
                    .claim = {},
                    .output_fd = output_pipe[0],
                    .grant_req_fd = grant_req_pipe[0],
                    .grant_rep_fd = grant_rep_pipe[1]};
}

std::expected<StartedJob, std::string> StartJob(const fs::path& jobs_root, std::string_view id,
                                                const fs::path& lock_file,
                                                std::span<const std::string> argv) {
  auto managed = StartManagedJob(jobs_root, id, lock_file, argv, {});
  if (!managed) {
    return std::unexpected(std::move(managed.error()));
  }
  return StartedJob{.pid = managed->pid, .cgroup = std::move(managed->cgroup)};
}

std::expected<bool, std::string> CgroupPopulated(const fs::path& cgroup) {
  auto events = ReadSmallFile(cgroup / "cgroup.events");
  if (!events) {
    if (events.error() == std::errc::no_such_file_or_directory) {
      return false;
    }
    return std::unexpected(
        std::format("cannot read {}/cgroup.events: {}", cgroup.string(), events.error().message()));
  }
  if (events->contains("populated 1")) {
    return true;
  }
  if (events->contains("populated 0")) {
    return false;
  }
  return std::unexpected(std::format("{}/cgroup.events has no populated line", cgroup.string()));
}

std::expected<void, std::string> KillCgroup(const fs::path& cgroup) {
  return WriteFile(cgroup / "cgroup.kill", "1\n");
}

std::expected<void, std::string> RemoveCgroup(const fs::path& cgroup) {
  if (cgroup.empty()) return {};
  auto populated = CgroupPopulated(cgroup);
  if (!populated) {
    return std::unexpected(populated.error());
  }
  if (*populated) {
    return std::unexpected(std::format("cgroup {} is still populated", cgroup.string()));
  }
  for (int attempt = 0; attempt < 20; ++attempt) {
    if (::rmdir(cgroup.c_str()) == 0 || errno == ENOENT) {
      return {};
    }
    const int err = errno;
    if (err != EBUSY) {
      return std::unexpected(
          std::format("cannot remove cgroup {}: {}", cgroup.string(), Errno(err)));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return std::unexpected(std::format("cannot remove cgroup {}: {}", cgroup.string(), Errno(EBUSY)));
}

std::expected<bool, std::string> LockIsFree(const fs::path& lock_file) {
  const int fd = ::open(lock_file.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
  if (fd < 0) {
    if (errno == ENOENT) {
      return true;
    }
    return std::unexpected(std::format("cannot open {}: {}", lock_file.string(), Errno(errno)));
  }
  const bool taken = ::flock(fd, LOCK_EX | LOCK_NB) == 0;
  const int error = errno;
  (void)::close(fd);  // releases it if taken
  if (!taken && error != EWOULDBLOCK) {
    return std::unexpected(std::format("cannot test {}: {}", lock_file.string(), Errno(error)));
  }
  return taken;
}

std::expected<bool, std::string> JobEnded(const fs::path& cgroup, const fs::path& lock_file) {
  auto populated = CgroupPopulated(cgroup);
  if (!populated) {
    return std::unexpected(populated.error());
  }
  if (*populated) {
    return false;
  }
  return LockIsFree(lock_file);
}

}  // namespace llmp::platform
