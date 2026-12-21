// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "platform/process.h"

#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#if defined(__linux__)
#include <sys/prctl.h>
#endif
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <csignal>
#include <cstring>
#include <format>
#include <mutex>
#include <set>
#include <utility>
#include <vector>

#include "platform/job.h"
#include "platform/reaper_internal.h"

extern char**
    environ;  // NOLINT(readability-redundant-declaration): glibc declares it only under _GNU_SOURCE

namespace llmp::platform {
namespace {

// Children RunCapturing owns: ReapExited leaves them to their callers, and
// the lock makes "started and claimed" one step to it.
std::mutex g_claims_mutex;
std::set<pid_t> g_claims;  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

constexpr std::size_t kErrorBytes = 4096;

// NOLINTNEXTLINE(concurrency-mt-unsafe): strerror is read at once into a std::string, as before
std::string Errno(int error) { return std::strerror(error); }

void Close(int& fd) {
  if (fd >= 0) (void)::close(fd);
  fd = -1;
}

bool SetNonBlocking(int fd) {
  const int flags = ::fcntl(fd, F_GETFL);
  return flags >= 0 && ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}

}  // namespace

namespace reaper_detail {

ScopedClaimLock::ScopedClaimLock() : lock_(g_claims_mutex) {}
ScopedClaimLock::~ScopedClaimLock() = default;

void ScopedClaimLock::Claim(pid_t pid) { g_claims.insert(pid); }

void ReleaseClaim(pid_t pid) {
  const std::scoped_lock lock(g_claims_mutex);
  g_claims.erase(pid);
}

}  // namespace reaper_detail

void ClaimPid(pid_t pid) {
  if (pid <= 0) return;
  const std::scoped_lock lock(g_claims_mutex);
  g_claims.insert(pid);
}

void ReleasePid(pid_t pid) {
  if (pid <= 0) return;
  const std::scoped_lock lock(g_claims_mutex);
  g_claims.erase(pid);
}

void SetParentDeathSignal(int sig, pid_t expected_ppid) noexcept {
#if defined(__linux__)
  (void)::prctl(PR_SET_PDEATHSIG, sig);
  if (expected_ppid > 0 && ::getppid() != expected_ppid) {
    (void)::kill(::getpid(), sig);
  }
#else
  (void)sig;
  (void)expected_ppid;
#endif
}

ScopedChildClaim::ScopedChildClaim(pid_t pid) : pid_(pid) {
  if (pid_ > 0) {
    ClaimPid(pid_);
  }
}

ScopedChildClaim::ScopedChildClaim(ScopedChildClaim&& other) noexcept
    : pid_(std::exchange(other.pid_, -1)) {}

ScopedChildClaim& ScopedChildClaim::operator=(ScopedChildClaim&& other) noexcept {
  if (this != &other) {
    Release();
    pid_ = std::exchange(other.pid_, -1);
  }
  return *this;
}

ScopedChildClaim::~ScopedChildClaim() { Release(); }

ScopedChildClaim ScopedChildClaim::AdoptClaimed(pid_t pid) noexcept {
  return ScopedChildClaim(pid, AlreadyClaimedTag{});
}

void ScopedChildClaim::Release() {
  if (pid_ > 0) {
    const pid_t released = std::exchange(pid_, -1);
    ReleasePid(released);
    (void)ReapExited();
  }
}

int ReapExited() {
  int reaped = 0;
  const std::scoped_lock lock(g_claims_mutex);
  for (;;) {
    siginfo_t info{};
    if (::waitid(P_ALL, 0, &info, WEXITED | WNOHANG | WNOWAIT) != 0 || info.si_pid == 0) break;
    if (g_claims.contains(info.si_pid)) break;  // its caller reaps it, then reaps the rest
    int status = 0;
    if (::waitpid(info.si_pid, &status, WNOHANG) <= 0) break;
    ++reaped;
  }
  return reaped;
}

std::expected<CapturedProcess, std::string> RunCapturing(const std::filesystem::path& program,
                                                         std::span<const std::string> args,
                                                         std::string_view input,
                                                         std::uint64_t max_output,
                                                         const std::function<bool()>& cancelled) {
  if (!program.is_absolute()) return std::unexpected("a helper needs an absolute program path");
  std::array<int, 2> in{-1, -1};
  std::array<int, 2> out{-1, -1};
  std::array<int, 2> err{-1, -1};
  const auto close_all = [&] {
    for (auto* p : {&in, &out, &err}) {
      Close((*p)[0]);
      Close((*p)[1]);
    }
  };
  if (::pipe2(in.data(), O_CLOEXEC) != 0 || ::pipe2(out.data(), O_CLOEXEC) != 0 ||
      ::pipe2(err.data(), O_CLOEXEC) != 0) {
    const int error = errno;
    close_all();
    return std::unexpected("cannot make pipes: " + Errno(error));
  }
  std::vector<std::string> argv_storage;
  argv_storage.push_back(program.string());
  argv_storage.insert(argv_storage.end(), args.begin(), args.end());
  std::vector<char*> argv;
  argv.reserve(argv_storage.size() + 1);
  for (std::string& a : argv_storage) argv.push_back(a.data());
  argv.push_back(nullptr);

  posix_spawn_file_actions_t actions;
  posix_spawnattr_t attr;
  ::posix_spawn_file_actions_init(&actions);
  ::posix_spawnattr_init(&attr);
  ::posix_spawn_file_actions_adddup2(&actions, in[0], 0);
  ::posix_spawn_file_actions_adddup2(&actions, out[1], 1);
  ::posix_spawn_file_actions_adddup2(&actions, err[1], 2);
  ::posix_spawn_file_actions_addclosefrom_np(&actions, 3);
  sigset_t none;
  ::sigemptyset(&none);
  sigset_t all;
  ::sigfillset(&all);
  ::posix_spawnattr_setsigmask(&attr, &none);
  ::posix_spawnattr_setsigdefault(&attr, &all);
  ::posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF);

  pid_t pid = -1;
  int spawned = 0;
  {
    const std::scoped_lock lock(g_claims_mutex);
    spawned = ::posix_spawn(&pid, program.c_str(), &actions, &attr, argv.data(), environ);
    if (spawned == 0) g_claims.insert(pid);
  }
  ::posix_spawn_file_actions_destroy(&actions);
  ::posix_spawnattr_destroy(&attr);
  Close(in[0]);
  Close(out[1]);
  Close(err[1]);
  if (spawned != 0) {
    close_all();
    return std::unexpected(std::format("cannot start {}: {}", program.string(), Errno(spawned)));
  }
  CapturedProcess result;
  const bool piped = SetNonBlocking(in[1]) && SetNonBlocking(out[0]) && SetNonBlocking(err[0]);
  std::size_t written = 0;
  if (input.empty()) Close(in[1]);
  bool killed = false;
  const auto kill_it = [&] {
    if (!killed) {
      (void)::kill(pid, SIGKILL);
      killed = true;
    }
  };
  if (!piped) kill_it();
  std::array<char, 1 << 16> buffer{};
  while (out[0] >= 0 || err[0] >= 0 || in[1] >= 0) {
    if (!killed && cancelled && cancelled()) {
      result.cancelled = true;
      kill_it();
    }
    std::array<pollfd, 3> fds{};
    nfds_t n = 0;
    if (in[1] >= 0) fds[n++] = {.fd = in[1], .events = POLLOUT, .revents = 0};
    if (out[0] >= 0) fds[n++] = {.fd = out[0], .events = POLLIN, .revents = 0};
    if (err[0] >= 0) fds[n++] = {.fd = err[0], .events = POLLIN, .revents = 0};
    if (::poll(fds.data(), n, 50) < 0 && errno != EINTR) kill_it();
    for (nfds_t i = 0; i < n; ++i) {
      if (fds[i].revents == 0) continue;
      const int fd = fds[i].fd;
      if (fd == in[1]) {
        const ssize_t w = ::write(fd, input.data() + written,
                                  std::min<std::size_t>(input.size() - written, 1U << 16));
        if (w > 0) written += static_cast<std::size_t>(w);
        if ((w < 0 && errno != EAGAIN && errno != EINTR) || written == input.size()) Close(in[1]);
      } else {
        const ssize_t r = ::read(fd, buffer.data(), buffer.size());
        if (r > 0) {
          const auto bytes = static_cast<std::size_t>(r);
          if (fd == out[0]) {
            const std::size_t room =
                max_output > result.out.size() ? max_output - result.out.size() : 0;
            result.out.append(buffer.data(), std::min<std::size_t>(bytes, room));
            if (bytes > room) {
              result.overflowed = true;
              kill_it();
            }
          } else if (result.err.size() < kErrorBytes) {
            result.err.append(buffer.data(), std::min(bytes, kErrorBytes - result.err.size()));
          }
        } else if (r == 0 || (errno != EAGAIN && errno != EINTR)) {
          Close(fd == out[0] ? out[0] : err[0]);
        }
      }
    }
    // A killed process's pipes are not drained: a descendant it left holding
    // them must not hold this call.
    if (killed) break;
  }
  close_all();
  int status = 0;
  pid_t waited = 0;
  // A child that closed its pipes may run on: poll for its end so a cancel
  // still lands (cancel responsiveness, not a time cap).
  for (;;) {
    waited = ::waitpid(pid, &status, WNOHANG);
    if (waited == pid || (waited < 0 && errno != EINTR)) break;
    if (!killed && cancelled && cancelled()) {
      result.cancelled = true;
      kill_it();
    }
    (void)::poll(nullptr, 0, killed ? 1 : 20);
  }
  const int wait_error = errno;
  {
    const std::scoped_lock lock(g_claims_mutex);
    g_claims.erase(pid);
  }
  (void)ReapExited();  // anything that exited while this call owned its child
  if (waited != pid) return std::unexpected("cannot wait for the helper: " + Errno(wait_error));
  if (WIFEXITED(status)) result.exit_code = WEXITSTATUS(status);
  if (WIFSIGNALED(status)) result.signal = WTERMSIG(status);
  if (!piped) return std::unexpected("cannot set up the helper's pipes");
  return result;
}

}  // namespace llmp::platform
