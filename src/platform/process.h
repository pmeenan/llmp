// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// One short-lived helper process run to completion with its input and
// output on pipes (M3.5 DocIn-2: the PDF text extractor, docs/plan.md,
// "DocIn"). The caller can cancel it: the process is then killed and
// reaped before RunCapturing returns, so none outlives its request.

#ifndef LLMP_PLATFORM_PROCESS_H_
#define LLMP_PLATFORM_PROCESS_H_

#include <sys/types.h>

#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <string_view>

namespace llmp::platform {

// Claims `pid` so ReapExited() leaves it for its spawner's own waitpid().
void ClaimPid(pid_t pid);

// Releases a previously claimed `pid` so ReapExited() may reap it (or after
// the spawner has already reaped it).
void ReleasePid(pid_t pid);

// Requests that the calling process receive `sig` (e.g. SIGTERM) when its
// parent exits. Linux-only via prctl(PR_SET_PDEATHSIG); no-op elsewhere.
// If `expected_ppid > 0` and the parent already changed before prctl ran,
// sends `sig` to self immediately. Async-signal-safe.
void SetParentDeathSignal(int sig, pid_t expected_ppid = 0) noexcept;

// RAII owner for a child PID claim. While active, ReapExited() will not reap
// `pid_`. Releasing (or destroying) drops the claim and calls ReapExited() to
// reap any other unclaimed exited children.
class ScopedChildClaim {
 public:
  ScopedChildClaim() = default;
  explicit ScopedChildClaim(pid_t pid);
  ScopedChildClaim(const ScopedChildClaim&) = delete;
  ScopedChildClaim& operator=(const ScopedChildClaim&) = delete;
  ScopedChildClaim(ScopedChildClaim&& other) noexcept;
  ScopedChildClaim& operator=(ScopedChildClaim&& other) noexcept;
  ~ScopedChildClaim();

  // Adopts a PID that is already recorded in the claim set (e.g. claimed
  // atomically under ScopedClaimLock during fork()).
  static ScopedChildClaim AdoptClaimed(pid_t pid) noexcept;

  void Release();
  pid_t pid() const { return pid_; }
  bool active() const { return pid_ > 0; }

 private:
  struct AlreadyClaimedTag {};
  ScopedChildClaim(pid_t pid, AlreadyClaimedTag) noexcept : pid_(pid) {}

  pid_t pid_ = -1;
};

struct CapturedProcess {
  int exit_code = -1;       // the exit status, when it exited
  int signal = 0;           // the signal that ended it, else 0
  bool cancelled = false;   // killed because `cancelled` said so
  bool overflowed = false;  // killed because its output passed `max_output`
  std::string out;          // standard output (at most max_output bytes)
  std::string err;          // the first bytes of standard error
};

// Runs `program` (an absolute path) with `args` (after argv[0]), writes
// `input` to its standard input, and collects its standard output (up to
// `max_output` bytes; more kills it) and the start of its standard error,
// until it ends. `cancelled`, polled about every 50 ms and whenever the
// process makes progress, kills it when it returns true. The process starts
// with no descriptor but the three pipes, the default signal mask and
// dispositions, and the runtime's environment. Fails only when the process
// cannot be started or its pipes cannot be set up. Writing to a process that
// has stopped reading needs SIGPIPE ignored, as the runtime does.
std::expected<CapturedProcess, std::string> RunCapturing(const std::filesystem::path& program,
                                                         std::span<const std::string> args,
                                                         std::string_view input,
                                                         std::uint64_t max_output,
                                                         const std::function<bool()>& cancelled);

}  // namespace llmp::platform

#endif  // LLMP_PLATFORM_PROCESS_H_
