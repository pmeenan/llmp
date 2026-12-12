// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Internal coordination between StartJob, RunCapturing and ReapExited so
// children spawned from any thread are never reaped out from under their
// spawner's own waitpid (D-074).

#ifndef LLMP_PLATFORM_REAPER_INTERNAL_H_
#define LLMP_PLATFORM_REAPER_INTERNAL_H_

#include <sys/types.h>

#include <mutex>

namespace llmp::platform::reaper_detail {

// Holds the unified child-claim mutex for the duration of a spawn+claim step.
class ScopedClaimLock {
 public:
  ScopedClaimLock();
  ScopedClaimLock(const ScopedClaimLock&) = delete;
  ScopedClaimLock& operator=(const ScopedClaimLock&) = delete;
  ~ScopedClaimLock();

  // Records `pid` as owned by the calling spawner (must be called while held).
  void Claim(pid_t pid);

 private:
  std::unique_lock<std::mutex> lock_;
};

// Releases a previously claimed child PID so ReapExited() may reap it (or
// after the spawner has already reaped it).
void ReleaseClaim(pid_t pid);

}  // namespace llmp::platform::reaper_detail

#endif  // LLMP_PLATFORM_REAPER_INTERNAL_H_
