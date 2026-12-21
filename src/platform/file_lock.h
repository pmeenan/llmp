// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Portable RAII exclusive file lock (flock on POSIX) with bounded retry
// timeout so CLI standalone inference and stdio MCP sessions serialize GPU
// access without fighting an active daemon or sibling process.

#ifndef LLMP_PLATFORM_FILE_LOCK_H_
#define LLMP_PLATFORM_FILE_LOCK_H_

#include <chrono>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <string>

namespace llmp::platform {

enum class LockError : std::uint8_t {
  kTimeout = 0,
  kIoError = 1,
};

struct LockFailure {
  LockError error = LockError::kIoError;
  std::string message;
};

class FileLock {
 public:
  FileLock(FileLock&& other) noexcept;
  FileLock& operator=(FileLock&& other) noexcept;
  FileLock(const FileLock&) = delete;
  FileLock& operator=(const FileLock&) = delete;
  ~FileLock();

  // Returns the default GPU lock path: `$XDG_RUNTIME_DIR/llmp-gpu.lock` when
  // set to an absolute path, otherwise `/tmp/llmp-gpu-<uid>.lock`.
  static std::filesystem::path DefaultGpuLockPath();

  // Opens or creates `path` (0600, O_CREAT | O_RDWR | O_CLOEXEC) and acquires
  // an exclusive non-blocking flock(LOCK_EX | LOCK_NB), polling until acquired
  // or `timeout` elapses:
  //   - timeout == 0: single non-blocking attempt
  //   - timeout > 0:  poll until deadline, returning LockError::kTimeout
  //   - timeout < 0:  wait indefinitely until acquired (or I/O error)
  // Automatically unlocks and closes the descriptor on destruction.
  static std::expected<FileLock, LockFailure> Acquire(
      const std::filesystem::path& path,
      std::chrono::milliseconds timeout = std::chrono::milliseconds{0});

  int fd() const noexcept { return fd_; }
  const std::filesystem::path& path() const noexcept { return path_; }

 private:
  FileLock(int fd, std::filesystem::path path) noexcept : fd_(fd), path_(std::move(path)) {}

  int fd_ = -1;
  std::filesystem::path path_;
};

}  // namespace llmp::platform

#endif  // LLMP_PLATFORM_FILE_LOCK_H_
