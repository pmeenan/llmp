// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "platform/file_lock.h"

#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <string>
#include <system_error>
#include <thread>
#include <utility>

namespace llmp::platform {
namespace {

constexpr auto kPollInterval = std::chrono::milliseconds(20);

std::string ErrnoText(int error) {
  return std::strerror(error);  // NOLINT(concurrency-mt-unsafe)
}

void ReleaseDescriptor(int fd) noexcept {
  if (fd >= 0) {
    (void)::flock(fd, LOCK_UN);
    (void)::close(fd);
  }
}

}  // namespace

FileLock::FileLock(FileLock&& other) noexcept
    : fd_(std::exchange(other.fd_, -1)), path_(std::move(other.path_)) {}

FileLock& FileLock::operator=(FileLock&& other) noexcept {
  if (this != &other) {
    ReleaseDescriptor(fd_);
    fd_ = std::exchange(other.fd_, -1);
    path_ = std::move(other.path_);
  }
  return *this;
}

FileLock::~FileLock() { ReleaseDescriptor(fd_); }

std::filesystem::path FileLock::DefaultGpuLockPath() {
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  if (const char* xdg = std::getenv("XDG_RUNTIME_DIR"); xdg != nullptr && xdg[0] == '/') {
    return std::filesystem::path(xdg) / "llmp-gpu.lock";
  }
  return std::filesystem::path(std::format("/tmp/llmp-gpu-{}.lock", ::getuid()));
}

std::expected<FileLock, LockFailure> FileLock::Acquire(const std::filesystem::path& path,
                                                       std::chrono::milliseconds timeout) {
  if (path.empty()) {
    return std::unexpected(
        LockFailure{.error = LockError::kIoError, .message = "lock file path must not be empty"});
  }
  if (path.has_parent_path()) {
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    if (ec) {
      return std::unexpected(LockFailure{
          .error = LockError::kIoError,
          .message = std::format("cannot create lock directory '{}': {}",
                                 path.parent_path().string(), ec.message())});
    }
  }

  const int fd = ::open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600);
  if (fd < 0) {
    return std::unexpected(
        LockFailure{.error = LockError::kIoError,
                    .message = std::format("cannot open lock file '{}': {}", path.string(),
                                           ErrnoText(errno))});
  }

  const bool wait_forever = timeout.count() < 0;
  const bool non_blocking = timeout.count() == 0;
  const auto deadline =
      wait_forever ? std::chrono::steady_clock::time_point::max()
                   : std::chrono::steady_clock::now() + timeout;

  for (;;) {
    if (::flock(fd, LOCK_EX | LOCK_NB) == 0) {
      return FileLock(fd, path);
    }
    const int err = errno;
    if (err == EINTR) {
      continue;
    }
    if (err == EWOULDBLOCK || err == EAGAIN) {
      if (non_blocking) {
        (void)::close(fd);
        return std::unexpected(LockFailure{
            .error = LockError::kTimeout,
            .message = std::format("lock '{}' is busy", path.string())});
      }
      if (!wait_forever) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
          (void)::close(fd);
          return std::unexpected(LockFailure{
              .error = LockError::kTimeout,
              .message = std::format("timed out waiting for lock '{}' after {} ms", path.string(),
                                     timeout.count())});
        }
        const auto remaining =
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now);
        std::this_thread::sleep_for(
            std::clamp(remaining, std::chrono::milliseconds(1), kPollInterval));
      } else {
        std::this_thread::sleep_for(kPollInterval);
      }
      continue;
    }
    (void)::close(fd);
    return std::unexpected(
        LockFailure{.error = LockError::kIoError,
                    .message = std::format("flock('{}') failed: {}", path.string(),
                                           ErrnoText(err))});
  }
}

}  // namespace llmp::platform
