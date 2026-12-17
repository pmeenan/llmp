// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "platform/files.h"

#include <fcntl.h>
#include <linux/fs.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>
#include <system_error>
#include <vector>

namespace llmp::platform {
namespace {

std::error_code LastError() { return {errno, std::generic_category()}; }

}  // namespace

std::expected<int, int> OpenPathReference(int parent, const char* name, bool follow_links) {
  const int fd = ::openat(parent == -1 ? AT_FDCWD : parent, name,
                          O_PATH | O_CLOEXEC | (follow_links ? 0 : O_NOFOLLOW));
  if (fd < 0) return std::unexpected(errno);
  return fd;
}

std::expected<int, int> ReopenRegularFileForRead(int reference, bool direct) {
  return ReopenRegularFile(reference, false, direct);
}

std::expected<int, int> ReopenRegularFile(int reference, bool write, bool direct) {
  struct stat seen{};
  if (::fstat(reference, &seen) != 0) return std::unexpected(errno);
  if (!S_ISREG(seen.st_mode)) return std::unexpected(EPERM);
  if (seen.st_size < 0) return std::unexpected(EIO);
  // open(2)'s O_PATH reference holds the object even after rename/unlink.
  // Following this procfs magic link opens that object, not its former name.
  const std::string path = "/proc/self/fd/" + std::to_string(reference);
  const int fd = ::open(path.c_str(), (write ? O_RDWR : O_RDONLY) | O_CLOEXEC | O_NOCTTY |
                                          O_NONBLOCK | (direct ? O_DIRECT : 0));
  if (fd < 0) {
    // The reference is open, so its magic link exists wherever procfs is
    // mounted: ENOENT or ENOTDIR here means no usable /proc, never that
    // the file is absent (a caller would read that as "nothing there" and
    // remove what it keeps). Said as such, loudly.
    const int error = errno;
    return std::unexpected(error == ENOENT || error == ENOTDIR ? kNoProcfs : error);
  }
  struct stat status{};
  const bool stated = ::fstat(fd, &status) == 0;
  const int error = stated ? EIO : errno;
  if (!stated || !S_ISREG(status.st_mode) || status.st_size < 0 || status.st_dev != seen.st_dev ||
      status.st_ino != seen.st_ino) {
    (void)::close(fd);
    return std::unexpected(error);
  }
  return fd;
}

std::expected<std::string, std::error_code> ReadSmallFile(const std::filesystem::path& path,
                                                          std::size_t limit) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOCTTY | O_NONBLOCK);
  if (fd < 0) {
    return std::unexpected(LastError());
  }
  std::string text;
  std::error_code error;
  // One byte past the limit tells a file of exactly `limit` bytes from a longer one.
  text.resize(limit + 1);
  std::size_t size = 0;
  while (size < text.size()) {
    const ssize_t got = ::read(fd, text.data() + size, text.size() - size);
    if (got < 0) {
      if (errno == EINTR) {
        continue;
      }
      error = LastError();
      break;
    }
    if (got == 0) {
      break;
    }
    size += static_cast<std::size_t>(got);
  }
  (void)::close(fd);  // read-only: nothing to lose
  if (error) {
    return std::unexpected(error);
  }
  if (size > limit) {
    return std::unexpected(std::make_error_code(std::errc::file_too_large));
  }
  text.resize(size);
  return text;
}

std::expected<std::string, std::error_code> ReadFirstLine(const std::filesystem::path& path) {
  auto text = ReadSmallFile(path);
  if (!text) {
    return text;
  }
  std::string line = text->substr(0, text->find('\n'));
  const std::size_t end = line.find_last_not_of(" \t\r\n");
  line.resize(end == std::string::npos ? 0 : end + 1);
  return line;
}

std::expected<std::vector<std::string>, std::error_code> ListDirectory(
    const std::filesystem::path& path) {
  std::error_code error;
  std::filesystem::directory_iterator it(path, error);
  std::vector<std::string> names;
  for (const std::filesystem::directory_iterator end; !error && it != end; it.increment(error)) {
    names.push_back(it->path().filename().string());
  }
  if (error) {
    return std::unexpected(error);
  }
  std::ranges::sort(names);
  return names;
}

std::optional<std::uint64_t> FileGeneration(int fd) {
  long generation = 0;
  static_assert(sizeof generation >= _IOC_SIZE(FS_IOC_GETVERSION));
  if (::ioctl(fd, FS_IOC_GETVERSION, &generation) != 0) {
    return std::nullopt;
  }
  return static_cast<std::uint64_t>(generation);
}

std::expected<int, int> OpenAnonymousMemoryFile(const char* name) {
  const int fd = ::memfd_create(name, MFD_CLOEXEC);
  if (fd < 0) {
    return std::unexpected(errno);
  }
  return fd;
}

std::optional<ExecutableStamp> RunningExecutableStamp() {
  const int fd = ::open("/proc/self/exe", O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    return std::nullopt;
  }
  struct stat status{};
  if (::fstat(fd, &status) != 0 || !S_ISREG(status.st_mode)) {
    (void)::close(fd);
    return std::nullopt;
  }
  const std::optional<std::uint64_t> generation = FileGeneration(fd);
  (void)::close(fd);
  return ExecutableStamp{
      .size = static_cast<std::uint64_t>(status.st_size),
      .modified_ns = (static_cast<std::int64_t>(status.st_mtim.tv_sec) * 1'000'000'000) +
                     static_cast<std::int64_t>(status.st_mtim.tv_nsec),
      .device = static_cast<std::uint64_t>(status.st_dev),
      .inode = static_cast<std::uint64_t>(status.st_ino),
      .generation = generation};
}

std::optional<std::filesystem::path> RunningExecutablePath() {
  std::error_code ec;
  auto path = std::filesystem::read_symlink("/proc/self/exe", ec);
  if (ec || path.empty()) return std::nullopt;
  return path;
}

std::expected<void, std::error_code> RenameNoReplace(const std::filesystem::path& from,
                                                     const std::filesystem::path& to) {
  if (::renameat2(AT_FDCWD, from.c_str(), AT_FDCWD, to.c_str(), RENAME_NOREPLACE) != 0) {
    return std::unexpected(LastError());
  }
  return {};
}

std::expected<void, std::error_code> RenameExchange(const std::filesystem::path& a,
                                                    const std::filesystem::path& b) {
  if (::renameat2(AT_FDCWD, a.c_str(), AT_FDCWD, b.c_str(), RENAME_EXCHANGE) != 0) {
    return std::unexpected(LastError());
  }
  return {};
}

std::expected<std::uint64_t, std::error_code> FilesystemFreeBytes(
    const std::filesystem::path& path) {
  struct statvfs st{};
  if (::statvfs(path.c_str(), &st) != 0) {
    return std::unexpected(LastError());
  }
  const std::uint64_t unit = st.f_frsize != 0 ? static_cast<std::uint64_t>(st.f_frsize)
                                              : static_cast<std::uint64_t>(st.f_bsize);
  const std::uint64_t avail = static_cast<std::uint64_t>(st.f_bavail);
  std::uint64_t bytes = 0;
  if (__builtin_mul_overflow(avail, unit, &bytes)) {
    return std::numeric_limits<std::uint64_t>::max();
  }
  return bytes;
}

std::expected<std::uint64_t, std::error_code> FilesystemCapacityBytes(
    const std::filesystem::path& path) {
  struct statvfs st{};
  if (::statvfs(path.c_str(), &st) != 0) {
    return std::unexpected(LastError());
  }
  const std::uint64_t unit = st.f_frsize != 0 ? static_cast<std::uint64_t>(st.f_frsize)
                                              : static_cast<std::uint64_t>(st.f_bsize);
  std::uint64_t bytes = 0;
  if (__builtin_mul_overflow(static_cast<std::uint64_t>(st.f_blocks), unit, &bytes)) {
    return std::numeric_limits<std::uint64_t>::max();
  }
  return bytes;
}

}  // namespace llmp::platform
