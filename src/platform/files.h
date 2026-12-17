// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Small reads of the kernel's text interfaces (/proc, /sys) and of
// directories, with errors as values (D-066); a file's inode generation;
// and anonymous memory files.

#ifndef LLMP_PLATFORM_FILES_H_
#define LLMP_PLATFORM_FILES_H_

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>
#include <system_error>
#include <vector>

namespace llmp::platform {

inline constexpr std::size_t kSmallFileLimit = std::size_t{64} * 1024;

// Pins a pathname without opening the object for I/O (Linux O_PATH). `parent`
// is an open directory, or -1 for the working directory; absolute names ignore
// it. Links are followed unless follow_links is false, in which case a final
// link itself is pinned. The returned close-on-exec descriptor is the caller's
// to close; errno on failure. No ownership or permission policy is imposed.
std::expected<int, int> OpenPathReference(int parent, const char* name, bool follow_links = true);

// Opens the pinned object for reading only after checking that it is regular;
// never resolves its original pathname again. The reference is borrowed and
// must stay open throughout the call. EPERM for a non-regular object, EIO for
// an inconsistent identity/size, otherwise errno. The returned close-on-exec
// descriptor is independent of the reference and the caller's to close.
// Linux uses /proc/self/fd; failure to reopen is an error, never a pathname
// fallback, and a missing /proc is kNoProcfs, never ENOENT (the file is
// there: it is pinned). This pins identity, not file contents: writes can
// still change it.
// With direct true, request direct I/O; unsupported files return EINVAL.
std::expected<int, int> ReopenRegularFileForRead(int reference, bool direct = false);

// The reopen's error when the system has no usable /proc (a sandbox or chroot
// without it): EOPNOTSUPP.
inline constexpr int kNoProcfs = EOPNOTSUPP;

// The same identity-preserving reopen, optionally for reads and writes. Never
// creates or truncates an object, and checks its type before opening for I/O.
std::expected<int, int> ReopenRegularFile(int reference, bool write, bool direct = false);

// Reads a whole file of at most limit bytes, reading to its end rather
// than trusting its reported size, which /proc and /sys files misstate. A
// longer file is an error (std::errc::file_too_large).
std::expected<std::string, std::error_code> ReadSmallFile(const std::filesystem::path& path,
                                                          std::size_t limit = kSmallFileLimit);

// The first line of such a file, without its line ending or trailing
// whitespace.
std::expected<std::string, std::error_code> ReadFirstLine(const std::filesystem::path& path);

// The names in a directory, sorted bytewise.
std::expected<std::vector<std::string>, std::error_code> ListDirectory(
    const std::filesystem::path& path);

// The open file's inode generation, where its filesystem reports one
// (Linux's FS_IOC_GETVERSION: ext4, Btrfs and XFS do; overlayfs, tmpfs
// and NFS do not; macOS has st_gen, readable by root only). With st_dev
// and st_ino it tells a file from one that later reused its inode. The
// request's buffer is its declared size, a long: FUSE passes that size to
// its server and copies back as many bytes as the server replies with,
// and the whole buffer is the value, compared for equality only. None on
// any failure.
std::optional<std::uint64_t> FileGeneration(int fd);

// A file that lives in memory only, for a mapping several views share (the
// fake device memory's backing, providers/fake/): Linux's memfd_create;
// macOS would use shm_open and shm_unlink at once. Close-on-exec. errno on
// failure.
std::expected<int, int> OpenAnonymousMemoryFile(const char* name);

// The running executable file's identity: its size and modification time
// (nanoseconds since the epoch), which change when it is rebuilt, and its
// device, inode and inode generation (FileGeneration; unset where the
// filesystem reports none), which change when it is reinstalled: Linux's
// /proc/self/exe; macOS would use _NSGetExecutablePath. None on failure.
struct ExecutableStamp {
  std::uint64_t size = 0;
  std::int64_t modified_ns = 0;
  std::uint64_t device = 0;
  std::uint64_t inode = 0;
  std::optional<std::uint64_t> generation;
};
std::optional<ExecutableStamp> RunningExecutableStamp();

// The running executable's own path (Linux's /proc/self/exe, resolved), where
// a helper installed beside it is looked for. None on failure.
std::optional<std::filesystem::path> RunningExecutablePath();

// Atomically renames `from` to `to` without replacing an existing destination
// (Linux's renameat2(RENAME_NOREPLACE); macOS has renameatx_np(RENAME_EXCL)).
// Fails with std::errc::file_exists if `to` already exists.
std::expected<void, std::error_code> RenameNoReplace(const std::filesystem::path& from,
                                                     const std::filesystem::path& to);

// Atomically swaps two existing paths (renameat2 RENAME_EXCHANGE): each
// name then refers to what the other did, with no moment where either is
// absent. A filesystem without the operation fails with EINVAL.
std::expected<void, std::error_code> RenameExchange(const std::filesystem::path& a,
                                                    const std::filesystem::path& b);

// Unprivileged bytes available on the filesystem containing `path` (statvfs).
std::expected<std::uint64_t, std::error_code> FilesystemFreeBytes(
    const std::filesystem::path& path);
// The whole size of the filesystem containing `path` (statvfs: its blocks
// times their size), free or not.
std::expected<std::uint64_t, std::error_code> FilesystemCapacityBytes(
    const std::filesystem::path& path);

}  // namespace llmp::platform

#endif  // LLMP_PLATFORM_FILES_H_
