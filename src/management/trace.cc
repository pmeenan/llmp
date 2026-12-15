// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "management/trace.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

#include "base/json.h"
#include "base/trace.h"
#include "platform/event_loop.h"
#include "platform/host_probe.h"
#include "platform/kept_files.h"

namespace llmp::management {
namespace {

namespace trace = base::trace;

constexpr std::string_view kPrefix = "trace-";
constexpr std::string_view kSuffix = ".json";
// A capture's events may take at most this share of the memory available
// at its start (D-102): its file, as large again for a page-in and about
// twice for an event with every argument, is read whole by a fetch, which
// copies it once more (ReadTrace).
constexpr std::uint64_t kCaptureShare = 4;

double Seconds(std::uint64_t ns) { return static_cast<double>(ns) / 1e9; }

TraceRefusal Refuse(int status, std::string message) {
  return {.status = status, .message = std::move(message)};
}

// trace-<UTC time to the millisecond>.json: what StopTrace names.
bool IsTraceName(std::string_view name) {
  if (name.size() > 64 || !name.starts_with(kPrefix) || !name.ends_with(kSuffix)) return false;
  return std::ranges::all_of(name, [](char c) {
    return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '-' ||
           c == '.';
  });
}

// The directory, opened (made 0700 if missing, its parents as the
// process's umask makes them).
std::expected<platform::OwnedDescriptor, TraceRefusal> OpenDir(const std::filesystem::path& dir) {
  std::error_code ec;
  std::filesystem::create_directories(dir.parent_path(), ec);
  const auto fd = platform::OpenPrivateDirectory(-1, dir.c_str());
  if (!fd) {
    return std::unexpected(
        // NOLINTNEXTLINE(concurrency-mt-unsafe)
        Refuse(500,
               std::format("the trace directory {}: {}", dir.string(), std::strerror(fd.error()))));
  }
  return platform::OwnedDescriptor(*fd);
}

// The directory as it is, for a read or a removal: never made (404 when
// missing, so neither creates it).
std::expected<platform::OwnedDescriptor, TraceRefusal> OpenExisting(
    const std::filesystem::path& dir) {
  const int fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (fd < 0) {
    if (errno == ENOENT) return std::unexpected(Refuse(404, "no such trace file"));
    return std::unexpected(
        // NOLINTNEXTLINE(concurrency-mt-unsafe)
        Refuse(500, std::format("the trace directory {}: {}", dir.string(), std::strerror(errno))));
  }
  return platform::OwnedDescriptor(fd);
}

// Whether `name` beneath `dir` is taken (by anything: a link is not
// followed). An error other than its absence is the write's to report.
bool Exists(int dir, const std::string& name) {
  struct stat st {};
  return ::fstatat(dir, name.c_str(), &st, AT_SYMLINK_NOFOLLOW) == 0;
}

// The recorder's state: the members every status reply begins with.
std::string RecorderFields() {
  const auto s = trace::Process().status();
  const std::uint64_t elapsed = s.recording ? trace::Now() - s.start_ns : 0;
  return std::format(
      "\"recording\":{},\"events\":{},\"dropped\":{},\"max_events\":{},\"max_bytes\":{},"
      "\"seconds\":{:.3f}",
      s.recording ? "true" : "false", s.events, s.dropped, s.max_events,
      s.max_events * sizeof(trace::Event), Seconds(elapsed));
}

}  // namespace

TraceReply TraceStatus(const std::filesystem::path& dir) {
  // The captures written: regular files named as StopTrace names them,
  // oldest first (by mtime, then name). A missing directory holds none.
  struct File {
    std::string name;
    std::uint64_t bytes = 0;
    std::int64_t mtime = 0;     // seconds, as listed
    std::int64_t mtime_ns = 0;  // within its second: the order of captures written in one
  };
  std::vector<File> files;
  const auto refused = [&](const std::error_code& ec) {
    return std::unexpected(
        Refuse(500, std::format("listing the trace directory {}: {}", dir.string(), ec.message())));
  };
  std::error_code ec;
  std::filesystem::directory_iterator it(dir, ec);
  if (ec && ec != std::errc::no_such_file_or_directory) return refused(ec);
  // Advanced with increment(ec): the build has no exceptions to throw.
  for (; !ec && it != std::filesystem::directory_iterator(); it.increment(ec)) {
    std::string name = it->path().filename().string();
    struct stat st {};
    if (!IsTraceName(name) ||
        ::fstatat(AT_FDCWD, it->path().c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0 ||
        !S_ISREG(st.st_mode)) {
      continue;
    }
    files.push_back({.name = std::move(name),
                     .bytes = static_cast<std::uint64_t>(st.st_size),
                     .mtime = static_cast<std::int64_t>(st.st_mtim.tv_sec),
                     .mtime_ns = static_cast<std::int64_t>(st.st_mtim.tv_nsec)});
  }
  if (ec && ec != std::errc::no_such_file_or_directory) return refused(ec);
  std::ranges::sort(files, [](const File& a, const File& b) {
    return std::tie(a.mtime, a.mtime_ns, a.name) < std::tie(b.mtime, b.mtime_ns, b.name);
  });
  std::string reply = "{" + RecorderFields() + ",\"files\":[";
  for (std::size_t i = 0; i < files.size(); ++i) {
    if (i != 0) reply += ',';
    reply += "{\"name\":";
    base::json::AppendQuoted(files[i].name, reply);
    reply += std::format(",\"bytes\":{},\"mtime\":{}}}", files[i].bytes, files[i].mtime);
  }
  reply += "]}\n";
  return reply;
}

TraceReply StartTrace(std::string_view body) {
  const std::optional<std::uint64_t> available = platform::AvailableMemoryBytes();
  std::optional<std::uint64_t> max_bytes;
  if (body.find_first_not_of(" \t\r\n") != std::string_view::npos) {
    auto doc = base::json::Parse(body);
    if (!doc || !doc->root().is_object()) {
      return std::unexpected(Refuse(400, "the trace start body must be a JSON object"));
    }
    if (const auto given = doc->root().find("max_bytes")) {
      max_bytes = given->uint64();
      if (!max_bytes || *max_bytes < sizeof(trace::Event)) {
        return std::unexpected(
            Refuse(400, std::format("max_bytes must be an integer of at least {} (one event)",
                                    sizeof(trace::Event))));
      }
    }
  }
  if (!available) {
    return std::unexpected(
        Refuse(503, "the host's available memory is unknown, so a capture cannot be bounded"));
  }
  if (!max_bytes) {
    max_bytes = std::max<std::uint64_t>(*available / 64, sizeof(trace::Event));
  } else if (*max_bytes > *available / kCaptureShare) {
    return std::unexpected(Refuse(
        400, std::format("max_bytes {} exceeds 1/{} of the host memory available now ({} bytes): "
                         "its file, up to about twice as large, is read whole and copied by a "
                         "fetch",
                         *max_bytes, kCaptureShare, *available)));
  }
  if (!trace::Process().Start(static_cast<std::size_t>(*max_bytes / sizeof(trace::Event)))) {
    return std::unexpected(Refuse(409, "a trace capture is already recording"));
  }
  return "{" + RecorderFields() + "}\n";
}

TraceReply StopTrace(const std::filesystem::path& dir) {
  auto capture = trace::Process().Stop();
  if (!capture) {
    return std::unexpected(Refuse(409, "no trace capture is recording"));
  }
  const auto opened = OpenDir(dir);
  if (!opened) return std::unexpected(opened.error());
  const int dfd = opened->get();
  // Named by the UTC time; a name taken (a stop in the same millisecond, or
  // a clock stepped back) gets a counter, never overwriting a capture.
  const auto now = std::chrono::floor<std::chrono::milliseconds>(std::chrono::system_clock::now());
  const std::string stem = std::format("{}{:%Y%m%dT%H%M%S}Z", kPrefix, now);
  std::string name = std::format("{}{}", stem, kSuffix);
  for (unsigned n = 2; Exists(dfd, name); ++n) name = std::format("{}-{}{}", stem, n, kSuffix);
  // Streamed in pieces into `name`.tmp (never a capture's name, so never
  // listed or served), synced, then renamed: the document is never whole
  // in memory, and a crash or a full filesystem leaves no partial capture.
  const std::string temporary = name + ".tmp";
  const auto made = platform::OpenPrivateFile(dfd, temporary.c_str(),
                                              {.write = true, .create = true, .truncate = true});
  if (!made) {
    return std::unexpected(
        // NOLINTNEXTLINE(concurrency-mt-unsafe)
        Refuse(500, std::format("writing {}: {}: the capture was discarded",
                                (dir / temporary).string(), std::strerror(made.error()))));
  }
  const platform::OwnedDescriptor file(made->fd);
  std::uint64_t bytes = 0;
  int failed = 0;
  const bool streamed =
      trace::WriteChromeJson(*capture, "llmp-runtime", [&](std::string_view piece) {
        while (!piece.empty()) {
          const ssize_t n = ::write(file.get(), piece.data(), piece.size());
          if (n < 0 && errno == EINTR) continue;
          if (n <= 0) {
            failed = n < 0 ? errno : EIO;
            return false;
          }
          piece.remove_prefix(static_cast<std::size_t>(n));
          bytes += static_cast<std::uint64_t>(n);
        }
        return true;
      });
  if (streamed && ::fsync(file.get()) != 0) failed = errno;
  if (streamed && failed == 0 && ::renameat(dfd, temporary.c_str(), dfd, name.c_str()) != 0) {
    failed = errno;
  }
  if (!streamed || failed != 0) {
    (void)::unlinkat(dfd, temporary.c_str(), 0);
    if (failed == ENOSPC || failed == EDQUOT) {
      return std::unexpected(Refuse(
          507, std::format("the trace filled the filesystem beneath {} after {} bytes: the capture "
                           "was discarded",
                           dir.string(), bytes)));
    }
    return std::unexpected(Refuse(
        // NOLINTNEXTLINE(concurrency-mt-unsafe)
        500, std::format("writing {}: {}: the capture was discarded", (dir / name).string(),
                         std::strerror(failed))));
  }
  (void)platform::SyncDirectory(dfd);
  std::string reply = "{\"file\":";
  base::json::AppendQuoted(name, reply);
  reply += ",\"path\":";
  base::json::AppendQuoted((dir / name).string(), reply);
  reply += std::format(",\"bytes\":{},\"events\":{},\"dropped\":{},\"seconds\":{:.3f}}}\n",
                       bytes, capture->events.size(), capture->dropped,
                       Seconds(capture->stop_ns - capture->start_ns));
  return reply;
}

TraceReply ReadTrace(const std::filesystem::path& dir, std::string_view name) {
  if (!IsTraceName(name)) {
    return std::unexpected(Refuse(400, "not a trace file's name"));
  }
  // The reply copies the bytes read once more (SendResponse): at most half
  // the memory available, which must be known (as for a start).
  const std::optional<std::uint64_t> available = platform::AvailableMemoryBytes();
  if (!available) {
    return std::unexpected(
        Refuse(503, "the host's available memory is unknown, so a fetch cannot be bounded"));
  }
  const auto opened = OpenExisting(dir);
  if (!opened) return std::unexpected(opened.error());
  const auto limit = static_cast<std::size_t>(*available / 2);
  auto text = platform::ReadPrivateFile(opened->get(), std::string(name).c_str(), limit);
  if (!text) {
    if (text.error() == ENOENT) return std::unexpected(Refuse(404, "no such trace file"));
    if (text.error() == EFBIG) {
      return std::unexpected(Refuse(507, "the trace file is larger than the memory available"));
    }
    // NOLINTNEXTLINE(concurrency-mt-unsafe)
    return std::unexpected(
        Refuse(500, std::format("reading {}: {}", name, std::strerror(text.error()))));
  }
  return std::move(*text);
}

TraceReply DeleteTrace(const std::filesystem::path& dir, std::string_view name) {
  if (!IsTraceName(name)) {
    return std::unexpected(Refuse(400, "not a trace file's name"));
  }
  const auto opened = OpenExisting(dir);
  if (!opened) return std::unexpected(opened.error());
  const std::string file(name);
  struct stat st {};
  if (::fstatat(opened->get(), file.c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0) {
    if (errno == ENOENT) return std::unexpected(Refuse(404, "no such trace file"));
    // NOLINTNEXTLINE(concurrency-mt-unsafe)
    return std::unexpected(Refuse(500, std::format("{}: {}", name, std::strerror(errno))));
  }
  if (!S_ISREG(st.st_mode)) {
    return std::unexpected(Refuse(409, "not a trace file: the name is not a regular file"));
  }
  if (::unlinkat(opened->get(), file.c_str(), 0) != 0) {
    if (errno == ENOENT) return std::unexpected(Refuse(404, "no such trace file"));
    // NOLINTNEXTLINE(concurrency-mt-unsafe)
    return std::unexpected(Refuse(500, std::format("removing {}: {}", name, std::strerror(errno))));
  }
  std::string reply = "{\"deleted\":";
  base::json::AppendQuoted(name, reply);
  reply += std::format(",\"bytes\":{}}}\n", static_cast<std::uint64_t>(st.st_size));
  return reply;
}

}  // namespace llmp::management
