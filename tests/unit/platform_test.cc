// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The platform module: small file reads and the host probe, on fake /proc,
// /sys and /dev trees; the direct-I/O opens, the event loop, signal watch,
// random bytes and available memory.

#include <fcntl.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <functional>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>

#include "base/report.h"
#include "platform/direct_io.h"
#include "platform/event_loop.h"
#include "platform/files.h"
#include "platform/host_probe.h"
#include "platform/interfaces.h"
#include "platform/memory_pressure.h"
#include "platform/paths.h"
#include "platform/process.h"
#include "platform/sockets.h"

namespace {

namespace fs = std::filesystem;
using ::testing::AnyOf;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;

// A directory for one test's fake tree, removed afterwards.
class FakeRoot {
 public:
  FakeRoot() {
    std::string pattern = (fs::path(::testing::TempDir()) / "llmp-platform-XXXXXX").string();
    if (::mkdtemp(pattern.data()) != nullptr) {
      path_ = pattern;
    } else {
      ADD_FAILURE() << "cannot create a directory from " << pattern;
    }
  }
  FakeRoot(const FakeRoot&) = delete;
  FakeRoot& operator=(const FakeRoot&) = delete;
  FakeRoot(FakeRoot&&) = delete;
  FakeRoot& operator=(FakeRoot&&) = delete;
  ~FakeRoot() {
    if (!path_.empty()) {
      std::error_code error;
      fs::remove_all(path_, error);
    }
  }

  const fs::path& path() const { return path_; }

  // Writes text to a file below the root, creating its directories.
  // Nothing is created outside a root that exists.
  void Write(std::string_view name, std::string_view text) const {
    ASSERT_FALSE(path_.empty());
    const fs::path file = path_ / name;
    std::error_code error;
    fs::create_directories(file.parent_path(), error);
    ASSERT_FALSE(error) << error.message();
    std::ofstream out(file, std::ios::binary);
    out << text;
    ASSERT_TRUE(out.good()) << file;
  }

  void Directory(std::string_view name) const {
    ASSERT_FALSE(path_.empty());
    std::error_code error;
    fs::create_directories(path_ / name, error);
    ASSERT_FALSE(error) << error.message();
  }

 private:
  fs::path path_;
};

// The value of a line in a report section, or nullopt.
std::optional<std::string> Value(const llmp::base::Report& report, std::string_view title,
                                 std::string_view key) {
  for (const auto& section : report.sections) {
    if (section.title != title) {
      continue;
    }
    for (const auto& line : section.lines) {
      if (line.key == key) {
        return line.value;
      }
    }
  }
  return std::nullopt;
}

TEST(Files, ReopensPinnedRegularFileAfterReplacementOrUnlink) {
  for (const auto* replacement : {"regular", "fifo", "device", "absent"}) {
    SCOPED_TRACE(replacement);
    const FakeRoot root;
    root.Write("original", "original bytes");
    const auto path = root.path() / "original";
    auto pinned = llmp::platform::OpenPathReference(-1, path.c_str());
    ASSERT_TRUE(pinned.has_value());
    struct stat before{};
    ASSERT_EQ(::fstat(*pinned, &before), 0);
    EXPECT_NE(::fcntl(*pinned, F_GETFD) & FD_CLOEXEC, 0);
    ASSERT_TRUE(fs::remove(path));
    if (std::string_view(replacement) == "regular") root.Write("original", "replacement bytes");
    if (std::string_view(replacement) == "fifo") ASSERT_EQ(::mkfifo(path.c_str(), 0600), 0);
    if (std::string_view(replacement) == "device") fs::create_symlink("/dev/zero", path);
    auto opened = llmp::platform::ReopenRegularFileForRead(*pinned);
    EXPECT_TRUE(opened.has_value());
    // The reference is borrowed, and the readable descriptor survives its close.
    EXPECT_NE(::fcntl(*pinned, F_GETFD), -1);
    EXPECT_EQ(::close(*pinned), 0);
    ASSERT_TRUE(opened.has_value());
    struct stat after{};
    EXPECT_EQ(::fstat(*opened, &after), 0);
    EXPECT_EQ(before.st_dev, after.st_dev);
    EXPECT_EQ(before.st_ino, after.st_ino);
    EXPECT_NE(::fcntl(*opened, F_GETFD) & FD_CLOEXEC, 0);
    std::array<char, 32> bytes{};
    const auto count = ::read(*opened, bytes.data(), bytes.size());
    EXPECT_EQ(count, 14);
    EXPECT_EQ(std::string_view(bytes.data(), 14), "original bytes");
    EXPECT_EQ(::close(*opened), 0);
  }
}

TEST(Files, PathReferencesFollowLinksOnlyWhenRequested) {
  const FakeRoot root;
  root.Write("blob", "hello");
  fs::create_symlink("blob", root.path() / "snapshot");
  const int directory = ::open(root.path().c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  ASSERT_GE(directory, 0);
  for (bool follow : {true, false}) {
    auto pinned = llmp::platform::OpenPathReference(directory, "snapshot", follow);
    ASSERT_TRUE(pinned.has_value());
    auto opened = llmp::platform::ReopenRegularFileForRead(*pinned);
    if (follow) {
      EXPECT_TRUE(opened.has_value());
      if (opened) EXPECT_EQ(::close(*opened), 0);
    } else {
      ASSERT_FALSE(opened.has_value());
      EXPECT_EQ(opened.error(), EPERM);
    }
    EXPECT_EQ(::close(*pinned), 0);
  }
  EXPECT_EQ(::close(directory), 0);
  fs::remove(root.path() / "blob");
  auto dangling = llmp::platform::OpenPathReference(-1, (root.path() / "snapshot").c_str());
  ASSERT_FALSE(dangling.has_value());
  EXPECT_EQ(dangling.error(), ENOENT);
  auto missing = llmp::platform::OpenPathReference(-1, (root.path() / "blob").c_str());
  ASSERT_FALSE(missing.has_value());
  EXPECT_EQ(missing.error(), ENOENT);
}

TEST(Files, RefusesNonRegularReferencesWithoutOpeningThemForIo) {
  const FakeRoot root;
  const auto fifo = root.path() / "fifo";
  ASSERT_EQ(::mkfifo(fifo.c_str(), 0600), 0);
  for (const auto& path : {fifo, root.path(), fs::path("/dev/null")}) {
    auto pinned = llmp::platform::OpenPathReference(-1, path.c_str());
    ASSERT_TRUE(pinned.has_value());
    // A FIFO opened for reading would let this writer connect. A reference
    // must not do so, and refusing the subsequent reopen must leave it alone.
    if (path == fifo) {
      const int writer = ::open(fifo.c_str(), O_WRONLY | O_NONBLOCK | O_CLOEXEC);
      EXPECT_EQ(writer, -1);
      if (writer < 0)
        EXPECT_EQ(errno, ENXIO);
      else
        (void)::close(writer);
    }
    auto opened = llmp::platform::ReopenRegularFileForRead(*pinned);
    EXPECT_FALSE(opened.has_value());
    if (!opened)
      EXPECT_EQ(opened.error(), EPERM);
    else
      (void)::close(*opened);
    EXPECT_NE(::fcntl(*pinned, F_GETFD), -1);
    EXPECT_EQ(::close(*pinned), 0);
  }
  auto invalid = llmp::platform::ReopenRegularFileForRead(-1);
  ASSERT_FALSE(invalid.has_value());
  EXPECT_EQ(invalid.error(), EBADF);
}

TEST(Files, ReadSmallFile) {
  const FakeRoot root;
  ASSERT_FALSE(root.path().empty());
  root.Write("a", "hello\nworld\n");
  EXPECT_EQ(llmp::platform::ReadSmallFile(root.path() / "a"), "hello\nworld\n");
  root.Write("empty", "");
  EXPECT_EQ(llmp::platform::ReadSmallFile(root.path() / "empty"), "");
}

TEST(Files, ReadSmallFileLimit) {
  const FakeRoot root;
  root.Write("four", "1234");
  EXPECT_EQ(llmp::platform::ReadSmallFile(root.path() / "four", 4), "1234");
  const auto longer = llmp::platform::ReadSmallFile(root.path() / "four", 3);
  ASSERT_FALSE(longer);
  EXPECT_EQ(longer.error(), std::errc::file_too_large);
}

TEST(Files, ReadSmallFileErrors) {
  const FakeRoot root;
  const auto missing = llmp::platform::ReadSmallFile(root.path() / "missing");
  ASSERT_FALSE(missing);
  EXPECT_EQ(missing.error(), std::errc::no_such_file_or_directory);
  const auto directory = llmp::platform::ReadSmallFile(root.path());
  ASSERT_FALSE(directory);
  EXPECT_EQ(directory.error(), std::errc::is_a_directory);
}

TEST(Files, ReadFirstLine) {
  const FakeRoot root;
  root.Write("a", "580.178.04  \r\nnext\n");
  EXPECT_EQ(llmp::platform::ReadFirstLine(root.path() / "a"), "580.178.04");
  root.Write("b", "no newline");
  EXPECT_EQ(llmp::platform::ReadFirstLine(root.path() / "b"), "no newline");
  root.Write("c", "\n");
  EXPECT_EQ(llmp::platform::ReadFirstLine(root.path() / "c"), "");
  EXPECT_FALSE(llmp::platform::ReadFirstLine(root.path() / "missing"));
}

TEST(Files, ListDirectory) {
  const FakeRoot root;
  root.Write("d/b", "");
  root.Write("d/a", "");
  root.Directory("d/C");
  EXPECT_THAT(llmp::platform::ListDirectory(root.path() / "d").value(), ElementsAre("C", "a", "b"));
  root.Directory("empty");
  EXPECT_THAT(llmp::platform::ListDirectory(root.path() / "empty").value(), IsEmpty());
  const auto missing = llmp::platform::ListDirectory(root.path() / "missing");
  ASSERT_FALSE(missing);
  EXPECT_EQ(missing.error(), std::errc::no_such_file_or_directory);
}

TEST(MemoryPressure, ParsesTheStallLines) {
  using llmp::platform::ParsePressure;
  const auto stall = ParsePressure(
      "some avg10=1.50 avg60=0.10 avg300=0.00 total=1234\n"
      "full avg10=0.25 avg60=0.00 avg300=0.00 total=56\n");
  ASSERT_TRUE(stall.has_value());
  const auto parsed = stall.value_or(llmp::platform::PressureStall{});
  EXPECT_DOUBLE_EQ(parsed.some_avg10, 1.5);
  EXPECT_DOUBLE_EQ(parsed.full_avg10, 0.25);
  EXPECT_FALSE(ParsePressure("some avg10=1.50 avg60=0.10 avg300=0.00 total=1\n").has_value());
  EXPECT_FALSE(ParsePressure("some avg10=x\nfull avg10=0.00\n").has_value());
  EXPECT_FALSE(ParsePressure("some avg10=101.0\nfull avg10=0.00\n").has_value());
  EXPECT_FALSE(ParsePressure("somewhere avg10=1.0\nfull avg10=0.00\n").has_value());
  EXPECT_FALSE(ParsePressure("").has_value());
  // This host's, when it has PSI: both lines, each a share in [0, 100].
  const auto now = llmp::platform::ReadMemoryPressure();
  if (now.stall) {
    EXPECT_LE(now.stall->full_avg10, 100.0);
    EXPECT_GE(now.stall->some_avg10, 0.0);
  }
}

// RE-057: MemFree, Cached and MemAvailable read together, and an
// allocation counted cache bound only when the cache is large and MemFree
// falls short of it.
TEST(MemoryPressure, HostMemoryAndCacheBound) {
  using llmp::platform::CacheBound;
  using llmp::platform::HostMemory;
  using llmp::platform::kLargePageCache;
  using llmp::platform::ParseHostMemory;
  const auto read = ParseHostMemory(
      "MemTotal:       127598704 kB\nMemFree:        18000000 kB\n"
      "MemAvailable:   121610652 kB\nBuffers:            1024 kB\n"
      "Cached:         104000000 kB\nSwapCached:         2048 kB\n");
  ASSERT_TRUE(read.has_value());
  const HostMemory m = read.value_or(HostMemory{});
  EXPECT_EQ(m.free, std::uint64_t{18000000} * 1024);
  EXPECT_EQ(m.cached, std::uint64_t{104000000} * 1024);  // not SwapCached
  EXPECT_EQ(m.available, std::uint64_t{121610652} * 1024);
  EXPECT_FALSE(ParseHostMemory("MemFree: 1 kB\nMemAvailable: 2 kB\n").has_value());
  EXPECT_FALSE(
      ParseHostMemory("MemFree: 1 kB\nSwapCached: 3 kB\nMemAvailable: 2 kB\n").has_value());
  EXPECT_FALSE(ParseHostMemory("").has_value());
  EXPECT_EQ(llmp::platform::DescribeHostMemory(HostMemory{.free = std::uint64_t{3} << 29U,
                                                          .cached = std::uint64_t{104} << 30U,
                                                          .available = std::uint64_t{120} << 30U}),
            "MemFree 1.5 GiB, Cached 104.0 GiB, MemAvailable 120.0 GiB");

  constexpr std::uint64_t kGiB = std::uint64_t{1} << 30U;
  const std::uint64_t coming = std::uint64_t{64} << 20U;
  // A large cache: bound below the allocation, free at it.
  EXPECT_TRUE(CacheBound({.free = coming - 1, .cached = kLargePageCache}, coming));
  EXPECT_FALSE(CacheBound({.free = coming, .cached = kLargePageCache}, coming));
  EXPECT_TRUE(CacheBound({.free = 0, .cached = 100 * kGiB}, 90 * kGiB));
  EXPECT_FALSE(CacheBound({.free = 95 * kGiB, .cached = 100 * kGiB}, 90 * kGiB));
  // A small cache never is: low MemFree there is memory in use, not cache.
  EXPECT_FALSE(CacheBound({.free = 0, .cached = kLargePageCache - 1}, coming));
  EXPECT_TRUE(CacheBound({.free = 0, .cached = kLargePageCache}, UINT64_MAX));
  EXPECT_TRUE(ParseHostMemory("MemFree: 1 kB\nCached: 3 kB\nMemAvailable: 2 kB\n").has_value());
  // This host's, where /proc/meminfo says.
  if (const auto now = llmp::platform::ReadHostMemory(); now) {
    EXPECT_GT(now->available, 0U);
  }
}

// RE-057's stall counters: every allocstall_ zone summed, compaction stalls
// and swap traffic; unknown without them.
TEST(MemoryPressure, ReclaimCounters) {
  using llmp::platform::ParseReclaimCounters;
  const auto read = ParseReclaimCounters(
      "nr_free_pages 123\npswpin 781747\npswpout 433854\nallocstall_dma 0\n"
      "allocstall_normal 2728\nallocstall_movable 20811\ncompact_stall 46780\n"
      "compact_fail 12\npgscan_direct 6674070\n");
  ASSERT_TRUE(read.has_value());
  const auto c = read.value_or(llmp::platform::ReclaimCounters{});
  EXPECT_EQ(c.reclaim_stalls, 2728U + 20811U);
  EXPECT_EQ(c.compaction_stalls, 46780U);
  EXPECT_EQ(c.swapped_in, 781747U);
  EXPECT_EQ(c.swapped_out, 433854U);
  // Any one of them is enough (compact_stall needs CONFIG_COMPACTION).
  const auto swap_only = ParseReclaimCounters("pswpin 1\npswpout 2\n");
  ASSERT_TRUE(swap_only.has_value());
  EXPECT_EQ(swap_only.value_or(llmp::platform::ReclaimCounters{}).compaction_stalls, 0U);
  EXPECT_FALSE(ParseReclaimCounters("compact_stall x\nnr_free_pages 3\n").has_value());
  EXPECT_FALSE(ParseReclaimCounters("").has_value());
}

// The per-CPU lists' free pages MemAvailable misses (RE-024, RE-052): every
// pageset's count, summed; nothing else in /proc/zoneinfo is named so.
TEST(Meminfo, PerCpuListPages) {
  constexpr std::string_view kZoneinfo =
      "Node 0, zone   Normal\n"
      "  pages free     27598201\n"
      "        min      11063\n"
      "  pagesets\n"
      "    cpu: 0\n"
      "              count:    41210\n"
      "              high:     198125\n"
      "              batch:    63\n"
      "  vm stats threshold: 125\n"
      "    cpu: 1\n"
      "              count: 7\n"
      "Node 0, zone      DMA\n"
      "  pagesets\n"
      "    cpu: 0\n"
      "              count:    0\n";
  using llmp::platform::PerCpuListPages;
  EXPECT_EQ(PerCpuListPages(kZoneinfo), std::uint64_t{41217});
  EXPECT_EQ(PerCpuListPages("Node 0, zone DMA\n  pages free 3\n"), std::nullopt);
  EXPECT_EQ(PerCpuListPages("  count: x\n"), std::nullopt);
  EXPECT_EQ(PerCpuListPages("  count: 18446744073709551615\n  count: 1\n"), std::nullopt);
  EXPECT_EQ(PerCpuListPages(""), std::nullopt);
  // This host's reading, when it has one, is at least MemAvailable's.
  const auto meminfo = llmp::platform::ReadSmallFile("/proc/meminfo");
  const auto available = llmp::platform::AvailableMemoryBytes();
  if (meminfo && available) {
    const auto plain = llmp::platform::MeminfoBytes(*meminfo, "MemAvailable");
    ASSERT_TRUE(plain);
    EXPECT_GT(*available + (std::uint64_t{1} << 30U), *plain);
  }
}

TEST(Meminfo, Values) {
  constexpr std::string_view kMeminfo =
      "MemTotal:       127598832 kB\n"
      "MemFree:        1 kB\n"
      "MemAvailable:   123791920 kB\n"
      "HugePages_Total:       0\n";
  using llmp::platform::MeminfoBytes;
  EXPECT_EQ(MeminfoBytes(kMeminfo, "MemTotal"), std::uint64_t{127598832} * 1024);
  EXPECT_EQ(MeminfoBytes(kMeminfo, "MemAvailable"), std::uint64_t{123791920} * 1024);
  EXPECT_EQ(MeminfoBytes(kMeminfo, "HugePages_Total"), 0U);
  EXPECT_EQ(MeminfoBytes(kMeminfo, "Mem"), std::nullopt);
  EXPECT_EQ(MeminfoBytes(kMeminfo, "SwapTotal"), std::nullopt);
  EXPECT_EQ(MeminfoBytes("MemTotal: 12 MB\n", "MemTotal"), std::nullopt);
  EXPECT_EQ(MeminfoBytes("MemTotal: x kB\n", "MemTotal"), std::nullopt);
  EXPECT_EQ(MeminfoBytes("MemTotal: 18014398509481984 kB\n", "MemTotal"), std::nullopt);
  EXPECT_EQ(MeminfoBytes("MemTotal: 99999999999999999999 kB\n", "MemTotal"), std::nullopt);
  EXPECT_EQ(MeminfoBytes("", "MemTotal"), std::nullopt);
}

TEST(KernelModule, Found) {
  const FakeRoot root;
  root.Write("sys/module/nvidia/version", "580.178.04\n");
  root.Directory("sys/module/nvidia_uvm");
  const auto nvidia = llmp::platform::FindKernelModule(root.path(), "nvidia");
  EXPECT_TRUE(nvidia.loaded);
  EXPECT_EQ(nvidia.version, "580.178.04");
  const auto uvm = llmp::platform::FindKernelModule(root.path(), "nvidia_uvm");
  EXPECT_TRUE(uvm.loaded);
  EXPECT_EQ(uvm.version, "");
  const auto fs_module = llmp::platform::FindKernelModule(root.path(), "nvidia_fs");
  EXPECT_FALSE(fs_module.loaded);
}

// A Spark-like tree: two RDMA devices, one port each.
void WriteSparkLike(const FakeRoot& root) {
  root.Write("proc/meminfo", "MemTotal: 127598832 kB\nMemAvailable: 123791920 kB\n");
  root.Write("proc/sys/fs/protected_hardlinks", "1\n");
  for (const auto& [device, netdev, verbs, state] :
       {std::tuple{"rocep1s0f0", "enp1s0f0np0", "uverbs0", "1: DOWN"},
        std::tuple{"rocep1s0f1", "enp1s0f1np1", "uverbs1", "4: ACTIVE"}}) {
    const std::string dir = std::string("sys/class/infiniband/") + device;
    root.Write(dir + "/ports/1/state", std::string(state) + "\n");
    root.Write(dir + "/ports/1/link_layer", "Ethernet\n");
    root.Write(dir + "/ports/1/rate", "200 Gb/sec (2X NDR)\n");
    root.Directory(dir + "/device/net/" + netdev);
    root.Directory(dir + "/device/infiniband_verbs/" + verbs);
    root.Write(std::string("dev/infiniband/") + verbs, "");
  }
  root.Write("dev/infiniband/rdma_cm", "");
}

TEST(DescribeHost, SparkLike) {
  const FakeRoot root;
  WriteSparkLike(root);
  llmp::base::Report report;
  llmp::platform::DescribeHost(root.path(), report);
  EXPECT_EQ(Value(report, "host", "memory"), "121.7 GiB total, 118.1 GiB available");
  EXPECT_EQ(Value(report, "host", "fs.protected_hardlinks"), "1");
  EXPECT_TRUE(Value(report, "host", "glibc"));
  EXPECT_TRUE(Value(report, "host", "kernel"));
  EXPECT_EQ(Value(report, "host", "page size"),
            llmp::base::FormatBytes(static_cast<std::uint64_t>(::sysconf(_SC_PAGESIZE))));
  EXPECT_EQ(Value(report, "RDMA", "rocep1s0f0 port 1"),
            "DOWN, Ethernet, 200 Gb/sec (2X NDR), enp1s0f0np0, /dev/infiniband/uverbs0 read-write");
  EXPECT_EQ(
      Value(report, "RDMA", "rocep1s0f1 port 1"),
      "ACTIVE, Ethernet, 200 Gb/sec (2X NDR), enp1s0f1np1, /dev/infiniband/uverbs1 read-write");
  EXPECT_EQ(Value(report, "RDMA", "/dev/infiniband/rdma_cm"), "read-write");
  EXPECT_EQ(Value(report, "RDMA", "device access checked for"),
            "uid " + std::to_string(::geteuid()));
  EXPECT_THAT(report.problems, IsEmpty());
  EXPECT_THAT(report.warnings, IsEmpty());
}

TEST(DescribeHost, NothingThere) {
  const FakeRoot root;
  llmp::base::Report report;
  llmp::platform::DescribeHost(root.path(), report);
  EXPECT_EQ(Value(report, "host", "memory"), "unknown");
  EXPECT_EQ(Value(report, "host", "fs.protected_hardlinks"), "unknown");
  EXPECT_EQ(Value(report, "RDMA", "devices"), "none");
  EXPECT_THAT(report.problems, IsEmpty());
  ASSERT_EQ(report.warnings.size(), 2U);
  EXPECT_THAT(report.warnings[0], HasSubstr("cannot read /proc/meminfo"));
  EXPECT_THAT(report.warnings[1], HasSubstr("cannot read fs.protected_hardlinks"));
}

TEST(DescribeHost, Warnings) {
  const FakeRoot root;
  root.Write("proc/meminfo", "MemFree: 1 kB\n");
  root.Write("proc/sys/fs/protected_hardlinks", "0\n");
  root.Write("sys/class/infiniband/mlx5_0/ports/1/state", "4: ACTIVE\n");
  root.Directory("sys/class/infiniband/mlx5_0/device/infiniband_verbs/uverbs0");
  root.Directory("sys/class/infiniband/mlx5_1");  // no ports
  llmp::base::Report report;
  llmp::platform::DescribeHost(root.path(), report);
  EXPECT_EQ(Value(report, "RDMA", "mlx5_0 port 1"),
            "ACTIVE, unknown link layer, unknown rate, /dev/infiniband/uverbs0 No such file or "
            "directory");
  EXPECT_EQ(Value(report, "RDMA", "mlx5_1"), "no ports");
  EXPECT_EQ(Value(report, "RDMA", "/dev/infiniband/rdma_cm"), "No such file or directory");
  EXPECT_THAT(report.problems, IsEmpty());
  ASSERT_EQ(report.warnings.size(), 5U);
  EXPECT_EQ(report.warnings[0], "/proc/meminfo has no MemTotal or MemAvailable");
  EXPECT_THAT(report.warnings[1], HasSubstr("fs.protected_hardlinks is 0, not 1"));
  EXPECT_THAT(report.warnings[2], HasSubstr("RDMA device mlx5_0: this user cannot open "
                                            "/dev/infiniband/uverbs0"));
  EXPECT_THAT(report.warnings[3], HasSubstr("RDMA device mlx5_1 has no verbs device"));
  EXPECT_THAT(report.warnings[4], HasSubstr("/dev/infiniband/rdma_cm"));
}

// A device node this user cannot open (not testable as root, who can).
TEST(DescribeHost, InaccessibleVerbs) {
  if (::geteuid() == 0) {
    GTEST_SKIP() << "root can open any file";
  }
  const FakeRoot root;
  WriteSparkLike(root);
  ASSERT_EQ(::chmod((root.path() / "dev/infiniband/uverbs1").c_str(), 0), 0);
  llmp::base::Report report;
  llmp::platform::DescribeHost(root.path(), report);
  EXPECT_EQ(Value(report, "RDMA", "rocep1s0f1 port 1"),
            "ACTIVE, Ethernet, 200 Gb/sec (2X NDR), enp1s0f1np1, /dev/infiniband/uverbs1 "
            "Permission denied");
  ASSERT_EQ(report.warnings.size(), 1U);
  EXPECT_THAT(report.warnings[0], HasSubstr("RDMA device rocep1s0f1"));
}

// Scratch directories in the build tree (LLMP_TEST_SCRATCH), whose
// parents no other user shares, as they may /tmp's.
class Scratch {
 public:
  Scratch() {
    const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
    const fs::path parent = base != nullptr ? fs::path(base) : fs::path(::testing::TempDir());
    std::error_code error;
    fs::create_directories(parent, error);
    std::string pattern = (parent / "trust-XXXXXX").string();
    if (::mkdtemp(pattern.data()) != nullptr) {
      path_ = pattern;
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
    fs::permissions(path_, fs::perms::owner_all, error);
    fs::remove_all(path_, error);
  }
  const fs::path& path() const { return path_; }

 private:
  fs::path path_;
};

TEST(ResolvePath, ResolvesLinksAndMissingTails) {
  const Scratch scratch;
  const fs::path& root = scratch.path();
  fs::create_directories(root / "real/sub");
  fs::create_directory_symlink("real", root / "rel");
  fs::create_directory_symlink(root / "real", root / "abs");
  std::ofstream(root / "real/sub/file") << "x";

  auto resolved = llmp::platform::ResolvePath(root / "rel/sub/file");
  ASSERT_TRUE(resolved.has_value()) << resolved.error();
  EXPECT_TRUE(resolved->exists);
  EXPECT_EQ(resolved->resolved, fs::canonical(root / "real/sub/file"));
  EXPECT_TRUE(S_ISREG(resolved->status.st_mode));

  resolved = llmp::platform::ResolvePath(root / "abs/missing/deeper");
  ASSERT_TRUE(resolved.has_value()) << resolved.error();
  EXPECT_FALSE(resolved->exists);
  EXPECT_EQ(resolved->resolved, fs::canonical(root / "real") / "missing/deeper");
  EXPECT_EQ(resolved->existing, fs::canonical(root / "real"));
  EXPECT_TRUE(S_ISDIR(resolved->status.st_mode));

  // A link as the last component is followed.
  fs::create_symlink("real/sub/file", root / "link");
  resolved = llmp::platform::ResolvePath(root / "link");
  ASSERT_TRUE(resolved.has_value()) << resolved.error();
  EXPECT_EQ(resolved->resolved, fs::canonical(root / "real/sub/file"));

  // Others' write is no concern of the resolution (D-073 as amended on
  // 2026-10-09).
  ASSERT_EQ(::chmod((root / "real").c_str(), 0777), 0);
  EXPECT_TRUE(llmp::platform::ResolvePath(root / "rel/sub/file").has_value());
}

TEST(ResolvePath, RefusesLoopsAndNonDirectories) {
  const Scratch scratch;
  const fs::path& root = scratch.path();
  fs::create_symlink("b", root / "a");
  fs::create_symlink("a", root / "b");
  auto resolved = llmp::platform::ResolvePath(root / "a/x");
  ASSERT_FALSE(resolved.has_value());
  EXPECT_THAT(resolved.error(), HasSubstr("levels of symbolic links"));
  std::ofstream(root / "file") << "x";
  resolved = llmp::platform::ResolvePath(root / "file/x");
  ASSERT_FALSE(resolved.has_value());
  EXPECT_THAT(resolved.error(), HasSubstr("Not a directory"));
  resolved = llmp::platform::ResolvePath("relative/path");
  ASSERT_FALSE(resolved.has_value());
  EXPECT_THAT(resolved.error(), HasSubstr("not an absolute path"));
  // A link to nothing, last or on the way, is not a missing tail: a role
  // created through it would not be where the path says.
  fs::create_symlink(root / "nowhere", root / "dangling");
  for (const fs::path& path : {root / "dangling", root / "dangling/below"}) {
    resolved = llmp::platform::ResolvePath(path);
    ASSERT_FALSE(resolved.has_value()) << path;
    EXPECT_THAT(resolved.error(), HasSubstr("is a link to a path that does not exist"));
  }
}

TEST(Paths, OctalMode) {
  EXPECT_EQ(llmp::platform::OctalMode(S_IFDIR | 01777), "1777");
  EXPECT_EQ(llmp::platform::OctalMode(0600), "0600");
}

TEST(DirectIo, DescribesFilesystems) {
  auto proc = llmp::platform::DescribeFilesystem("/proc");
  ASSERT_TRUE(proc.has_value()) << proc.error();
  EXPECT_FALSE(proc->accepted);
  EXPECT_FALSE(llmp::platform::DescribeFilesystem("/nonexistent/llmp").has_value());
  auto refused = llmp::platform::ProbeDirectIo("/proc");
  ASSERT_FALSE(refused.has_value());
  EXPECT_THAT(refused.error(), HasSubstr("not a local block-device filesystem"));
}

TEST(DirectIo, ProbesTheBuildTreesFilesystem) {
  const Scratch scratch;
  auto filesystem = llmp::platform::DescribeFilesystem(scratch.path());
  ASSERT_TRUE(filesystem.has_value()) << filesystem.error();
  if (!filesystem->accepted) {
    GTEST_SKIP() << "the build tree is on " << filesystem->type
                 << ", which the storage roles refuse";
  }
  auto probe = llmp::platform::ProbeDirectIo(scratch.path());
  ASSERT_TRUE(probe.has_value()) << probe.error();
  EXPECT_LE(probe->offset_alignment, llmp::platform::kDirectIoAlignment);
  // The probe's file had no name: nothing is left behind.
  EXPECT_TRUE(fs::is_empty(scratch.path()));
}

// The chat route's view of the node's network (platform/interfaces.h):
// every host has its loopback addresses, and the open-file limit only
// rises.
TEST(InterfacesTest, ReadsTheLoopbackAddress) {
  auto addresses = llmp::platform::ReadInterfaceAddresses();
  ASSERT_TRUE(addresses.has_value()) << addresses.error();
  bool loopback = false;
  for (const llmp::platform::InterfaceAddress& a : *addresses) {
    if (!a.ipv6 && a.Text() == "127.0.0.1") {
      loopback = a.loopback;
    }
  }
  EXPECT_TRUE(loopback);
  const std::uint64_t now = llmp::platform::RaiseOpenFileLimit(0);
  EXPECT_GT(now, 0U);
  EXPECT_GE(llmp::platform::RaiseOpenFileLimit(now + 1), now);
}

// A reverse lookup never holds its caller past its limit, whatever the
// resolver does (here it may answer at once, from /etc/hosts, or not).
TEST(InterfacesTest, AReverseLookupKeepsToItsLimit) {
  llmp::platform::InterfaceAddress address;
  address.bytes = {192, 0, 2, 1};  // TEST-NET-1: no name anywhere, perhaps a slow no
  for (const auto limit : {std::chrono::milliseconds(0), std::chrono::milliseconds(50)}) {
    const auto start = std::chrono::steady_clock::now();
    (void)llmp::platform::ReverseName(address, limit);
    EXPECT_LT(std::chrono::steady_clock::now() - start, limit + std::chrono::seconds(1));
  }
}

// The event loop and its wakers (platform/event_loop.h): a waker is
// reported readable with its tag until drained; a connection's peer
// closing is reported; a removed descriptor is no longer.
TEST(EventLoopTest, ReportsWakersAndPeers) {
  using llmp::platform::ReadyEvent;
  auto loop = llmp::platform::EventLoop::Open();
  auto waker = llmp::platform::Waker::Open();
  ASSERT_TRUE(loop.valid());
  ASSERT_TRUE(waker.valid());
  std::array<ReadyEvent, 8> events{};
  const auto wait = [&] { return loop.Wait(events, std::chrono::milliseconds(0)); };
  ASSERT_TRUE(loop.Add(waker.descriptor(), 7, llmp::platform::kReadable));
  EXPECT_EQ(wait().value_or(9), 0U);
  waker.Signal();
  waker.Signal();
  ASSERT_EQ(wait().value_or(9), 1U);
  EXPECT_EQ(events[0].tag, 7U);
  EXPECT_EQ(events[0].ready, llmp::platform::kReadable);
  waker.Drain();
  EXPECT_EQ(wait().value_or(9), 0U);

  std::array<int, 2> pair{-1, -1};
  ASSERT_EQ(::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, pair.data()), 0);
  const llmp::platform::OwnedDescriptor ours(pair[0]);
  llmp::platform::OwnedDescriptor theirs(pair[1]);
  ASSERT_TRUE(loop.Add(
      ours.get(), 8,
      llmp::platform::kReadable | llmp::platform::kWritable | llmp::platform::kPeerClosed));
  ASSERT_EQ(wait().value_or(9), 1U);
  EXPECT_EQ(events[0].tag, 8U);
  EXPECT_EQ(events[0].ready, llmp::platform::kWritable);
  ASSERT_TRUE(loop.Change(ours.get(), 9, llmp::platform::kPeerClosed));
  EXPECT_EQ(wait().value_or(9), 0U);
  theirs = llmp::platform::OwnedDescriptor();  // the peer closes
  ASSERT_EQ(wait().value_or(9), 1U);
  EXPECT_EQ(events[0].tag, 9U);
  EXPECT_NE(events[0].ready & (llmp::platform::kPeerClosed | llmp::platform::kHangUp), 0U);
  loop.Remove(ours.get());
  EXPECT_EQ(wait().value_or(9), 0U);
  // Nothing to wait for but the limit, which is kept.
  const auto start = std::chrono::steady_clock::now();
  EXPECT_EQ(loop.Wait(events, std::chrono::milliseconds(20)).value_or(9), 0U);
  EXPECT_GE(std::chrono::steady_clock::now() - start, std::chrono::milliseconds(19));
}

// A blocked signal is reported through the watch, once, and never
// delivered the usual way.
TEST(EventLoopTest, WatchesBlockedSignals) {
  sigset_t block{};
  (void)::sigemptyset(&block);
  (void)::sigaddset(&block, SIGUSR1);
  sigset_t previous{};
  ASSERT_EQ(::pthread_sigmask(SIG_BLOCK, &block, &previous), 0);
  {
    constexpr std::array kWatched = {SIGUSR1};
    const auto watch = llmp::platform::SignalWatch::Open(kWatched);
    ASSERT_TRUE(watch.valid());
    EXPECT_EQ(watch.Take(), 0);
    ASSERT_EQ(::raise(SIGUSR1), 0);
    pollfd p{.fd = watch.descriptor(), .events = POLLIN, .revents = 0};
    ASSERT_EQ(::poll(&p, 1, 1000), 1);
    EXPECT_EQ(watch.Take(), SIGUSR1);
    EXPECT_EQ(watch.Take(), 0);
  }
  ASSERT_EQ(::pthread_sigmask(SIG_SETMASK, &previous, nullptr), 0);
}

TEST(SocketsTest, RandomBytesDiffer) {
  std::array<std::byte, 32> a{};
  std::array<std::byte, 32> b{};
  ASSERT_TRUE(llmp::platform::FillRandom(a));
  ASSERT_TRUE(llmp::platform::FillRandom(b));
  EXPECT_NE(a, b);
}

TEST(Files, AvailableMemoryAndAnonymousFiles) {
  const auto available = llmp::platform::AvailableMemoryBytes();
  ASSERT_TRUE(available.has_value());
  EXPECT_GT(available.value_or(0), 0U);
  const auto memory = llmp::platform::OpenAnonymousMemoryFile("llmp-test");
  ASSERT_TRUE(memory.has_value());
  const llmp::platform::OwnedDescriptor owned(*memory);
  EXPECT_EQ(::ftruncate(owned.get(), 4096), 0);
  // The test's own executable: a size and a time (the calibration key's
  // stamp of an untracked build).
  const auto stamp = llmp::platform::RunningExecutableStamp();
  ASSERT_TRUE(stamp.has_value());
  EXPECT_GT(stamp.value_or(llmp::platform::ExecutableStamp{}).size, 0U);
  EXPECT_GT(stamp.value_or(llmp::platform::ExecutableStamp{}).modified_ns, 0);
}

TEST(DirectIo, PinnedReadsSurvivePathReplacementInDirectAndBufferedModes) {
  for (bool proc : {false, true}) {
    for (const auto* replacement : {"regular", "fifo", "device", "absent"}) {
      SCOPED_TRACE(proc ? "buffered procfs" : "direct regular");
      SCOPED_TRACE(replacement);
      const FakeRoot root;
      const auto path = root.path() / "selected";
      if (proc) {
        fs::create_symlink("/proc/meminfo", path);
      } else {
        root.Write("selected", std::string(4096, 'x'));
        ASSERT_EQ(::chmod(path.c_str(), 0666), 0);
      }
      auto pinned = llmp::platform::OpenPathReference(-1, path.c_str());
      ASSERT_TRUE(pinned.has_value());
      const llmp::platform::OwnedDescriptor reference(*pinned);
      struct stat before{};
      ASSERT_EQ(::fstat(reference.get(), &before), 0);
      ASSERT_TRUE(fs::remove(path));
      if (std::string_view(replacement) == "regular") root.Write("selected", "replacement");
      if (std::string_view(replacement) == "fifo") ASSERT_EQ(::mkfifo(path.c_str(), 0600), 0);
      if (std::string_view(replacement) == "device") fs::create_symlink("/dev/zero", path);
      auto opened = llmp::platform::ReopenForDirectRead(reference.get(), true);
      ASSERT_TRUE(opened.has_value()) << opened.error();
      const llmp::platform::OwnedDescriptor readable(opened->fd);
      struct stat after{};
      ASSERT_EQ(::fstat(readable.get(), &after), 0);
      EXPECT_EQ(after.st_dev, before.st_dev);
      EXPECT_EQ(after.st_ino, before.st_ino);
      EXPECT_EQ(after.st_uid, before.st_uid);
      EXPECT_EQ(after.st_mode, before.st_mode);
      EXPECT_NE(::fcntl(readable.get(), F_GETFD) & FD_CLOEXEC, 0);
      alignas(4096) std::array<char, 4096> bytes{};
      const auto count = ::read(readable.get(), bytes.data(), bytes.size());
      ASSERT_GT(count, 0);
      if (proc) {
        EXPECT_FALSE(opened->direct);
        EXPECT_TRUE(std::string_view(bytes.data(), static_cast<std::size_t>(count))
                        .starts_with("MemTotal:"));
        EXPECT_EQ(llmp::platform::ReopenForDirectRead(reference.get()).error_or(0), EINVAL);
      } else {
        auto filesystem = llmp::platform::DescribeFilesystem(root.path());
        ASSERT_TRUE(filesystem.has_value());
        if (filesystem->accepted) EXPECT_TRUE(opened->direct);
        EXPECT_EQ(count, 4096);
        EXPECT_EQ(std::string_view(bytes.data(), bytes.size()), std::string(4096, 'x'));
      }
    }
  }
}

TEST(DirectIo, RejectsNonRegularObjectsAndFinalSymlinksBeforeIo) {
  const FakeRoot root;
  root.Write("regular", "hello");
  fs::create_symlink("regular", root.path() / "link");
  fs::create_symlink("missing", root.path() / "dangling");
  ASSERT_EQ(::mkfifo((root.path() / "fifo").c_str(), 0600), 0);
  for (const auto& path : {root.path() / "link", root.path() / "dangling", root.path() / "fifo",
                           root.path(), fs::path("/dev/null")}) {
    for (bool fallback : {false, true}) {
      auto opened = llmp::platform::OpenForDirectRead(-1, path.c_str(), fallback);
      EXPECT_FALSE(opened.has_value()) << path;
      if (opened) {
        (void)::close(opened->fd);
      } else {
        EXPECT_EQ(opened.error(), EPERM) << path;
      }
    }
  }
  const int writer = ::open((root.path() / "fifo").c_str(), O_WRONLY | O_NONBLOCK | O_CLOEXEC);
  EXPECT_EQ(writer, -1);
  if (writer < 0)
    EXPECT_EQ(errno, ENXIO);
  else
    (void)::close(writer);
  EXPECT_EQ(llmp::platform::ReopenForDirectRead(-1).error_or(0), EBADF);
}

// The direct-I/O opens: a shard opened for direct reads (and, on a
// filesystem that refuses direct I/O, refused or, when asked, opened
// through the cache), and an unnamed spill file that leaves nothing behind.
TEST(DirectIo, OpensFilesForDirectIo) {
  const Scratch scratch;
  auto filesystem = llmp::platform::DescribeFilesystem(scratch.path());
  ASSERT_TRUE(filesystem.has_value()) << filesystem.error();
  if (!filesystem->accepted) {
    GTEST_SKIP() << "the build tree is on " << filesystem->type
                 << ", which the storage roles refuse";
  }
  {
    std::ofstream(scratch.path() / "shard") << std::string(8192, 'x');
  }
  const llmp::platform::OwnedDescriptor dir(
      ::open(scratch.path().c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
  ASSERT_TRUE(dir.valid());
  auto shard = llmp::platform::OpenForDirectRead(dir.get(), "shard");
  ASSERT_TRUE(shard.has_value()) << shard.error();
  const llmp::platform::OwnedDescriptor shard_fd(shard->fd);
  EXPECT_TRUE(shard->direct);
  EXPECT_EQ(llmp::platform::FileGeneration(shard_fd.get()),
            llmp::platform::FileGeneration(shard_fd.get()));
  EXPECT_EQ(llmp::platform::OpenForDirectRead(dir.get(), "missing").error_or(0), ENOENT);

  auto spill = llmp::platform::OpenUnnamedDirectFile(scratch.path());
  ASSERT_TRUE(spill.has_value()) << spill.error();
  const llmp::platform::OwnedDescriptor spill_fd(*spill);
  EXPECT_EQ(::ftruncate(spill_fd.get(), 2 << 20), 0);
  std::error_code error;
  EXPECT_EQ(std::distance(fs::directory_iterator(scratch.path(), error), fs::directory_iterator()),
            1);  // the shard alone

  // procfs refuses direct I/O.
  const llmp::platform::OwnedDescriptor proc(::open("/proc", O_RDONLY | O_DIRECTORY | O_CLOEXEC));
  ASSERT_TRUE(proc.valid());
  EXPECT_EQ(llmp::platform::OpenForDirectRead(proc.get(), "meminfo").error_or(0), EINVAL);
  auto buffered = llmp::platform::OpenForDirectRead(proc.get(), "meminfo", true);
  ASSERT_TRUE(buffered.has_value()) << buffered.error();
  const llmp::platform::OwnedDescriptor buffered_fd(buffered->fd);
  EXPECT_FALSE(buffered->direct);
}

}  // namespace

// DocIn-2b: the helper process runner behind the PDF extractor.
TEST(RunCapturing, CollectsOutputAndStatusesAndFeedsInput) {
  (void)std::signal(SIGPIPE, SIG_IGN);  // as the runtime does
  using llmp::platform::RunCapturing;
  const auto never = std::function<bool()>([] { return false; });
  const auto sh = [&](std::string script, std::string_view input, std::uint64_t max_output) {
    const std::array<std::string, 2> args = {"-c", std::move(script)};
    return RunCapturing("/bin/sh", args, input, max_output, never);
  };
  auto echo = sh("cat; echo err >&2; exit 3", std::string(1 << 20, 'x'), 4 << 20);
  ASSERT_TRUE(echo.has_value()) << echo.error();
  EXPECT_EQ(echo->exit_code, 3);
  EXPECT_EQ(echo->out.size(), std::size_t{1} << 20);
  EXPECT_EQ(echo->err, "err\n");
  auto killed = sh("kill -9 $$", "", 1024);
  ASSERT_TRUE(killed.has_value());
  EXPECT_EQ(killed->signal, SIGKILL);
  // A process that never reads its input does not hang the caller.
  auto deaf = sh("exit 0", std::string(1 << 22, 'x'), 1024);
  ASSERT_TRUE(deaf.has_value());
  EXPECT_EQ(deaf->exit_code, 0);
  // Output past the bound kills the process.
  auto flood = sh("yes", "", 1 << 16);
  ASSERT_TRUE(flood.has_value());
  EXPECT_TRUE(flood->overflowed);
  EXPECT_EQ(flood->out.size(), std::size_t{1} << 16);
  EXPECT_FALSE(RunCapturing("/nonexistent/helper", {}, "", 1, never).has_value());
  EXPECT_FALSE(RunCapturing("relative", {}, "", 1, never).has_value());
}

TEST(RunCapturing, CancelEndsAChildThatClosedItsPipesAndKeptRunning) {
  (void)std::signal(SIGPIPE, SIG_IGN);
  const std::array<std::string, 2> args = {"-c", "exec 0<&- 1>&- 2>&-; exec sleep 600"};
  int polls = 0;
  const auto cancelled = std::function<bool()>([&] { return ++polls > 5; });
  const auto begin = std::chrono::steady_clock::now();
  auto ran = llmp::platform::RunCapturing("/bin/sh", args, "", 1024, cancelled);
  ASSERT_TRUE(ran.has_value()) << ran.error();
  EXPECT_TRUE(ran->cancelled);
  EXPECT_EQ(ran->signal, SIGKILL);
  EXPECT_LT(std::chrono::steady_clock::now() - begin, std::chrono::seconds(20));
  EXPECT_EQ(::waitpid(-1, nullptr, WNOHANG), -1);
  EXPECT_EQ(errno, ECHILD);
}

TEST(RunCapturing, CancelKillsAndReapsTheProcess) {
  (void)std::signal(SIGPIPE, SIG_IGN);
  const std::array<std::string, 2> args = {"-c", "sleep 600 & wait"};
  int polls = 0;
  const auto cancelled = std::function<bool()>([&] { return ++polls > 3; });
  const auto begin = std::chrono::steady_clock::now();
  auto ran = llmp::platform::RunCapturing("/bin/sh", args, "", 1024, cancelled);
  ASSERT_TRUE(ran.has_value()) << ran.error();
  EXPECT_TRUE(ran->cancelled);
  EXPECT_EQ(ran->signal, SIGKILL);
  EXPECT_LT(std::chrono::steady_clock::now() - begin, std::chrono::seconds(20));
  // Nothing is left to reap: the child was waited for.
  EXPECT_EQ(::waitpid(-1, nullptr, WNOHANG), -1);
  EXPECT_EQ(errno, ECHILD);
}
