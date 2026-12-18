// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The CUDA device-memory provider on a real device (label `gpu`, and
// `gpu-discrete` on a discrete GPU the build targets, D-082): the shared
// rules hold under the driver, device and host classes exist on every GPU
// `llmp doctor` accepts, host backing given access is the CPU's at the
// same address, direct file reads land in it with no copy (D-034), and
// one backing mapped at several places (aliases, D-146) shows the same
// bytes at each and outlives any one of them.

#include "providers/cuda/cuda_device_memory.h"

#include <fcntl.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <filesystem>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "checked.h"
#include "expected_error.h"
#include "providers/cuda/cuda_device_execution.h"
#include "providers/device_memory.h"
#include "providers/direct_reader.h"
#include "providers/uring_storage.h"
#include "tests/support/spin_copy.h"

using llmp::test_support::Checked;

namespace {

using llmp::base::Bytes;
using llmp::providers::Access;
using llmp::providers::BackingKind;
using llmp::providers::ProviderError;
using llmp::providers::VmmProvider;
using llmp::test_support::FailedCode;

std::unique_ptr<VmmProvider> Open() {
  auto memory = llmp::providers::cuda::OpenDeviceMemory(0);
  EXPECT_TRUE(memory.has_value()) << (memory ? "" : memory.error().detail);
  return memory ? std::move(*memory) : nullptr;
}

std::size_t ClassOf(const VmmProvider& memory, BackingKind kind) {
  for (std::size_t i = 0; i < memory.Classes().size(); ++i) {
    if (memory.Classes()[i].kind == kind) {
      return i;
    }
  }
  ADD_FAILURE() << "no allocation class of that kind";
  return 0;
}

TEST(CudaDeviceMemory, HostBackingIsTheCpusAtTheSameAddress) {
  const std::unique_ptr<VmmProvider> memory = Open();
  ASSERT_NE(memory, nullptr);
  ASSERT_EQ(memory->Classes().size(), 2U);  // host-NUMA VMM, which doctor requires
  const Bytes granule = memory->Granularity();
  ASSERT_GT(granule.value(), 0U);
  const auto reservation = Checked(memory->Reserve(Bytes(granule.value() * 4)));
  const auto host =
      Checked(memory->Create(ClassOf(*memory, BackingKind::kHost), Bytes(granule.value() * 2)));
  ASSERT_TRUE(memory->Map(reservation, granule, host).has_value());
  ASSERT_TRUE(
      memory->SetAccess(reservation, granule, Bytes(granule.value() * 2), Access::kReadWrite)
          .has_value());
  auto* data =
      reinterpret_cast<std::uint8_t*>(Checked(memory->RangeOf(reservation)).base +  // NOLINT
                                      granule.value());
  std::memset(data, 0x5a, granule.value() * 2);
  EXPECT_EQ(data[(granule.value() * 2) - 1], 0x5a);
  // Unmapped and mapped again elsewhere, the backing keeps its contents.
  ASSERT_TRUE(memory->Unmap(reservation, granule, Bytes(granule.value() * 2)).has_value());
  ASSERT_TRUE(memory->Map(reservation, Bytes(granule.value() * 2), host).has_value());
  ASSERT_TRUE(memory
                  ->SetAccess(reservation, Bytes(granule.value() * 2), Bytes(granule.value() * 2),
                              Access::kRead)
                  .has_value());
  const auto* moved =
      reinterpret_cast<const std::uint8_t*>(Checked(memory->RangeOf(reservation)).base +  // NOLINT
                                            (granule.value() * 2));
  EXPECT_EQ(moved[0], 0x5a);
  ASSERT_TRUE(memory->Unmap(reservation, Bytes(granule.value() * 2), Bytes(granule.value() * 2))
                  .has_value());
  ASSERT_TRUE(memory->Release(host).has_value());
  ASSERT_TRUE(memory->Free(reservation).has_value());
  EXPECT_EQ(memory->reservations(), 0U);
  EXPECT_EQ(memory->backings(), 0U);
}

TEST(CudaDeviceMemory, DeviceBackingMapsAndTheRulesHold) {
  const std::unique_ptr<VmmProvider> memory = Open();
  ASSERT_NE(memory, nullptr);
  const Bytes granule = memory->Granularity();
  const auto reservation = Checked(memory->Reserve(Bytes(granule.value() * 2)));
  const auto device = Checked(memory->Create(ClassOf(*memory, BackingKind::kDevice), granule));
  const auto other = Checked(memory->Create(ClassOf(*memory, BackingKind::kDevice), granule));
  ASSERT_TRUE(memory->Map(reservation, Bytes(0), device).has_value());
  EXPECT_EQ(FailedCode(memory->Map(reservation, Bytes(0), other)), ProviderError::kInvalid);
  ASSERT_TRUE(memory->Map(reservation, granule, other).has_value());
  ASSERT_TRUE(
      memory->SetAccess(reservation, Bytes(0), Bytes(granule.value() * 2), Access::kReadWrite)
          .has_value());
  EXPECT_EQ(FailedCode(memory->Release(device)), ProviderError::kInvalid);  // still mapped
  EXPECT_EQ(FailedCode(memory->Free(reservation)), ProviderError::kInvalid);
  ASSERT_TRUE(memory->Unmap(reservation, Bytes(0), Bytes(granule.value() * 2)).has_value());
  ASSERT_TRUE(memory->Release(device).has_value());
  ASSERT_TRUE(memory->Release(other).has_value());
  ASSERT_TRUE(memory->Free(reservation).has_value());
}

// D-034's path: io_uring reads a direct-I/O file straight into host VMM
// backing, the landing zone the device copies from (D-081).
TEST(CudaDeviceMemory, DirectReadsLandInHostBacking) {
  const std::unique_ptr<VmmProvider> memory = Open();
  ASSERT_NE(memory, nullptr);
  const Bytes granule = memory->Granularity();
  const std::uint64_t length = granule.value() * 2;
  const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
  const std::filesystem::path directory =
      base != nullptr ? std::filesystem::path(base) : std::filesystem::path(::testing::TempDir());
  std::filesystem::create_directories(directory);
  const int fd = ::open(directory.c_str(), O_TMPFILE | O_RDWR | O_DIRECT | O_CLOEXEC, 0600);
  ASSERT_GE(fd, 0);
  // The file's contents, written through aligned memory.
  auto* staging = static_cast<std::uint8_t*>(
      std::aligned_alloc(4096, length));  // NOLINT(cppcoreguidelines-no-malloc)
  for (std::uint64_t i = 0; i < length; ++i) {
    staging[i] = static_cast<std::uint8_t>((i * 13) + (i >> 20));
  }
  ASSERT_EQ(::pwrite(fd, staging, length, 0), static_cast<ssize_t>(length));

  const auto reservation = Checked(memory->Reserve(Bytes(length)));
  const auto host = Checked(memory->Create(ClassOf(*memory, BackingKind::kHost), Bytes(length)));
  ASSERT_TRUE(memory->Map(reservation, Bytes(0), host).has_value());
  ASSERT_TRUE(
      memory->SetAccess(reservation, Bytes(0), Bytes(length), Access::kReadWrite).has_value());
  auto* destination =
      reinterpret_cast<std::byte*>(Checked(memory->RangeOf(reservation)).base);  // NOLINT

  auto storage = llmp::providers::UringStorage::Create(4);
  ASSERT_TRUE(storage.has_value()) << storage.error().message();
  llmp::providers::DirectReader reader(**storage, llmp::providers::ReaderSettings{});
  ASSERT_TRUE(reader.Read(1, {.fd = fd, .offset = 0, .memory = destination, .length = length}, 1)
                  .has_value());
  std::vector<llmp::providers::FinishedRead> finished;
  for (int i = 0; i < 1000 && finished.empty(); ++i) {
    finished = reader.Poll(true);
  }
  ASSERT_EQ(finished.size(), 1U);
  EXPECT_EQ(finished[0].outcome, llmp::providers::ReadOutcome::kComplete);
  EXPECT_EQ(finished[0].bytes, length);
  EXPECT_EQ(std::memcmp(destination, staging, length), 0);

  ASSERT_TRUE(memory->Unmap(reservation, Bytes(0), Bytes(length)).has_value());
  ASSERT_TRUE(memory->Release(host).has_value());
  ASSERT_TRUE(memory->Free(reservation).has_value());
  std::free(staging);  // NOLINT(cppcoreguidelines-no-malloc)
  (void)::close(fd);
}

// Host to device and back on llmpalooza's streams, with fences observed by
// query alone.
TEST(CudaDeviceExecution, CopiesFollowTheirFences) {
  const std::unique_ptr<VmmProvider> memory = Open();
  ASSERT_NE(memory, nullptr);
  auto opened = llmp::providers::cuda::OpenDeviceExecution(0);
  ASSERT_TRUE(opened.has_value()) << (opened ? "" : opened.error().detail);
  llmp::providers::DeviceExecution& execution = **opened;
  const Bytes granule = memory->Granularity();
  const auto reservation = Checked(memory->Reserve(Bytes(granule.value() * 3)));
  const auto source = Checked(memory->Create(ClassOf(*memory, BackingKind::kHost), granule));
  const auto device = Checked(memory->Create(ClassOf(*memory, BackingKind::kDevice), granule));
  const auto back = Checked(memory->Create(ClassOf(*memory, BackingKind::kHost), granule));
  ASSERT_TRUE(memory->Map(reservation, Bytes(0), source).has_value());
  ASSERT_TRUE(memory->Map(reservation, granule, device).has_value());
  ASSERT_TRUE(memory->Map(reservation, Bytes(granule.value() * 2), back).has_value());
  ASSERT_TRUE(
      memory->SetAccess(reservation, Bytes(0), Bytes(granule.value() * 3), Access::kReadWrite)
          .has_value());
  const std::uint64_t base = Checked(memory->RangeOf(reservation)).base;
  auto* host_in = reinterpret_cast<std::uint8_t*>(base);                           // NOLINT
  auto* host_out = reinterpret_cast<std::uint8_t*>(base + (granule.value() * 2));  // NOLINT
  std::memset(host_in, 0x3c, granule.value());
  std::memset(host_out, 0, granule.value());

  const auto upload = Checked(execution.CreateStream());
  const auto download = Checked(execution.CreateStream());
  ASSERT_TRUE(execution.Copy(upload, base + granule.value(), base, granule).has_value());
  const auto uploaded = Checked(execution.Record(upload));
  ASSERT_TRUE(execution.Wait(download, uploaded).has_value());
  ASSERT_TRUE(
      execution.Copy(download, base + (granule.value() * 2), base + granule.value(), granule)
          .has_value());
  const auto downloaded = Checked(execution.Record(download));
  // The completion lane queries while the submission lane goes on.
  std::expected<llmp::providers::FenceState, llmp::providers::Failure> state =
      llmp::providers::FenceState::kPending;
  std::jthread completion([&] {
    for (int i = 0; i < 1000000 && state && *state == llmp::providers::FenceState::kPending; ++i) {
      state = execution.Query(downloaded);
    }
  });
  EXPECT_EQ(FailedCode(execution.DestroyStream(download)),
            ProviderError::kInvalid);  // unreleased fence
  completion.join();
  ASSERT_TRUE(state.has_value()) << state.error().detail;
  ASSERT_EQ(*state, llmp::providers::FenceState::kComplete);
  EXPECT_EQ(host_out[granule.value() - 1], 0x3c);
  EXPECT_EQ(Checked(execution.Query(uploaded)), llmp::providers::FenceState::kComplete);
  ASSERT_TRUE(execution.Release(uploaded).has_value());
  ASSERT_TRUE(execution.Release(downloaded).has_value());
  ASSERT_TRUE(execution.DestroyStream(upload).has_value());
  ASSERT_TRUE(execution.DestroyStream(download).has_value());
  ASSERT_TRUE(memory->Unmap(reservation, Bytes(0), Bytes(granule.value() * 3)).has_value());
  ASSERT_TRUE(memory->Release(source).has_value());
  ASSERT_TRUE(memory->Release(device).has_value());
  ASSERT_TRUE(memory->Release(back).has_value());
  ASSERT_TRUE(memory->Free(reservation).has_value());
}

TEST(CudaDeviceMemory, ReservationAlignmentIsAnExplicitPhysicalGuarantee) {
  auto memory = Open();
  ASSERT_NE(memory, nullptr);
  const auto alignment = memory->ReservationAlignment().value();
  ASSERT_NE(alignment, 0U);
  ASSERT_EQ(alignment & (alignment - 1), 0U);
  for (const std::uint64_t units : {1U, 3U}) {
    auto reservation = memory->Reserve(Bytes(units * memory->Granularity().value()));
    ASSERT_TRUE(reservation);
    auto range = memory->RangeOf(*reservation);
    ASSERT_TRUE(range);
    EXPECT_EQ(range->base % alignment, 0U);
    EXPECT_TRUE(memory->Free(*reservation));
  }
}

TEST(CudaDeviceMemory, SetPoisonOnRemapFillsDeviceAndHostMappings) {
  auto memory = Open();
  ASSERT_NE(memory, nullptr);
  const Bytes granule = memory->Granularity();
  ASSERT_GT(granule.value(), 0U);

  EXPECT_FALSE(memory->poison_on_remap());
  EXPECT_EQ(memory->poisoned_remaps(), 0U);
  memory->SetPoisonOnRemap(true);
  EXPECT_TRUE(memory->poison_on_remap());

  const auto reservation = Checked(memory->Reserve(Bytes(granule.value() * 4)));
  const auto base = Checked(memory->RangeOf(reservation)).base;

  // 1. Host mapping
  const auto host_backing = Checked(memory->Create(ClassOf(*memory, BackingKind::kHost), granule));
  ASSERT_TRUE(memory->Map(reservation, Bytes(0), host_backing).has_value());
  ASSERT_TRUE(memory->SetAccess(reservation, Bytes(0), granule, Access::kReadWrite).has_value());
  EXPECT_GT(memory->poisoned_remaps(), 0U);
  const auto* host_ptr = reinterpret_cast<const std::uint8_t*>(base);
  EXPECT_EQ(host_ptr[0], 0xa5);
  EXPECT_EQ(host_ptr[granule.value() - 1], 0xa5);

  // Overwrite host memory
  auto* mutable_host_ptr = reinterpret_cast<std::uint8_t*>(base);
  std::memset(mutable_host_ptr, 0x55, granule.value());
  EXPECT_EQ(host_ptr[0], 0x55);

  // Explicit Poison call on host mapping
  const std::uint64_t before_poison = memory->poisoned_remaps();
  ASSERT_TRUE(memory->Poison(reservation, Bytes(0), granule).has_value());
  EXPECT_EQ(memory->poisoned_remaps(), before_poison + 1);
  EXPECT_EQ(host_ptr[0], 0xa5);
  EXPECT_EQ(host_ptr[granule.value() - 1], 0xa5);

  // 2. Device mapping
  const auto dev_backing = Checked(memory->Create(ClassOf(*memory, BackingKind::kDevice), granule));
  ASSERT_TRUE(memory->Map(reservation, granule, dev_backing).has_value());
  ASSERT_TRUE(memory->SetAccess(reservation, granule, granule, Access::kReadWrite).has_value());
  EXPECT_GT(memory->poisoned_remaps(), before_poison + 1);

  // Read back device memory to check 0xa5 fill
  std::memset(mutable_host_ptr, 0, granule.value());
  EXPECT_EQ(host_ptr[0], 0);

  auto opened = llmp::providers::cuda::OpenDeviceExecution(0);
  ASSERT_TRUE(opened.has_value()) << (opened ? "" : opened.error().detail);
  llmp::providers::DeviceExecution& execution = **opened;
  const auto stream = Checked(execution.CreateStream());
  ASSERT_TRUE(execution.Copy(stream, base, base + granule.value(), granule).has_value());
  const auto fence = Checked(execution.Record(stream));
  while (Checked(execution.Query(fence)) == llmp::providers::FenceState::kPending) {
  }
  EXPECT_EQ(host_ptr[0], 0xa5);
  EXPECT_EQ(host_ptr[granule.value() - 1], 0xa5);
  ASSERT_TRUE(execution.Release(fence).has_value());
  ASSERT_TRUE(execution.DestroyStream(stream).has_value());

  // Clean up
  ASSERT_TRUE(memory->Unmap(reservation, Bytes(0), Bytes(granule.value() * 2)).has_value());
  ASSERT_TRUE(memory->Release(host_backing).has_value());
  ASSERT_TRUE(memory->Release(dev_backing).has_value());
  ASSERT_TRUE(memory->Free(reservation).has_value());
}

// Aliases (D-146) under the driver: bytes written through one place read
// back identical through another, in another reservation; a fork's private
// tail stays private; and while a kernel reads through one place, the
// other may be unmapped, the backing staying alive (release refused) until
// the kernel's place is unmapped after it completes.
TEST(CudaDeviceMemory, AliasesShareBytesAndOutliveWorkInFlight) {
  const std::unique_ptr<VmmProvider> memory = Open();
  ASSERT_NE(memory, nullptr);
  const Bytes granule = memory->Granularity();
  const Bytes two(granule.value() * 2);
  const std::size_t words = granule.value() / sizeof(std::uint32_t);
  const std::size_t device = ClassOf(*memory, BackingKind::kDevice);
  const std::size_t host = ClassOf(*memory, BackingKind::kHost);
  // Host-kind backing the CPU fills and checks, at one address for both.
  // The helpers return whether they worked (an ASSERT inside a lambda
  // would only leave the lambda).
  const auto host_region = [&](llmp::providers::ReservationId& reservation,
                               llmp::providers::BackingId& backing) {
    const auto reserved = memory->Reserve(two);
    const auto created = memory->Create(host, two);
    if (!reserved || !created) {
      return false;
    }
    reservation = *reserved;
    backing = *created;
    return memory->Map(reservation, Bytes(0), backing).has_value() &&
           memory->SetAccess(reservation, Bytes(0), two, Access::kReadWrite).has_value();
  };
  llmp::providers::ReservationId stage_at;
  llmp::providers::ReservationId out_at;
  llmp::providers::BackingId stage_backing;
  llmp::providers::BackingId out_backing;
  ASSERT_TRUE(host_region(stage_at, stage_backing));
  ASSERT_TRUE(host_region(out_at, out_backing));
  const std::uint64_t stage = Checked(memory->RangeOf(stage_at)).base;
  const std::uint64_t out = Checked(memory->RangeOf(out_at)).base;
  auto* staged = reinterpret_cast<std::uint32_t*>(stage);  // NOLINT(performance-no-int-to-ptr)
  auto* read = reinterpret_cast<std::uint32_t*>(out);      // NOLINT(performance-no-int-to-ptr)
  const auto shared_word = [](std::size_t i) {
    return static_cast<std::uint32_t>(i * 2654435761U);
  };
  const auto tail_word = [](std::size_t i) { return static_cast<std::uint32_t>(~i * 40503U); };
  for (std::size_t i = 0; i < words; ++i) {
    staged[i] = shared_word(i);
    staged[words + i] = tail_word(i);
  }
  const auto copy = [&](std::uint64_t from, std::uint64_t to) {
    return llmp::test_support::LaunchSpinCopy(from, to, words, 0) &&
           llmp::test_support::WaitDevice();
  };
  const auto read_back = [&](std::uint64_t from, auto expected) {
    std::memset(read, 0, granule.value());
    if (!copy(from, out)) {
      return words;  // every word unread
    }
    std::size_t wrong = 0;
    for (std::size_t i = 0; i < words; ++i) {
      wrong += read[i] != expected(i) ? 1 : 0;
    }
    return wrong;
  };

  // The parent: a shared extent and a tail, written through its places.
  const auto parent = Checked(memory->Reserve(two));
  const auto shared = Checked(memory->Create(device, granule));
  const auto parent_tail = Checked(memory->Create(device, granule));
  ASSERT_TRUE(memory->Map(parent, Bytes(0), shared).has_value());
  ASSERT_TRUE(memory->Map(parent, granule, parent_tail).has_value());
  ASSERT_TRUE(memory->SetAccess(parent, Bytes(0), two, Access::kReadWrite).has_value());
  const std::uint64_t parent_base = Checked(memory->RangeOf(parent)).base;
  ASSERT_TRUE(copy(stage, parent_base));
  ASSERT_TRUE(copy(stage + granule.value(), parent_base + granule.value()));

  // The child: the shared extent aliased at the same offset, a private
  // copy of the tail.
  const auto child = Checked(memory->Reserve(two));
  const std::array<llmp::providers::BackingId, 1> run{shared};
  ASSERT_TRUE(memory->MapAliases(child, Bytes(0), run, Access::kReadWrite).has_value());
  EXPECT_EQ(memory->Mappings(shared), 2U);
  const auto child_tail = Checked(memory->Create(device, granule));
  ASSERT_TRUE(memory->Map(child, granule, child_tail).has_value());
  ASSERT_TRUE(memory->SetAccess(child, granule, granule, Access::kReadWrite).has_value());
  const std::uint64_t child_base = Checked(memory->RangeOf(child)).base;
  ASSERT_NE(child_base, parent_base);
  ASSERT_TRUE(copy(parent_base + granule.value(), child_base + granule.value()));
  EXPECT_EQ(read_back(child_base, shared_word), 0U);  // written through A, read through B
  EXPECT_EQ(read_back(child_base + granule.value(), tail_word), 0U);
  // The child's tail is its own: overwriting it leaves the parent's.
  ASSERT_TRUE(copy(stage, child_base + granule.value()));
  EXPECT_EQ(read_back(child_base + granule.value(), shared_word), 0U);
  EXPECT_EQ(read_back(parent_base + granule.value(), tail_word), 0U);

  // A kernel reads through the child's place for a while; meanwhile the
  // parent's place goes, and the backing outlives it.
  std::memset(read, 0, granule.value());
  ASSERT_TRUE(llmp::test_support::LaunchSpinCopy(child_base, out, words, 1'000'000'000));
  EXPECT_TRUE(llmp::test_support::DeviceBusy());
  ASSERT_TRUE(memory->Unmap(parent, Bytes(0), two).has_value());
  EXPECT_EQ(memory->Mappings(shared), 1U);
  EXPECT_EQ(FailedCode(memory->Release(shared)), ProviderError::kInvalid);
  ASSERT_TRUE(memory->Release(parent_tail).has_value());
  EXPECT_TRUE(llmp::test_support::DeviceBusy());  // all of it while the kernel ran
  ASSERT_TRUE(llmp::test_support::WaitDevice());
  std::size_t wrong = 0;
  for (std::size_t i = 0; i < words; ++i) {
    wrong += read[i] != shared_word(i) ? 1 : 0;
  }
  EXPECT_EQ(wrong, 0U);
  // The kernel done, its place goes, and then the backing.
  ASSERT_TRUE(memory->Unmap(child, Bytes(0), two).has_value());
  EXPECT_EQ(memory->Mappings(shared), 0U);
  ASSERT_TRUE(memory->Release(shared).has_value());
  ASSERT_TRUE(memory->Release(child_tail).has_value());
  for (const auto& [reservation, backing] :
       {std::pair(stage_at, stage_backing), std::pair(out_at, out_backing)}) {
    ASSERT_TRUE(memory->Unmap(reservation, Bytes(0), two).has_value());
    ASSERT_TRUE(memory->Release(backing).has_value());
    ASSERT_TRUE(memory->Free(reservation).has_value());
  }
  ASSERT_TRUE(memory->Free(parent).has_value());
  ASSERT_TRUE(memory->Free(child).has_value());
  EXPECT_EQ(memory->reservations(), 0U);
  EXPECT_EQ(memory->backings(), 0U);
}

}  // namespace
