// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The CUDA device runtime's registry of pinned host ranges
// (providers/cuda/cuda_device_runtime.cc), which decides whether a copy
// inside a submit region is asynchronous. The registry is file-local, so
// this test includes the translation unit and checks Register/Unregister/
// IsPinnedRange directly on made-up addresses (never dereferenced), then
// checks the same rules through AllocatePinned/FreePinned and CopyAsync on
// a real device: registration lifetime, lookup inside and outside a range,
// overflow-safe bounds, and pinned memory this runtime did not register
// falling back to the driver's pointer attributes.

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <thread>
#include <utility>
#include <vector>

#include "providers/cuda/cuda_device_runtime.cc"  // NOLINT(bugprone-suspicious-include)

namespace {

namespace pr = llmp::providers;

constexpr std::uintptr_t kBase = 0x10000000;
constexpr std::size_t kSize = 4096;

const void* At(std::uintptr_t address) {
  return reinterpret_cast<const void*>(address);  // NOLINT(performance-no-int-to-ptr)
}
void* Mut(std::uintptr_t address) {
  return reinterpret_cast<void*>(address);  // NOLINT(performance-no-int-to-ptr)
}

std::size_t RangeCount() {
  auto& reg = pr::PinnedRegistry();
  const std::lock_guard lock(reg.mutex);
  return reg.ranges.size();
}

class PinnedRegistryTest : public ::testing::Test {
 protected:
  void SetUp() override { ASSERT_EQ(RangeCount(), 0U); }
  void TearDown() override {
    auto& reg = pr::PinnedRegistry();
    const std::lock_guard lock(reg.mutex);
    reg.ranges.clear();
  }
};

TEST_F(PinnedRegistryTest, LookupInsideAndOutsideARange) {
  pr::RegisterPinnedRange(Mut(kBase), kSize);
  EXPECT_EQ(RangeCount(), 1U);
  EXPECT_TRUE(pr::IsPinnedRange(At(kBase), kSize));
  EXPECT_TRUE(pr::IsPinnedRange(At(kBase), 1));
  EXPECT_TRUE(pr::IsPinnedRange(At(kBase + 100), 200));
  EXPECT_TRUE(pr::IsPinnedRange(At(kBase + kSize - 1), 1));
  EXPECT_TRUE(pr::IsPinnedRange(At(kBase + kSize - 8), 8));
  // One past the end, before the base, and straddling either edge.
  EXPECT_FALSE(pr::IsPinnedRange(At(kBase + kSize), 1));
  EXPECT_FALSE(pr::IsPinnedRange(At(kBase - 1), 1));
  EXPECT_FALSE(pr::IsPinnedRange(At(kBase - 1), 2));
  EXPECT_FALSE(pr::IsPinnedRange(At(kBase + kSize - 1), 2));
  EXPECT_FALSE(pr::IsPinnedRange(At(kBase), kSize + 1));
  EXPECT_FALSE(pr::IsPinnedRange(At(kBase + kSize + 4096), 16));
}

TEST_F(PinnedRegistryTest, EmptyAndNullArgumentsAreIgnored) {
  pr::RegisterPinnedRange(nullptr, kSize);
  pr::RegisterPinnedRange(Mut(kBase), 0);
  EXPECT_EQ(RangeCount(), 0U);
  pr::RegisterPinnedRange(Mut(kBase), kSize);
  EXPECT_FALSE(pr::IsPinnedRange(nullptr, kSize));
  EXPECT_FALSE(pr::IsPinnedRange(At(kBase), 0));
  pr::UnregisterPinnedRange(nullptr);
  EXPECT_EQ(RangeCount(), 1U);
}

TEST_F(PinnedRegistryTest, BoundsAreOverflowSafe) {
  pr::RegisterPinnedRange(Mut(kBase), kSize);
  // addr + bytes wraps past zero: refused, not read as a small end.
  EXPECT_FALSE(pr::IsPinnedRange(At(kBase), std::numeric_limits<std::size_t>::max()));
  EXPECT_FALSE(pr::IsPinnedRange(At(kBase + 1), std::numeric_limits<std::size_t>::max()));
  const auto top = std::numeric_limits<std::uintptr_t>::max();
  EXPECT_FALSE(pr::IsPinnedRange(At(top - 15), 64));
  EXPECT_FALSE(pr::IsPinnedRange(At(top), 2));
  // A registered range's own end is never computed past what it holds.
  EXPECT_TRUE(pr::IsPinnedRange(At(kBase + kSize - 1), 1));
}

TEST_F(PinnedRegistryTest, UnregisteringRemovesOnlyThatRangeByItsBase) {
  constexpr std::uintptr_t kOther = kBase + (1U << 20);
  pr::RegisterPinnedRange(Mut(kBase), kSize);
  pr::RegisterPinnedRange(Mut(kOther), kSize);
  EXPECT_EQ(RangeCount(), 2U);
  // An interior pointer is not a base: nothing is removed.
  pr::UnregisterPinnedRange(Mut(kBase + 64));
  EXPECT_EQ(RangeCount(), 2U);
  EXPECT_TRUE(pr::IsPinnedRange(At(kBase), kSize));
  pr::UnregisterPinnedRange(Mut(kBase));
  EXPECT_EQ(RangeCount(), 1U);
  EXPECT_FALSE(pr::IsPinnedRange(At(kBase), 1));
  EXPECT_FALSE(pr::IsPinnedRange(At(kBase + 100), 8));
  EXPECT_TRUE(pr::IsPinnedRange(At(kOther), kSize));
  // Unregistering twice is harmless; a re-registered base is found again.
  pr::UnregisterPinnedRange(Mut(kBase));
  EXPECT_EQ(RangeCount(), 1U);
  pr::RegisterPinnedRange(Mut(kBase), kSize / 2);
  EXPECT_TRUE(pr::IsPinnedRange(At(kBase), kSize / 2));
  EXPECT_FALSE(pr::IsPinnedRange(At(kBase), kSize));
}

TEST_F(PinnedRegistryTest, ConcurrentRegistrationsAndLookupsStayConsistent) {
  constexpr int kThreads = 8;
  constexpr int kRounds = 500;
  std::vector<std::thread> threads;
  std::atomic<int> wrong{0};
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&wrong, t] {
      const std::uintptr_t base = kBase + (static_cast<std::uintptr_t>(t) << 20);
      for (int i = 0; i < kRounds; ++i) {
        pr::RegisterPinnedRange(Mut(base), kSize);
        if (!pr::IsPinnedRange(At(base + 8), 16)) ++wrong;
        pr::UnregisterPinnedRange(Mut(base));
        if (pr::IsPinnedRange(At(base + 8), 16)) ++wrong;
      }
    });
  }
  for (auto& th : threads) th.join();
  EXPECT_EQ(wrong.load(), 0);
  EXPECT_EQ(RangeCount(), 0U);
}

// ---- through a real device

class PinnedRegistryDeviceTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto device = pr::OpenDevice(0, {.fences_ahead = 4, .fences_kept = 16});
    ASSERT_TRUE(device.has_value()) << device.error().detail;
    device_ = std::move(*device);
    auto stream = device_.execution->CreateStream();
    ASSERT_TRUE(stream.has_value());
    stream_ = *stream;
    auto native = device_.execution->Submission(stream_);
    ASSERT_TRUE(native.has_value());
    native_ = *native;
    ASSERT_EQ(cudaMalloc(&on_device_, kSize), cudaSuccess);
  }
  void TearDown() override {
    (void)cudaDeviceSynchronize();
    if (device_.execution != nullptr && stream_.valid()) {
      // Everything queued completes, and its fence is released, before the
      // stream goes.
      auto fence = device_.execution->Record(stream_);
      ASSERT_TRUE(fence.has_value());
      for (;;) {
        auto state = device_.execution->Query(*fence);
        ASSERT_TRUE(state.has_value());
        if (*state == pr::FenceState::kComplete) break;
      }
      ASSERT_TRUE(device_.execution->Release(*fence).has_value());
      EXPECT_TRUE(device_.execution->DestroyStream(stream_).has_value());
    }
    if (on_device_ != nullptr) (void)cudaFree(on_device_);
  }

  pr::Device device_;
  pr::StreamId stream_;
  pr::NativeStream native_;
  void* on_device_ = nullptr;
};

TEST_F(PinnedRegistryDeviceTest, AllocatePinnedRegistersUntilFreed) {
  const std::size_t before = RangeCount();
  auto pinned = pr::AllocatePinned(kSize);
  ASSERT_TRUE(pinned.has_value()) << pinned.error().text();
  const auto base = reinterpret_cast<std::uintptr_t>(*pinned);
  EXPECT_EQ(RangeCount(), before + 1);
  EXPECT_TRUE(pr::IsPinnedRange(*pinned, kSize));
  EXPECT_TRUE(pr::IsPinnedRange(At(base + kSize - 1), 1));
  EXPECT_FALSE(pr::IsPinnedRange(At(base + kSize), 1));
  EXPECT_FALSE(pr::IsPinnedRange(*pinned, kSize + 1));

  // Inside a submit region a copy to or from it is asynchronous and allowed.
  pr::ResetSubmitRegionViolations();
  {
    const pr::ScopedSubmitRegion region;
    EXPECT_TRUE(
        pr::CopyAsync(native_, on_device_, *pinned, kSize, pr::CopyKind::kHostToDevice).ok());
    EXPECT_TRUE(pr::CopyAsync(native_, *pinned, on_device_, 64, pr::CopyKind::kDeviceToHost).ok());
  }
  EXPECT_EQ(pr::SubmitRegionViolations(), 0U);

  pr::FreePinned(*pinned);
  EXPECT_EQ(RangeCount(), before);
  EXPECT_FALSE(pr::IsPinnedRange(At(base), 1));
  pr::FreePinned(nullptr);
  EXPECT_EQ(RangeCount(), before);
}

TEST_F(PinnedRegistryDeviceTest, PinnedMemoryItDidNotRegisterFallsBackToTheDriversAnswer) {
  void* foreign = nullptr;
  ASSERT_EQ(cudaHostAlloc(&foreign, kSize, cudaHostAllocDefault), cudaSuccess);
  EXPECT_FALSE(pr::IsPinnedRange(foreign, kSize));  // not in our registry

  pr::ResetSubmitRegionViolations();
  {
    const pr::ScopedSubmitRegion region;
    // The driver knows it is pinned: allowed, no violation.
    EXPECT_TRUE(
        pr::CopyAsync(native_, on_device_, foreign, kSize, pr::CopyKind::kHostToDevice).ok());
    EXPECT_EQ(pr::SubmitRegionViolations(), 0U);

    // Pageable memory is rejected as a blocking call, and not copied.
    std::vector<std::byte> pageable(kSize, std::byte{0x11});
    const auto blocked =
        pr::CopyAsync(native_, on_device_, pageable.data(), kSize, pr::CopyKind::kHostToDevice);
    EXPECT_FALSE(blocked.ok());
    EXPECT_EQ(pr::SubmitRegionViolations(), 1U);

    // A range whose end would overflow the address space is rejected too,
    // before any copy is queued.
    const auto top = std::numeric_limits<std::uintptr_t>::max();
    const auto wrapped =
        pr::CopyAsync(native_, on_device_, At(top - 15), 64, pr::CopyKind::kHostToDevice);
    EXPECT_FALSE(wrapped.ok());
    EXPECT_EQ(pr::SubmitRegionViolations(), 2U);
  }
  (void)cudaDeviceSynchronize();
  (void)cudaGetLastError();
  EXPECT_EQ(cudaFreeHost(foreign), cudaSuccess);
}

}  // namespace
