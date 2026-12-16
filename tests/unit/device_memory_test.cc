// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The device-memory provider's shared rules (VmmProvider), on the fake
// (docs/architecture.md#providers): explicit reservations, backing mapped
// whole into holes, access granted explicitly, and absent backing that
// faults when touched.

#include "providers/device_memory.h"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <limits>
#include <span>
#include <thread>
#include <tuple>
#include <utility>

#include "base/bytes.h"
#include "expected_error.h"
#include "providers/fake/fake_device_memory.h"

namespace {

using llmp::base::Bytes;
using llmp::test_support::FailedCode;
using llmp::base::operator""_MiB;
using llmp::providers::Access;
using llmp::providers::BackingId;
using llmp::providers::BackingKind;
using llmp::providers::ProviderError;
using llmp::providers::ReservationId;
using llmp::providers::fake::Contents;
using llmp::providers::fake::FakeDeviceMemory;
using llmp::providers::fake::kPoison;
using llmp::providers::fake::Operation;

constexpr std::size_t kDevice = 0;
constexpr std::size_t kHost = 1;

class DeviceMemoryTest : public ::testing::Test {
 protected:
  std::byte* At(ReservationId reservation, Bytes offset) {
    const std::uint64_t address = memory_.RangeOf(reservation).value().base + offset.value();
    return reinterpret_cast<std::byte*>(address);  // NOLINT(performance-no-int-to-ptr)
  }

  FakeDeviceMemory memory_{2_MiB, 16_MiB};
};

TEST_F(DeviceMemoryTest, BackingIsMappedWholeAndAccessIsExplicit) {
  ASSERT_EQ(memory_.Classes().size(), 2U);
  EXPECT_EQ(memory_.Classes()[kHost].kind, BackingKind::kHost);
  const ReservationId reservation = memory_.Reserve(8_MiB).value();
  EXPECT_EQ(memory_.RangeOf(reservation).value().base % (2_MiB).value(), 0U);
  const BackingId backing = memory_.Create(kHost, 4_MiB).value();
  ASSERT_TRUE(memory_.Map(reservation, 2_MiB, backing).has_value());
  ASSERT_TRUE(memory_.SetAccess(reservation, 2_MiB, 4_MiB, Access::kReadWrite).has_value());
  std::byte* data = At(reservation, 2_MiB);
  EXPECT_EQ(data[0], kPoison);  // fresh backing holds nothing to rely on
  std::memset(data, 7, (4_MiB).value());
  // The same backing, unmapped and mapped elsewhere, keeps its contents.
  ASSERT_TRUE(memory_.Unmap(reservation, 2_MiB, 4_MiB).has_value());
  ASSERT_TRUE(memory_.Map(reservation, 4_MiB, backing).has_value());
  ASSERT_TRUE(memory_.SetAccess(reservation, 4_MiB, 4_MiB, Access::kRead).has_value());
  EXPECT_EQ(At(reservation, 4_MiB)[(4_MiB).value() - 1], std::byte{7});
  ASSERT_TRUE(memory_.Unmap(reservation, 4_MiB, 4_MiB).has_value());
  ASSERT_TRUE(memory_.Release(backing).has_value());
  ASSERT_TRUE(memory_.Free(reservation).has_value());
  EXPECT_EQ(memory_.reservations(), 0U);
  EXPECT_EQ(memory_.backings(), 0U);
  EXPECT_EQ(memory_.in_use(), Bytes());
}

TEST_F(DeviceMemoryTest, MisuseIsRefused) {
  EXPECT_EQ(FailedCode(memory_.Reserve(Bytes(4096))), ProviderError::kInvalid);  // not a granule
  const ReservationId reservation = memory_.Reserve(6_MiB).value();
  const BackingId a = memory_.Create(kDevice, 4_MiB).value();
  const BackingId b = memory_.Create(kDevice, 2_MiB).value();
  EXPECT_EQ(FailedCode(memory_.Create(kDevice, Bytes(4096))), ProviderError::kInvalid);
  EXPECT_EQ(FailedCode(memory_.Create(7, 2_MiB)), ProviderError::kInvalid);
  EXPECT_EQ(FailedCode(memory_.Map(reservation, 4_MiB, a)),
            ProviderError::kInvalid);  // runs outside
  EXPECT_EQ(FailedCode(memory_.Map(reservation, Bytes(4096), a)),
            ProviderError::kInvalid);  // unaligned
  ASSERT_TRUE(memory_.Map(reservation, 0_MiB, a).has_value());
  EXPECT_EQ(FailedCode(memory_.Map(reservation, 2_MiB, b)), ProviderError::kInvalid);  // overlaps
  EXPECT_EQ(FailedCode(memory_.Map(reservation, 4_MiB, a)),
            ProviderError::kInvalid);  // mapped twice
  ASSERT_TRUE(memory_.Map(reservation, 4_MiB, b).has_value());
  // Unmap and access take whole mappings only.
  EXPECT_EQ(FailedCode(memory_.Unmap(reservation, 0_MiB, 2_MiB)), ProviderError::kInvalid);
  EXPECT_EQ(FailedCode(memory_.SetAccess(reservation, 2_MiB, 4_MiB, Access::kRead)),
            ProviderError::kInvalid);
  EXPECT_TRUE(memory_.SetAccess(reservation, 0_MiB, 6_MiB, Access::kRead).has_value());
  // Nothing mapped is released or freed.
  EXPECT_EQ(FailedCode(memory_.Release(a)), ProviderError::kInvalid);
  EXPECT_EQ(FailedCode(memory_.Free(reservation)), ProviderError::kInvalid);
  ASSERT_TRUE(memory_.Unmap(reservation, 0_MiB, 6_MiB).has_value());  // both at once
  ASSERT_TRUE(memory_.Release(a).has_value());
  EXPECT_EQ(FailedCode(memory_.Release(a)), ProviderError::kInvalid);  // stale
  ASSERT_TRUE(memory_.Release(b).has_value());
  ASSERT_TRUE(memory_.Free(reservation).has_value());
  EXPECT_EQ(FailedCode(memory_.RangeOf(reservation)), ProviderError::kInvalid);
}

TEST_F(DeviceMemoryTest, CapacityAndScriptedFailuresChangeNothing) {
  const BackingId all = memory_.Create(kHost, 16_MiB).value();
  EXPECT_EQ(FailedCode(memory_.Create(kHost, 2_MiB)), ProviderError::kOutOfMemory);
  ASSERT_TRUE(memory_.Release(all).has_value());
  const ReservationId reservation = memory_.Reserve(2_MiB).value();
  const BackingId backing = memory_.Create(kHost, 2_MiB).value();
  memory_.FailNext(Operation::kMap, ProviderError::kFailed);
  EXPECT_EQ(FailedCode(memory_.Map(reservation, 0_MiB, backing)), ProviderError::kFailed);
  ASSERT_TRUE(
      memory_.Map(reservation, 0_MiB, backing).has_value());  // nothing changed: it maps now
  ASSERT_TRUE(memory_.Unmap(reservation, 0_MiB, 2_MiB).has_value());
  ASSERT_TRUE(memory_.Release(backing).has_value());
  ASSERT_TRUE(memory_.Free(reservation).has_value());
}

TEST(DeviceMemoryRangeTest, AlignmentPaddingCannotWrapAReservation) {
  constexpr std::uint64_t kGranularity = std::uint64_t{3} * 4096;
  FakeDeviceMemory memory(Bytes(kGranularity), Bytes(0));
  const Bytes largest((std::numeric_limits<std::uint64_t>::max() / kGranularity) * kGranularity);
  EXPECT_EQ(FailedCode(memory.Reserve(largest)), ProviderError::kOutOfMemory);
  EXPECT_EQ(memory.reservations(), 0U);
}

// An unknown outcome is a fault, not a retry: what it touched is
// undetermined, and every later call on it is refused, even when the
// driver did what it was asked.
TEST_F(DeviceMemoryTest, UnknownOutcomesAreNeverRetried) {
  const ReservationId reservation = memory_.Reserve(4_MiB).value();
  const BackingId first = memory_.Create(kHost, 2_MiB).value();
  const BackingId second = memory_.Create(kHost, 2_MiB).value();
  memory_.FailNext(Operation::kMap, ProviderError::kUnknown, /*applied=*/true);
  EXPECT_EQ(FailedCode(memory_.Map(reservation, 0_MiB, first)), ProviderError::kUnknown);
  EXPECT_TRUE(memory_.Undetermined(reservation));
  EXPECT_TRUE(memory_.Undetermined(first));
  EXPECT_EQ(FailedCode(memory_.RangeOf(reservation)), ProviderError::kUndetermined);
  EXPECT_EQ(FailedCode(memory_.Map(reservation, 2_MiB, second)), ProviderError::kUndetermined);
  EXPECT_EQ(FailedCode(memory_.Release(first)), ProviderError::kUndetermined);
  EXPECT_EQ(FailedCode(memory_.Free(reservation)), ProviderError::kUndetermined);
  EXPECT_FALSE(memory_.Undetermined(second));
  // A release whose outcome is unknown is never repeated.
  memory_.FailNext(Operation::kRelease, ProviderError::kUnknown, /*applied=*/true);
  EXPECT_EQ(FailedCode(memory_.Release(second)), ProviderError::kUnknown);
  EXPECT_EQ(FailedCode(memory_.Release(second)), ProviderError::kUndetermined);
  // A create whose outcome is unknown may have made backing: it stays
  // charged, with no handle anyone can use.
  memory_.FailNext(Operation::kCreate, ProviderError::kUnknown, /*applied=*/true);
  EXPECT_EQ(FailedCode(memory_.Create(kHost, 2_MiB)), ProviderError::kUnknown);
  // What is left is the owner's to quarantine; the fake cleans up at the end.
  EXPECT_EQ(memory_.backings(), 3U);
  EXPECT_EQ(memory_.UndeterminedBytes(), 6_MiB);
}

TEST_F(DeviceMemoryTest, UnknownAccessKeepsItsBackingChargedAsUndetermined) {
  const ReservationId reservation = memory_.Reserve(4_MiB).value();
  const BackingId first = memory_.Create(kHost, 2_MiB).value();
  const BackingId second = memory_.Create(kHost, 2_MiB).value();
  ASSERT_TRUE(memory_.Map(reservation, 0_MiB, first).has_value());
  ASSERT_TRUE(memory_.Map(reservation, 2_MiB, second).has_value());
  memory_.FailNext(Operation::kSetAccess, ProviderError::kUnknown, /*applied=*/true);
  EXPECT_EQ(FailedCode(memory_.SetAccess(reservation, 0_MiB, 4_MiB, Access::kReadWrite)),
            ProviderError::kUnknown);
  EXPECT_TRUE(memory_.Undetermined(first));
  EXPECT_TRUE(memory_.Undetermined(second));
  EXPECT_EQ(memory_.UndeterminedBytes(), 4_MiB);
  EXPECT_EQ(FailedCode(memory_.RangeOf(reservation)), ProviderError::kUndetermined);
  EXPECT_EQ(FailedCode(memory_.Unmap(reservation, 0_MiB, 4_MiB)), ProviderError::kUndetermined);
}

// Touching absent backing is a bug, and the fake makes it fault: reserved
// address space, a mapping with no access yet, and an unmapped range.
using DeviceMemoryDeathTest = DeviceMemoryTest;

TEST_F(DeviceMemoryDeathTest, AbsentBackingFaults) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  const ReservationId reservation = memory_.Reserve(4_MiB).value();
  volatile std::byte* hole = At(reservation, 0_MiB);
  EXPECT_DEATH((void)hole[0], "");
  const BackingId backing = memory_.Create(kDevice, 2_MiB).value();
  ASSERT_TRUE(memory_.Map(reservation, 2_MiB, backing).has_value());
  volatile std::byte* no_access = At(reservation, 2_MiB);
  EXPECT_DEATH((void)no_access[0], "");
  ASSERT_TRUE(memory_.SetAccess(reservation, 2_MiB, 2_MiB, Access::kRead).has_value());
  const std::byte seen = no_access[0];
  EXPECT_EQ(seen, kPoison);
  EXPECT_DEATH(no_access[0] = std::byte{1}, "");  // read-only
  ASSERT_TRUE(memory_.Unmap(reservation, 2_MiB, 2_MiB).has_value());
  EXPECT_DEATH((void)no_access[0], "");
  ASSERT_TRUE(memory_.Release(backing).has_value());
  ASSERT_TRUE(memory_.Free(reservation).has_value());
}

// The address-only fake holds no bytes, so a replay can count calls at real
// scale (here 256 GiB of backing) under the same rules and capacity, and
// every byte of it still faults when touched.
TEST_F(DeviceMemoryDeathTest, AddressOnlyBackingKeepsTheRulesAndFaults) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  constexpr std::uint64_t kHuge = std::uint64_t{256} << 30U;  // 256 GiB
  FakeDeviceMemory memory(2_MiB, Bytes(kHuge), Contents::kNone);
  const ReservationId reservation = memory.Reserve(Bytes(kHuge)).value();
  const BackingId big = memory.Create(kHost, Bytes(kHuge - (2_MiB).value())).value();
  EXPECT_EQ(FailedCode(memory.Create(kHost, 4_MiB)), ProviderError::kOutOfMemory);
  const BackingId small = memory.Create(kHost, 2_MiB).value();
  EXPECT_EQ(memory.in_use(), Bytes(kHuge));
  ASSERT_TRUE(memory.Map(reservation, 0_MiB, small).has_value());
  EXPECT_EQ(FailedCode(memory.Map(reservation, 0_MiB, big)), ProviderError::kInvalid);
  ASSERT_TRUE(memory.Map(reservation, 2_MiB, big).has_value());
  ASSERT_TRUE(memory.SetAccess(reservation, 0_MiB, 2_MiB, Access::kReadWrite).has_value());
  const std::uint64_t base = memory.RangeOf(reservation).value().base;
  volatile auto* granted =
      reinterpret_cast<volatile std::byte*>(base);  // NOLINT(performance-no-int-to-ptr)
  EXPECT_DEATH((void)granted[0], "");               // no bytes behind it
  EXPECT_EQ(FailedCode(memory.Release(small)), ProviderError::kInvalid);  // still mapped
  ASSERT_TRUE(memory.Unmap(reservation, 0_MiB, Bytes(kHuge)).has_value());
  ASSERT_TRUE(memory.Release(small).has_value());
  ASSERT_TRUE(memory.Release(big).has_value());
  ASSERT_TRUE(memory.Free(reservation).has_value());
  EXPECT_EQ(memory.in_use(), Bytes());
  EXPECT_EQ(memory.backings(), 0U);
  EXPECT_EQ(memory.reservations(), 0U);
}

// A provider whose Create waits inside the driver until let go, so that a
// second caller can arrive while it is under way.
class BlockingProvider final : public llmp::providers::VmmProvider {
 public:
  BlockingProvider() : VmmProvider(2_MiB) {}
  std::span<const llmp::providers::AllocationClass> Classes() const override { return classes_; }

  bool Inside() const { return inside_.load(); }  // Create is under way
  void Go() { go_.store(true); }                  // lets it return

 protected:
  using Failure = llmp::providers::Failure;
  std::expected<std::uint64_t, Failure> DoReserve(Bytes size) override {
    const std::uint64_t base = next_;
    next_ += size.value();
    return base;
  }
  std::expected<void, Failure> DoFree(std::uint64_t /*base*/, Bytes /*size*/) override {
    return {};
  }
  std::expected<Handle, Failure> DoCreate(
      const llmp::providers::AllocationClass& /*allocation_class*/, Bytes /*size*/) override {
    inside_.store(true);
    while (!go_.load()) {
      std::this_thread::yield();
    }
    return Handle{1};
  }
  std::expected<void, Failure> DoRelease(Handle /*handle*/, Bytes /*size*/) override { return {}; }
  std::expected<void, Failure> DoMap(std::uint64_t /*address*/, Bytes /*size*/,
                                     Handle /*handle*/) override {
    return {};
  }
  std::expected<void, Failure> DoSetAccess(std::uint64_t /*address*/, Bytes /*size*/,
                                           Access /*access*/, bool /*host*/) override {
    return {};
  }
  std::expected<void, Failure> DoUnmap(std::uint64_t /*address*/, Bytes /*size*/) override {
    return {};
  }

 private:
  std::array<llmp::providers::AllocationClass, 1> classes_{llmp::providers::AllocationClass{
      .kind = BackingKind::kDevice, .location = 0, .granularity = 2_MiB}};
  std::uint64_t next_ = std::uint64_t{1} << 40U;
  std::atomic<bool> inside_{false};
  std::atomic<bool> go_{false};
};

// One thread calls a provider at a time (device_memory.h): a change made
// while another is under way (the VMM lane's Create, say) is fatal, not a
// silent race on the provider's tables. One after the other from two
// threads is fine.
TEST(DeviceMemoryCallerDeathTest, ChangesFromTwoThreadsAtOnceAreFatal) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  const auto overlap = [] {
    BlockingProvider provider;
    std::jthread lane([&] { std::ignore = provider.Create(0, 2_MiB); });
    while (!provider.Inside()) {
      std::this_thread::yield();
    }
    std::ignore = provider.Reserve(2_MiB);  // while the lane's Create is under way
    provider.Go();
  };
  EXPECT_DEATH(overlap(), "one thread calls it at a time");
  BlockingProvider provider;
  provider.Go();
  std::jthread([&] { EXPECT_TRUE(provider.Create(0, 2_MiB).has_value()); }).join();
  EXPECT_TRUE(provider.Reserve(2_MiB).has_value());
}

TEST_F(DeviceMemoryTest, ReservationAlignmentIsARealBaseGuarantee) {
  const auto alignment = memory_.ReservationAlignment().value();
  ASSERT_EQ(alignment, (2_MiB).value());
  for (const auto bytes : {2_MiB, 4_MiB, 8_MiB}) {
    auto reservation = memory_.Reserve(bytes);
    ASSERT_TRUE(reservation);
    auto address = memory_.RangeOf(*reservation);
    ASSERT_TRUE(address);
    EXPECT_EQ(address->base % alignment, 0U);
    EXPECT_TRUE(memory_.Free(*reservation));
  }
}

// Aliases (D-146): one backing mapped at several places shows the same
// bytes at each, every place unmaps on its own, and the backing is
// released only once no place maps it.
TEST_F(DeviceMemoryTest, AnAliasShowsTheSameBytesAndUnmapsOnItsOwn) {
  const ReservationId first = memory_.Reserve(4_MiB).value();
  const ReservationId second = memory_.Reserve(4_MiB).value();
  const BackingId shared = memory_.Create(kDevice, 2_MiB).value();
  EXPECT_EQ(memory_.Mappings(shared), 0U);
  // MapAlias only adds places; Map only makes the first.
  EXPECT_EQ(FailedCode(memory_.MapAlias(second, 0_MiB, shared)), ProviderError::kInvalid);
  ASSERT_TRUE(memory_.Map(first, 0_MiB, shared).has_value());
  EXPECT_EQ(FailedCode(memory_.Map(second, 0_MiB, shared)), ProviderError::kInvalid);
  ASSERT_TRUE(memory_.MapAlias(second, 0_MiB, shared).has_value());
  ASSERT_TRUE(memory_.MapAlias(first, 2_MiB, shared).has_value());  // twice in one reservation
  EXPECT_EQ(memory_.Mappings(shared), 3U);
  EXPECT_EQ(memory_.MappedAt(second, 0_MiB), shared);
  // An alias still maps into a hole only.
  const BackingId other = memory_.Create(kDevice, 2_MiB).value();
  ASSERT_TRUE(memory_.Map(second, 2_MiB, other).has_value());
  EXPECT_EQ(FailedCode(memory_.MapAlias(second, 2_MiB, shared)), ProviderError::kInvalid);

  // Each place has its own access, starting with none.
  ASSERT_TRUE(memory_.SetAccess(first, 0_MiB, 2_MiB, Access::kReadWrite).has_value());
  ASSERT_TRUE(memory_.SetAccess(second, 0_MiB, 2_MiB, Access::kRead).has_value());
  std::memset(At(first, 0_MiB), 0x3c, (2_MiB).value());
  EXPECT_EQ(At(second, 0_MiB)[0], std::byte{0x3c});
  EXPECT_EQ(At(second, 0_MiB)[(2_MiB).value() - 1], std::byte{0x3c});

  // Unmapped places one by one: the bytes stay at the others, and release
  // is refused until the last is gone.
  ASSERT_TRUE(memory_.Unmap(first, 0_MiB, 2_MiB).has_value());
  EXPECT_EQ(FailedCode(memory_.Unmap(first, 0_MiB, 2_MiB)), ProviderError::kInvalid);  // twice
  EXPECT_EQ(memory_.Mappings(shared), 2U);
  EXPECT_EQ(FailedCode(memory_.Release(shared)), ProviderError::kInvalid);
  EXPECT_EQ(At(second, 0_MiB)[17], std::byte{0x3c});
  ASSERT_TRUE(memory_.Unmap(first, 2_MiB, 2_MiB).has_value());
  EXPECT_EQ(FailedCode(memory_.Release(shared)), ProviderError::kInvalid);
  EXPECT_EQ(At(second, 0_MiB)[(2_MiB).value() - 1], std::byte{0x3c});
  ASSERT_TRUE(memory_.Unmap(second, 0_MiB, 2_MiB).has_value());
  EXPECT_EQ(memory_.Mappings(shared), 0U);
  // Mapped nowhere again: Map, not MapAlias, maps it, contents kept.
  EXPECT_EQ(FailedCode(memory_.MapAlias(first, 0_MiB, shared)), ProviderError::kInvalid);
  ASSERT_TRUE(memory_.Map(first, 0_MiB, shared).has_value());
  ASSERT_TRUE(memory_.SetAccess(first, 0_MiB, 2_MiB, Access::kRead).has_value());
  EXPECT_EQ(At(first, 0_MiB)[5], std::byte{0x3c});
  ASSERT_TRUE(memory_.Unmap(first, 0_MiB, 2_MiB).has_value());
  ASSERT_TRUE(memory_.Release(shared).has_value());
  EXPECT_EQ(memory_.Mappings(shared), 0U);  // stale: names nothing
  EXPECT_EQ(FailedCode(memory_.Release(shared)), ProviderError::kInvalid);

  ASSERT_TRUE(memory_.Unmap(second, 2_MiB, 2_MiB).has_value());
  ASSERT_TRUE(memory_.Release(other).has_value());
  ASSERT_TRUE(memory_.Free(first).has_value());
  ASSERT_TRUE(memory_.Free(second).has_value());
  EXPECT_EQ(memory_.backings(), 0U);
  EXPECT_EQ(memory_.in_use(), Bytes());
}

// A fork: the shared extents alias the parent's, the tail is private
// backing with a copy of the parent's tail, and a write to either tail
// stays in its own.
TEST_F(DeviceMemoryTest, AForkSharesItsPrefixAndKeepsItsTailPrivate) {
  const ReservationId parent = memory_.Reserve(6_MiB).value();
  const ReservationId child = memory_.Reserve(6_MiB).value();
  std::array<BackingId, 2> prefix{};
  for (std::size_t i = 0; i < prefix.size(); ++i) {
    prefix[i] = memory_.Create(kDevice, 2_MiB).value();
    ASSERT_TRUE(memory_.Map(parent, Bytes(i * (2_MiB).value()), prefix[i]).has_value());
  }
  const BackingId parent_tail = memory_.Create(kDevice, 2_MiB).value();
  ASSERT_TRUE(memory_.Map(parent, 4_MiB, parent_tail).has_value());
  ASSERT_TRUE(memory_.SetAccess(parent, 0_MiB, 6_MiB, Access::kReadWrite).has_value());
  std::memset(At(parent, 0_MiB), 0x11, (6_MiB).value());

  ASSERT_TRUE(memory_.MapAliases(child, 0_MiB, prefix, Access::kReadWrite).has_value());
  const BackingId child_tail = memory_.Create(kDevice, 2_MiB).value();
  ASSERT_TRUE(memory_.Map(child, 4_MiB, child_tail).has_value());
  ASSERT_TRUE(memory_.SetAccess(child, 4_MiB, 2_MiB, Access::kReadWrite).has_value());
  std::memcpy(At(child, 4_MiB), At(parent, 4_MiB), (2_MiB).value());

  At(child, 4_MiB)[3] = std::byte{0x22};
  At(parent, 4_MiB)[4] = std::byte{0x33};
  EXPECT_EQ(At(parent, 4_MiB)[3], std::byte{0x11});
  EXPECT_EQ(At(child, 4_MiB)[4], std::byte{0x11});
  EXPECT_EQ(At(child, 0_MiB)[0], std::byte{0x11});
  EXPECT_EQ(At(child, Bytes((4_MiB).value() - 1))[0], std::byte{0x11});  // the prefix's last
  EXPECT_EQ(memory_.Mappings(prefix[0]), 2U);
  EXPECT_EQ(memory_.Mappings(parent_tail), 1U);

  // The parent goes first; the child keeps the prefix alone.
  ASSERT_TRUE(memory_.Unmap(parent, 0_MiB, 6_MiB).has_value());
  ASSERT_TRUE(memory_.Release(parent_tail).has_value());
  for (const BackingId backing : prefix) {
    EXPECT_EQ(FailedCode(memory_.Release(backing)), ProviderError::kInvalid);
  }
  EXPECT_EQ(At(child, 2_MiB)[100], std::byte{0x11});
  ASSERT_TRUE(memory_.Unmap(child, 0_MiB, 6_MiB).has_value());
  for (const BackingId backing : prefix) {
    ASSERT_TRUE(memory_.Release(backing).has_value());
  }
  ASSERT_TRUE(memory_.Release(child_tail).has_value());
  ASSERT_TRUE(memory_.Free(parent).has_value());
  ASSERT_TRUE(memory_.Free(child).has_value());
  EXPECT_EQ(memory_.backings(), 0U);
}

// MapAliases is all or nothing on a known failure, at any step; an
// unknown outcome is returned with nothing more undone. (A failed undo:
// AFailedAliasUndoQuarantinesTheRun.)
TEST_F(DeviceMemoryTest, AFailedAliasRunUndoesWhatItMapped) {
  FakeDeviceMemory memory(2_MiB, 32_MiB);
  const ReservationId parent = memory.Reserve(6_MiB).value();
  const ReservationId child = memory.Reserve(6_MiB).value();
  std::array<BackingId, 3> extents{};
  for (std::size_t i = 0; i < extents.size(); ++i) {
    extents[i] = memory.Create(kDevice, 2_MiB).value();
    ASSERT_TRUE(memory.Map(parent, Bytes(i * (2_MiB).value()), extents[i]).has_value());
  }
  const auto unchanged = [&] {
    for (std::size_t i = 0; i < extents.size(); ++i) {
      EXPECT_EQ(memory.Mappings(extents[i]), 1U);
      EXPECT_FALSE(memory.MappedAt(child, Bytes(i * (2_MiB).value())).has_value());
    }
  };

  // Nothing to map, a stale backing, or a run past the end of the address
  // space: refused before anything is mapped.
  EXPECT_EQ(FailedCode(memory.MapAliases(child, 0_MiB, {}, Access::kRead)),
            ProviderError::kInvalid);
  const std::array<BackingId, 1> stale{BackingId()};
  EXPECT_EQ(FailedCode(memory.MapAliases(child, 0_MiB, stale, Access::kRead)),
            ProviderError::kInvalid);
  EXPECT_EQ(FailedCode(memory.MapAliases(child, Bytes(std::numeric_limits<std::uint64_t>::max() - (1_MiB).value()),
                extents, Access::kRead)),
            ProviderError::kInvalid);
  unchanged();

  // The second place is taken: the first is undone.
  const BackingId blocker = memory.Create(kDevice, 2_MiB).value();
  ASSERT_TRUE(memory.Map(child, 2_MiB, blocker).has_value());
  EXPECT_EQ(FailedCode(memory.MapAliases(child, 0_MiB, extents, Access::kRead)),
            ProviderError::kInvalid);
  EXPECT_FALSE(memory.MappedAt(child, 0_MiB).has_value());
  ASSERT_TRUE(memory.Unmap(child, 2_MiB, 2_MiB).has_value());
  ASSERT_TRUE(memory.Release(blocker).has_value());
  unchanged();

  // A backing mapped nowhere is no alias.
  const BackingId loose = memory.Create(kDevice, 2_MiB).value();
  const std::array<BackingId, 2> with_loose{extents[0], loose};
  EXPECT_EQ(FailedCode(memory.MapAliases(child, 0_MiB, with_loose, Access::kRead)),
            ProviderError::kInvalid);
  unchanged();
  EXPECT_EQ(memory.Mappings(loose), 0U);
  ASSERT_TRUE(memory.Release(loose).has_value());

  // Places follow each backing's own size: a larger one first runs the
  // third past the reservation's end, and the two mapped are undone.
  const ReservationId other = memory.Reserve(4_MiB).value();
  const BackingId big = memory.Create(kDevice, 4_MiB).value();
  ASSERT_TRUE(memory.Map(other, 0_MiB, big).has_value());
  const std::array<BackingId, 3> too_long{big, extents[1], extents[2]};
  EXPECT_EQ(FailedCode(memory.MapAliases(child, 0_MiB, too_long, Access::kRead)),
            ProviderError::kInvalid);
  EXPECT_EQ(memory.Mappings(big), 1U);
  unchanged();
  // Two of them fit, mixed sizes and all.
  const std::array<BackingId, 2> mixed{big, extents[1]};
  ASSERT_TRUE(memory.MapAliases(child, 0_MiB, mixed, Access::kRead).has_value());
  EXPECT_EQ(memory.MappedAt(child, 4_MiB), extents[1]);
  ASSERT_TRUE(memory.Unmap(child, 0_MiB, 6_MiB).has_value());
  unchanged();

  // Every map succeeds and the access call fails: all three undone.
  memory.FailNext(Operation::kSetAccess, ProviderError::kFailed);
  EXPECT_EQ(FailedCode(memory.MapAliases(child, 0_MiB, extents, Access::kRead)),
            ProviderError::kFailed);
  unchanged();

  // Success, then an unknown access outcome on a second run: returned as
  // it is, the reservation and its backing undetermined, nothing undone.
  ASSERT_TRUE(memory.MapAliases(child, 0_MiB, extents, Access::kRead).has_value());
  for (const BackingId backing : extents) {
    EXPECT_EQ(memory.Mappings(backing), 2U);
  }
  ASSERT_TRUE(memory.Unmap(child, 0_MiB, 6_MiB).has_value());
  memory.FailNext(Operation::kSetAccess, ProviderError::kUnknown);
  EXPECT_EQ(FailedCode(memory.MapAliases(child, 0_MiB, extents, Access::kRead)),
            ProviderError::kUnknown);
  EXPECT_TRUE(memory.Undetermined(child));
  EXPECT_TRUE(memory.Undetermined(extents[0]));
  EXPECT_EQ(memory.Mappings(extents[0]), 2U);
  EXPECT_EQ(FailedCode(memory.Unmap(child, 0_MiB, 6_MiB)), ProviderError::kUndetermined);
  EXPECT_EQ(FailedCode(memory.MapAlias(parent, 0_MiB, extents[0])), ProviderError::kUndetermined);
}

// Poison on remap never reaches bytes another place still shows: granting
// read-write access to an alias keeps the shared contents.
TEST_F(DeviceMemoryTest, PoisonOnRemapSkipsAliases) {
  const ReservationId first = memory_.Reserve(4_MiB).value();
  const ReservationId second = memory_.Reserve(4_MiB).value();
  const BackingId shared = memory_.Create(kDevice, 2_MiB).value();
  const BackingId fresh = memory_.Create(kDevice, 2_MiB).value();
  ASSERT_TRUE(memory_.Map(first, 0_MiB, shared).has_value());
  ASSERT_TRUE(memory_.SetAccess(first, 0_MiB, 2_MiB, Access::kReadWrite).has_value());
  std::memset(At(first, 0_MiB), 0x44, (2_MiB).value());
  memory_.SetPoisonOnRemap(true);
  ASSERT_TRUE(memory_.MapAlias(second, 0_MiB, shared).has_value());
  ASSERT_TRUE(memory_.Map(second, 2_MiB, fresh).has_value());
  ASSERT_TRUE(memory_.SetAccess(second, 0_MiB, 4_MiB, Access::kReadWrite).has_value());
  EXPECT_EQ(memory_.poisoned_remaps(), 1U);  // the fresh extent only
  EXPECT_EQ(At(second, 0_MiB)[9], std::byte{0x44});
  EXPECT_EQ(At(first, 0_MiB)[9], std::byte{0x44});
  EXPECT_EQ(At(second, 2_MiB)[9], kPoison);
  ASSERT_TRUE(memory_.Poison(second, 0_MiB, 4_MiB).has_value());
  EXPECT_EQ(At(first, 0_MiB)[9], std::byte{0x44});
  // Once it is the only place, its bytes are its own to poison.
  ASSERT_TRUE(memory_.Unmap(first, 0_MiB, 2_MiB).has_value());
  ASSERT_TRUE(memory_.Poison(second, 0_MiB, 2_MiB).has_value());
  EXPECT_EQ(At(second, 0_MiB)[9], kPoison);
  memory_.SetPoisonOnRemap(false);
}

// A place left in an undetermined reservation pins its backing for good:
// the backing is undetermined too, so the owner of another place, who
// unmaps its own place without error, is refused its release as
// kUndetermined (capacity lost), never kInvalid (a misuse to retry).
TEST_F(DeviceMemoryTest, AnAliasInAQuarantinedReservationQuarantinesItsBacking) {
  const ReservationId parent = memory_.Reserve(4_MiB).value();
  const ReservationId child = memory_.Reserve(4_MiB).value();
  const BackingId first = memory_.Create(kDevice, 2_MiB).value();
  const BackingId second = memory_.Create(kDevice, 2_MiB).value();
  ASSERT_TRUE(memory_.Map(parent, 0_MiB, first).has_value());
  ASSERT_TRUE(memory_.Map(parent, 2_MiB, second).has_value());
  // An alias run whose second map has an unknown outcome: the first alias
  // stays behind in the undetermined child.
  ASSERT_TRUE(memory_.MapAlias(child, 0_MiB, first).has_value());
  memory_.FailNext(Operation::kMap, ProviderError::kUnknown);
  EXPECT_EQ(FailedCode(memory_.MapAlias(child, 2_MiB, second)), ProviderError::kUnknown);
  ASSERT_TRUE(memory_.Undetermined(child));
  EXPECT_TRUE(memory_.Undetermined(first));
  ASSERT_TRUE(memory_.Unmap(parent, 0_MiB, 4_MiB).has_value());
  EXPECT_EQ(FailedCode(memory_.Release(first)), ProviderError::kUndetermined);
  EXPECT_EQ(FailedCode(memory_.Release(second)), ProviderError::kUndetermined);

  // The other place unmapped first, then an unknown outcome beside the
  // alias, on a range that does not cover it.
  const ReservationId owner = memory_.Reserve(2_MiB).value();
  const ReservationId fork = memory_.Reserve(4_MiB).value();
  const BackingId shared = memory_.Create(kDevice, 2_MiB).value();
  const BackingId own = memory_.Create(kDevice, 2_MiB).value();
  ASSERT_TRUE(memory_.Map(owner, 0_MiB, shared).has_value());
  ASSERT_TRUE(memory_.MapAlias(fork, 0_MiB, shared).has_value());
  ASSERT_TRUE(memory_.Map(fork, 2_MiB, own).has_value());
  ASSERT_TRUE(memory_.Unmap(owner, 0_MiB, 2_MiB).has_value());
  memory_.FailNext(Operation::kSetAccess, ProviderError::kUnknown);
  EXPECT_EQ(FailedCode(memory_.SetAccess(fork, 2_MiB, 2_MiB, Access::kReadWrite)),
            ProviderError::kUnknown);
  EXPECT_TRUE(memory_.Undetermined(shared));
  EXPECT_EQ(FailedCode(memory_.Release(shared)), ProviderError::kUndetermined);
  EXPECT_EQ(memory_.UndeterminedBytes(), 8_MiB);
  ASSERT_TRUE(memory_.Free(owner).has_value());
  ASSERT_TRUE(memory_.Free(parent).has_value());
  // The rest is the owner's to quarantine; the fake cleans up at the end.
}

// A rollback whose own unmap fails, known or unknown, leaves places of
// this call mapped, or perhaps mapped: the run's reservation and every
// backing still mapped in it are quarantined and the call reports
// kUndetermined, so kFailed always means a clean rollback. The backings
// stay charged; the parent's own places still unmap.
TEST_F(DeviceMemoryTest, AFailedAliasUndoQuarantinesTheRun) {
  for (const auto& [undo, applied] : {std::pair(ProviderError::kFailed, false),
                                      std::pair(ProviderError::kUnknown, false),
                                      std::pair(ProviderError::kUnknown, true)}) {
    SCOPED_TRACE(std::format("undo {} applied {}", static_cast<int>(undo), applied));
    FakeDeviceMemory memory(2_MiB, 32_MiB);
    const ReservationId parent = memory.Reserve(4_MiB).value();
    const ReservationId child = memory.Reserve(4_MiB).value();
    std::array<BackingId, 2> extents{};
    for (std::size_t i = 0; i < extents.size(); ++i) {
      extents[i] = memory.Create(kDevice, 2_MiB).value();
      ASSERT_TRUE(memory.Map(parent, Bytes(i * (2_MiB).value()), extents[i]).has_value());
    }
    memory.FailNext(Operation::kSetAccess, ProviderError::kFailed);
    memory.FailNext(Operation::kUnmap, undo, applied);
    EXPECT_EQ(FailedCode(memory.MapAliases(child, 0_MiB, extents, Access::kRead)),
              ProviderError::kUndetermined);
    EXPECT_TRUE(memory.Undetermined(child));
    for (const BackingId backing : extents) {
      EXPECT_TRUE(memory.Undetermined(backing));
      EXPECT_EQ(memory.Mappings(backing), 2U);
    }
    EXPECT_EQ(FailedCode(memory.Unmap(child, 0_MiB, 4_MiB)), ProviderError::kUndetermined);
    EXPECT_EQ(memory.UndeterminedBytes(), 4_MiB);
    EXPECT_EQ(memory.backings(), 2U);
    // The parent's own places still unmap; the backings stay charged.
    ASSERT_TRUE(memory.Unmap(parent, 0_MiB, 4_MiB).has_value());
    for (const BackingId backing : extents) {
      EXPECT_EQ(FailedCode(memory.Release(backing)), ProviderError::kUndetermined);
    }
    EXPECT_EQ(memory.backings(), 2U);
    ASSERT_TRUE(memory.Free(parent).has_value());
  }
}

// A map whose outcome is unknown may have mapped the backing at another
// place without counting it: poison never reaches an undetermined backing
// through the place it is known at.
TEST_F(DeviceMemoryTest, PoisonSkipsABackingAnUnknownAliasLeftUndetermined) {
  const ReservationId parent = memory_.Reserve(2_MiB).value();
  const ReservationId child = memory_.Reserve(2_MiB).value();
  const BackingId shared = memory_.Create(kDevice, 2_MiB).value();
  ASSERT_TRUE(memory_.Map(parent, 0_MiB, shared).has_value());
  ASSERT_TRUE(memory_.SetAccess(parent, 0_MiB, 2_MiB, Access::kReadWrite).has_value());
  std::memset(At(parent, 0_MiB), 0x55, (2_MiB).value());
  memory_.SetPoisonOnRemap(true);
  const std::uint64_t poisoned = memory_.poisoned_remaps();
  memory_.FailNext(Operation::kMap, ProviderError::kUnknown, /*applied=*/true);
  EXPECT_EQ(FailedCode(memory_.MapAlias(child, 0_MiB, shared)), ProviderError::kUnknown);
  ASSERT_TRUE(memory_.Undetermined(shared));
  EXPECT_EQ(memory_.Mappings(shared), 1U);
  ASSERT_TRUE(memory_.Poison(parent, 0_MiB, 2_MiB).has_value());
  ASSERT_TRUE(memory_.SetAccess(parent, 0_MiB, 2_MiB, Access::kReadWrite).has_value());
  EXPECT_EQ(memory_.poisoned_remaps(), poisoned);
  EXPECT_EQ(At(parent, 0_MiB)[11], std::byte{0x55});
  memory_.SetPoisonOnRemap(false);
  ASSERT_TRUE(memory_.Unmap(parent, 0_MiB, 2_MiB).has_value());
  ASSERT_TRUE(memory_.Free(parent).has_value());
}

}  // namespace
