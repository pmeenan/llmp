// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The deterministic device-memory fake (docs/architecture.md#providers):
// VmmProvider over real host memory, so misuse is caught, not assumed.
//   - A reservation is address space with no access at all: touching it
//     faults unless backing is mapped there with access granted.
//   - Backing is an anonymous memory file, filled with a poison pattern
//     when it is created and again before it is released, so code that
//     reads what nothing wrote sees the poison.
//   - Mapping maps that file at the address with no access, shared, so
//     every alias of one backing shows the same bytes; SetAccess grants it;
//     Unmap puts the reservation's no-access hole back.
// Every allocation class is served from host memory: the fake proves
// llmpalooza's logic, not GPU placement or performance. Tests can make the
// next call of an operation fail with a chosen error.
//
// An address-only fake (Contents::kNone) keeps the shared rules, the
// capacity and the no-access reservations, but its backing holds no bytes:
// Map, SetAccess and Unmap leave the reservation a no-access hole, so
// touching any of it faults. It is for replays that count provider calls
// at real scale and never touch contents (the retained-backing replay).

#ifndef LLMP_PROVIDERS_FAKE_FAKE_DEVICE_MEMORY_H_
#define LLMP_PROVIDERS_FAKE_FAKE_DEVICE_MEMORY_H_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

#include "base/bytes.h"
#include "providers/device_memory.h"

namespace llmp::providers::fake {

// The byte every fresh or released backing is filled with.
inline constexpr std::byte kPoison{0xa5};

enum class Operation : std::uint8_t {
  kReserve,
  kFree,
  kCreate,
  kRelease,
  kMap,
  kSetAccess,
  kUnmap
};

// Whether backing holds host memory (kPoisoned) or nothing (kNone).
enum class Contents : std::uint8_t { kPoisoned, kNone };

class FakeDeviceMemory final : public VmmProvider {
 public:
  // One device class and one host class at `granularity`, which must be a
  // multiple of the host page size. `capacity` bounds the backing that may
  // exist at once, across classes.
  FakeDeviceMemory(Bytes granularity, Bytes capacity, Contents contents = Contents::kPoisoned);
  ~FakeDeviceMemory() override;

  FakeDeviceMemory(const FakeDeviceMemory&) = delete;
  FakeDeviceMemory& operator=(const FakeDeviceMemory&) = delete;
  FakeDeviceMemory(FakeDeviceMemory&&) = delete;
  FakeDeviceMemory& operator=(FakeDeviceMemory&&) = delete;

  std::span<const AllocationClass> Classes() const override { return classes_; }
  Bytes ReservationAlignment() const override {
    const auto grain = Granularity().value();
    return Bytes(grain & (~grain + 1));
  }

  // The next call of `operation` fails with `error`. By default it changes
  // nothing; with `applied`, it does what it was asked and still reports
  // the failure, as a driver whose outcome is unknown may have.
  void FailNext(Operation operation, ProviderError error, bool applied = false) {
    failures_[operation] = Scripted{.error = error, .applied = applied};
  }

  // Calls `hook` first in every Create (kCreate) or Release (kRelease), on
  // the calling thread (a lane's): a test blocks or times the provider
  // there. Cleared by a null hook. Set it while nothing calls the provider.
  void Hook(Operation operation, std::function<void()> hook) {
    const std::scoped_lock lock(hooks_mutex_);
    hooks_[operation] = std::move(hook);
  }

  Bytes in_use() const { return Bytes(in_use_.load(std::memory_order_acquire)); }
  Bytes capacity() const { return Bytes(capacity_.load(std::memory_order_acquire)); }
  Bytes initial_capacity() const { return initial_capacity_; }

  // Dynamic physical capacity-loss / recovery injection (D-050): changes the
  // physical ceiling while allocations are live without touching or
  // corrupting existing mappings. Subsequent Create calls whose total would
  // exceed the ceiling fail cleanly with ProviderError::kOutOfMemory.
  // Thread-safe: may be called from a test thread or a provider hook.
  void SetCapacity(Bytes new_capacity) {
    capacity_.store(new_capacity.value(), std::memory_order_release);
  }
  Bytes InjectCapacityLoss(Bytes lost_bytes);
  void RestoreCapacity() { SetCapacity(initial_capacity_); }

 protected:
  std::expected<std::uint64_t, Failure> DoReserve(Bytes size) override;
  std::expected<void, Failure> DoFree(std::uint64_t base, Bytes size) override;
  std::expected<Handle, Failure> DoCreate(const AllocationClass& allocation_class,
                                          Bytes size) override;
  std::expected<void, Failure> DoRelease(Handle handle, Bytes size) override;
  std::expected<void, Failure> DoMap(std::uint64_t address, Bytes size, Handle handle) override;
  std::expected<void, Failure> DoSetAccess(std::uint64_t address, Bytes size, Access access,
                                           bool host) override;
  std::expected<void, Failure> DoUnmap(std::uint64_t address, Bytes size) override;
  std::expected<void, Failure> DoPoison(std::uint64_t address, Bytes size, bool host) override;

 private:
  struct Scripted {
    ProviderError error = ProviderError::kFailed;
    bool applied = false;
  };
  // A scripted failure for this operation, consumed.
  std::optional<Scripted> Take(Operation operation);

  std::vector<AllocationClass> classes_;
  Bytes initial_capacity_;
  std::atomic<std::uint64_t> capacity_;
  Contents contents_;
  Handle next_unbacked_ = 0;  // handles of address-only backing
  std::atomic<std::uint64_t> in_use_{0};
  std::map<Operation, Scripted> failures_;
  std::mutex hooks_mutex_;
  std::map<Operation, std::function<void()>> hooks_;
  void RunHook(Operation operation);
  // Reservations this fake made, to unmap any left at destruction.
  std::map<std::uint64_t, Bytes> reserved_;
  // Backing by handle: the file descriptor, or with Contents::kNone a
  // counter that names no file.
  std::map<Handle, Bytes> files_;
};

}  // namespace llmp::providers::fake

#endif  // LLMP_PROVIDERS_FAKE_FAKE_DEVICE_MEMORY_H_
