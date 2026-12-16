// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The device-memory provider (D-006, D-026, D-033, D-034;
// docs/architecture.md#providers): explicit virtual reservations, physical
// backing in an allocation class, and mapping with access control. Nothing
// here pages on demand. Touching address space whose backing is absent is a
// bug, and the fake makes it fault.
//
// This header holds no vendor types. A CUDA build implements it through the
// driver's VMM API (providers/cuda/), and every build has the
// deterministic fake (providers/fake/). Calls can block: they run on the
// VMM lane, or the device submission lane without one, never on the
// scheduler thread (D-048).
//
// One thread calls a provider at a time; nothing inside is synchronized.
// While the lanes run that is the one lane given the provider (a program
// with a VMM lane gives its device lane none), and the program's own
// thread calls it only when that lane has nothing in flight: at setup, at
// teardown, or after the work it waited for. A VMM lane with a handle
// reserve (scheduler::ReserveSettings) also calls it while it has no
// command, so beside one the program's thread calls it only before the
// lane runs or after it has stopped. A call that changes the
// provider (Reserve, Free, Create, Release, Map, MapAlias, MapAliases,
// SetAccess, Unmap, Poison) while another is under way is fatal; a read
// (RangeOf, MappedAt, Mappings, SizeOf, Undetermined, the counts) must not
// overlap one either, which nothing checks. The
// driver's own calls may run alongside the device lanes' copies and fences.
//
// VmmProvider holds the rules every implementation shares, so the fake and
// CUDA reject the same misuse the same way:
//   - a reservation is address space only, a multiple of the granularity;
//   - backing is created in one allocation class, a multiple of that
//     class's granularity, and filled with nothing a caller may rely on;
//   - a backing is mapped whole, at a granularity-aligned offset inside one
//     reservation, into a hole: by Map when it is mapped nowhere, by
//     MapAlias at a further place while it is mapped (an alias: every place
//     shows the same bytes, D-146);
//   - a mapping starts with no access, until SetAccess grants it;
//   - Unmap removes whole mappings only, each place on its own;
//   - backing is released only when no place maps it any more, and a
//     reservation freed only when nothing is mapped in it.
// Nothing here waits for the device: the driver neither waits for nor
// protects work in flight through a place. A place is unmapped only once
// the work using it has completed (its fences, D-048); the backing behind
// it lives on while another place maps it, so work through the others is
// unaffected, and the refusal to release mapped backing is the guard that
// keeps its last place from outliving it.
// Identities are generation-checked: a stale one names nothing. A primitive
// whose outcome is unknown (kUnknown) leaves the reservation and backing it
// touched undetermined, and every backing still mapped in that reservation
// (its place there can never be unmapped): every later call on them is
// refused (kUndetermined), never retried, since a retried release or free
// could hit a handle or range the driver has since handed to someone else;
// only an undetermined backing's places in other reservations (aliases,
// D-146) still change and unmap. Their owner quarantines them (D-048), and
// anything a refusal names.
//
// Addresses are the device's virtual addresses. On validated Spark
// configurations host-kind backing is GPU-accessible host memory, and with
// read or write access the same address is a CPU pointer too: direct file
// I/O lands there (D-034), and the GPU copies it into device backing (D-081).

#ifndef LLMP_PROVIDERS_DEVICE_MEMORY_H_
#define LLMP_PROVIDERS_DEVICE_MEMORY_H_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "base/bytes.h"
#include "base/ids.h"

namespace llmp::providers {

using base::Bytes;

enum class BackingKind : std::uint8_t {
  kDevice,  // device-local memory
  kHost,    // GPU-accessible host memory on a NUMA node (D-034)
};

struct AllocationClass {
  BackingKind kind = BackingKind::kDevice;
  std::uint32_t location = 0;  // the device ordinal, or the host NUMA node
  Bytes granularity;           // backing and offsets are multiples of it
};

enum class Access : std::uint8_t { kNone, kRead, kReadWrite };

enum class ProviderError : std::uint8_t {
  kInvalid,      // misuse: bad size or offset, overlap, still mapped, stale identity
  kOutOfMemory,  // the class has no room for the backing
  kUnsupported,  // the provider cannot do this here
  kFailed,       // known failure; a primitive changes nothing, a composite may be partial
  kUnknown,      // the outcome is unknown: a fault (D-048), not a retry
  // Refused, changing nothing: an earlier unknown outcome left the
  // reservation or backing undetermined. Not a misuse and not proof of
  // anything: the owner quarantines what it names, never retries.
  kUndetermined,
};

struct Failure {
  ProviderError error = ProviderError::kFailed;
  std::string detail;
};

std::string ToString(ProviderError error);

struct ReservationTag {
  static constexpr const char* kName = "reservation";
};
struct BackingTag {
  static constexpr const char* kName = "backing";
};
using ReservationId = base::Id<ReservationTag>;
using BackingId = base::Id<BackingTag>;

struct AddressRange {
  std::uint64_t base = 0;
  Bytes size;
};

class DeviceMemory {
 public:
  DeviceMemory() = default;
  DeviceMemory(const DeviceMemory&) = delete;
  DeviceMemory& operator=(const DeviceMemory&) = delete;
  DeviceMemory(DeviceMemory&&) = delete;
  DeviceMemory& operator=(DeviceMemory&&) = delete;
  virtual ~DeviceMemory() = default;

  virtual std::span<const AllocationClass> Classes() const = 0;
  // The granularity of reservations and offsets: a multiple of every
  // class's granularity.
  virtual Bytes Granularity() const = 0;
  // Immutable guarantee for the base of every successful reservation,
  // independent of backing/offset granularity. Zero means unspecified.
  // A nonzero value is a power of two; consumers recheck actual addresses.
  virtual Bytes ReservationAlignment() const { return {}; }

  virtual std::expected<ReservationId, Failure> Reserve(Bytes size) = 0;
  virtual std::expected<AddressRange, Failure> RangeOf(ReservationId reservation) const = 0;
  virtual std::expected<void, Failure> Free(ReservationId reservation) = 0;

  virtual std::expected<BackingId, Failure> Create(std::size_t allocation_class, Bytes size) = 0;
  virtual std::expected<void, Failure> Release(BackingId backing) = 0;

  virtual std::expected<void, Failure> Map(ReservationId reservation, Bytes offset,
                                           BackingId backing) = 0;
  // Maps a backing that is already mapped at another place here as well:
  // an alias of the same bytes, with its own access, unmapped on its own.
  // Refused (kInvalid) for a backing mapped nowhere, which Map maps, so a
  // second Map of one backing stays a caught mistake, never an alias.
  virtual std::expected<void, Failure> MapAlias(ReservationId reservation, Bytes offset,
                                                BackingId backing) = 0;
  // May change earlier runs before a later run fails in a mixed-kind
  // range. After a known failure, retry the whole range before using it;
  // an unknown outcome quarantines the reservation and affected backing.
  virtual std::expected<void, Failure> SetAccess(ReservationId reservation, Bytes offset,
                                                 Bytes size, Access access) = 0;
  virtual std::expected<void, Failure> Unmap(ReservationId reservation, Bytes offset,
                                             Bytes size) = 0;
  // The backing mapped at exactly `offset` of the reservation, if any: how
  // an owner that tracks places, not handles, finds what to release after
  // unmapping it.
  virtual std::optional<BackingId> MappedAt(ReservationId reservation, Bytes offset) const = 0;
  // How many places map the backing: zero for one mapped nowhere, and for
  // a stale or unknown identity.
  virtual std::size_t Mappings(BackingId backing) const = 0;
  // The backing's size, or nothing for a stale or unknown identity.
  virtual std::optional<Bytes> SizeOf(BackingId backing) const = 0;
  // Maps `backings` end to end from `offset` of `reservation`, each an
  // alias of a backing mapped elsewhere (MapAlias), and grants `access`
  // over the whole run in one call: one tensor's shared extents in a fork
  // (D-146). All or nothing on a known failure or refusal: the places it
  // mapped are unmapped again and the failure returned as it is, the
  // provider as it was. An unknown map or access outcome is returned as it
  // is (kUnknown), nothing more undone. If the rollback's own unmap fails,
  // known or unknown, what this call mapped may remain: the reservation and
  // every backing mapped in it are left undetermined and kUndetermined is
  // returned. After either, Undetermined(reservation) holds and the owner
  // quarantines it; the backings' places elsewhere still unmap, and the
  // backings stay charged.
  virtual std::expected<void, Failure> MapAliases(ReservationId reservation, Bytes offset,
                                                  std::span<const BackingId> backings,
                                                  Access access) = 0;
};

// The shared rules over an implementation's primitive operations.
class VmmProvider : public DeviceMemory {
 public:
  Bytes Granularity() const override { return granularity_; }

  std::expected<ReservationId, Failure> Reserve(Bytes size) override;
  std::expected<AddressRange, Failure> RangeOf(ReservationId reservation) const override;
  std::expected<void, Failure> Free(ReservationId reservation) override;
  std::expected<BackingId, Failure> Create(std::size_t allocation_class, Bytes size) override;
  std::expected<void, Failure> Release(BackingId backing) override;
  std::expected<void, Failure> Map(ReservationId reservation, Bytes offset,
                                   BackingId backing) override;
  std::expected<void, Failure> MapAlias(ReservationId reservation, Bytes offset,
                                        BackingId backing) override;
  std::expected<void, Failure> SetAccess(ReservationId reservation, Bytes offset, Bytes size,
                                         Access access) override;
  std::expected<void, Failure> Unmap(ReservationId reservation, Bytes offset, Bytes size) override;
  std::optional<BackingId> MappedAt(ReservationId reservation, Bytes offset) const override;
  std::size_t Mappings(BackingId backing) const override;
  std::optional<Bytes> SizeOf(BackingId backing) const override;
  std::expected<void, Failure> MapAliases(ReservationId reservation, Bytes offset,
                                          std::span<const BackingId> backings,
                                          Access access) override;

  // Whether an unknown outcome left it undetermined.
  bool Undetermined(ReservationId reservation) const;
  bool Undetermined(BackingId backing) const;
  // Backing an unknown outcome left undetermined, including backing a
  // Create with an unknown outcome may have made: the owner keeps it
  // charged as quarantined (invariant 8).
  Bytes UndeterminedBytes() const;

  // What is live, for tests and leak checks at shutdown. backings() is an
  // atomic count any thread may read while the owning lane changes it.
  std::size_t reservations() const { return reservations_.size(); }
  std::size_t backings() const { return live_backings_.load(std::memory_order_relaxed); }
  std::uint64_t created_backings() const {
    return created_backings_.load(std::memory_order_relaxed);
  }
  std::uint64_t released_backings() const {
    return released_backings_.load(std::memory_order_relaxed);
  }

  void SetPoisonOnRemap(bool enabled) {
    poison_on_remap_.store(enabled, std::memory_order_relaxed);
  }
  bool poison_on_remap() const { return poison_on_remap_.load(std::memory_order_relaxed); }
  std::uint64_t poisoned_remaps() const { return poisoned_remaps_.load(std::memory_order_relaxed); }
  std::expected<void, Failure> Poison(ReservationId reservation, Bytes offset, Bytes size);

 protected:
  // The implementation's handle for a backing: an opaque number.
  using Handle = std::uint64_t;

  // `granularity` must be a non-zero multiple of every class's granularity.
  explicit VmmProvider(Bytes granularity) : granularity_(granularity) {}

  // The primitives, called only once the rules above pass.
  virtual std::expected<std::uint64_t, Failure> DoReserve(Bytes size) = 0;
  virtual std::expected<void, Failure> DoFree(std::uint64_t base, Bytes size) = 0;
  virtual std::expected<Handle, Failure> DoCreate(const AllocationClass& allocation_class,
                                                  Bytes size) = 0;
  virtual std::expected<void, Failure> DoRelease(Handle handle, Bytes size) = 0;
  virtual std::expected<void, Failure> DoMap(std::uint64_t address, Bytes size, Handle handle) = 0;
  // Applies to every mapping inside the range, all of one kind: with
  // `host`, host backing, which the CPU is given the same access to.
  virtual std::expected<void, Failure> DoSetAccess(std::uint64_t address, Bytes size, Access access,
                                                   bool host) = 0;
  virtual std::expected<void, Failure> DoUnmap(std::uint64_t address, Bytes size) = 0;
  virtual std::expected<void, Failure> DoPoison(std::uint64_t /*address*/, Bytes /*size*/,
                                                bool /*host*/) {
    return {};
  }

 private:
  struct Mapping {
    BackingId backing;
    Bytes size;
  };
  struct Reservation {
    std::uint64_t base = 0;
    Bytes size;
    std::map<std::uint64_t, Mapping> mappings;  // by offset
    bool undetermined = false;
  };
  struct Backing {
    std::size_t allocation_class = 0;
    Bytes size;
    Handle handle = 0;
    std::uint32_t mappings = 0;  // places mapping it: more than one are aliases
    bool undetermined = false;
  };

  // Held by each call that changes the provider: a second at once is fatal
  // (one thread at a time, the header's contract).
  class Exclusive {
   public:
    explicit Exclusive(std::atomic<bool>& changing);
    ~Exclusive() { changing_.store(false, std::memory_order_release); }
    Exclusive(const Exclusive&) = delete;
    Exclusive& operator=(const Exclusive&) = delete;
    Exclusive(Exclusive&&) = delete;
    Exclusive& operator=(Exclusive&&) = delete;

   private:
    std::atomic<bool>& changing_;
  };

  // The mappings exactly covering [offset, offset + size), or nothing if
  // the range splits a mapping, leaves a hole, or runs outside.
  static std::expected<std::vector<std::uint64_t>, Failure> Covered(const Reservation& reservation,
                                                                    Bytes offset, Bytes size);
  // Map and MapAlias: `alias` says which of them the backing's state allows.
  std::expected<void, Failure> MapPlace(ReservationId reservation, Bytes offset, BackingId backing,
                                        bool alias);
  // Poisons the covered mappings in runs of one kind, skipping aliased
  // and undetermined backing: poison never reaches bytes another place
  // shows, or may show after an unknown map.
  std::expected<void, Failure> PoisonCovered(Reservation& place,
                                             std::span<const std::uint64_t> covered);
  // After an unknown outcome: the reservation and every backing mapped in
  // it, since none of those places can be unmapped again. An alias's
  // backing (D-146) is then refused release as undetermined, not as still
  // mapped, though its other places unmap.
  void Quarantine(Reservation& place);
  bool HostKind(const Mapping& mapping) const;
  bool Aligned(Bytes value) const { return value.value() % granularity_.value() == 0; }

  Bytes granularity_;
  std::atomic<bool> changing_{false};
  std::atomic<bool> poison_on_remap_{false};
  std::atomic<std::uint64_t> poisoned_remaps_{0};
  std::atomic<std::uint64_t> created_backings_{0};
  std::atomic<std::uint64_t> released_backings_{0};
  std::atomic<std::size_t> live_backings_{0};
  base::SlotTable<ReservationTag, Reservation> reservations_;
  base::SlotTable<BackingTag, Backing> backings_;
};

}  // namespace llmp::providers

#endif  // LLMP_PROVIDERS_DEVICE_MEMORY_H_
