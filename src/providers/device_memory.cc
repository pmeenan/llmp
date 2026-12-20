// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "providers/device_memory.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "base/check.h"

namespace llmp::providers {
namespace {

std::unexpected<Failure> Invalid(std::string detail) {
  return std::unexpected(Failure{.error = ProviderError::kInvalid, .detail = std::move(detail)});
}

std::unexpected<Failure> RefuseUndetermined() {
  return std::unexpected(
      Failure{.error = ProviderError::kUndetermined,
              .detail = "undetermined after an unknown outcome: the owner must quarantine it"});
}

bool Unknown(const Failure& failure) { return failure.error == ProviderError::kUnknown; }

}  // namespace

std::string ToString(ProviderError error) {
  switch (error) {
    case ProviderError::kInvalid:
      return "invalid request";
    case ProviderError::kOutOfMemory:
      return "out of memory";
    case ProviderError::kUnsupported:
      return "unsupported";
    case ProviderError::kFailed:
      return "failed";
    case ProviderError::kUnknown:
      return "outcome unknown";
    case ProviderError::kUndetermined:
      return "undetermined after an unknown outcome";
  }
  return "unknown provider error";
}

VmmProvider::Exclusive::Exclusive(std::atomic<bool>& changing) : changing_(changing) {
  base::Check(!changing_.exchange(true, std::memory_order_acquire),
              "two threads changed a VMM provider at once: one thread calls it at a time");
}

std::expected<ReservationId, Failure> VmmProvider::Reserve(Bytes size) {
  const Exclusive exclusive(changing_);
  if (size == Bytes() || !Aligned(size)) {
    return Invalid(std::format("a reservation of {} bytes is not a multiple of {}", size.value(),
                               granularity_.value()));
  }
  auto base = DoReserve(size);
  if (!base) {
    if (Unknown(base.error())) {
      // The range may exist: keep it charged, with no address to use.
      (void)reservations_.Insert(
          Reservation{.base = 0, .size = size, .mappings = {}, .undetermined = true});
    }
    return std::unexpected(base.error());
  }
  const ReservationId id = reservations_.Insert(
      Reservation{.base = *base, .size = size, .mappings = {}, .undetermined = false});
  if (!id.valid()) {
    const auto undone = DoFree(*base, size);
    return std::unexpected(
        Failure{.error = undone ? ProviderError::kFailed : undone.error().error,
                .detail = undone ? "the reservation table is full"
                                 : "the reservation table is full, and freeing the range failed: " +
                                       undone.error().detail});
  }
  return id;
}

bool VmmProvider::Undetermined(ReservationId reservation) const {
  const Reservation* found = reservations_.Find(reservation);
  return found != nullptr && found->undetermined;
}

Bytes VmmProvider::UndeterminedBytes() const {
  std::uint64_t total = 0;
  backings_.ForEach([&](BackingId, const Backing& backing) {
    if (backing.undetermined) {
      total += backing.size.value();
    }
  });
  return Bytes(total);
}

bool VmmProvider::Undetermined(BackingId backing) const {
  const Backing* found = backings_.Find(backing);
  return found != nullptr && found->undetermined;
}

std::expected<AddressRange, Failure> VmmProvider::RangeOf(ReservationId reservation) const {
  const Reservation* found = reservations_.Find(reservation);
  if (found == nullptr) {
    return Invalid("stale or unknown reservation");
  }
  if (found->undetermined) {
    return RefuseUndetermined();
  }
  return AddressRange{.base = found->base, .size = found->size};
}

std::optional<BackingId> VmmProvider::MappedAt(ReservationId reservation, Bytes offset) const {
  const Reservation* found = reservations_.Find(reservation);
  if (found == nullptr) {
    return std::nullopt;
  }
  const auto mapping = found->mappings.find(offset.value());
  return mapping != found->mappings.end() ? std::optional(mapping->second.backing) : std::nullopt;
}

std::expected<void, Failure> VmmProvider::Free(ReservationId reservation) {
  const Exclusive exclusive(changing_);
  Reservation* found = reservations_.Find(reservation);
  if (found == nullptr) {
    return Invalid("stale or unknown reservation");
  }
  if (found->undetermined) {
    return RefuseUndetermined();
  }
  if (!found->mappings.empty()) {
    return Invalid("the reservation still has mappings");
  }
  if (auto freed = DoFree(found->base, found->size); !freed) {
    reservations_.Find(reservation)->undetermined = Unknown(freed.error());
    return freed;
  }
  (void)reservations_.Erase(reservation);
  return {};
}

std::expected<BackingId, Failure> VmmProvider::Create(std::size_t allocation_class, Bytes size) {
  const Exclusive exclusive(changing_);
  const std::span<const AllocationClass> classes = Classes();
  if (allocation_class >= classes.size()) {
    return Invalid("no such allocation class");
  }
  const AllocationClass& chosen = classes[allocation_class];
  if (size == Bytes() || size.value() % chosen.granularity.value() != 0 || !Aligned(size)) {
    return Invalid(
        std::format("backing of {} bytes is not a multiple of the granularity", size.value()));
  }
  auto handle = DoCreate(chosen, size);
  if (!handle) {
    if (Unknown(handle.error())) {
      // The backing may exist: keep it charged, with no handle to use.
      if (backings_
              .Insert(Backing{.allocation_class = allocation_class,
                              .size = size,
                              .handle = 0,
                              .mappings = 0,
                              .undetermined = true})
              .valid()) {
        live_backings_.fetch_add(1, std::memory_order_relaxed);
      }
    }
    return std::unexpected(handle.error());
  }
  const BackingId id = backings_.Insert(Backing{.allocation_class = allocation_class,
                                                .size = size,
                                                .handle = *handle,
                                                .mappings = 0,
                                                .undetermined = false});
  if (!id.valid()) {
    const auto undone = DoRelease(*handle, size);
    return std::unexpected(
        Failure{.error = undone ? ProviderError::kFailed : undone.error().error,
                .detail = undone ? "the backing table is full"
                                 : "the backing table is full, and releasing the backing failed: " +
                                       undone.error().detail});
  }
  created_backings_.fetch_add(1, std::memory_order_relaxed);
  live_backings_.fetch_add(1, std::memory_order_relaxed);
  return id;
}

std::expected<void, Failure> VmmProvider::Release(BackingId backing) {
  const Exclusive exclusive(changing_);
  Backing* found = backings_.Find(backing);
  if (found == nullptr) {
    return Invalid("stale or unknown backing");
  }
  if (found->undetermined) {
    return RefuseUndetermined();
  }
  if (found->mappings != 0) {
    return Invalid(std::format("the backing is still mapped at {} place(s)", found->mappings));
  }
  if (auto released = DoRelease(found->handle, found->size); !released) {
    // Retrying an unknown release could free a handle the driver has
    // since given to someone else.
    found->undetermined = Unknown(released.error());
    return released;
  }
  (void)backings_.Erase(backing);
  released_backings_.fetch_add(1, std::memory_order_relaxed);
  live_backings_.fetch_sub(1, std::memory_order_relaxed);
  return {};
}

std::expected<void, Failure> VmmProvider::Map(ReservationId reservation, Bytes offset,
                                              BackingId backing) {
  return MapPlace(reservation, offset, backing, /*alias=*/false);
}

std::expected<void, Failure> VmmProvider::MapAlias(ReservationId reservation, Bytes offset,
                                                   BackingId backing) {
  return MapPlace(reservation, offset, backing, /*alias=*/true);
}

std::size_t VmmProvider::Mappings(BackingId backing) const {
  const Backing* found = backings_.Find(backing);
  return found != nullptr ? found->mappings : 0;
}

std::optional<Bytes> VmmProvider::SizeOf(BackingId backing) const {
  const Backing* found = backings_.Find(backing);
  return found != nullptr ? std::optional(found->size) : std::nullopt;
}

std::expected<void, Failure> VmmProvider::MapPlace(ReservationId reservation, Bytes offset,
                                                   BackingId backing, bool alias) {
  const Exclusive exclusive(changing_);
  Reservation* place = reservations_.Find(reservation);
  Backing* found = backings_.Find(backing);
  if (place == nullptr || found == nullptr) {
    return Invalid("stale or unknown reservation or backing");
  }
  if (place->undetermined || found->undetermined) {
    return RefuseUndetermined();
  }
  if (!alias && found->mappings != 0) {
    return Invalid("the backing is already mapped: MapAlias maps it at a further place");
  }
  if (alias && found->mappings == 0) {
    return Invalid("the backing is mapped nowhere: Map maps it, MapAlias only adds places");
  }
  if (found->mappings == std::numeric_limits<std::uint32_t>::max()) {
    return Invalid("the backing has as many places as it can count");
  }
  const std::optional<Bytes> end = offset.Plus(found->size);
  if (!Aligned(offset) || !end || *end > place->size) {
    return Invalid("the mapping does not fit the reservation at that offset");
  }
  // Into a hole: no mapping may overlap [offset, end).
  auto after = place->mappings.lower_bound(offset.value());
  if (after != place->mappings.end() && after->first < end->value()) {
    return Invalid("the mapping overlaps another");
  }
  if (after != place->mappings.begin()) {
    const auto before = std::prev(after);
    if (before->first + before->second.size.value() > offset.value()) {
      return Invalid("the mapping overlaps another");
    }
  }
  if (auto mapped = DoMap(place->base + offset.value(), found->size, found->handle); !mapped) {
    if (Unknown(mapped.error())) {
      Quarantine(*place);  // the hole may hold the mapping now
      found->undetermined = true;
    }
    return mapped;
  }
  place->mappings.emplace(offset.value(), Mapping{.backing = backing, .size = found->size});
  ++found->mappings;
  return {};
}

std::expected<std::vector<std::uint64_t>, Failure> VmmProvider::Covered(
    const Reservation& reservation, Bytes offset, Bytes size) {
  const std::optional<Bytes> end = offset.Plus(size);
  if (size == Bytes() || !end || *end > reservation.size) {
    return Invalid("the range runs outside the reservation");
  }
  std::vector<std::uint64_t> covered;
  std::uint64_t at = offset.value();
  auto mapping = reservation.mappings.find(at);
  while (at < end->value()) {
    if (mapping == reservation.mappings.end() || mapping->first != at) {
      return Invalid("the range does not cover whole mappings");
    }
    covered.push_back(at);
    at += mapping->second.size.value();
    ++mapping;
  }
  if (at != end->value()) {
    return Invalid("the range splits a mapping");
  }
  return covered;
}

std::expected<void, Failure> VmmProvider::SetAccess(ReservationId reservation, Bytes offset,
                                                    Bytes size, Access access) {
  const Exclusive exclusive(changing_);
  Reservation* place = reservations_.Find(reservation);
  if (place == nullptr) {
    return Invalid("stale or unknown reservation");
  }
  if (place->undetermined) {
    return RefuseUndetermined();
  }
  auto covered = Covered(*place, offset, size);
  if (!covered) {
    return std::unexpected(covered.error());
  }
  // One call per run of mappings of the same kind: the CPU's access applies
  // to host backing only, and a driver refuses it over device backing.
  // A failure part-way leaves earlier runs changed; access is idempotent,
  // so the caller retries the whole range.
  std::uint64_t run_start = offset.value();
  std::uint64_t run_end = run_start;
  bool run_host = false;
  const auto set_run = [&]() -> std::expected<void, Failure> {
    auto set = DoSetAccess(place->base + run_start, Bytes(run_end - run_start), access, run_host);
    if (!set && Unknown(set.error())) {
      Quarantine(*place);
    }
    return set;
  };
  for (const std::uint64_t at : *covered) {
    const Mapping& mapping = place->mappings.at(at);
    const bool host = HostKind(mapping);
    if (run_end > run_start && host != run_host) {
      if (auto set = set_run(); !set) {
        return set;
      }
      run_start = run_end;
    }
    run_host = host;
    run_end = at + mapping.size.value();
  }
  if (auto set = set_run(); !set) {
    return set;
  }
  if (poison_on_remap() && access == Access::kReadWrite) {
    return PoisonCovered(*place, *covered);
  }
  return {};
}

std::expected<void, Failure> VmmProvider::Poison(ReservationId reservation, Bytes offset,
                                                 Bytes size) {
  const Exclusive exclusive(changing_);
  Reservation* place = reservations_.Find(reservation);
  if (place == nullptr) {
    return Invalid("stale or unknown reservation");
  }
  if (place->undetermined) {
    return RefuseUndetermined();
  }
  auto covered = Covered(*place, offset, size);
  if (!covered) {
    return std::unexpected(covered.error());
  }
  return PoisonCovered(*place, *covered);
}

std::expected<void, Failure> VmmProvider::PoisonCovered(Reservation& place,
                                                        std::span<const std::uint64_t> covered) {
  std::uint64_t run_start = 0;
  std::uint64_t run_end = 0;
  bool run_host = false;
  const auto poison_run = [&]() -> std::expected<void, Failure> {
    if (run_end == run_start) {
      return {};
    }
    if (auto poisoned = DoPoison(place.base + run_start, Bytes(run_end - run_start), run_host);
        !poisoned) {
      if (Unknown(poisoned.error())) {
        Quarantine(place);
      }
      return poisoned;
    }
    poisoned_remaps_.fetch_add(1, std::memory_order_relaxed);
    return {};
  };
  for (const std::uint64_t at : covered) {
    const Mapping& mapping = place.mappings.at(at);
    const bool host = HostKind(mapping);
    const Backing* backing = backings_.Find(mapping.backing);
    // Aliased, or perhaps aliased after an unknown map: never poisoned.
    const bool aliased = backing->mappings > 1 || backing->undetermined;
    // A run ends at a change of kind, a gap left by a skipped backing, or
    // a skipped backing itself.
    if (aliased || at != run_end || host != run_host) {
      if (auto poisoned = poison_run(); !poisoned) {
        return poisoned;
      }
      run_start = run_end = aliased ? at + mapping.size.value() : at;
    }
    if (!aliased) {
      run_host = host;
      run_end = at + mapping.size.value();
    }
  }
  return poison_run();
}

void VmmProvider::Quarantine(Reservation& place) {
  place.undetermined = true;
  for (const auto& [at, mapping] : place.mappings) {
    backings_.Find(mapping.backing)->undetermined = true;
  }
}

bool VmmProvider::HostKind(const Mapping& mapping) const {
  const Backing* backing = backings_.Find(mapping.backing);
  base::Check(backing != nullptr, "a mapping of a released backing");
  return Classes()[backing->allocation_class].kind == BackingKind::kHost;
}

std::expected<void, Failure> VmmProvider::Unmap(ReservationId reservation, Bytes offset,
                                                Bytes size) {
  const Exclusive exclusive(changing_);
  Reservation* place = reservations_.Find(reservation);
  if (place == nullptr) {
    return Invalid("stale or unknown reservation");
  }
  if (place->undetermined) {
    return RefuseUndetermined();
  }
  auto covered = Covered(*place, offset, size);
  if (!covered) {
    return std::unexpected(covered.error());
  }
  if (auto unmapped = DoUnmap(place->base + offset.value(), size); !unmapped) {
    if (Unknown(unmapped.error())) {
      Quarantine(*place);
    }
    return unmapped;
  }
  for (const std::uint64_t at : *covered) {
    Backing* backing = backings_.Find(place->mappings.at(at).backing);
    base::Check(backing != nullptr, "a mapping of a released backing");
    --backing->mappings;
    place->mappings.erase(at);
  }
  return {};
}

std::expected<void, Failure> VmmProvider::MapAliases(ReservationId reservation, Bytes offset,
                                                     std::span<const BackingId> backings,
                                                     Access access) {
  if (backings.empty()) {
    return Invalid("an alias run needs one or more backings");
  }
  // Each place from the backing's own size, so the run undoes exactly.
  std::vector<Bytes> places;
  places.reserve(backings.size());
  Bytes end = offset;
  for (const BackingId backing : backings) {
    const std::optional<Bytes> size = SizeOf(backing);
    if (!size) {
      return Invalid("stale or unknown backing");
    }
    places.push_back(end);
    const std::optional<Bytes> next = end.Plus(*size);
    if (!next) {
      return Invalid("the alias run runs past the end of the address space");
    }
    end = *next;
  }
  std::size_t mapped = 0;
  std::expected<void, Failure> outcome;
  for (; mapped < backings.size(); ++mapped) {
    outcome = MapAlias(reservation, places[mapped], backings[mapped]);
    if (!outcome) {
      break;
    }
  }
  if (outcome) {
    outcome = SetAccess(reservation, offset, *end.Minus(offset), access);
    if (outcome) {
      return {};
    }
  }
  if (Unknown(outcome.error()) || mapped == 0) {
    return outcome;  // nothing that may be undone, or nothing to undo
  }
  const Bytes undo = *(mapped == backings.size() ? end : places[mapped]).Minus(offset);
  auto unmapped = Unmap(reservation, offset, undo);
  if (!unmapped) {
    // Some of this call's places may remain: never a clean kFailed. An
    // unknown unmap has quarantined already; a known one is made so here.
    const Exclusive exclusive(changing_);
    Reservation* place = reservations_.Find(reservation);
    base::Check(place != nullptr, "an alias run's reservation went away");
    Quarantine(*place);
    return std::unexpected(
        Failure{.error = ProviderError::kUndetermined,
                .detail = std::format("{}; undoing it failed ({}), the reservation is undetermined",
                                      outcome.error().detail, unmapped.error().detail)});
  }
  return outcome;
}

}  // namespace llmp::providers
