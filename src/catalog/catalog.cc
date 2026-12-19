// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "catalog/catalog.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <expected>
#include <format>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "base/check.h"

namespace llmp::catalog {

Catalog::Catalog() {
  static std::atomic<std::uint64_t> incarnations{0};
  incarnation_ = incarnations.fetch_add(1, std::memory_order_relaxed) + 1;
}
namespace {

Bytes Add(Bytes a, Bytes b) {
  const std::optional<Bytes> sum = a.Plus(b);
  base::Check(sum.has_value(), "occupancy overflow");
  return sum.value_or(Bytes());
}

Bytes Subtract(Bytes a, Bytes b) {
  const std::optional<Bytes> difference = a.Minus(b);
  base::Check(difference.has_value(), "occupancy underflow");
  return difference.value_or(Bytes());
}

// 64-bit generations: at one change per nanosecond they last centuries.
void Advance(std::uint64_t& generation) {
  base::Check(generation < UINT64_MAX, "generation exhausted");
  ++generation;
}

}  // namespace

Bytes Occupancy::Total() const {
  Bytes total;
  for (const Bytes part : {held, retained, idle, pinned, loading, evicting, quarantined}) {
    total = Add(total, part);
  }
  return total;
}

std::string ToString(CatalogError error) {
  switch (error) {
    case CatalogError::kUnknownDomain:
      return "unknown memory domain";
    case CatalogError::kUnknownId:
      return "stale or unknown identity";
    case CatalogError::kWrongState:
      return "the extent is not in the state this transition needs";
    case CatalogError::kStaleTicket:
      return "the ticket names an earlier or different operation";
    case CatalogError::kStaleContent:
      return "the closure recorded contents that have since changed";
    case CatalogError::kHeld:
      return "the extent is leased, registered, claimed or aliased";
    case CatalogError::kNotEvictable:
      return "the extent is not evictable";
    case CatalogError::kNotResident:
      return "an extent of the closure is not resident";
    case CatalogError::kBadRange:
      return "a range lies outside its extent or spans domains, or a descriptor is invalid";
    case CatalogError::kOverBudget:
      return "the domain's occupancy would exceed its budget";
    case CatalogError::kExhausted:
      return "an identity table is exhausted";
  }
  return "unknown catalog error";
}

void Catalog::NewContents(ExtentView& view) {
  Advance(view.content_generation);
  view.lineage = 0;
}

bool Catalog::Evictable(const ExtentView& extent) {
  if (extent.state != ExtentState::kResident || extent.leases != 0 || extent.registrations != 0 ||
      extent.claims != 0 || extent.places != 0 ||
      extent.descriptor.memory_class == MemoryClass::kUnknown) {
    return false;
  }
  switch (extent.descriptor.recovery) {
    case Recovery::kFromArtifact:
    case Recovery::kDiscardable:
      return true;
    case Recovery::kPreserve:
      return extent.discarded;  // only once deliberately invalidated
    case Recovery::kPinned:
      return false;
  }
  return false;
}

Ticket Catalog::Begin(ExtentId id, ExtentRecord& record, Operation operation) {
  base::Check(record.operations < UINT64_MAX, "operation counter exhausted");
  ++record.operations;
  record.operation = operation;
  return Ticket{.extent = id, .operation = operation, .serial = record.operations};
}

std::expected<Catalog::ExtentRecord*, CatalogError> Catalog::Current(const Ticket& ticket,
                                                                     Operation operation,
                                                                     ExtentState state) {
  ExtentRecord* record = Extent(ticket.extent);
  if (record == nullptr) {
    return std::unexpected(CatalogError::kUnknownId);
  }
  if (ticket.operation != operation || ticket.operation != record->operation ||
      ticket.serial != record->operations) {
    return std::unexpected(CatalogError::kStaleTicket);
  }
  if (record->view.state != state) {
    return std::unexpected(CatalogError::kWrongState);
  }
  return record;
}

Catalog::Charge Catalog::ChargeOf(const ExtentView& view) {
  const auto bucket = [&view] {
    switch (view.state) {
      case ExtentState::kNonresident:
        return Bucket::kNone;
      case ExtentState::kLoading:
        return Bucket::kLoading;
      case ExtentState::kEvicting:
        return Bucket::kEvicting;
      case ExtentState::kQuarantined:
        return Bucket::kQuarantined;
      case ExtentState::kResident:
        if (view.descriptor.recovery == Recovery::kPinned) {
          return Bucket::kPinned;
        }
        if (view.leases > 0 || view.registrations > 0) {
          return Bucket::kHeld;
        }
        if (view.claims > 0) {
          return Bucket::kRetained;
        }
        // An alias place left after its last holder: not reclaimable until
        // the VMM lane unmaps it.
        return view.places > 0 ? Bucket::kHeld : Bucket::kIdle;
    }
    return Bucket::kNone;
  };
  return {.bucket = bucket(), .memory_class = AccountedClass(view)};
}

void Catalog::Recount(ExtentRecord& record, Charge before) {
  const Charge after = ChargeOf(record.view);
  if (before == after) {
    return;
  }
  Domain* domain = domains_.Find(record.view.descriptor.domain);
  base::Check(domain != nullptr, "extent in an unknown domain");
  Occupancy& occupancy = domain->occupancy;
  const Bytes size = record.view.descriptor.size;
  const auto bucket = [&occupancy](Bucket which) -> Bytes* {
    switch (which) {
      case Bucket::kNone:
        return nullptr;
      case Bucket::kHeld:
        return &occupancy.held;
      case Bucket::kRetained:
        return &occupancy.retained;
      case Bucket::kIdle:
        return &occupancy.idle;
      case Bucket::kPinned:
        return &occupancy.pinned;
      case Bucket::kLoading:
        return &occupancy.loading;
      case Bucket::kEvicting:
        return &occupancy.evicting;
      case Bucket::kQuarantined:
        return &occupancy.quarantined;
    }
    return nullptr;
  };
  const auto by_class = [&occupancy](MemoryClass memory_class) -> Bytes& {
    return occupancy.by_class.at(static_cast<std::size_t>(memory_class));
  };
  if (Bytes* from = bucket(before.bucket)) {
    *from = Subtract(*from, size);
    by_class(before.memory_class) = Subtract(by_class(before.memory_class), size);
  }
  if (Bytes* to = bucket(after.bucket)) {
    *to = Add(*to, size);
    by_class(after.memory_class) = Add(by_class(after.memory_class), size);
  }
}

DomainId Catalog::AddDomain(std::string name) {
  return domains_.Insert(Domain{.name = std::move(name), .occupancy = {}, .registered = {}});
}

Occupancy Catalog::OccupancyOf(DomainId domain) const {
  const Domain* found = domains_.Find(domain);
  return found != nullptr ? found->occupancy : Occupancy{};
}

std::expected<ExtentId, CatalogError> Catalog::AddExtent(const ExtentDescriptor& descriptor,
                                                         bool resident) {
  if (domains_.Find(descriptor.domain) == nullptr) {
    return std::unexpected(CatalogError::kUnknownDomain);
  }
  if (descriptor.size == Bytes() ||
      static_cast<std::size_t>(descriptor.memory_class) >= kMemoryClassCount ||
      descriptor.recovery > Recovery::kPinned ||
      (descriptor.memory_class == MemoryClass::kUnknown &&
       descriptor.recovery != Recovery::kPinned)) {
    return std::unexpected(CatalogError::kBadRange);  // unknown allocations are pinned (D-006)
  }
  const std::optional<Bytes> registered =
      domains_.Find(descriptor.domain)->registered.Plus(descriptor.size);
  if (!registered) {
    return std::unexpected(CatalogError::kBadRange);
  }
  ExtentRecord record;
  record.view.descriptor = descriptor;
  const ExtentId id = extents_.Insert(record);
  if (!id.valid()) {
    return std::unexpected(CatalogError::kExhausted);
  }
  domains_.Find(descriptor.domain)->registered = *registered;
  if (resident) {
    ExtentRecord& added = *Extent(id);
    const Charge before = ChargeOf(added.view);
    added.view.state = ExtentState::kResident;
    Recount(added, before);
  }
  return id;
}

std::expected<void, CatalogError> Catalog::GrowRuntimeCharge(ExtentId extent, Bytes bytes) {
  if (auto ready = CanRetirePinned(extent); !ready) return ready;
  auto& view = Extent(extent)->view;
  if (view.descriptor.memory_class != MemoryClass::kRuntime || bytes < view.descriptor.size)
    return std::unexpected(CatalogError::kWrongState);
  if (bytes == view.descriptor.size) return {};
  const auto delta = bytes.Minus(view.descriptor.size);
  if (!delta) return std::unexpected(CatalogError::kBadRange);
  auto& domain = *domains_.Find(view.descriptor.domain);
  const auto registered = domain.registered.Plus(*delta);
  if (!registered) return std::unexpected(CatalogError::kBadRange);
  domain.registered = *registered;
  domain.occupancy.pinned = Add(domain.occupancy.pinned, *delta);
  auto& runtime = domain.occupancy.by_class.at(static_cast<std::size_t>(MemoryClass::kRuntime));
  runtime = Add(runtime, *delta);
  view.descriptor.size = bytes;
  NewContents(view);  // stale closures must remeasure this charge
  return {};
}

std::expected<void, CatalogError> Catalog::ShrinkRuntimeCharge(ExtentId extent, Bytes bytes) {
  if (auto ready = CanRetirePinned(extent); !ready) return ready;
  auto& view = Extent(extent)->view;
  if (view.descriptor.memory_class != MemoryClass::kRuntime || bytes == Bytes() ||
      bytes > view.descriptor.size)
    return std::unexpected(CatalogError::kWrongState);
  if (bytes == view.descriptor.size) return {};
  const auto delta = view.descriptor.size.Minus(bytes);
  if (!delta) return std::unexpected(CatalogError::kBadRange);
  auto& domain = *domains_.Find(view.descriptor.domain);
  domain.registered = Subtract(domain.registered, *delta);
  domain.occupancy.pinned = Subtract(domain.occupancy.pinned, *delta);
  auto& runtime = domain.occupancy.by_class.at(static_cast<std::size_t>(MemoryClass::kRuntime));
  runtime = Subtract(runtime, *delta);
  view.descriptor.size = bytes;
  NewContents(view);  // stale closures must remeasure this charge
  return {};
}

std::expected<void, CatalogError> Catalog::RemoveExtent(ExtentId extent) {
  const ExtentRecord* record = Extent(extent);
  if (record == nullptr) {
    return std::unexpected(CatalogError::kUnknownId);
  }
  if (record->view.state != ExtentState::kNonresident || record->resources != 0) {
    return std::unexpected(CatalogError::kWrongState);
  }
  Domain* domain = domains_.Find(record->view.descriptor.domain);
  domain->registered = Subtract(domain->registered, record->view.descriptor.size);
  (void)extents_.Erase(extent);
  return {};
}

std::expected<void, CatalogError> Catalog::ReleasePinned(ExtentId extent) {
  ExtentRecord* record = Extent(extent);
  if (record == nullptr) {
    return std::unexpected(CatalogError::kUnknownId);
  }
  ExtentView& view = record->view;
  if (view.state != ExtentState::kResident || view.descriptor.recovery != Recovery::kPinned) {
    return std::unexpected(CatalogError::kWrongState);
  }
  if (view.leases > 0 || view.registrations > 0) {
    return std::unexpected(CatalogError::kHeld);
  }
  const Charge before = ChargeOf(view);
  view.state = ExtentState::kNonresident;
  Advance(view.backing_generation);
  NewContents(view);
  Recount(*record, before);
  return {};
}

std::expected<ResourceId, CatalogError> Catalog::AddResource(std::span<const Range> ranges) {
  if (ranges.empty()) {
    return std::unexpected(CatalogError::kBadRange);
  }
  std::optional<DomainId> domain;
  for (const Range& range : ranges) {
    const ExtentRecord* record = Extent(range.extent);
    if (record == nullptr) {
      return std::unexpected(CatalogError::kUnknownId);
    }
    const std::optional<Bytes> end = range.offset.Plus(range.length);
    if (range.length == Bytes() || !end || *end > record->view.descriptor.size) {
      return std::unexpected(CatalogError::kBadRange);
    }
    if (domain && *domain != record->view.descriptor.domain) {
      return std::unexpected(CatalogError::kBadRange);
    }
    domain = record->view.descriptor.domain;
  }
  const ResourceId id = resources_.Insert(Resource{.ranges = {ranges.begin(), ranges.end()}});
  if (!id.valid()) {
    return std::unexpected(CatalogError::kExhausted);
  }
  for (const Range& range : ranges) {
    ++Extent(range.extent)->resources;
  }
  return id;
}

std::expected<void, CatalogError> Catalog::CanRetirePinned(ExtentId extent) const {
  const ExtentRecord* record = Extent(extent);
  if (record == nullptr) {
    return std::unexpected(CatalogError::kUnknownId);
  }
  const auto& view = record->view;
  if (view.state != ExtentState::kResident || view.descriptor.recovery != Recovery::kPinned ||
      record->resources != 0) {
    return std::unexpected(CatalogError::kWrongState);
  }
  if (view.leases != 0 || view.registrations != 0) {
    return std::unexpected(CatalogError::kHeld);
  }
  return {};
}

std::expected<Ticket, CatalogError> Catalog::BeginRetirePinned(ExtentId extent) {
  if (auto checked = CanRetirePinned(extent); !checked) return std::unexpected(checked.error());
  auto& record = *Extent(extent);
  const auto before = ChargeOf(record.view);
  record.view.state = ExtentState::kEvicting;
  record.writing_back = false;
  Recount(record, before);
  return Begin(extent, record, Operation::kEvict);
}

std::expected<void, CatalogError> Catalog::RemoveResource(ResourceId resource) {
  const Resource* found = resources_.Find(resource);
  if (found == nullptr) {
    return std::unexpected(CatalogError::kUnknownId);
  }
  for (const Range& range : found->ranges) {
    ExtentRecord* record = Extent(range.extent);
    base::Check(record != nullptr && record->resources > 0, "resource placed in a missing extent");
    --record->resources;
  }
  (void)resources_.Erase(resource);
  return {};
}

std::expected<Closure, CatalogError> Catalog::ClosureOf(
    std::span<const ResourceId> resources) const {
  std::vector<ExtentId> extents;
  for (const ResourceId resource : resources) {
    const Resource* found = resources_.Find(resource);
    if (found == nullptr) {
      return std::unexpected(CatalogError::kUnknownId);
    }
    for (const Range& range : found->ranges) {
      extents.push_back(range.extent);
    }
  }
  return ClosureOfExtents(extents);
}

std::expected<Closure, CatalogError> Catalog::ClosureOfExtents(
    std::span<const ExtentId> extents) const {
  std::vector<ExtentId> unique(extents.begin(), extents.end());
  std::ranges::sort(unique);
  const auto [first, last] = std::ranges::unique(unique);
  unique.erase(first, last);
  Closure closure;
  closure.extents.reserve(unique.size());
  // Physical backing, counted once per extent however many resources share it.
  for (const ExtentId extent : unique) {
    const ExtentRecord* record = Extent(extent);
    if (record == nullptr) {
      return std::unexpected(CatalogError::kUnknownId);
    }
    closure.extents.emplace_back(extent, record->view.content_generation);
    Bytes& bytes = closure.bytes_by_domain[record->view.descriptor.domain];
    bytes = Add(bytes, record->view.descriptor.size);
  }
  return closure;
}

std::expected<Ticket, CatalogError> Catalog::BeginLoad(ExtentId extent, Bytes budget) {
  ExtentRecord* record = Extent(extent);
  if (record == nullptr) {
    return std::unexpected(CatalogError::kUnknownId);
  }
  ExtentView& view = record->view;
  if (view.state != ExtentState::kNonresident) {
    return std::unexpected(CatalogError::kWrongState);
  }
  const std::optional<Bytes> after =
      OccupancyOf(view.descriptor.domain).Total().Plus(view.descriptor.size);
  if (!after || *after > budget) {
    return std::unexpected(CatalogError::kOverBudget);
  }
  const Charge before = ChargeOf(view);
  view.state = ExtentState::kLoading;
  Recount(*record, before);
  return Begin(extent, *record, Operation::kLoad);
}

std::expected<void, CatalogError> Catalog::CompleteLoad(const Ticket& ticket) {
  auto record = Current(ticket, Operation::kLoad, ExtentState::kLoading);
  if (!record) {
    return std::unexpected(record.error());
  }
  ExtentView& view = (*record)->view;
  const Charge before = ChargeOf(view);
  view.state = ExtentState::kResident;
  view.discarded = false;  // fresh contents
  view.preserved = false;  // the resident copy is the live one now
  Recount(**record, before);
  return {};
}

std::expected<void, CatalogError> Catalog::FailLoad(const Ticket& ticket, bool completion_known) {
  auto record = Current(ticket, Operation::kLoad, ExtentState::kLoading);
  if (!record) {
    return std::unexpected(record.error());
  }
  ExtentView& view = (*record)->view;
  const Charge before = ChargeOf(view);
  if (completion_known) {
    view.state = ExtentState::kNonresident;
    Advance(view.backing_generation);
  } else {
    view.state = ExtentState::kQuarantined;  // stays charged (D-048)
  }
  Recount(**record, before);
  return {};
}

std::expected<LeaseId, CatalogError> Catalog::AcquireLease(const Closure& closure) {
  // All or none: check every extent before changing any.
  std::vector<ExtentId> extents;
  extents.reserve(closure.extents.size());
  for (const auto& [extent, content_generation] : closure.extents) {
    const ExtentRecord* record = Extent(extent);
    if (record == nullptr) {
      return std::unexpected(CatalogError::kUnknownId);
    }
    if (record->view.state != ExtentState::kResident) {
      return std::unexpected(CatalogError::kNotResident);
    }
    if (record->view.content_generation != content_generation || record->view.discarded) {
      return std::unexpected(CatalogError::kStaleContent);
    }
    extents.push_back(extent);
  }
  std::ranges::sort(extents);
  const auto [first, last] = std::ranges::unique(extents);
  extents.erase(first, last);
  const LeaseId lease = leases_.Insert(Lease{.extents = extents});
  if (!lease.valid()) {
    return std::unexpected(CatalogError::kExhausted);
  }
  for (const ExtentId extent : extents) {
    ExtentRecord& record = *Extent(extent);
    const Charge before = ChargeOf(record.view);
    base::Check(record.view.leases < UINT32_MAX, "lease count overflow");
    ++record.view.leases;
    Recount(record, before);
  }
  return lease;
}

std::expected<void, CatalogError> Catalog::ReplaceLease(LeaseId lease, const Closure& closure) {
  std::vector<ExtentId> next;
  next.reserve(closure.extents.size());
  for (const auto& [extent, generation] : closure.extents) {
    (void)generation;
    next.push_back(extent);
  }
  std::ranges::sort(next);
  next.erase(std::ranges::unique(next).begin(), next.end());
  return ReplaceLeaseImpl(lease, closure, next, false);
}

std::expected<void, CatalogError> Catalog::ReplaceLease(LeaseId lease, const Closure& closure,
                                                        std::vector<ExtentId>& next) {
  return ReplaceLeaseImpl(lease, closure, next, true);
}

std::expected<void, CatalogError> Catalog::ReplaceLeaseImpl(LeaseId lease, const Closure& closure,
                                                            std::vector<ExtentId>& next,
                                                            bool check_prepared_inventory) {
  Lease* held = leases_.Find(lease);
  if (held == nullptr) return std::unexpected(CatalogError::kUnknownId);
  // The ordinary wrapper just constructed its normalized candidate. An
  // external paid inventory must match a canonical closure exactly instead;
  // these are storage checks, never substitute content/lease authority.
  if (check_prepared_inventory) {
    if (next.size() != closure.extents.size()) return std::unexpected(CatalogError::kUnknownId);
    for (std::size_t i = 0; i < next.size(); ++i)
      if (next[i] != closure.extents[i].first || (i && next[i] <= next[i - 1]))
        return std::unexpected(CatalogError::kUnknownId);
  }
  for (const auto& [extent, generation] : closure.extents) {
    const ExtentRecord* record = Extent(extent);
    if (record == nullptr) return std::unexpected(CatalogError::kUnknownId);
    if (record->view.state != ExtentState::kResident)
      return std::unexpected(CatalogError::kNotResident);
    if (record->view.content_generation != generation || record->view.discarded)
      return std::unexpected(CatalogError::kStaleContent);
  }
  // No failure or allocation follows the first mutation. Common entries keep
  // their lease count, including when that count is already at its bound.
  for (const auto extent : next) {
    if (std::ranges::binary_search(held->extents, extent)) continue;
    auto& record = *Extent(extent);
    const auto before = ChargeOf(record.view);
    base::Check(record.view.leases < UINT32_MAX, "lease count overflow");
    ++record.view.leases;
    Recount(record, before);
  }
  for (const auto extent : held->extents) {
    if (std::ranges::binary_search(next, extent)) continue;
    auto& record = *Extent(extent);
    const auto before = ChargeOf(record.view);
    base::Check(record.view.leases != 0, "replacing a held extent");
    --record.view.leases;
    Recount(record, before);
  }
  held->extents.swap(next);
  return {};
}

std::expected<void, CatalogError> Catalog::RemoveLeaseExtents(
    LeaseId lease, std::span<const std::pair<ExtentId, std::uint64_t>> removed) {
  Lease* held = leases_.Find(lease);
  if (!held) return std::unexpected(CatalogError::kUnknownId);
  std::optional<ExtentId> previous;
  for (const auto& [extent, generation] : removed) {
    const auto* record = Extent(extent);
    if (!record || (previous && extent <= *previous) ||
        !std::ranges::binary_search(held->extents, extent))
      return std::unexpected(CatalogError::kUnknownId);
    if (record->view.state != ExtentState::kResident)
      return std::unexpected(CatalogError::kNotResident);
    if (record->view.content_generation != generation || record->view.discarded)
      return std::unexpected(CatalogError::kStaleContent);
    previous = extent;
  }
  // Erasure retains already paid capacity. No allocation/failure follows the
  // first mutation; unrelated permanent additions remain held in place.
  for (const auto& [extent, generation] : removed) {
    (void)generation;
    auto& record = *Extent(extent);
    const auto before = ChargeOf(record.view);
    base::Check(record.view.leases != 0, "removing a held private extent");
    --record.view.leases;
    Recount(record, before);
  }
  std::erase_if(held->extents, [&](ExtentId id) {
    const auto at =
        std::ranges::lower_bound(removed, id, {}, [](const auto& e) { return e.first; });
    return at != removed.end() && at->first == id;
  });
  return {};
}

std::expected<void, CatalogError> Catalog::ExtendLease(LeaseId lease, ExtentId extent,
                                                       std::uint64_t content_generation) {
  Lease* held = leases_.Find(lease);
  if (held == nullptr) {
    return std::unexpected(CatalogError::kUnknownId);
  }
  ExtentRecord* record = Extent(extent);
  if (record == nullptr) {
    return std::unexpected(CatalogError::kUnknownId);
  }
  if (record->view.state != ExtentState::kResident) {
    return std::unexpected(CatalogError::kNotResident);
  }
  if (record->view.content_generation != content_generation || record->view.discarded) {
    return std::unexpected(CatalogError::kStaleContent);
  }
  const auto at = std::ranges::lower_bound(held->extents, extent);
  if (at != held->extents.end() && *at == extent) {
    return {};  // already held
  }
  held->extents.insert(at, extent);
  const Charge before = ChargeOf(record->view);
  base::Check(record->view.leases < UINT32_MAX, "lease count overflow");
  ++record->view.leases;
  Recount(*record, before);
  return {};
}

std::expected<void, CatalogError> Catalog::ReleaseLease(LeaseId lease) {
  const Lease* found = leases_.Find(lease);
  if (found == nullptr) {
    return std::unexpected(CatalogError::kUnknownId);
  }
  for (const ExtentId extent : found->extents) {
    ExtentRecord* record = Extent(extent);
    base::Check(record != nullptr && record->view.leases > 0,
                "a lease names an extent it does not hold");
    const Charge before = ChargeOf(record->view);
    --record->view.leases;
    Recount(*record, before);
  }
  (void)leases_.Erase(lease);
  return {};
}

std::expected<void, CatalogError> Catalog::RecordUse(LeaseId lease, std::uint64_t tick) {
  const Lease* found = leases_.Find(lease);
  if (found == nullptr) {
    return std::unexpected(CatalogError::kUnknownId);
  }
  for (const ExtentId extent : found->extents) {
    ExtentView& view = Extent(extent)->view;
    view.last_use = std::max(view.last_use, tick);
  }
  return {};
}

std::expected<RegistrationId, CatalogError> Catalog::AddRegistration(ExtentId extent) {
  ExtentRecord* record = Extent(extent);
  if (record == nullptr) {
    return std::unexpected(CatalogError::kUnknownId);
  }
  if (record->view.state != ExtentState::kResident) {
    return std::unexpected(CatalogError::kNotResident);
  }
  if (record->view.discarded) {
    return std::unexpected(CatalogError::kStaleContent);  // nothing may write discarded contents
  }
  const RegistrationId registration = registrations_.Insert(Registration{.extent = extent});
  if (!registration.valid()) {
    return std::unexpected(CatalogError::kExhausted);
  }
  const Charge before = ChargeOf(record->view);
  base::Check(record->view.registrations < UINT32_MAX, "registration count overflow");
  ++record->view.registrations;
  Recount(*record, before);
  return registration;
}

std::expected<void, CatalogError> Catalog::RetireRegistration(RegistrationId registration) {
  const Registration* found = registrations_.Find(registration);
  if (found == nullptr) {
    return std::unexpected(CatalogError::kUnknownId);
  }
  ExtentRecord* record = Extent(found->extent);
  base::Check(record != nullptr && record->view.registrations > 0,
              "a registration names an extent it does not hold");
  const Charge before = ChargeOf(record->view);
  --record->view.registrations;
  Recount(*record, before);
  (void)registrations_.Erase(registration);
  return {};
}

std::expected<ClaimId, CatalogError> Catalog::AddClaim(const Closure& closure) {
  // All or none: check every extent before changing any.
  std::vector<std::pair<ExtentId, std::uint64_t>> extents(closure.extents.begin(),
                                                          closure.extents.end());
  std::ranges::sort(extents);
  const auto [first, last] = std::ranges::unique(extents);
  extents.erase(first, last);
  if (extents.empty()) {
    return std::unexpected(CatalogError::kBadRange);
  }
  DomainId domain;
  ExtentId previous;
  for (const auto& [extent, content_generation] : extents) {
    if (previous.valid() && previous == extent) {
      return std::unexpected(CatalogError::kStaleContent);  // two generations of one extent
    }
    previous = extent;
    const ExtentRecord* record = Extent(extent);
    if (record == nullptr) {
      return std::unexpected(CatalogError::kUnknownId);
    }
    const ExtentView& view = record->view;
    if (view.descriptor.memory_class != MemoryClass::kLiveState ||
        view.descriptor.recovery != Recovery::kPreserve) {
      return std::unexpected(CatalogError::kWrongState);  // only state is retained
    }
    if (domain.valid() && domain != view.descriptor.domain) {
      return std::unexpected(CatalogError::kBadRange);
    }
    domain = view.descriptor.domain;
    if (view.state != ExtentState::kResident) {
      return std::unexpected(CatalogError::kNotResident);
    }
    if (view.content_generation != content_generation || view.discarded) {
      return std::unexpected(CatalogError::kStaleContent);
    }
    if (view.claims == UINT32_MAX) {
      return std::unexpected(CatalogError::kExhausted);
    }
  }
  const ClaimId claim = claims_.Insert(Claim{.domain = domain, .extents = std::move(extents)});
  if (!claim.valid()) {
    return std::unexpected(CatalogError::kExhausted);
  }
  for (const auto& [extent, content_generation] : claims_.Find(claim)->extents) {
    (void)content_generation;
    ExtentRecord& record = *Extent(extent);
    const Charge before = ChargeOf(record.view);
    ++record.view.claims;
    if (record.view.lineage == 0) {  // sealed by its first claim
      base::Check(next_lineage_ < UINT64_MAX, "lineage exhausted");
      record.view.lineage = next_lineage_++;
    }
    Recount(record, before);
  }
  return claim;
}

std::expected<void, CatalogError> Catalog::DropClaim(ClaimId claim) {
  const Claim* found = claims_.Find(claim);
  if (found == nullptr) {
    return std::unexpected(CatalogError::kUnknownId);
  }
  for (const auto& [extent, content_generation] : found->extents) {
    (void)content_generation;
    ExtentRecord* record = Extent(extent);
    base::Check(record != nullptr && record->view.claims > 0,
                "a claim names an extent it does not hold");
    const Charge before = ChargeOf(record->view);
    --record->view.claims;
    if (record->view.claims == 0) {
      // Unsealed: no entry records the lineage any more, and an unclaimed
      // block's lease-holding writer may append in place, unseen (R3d).
      record->view.lineage = 0;
    }
    Recount(*record, before);
  }
  (void)claims_.Erase(claim);
  return {};
}

std::expected<Closure, CatalogError> Catalog::ClaimClosure(ClaimId claim) const {
  const Claim* found = claims_.Find(claim);
  if (found == nullptr) {
    return std::unexpected(CatalogError::kUnknownId);
  }
  Closure closure;
  closure.extents = found->extents;
  Bytes& bytes = closure.bytes_by_domain[found->domain];
  for (const auto& [extent, content_generation] : found->extents) {
    (void)content_generation;
    bytes = Add(bytes, Extent(extent)->view.descriptor.size);
  }
  return closure;
}

std::expected<Bytes, CatalogError> Catalog::BytesFreedByDropping(ClaimId claim) const {
  const Claim* found = claims_.Find(claim);
  if (found == nullptr) {
    return std::unexpected(CatalogError::kUnknownId);
  }
  Bytes freed;
  for (const auto& [extent, content_generation] : found->extents) {
    (void)content_generation;
    const ExtentView& view = Extent(extent)->view;
    if (view.claims == 1 && view.leases == 0 && view.registrations == 0 && view.places == 0) {
      freed = Add(freed, view.descriptor.size);
    }
  }
  return freed;
}

std::expected<std::vector<ClaimId>, CatalogError> Catalog::DropClaimsOn(ExtentId extent) {
  const ExtentRecord* record = Extent(extent);
  if (record == nullptr) {
    return std::unexpected(CatalogError::kUnknownId);
  }
  if (record->view.leases > 0 || record->view.registrations > 0) {
    return std::unexpected(CatalogError::kHeld);  // preserved for its admitted work
  }
  std::vector<ClaimId> dropped;
  dropped.reserve(record->view.claims);
  claims_.ForEach([&](ClaimId id, const Claim& claim) {
    if (std::ranges::binary_search(claim.extents, extent, {},
                                   [](const auto& entry) { return entry.first; })) {
      dropped.push_back(id);
    }
  });
  base::Check(dropped.size() == record->view.claims, "claim count disagrees with the claims");
  std::ranges::sort(dropped);
  for (const ClaimId claim : dropped) {
    (void)DropClaim(claim);
  }
  return dropped;
}

std::expected<PlaceId, CatalogError> Catalog::AddPlace(LeaseId lease, ExtentId extent,
                                                       std::uint64_t content_generation) {
  const Lease* held = leases_.Find(lease);
  if (held == nullptr) {
    return std::unexpected(CatalogError::kUnknownId);
  }
  ExtentRecord* record = Extent(extent);
  if (record == nullptr || !std::ranges::binary_search(held->extents, extent)) {
    return std::unexpected(CatalogError::kUnknownId);  // the lease does not hold it
  }
  ExtentView& view = record->view;
  if (view.descriptor.memory_class != MemoryClass::kLiveState ||
      view.descriptor.recovery != Recovery::kPreserve) {
    return std::unexpected(CatalogError::kWrongState);  // only state blocks are shared
  }
  // A lease holds the extent resident: no eviction or invalidation can have
  // begun since it was taken. Its contents must still be those the fork
  // looked up (no in-place replacement since).
  base::Check(view.state == ExtentState::kResident && !view.discarded,
              "a leased extent is resident with current contents");
  if (view.content_generation != content_generation) {
    return std::unexpected(CatalogError::kStaleContent);
  }
  if (view.places == UINT32_MAX) {
    return std::unexpected(CatalogError::kExhausted);
  }
  const PlaceId place = places_.Insert(Place{.extent = extent});
  if (!place.valid()) {
    return std::unexpected(CatalogError::kExhausted);
  }
  const Charge before = ChargeOf(view);
  ++view.places;
  Recount(*record, before);
  return place;
}

std::expected<void, CatalogError> Catalog::RemovePlace(PlaceId place) {
  const Place* found = places_.Find(place);
  if (found == nullptr) {
    return std::unexpected(CatalogError::kUnknownId);
  }
  ExtentRecord* record = Extent(found->extent);
  base::Check(record != nullptr && record->view.places > 0,
              "a place names an extent it does not map");
  const Charge before = ChargeOf(record->view);
  --record->view.places;
  Recount(*record, before);
  (void)places_.Erase(place);
  return {};
}

std::expected<void, CatalogError> Catalog::InvalidateContents(ExtentId extent) {
  ExtentRecord* record = Extent(extent);
  if (record == nullptr) {
    return std::unexpected(CatalogError::kUnknownId);
  }
  ExtentView& view = record->view;
  if (view.state != ExtentState::kResident || view.descriptor.recovery == Recovery::kPinned ||
      view.descriptor.recovery == Recovery::kFromArtifact) {
    return std::unexpected(CatalogError::kWrongState);
  }
  if (view.leases > 0 || view.registrations > 0 || view.claims > 0 || view.places > 0) {
    // Consumers or retained entries read it, or another branch maps it.
    return std::unexpected(CatalogError::kHeld);
  }
  NewContents(view);
  view.discarded = true;
  return {};
}

std::expected<void, CatalogError> Catalog::ForgetPreserved(ExtentId extent) {
  ExtentRecord* record = Extent(extent);
  if (record == nullptr) {
    return std::unexpected(CatalogError::kUnknownId);
  }
  ExtentView& view = record->view;
  if (view.state != ExtentState::kNonresident || view.descriptor.recovery != Recovery::kPreserve) {
    return std::unexpected(CatalogError::kWrongState);
  }
  if (view.leases != 0 || view.registrations != 0) {
    return std::unexpected(CatalogError::kHeld);
  }
  NewContents(view);
  view.preserved = false;
  view.discarded = false;
  return {};
}

std::expected<void, CatalogError> Catalog::ForgetSaved(ExtentId extent) {
  ExtentRecord* record = Extent(extent);
  if (record == nullptr) {
    return std::unexpected(CatalogError::kUnknownId);
  }
  ExtentView& view = record->view;
  if (view.state != ExtentState::kResident || view.descriptor.recovery != Recovery::kPreserve) {
    return std::unexpected(CatalogError::kWrongState);
  }
  view.saved_generation = 0;
  return {};
}

std::expected<void, CatalogError> Catalog::ReviveDiscarded(ExtentId extent) {
  ExtentRecord* record = Extent(extent);
  if (record == nullptr) {
    return std::unexpected(CatalogError::kUnknownId);
  }
  ExtentView& view = record->view;
  if (view.state != ExtentState::kResident || view.descriptor.recovery != Recovery::kPreserve ||
      !view.discarded) {
    return std::unexpected(CatalogError::kWrongState);
  }
  if (view.leases != 0 || view.registrations != 0) {
    return std::unexpected(CatalogError::kHeld);
  }
  NewContents(view);
  view.discarded = false;
  return {};
}

std::expected<void, CatalogError> Catalog::ReplaceContents(ExtentId extent) {
  ExtentRecord* record = Extent(extent);
  if (record == nullptr) {
    return std::unexpected(CatalogError::kUnknownId);
  }
  ExtentView& view = record->view;
  if (view.state != ExtentState::kResident || view.descriptor.recovery != Recovery::kPreserve ||
      view.leases == 0) {
    return std::unexpected(CatalogError::kWrongState);  // only its lease-holding writer
  }
  if (view.leases != 1 || view.registrations != 0 || view.claims != 0 || view.places != 0) {
    // Old readers retire before replacement; retained or aliased contents
    // are copied on write, never replaced.
    return std::unexpected(CatalogError::kHeld);
  }
  NewContents(view);
  view.discarded = false;
  return {};
}

std::expected<Ticket, CatalogError> Catalog::BeginEvict(ExtentId extent, bool write_back) {
  ExtentRecord* record = Extent(extent);
  if (record == nullptr) {
    return std::unexpected(CatalogError::kUnknownId);
  }
  ExtentView& view = record->view;
  if (view.state != ExtentState::kResident) {
    return std::unexpected(CatalogError::kWrongState);
  }
  // A claim keeps the backing too: until block-granular spill (R5), a
  // claimed block is dropped only after its claims are (DropClaimsOn). An
  // alias place keeps it mapped elsewhere: the provider would refuse its
  // release, so the eviction is refused before it starts.
  if (view.leases > 0 || view.registrations > 0 || view.claims > 0 || view.places > 0) {
    return std::unexpected(CatalogError::kHeld);
  }
  if (write_back) {
    // Only live mutable contents are written back: invalidated contents
    // need no preserving, and other classes are restorable or pinned.
    if (view.descriptor.recovery != Recovery::kPreserve || view.discarded ||
        view.descriptor.memory_class == MemoryClass::kUnknown) {
      return std::unexpected(CatalogError::kNotEvictable);
    }
  } else if (!Evictable(view)) {
    return std::unexpected(CatalogError::kNotEvictable);
  }
  const Charge before = ChargeOf(view);
  view.state = ExtentState::kEvicting;  // no new lease from here on
  Recount(*record, before);
  record->writing_back = write_back;
  return Begin(extent, *record, Operation::kEvict);
}

std::expected<void, CatalogError> Catalog::CompleteEvict(const Ticket& ticket) {
  auto record = Current(ticket, Operation::kEvict, ExtentState::kEvicting);
  if (!record) {
    return std::unexpected(record.error());
  }
  ExtentView& view = (*record)->view;
  const Charge before = ChargeOf(view);
  view.state = ExtentState::kNonresident;
  Advance(view.backing_generation);
  const bool preserved = (*record)->writing_back;
  // The contents are gone, at a new generation, unless the eviction wrote
  // them back or they are the artifact's or scratch's.
  if (!KeepsGenerationOnEviction(view.descriptor) && !preserved) {
    NewContents(view);
  }
  view.discarded = false;
  view.preserved = preserved;  // written back whole: a load restores them
  if (preserved) {
    view.saved_generation = view.content_generation;
  }
  (*record)->writing_back = false;
  Recount(**record, before);
  return {};
}

std::expected<void, CatalogError> Catalog::CancelEvict(const Ticket& ticket) {
  auto record = Current(ticket, Operation::kEvict, ExtentState::kEvicting);
  if (!record) {
    return std::unexpected(record.error());
  }
  const Charge before = ChargeOf((*record)->view);
  (*record)->view.state = ExtentState::kResident;
  (*record)->writing_back = false;
  Recount(**record, before);
  return {};
}

std::expected<void, CatalogError> Catalog::QuarantineEviction(const Ticket& ticket) {
  auto record = Current(ticket, Operation::kEvict, ExtentState::kEvicting);
  if (!record) {
    return std::unexpected(record.error());
  }
  const Charge before = ChargeOf((*record)->view);
  (*record)->view.state = ExtentState::kQuarantined;
  (*record)->writing_back = false;
  Recount(**record, before);
  return {};
}

std::expected<ExtentView, CatalogError> Catalog::Describe(ExtentId extent) const {
  const ExtentRecord* record = Extent(extent);
  if (record == nullptr) {
    return std::unexpected(CatalogError::kUnknownId);
  }
  return record->view;
}

std::vector<std::pair<ExtentId, ExtentView>> Catalog::ExtentsOf(DomainId domain) const {
  std::vector<std::pair<ExtentId, ExtentView>> out;
  extents_.ForEach([&](ExtentId id, const ExtentRecord& record) {
    if (record.view.descriptor.domain == domain) {
      out.emplace_back(id, record.view);
    }
  });
  return out;
}

std::expected<void, std::string> Catalog::CheckInvariants() const {
  struct Tally {
    std::uint32_t leases = 0, registrations = 0, resources = 0, claims = 0, places = 0;
  };
  std::map<ExtentId, Tally> tally;
  std::optional<std::string> bad;
  const auto fail = [&](std::string message) {
    if (!bad) bad = std::move(message);
  };
  leases_.ForEach([&](LeaseId id, const Lease& lease) {
    ExtentId previous;
    for (const ExtentId extent : lease.extents) {
      if (Extent(extent) == nullptr) {
        fail(std::format("lease {} names {}, which is not in the catalog", id.ToString(),
                         extent.ToString()));
        continue;
      }
      if (previous.valid() && !(previous < extent)) {
        fail(std::format("lease {} lists {} twice or out of order", id.ToString(),
                         extent.ToString()));
      }
      previous = extent;
      ++tally[extent].leases;
    }
  });
  registrations_.ForEach([&](RegistrationId id, const Registration& registration) {
    if (Extent(registration.extent) == nullptr) {
      fail(std::format("registration {} names {}, which is not in the catalog", id.ToString(),
                       registration.extent.ToString()));
      return;
    }
    ++tally[registration.extent].registrations;
  });
  claims_.ForEach([&](ClaimId id, const Claim& claim) {
    ExtentId previous;
    for (const auto& [extent, content_generation] : claim.extents) {
      const ExtentRecord* record = Extent(extent);
      if (record == nullptr) {
        fail(std::format("claim {} names {}, which is not in the catalog", id.ToString(),
                         extent.ToString()));
        continue;
      }
      if (previous.valid() && !(previous < extent)) {
        fail(std::format("claim {} lists {} twice or out of order", id.ToString(),
                         extent.ToString()));
      }
      previous = extent;
      const ExtentView& view = record->view;
      if (view.descriptor.domain != claim.domain ||
          view.descriptor.memory_class != MemoryClass::kLiveState ||
          view.descriptor.recovery != Recovery::kPreserve) {
        fail(std::format("claim {} names {}, which is not live state of its domain", id.ToString(),
                         extent.ToString()));
      }
      if (view.content_generation != content_generation || view.discarded) {
        fail(std::format("claim {} recorded {} at content generation {}, which is now {}{}",
                         id.ToString(), extent.ToString(), content_generation,
                         view.content_generation, view.discarded ? " (discarded)" : ""));
      }
      ++tally[extent].claims;
    }
  });
  places_.ForEach([&](PlaceId id, const Place& place) {
    const ExtentRecord* record = Extent(place.extent);
    if (record == nullptr) {
      fail(std::format("place {} maps {}, which is not in the catalog", id.ToString(),
                       place.extent.ToString()));
      return;
    }
    const ExtentView& view = record->view;
    if (view.descriptor.memory_class != MemoryClass::kLiveState ||
        view.descriptor.recovery != Recovery::kPreserve || view.discarded) {
      fail(std::format("place {} maps {}, which is not live state at current contents",
                       id.ToString(), place.extent.ToString()));
    }
    ++tally[place.extent].places;
  });
  std::map<std::uint64_t, ExtentId> lineages;
  resources_.ForEach([&](ResourceId id, const Resource& resource) {
    for (const Range& range : resource.ranges) {
      const ExtentRecord* record = Extent(range.extent);
      if (record == nullptr) {
        fail(std::format("resource {} places a range in {}, which is not in the catalog",
                         id.ToString(), range.extent.ToString()));
        continue;
      }
      const std::optional<Bytes> end = range.offset.Plus(range.length);
      if (!end || *end > record->view.descriptor.size) {
        fail(std::format("resource {} range [{}, +{}) leaves {} of {} bytes", id.ToString(),
                         range.offset.value(), range.length.value(), range.extent.ToString(),
                         record->view.descriptor.size.value()));
      }
      ++tally[range.extent].resources;
    }
  });

  struct Sums {
    std::uint64_t held = 0, retained = 0, idle = 0, pinned = 0, loading = 0, evicting = 0,
                  quarantined = 0, registered = 0;
    std::array<std::uint64_t, kMemoryClassCount> by_class{};
  };
  std::map<DomainId, Sums> sums;
  extents_.ForEach([&](ExtentId id, const ExtentRecord& record) {
    const ExtentView& view = record.view;
    const Tally seen = tally[id];
    const std::string name = id.ToString();
    if (view.leases != seen.leases) {
      fail(std::format("{} counts {} leases, {} live leases name it", name, view.leases,
                       seen.leases));
    }
    if (view.registrations != seen.registrations) {
      fail(std::format("{} counts {} registrations, {} live registrations name it", name,
                       view.registrations, seen.registrations));
    }
    if (view.claims != seen.claims) {
      fail(std::format("{} counts {} claims, {} live claims name it", name, view.claims,
                       seen.claims));
    }
    if (view.claims > 0 && view.state != ExtentState::kResident) {
      fail(std::format("{} is claimed {} times but its state is {}", name, view.claims,
                       static_cast<int>(view.state)));
    }
    if (view.places != seen.places) {
      fail(std::format("{} counts {} alias places, {} live places map it", name, view.places,
                       seen.places));
    }
    if (view.places > 0 && view.state != ExtentState::kResident) {
      fail(std::format("{} is mapped at {} alias places but its state is {}", name, view.places,
                       static_cast<int>(view.state)));
    }
    if (view.claims > 0 && view.lineage == 0) {
      fail(std::format("{} is claimed but was never sealed (no lineage)", name));
    }
    if (view.claims == 0 && view.lineage != 0) {
      fail(std::format("{} keeps lineage {} with no claim", name, view.lineage));
    }
    if (view.lineage != 0) {
      if (view.lineage >= next_lineage_) {
        fail(std::format("{} has lineage {}, which was never assigned", name, view.lineage));
      }
      const auto [other, inserted] = lineages.emplace(view.lineage, id);
      if (!inserted) {
        fail(std::format("{} and {} share lineage {}", other->second.ToString(), name,
                         view.lineage));
      }
    }
    if (record.resources != seen.resources) {
      fail(std::format("{} counts {} resource ranges, {} live ranges are placed in it", name,
                       record.resources, seen.resources));
    }
    if ((view.leases > 0 || view.registrations > 0) && view.state != ExtentState::kResident) {
      fail(std::format("{} is held ({} leases, {} registrations) but its state is {}", name,
                       view.leases, view.registrations, static_cast<int>(view.state)));
    }
    if (domains_.Find(view.descriptor.domain) == nullptr) {
      fail(std::format("{} is in {}, which is not a domain", name,
                       view.descriptor.domain.ToString()));
      return;
    }
    Sums& sum = sums[view.descriptor.domain];
    const std::uint64_t size = view.descriptor.size.value();
    sum.registered += size;
    std::uint64_t* bucket = nullptr;
    const Charge charge = ChargeOf(view);
    switch (charge.bucket) {
      case Bucket::kNone:
        break;
      case Bucket::kHeld:
        bucket = &sum.held;
        break;
      case Bucket::kRetained:
        bucket = &sum.retained;
        break;
      case Bucket::kIdle:
        bucket = &sum.idle;
        break;
      case Bucket::kPinned:
        bucket = &sum.pinned;
        break;
      case Bucket::kLoading:
        bucket = &sum.loading;
        break;
      case Bucket::kEvicting:
        bucket = &sum.evicting;
        break;
      case Bucket::kQuarantined:
        bucket = &sum.quarantined;
        break;
    }
    if (bucket != nullptr) {
      *bucket += size;
      sum.by_class.at(static_cast<std::size_t>(charge.memory_class)) += size;
    }
  });
  domains_.ForEach([&](DomainId id, const Domain& domain) {
    const Sums sum = sums[id];
    const Occupancy& o = domain.occupancy;
    const auto same = [&](const char* what, Bytes stored, std::uint64_t recomputed) {
      if (stored.value() != recomputed) {
        fail(std::format("{} ({}): {} is {} bytes but its extents add up to {}", domain.name,
                         id.ToString(), what, stored.value(), recomputed));
      }
    };
    same("held", o.held, sum.held);
    same("retained", o.retained, sum.retained);
    same("idle", o.idle, sum.idle);
    same("pinned", o.pinned, sum.pinned);
    same("loading", o.loading, sum.loading);
    same("evicting", o.evicting, sum.evicting);
    same("quarantined", o.quarantined, sum.quarantined);
    same("registered", domain.registered, sum.registered);
    for (std::size_t c = 0; c < kMemoryClassCount; ++c) {
      same(std::format("class {}", c).c_str(), o.by_class.at(c), sum.by_class.at(c));
    }
  });
  if (bad) return std::unexpected("catalog invariant: " + *bad);
  return {};
}

}  // namespace llmp::catalog
