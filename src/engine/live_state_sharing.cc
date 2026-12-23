// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// LiveState's shared state blocks (D-146, docs/state-block-sharing.md):
// adoption in the fork order, publication, the copy-on-write guard, and
// what a clear, trim or spill leaves to a block's other holders.

#include <unistd.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <initializer_list>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "engine/live_state.h"
#include "engine/support.h"
#include "platform/direct_io.h"
#include "platform/kept_files.h"
#include "providers/device_runtime.h"
#include "scheduler/commands.h"

namespace llmp::engine {

namespace {

namespace sc = llmp::scheduler;
using base::Bytes;
using catalog::ExtentId;
using support::Error;
using support::Pointer;

constexpr std::uint64_t kExtent = kPagedExtent;

std::string Why(catalog::CatalogError error) {
  return std::format("catalog error {}", static_cast<int>(error));
}

}  // namespace

void LiveState::SizeTables(Region& r) {
  const std::size_t n = r.mapped.extents.size();
  r.kept.assign(n, 0);
  r.aliases.assign(n, Alias{});
  r.shared.assign(n, 0);
  r.detached.assign(n, 0);
}

bool LiveState::MapsAny(std::span<const ExtentId> blocks) const {
  if (blocks.empty()) return false;
  return std::ranges::any_of(regions_, [&](const Region& r) {
    return std::ranges::any_of(r.aliases, [&](const Alias& a) {
      return a.block.valid() && std::ranges::binary_search(blocks, a.block);
    });
  });
}

LiveState::Status LiveState::Unhint(PagedNode& node, std::uint32_t stream) {
  if (!sharing_) return {};
  std::vector<At> hinted;
  for (std::size_t ri = 0; ri < regions_.size(); ++ri) {
    for (std::size_t i = 0; i < regions_[ri].shared.size(); ++i) {
      if (regions_[ri].shared[i] != 0) hinted.emplace_back(ri, i);
    }
  }
  if (hinted.empty()) {
    sharing_ = aliased();
    if (!sharing_) share_bound_ = 0;
    return {};
  }
  // As RefuseHeld: the request open on the stream (this state's own
  // cohort's) holds one lease where its closure holds the extent; any
  // other lease is another holder's.
  std::vector<std::uint8_t> own(hinted.size(), 0);
  for (std::size_t k = 0; k < hinted.size(); ++k) {
    const auto [ri, i] = hinted[k];
    own[k] = node.RequestLeases(stream, regions_[ri].mapped.extents[i]) ? 1 : 0;
  }
  bool kept = false;
  auto cleared = node.Call(
      [&]() -> Status {
        for (std::size_t k = 0; k < hinted.size(); ++k) {
          const auto [ri, i] = hinted[k];
          const auto view = node.catalog().Describe(regions_[ri].mapped.extents[i]);
          if (!view) return Error("a hinted extent is gone");
          if (view->places == 0 && view->claims == 0 && view->registrations == 0 &&
              view->leases <= own[k]) {
            regions_[ri].shared[i] = 0;
          } else {
            kept = true;
          }
        }
        return {};
      },
      "clearing shared-state hints");
  // Every mark cleared and nothing mapped: the guard has nothing to check.
  if (cleared && !kept) {
    sharing_ = aliased();
    if (!sharing_) share_bound_ = 0;
  }
  return cleared;
}

LiveState::Status LiveState::DropMapped(PagedNode& node) {
  std::vector<At> all;
  for (std::size_t ri = 0; ri < regions_.size(); ++ri) {
    for (std::size_t i = 0; i < regions_[ri].aliases.size(); ++i) {
      if (regions_[ri].aliases[i].block.valid()) all.emplace_back(ri, i);
    }
  }
  if (all.empty()) return {};
  return DropAliases(node, all);
}

ExtentId LiveState::Holding(const Region& r, std::size_t i) const {
  return r.aliases[i].block.valid() ? r.aliases[i].block : r.mapped.extents[i];
}

bool LiveState::aliased() const {
  return std::ranges::any_of(regions_, [](const Region& r) {
    return std::ranges::any_of(r.aliases, [](const Alias& a) { return a.block.valid(); });
  });
}

bool LiveState::Maps(ExtentId block) const {
  return std::ranges::any_of(regions_, [&](const Region& r) {
    return std::ranges::any_of(r.aliases, [&](const Alias& a) { return a.block == block; });
  });
}

std::optional<std::pair<std::size_t, std::size_t>> LiveState::Locate(ExtentId id) const {
  for (std::size_t ri = 0; ri < regions_.size(); ++ri) {
    const auto& extents = regions_[ri].mapped.extents;
    const auto found = std::ranges::find(extents, id);
    if (found != extents.end()) {
      return std::pair{ri, static_cast<std::size_t>(found - extents.begin())};
    }
  }
  return std::nullopt;
}

std::vector<std::size_t> LiveState::FreeWholeExtents(std::size_t region, std::size_t want) const {
  std::vector<std::size_t> out;
  if (region >= regions_.size()) return out;
  const Region& r = regions_[region];
  for (std::size_t i = 0; i < r.mapped.extents.size() && out.size() < want; ++i) {
    if ((i + 1) * kExtent > r.bytes) break;
    if (r.used[i] == 0 && r.kept[i] == 0 && r.detached[i] == 0 && !r.aliases[i].block.valid()) {
      out.push_back(i);
    }
  }
  return out;
}

LiveState::Status LiveState::CopyExtentOut(PagedNode& node, std::uint32_t stream,
                                           std::size_t region, std::size_t extent, void* host,
                                           std::uint64_t bytes, CopyRetirement* retirement) {
  if (retirement != nullptr) *retirement = CopyRetirement::kProven;
  if (auto finished = FinishPreparation(); !finished) return finished;
  if (region >= regions_.size() || extent >= regions_[region].mapped.extents.size() || bytes == 0 ||
      bytes > kExtent || extent * kExtent + bytes > regions_[region].bytes) {
    return Error("an extent copied out is outside its layout");
  }
  const Region& r = regions_[region];
  if (r.aliases[extent].block.valid()) {
    return Error("an extent copied out is a block mapped from another region");
  }
  if (r.used[extent] == 0 && r.detached[extent] == 0) {
    return Error("an extent copied out holds no state");
  }
  if (host == nullptr) return Error("an extent copied out has no host buffer");
  const ExtentId id = r.mapped.extents[extent];
  catalog::Closure fence;
  auto closed = node.Call(
      [&]() -> Status {
        auto closure = node.catalog().ClosureOfExtents(std::span<const ExtentId>(&id, 1));
        if (!closure) return Error("an extent copied out is no longer cataloged");
        fence = std::move(*closure);
        return {};
      },
      "closing over an extent copied out");
  if (!closed) return closed;
  void* device = Pointer(base(region) + (extent * kExtent));
  JobReport report;
  auto posted = node.Job(
      fence,
      [&, host, device, bytes](providers::NativeStream native) {
        const auto copied =
            providers::CopyAsync(native, host, device, bytes, providers::CopyKind::kDeviceToHost);
        return copied.ok() ? sc::JobResult::kQueued : sc::JobResult::kUnknown;
      },
      "saving a retained entry's block", stream, {}, &report);
  if (!posted && report.retirement == JobReport::Retirement::kUnproven) {
    node.KeepPinned(host, stream);
    if (retirement != nullptr) *retirement = CopyRetirement::kUnproven;
  }
  return posted;
}

std::vector<ExtentId> LiveState::detached_extents() const {
  std::vector<ExtentId> all;
  for (const Region& r : regions_) {
    for (std::size_t i = 0; i < r.detached.size(); ++i) {
      if (r.detached[i] != 0) all.push_back(r.mapped.extents[i]);
    }
  }
  return all;
}

LiveState::Status LiveState::DropAliases(PagedNode& node, std::span<const At> at) {
  InvalidatePlaces();
  std::vector<At> sorted(at.begin(), at.end());
  std::ranges::sort(sorted);
  std::vector<At> unmapped;
  std::string failed;
  for (std::size_t b = 0; b < sorted.size();) {
    std::size_t e = b + 1;
    while (e < sorted.size() && sorted[e].first == sorted[b].first &&
           sorted[e].second == sorted[e - 1].second + 1) {
      ++e;
    }
    Region& r = regions_[sorted[b].first];
    // A place whose map or unmap outcome is unknown is never unmapped or
    // removed again: its block stays charged (invariant 8).
    if (std::any_of(sorted.begin() + static_cast<std::ptrdiff_t>(b),
                    sorted.begin() + static_cast<std::ptrdiff_t>(e),
                    [&](const At& a) { return r.aliases[a.second].unknown; })) {
      failed = "a shared block's place has an unknown outcome";
      b = e;
      continue;
    }
    auto result = std::make_shared<sc::RegionResult>();
    auto done = node.Alias({.kind = sc::RegionWork::Kind::kUnalias,
                            .size = Bytes((e - b) * kExtent),
                            .extent_size = Bytes(kExtent),
                            .offset = Bytes(sorted[b].second * kExtent),
                            .allocation_class = r.mapped.allocation_class,
                            .reservation = r.mapped.reservation,
                            .result = result},
                           "unmapping shared state blocks");
    for (std::size_t k = 0; k < result->mapped && b + k < e; ++k) unmapped.push_back(sorted[b + k]);
    if (!done) {
      failed = done.error();
      if (result->outcome == sc::RegionResult::Outcome::kUnknown) {
        for (std::size_t k = b + result->mapped; k < e; ++k)
          r.aliases[sorted[k].second].unknown = true;
      }
    }
    b = e;
  }
  auto removed = node.Call(
      [&]() -> Status {
        for (const auto& [ri, i] : unmapped) {
          if (auto gone = node.catalog().RemovePlace(regions_[ri].aliases[i].place); !gone) {
            return Error(std::format("removing an unmapped place: {}", Why(gone.error())));
          }
          regions_[ri].aliases[i] = Alias{};
          regions_[ri].used[i] = 0;
        }
        return {};
      },
      "removing unmapped places");
  if (!removed || !failed.empty()) {
    Quarantine();
    return Error(!removed ? removed.error() : failed);
  }
  return {};
}

LiveState::Status LiveState::Detach(PagedNode& node, std::vector<At>& at) {
  if (at.empty()) return {};
  std::vector<std::uint8_t> held(at.size(), 0);
  auto checked = node.Call(
      [&]() -> Status {
        for (std::size_t k = 0; k < at.size(); ++k) {
          const ExtentId id = regions_[at[k].first].mapped.extents[at[k].second];
          const auto view = node.catalog().Describe(id);
          if (!view || (view->places == 0 && view->claims == 0)) continue;
          held[k] = 1;
          // Its spill place is the state's, which a clear gives back: no
          // eviction may trust what a write-back once saved there.
          if (view->state == catalog::ExtentState::kResident) (void)node.catalog().ForgetSaved(id);
        }
        return {};
      },
      "leaving shared state blocks to their holders");
  if (!checked) return checked;
  std::size_t kept = 0;
  for (std::size_t k = 0; k < at.size(); ++k) {
    const auto [ri, i] = at[k];
    if (held[k] == 0) {
      at[kept++] = at[k];
      continue;
    }
    Region& r = regions_[ri];
    r.used[i] = 0;
    r.shared[i] = 0;
    r.detached[i] = 1;
    ++detached_;
  }
  at.resize(kept);
  return {};
}

LiveState::Status LiveState::CollectDetached(PagedNode& node) {
  if (auto finished = FinishPreparation(); !finished) return finished;
  std::vector<At> free;
  std::vector<ExtentId> evict;
  auto checked = node.Call(
      [&]() -> Status {
        for (std::size_t ri = 0; ri < regions_.size(); ++ri) {
          const Region& r = regions_[ri];
          for (std::size_t i = 0; i < r.detached.size(); ++i) {
            if (r.detached[i] == 0) continue;
            const ExtentId id = r.mapped.extents[i];
            const auto view = node.catalog().Describe(id);
            if (!view || view->leases != 0 || view->claims != 0 || view->places != 0 ||
                view->registrations != 0) {
              continue;  // still held: left to its holders
            }
            if (view->state == catalog::ExtentState::kResident) {
              if (!view->discarded && !node.catalog().InvalidateContents(id)) {
                return Error("invalidating a block its holders left");
              }
              evict.push_back(id);
            } else if (view->state == catalog::ExtentState::kNonresident) {
              if (view->preserved && !node.catalog().ForgetPreserved(id)) {
                return Error("forgetting a block its holders left");
              }
            } else {
              continue;  // an operation in flight: next time
            }
            free.emplace_back(ri, i);
          }
        }
        return {};
      },
      "collecting blocks their holders left");
  if (!checked) return checked;
  if (free.empty()) return {};
  if (!evict.empty()) {
    if (auto evicted = node.Evict(evict); !evicted) return evicted;
  }
  for (const auto& [ri, i] : free) {
    if (!platform::DiscardFileRange(spill_fd_, regions_[ri].sources[i].read.offset, kExtent)) {
      return Error("discarding a collected block's spill place");
    }
  }
  return node.Call(
      [&]() -> Status {
        for (const auto& [ri, i] : free) {
          Region& r = regions_[ri];
          if (r.sources[i].write_back) {
            const auto view = node.catalog().Describe(r.mapped.extents[i]);
            if (view && view->preserved && !node.catalog().ForgetPreserved(r.mapped.extents[i])) {
              return Error("forgetting a collected block");
            }
            r.sources[i].write_back = false;
            if (!node.scheduler().SetSource(r.mapped.extents[i], r.sources[i])) {
              return Error("restoring a collected block's initial source");
            }
          }
          r.detached[i] = 0;
          --detached_;
        }
        return {};
      },
      "taking back blocks their holders left");
}

std::expected<catalog::ClaimId, std::string> LiveState::Publish(PagedNode& node,
                                                                std::span<const Range> blocks,
                                                                std::uint32_t count) {
  const PublishPart part{.state = this, .blocks = blocks, .count = count};
  return PublishIn(std::span(&part, 1), node);
}

std::expected<catalog::ClaimId, std::string> LiveState::Publish(
    PagedNode& node, std::span<const Range> blocks, std::uint32_t count, LiveState& also,
    std::span<const Range> also_blocks) {
  if (&also == this) return Error("publishing one state twice");
  const PublishPart parts[2] = {{.state = this, .blocks = blocks, .count = count},
                                {.state = &also, .blocks = also_blocks, .count = count}};
  return PublishIn(parts, node);
}

std::expected<catalog::ClaimId, std::string> LiveState::Publish(
    PagedNode& node, std::span<const PublishPart> parts) {
  return PublishIn(parts, node);
}

std::expected<catalog::ClaimId, std::string> LiveState::PublishIn(
    std::span<const PublishPart> parts, PagedNode& node) {
  for (std::size_t i = 0; i < parts.size(); ++i) {
    if (parts[i].state == nullptr) return Error("publishing a null state");
    for (std::size_t j = i + 1; j < parts.size(); ++j) {
      if (parts[j].state == parts[i].state) return Error("publishing one state twice");
    }
  }
  std::vector<std::pair<LiveState*, At>> at;
  for (const PublishPart& part : parts) {
    if (part.blocks.empty()) continue;
    LiveState* state = part.state;
    if (auto finished = state->FinishPreparation(); !finished) return Error(finished.error());
    if (auto usable = state->Usable(); !usable) return Error(usable.error());
    if (state->owed() || state->verify_rows_ != 0) {
      return Error("publishing state a verify still owes");
    }
    const auto& regions = state->regions_;
    for (const Range& range : part.blocks) {
      if (range.region >= regions.size() || !regions[range.region].growing ||
          range.offset % kExtent != 0 || range.bytes % kExtent != 0 || range.bytes == 0 ||
          range.offset > regions[range.region].bytes ||
          range.bytes > regions[range.region].mapped.extents.size() * kExtent - range.offset) {
        return Error("a published block is not whole extents of a growing region");
      }
      for (std::uint64_t i = range.offset / kExtent; i < (range.offset + range.bytes) / kExtent;
           ++i) {
        if (regions[range.region].used[i] == 0)
          return Error("a published block is not initialized");
        at.emplace_back(state, At{range.region, i});
      }
    }
  }
  if (at.empty()) return Error("publishing no blocks");
  std::vector<ExtentId> ids;
  for (const auto& [state, where] : at) {
    ids.push_back(state->Holding(state->regions_[where.first], where.second));
  }
  catalog::ClaimId claim;
  auto claimed = node.Call(
      [&]() -> Status {
        auto closure = node.catalog().ClosureOfExtents(ids);
        if (!closure) return Error("a published closure");
        auto added = node.catalog().AddClaim(*closure);
        if (!added) return Error(std::format("claiming published blocks: {}", Why(added.error())));
        claim = *added;
        return {};
      },
      "publishing state blocks");
  if (!claimed) return Error(claimed.error());
  for (const auto& [state, where] : at) {
    Region& r = state->regions_[where.first];
    if (!r.aliases[where.second].block.valid()) r.shared[where.second] = 1;
  }
  for (const PublishPart& part : parts) {
    if (part.blocks.empty()) continue;
    LiveState* state = part.state;
    state->sharing_ = true;
    state->share_bound_ = std::max(state->share_bound_, part.count);
    state->InvalidatePlaces();
  }
  return claim;
}

LiveState::Status LiveState::Adopt(PagedNode& node, const Adoption& adoption) {
  LiveState* from = adoption.from;
  if (from == nullptr || from == this) return Error("a fork adopts another branch's state");
  if (auto finished = FinishPreparation(); !finished) return finished;
  if (auto usable = Usable(); !usable) return usable;
  if (auto usable = from->Usable(); !usable)
    return Error(std::format("a fork's source: {}", usable.error()));
  if (from->preparing() || from->owed() || from->verify_rows() != 0) {
    return Error("a fork's source is preparing or owes a verify's restore");
  }
  if (node.InRequest(adoption.stream))
    return Error("a fork runs with no request open on its stream");
  if (regions_.empty() || regions_.size() != from->regions_.size()) {
    return Error("a fork's regions are not its source's");
  }
  for (std::size_t ri = 0; ri < regions_.size(); ++ri) {
    const Region& r = regions_[ri];
    const Region& f = from->regions_[ri];
    // A snapshot pack may use the last block's padding. Only explicit
    // packed copies translate offsets, checked against each side below.
    const bool packed =
        (snapshot_pack() || from->snapshot_pack()) && !adoption.from_offsets.empty();
    if (!r.growing || !f.growing || (!packed && r.bytes != f.bytes) ||
        r.mapped.extents.size() != f.mapped.extents.size()) {
      return Error("a fork's regions are not its source's");
    }
  }
  if (!extents().empty() || !kept_extents().empty() ||
      (!adoption.beside_detached && has_detached())) {
    return Error("a fork adopts into an empty branch");
  }
  if (!adoption.from_offsets.empty() && adoption.from_offsets.size() != adoption.copies.size()) {
    return Error("a fork names one source offset per copy, or none");
  }
  // Each copy's source (R5b3): `from` unless named, every other laid out
  // as `from` and as usable.
  if (!adoption.sources.empty() && adoption.sources.size() != adoption.copies.size()) {
    return Error("a fork names one source per copy, or none");
  }
  if (!adoption.sources.empty() && !adoption.entry.valid()) {
    return Error("a fork names its copies' sources only from an entry");
  }
  const auto source_of = [&](std::size_t k) -> LiveState* {
    return adoption.sources.empty() || adoption.sources[k] == nullptr ? from : adoption.sources[k];
  };
  for (LiveState* const other : adoption.sources) {
    if (other == nullptr || other == from) continue;
    if (other == this) return Error("a fork copies from another branch's state");
    if (auto usable = other->Usable(); !usable) {
      return Error(std::format("a fork's copy source: {}", usable.error()));
    }
    if (other->preparing() || other->owed() || other->verify_rows() != 0) {
      return Error("a fork's copy source is preparing or owes a verify's restore");
    }
    if (other->regions_.size() != regions_.size()) {
      return Error("a fork's copy source is not laid out as its branch");
    }
    for (std::size_t ri = 0; ri < regions_.size(); ++ri) {
      const Region& o = other->regions_[ri];
      if (!o.growing || o.bytes != regions_[ri].bytes ||
          o.mapped.extents.size() != regions_[ri].mapped.extents.size()) {
        return Error("a fork's copy source is not laid out as its branch");
      }
    }
  }
  // The fork's extents: shared (mapped), private (grown), and the source
  // extents its copies read.
  const auto inside = [](const Region& r, const Range& range) {
    return range.offset <= r.bytes && range.bytes <= r.bytes - range.offset;
  };
  const auto each = [](const Range& range, auto&& f) {
    if (range.bytes == 0) return;
    for (std::uint64_t i = range.offset / kExtent; i <= (range.offset + range.bytes - 1) / kExtent;
         ++i) {
      f(static_cast<std::size_t>(i));
    }
  };
  std::vector<At> shared;
  for (const Range& range : adoption.shared) {
    if (range.region >= regions_.size() || range.offset % kExtent != 0 ||
        range.bytes % kExtent != 0 ||
        range.offset > regions_[range.region].mapped.extents.size() * kExtent ||
        range.bytes > (regions_[range.region].mapped.extents.size() * kExtent) - range.offset) {
      return Error("a fork's shared blocks are not whole extents of a region");
    }
    each(range, [&](std::size_t i) { shared.emplace_back(range.region, i); });
  }
  std::ranges::sort(shared);
  const auto [dup, dup_end] = std::ranges::unique(shared);
  shared.erase(dup, dup_end);
  std::vector<At> fresh;
  for (const Range& range : adoption.used) {
    if (range.region >= regions_.size() || !inside(regions_[range.region], range)) {
      return Error("a fork's private range is outside its layout");
    }
    bool free = true;
    each(range, [&](std::size_t i) {
      free = free && regions_[range.region].detached[i] == 0;
      fresh.emplace_back(range.region, i);
    });
    if (!free) return Error("a fork's private range is a block left to its holders");
  }
  std::ranges::sort(fresh);
  // From an entry, a copy may read an extent its source branch left to
  // the entry's claim (detached, still at its home place: R5b2b).
  const bool entry_fork = adoption.entry.valid();
  // (source, region, extent) of every extent a copy reads.
  using Read = std::pair<LiveState*, At>;
  std::vector<Read> reads;
  for (std::size_t k = 0; k < adoption.copies.size(); ++k) {
    const Range& range = adoption.copies[k];
    if (range.region >= regions_.size() || !inside(regions_[range.region], range)) {
      return Error("a fork's copy is outside its layout");
    }
    LiveState* const source = source_of(k);
    // Where it is read: at its own offset, or its source's packed one.
    const Range read{
        .region = range.region,
        .offset = adoption.from_offsets.empty() ? range.offset : adoption.from_offsets[k],
        .bytes = range.bytes};
    if (!inside(source->regions_[range.region], read)) {
      return Error("a fork's copy reads outside its source's layout");
    }
    bool ok = true;
    each(range,
         [&](std::size_t i) { ok = ok && std::ranges::binary_search(fresh, At{range.region, i}); });
    each(read, [&](std::size_t i) {
      const Region& f = source->regions_[range.region];
      ok = ok && (f.used[i] != 0 || (entry_fork && f.detached[i] != 0));
      reads.emplace_back(source, At{range.region, i});
    });
    if (!ok) return Error("a fork's copy reads or writes no initialized private extent");
  }
  std::ranges::sort(reads);
  const auto [read_dup, read_end] = std::ranges::unique(reads);
  reads.erase(read_dup, read_end);
  if (entry_fork && !adoption.blocks.empty() && adoption.blocks.size() != shared.size()) {
    return Error("an entry's fork names one block per shared extent");
  }
  const bool named = entry_fork && !adoption.blocks.empty();
  for (const At& at : shared) {
    if ((!named && from->regions_[at.first].used[at.second] == 0) ||
        std::ranges::binary_search(fresh, at)) {
      return Error("a fork's shared block is not its source's, or is also private");
    }
  }
  std::vector<ExtentId> blocks;
  if (named) {
    blocks.assign(adoption.blocks.begin(), adoption.blocks.end());
  } else {
    for (const auto& [ri, i] : shared) blocks.push_back(from->Holding(from->regions_[ri], i));
  }
  std::vector<ExtentId> sources;
  for (const auto& [source, at] : reads) {
    sources.push_back(source->Holding(source->regions_[at.first], at.second));
  }

  // 1. One catalog transaction: the lookup's generations, a lease on the
  // blocks and the copies' sources, and a place per block.
  InvalidatePlaces();
  catalog::LeaseId lease;
  std::vector<catalog::PlaceId> places(blocks.size());
  std::vector<std::pair<providers::ReservationId, Bytes>> homes(blocks.size());
  std::vector<std::uint64_t> home_addresses(blocks.size());
  std::size_t alias_class = 0;
  auto& catalog = node.catalog();
  auto looked = node.Call(
      [&]() -> Status {
        std::vector<ExtentId> all = blocks;
        all.insert(all.end(), sources.begin(), sources.end());
        auto closure = catalog.ClosureOfExtents(all);
        if (!closure) return Error("a fork's closure");
        std::vector<std::uint64_t> generations(blocks.size());
        std::optional<catalog::Closure> entry;
        if (adoption.entry.valid()) {
          auto claimed = catalog.ClaimClosure(adoption.entry);
          if (!claimed) return Error("the adopted entry is gone (a miss)");
          entry = std::move(*claimed);
        }
        // A copy from an entry reads an extent the entry claims (its
        // private part: committed rows below its count, which no later
        // write of its branch reaches) only at the contents it sealed; a
        // detached one only if the entry claims it. Any other is the
        // source branch's live state, the caller's to vouch for.
        if (entry) {
          for (std::size_t k = 0; k < reads.size(); ++k) {
            const auto& [owner, at] = reads[k];
            const ExtentId source = sources[k];
            const auto found = std::ranges::lower_bound(entry->extents, source, {},
                                                        [](const auto& e) { return e.first; });
            const bool claimed = found != entry->extents.end() && found->first == source;
            const auto view = catalog.Describe(source);
            // Named sources read the claim's extents alone.
            if ((!claimed &&
                 (!adoption.sources.empty() || owner->regions_[at.first].used[at.second] == 0)) ||
                (claimed && (!view || view->content_generation != found->second))) {
              return Error("a fork's copy reads state that is not the adopted entry's");
            }
          }
        }
        for (std::size_t k = 0; k < blocks.size(); ++k) {
          const auto view = catalog.Describe(blocks[k]);
          if (!view) return Error("a fork's block is gone");
          generations[k] = view->content_generation;
          if (entry) {
            // Only the entry's exact chain: blocks of another history with
            // the same tokens are other extents (never mixed).
            const auto found = std::ranges::lower_bound(entry->extents, blocks[k], {},
                                                        [](const auto& e) { return e.first; });
            if (found == entry->extents.end() || found->first != blocks[k] || view->lineage == 0) {
              return Error("a fork's block is not the adopted entry's");
            }
            generations[k] = found->second;
          }
          for (auto& [id, generation] : closure->extents) {
            if (id == blocks[k]) generation = generations[k];
          }
          // The place's own extent is free: nothing mapped there.
          const auto& [ri, i] = shared[k];
          const auto own = catalog.Describe(regions_[ri].mapped.extents[i]);
          if (!own || own->state != catalog::ExtentState::kNonresident) {
            return Error("a fork's place is not free");
          }
          const sc::PageSource* source = node.scheduler().SourceOf(blocks[k]);
          if (source == nullptr || !source->backing)
            return Error("a fork's block has no home place");
          homes[k] = {source->backing->reservation, source->backing->offset};
          alias_class = source->backing->allocation_class;  // the node's one device class
          home_addresses[k] = source->destination;
        }
        auto leased = catalog.AcquireLease(*closure);
        if (!leased) {
          return Error(
              std::format("a fork's blocks changed since the lookup: {}", Why(leased.error())));
        }
        lease = *leased;
        for (std::size_t k = 0; k < blocks.size(); ++k) {
          auto place = catalog.AddPlace(lease, blocks[k], generations[k]);
          if (!place) {
            for (std::size_t j = 0; j < k; ++j) (void)catalog.RemovePlace(places[j]);
            (void)catalog.ReleaseLease(lease);
            lease = {};
            return Error(std::format("a fork's place: {}", Why(place.error())));
          }
          places[k] = *place;
        }
        // The owner's guard checks these in the catalog from now on (an
        // entry's block held elsewhere is no extent of `from`'s).
        bool from_marked = false;
        for (std::size_t k = 0; k < shared.size(); ++k) {
          const auto& [ri, i] = shared[k];
          Region& f = from->regions_[ri];
          if (!f.aliases[i].block.valid() && f.mapped.extents[i] == blocks[k] && f.used[i] != 0) {
            f.shared[i] = 1;
            from_marked = true;
          }
        }
        if (!shared.empty()) {  // nothing mapped, nothing for a guard
          if (from_marked) {
            from->sharing_ = true;
            from->share_bound_ = std::max(from->share_bound_, adoption.count);
          }
          sharing_ = true;
          share_bound_ = std::max(share_bound_, adoption.count);
        }
        from->InvalidatePlaces();
        for (LiveState* const other : adoption.sources) {
          if (other != nullptr) other->InvalidatePlaces();
        }
        return {};
      },
      "adopting shared state blocks");
  if (!looked) return looked;
  const auto end_lease = [&] {
    return node.Call(
        [&]() -> Status {
          if (!catalog.ReleaseLease(lease)) return Error("ending a fork's lease");
          return {};
        },
        "ending a fork's lease");
  };
  // Clears what was adopted, in reverse; the lease ends last.
  const auto unwind = [&](std::string why) -> Status {
    auto discarded = DiscardGrowingState(node);
    auto ended = end_lease();
    if (!discarded) why += std::format("; unwinding it: {}", discarded.error());
    if (!ended) why += std::format("; {}", ended.error());
    return Error(std::move(why));
  };

  // 2. The VMM lane maps every block of a region at its place in one
  // command (scattered places in runs): one wait on the lane, which may be
  // refilling its handle reserve between commands.
  std::vector<std::size_t> unrecorded;  // places of blocks never mapped
  for (std::size_t b = 0; b < shared.size();) {
    std::size_t e = b + 1;
    while (e < shared.size() && shared[e].first == shared[b].first) ++e;
    Region& r = regions_[shared[b].first];
    std::vector<Bytes> at;
    at.reserve(e - b);
    for (std::size_t k = b; k < e; ++k) at.push_back(Bytes(shared[k].second * kExtent));
    auto result = std::make_shared<sc::RegionResult>();
    auto mapped = node.Alias({.kind = sc::RegionWork::Kind::kAlias,
                              .size = Bytes((e - b) * kExtent),
                              .extent_size = Bytes(kExtent),
                              .offset = at.front(),
                              .allocation_class = alias_class,
                              .reservation = r.mapped.reservation,
                              .result = result,
                              .sources = std::vector<std::pair<providers::ReservationId, Bytes>>(
                                  homes.begin() + static_cast<std::ptrdiff_t>(b),
                                  homes.begin() + static_cast<std::ptrdiff_t>(e)),
                              .places = std::move(at)},
                             "mapping shared state blocks");
    if (!mapped && result->outcome != sc::RegionResult::Outcome::kUnknown) {
      // Nothing of this region's blocks was mapped: their places, and the
      // later regions', map nothing.
      for (std::size_t k = b; k < shared.size(); ++k) unrecorded.push_back(k);
      auto removed = node.Call(
          [&]() -> Status {
            for (const std::size_t k : unrecorded) {
              if (!catalog.RemovePlace(places[k])) return Error("removing a place never mapped");
            }
            return {};
          },
          "removing places never mapped");
      if (!removed) {
        Quarantine();
        (void)end_lease();
        return removed;
      }
      return unwind(mapped.error());
    }
    for (std::size_t k = b; k < e; ++k) {
      const auto& [ri, i] = shared[k];
      regions_[ri].aliases[i] = {
          .block = blocks[k], .place = places[k], .home = home_addresses[k], .unknown = !mapped};
      regions_[ri].used[i] = 1;
    }
    if (!mapped) {
      // Unknown: these places stay, and the later regions' never map.
      Quarantine();
      for (std::size_t k = e; k < shared.size(); ++k) unrecorded.push_back(k);
      (void)node.Call(
          [&]() -> Status {
            for (const std::size_t k : unrecorded) (void)catalog.RemovePlace(places[k]);
            return {};
          },
          "removing places never mapped");
      (void)end_lease();
      return Error(mapped.error());
    }
    b = e;
  }

  // 3. Fresh private extents, zeroed whole (Use's zero source).
  if (!adoption.used.empty()) {
    if (auto grown = Use(node, adoption.used, nullptr, adoption.over_budget); !grown) {
      return unwind(grown.error());
    }
  }

  // 4. The copies, on the job's stream; the lease stays until they retire.
  if (!adoption.copies.empty()) {
    catalog::Closure fence;
    auto described = node.Call(
        [&]() -> Status {
          std::vector<ExtentId> all = extents();
          all.insert(all.end(), sources.begin(), sources.end());
          auto closure = catalog.ClosureOfExtents(all);
          if (!closure) return Error("a fork's copy closure");
          fence = std::move(*closure);
          return {};
        },
        "describing a fork's copies");
    if (!described) return unwind(described.error());
    std::vector<std::pair<std::uint64_t, std::uint64_t>> moves;  // (from, to)
    std::vector<std::uint64_t> lengths;
    for (std::size_t k = 0; k < adoption.copies.size(); ++k) {
      const Range& range = adoption.copies[k];
      if (range.bytes == 0) continue;
      const std::uint64_t from_offset =
          adoption.from_offsets.empty() ? range.offset : adoption.from_offsets[k];
      moves.emplace_back(source_of(k)->base(range.region) + from_offset,
                         base(range.region) + range.offset);
      lengths.push_back(range.bytes);
    }
    JobReport report;
    auto copied = node.Job(
        fence,
        [&](providers::NativeStream native) {
          for (std::size_t k = 0; k < moves.size(); ++k) {
            if (!providers::CopyAsync(native, Pointer(moves[k].second), Pointer(moves[k].first),
                                      lengths[k], providers::CopyKind::kDeviceToDevice)
                     .ok()) {
              return sc::JobResult::kUnknown;
            }
          }
          return sc::JobResult::kQueued;
        },
        "copying a fork's private state", adoption.stream, {}, &report);
    if (!copied) {
      // A job with no request open (RunProgram) reports a submitted job
      // whose end was never seen as kNotSubmitted, not kUnproven: what
      // proves the copies ended is their retirement, or a callback that
      // queued nothing.
      const bool ended = report.retirement == JobReport::Retirement::kRetired ||
                         !report.callback_result.has_value() ||
                         *report.callback_result == sc::JobResult::kNotStarted;
      if (!ended) {
        // The copies may still run: nothing is unmapped or discarded until
        // a fence proves them ended (the job's own lease holds what they
        // touch); Clear then clears it.
        Quarantine();
        (void)end_lease();
        return copied;
      }
      return unwind(copied.error());
    }
  }
  return end_lease();
}

LiveState::Status LiveState::Promote(PagedNode& node, std::uint32_t stream, std::span<const At> at,
                                     SpillTrack* track) {
  if (at.empty()) return {};
  if (node.InRequest(stream)) return Error("copy on write runs with no request open on its stream");
  std::vector<ExtentId> blocks;
  std::vector<ExtentId> own;
  std::vector<Range> ranges;
  std::vector<std::pair<std::uint64_t, std::uint64_t>> moves;  // (home, here)
  for (const auto& [ri, i] : at) {
    const Region& r = regions_[ri];
    if (!r.aliases[i].block.valid() || r.aliases[i].unknown) {
      return Error("copy on write of an extent no known place maps");
    }
    blocks.push_back(r.aliases[i].block);
    own.push_back(r.mapped.extents[i]);
    ranges.push_back({.region = ri, .offset = i * kExtent, .bytes = kExtent});
    moves.emplace_back(r.aliases[i].home, r.mapped.base + (i * kExtent));
  }
  // The blocks stay resident at their home places through the copy: a
  // lease from before their places here are unmapped.
  catalog::LeaseId lease;
  auto& catalog = node.catalog();
  auto leased = node.Call(
      [&]() -> Status {
        auto closure = catalog.ClosureOfExtents(blocks);
        if (!closure) return Error("a copy on write's blocks");
        auto held = catalog.AcquireLease(*closure);
        if (!held)
          return Error(std::format("leasing a copy on write's blocks: {}", Why(held.error())));
        lease = *held;
        return {};
      },
      "leasing blocks to copy on write");
  if (!leased) return leased;
  const auto end_lease = [&] {
    (void)node.Call(
        [&]() -> Status {
          (void)catalog.ReleaseLease(lease);
          return {};
        },
        "ending a copy on write's lease");
  };
  if (auto dropped = DropAliases(node, at); !dropped) {
    end_lease();
    return dropped;
  }
  // From here the extents hold nothing until the copy lands: a failure
  // leaves the state quarantined until Clear (and a slot holding nothing
  // but its positions is discarded, never kept: SlotLifecycle's recovery).
  if (auto grown = Use(node, ranges); !grown) {
    Quarantine();
    end_lease();
    return Error(grown.error());
  }
  catalog::Closure fence;
  auto described = node.Call(
      [&]() -> Status {
        std::vector<ExtentId> all = own;
        all.insert(all.end(), blocks.begin(), blocks.end());
        auto closure = catalog.ClosureOfExtents(all);
        if (!closure) return Error("a copy on write's closure");
        fence = std::move(*closure);
        return {};
      },
      "describing a copy on write");
  if (!described) {
    Quarantine();
    end_lease();
    return described;
  }
  auto copied = node.Job(
      fence,
      [&](providers::NativeStream native) {
        for (const auto& [home, here] : moves) {
          if (!providers::CopyAsync(native, Pointer(here), Pointer(home), kExtent,
                                    providers::CopyKind::kDeviceToDevice)
                   .ok()) {
            return sc::JobResult::kUnknown;
          }
        }
        return sc::JobResult::kQueued;
      },
      "copying shared state blocks on write", stream);
  end_lease();
  if (!copied) {
    Quarantine();
    return copied;
  }
  if (track != nullptr) track->Wrote(ranges);
  InvalidatePlaces();
  return {};
}

LiveState::Status LiveState::RefuseHeld(PagedNode& node, std::span<const At> at,
                                        std::uint32_t stream) {
  if (at.empty()) return {};
  // The request open on the stream (the writer's) holds one lease, counted
  // only where its closure holds the extent: the driver's books, read here
  // with no catalog lookup; any other lease is another holder's.
  std::vector<std::uint8_t> own(at.size(), 0);
  for (std::size_t k = 0; k < at.size(); ++k) {
    own[k] = node.RequestLeases(stream, regions_[at[k].first].mapped.extents[at[k].second]) ? 1 : 0;
  }
  std::string refused;
  auto checked = node.Call(
      [&]() -> Status {
        for (std::size_t k = 0; k < at.size(); ++k) {
          const auto [ri, i] = at[k];
          const auto view = node.catalog().Describe(regions_[ri].mapped.extents[i]);
          if (!view) return Error("a guarded extent is gone");
          if (view->places != 0 || view->claims != 0 || view->registrations != 0 ||
              view->leases > own[k]) {
            refused = std::format(
                "a write would change state block {} in place while {} claims, {} places and "
                "{} other leases hold it (D-146: fork the writer to a fresh region)",
                regions_[ri].mapped.extents[i].ToString(), view->claims, view->places,
                view->leases - std::min<std::uint32_t>(view->leases, own[k]));
            return {};
          }
          regions_[ri].shared[i] = 0;  // its holders all ended: the writer's alone
        }
        return {};
      },
      "guarding writes to shared state");
  if (!checked) return checked;
  if (!refused.empty()) return Error(refused);
  return {};
}

std::expected<bool, std::string> LiveState::Guard(PagedNode& node, std::span<const Range> writes,
                                                  std::uint32_t stream) {
  if (auto usable = Usable(); !usable) return Error(usable.error());
  ++guard_scans_;
  std::vector<At> promote;
  std::vector<At> check;
  for (const Range& range : writes) {
    if (range.region >= regions_.size() || range.offset > regions_[range.region].bytes ||
        range.bytes > regions_[range.region].bytes - range.offset) {
      return Error("a guarded write is outside its layout");
    }
    if (range.bytes == 0) continue;
    const Region& r = regions_[range.region];
    for (std::uint64_t i = range.offset / kExtent; i <= (range.offset + range.bytes - 1) / kExtent;
         ++i) {
      if (r.used[i] == 0) continue;
      if (r.aliases[i].block.valid()) {
        promote.emplace_back(range.region, i);
      } else if (r.shared[i] != 0) {
        check.emplace_back(range.region, i);
      }
    }
  }
  std::ranges::sort(promote);
  promote.erase(std::ranges::unique(promote).begin(), promote.end());
  if (auto alone = RefuseHeld(node, check, stream); !alone) return Error(alone.error());
  if (promote.empty()) return false;
  if (auto promoted = Promote(node, stream, promote, nullptr); !promoted) {
    return Error(promoted.error());
  }
  return true;
}

std::vector<ExtentId> LiveState::mapped_blocks() const {
  std::vector<ExtentId> out;
  for (const Region& r : regions_) {
    for (const auto& alias : r.aliases) {
      if (alias.block.valid()) out.push_back(alias.block);
    }
  }
  return out;
}

LiveState::Status LiveState::Unshare(PagedNode& node, std::uint32_t stream, SpillTrack* track) {
  if (auto usable = Usable(); !usable) return usable;
  std::vector<At> all;
  for (std::size_t ri = 0; ri < regions_.size(); ++ri) {
    for (std::size_t i = 0; i < regions_[ri].aliases.size(); ++i) {
      if (regions_[ri].aliases[i].block.valid()) all.emplace_back(ri, i);
    }
  }
  return Promote(node, stream, all, track);
}

LiveState::Status LiveState::LeaveShared(PagedNode& node, std::vector<ExtentId>& written,
                                         std::vector<ExtentId>& unchanged,
                                         std::vector<Range>& left) const {
  // Only Publish and Adopt make holders of an own extent, and they mark it.
  const bool hinted = std::ranges::any_of(
      regions_, [](const Region& r) { return std::ranges::find(r.shared, 1) != r.shared.end(); });
  if ((written.empty() && unchanged.empty()) || (!hinted && !aliased())) return {};
  for (const auto* list : {&written, &unchanged}) {
    if (std::ranges::any_of(*list, [&](ExtentId id) { return Maps(id); })) {
      return Error("a spill of a branch that maps shared blocks follows its Unshare");
    }
  }
  // A claim or a place, as Detach and CheckResidency count holders: never
  // a lease, since the spilling slot's own held request (SlotLifecycle's
  // cohort) still leases all of its state here, and another branch leases
  // a block only where it maps it.
  std::vector<ExtentId> unsaved;
  auto checked = node.Call(
      [&]() -> Status {
        auto& catalog = node.catalog();
        std::erase_if(unchanged, [&](ExtentId id) {
          const auto view = catalog.Describe(id);
          return view && (view->places != 0 || view->claims != 0);
        });
        std::erase_if(written, [&](ExtentId id) {
          const auto view = catalog.Describe(id);
          if (!view || (view->places == 0 && view->claims == 0)) return false;
          // Its place saved an older generation the catalog still calls
          // current (a write in place bumps none): no eviction may trust it.
          if (view->state == catalog::ExtentState::kResident) (void)catalog.ForgetSaved(id);
          unsaved.push_back(id);
          return true;
        });
        return {};
      },
      "leaving shared state blocks to their holders");
  if (!checked) return checked;
  std::ranges::sort(unsaved);
  for (std::size_t ri = 0; ri < regions_.size() && !unsaved.empty(); ++ri) {
    const Region& r = regions_[ri];
    for (std::size_t i = 0; i < r.mapped.extents.size(); ++i) {
      if (std::ranges::binary_search(unsaved, r.mapped.extents[i])) {
        left.push_back({.region = ri, .offset = i * kExtent, .bytes = kExtent});
      }
    }
  }
  return {};
}

std::expected<LiveState::SpillSizes, std::string> LiveState::SizeSpill(
    PagedNode& node, std::span<const ExtentId> written, std::span<const ExtentId> unchanged,
    std::span<const catalog::ClaimId> own) const {
  SpillSizes out;
  // The blocks mapped from other branches, wherever the split puts them (a
  // split from a file skips them; a whole one lists them): the spill's
  // Unshare first copies each into its own extent, marked written. Sorted
  // once, so sizing a large state stays O(n log n) on the scheduler.
  std::vector<ExtentId> mapped;
  for (const Region& r : regions_) {
    for (std::size_t i = 0; i < r.mapped.extents.size(); ++i) {
      if (r.used[i] != 0 && r.aliases[i].block.valid()) mapped.push_back(r.aliases[i].block);
    }
  }
  std::ranges::sort(mapped);
  out.file = extents().size() * kExtent;
  if (written.empty() && unchanged.empty() && mapped.empty()) return out;
  auto sized = node.Call(
      [&]() -> Status {
        const catalog::Catalog& catalog = node.catalog();
        // How many of the spilling branch's own entries claim each block:
        // those claims drop before the spill, so they keep nothing.
        std::map<ExtentId, std::uint32_t> mine;
        for (const catalog::ClaimId claim : own) {
          const auto closure = catalog.ClaimClosure(claim);
          if (!closure) continue;  // ended meanwhile: it holds nothing
          for (const auto& [extent, generation] : closure->extents) {
            (void)generation;
            ++mine[extent];
          }
        }
        for (const ExtentId id : mapped) {
          const auto view = catalog.Describe(id);
          if (!view) continue;
          out.restores += view->descriptor.size.value();
          if (view->state == catalog::ExtentState::kResident) {
            out.writes += view->descriptor.size.value();
          }
        }
        const auto add = [&](ExtentId id, bool write) {
          if (std::ranges::binary_search(mapped, id)) return;  // counted above
          const auto view = catalog.Describe(id);
          if (!view) return;
          const std::uint64_t bytes = view->descriptor.size.value();
          if (view->state != catalog::ExtentState::kResident) {
            out.restores += bytes;  // read back, never written or freed here
            return;
          }
          const auto at = mine.find(id);
          const std::uint32_t claims = at == mine.end() ? 0 : at->second;
          if (view->places != 0 || view->claims > claims) return;  // left to its holders
          if (write) out.writes += bytes;
          out.frees += bytes;
          out.restores += bytes;
        };
        for (const ExtentId id : written) add(id, true);
        for (const ExtentId id : unchanged) add(id, false);
        return {};
      },
      "sizing a spill by its blocks");
  if (!sized) return std::unexpected(sized.error());
  return out;
}

LiveState::Status LiveState::SwapRegions(LiveState& other) {
  if (&other == this) return Error("a region moves between two states");
  for (const LiveState* state :
       {static_cast<const LiveState*>(this), static_cast<const LiveState*>(&other)}) {
    if (state->preparing() || state->owed() || state->verify_rows_ != 0) {
      return Error("a region moves only between settled states");
    }
  }
  if (regions_.size() != other.regions_.size()) return Error("a region moves to another layout");
  for (std::size_t ri = 0; ri < regions_.size(); ++ri) {
    if (regions_[ri].bytes != other.regions_[ri].bytes ||
        regions_[ri].growing != other.regions_[ri].growing) {
      return Error("a region moves to another layout");
    }
  }
  InvalidatePlaces();
  other.InvalidatePlaces();
  // The region's own: its extents and books, its spill file, whether its
  // contents are usable. The object's own stay (snapshot, commit, name).
  std::swap(regions_, other.regions_);
  std::swap(spill_fd_, other.spill_fd_);
  std::swap(spill_identity_, other.spill_identity_);
  std::swap(spill_note_, other.spill_note_);
  std::swap(sharing_, other.sharing_);
  std::swap(share_bound_, other.share_bound_);
  std::swap(detached_, other.detached_);
  std::swap(zeroed_, other.zeroed_);
  std::swap(quarantined_, other.quarantined_);
  return {};
}

namespace {
std::string MovingName(const LiveState::SpillPlace& place) { return place.name + ".moving"; }
}  // namespace

LiveState::Status LiveState::ReplaceSpill(PagedNode& node, const SpillPlace& place, bool rename) {
  if (spill_fd_ < 0) return Error("replacing a spill file never registered");
  if (place.dir < 0) return Error("only a named spill file is replaced");
  if (preparing() || !extents().empty() || !kept_extents().empty() || !detached_extents().empty()) {
    return Error("only an empty state's spill file is replaced");
  }
  // The new file is made under a temporary name and renamed over the
  // name only once it is registered: until then the name's file (the
  // region it leaves keeps it, kept across a restart, D-105) is as it was,
  // and stays so whatever fails. Renamed, it is unnamed and still open
  // there (its write-back places keep working).
  const std::string temporary = MovingName(place);
  if (auto removed = platform::RemovePrivate(place.dir, temporary.c_str()); !removed) {
    return Error(std::format("the spill file {}: {}", temporary,
                             std::generic_category().message(removed.error())));
  }
  const int previous = spill_fd_;
  const auto identity = spill_identity_;
  std::string note = std::move(spill_note_);
  spill_fd_ = -1;
  spill_identity_.reset();
  spill_note_.clear();
  // No directory: a name that cannot be given a file fails here, never
  // falls back to an unnamed one.
  const SpillPlace fresh{.directory = {}, .dir = place.dir, .name = temporary, .keep = false};
  if (auto registered = RegisterSpill(node, fresh); !registered) {
    (void)platform::RemovePrivate(place.dir, temporary.c_str());
    // Refused before any source changed: as it was. Otherwise some name
    // the new file: never used again (the caller releases it).
    const bool untouched = std::ranges::all_of(regions_, [previous](const Region& r) {
      return r.sources.size() == r.mapped.extents.size() &&
             std::ranges::all_of(r.sources,
                                 [previous](const auto& s) { return s.read.fd == previous; });
    });
    if (untouched) {
      if (spill_fd_ >= 0) (void)::close(spill_fd_);
      spill_fd_ = previous;
      spill_identity_ = identity;
      spill_note_ = std::move(note);
    } else {
      Quarantine();
      if (spill_fd_ < 0) {
        spill_fd_ = previous;
      } else {
        (void)::close(previous);
      }
    }
    return registered;
  }
  (void)::close(previous);
  if (!rename) return {};
  // Registered, but unnamed if the rename fails: still a free region, the
  // name's file as it was.
  return NameSpill(place);
}

LiveState::Status LiveState::NameSpill(const SpillPlace& place) {
  const std::string temporary = MovingName(place);
  if (auto renamed = platform::RenamePrivate(place.dir, temporary.c_str(), place.name.c_str());
      !renamed) {
    ForgetSpillName(place);
    return Error(std::format("naming the spill file {}: {}", place.name,
                             std::generic_category().message(renamed.error())));
  }
  return {};
}

void LiveState::ForgetSpillName(const SpillPlace& place) {
  (void)platform::RemovePrivate(place.dir, MovingName(place).c_str());
  spill_identity_.reset();
}

LiveState::Status LiveState::ReleaseRegions(PagedNode& node) {
  if (preparing() || owed() || verify_rows_ != 0 || quarantined_ || !extents().empty() ||
      !kept_extents().empty() || has_detached() || aliased()) {
    return Error("only an unused region holder is released");
  }
  InvalidatePlaces();
  for (Region& r : regions_) {
    if (auto released = node.ReleaseState(r.mapped); !released) {
      // Refused before anything was forgotten: as it was. Otherwise it
      // is no longer whole, never used again.
      if (&r != &regions_.front() || r.mapped.extents.empty()) Quarantine();
      return released;
    }
    r.sources.clear();
  }
  regions_.clear();
  if (spill_fd_ >= 0) {
    (void)::close(spill_fd_);  // unnamed: it goes with its last descriptor
    spill_fd_ = -1;
  }
  spill_identity_.reset();
  return {};
}

std::expected<void, std::string> LiveState::CheckAliases(const catalog::Catalog& catalog,
                                                         std::span<const LiveState* const> states) {
  std::map<ExtentId, std::uint32_t> counted;
  for (const LiveState* state : states) {
    for (const Region& r : state->regions_) {
      for (const Alias& alias : r.aliases) {
        if (!alias.block.valid()) continue;
        if (!catalog.HasPlace(alias.place)) {
          return std::unexpected(
              std::format("KV state invariant: {} maps block {} at place {} "
                          "the catalog does not hold",
                          state->model_, alias.block.ToString(), alias.place.ToString()));
        }
        ++counted[alias.block];
      }
    }
  }
  std::size_t seen = 0;
  for (const LiveState* state : states) {
    for (const Region& r : state->regions_) {
      for (std::size_t i = 0; i < r.mapped.extents.size(); ++i) {
        const ExtentId id = r.mapped.extents[i];
        const auto view = catalog.Describe(id);
        if (!view) continue;  // CheckResidency's to report
        // Every holder of an own extent came through Publish or Adopt,
        // which mark it (or a clear left it, detached): an unmarked one
        // the guard would let its owner write in place.
        if (r.shared[i] == 0 && r.detached[i] == 0 &&
            (view->claims != 0 || view->places != 0 || view->registrations != 0)) {
          return std::unexpected(std::format(
              "KV state invariant: block {} of {} has {} claims, {} places and {} "
              "registrations but is not marked shared (its guard would write it in "
              "place)",
              id.ToString(), state->model_, view->claims, view->places, view->registrations));
        }
        const auto found = counted.find(id);
        const std::uint32_t recorded = found != counted.end() ? found->second : 0;
        seen += found != counted.end() ? 1 : 0;
        if (view->places != recorded) {
          return std::unexpected(std::format(
              "KV state invariant: block {} of {} has {} places in the catalog but {} in its "
              "branches (a leaked or lost place)",
              id.ToString(), state->model_, view->places, recorded));
        }
      }
    }
  }
  if (seen != counted.size()) {
    return std::unexpected("KV state invariant: a branch maps a block of no branch here");
  }
  return {};
}

}  // namespace llmp::engine
