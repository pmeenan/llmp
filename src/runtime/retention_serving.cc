// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/retention_serving.h"

#include <algorithm>
#include <functional>
#include <map>
#include <utility>
#include <vector>

namespace llmp::runtime {
namespace {
struct SourceOrder {
  bool operator()(const EntrySource& a, const EntrySource& b) const noexcept {
    return std::less<>{}(a.model, b.model) || (a.model == b.model && a.slot < b.slot);
  }
};
}  // namespace

std::expected<ServingRetention, std::string> ServingRetention::Create(const RetentionBounds& bounds,
                                                                      std::uint64_t retained_cap,
                                                                      std::uint64_t extent_bytes,
                                                                      DropClaim drop) {
  if (extent_bytes == 0) return std::unexpected("retention needs the state extent's size");
  if (!drop) return std::unexpected("retention needs a way to drop claims");
  auto index = RetentionIndex::Create(bounds);
  if (!index) return std::unexpected(index.error());
  auto ledger = ReleaseLedger::Create();
  if (!ledger) return std::unexpected(ledger.error());
  return ServingRetention(std::move(*index), std::move(*ledger), retained_cap, extent_bytes,
                          std::move(drop));
}

std::expected<ServingRetention::Admitted, std::string> ServingRetention::Admit(
    TrackedRequest request, RetentionClock::time_point now) {
  Enqueued enqueued = ledger_.Enqueue(index_, std::move(request), now);
  Ended(enqueued.ended);
  auto admission = ledger_.Admit(index_, enqueued.id, now);
  if (!admission) {
    ledger_.Drop(enqueued.id);
    return std::unexpected(admission.error());
  }
  Admitted out{.id = enqueued.id,
               .lookup = std::move(admission->lookup),
               .handle = std::move(admission->handle),
               .source = std::nullopt};
  if (out.lookup.hit) {
    const auto it = sources_.find(out.lookup.hit->entry);
    if (it != sources_.end()) {
      out.source = it->second.branch;
      // A claim its branch's spill or write-back dropped names nothing
      // now: the hit's state is its branch's alone (the index keeps the
      // handle it was published with).
      if (it->second.claim == 0) out.lookup.hit->state = 0;
    }
    if (out.lookup.hit->continues) ++continued_;
  }
  return out;
}

bool ServingRetention::Fits(std::span<const std::uint64_t> extents) const {
  // Distinct extents not claimed yet (a claim's closure lists each once;
  // sorted here so a long context's thousands of extents stay O(n log n)).
  std::vector<std::uint64_t> distinct(extents.begin(), extents.end());
  std::ranges::sort(distinct);
  distinct.erase(std::ranges::unique(distinct).begin(), distinct.end());
  const auto added = static_cast<std::uint64_t>(std::ranges::count_if(
      distinct, [&](std::uint64_t extent) { return !claimed_.contains(extent); }));
  const std::uint64_t held = claimed_.size() * extent_bytes_;
  return held <= retained_cap_ && added <= (retained_cap_ - held) / extent_bytes_;
}

std::expected<Retirement, std::string> ServingRetention::Retire(
    RequestId id, std::optional<Continuation> continuation, EntrySource source,
    PublishedBlocks blocks, RetentionClock::time_point now) {
  const auto unclaimed = [&] {
    if (blocks.claim != 0) drop_(blocks.claim);
    blocks.claim = 0;
  };
  // Only a publication the ledger would make counts as refused by the cap
  // (a final, non-retaining or released request publishes nothing anyway).
  if (continuation && ledger_.Publishes(id) && !Fits(blocks.extents)) {
    ++refused_;
    continuation.reset();
  }
  if (continuation) continuation->publication.state = blocks.claim;
  auto retired = ledger_.Retire(index_, id, continuation, now);
  if (!retired) {
    unclaimed();
    return retired;
  }
  Ended(retired->ended);
  if (!retired->entry) {
    unclaimed();
    return retired;
  }
  ++published_;
  for (const std::uint64_t extent : blocks.extents) ++claimed_[extent];
  sources_.emplace(*retired->entry, Source{.branch = source,
                                           .claim = blocks.claim,
                                           .extents = std::move(blocks.extents),
                                           .snapshots = std::move(blocks.snapshots)});
  return retired;
}

void ServingRetention::Park(Parked parked, std::weak_ptr<const void> owner) {
  DropDeadParked();
  parked_.push_back({.parked = std::move(parked), .owner = std::move(owner)});
}

std::optional<ServingRetention::Parked> ServingRetention::Unpark(const void* owner) {
  DropDeadParked();
  // A live owner's address is unique (a dead one's record went above).
  const auto it = std::ranges::find_if(
      parked_, [&](const ParkedRecord& record) { return record.owner.lock().get() == owner; });
  if (it == parked_.end()) return std::nullopt;
  Parked out = std::move(it->parked);
  parked_.erase(it);
  return out;
}

void ServingRetention::DropDeadParked() {
  std::erase_if(parked_, [&](const ParkedRecord& record) {
    if (!record.owner.expired()) return false;
    ledger_.Drop(record.parked.id);
    return true;
  });
}

void ServingRetention::Unclaim(Source& source) {
  if (source.claim != 0) drop_(std::exchange(source.claim, 0));
  for (const std::uint64_t extent : source.extents) {
    const auto it = claimed_.find(extent);
    if (it != claimed_.end() && --it->second == 0) claimed_.erase(it);
  }
  source.extents.clear();
}

void ServingRetention::Ended(std::span<const EndedEntry> ended) {
  for (const EndedEntry& entry : ended) {
    const auto it = sources_.find(entry.id);
    if (it == sources_.end()) continue;
    Unclaim(it->second);
    sources_.erase(it);
  }
}

void ServingRetention::Changed(EntrySource source, SourceChange change) {
  std::vector<EndedEntry> lost;
  for (auto& [id, entry] : sources_) {
    if (entry.branch != source) continue;
    Unclaim(entry);
    if (change != SourceChange::kSpilled) {
      const MissReason reason =
          change == SourceChange::kRefused ? MissReason::kWriteBudget : MissReason::kEvicted;
      if (auto ended = index_.End(id, reason)) lost.push_back(*ended);
    }
  }
  Ended(lost);
}

void ServingRetention::Verify(const Backings& held) {
  std::vector<EndedEntry> gone;
  std::map<EntrySource, std::vector<SnapshotBacking>, SourceOrder> current;
  for (auto& [id, entry] : sources_) {
    if (entry.snapshots.empty()) continue;
    auto [at, fresh] = current.try_emplace(entry.branch);
    if (fresh) {
      at->second = held(entry.branch);
      std::ranges::sort(at->second);
    }
    const bool backed = std::ranges::all_of(entry.snapshots, [&](const SnapshotBacking& s) {
      return std::ranges::binary_search(at->second, s);
    });
    if (backed) continue;
    Unclaim(entry);
    if (auto ended = index_.End(id, MissReason::kEvicted)) gone.push_back(*ended);
  }
  Ended(gone);
}

void ServingRetention::Close(std::string_view scope, std::string_view handle,
                             RetentionClock::time_point now) {
  Ended(ledger_.Close(index_, scope, handle, now));
}

void ServingRetention::ReleaseClaims() {
  for (auto& [id, source] : sources_) Unclaim(source);
}

void ServingRetention::Sweep(RetentionClock::time_point now) {
  DropDeadParked();
  Ended(index_.Sweep(now));
}

std::optional<EntrySource> ServingRetention::SourceOf(EntryId entry) const {
  const auto it = sources_.find(entry);
  if (it == sources_.end()) return std::nullopt;
  return it->second.branch;
}

ServingRetentionStats ServingRetention::Stats() const {
  return {.index = index_.Stats(),
          .published = published_,
          .refused = refused_,
          .continued = continued_,
          .retained_bytes = claimed_.size() * extent_bytes_};
}

}  // namespace llmp::runtime
