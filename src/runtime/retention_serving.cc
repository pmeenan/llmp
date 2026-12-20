// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/retention_serving.h"

#include <algorithm>
#include <functional>
#include <limits>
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

void ServingRetention::Track(ArrivingRequest request, std::weak_ptr<const void> owner,
                             RetentionClock::time_point now) {
  DropDead();
  Enqueued arrived = ledger_.Arrive(index_, std::move(request), now);
  Ended(arrived.ended);
  waiting_.push_back(
      {.parked = {.id = arrived.id, .handle = std::nullopt}, .admitted = false, .owner = owner});
}

std::expected<ServingRetention::Admitted, std::string> ServingRetention::Admit(
    TrackedRequest request, const void* arrived, RetentionClock::time_point now) {
  DropDead();
  RequestId id = 0;
  if (const auto it = arrived != nullptr ? Find(arrived, false) : waiting_.end();
      it != waiting_.end()) {
    id = it->parked.id;
    waiting_.erase(it);
    if (auto rendered = ledger_.Render(id, std::move(request.domain), std::move(request.tokens));
        !rendered) {
      ledger_.Drop(id);
      return std::unexpected(rendered.error());
    }
  } else {
    Enqueued enqueued = ledger_.Enqueue(index_, std::move(request), now);
    Ended(enqueued.ended);
    id = enqueued.id;
  }
  auto admission = ledger_.Admit(index_, id, now);
  if (!admission) {
    ledger_.Drop(id);
    return std::unexpected(admission.error());
  }
  Admitted out{.id = id,
               .lookup = std::move(admission->lookup),
               .handle = std::move(admission->handle),
               .source = std::nullopt,
               .stage_counts = {}};
  if (out.lookup.hit) {
    const auto it = sources_.find(out.lookup.hit->entry);
    if (it != sources_.end()) {
      if (it->second.attached) out.source = it->second.branch;
      // A claim its branch's spill or write-back dropped names nothing
      // now: the hit's state is its branch's alone (the index keeps the
      // handle it was published with).
      if (it->second.claim == 0) out.lookup.hit->state = 0;
      out.own = it->second.own && it->second.claim != 0;
      if (it->second.claim == 0) out.spilled = it->second.spilled;
      if (const RetainedEntry* hit = index_.Get(out.lookup.hit->entry)) {
        out.count =
            it->second.count != 0 ? std::min(it->second.count, hit->length()) : hit->length();
      }
      out.stage_counts = it->second.stage_counts;
    }
    if (out.lookup.hit->continues) ++continued_;
    // A hit its class's rules refreshed is a use for the reclaim order too,
    // and for the store's record of a spilled one (its idle age across a
    // restart): a partial or no-retain hit, which refreshes nothing,
    // touches neither.
    const RetainedEntry* entry = index_.Get(out.lookup.hit->entry);
    if (it != sources_.end() && entry != nullptr && entry->last_refresh == now) {
      it->second.stamp = memory::StampUse();
      if (it->second.spilled != 0 && touch_spilled_) touch_spilled_(it->second.spilled);
    }
  }
  // R5b6: a lookup that starts a branch also refreshes shorter shared
  // prefixes covered by its reuse; update their reclaim stamps and store
  // records too (skipping the winning hit already touched above).
  const std::optional<EntryId> hit_id =
      out.lookup.hit ? std::optional<EntryId>(out.lookup.hit->entry) : std::nullopt;
  for (const EntryId rid : out.lookup.refreshed_prefixes) {
    if (hit_id && rid == *hit_id) continue;
    if (const auto pit = sources_.find(rid); pit != sources_.end()) {
      pit->second.stamp = memory::StampUse();
      if (pit->second.spilled != 0 && touch_spilled_) touch_spilled_(pit->second.spilled);
    }
  }
  return out;
}

bool ServingRetention::MakeRoom(std::span<const std::uint64_t> distinct,
                                RetentionClock::time_point now) {
  const std::uint64_t limit = retained_cap_ / extent_bytes_;  // extents the cap holds
  if (distinct.size() > limit) return false;
  // An extent `distinct` names stays counted whoever claims it: ending a
  // claim on it frees no room.
  const auto named = [&](std::uint64_t extent) {
    return std::ranges::binary_search(distinct, extent);
  };
  const auto holders = [&](std::uint64_t extent) -> std::uint32_t {
    const auto it = claimed_.find(extent);
    return it == claimed_.end() ? 0 : it->second;
  };
  std::uint64_t need =
      claimed_.size() +
      static_cast<std::uint64_t>(std::ranges::count_if(
          distinct, [&](std::uint64_t extent) { return !claimed_.contains(extent); }));
  if (need <= limit) return true;
  // The shortest run of the victim order whose ending frees enough (blocks
  // several entries claim, a superseded entry and its successor, free once
  // all of them end), less each entry of it whose every block an entry
  // outside it, or `distinct`, keeps: none is ended for nothing.
  std::vector<EntryId> run;
  std::map<std::uint64_t, std::uint32_t> taken;
  for (const EntryId id : index_.Victims(now)) {
    if (need <= limit) break;
    const auto it = sources_.find(id);
    if (it == sources_.end() || it->second.extents.empty()) continue;
    run.push_back(id);
    for (const std::uint64_t extent : it->second.extents) {
      if (++taken[extent] == holders(extent) && !named(extent)) --need;
    }
  }
  std::vector<EntryId> ending;
  for (const EntryId id : run) {
    if (std::ranges::any_of(sources_.find(id)->second.extents, [&](std::uint64_t extent) {
          return !named(extent) && taken[extent] == holders(extent);
        })) {
      ending.push_back(id);
    }
  }
  for (const EntryId id : ending) {
    // One past its idle cap ends `expired`, as the count caps end it.
    const RetainedEntry* entry = index_.Get(id);
    const MissReason reason = entry != nullptr && index_.Expired(*entry, now)
                                  ? MissReason::kExpired
                                  : MissReason::kEvicted;
    if (End(id, reason)) ++capped_;
  }
  return need <= limit;  // `distinct` alone fits: true once every victim went
}

void ServingRetention::set_retained_cap(std::uint64_t cap, RetentionClock::time_point now) {
  retained_cap_ = cap;
  (void)MakeRoom({}, now);  // nothing new: always room once every claim went
}

std::expected<Retirement, std::string> ServingRetention::Retire(
    RequestId id, std::optional<Continuation> continuation, EntrySource source,
    PublishedBlocks blocks, RetentionClock::time_point now) {
  const auto unclaimed = [&] {
    if (blocks.claim != 0) drop_(blocks.claim);
    blocks.claim = 0;
  };
  // Only a publication the ledger would make has room made for it, or
  // counts as refused (a final, non-retaining or released request
  // publishes nothing anyway). Distinct extents: a claim's closure lists
  // each once; sorted so a long context's thousands stay O(n log n).
  if (continuation && ledger_.Publishes(id)) {
    std::vector<std::uint64_t> distinct(blocks.extents.begin(), blocks.extents.end());
    std::ranges::sort(distinct);
    distinct.erase(std::ranges::unique(distinct).begin(), distinct.end());
    if (!MakeRoom(distinct, now)) {
      ++refused_;
      continuation.reset();
    }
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
                                           .own = blocks.own && blocks.claim != 0,
                                           .count = blocks.count,
                                           .stage_counts = std::move(blocks.stage_counts),
                                           // A snapshot (R5b3) holds its own
                                           // state: it rests on no branch.
                                           .attached = blocks.count == 0 || !blocks.own,
                                           .extents = std::move(blocks.extents),
                                           .snapshots = std::move(blocks.snapshots),
                                           .stamp = memory::StampUse()});
  return retired;
}

bool ServingRetention::CanPublishPrefix(RequestId id) const {
  const RetentionTicket* ticket = ledger_.Ticket(id);
  return ticket != nullptr && ticket->lineage != 0 && !ticket->continued;
}

bool ServingRetention::RefreshPrefix(RequestId id, std::span<const std::int32_t> tokens,
                                     RetentionClock::time_point now) {
  const RetentionTicket* ticket = ledger_.Ticket(id);
  if (ticket == nullptr || ticket->lineage == 0 || ticket->continued) return false;
  const std::optional<EntryId> refreshed = index_.RefreshPrefix(ticket->domain, tokens, now);
  if (!refreshed) return false;
  if (auto it = sources_.find(*refreshed); it != sources_.end()) {
    it->second.stamp = memory::StampUse();
    if (it->second.spilled != 0 && touch_spilled_) touch_spilled_(it->second.spilled);
  }
  return true;
}

std::optional<ServingRetention::PrefixOffer> ServingRetention::FindPrefix(
    const PrefixDomain& domain, std::span<const std::int32_t> tokens,
    RetentionClock::time_point now, bool allow_spilled) const {
  const auto backed = [&](EntryId entry) -> bool {
    const auto it = sources_.find(entry);
    if (it == sources_.end()) return false;
    const bool in_vram = it->second.own && it->second.claim != 0;
    const bool on_store = it->second.claim == 0 && it->second.spilled != 0;
    return in_vram || (allow_spilled && on_store);
  };
  const auto hit = index_.FindLongestPrefix(domain, tokens, now, backed);
  if (!hit) return std::nullopt;
  const auto it = sources_.find(hit->entry);
  if (it == sources_.end()) return std::nullopt;
  const bool in_vram = it->second.own && it->second.claim != 0;
  const bool on_store = it->second.claim == 0 && it->second.spilled != 0;
  const std::size_t count =
      it->second.count != 0 ? std::min(it->second.count, hit->length) : hit->length;
  return PrefixOffer{.entry = hit->entry,
                     .claim = in_vram ? it->second.claim : 0,
                     .length = std::min(hit->length, count),
                     .count = count,
                     .spilled = on_store ? it->second.spilled : 0,
                     .stage_counts = it->second.stage_counts};
}

std::expected<std::optional<EntryId>, std::string> ServingRetention::PublishPrefix(
    RequestId id, std::span<const std::int32_t> tokens, RestorePoints restore, EntrySource source,
    PublishedBlocks blocks, RetentionClock::time_point now) {
  const auto unclaimed = [&] {
    if (blocks.claim != 0) drop_(blocks.claim);
    blocks.claim = 0;
  };
  const RetentionTicket* ticket = ledger_.Ticket(id);
  if (ticket == nullptr || ticket->lineage == 0 || ticket->continued) {
    unclaimed();
    return std::unexpected("the request may not publish a shared prefix");
  }
  std::vector<std::uint64_t> distinct(blocks.extents.begin(), blocks.extents.end());
  std::ranges::sort(distinct);
  distinct.erase(std::ranges::unique(distinct).begin(), distinct.end());
  if (!MakeRoom(distinct, now)) {
    ++refused_;
    unclaimed();
    return std::optional<EntryId>{std::nullopt};
  }
  auto result = index_.PublishPrefix(
      *ticket, {.tokens = tokens, .restore = std::move(restore), .state = blocks.claim}, now);
  if (!result) {
    unclaimed();
    return std::unexpected(result.error());
  }
  Ended(result->ended);
  if (!result->created) {
    unclaimed();
    if (auto it = sources_.find(result->entry); it != sources_.end()) {
      it->second.stamp = memory::StampUse();
      if (it->second.spilled != 0 && touch_spilled_) touch_spilled_(it->second.spilled);
    }
    return std::optional<EntryId>{std::nullopt};
  }
  for (const std::uint64_t extent : blocks.extents) ++claimed_[extent];
  sources_.emplace(result->entry, Source{.branch = source,
                                         .claim = blocks.claim,
                                         .own = blocks.own && blocks.claim != 0,
                                         .count = blocks.count,
                                         .stage_counts = std::move(blocks.stage_counts),
                                         .attached = blocks.count == 0 || !blocks.own,
                                         .extents = std::move(blocks.extents),
                                         .snapshots = std::move(blocks.snapshots),
                                         .stamp = memory::StampUse()});
  return std::optional<EntryId>{result->entry};
}

bool ServingRetention::CanPublishScopedSnapshot(RequestId id) const {
  return ledger_.Publishes(id);
}

bool ServingRetention::RefreshScopedSnapshot(RequestId id, std::span<const std::int32_t> tokens,
                                             RetentionClock::time_point now) {
  const RetentionTicket* ticket = ledger_.Ticket(id);
  if (ticket == nullptr || !ledger_.Publishes(id) || ticket->lineage == 0) return false;
  const auto in_vram = [&](EntryId entry) {
    const auto it = sources_.find(entry);
    return it != sources_.end() && it->second.own && it->second.claim != 0;
  };
  const std::optional<EntryId> refreshed = index_.RefreshScopedSnapshot(
      ticket->domain, ticket->scope, ticket->lineage, tokens, now, in_vram);
  if (!refreshed) return false;
  if (auto it = sources_.find(*refreshed); it != sources_.end()) {
    it->second.stamp = memory::StampUse();
  }
  return true;
}

std::expected<std::optional<EntryId>, std::string> ServingRetention::PublishScopedSnapshot(
    RequestId id, std::span<const std::int32_t> tokens, RestorePoints restore, EntrySource source,
    PublishedBlocks blocks, RetentionClock::time_point now) {
  const auto unclaimed = [&] {
    if (blocks.claim != 0) drop_(blocks.claim);
    blocks.claim = 0;
  };
  const RetentionTicket* ticket = ledger_.Ticket(id);
  const std::optional<ReleaseLedger::ReleaseKey> key = ledger_.ReleaseKeyOf(id);
  if (ticket == nullptr || !key || ticket->lineage == 0) {
    unclaimed();
    return std::unexpected("the request may not publish a scoped snapshot");
  }
  if (RefreshScopedSnapshot(id, tokens, now)) {
    unclaimed();
    return std::optional<EntryId>{std::nullopt};
  }
  std::vector<std::uint64_t> distinct(blocks.extents.begin(), blocks.extents.end());
  std::ranges::sort(distinct);
  distinct.erase(std::ranges::unique(distinct).begin(), distinct.end());
  if (!MakeRoom(distinct, now)) {
    ++refused_;
    unclaimed();
    return std::optional<EntryId>{std::nullopt};
  }
  const auto in_vram = [&](EntryId entry) {
    const auto it = sources_.find(entry);
    return it != sources_.end() && it->second.own && it->second.claim != 0;
  };
  auto result = index_.PublishScopedSnapshot(
      *ticket, {.tokens = tokens, .restore = std::move(restore), .state = blocks.claim},
      key->affinity, now, in_vram);
  if (!result) {
    unclaimed();
    return std::unexpected(result.error());
  }
  Ended(result->ended);
  if (!result->created) {
    unclaimed();
    if (auto it = sources_.find(result->entry); it != sources_.end()) {
      it->second.stamp = memory::StampUse();
    }
    return std::optional<EntryId>{std::nullopt};
  }
  ++published_;
  for (const std::uint64_t extent : blocks.extents) ++claimed_[extent];
  sources_.emplace(result->entry, Source{.branch = source,
                                         .claim = blocks.claim,
                                         .own = blocks.own && blocks.claim != 0,
                                         .count = blocks.count,
                                         .stage_counts = std::move(blocks.stage_counts),
                                         .attached = blocks.count == 0 || !blocks.own,
                                         .extents = std::move(blocks.extents),
                                         .snapshots = std::move(blocks.snapshots),
                                         .stamp = memory::StampUse()});
  return std::optional<EntryId>{result->entry};
}

void ServingRetention::Forget(const void* arrived) {
  const auto it = Find(arrived, false);
  if (it == waiting_.end()) return;
  ledger_.Drop(it->parked.id);
  waiting_.erase(it);
}

void ServingRetention::Park(Parked parked, std::weak_ptr<const void> owner) {
  DropDead();
  waiting_.push_back({.parked = std::move(parked), .admitted = true, .owner = std::move(owner)});
}

std::optional<ServingRetention::Parked> ServingRetention::Unpark(const void* owner) {
  DropDead();
  const auto it = Find(owner, true);
  if (it == waiting_.end()) return std::nullopt;
  Parked out = std::move(it->parked);
  waiting_.erase(it);
  return out;
}

std::vector<ServingRetention::Waiting>::iterator ServingRetention::Find(const void* owner,
                                                                        bool admitted) {
  // A live owner's address is unique (a dead one's record may linger until
  // DropDead, so it is never matched).
  return std::ranges::find_if(waiting_, [&](const Waiting& record) {
    return record.admitted == admitted && record.owner.lock().get() == owner;
  });
}

void ServingRetention::DropDead() {
  std::erase_if(waiting_, [&](const Waiting& record) {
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
    ++ended_[static_cast<std::size_t>(entry.reason)];
    const auto it = sources_.find(entry.id);
    if (it == sources_.end()) continue;
    Unclaim(it->second);
    if (it->second.spilled != 0 && drop_spilled_) drop_spilled_(it->second.spilled);
    sources_.erase(it);
  }
}

void ServingRetention::Changed(EntrySource source, SourceChange change) {
  std::vector<EndedEntry> lost;
  for (auto& [id, entry] : sources_) {
    if (entry.branch != source || !entry.attached) continue;
    if (change == SourceChange::kLost && entry.own && entry.claim != 0) {
      entry.attached = false;  // its claim holds its state: it outlives the branch's
      continue;
    }
    Unclaim(entry);
    if (change != SourceChange::kSpilled) {
      const MissReason reason =
          change == SourceChange::kRefused ? MissReason::kWriteBudget : MissReason::kEvicted;
      if (auto ended = index_.End(id, reason)) lost.push_back(*ended);
    }
  }
  Ended(lost);
}

void ServingRetention::Departs(const void* model) {
  std::vector<EndedEntry> gone;
  for (auto& [id, entry] : sources_) {
    if (entry.branch.model != model || entry.attached || entry.claim == 0) continue;
    if (auto ended = index_.End(id, MissReason::kEvicted)) gone.push_back(*ended);
  }
  Ended(gone);
}

std::vector<EntryVictim> ServingRetention::Outlived(const void* model) const {
  std::vector<EntryVictim> out;
  for (const auto& [id, entry] : sources_) {
    const RetainedEntry* e = index_.Get(id);
    if (entry.branch.model != model || entry.attached || !entry.own || entry.claim == 0 ||
        e == nullptr) {
      continue;
    }
    out.push_back({.id = id,
                   .source = entry.branch,
                   .claim = entry.claim,
                   .tokens = e->length(),
                   .count = entry.count,
                   .stage_counts = entry.stage_counts,
                   .stamp = entry.stamp,
                   .stale = false,
                   .own = true});
  }
  return out;
}

bool ServingRetention::Spilled(EntryId id, std::uint64_t store) {
  const auto it = sources_.find(id);
  if (it == sources_.end() || !it->second.own || it->second.claim == 0 || store == 0 ||
      index_.Get(id) == nullptr) {
    return false;
  }
  Unclaim(it->second);
  it->second.attached = false;
  it->second.spilled = store;
  ++spilled_;
  return true;
}

void ServingRetention::StoreEnded(std::uint64_t store, MissReason reason) {
  if (store == 0) return;
  std::vector<EndedEntry> gone;
  for (auto& [id, entry] : sources_) {
    if (entry.spilled != store) continue;
    entry.spilled = 0;  // the store ended it already: never dropped twice
    if (auto ended = index_.End(id, reason)) gone.push_back(*ended);
  }
  Ended(gone);
}

std::expected<EntryId, std::string> ServingRetention::AdoptSpilled(
    const AdoptedEntry& adopted, std::uint64_t store, RetentionClock::time_point now,
    std::size_t count, std::span<const std::uint32_t> stage_counts) {
  if (store == 0) return std::unexpected("an adopted entry with no state on the store");
  auto made = index_.Adopt(adopted, now);
  if (!made) return std::unexpected(made.error());
  Ended(made->ended);
  sources_.emplace(made->entry, Source{.branch = {},
                                       .claim = 0,
                                       .own = true,
                                       .count = count,
                                       .stage_counts = {stage_counts.begin(), stage_counts.end()},
                                       .spilled = store,
                                       .attached = false,
                                       .extents = {},
                                       .snapshots = {},
                                       .stamp = memory::StampUse()});
  ++adopted_;
  return made->entry;
}

void ServingRetention::EndClaiming(std::span<const std::uint64_t> extents) {
  std::vector<std::uint64_t> sorted(extents.begin(), extents.end());
  std::ranges::sort(sorted);
  std::vector<EndedEntry> gone;
  for (auto& [id, entry] : sources_) {
    if (std::ranges::none_of(entry.extents, [&](std::uint64_t e) {
          return std::ranges::binary_search(sorted, e);
        })) {
      continue;
    }
    if (auto ended = index_.End(id, MissReason::kEvicted)) gone.push_back(*ended);
  }
  Ended(gone);
}

void ServingRetention::Verify(const Backings& held) {
  std::vector<EndedEntry> gone;
  std::map<EntrySource, std::vector<SnapshotBacking>, SourceOrder> current;
  for (auto& [id, entry] : sources_) {
    if (entry.snapshots.empty() || !entry.attached) continue;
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
  DropDead();  // a request that left keeps nothing of the close
  Ended(ledger_.Close(index_, scope, handle, now));
}

void ServingRetention::ReleaseClaims() {
  for (auto& [id, source] : sources_) Unclaim(source);
}

void ServingRetention::Sweep(RetentionClock::time_point now) {
  DropDead();
  Ended(index_.Sweep(now));
}

std::vector<EntryVictim> ServingRetention::Victims(RetentionClock::time_point now) const {
  std::vector<EntryVictim> out;
  for (const EntryId id : index_.Victims(now)) {
    const auto it = sources_.find(id);
    const RetainedEntry* entry = index_.Get(id);
    if (it == sources_.end() || it->second.claim == 0 || entry == nullptr) continue;
    out.push_back({.id = id,
                   .source = it->second.branch,
                   .claim = it->second.claim,
                   .tokens = entry->length(),
                   .count = it->second.count,
                   .stage_counts = it->second.stage_counts,
                   .stamp = it->second.stamp,
                   .stale = PastGrace(*entry) || index_.Expired(*entry, now),
                   .own = it->second.own});
  }
  return out;
}

std::optional<EntryVictim> ServingRetention::Resting(EntrySource source,
                                                     RetentionClock::time_point now) const {
  std::optional<EntryVictim> lead;
  for (const auto& [id, s] : sources_) {
    if (s.branch != source || !s.attached || !s.own || s.claim == 0) continue;
    const RetainedEntry* entry = index_.Get(id);
    if (entry == nullptr || entry->entry_class != EntryClass::kContinuation ||
        index_.Expired(*entry, now)) {
      continue;
    }
    // The longest; ids (publication order) break ties, the newest kept.
    if (lead && entry->length() < lead->tokens) continue;
    lead = EntryVictim{.id = id,
                       .source = s.branch,
                       .claim = s.claim,
                       .tokens = entry->length(),
                       .count = s.count,
                       .stage_counts = s.stage_counts,
                       .stamp = s.stamp,
                       .stale = false,
                       .own = true};
  }
  return lead;
}

std::uint64_t RetainedStateCap(std::uint64_t budget, std::uint64_t fixed, std::uint64_t reserve,
                               std::uint64_t soft_gib) {
  constexpr std::uint64_t kMost = std::numeric_limits<std::uint64_t>::max();
  const std::uint64_t soft = soft_gib > (kMost >> 30U) ? kMost : soft_gib << 30U;
  const std::uint64_t beside = fixed > kMost - reserve ? kMost : fixed + reserve;
  return std::min(soft, budget > beside ? budget - beside : 0);
}

std::uint64_t RetainedReserve(std::uint64_t footprint, std::optional<std::uint64_t> state) {
  constexpr std::uint64_t kMost = std::numeric_limits<std::uint64_t>::max();
  if (!state) return kMost;
  return footprint > kMost - *state ? kMost : footprint + *state;
}

memory::ReclaimCandidate EntryReclaimCandidate(const EntryVictim& victim, std::size_t rank,
                                               std::uint32_t owner, std::uint64_t bytes,
                                               double recompute_ms_per_token, bool running) {
  memory::ReclaimCandidate out{
      .kind = memory::ReclaimKind::kRetainedEntry,
      .owner = owner,
      .id = victim.id,
      .bytes = bytes,
      .last_use = rank,
      .restore_seconds = static_cast<double>(victim.restores()) * recompute_ms_per_token / 1000.0,
      .running = running,
      .stale = victim.stale};
  memory::SetUse(out, victim.stamp);
  return out;
}

bool ServingRetention::End(EntryId id, MissReason reason) {
  const std::optional<EndedEntry> ended = index_.End(id, reason);
  if (!ended) return false;
  Ended(std::span(&*ended, 1));
  return true;
}

std::optional<EntrySource> ServingRetention::SourceOf(EntryId entry) const {
  const auto it = sources_.find(entry);
  if (it == sources_.end() || !it->second.attached) return std::nullopt;
  return it->second.branch;
}

std::vector<StateHandle> ServingRetention::ClaimsOf(EntrySource source) const {
  std::vector<StateHandle> out;
  for (const auto& [id, s] : sources_) {
    // An entry that outlived its branch (R5b2b) is no branch's: its claim
    // stays through the branch's spill, a holder like any other's.
    if (s.branch == source && s.attached && s.claim != 0) out.push_back(s.claim);
  }
  return out;
}

ServingRetentionStats ServingRetention::Stats() const {
  return {.index = index_.Stats(),
          .published = published_,
          .refused = refused_,
          .continued = continued_,
          .retained_bytes = claimed_.size() * extent_bytes_,
          .capped = capped_,
          .spilled = spilled_,
          .adopted = adopted_,
          .on_store = static_cast<std::uint64_t>(
              std::ranges::count_if(sources_, [](const auto& s) { return s.second.spilled != 0; })),
          .ended = ended_};
}

}  // namespace llmp::runtime
