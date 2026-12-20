// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/retention_index.h"

#include <algorithm>
#include <functional>
#include <iterator>
#include <ranges>
#include <tuple>
#include <utility>

#include "platform/boot_clock.h"

namespace llmp::runtime {

namespace {

// A superseded continuation stays a preferred ancestor for this many later
// continuation turns along its superseding branch (FlashStates; D-055).
constexpr std::uint8_t kGraceTurns = 2;

std::size_t ClassIndex(EntryClass entry_class) { return static_cast<std::size_t>(entry_class); }

// The first position in [from, to) where the two conditioning sets differ,
// else `to`.
std::size_t ConditioningDivergence(std::span<const ConditioningInput> a,
                                   std::span<const ConditioningInput> b, std::size_t from,
                                   std::size_t to) {
  if (a.empty() && b.empty()) return to;
  const auto within = [&](std::span<const ConditioningInput> inputs) {
    std::vector<const ConditioningInput*> out;
    for (const ConditioningInput& input : inputs) {
      if (input.position >= from && input.position < to) out.push_back(&input);
    }
    std::ranges::sort(out, [](const ConditioningInput* x, const ConditioningInput* y) {
      return std::tie(x->position, x->digest) < std::tie(y->position, y->digest);
    });
    return out;
  };
  const auto left = within(a);
  const auto right = within(b);
  for (std::size_t i = 0; i < std::max(left.size(), right.size()); ++i) {
    if (i >= left.size()) return right[i]->position;
    if (i >= right.size()) return left[i]->position;
    if (*left[i] != *right[i]) return std::min(left[i]->position, right[i]->position);
  }
  return to;
}

std::expected<void, std::string> Validate(const Publication& publication) {
  const std::size_t length = publication.tokens.size();
  if (length == 0) return std::unexpected("a retained entry needs at least one token");
  const RestorePoints& restore = publication.restore;
  if (restore.rule == RestorePoints::Rule::kAnyPosition) {
    if (restore.lowest_resume > length) {
      return std::unexpected("the entry's state cannot resume at any position it holds");
    }
    return {};
  }
  if (restore.snapshots.empty()) return std::unexpected("a snapshot entry needs a snapshot");
  if (restore.snapshots.front() == 0 || restore.snapshots.back() > length ||
      std::ranges::adjacent_find(restore.snapshots, std::greater_equal<>()) !=
          restore.snapshots.end()) {
    return std::unexpected("snapshot endpoints must ascend within the entry");
  }
  return {};
}

// The identity tombstones match on: the artifact and media alone, so the
// same tokens under another plan still find what ended.
PrefixDomain ArtifactOnly(const std::string& artifact_id,
                          std::span<const ConditioningInput> conditioning) {
  PrefixDomain domain;
  domain.artifact_id = artifact_id;
  domain.conditioning.assign(conditioning.begin(), conditioning.end());
  return domain;
}

RetainedEntry NewEntry(EntryClass entry_class, const RetentionTicket& ticket,
                       const Publication& publication, RetentionClock::time_point now) {
  const std::size_t length = publication.tokens.size();
  RetainedEntry entry;
  entry.entry_class = entry_class;
  entry.state = publication.state;
  entry.domain_digest = ComputePrefixDomainDigest(ticket.domain);
  entry.artifact_id = ticket.domain.artifact_id;
  for (const ConditioningInput& input : ticket.domain.conditioning) {
    if (input.position < length) entry.conditioning.push_back(input);
  }
  entry.tokens.assign(publication.tokens.begin(), publication.tokens.end());
  entry.chain = ComputePrefixBlockChain(ticket.domain, publication.tokens);
  entry.restore = publication.restore;
  entry.last_refresh = now;
  return entry;
}

bool Visible(const RetainedEntry& entry, const base::Xxh3Digest& domain_digest,
             std::string_view scope) {
  return entry.domain_digest == domain_digest &&
         (entry.entry_class == EntryClass::kPrefix || entry.scope == scope);
}

// Tokens of `entry` the query shares, conditioning included. Not `exact`:
// whole blocks are compared by their chained digests and only the first
// differing block token by token; `exact` compares every token.
std::size_t Common(const RetainedEntry& entry, std::span<const std::int32_t> tokens,
                   std::span<const ConditioningInput> conditioning,
                   std::span<const base::Xxh3Digest> chain, bool exact) {
  const std::size_t n = std::min(entry.length(), tokens.size());
  std::size_t start = 0;
  if (!exact) {
    const std::size_t blocks = std::min(entry.chain.size(), chain.size());
    std::size_t k = 0;
    while (k < blocks && entry.chain[k] == chain[k]) ++k;
    start = std::min(k * kPrefixBlockTokens, n);
  }
  const std::size_t end = exact ? n : std::min(n, start + kPrefixBlockTokens);
  const std::span<const std::int32_t> held = std::span(entry.tokens).subspan(start, end - start);
  const auto mismatch = std::ranges::mismatch(held, tokens.subspan(start));
  const std::size_t common = start + static_cast<std::size_t>(mismatch.in1 - held.begin());
  return ConditioningDivergence(entry.conditioning, conditioning, start, common);
}

std::size_t MetadataBytes(const RetainedEntry& entry) {
  std::size_t bytes = sizeof(RetainedEntry) + (entry.tokens.size() * sizeof(std::int32_t)) +
                      (entry.chain.size() * sizeof(base::Xxh3Digest)) +
                      (entry.restore.snapshots.size() * sizeof(std::size_t)) +
                      entry.artifact_id.size() + entry.scope.size();
  for (const ConditioningInput& input : entry.conditioning) {
    bytes += sizeof(ConditioningInput) + input.digest.size();
  }
  return bytes;
}

}  // namespace

bool PastGrace(const RetainedEntry& entry) {
  return entry.entry_class == EntryClass::kContinuation && !entry.tip && entry.grace_turns == 0;
}

bool ReachesInput(const base::Xxh3Digest& domain_digest,
                  std::span<const ConditioningInput> conditioning,
                  std::span<const std::int32_t> tokens, const base::Xxh3Digest& reached_digest,
                  std::span<const ConditioningInput> reached_conditioning,
                  std::span<const std::int32_t> reached) {
  const std::size_t end = reached.size();
  return end > 0 && reached_digest == domain_digest && tokens.size() >= end &&
         std::ranges::equal(reached, tokens.first(end)) &&
         ConditioningDivergence(reached_conditioning, conditioning, 0, end) == end;
}

bool ReachesInputEnd(const RetainedEntry& entry, const base::Xxh3Digest& domain_digest,
                     std::span<const ConditioningInput> conditioning,
                     std::span<const std::int32_t> tokens) {
  return entry.entry_class == EntryClass::kContinuation && entry.input_end <= entry.tokens.size() &&
         ReachesInput(domain_digest, conditioning, tokens, entry.domain_digest, entry.conditioning,
                      std::span(entry.tokens).first(entry.input_end));
}

RetentionClock::time_point RetentionClock::now() noexcept {
  return time_point(platform::SinceBoot());
}

std::string_view MissReasonName(MissReason reason) noexcept {
  switch (reason) {
    case MissReason::kNone:
      return "none";
    case MissReason::kExpired:
      return "expired";
    case MissReason::kReleased:
      return "released";
    case MissReason::kEvicted:
      return "evicted";
    case MissReason::kSpillFull:
      return "spill full";
    case MissReason::kWriteBudget:
      return "write budget";
    case MissReason::kIncompatibleIdentity:
      return "incompatible identity";
    case MissReason::kInsufficientCoverage:
      return "insufficient coverage";
    case MissReason::kIntegrityFailure:
      return "integrity failure";
  }
  return "unknown";
}

std::optional<std::size_t> RestorePoints::Resume(std::size_t limit) const {
  if (rule == Rule::kAnyPosition) {
    if (limit == 0 || limit < lowest_resume) return std::nullopt;
    return limit;
  }
  const auto it = std::ranges::upper_bound(snapshots, limit);
  if (it == snapshots.begin() || *std::prev(it) == 0) return std::nullopt;
  return *std::prev(it);
}

std::vector<std::size_t> SharedPrefixEnds(std::size_t segment_end,
                                          std::span<const std::size_t> breakpoints,
                                          std::size_t covered, const RestorePoints& restore,
                                          std::size_t block_tokens, std::size_t min_tokens) {
  constexpr std::size_t kMostBreakpoints = 4;  // Anthropic's per-request limit
  const std::size_t block = std::max<std::size_t>(block_tokens, 1);
  std::vector<std::size_t> wanted{segment_end};
  for (std::size_t breakpoint : breakpoints) {
    if (wanted.size() > kMostBreakpoints) break;
    if (breakpoint > 0 && breakpoint <= segment_end) wanted.push_back(breakpoint);
  }
  std::vector<std::size_t> ends;
  for (std::size_t boundary : wanted) {
    if (boundary > covered) continue;  // a cancelled prefill stops short of it
    const std::size_t aligned = boundary - (boundary % block);
    std::optional<std::size_t> end;
    if (restore.rule == RestorePoints::Rule::kAnyPosition) {
      if (aligned > 0 && aligned >= restore.lowest_resume) end = aligned;
    } else {
      for (auto it = std::ranges::upper_bound(restore.snapshots, aligned);
           it != restore.snapshots.begin();) {
        --it;
        if (*it > 0 && *it % block == 0) {
          end = *it;
          break;
        }
      }
    }
    if (end && *end >= min_tokens) ends.push_back(*end);
  }
  std::ranges::sort(ends);
  const auto [first, last] = std::ranges::unique(ends);
  ends.erase(first, last);
  return ends;
}

std::expected<RetentionIndex, std::string> RetentionIndex::Create(const RetentionBounds& bounds) {
  const auto idle_ok = [](RetentionClock::duration idle) {
    return idle > RetentionClock::duration::zero() && idle <= kMaxRetentionIdle;
  };
  if (!idle_ok(bounds.continuation_idle) || !idle_ok(bounds.prefix_idle)) {
    return std::unexpected("retention idle caps must be positive and at most 8,760 hours");
  }
  if (bounds.prefix_entries == 0 || bounds.continuation_entries == 0 ||
      bounds.continuation_entries_per_scope == 0 ||
      bounds.continuation_entries_per_scope > bounds.continuation_entries) {
    return std::unexpected(
        "retention entry caps must be positive, a scope's share at most the total");
  }
  if (bounds.min_prefix_tokens == 0) {
    return std::unexpected("the minimum shared-prefix length must be positive");
  }
  return RetentionIndex(bounds);
}

bool RetentionIndex::Expired(const RetainedEntry& entry, RetentionClock::time_point now) const {
  const RetentionClock::duration cap =
      entry.entry_class == EntryClass::kPrefix ? bounds_.prefix_idle : bounds_.continuation_idle;
  return now > entry.last_refresh && now - entry.last_refresh > cap;
}

RetentionLookup RetentionIndex::Lookup(const RetentionQuery& query,
                                       RetentionClock::time_point now) {
  RetentionLookup out;
  out.ticket.domain = query.domain;
  out.ticket.scope = std::string(query.scope);
  const std::size_t prompt = query.tokens.size();
  const base::Xxh3Digest digest = ComputePrefixDomainDigest(query.domain);
  const std::vector<base::Xxh3Digest> chain = ComputePrefixBlockChain(query.domain, query.tokens);
  const std::span<const ConditioningInput> conditioning = query.domain.conditioning;

  struct Candidate {
    RetainedEntry* entry;
    std::size_t reuse;
  };
  std::vector<Candidate> candidates;
  std::size_t lost = 0;  // the longest reuse a live entry could not give
  MissReason lost_reason = MissReason::kNone;
  for (auto& [id, entry] : entries_) {
    if (!Visible(entry, digest, query.scope)) continue;
    // Reuse always leaves the final prompt token to compute.
    const std::size_t common = Common(entry, query.tokens, conditioning, chain, false);
    const std::size_t limit = std::min(common, prompt - (prompt > 0));
    if (limit == 0) continue;
    // A shared prefix crosses scopes, so it is reused only through its
    // recorded end, never in part: a partial hit would let another scope
    // probe its tokens one at a time.
    if (entry.entry_class == EntryClass::kPrefix && limit < entry.length()) continue;
    if (Expired(entry, now)) {
      if (limit > lost) std::tie(lost, lost_reason) = std::pair(limit, MissReason::kExpired);
      continue;
    }
    const std::optional<std::size_t> reuse = entry.restore.Resume(limit);
    if (reuse.value_or(0) < limit && limit > lost) {
      std::tie(lost, lost_reason) = std::pair(limit, MissReason::kInsufficientCoverage);
    }
    if (reuse) candidates.push_back({&entry, *reuse});
  }
  // A continuation is continued when reuse reaches its input end.
  const auto continues = [](const RetainedEntry& e, std::size_t reuse) {
    return e.entry_class == EntryClass::kContinuation && reuse >= e.input_end;
  };
  // Longest reuse; then an entry reused through its recorded end (a shared
  // prefix, a continued branch), a continuation, an active tip, the most
  // recently refreshed.
  const auto rank = [&](const Candidate& c) {
    const RetainedEntry& e = *c.entry;
    return std::tuple(c.reuse, e.entry_class == EntryClass::kPrefix || continues(e, c.reuse),
                      e.entry_class == EntryClass::kContinuation, e.tip, e.last_refresh, e.id);
  };
  std::ranges::sort(candidates,
                    [&](const Candidate& a, const Candidate& b) { return rank(a) > rank(b); });
  for (const Candidate& candidate : candidates) {
    // Digests only located the match; state is reused only for exactly the
    // tokens the request supplied.
    if (Common(*candidate.entry, query.tokens, conditioning, chain, true) < candidate.reuse) {
      continue;
    }
    RetainedEntry& entry = *candidate.entry;
    out.hit = RetentionHit{
        .entry = entry.id,
        .entry_class = entry.entry_class,
        .state = entry.state,
        .reuse = candidate.reuse,
        .continues = continues(entry, candidate.reuse),
    };
    break;
  }

  if (out.hit && out.hit->continues) {
    RetainedEntry& entry = entries_.at(out.hit->entry);
    out.ticket.lineage = entry.lineage;
    out.ticket.continued = entry.id;
    if (query.refreshes_continuation) entry.last_refresh = now;
  } else {
    out.ticket.lineage = ++sequence_;
    // A request that starts a branch refreshes every shared prefix its
    // reuse covers, whatever its class.
    const std::size_t reuse = out.hit ? out.hit->reuse : 0;
    for (auto& [id, entry] : entries_) {
      if (entry.entry_class != EntryClass::kPrefix || entry.length() > reuse ||
          !Visible(entry, digest, query.scope) || Expired(entry, now) ||
          Common(entry, query.tokens, conditioning, chain, true) < entry.length()) {
        continue;
      }
      entry.last_refresh = now;
      out.refreshed_prefixes.push_back(id);
    }
  }

  out.reason = ExplainShortfall(query, out.hit ? out.hit->reuse : 0, lost, lost_reason);
  if (out.hit) ++hits_[ClassIndex(out.hit->entry_class)];
  if (out.reason != MissReason::kNone) ++misses_[static_cast<std::size_t>(out.reason)];
  return out;
}

// Why `reuse` fell short: the live entry that could have given `lost`
// tokens, or an ended entry (a tombstone) that held more.
MissReason RetentionIndex::ExplainShortfall(const RetentionQuery& query, std::size_t reuse,
                                            std::size_t lost, MissReason lost_reason) const {
  std::size_t best = std::max(reuse, lost);
  MissReason reason = lost > reuse ? lost_reason : MissReason::kNone;
  const std::size_t prompt = query.tokens.size();
  const std::size_t limit = prompt - (prompt > 0);
  // What an ended entry would have reused: through its endpoint, which the
  // prompt must reach.
  const auto potential = [&](const Tombstone& t) {
    return t.length <= prompt ? std::min(t.length, limit) : 0;
  };
  if (std::ranges::none_of(tombstones_, [&](const Tombstone& t) { return potential(t) > best; })) {
    return reason;
  }
  const base::Xxh3Digest digest = ComputePrefixDomainDigest(query.domain);
  const PrefixDomain artifact = ArtifactOnly(query.domain.artifact_id, query.domain.conditioning);
  const base::Xxh3Digest artifact_digest = ComputePrefixDomainDigest(artifact);
  const std::vector<base::Xxh3Digest> chain = ComputePrefixBlockChain(artifact, query.tokens);
  for (const Tombstone& t : std::views::reverse(tombstones_)) {
    if (potential(t) <= best ||
        (t.entry_class == EntryClass::kContinuation && t.scope != query.scope)) {
      continue;
    }
    // Whole blocks by the prompt's chain; a partial tail by its exact key.
    const std::size_t blocks = t.length / kPrefixBlockTokens;
    if (t.length % kPrefixBlockTokens == 0) {
      if (chain[blocks - 1] != t.endpoint) continue;
    } else if ((blocks == 0 ? artifact_digest : chain[blocks - 1]) != t.parent ||
               ComputePrefixEndpointKey(artifact, query.tokens, t.length).endpoint_digest !=
                   t.endpoint) {
      continue;
    }
    best = potential(t);
    reason = t.domain_digest == digest ? t.reason : MissReason::kIncompatibleIdentity;
  }
  return reason;
}

std::expected<PublishResult, std::string> RetentionIndex::PublishContinuation(
    const RetentionTicket& ticket, const Publication& publication, std::size_t input_end,
    std::optional<Affinity> affinity, RetentionClock::time_point now) {
  if (ticket.lineage == 0) return std::unexpected("the ticket did not come from a lookup");
  if (auto valid = Validate(publication); !valid) return std::unexpected(valid.error());
  if (input_end == 0 || input_end > publication.tokens.size() ||
      publication.restore.Resume(input_end) != input_end) {
    return std::unexpected("a continuation's state must resume where its input ended");
  }

  std::uint64_t branch = 0;
  if (RetainedEntry* predecessor = ContinuedTip(ticket, now); predecessor != nullptr) {
    branch = predecessor->branch;
    for (auto& [id, entry] : entries_) {
      if (entry.entry_class == EntryClass::kContinuation && entry.branch == branch && !entry.tip &&
          entry.grace_turns > 0) {
        --entry.grace_turns;
      }
    }
    predecessor->tip = false;
    predecessor->grace_turns = kGraceTurns;
  }
  if (branch == 0) branch = ++sequence_;  // a racing successor or a fork

  PublishResult result;
  result.ended = MakeRoom(EntryClass::kContinuation, ticket.scope, now);
  RetainedEntry entry = NewEntry(EntryClass::kContinuation, ticket, publication, now);
  entry.input_end = input_end;
  entry.scope = ticket.scope;
  entry.lineage = ticket.lineage;
  entry.branch = branch;
  entry.affinity = affinity;
  result.entry = Insert(std::move(entry)).id;
  return result;
}

std::expected<PublishResult, std::string> RetentionIndex::PublishPrefix(
    const RetentionTicket& ticket, const Publication& publication, RetentionClock::time_point now) {
  if (ticket.lineage == 0) return std::unexpected("the ticket did not come from a lookup");
  if (ticket.continued) {
    return std::unexpected("a request that continued a branch creates no shared prefix");
  }
  if (auto valid = Validate(publication); !valid) return std::unexpected(valid.error());
  const std::size_t length = publication.tokens.size();
  if (length < bounds_.min_prefix_tokens) {
    return std::unexpected("a shared prefix is shorter than the minimum prefix length");
  }
  if (publication.restore.Resume(length) != length) {
    return std::unexpected("a shared prefix must end where its state can resume");
  }

  RetainedEntry entry = NewEntry(EntryClass::kPrefix, ticket, publication, now);

  PublishResult result;
  for (auto& [id, existing] : entries_) {
    if (existing.entry_class != EntryClass::kPrefix || existing.length() != length ||
        existing.domain_digest != entry.domain_digest || existing.chain != entry.chain ||
        Common(existing, entry.tokens, entry.conditioning, entry.chain, true) != length) {
      continue;
    }
    if (Expired(existing, now)) {
      result.ended.push_back(Remove(id, MissReason::kExpired));
      break;
    }
    existing.last_refresh = now;
    result.entry = id;
    result.created = false;
    return result;
  }
  auto room = MakeRoom(EntryClass::kPrefix, {}, now);
  result.ended.insert(result.ended.end(), room.begin(), room.end());
  result.entry = Insert(std::move(entry)).id;
  return result;
}

std::optional<EntryId> RetentionIndex::RefreshPrefix(const PrefixDomain& domain,
                                                     std::span<const std::int32_t> tokens,
                                                     RetentionClock::time_point now) {
  const std::size_t length = tokens.size();
  if (length < bounds_.min_prefix_tokens) return std::nullopt;
  const base::Xxh3Digest domain_digest = ComputePrefixDomainDigest(domain);
  const std::vector<base::Xxh3Digest> chain = ComputePrefixBlockChain(domain, tokens);
  for (auto& [id, existing] : entries_) {
    if (existing.entry_class != EntryClass::kPrefix || existing.length() != length ||
        existing.domain_digest != domain_digest || existing.chain != chain ||
        Common(existing, tokens, domain.conditioning, chain, true) != length) {
      continue;
    }
    if (Expired(existing, now)) return std::nullopt;
    existing.last_refresh = now;
    return id;
  }
  return std::nullopt;
}

std::optional<EntryId> RetentionIndex::RefreshScopedSnapshot(
    const PrefixDomain& domain, std::string_view scope, LineageId lineage,
    std::span<const std::int32_t> tokens, RetentionClock::time_point now,
    const std::function<bool(EntryId)>& accept) {
  const std::size_t length = tokens.size();
  if (lineage == 0 || length < bounds_.min_prefix_tokens) return std::nullopt;
  const base::Xxh3Digest domain_digest = ComputePrefixDomainDigest(domain);
  const std::vector<base::Xxh3Digest> chain = ComputePrefixBlockChain(domain, tokens);
  for (auto& [id, existing] : entries_) {
    if (existing.entry_class != EntryClass::kContinuation || existing.scope != scope ||
        existing.lineage != lineage || existing.length() != length || existing.input_end != length ||
        existing.domain_digest != domain_digest || existing.chain != chain ||
        Common(existing, tokens, domain.conditioning, chain, true) != length) {
      continue;
    }
    if (Expired(existing, now) || (accept && !accept(id))) continue;
    existing.last_refresh = now;
    return id;
  }
  return std::nullopt;
}

std::expected<PublishResult, std::string> RetentionIndex::PublishScopedSnapshot(
    const RetentionTicket& ticket, const Publication& publication, std::optional<Affinity> affinity,
    RetentionClock::time_point now, const std::function<bool(EntryId)>& accept) {
  if (ticket.lineage == 0) return std::unexpected("the ticket did not come from a lookup");
  if (auto valid = Validate(publication); !valid) return std::unexpected(valid.error());
  const std::size_t length = publication.tokens.size();
  if (length < bounds_.min_prefix_tokens) {
    return std::unexpected("a scoped snapshot is shorter than the minimum prefix length");
  }
  if (publication.restore.Resume(length) != length) {
    return std::unexpected("a scoped snapshot must end where its state can resume");
  }

  RetainedEntry entry = NewEntry(EntryClass::kContinuation, ticket, publication, now);
  PublishResult result;
  std::vector<EntryId> expired_matches;
  for (auto& [id, existing] : entries_) {
    if (existing.entry_class != EntryClass::kContinuation || existing.scope != ticket.scope ||
        existing.lineage != ticket.lineage || existing.length() != length ||
        existing.input_end != length || existing.domain_digest != entry.domain_digest ||
        existing.chain != entry.chain ||
        Common(existing, entry.tokens, entry.conditioning, entry.chain, true) != length) {
      continue;
    }
    if (Expired(existing, now)) {
      expired_matches.push_back(id);
      continue;
    }
    if (accept && !accept(id)) continue;
    existing.last_refresh = now;
    for (const EntryId exp : expired_matches) {
      result.ended.push_back(Remove(exp, MissReason::kExpired));
    }
    result.entry = id;
    result.created = false;
    return result;
  }
  for (const EntryId exp : expired_matches) {
    result.ended.push_back(Remove(exp, MissReason::kExpired));
  }
  auto room = MakeRoom(EntryClass::kContinuation, ticket.scope, now);
  result.ended.insert(result.ended.end(), room.begin(), room.end());
  entry.input_end = length;
  entry.scope = ticket.scope;
  entry.lineage = ticket.lineage;
  entry.branch = ++sequence_;
  entry.affinity = affinity;
  result.entry = Insert(std::move(entry)).id;
  return result;
}

std::optional<RetentionIndex::PrefixHit> RetentionIndex::FindLongestPrefix(
    const PrefixDomain& domain, std::span<const std::int32_t> tokens,
    RetentionClock::time_point now, const std::function<bool(EntryId)>& accept) const {
  const std::size_t prompt = tokens.size();
  if (prompt <= bounds_.min_prefix_tokens) return std::nullopt;
  const std::size_t limit = prompt - 1;
  const base::Xxh3Digest domain_digest = ComputePrefixDomainDigest(domain);
  const std::vector<base::Xxh3Digest> chain = ComputePrefixBlockChain(domain, tokens);
  std::optional<PrefixHit> best;
  RetentionClock::time_point best_refresh{};
  for (const auto& [id, existing] : entries_) {
    if (existing.entry_class != EntryClass::kPrefix || existing.domain_digest != domain_digest) {
      continue;
    }
    const std::size_t len = existing.length();
    if (len < bounds_.min_prefix_tokens || len > limit || Expired(existing, now) ||
        existing.restore.Resume(len) != len) {
      continue;
    }
    if (accept && !accept(id)) continue;
    if (Common(existing, tokens, domain.conditioning, chain, true) < len) {
      continue;
    }
    const bool better = !best || len > best->length ||
                        (len == best->length &&
                         (existing.last_refresh > best_refresh ||
                          (existing.last_refresh == best_refresh && id > best->entry)));
    if (better) {
      best = PrefixHit{.entry = id, .state = existing.state, .length = len};
      best_refresh = existing.last_refresh;
    }
  }
  return best;
}

std::expected<PublishResult, std::string> RetentionIndex::Adopt(const AdoptedEntry& adopted,
                                                                RetentionClock::time_point now) {
  const Publication publication{.tokens = adopted.tokens, .restore = adopted.restore, .state = 0};
  if (auto valid = Validate(publication); !valid) return std::unexpected(valid.error());
  const std::size_t length = adopted.tokens.size();
  const RetentionTicket ticket{.domain = adopted.domain,
                               .scope = adopted.scope,
                               .lineage = ++sequence_,
                               .continued = std::nullopt};
  RetainedEntry probe;
  probe.entry_class = adopted.entry_class;
  probe.last_refresh = adopted.last_refresh;
  if (Expired(probe, now)) {
    return std::unexpected("an adopted entry is past its idle cap");
  }
  PublishResult result;
  RetainedEntry entry = NewEntry(adopted.entry_class, ticket, publication, now);
  entry.last_refresh = std::min(adopted.last_refresh, now);
  if (adopted.entry_class == EntryClass::kContinuation) {
    if (adopted.input_end == 0 || adopted.input_end > length ||
        adopted.restore.Resume(adopted.input_end) != adopted.input_end) {
      return std::unexpected("an adopted continuation does not resume where its input ended");
    }
    entry.input_end = adopted.input_end;
    entry.scope = adopted.scope;
    entry.lineage = ticket.lineage;
    entry.branch = ++sequence_;
    entry.affinity = adopted.affinity;
    result.ended = MakeRoom(EntryClass::kContinuation, adopted.scope, now);
  } else {
    if (length < bounds_.min_prefix_tokens || adopted.restore.Resume(length) != length) {
      return std::unexpected("an adopted shared prefix does not end where its state resumes");
    }
    result.ended = MakeRoom(EntryClass::kPrefix, {}, now);
  }
  result.entry = Insert(std::move(entry)).id;
  return result;
}

std::optional<EndedEntry> RetentionIndex::RetireFinal(const RetentionTicket& ticket,
                                                      RetentionClock::time_point now) {
  const RetainedEntry* tip = ContinuedTip(ticket, now);
  if (tip == nullptr) return std::nullopt;
  return Remove(tip->id, MissReason::kReleased);
}

// The continuation entry `ticket` continued, if it is still an active,
// unexpired tip of the ticket's own scope and lineage. Superseding is the only
// change to a live entry's tip, and it is permanent, so an entry still a tip
// is the one the lookup saw.
RetainedEntry* RetentionIndex::ContinuedTip(const RetentionTicket& ticket,
                                            RetentionClock::time_point now) {
  if (!ticket.continued) return nullptr;
  const auto it = entries_.find(*ticket.continued);
  if (it == entries_.end()) return nullptr;
  RetainedEntry& entry = it->second;
  if (entry.entry_class != EntryClass::kContinuation || !entry.tip || entry.scope != ticket.scope ||
      entry.lineage != ticket.lineage || Expired(entry, now)) {
    return nullptr;
  }
  return &entry;
}

template <typename Match>
std::vector<EndedEntry> RetentionIndex::RemoveWhere(Match match, MissReason reason) {
  std::vector<EntryId> matched;
  for (const auto& [id, entry] : entries_) {
    if (match(entry)) matched.push_back(id);
  }
  std::vector<EndedEntry> ended;
  ended.reserve(matched.size());
  for (EntryId id : matched) ended.push_back(Remove(id, reason));
  return ended;
}

template <typename Match>
std::vector<EntryId> RetentionIndex::ContinuationsWhere(std::string_view scope, Match match) const {
  std::vector<EntryId> out;
  for (const auto& [id, entry] : entries_) {
    if (entry.entry_class == EntryClass::kContinuation && entry.scope == scope && match(entry)) {
      out.push_back(id);
    }
  }
  return out;
}

std::vector<EntryId> RetentionIndex::LineageEntries(std::string_view scope,
                                                    LineageId lineage) const {
  return ContinuationsWhere(scope,
                            [&](const RetainedEntry& entry) { return entry.lineage == lineage; });
}

std::vector<EntryId> RetentionIndex::AffinityEntries(std::string_view scope,
                                                     const Affinity& affinity) const {
  return ContinuationsWhere(scope,
                            [&](const RetainedEntry& entry) { return entry.affinity == affinity; });
}

std::optional<EndedEntry> RetentionIndex::End(EntryId id, MissReason reason) {
  if (!entries_.contains(id)) return std::nullopt;
  return Remove(id, reason);
}

std::vector<EndedEntry> RetentionIndex::InvalidateArtifact(std::string_view artifact_id) {
  return RemoveWhere([&](const RetainedEntry& entry) { return entry.artifact_id == artifact_id; },
                     MissReason::kIncompatibleIdentity);
}

std::vector<EndedEntry> RetentionIndex::Sweep(RetentionClock::time_point now) {
  return RemoveWhere([&](const RetainedEntry& entry) { return Expired(entry, now); },
                     MissReason::kExpired);
}

const RetainedEntry* RetentionIndex::Get(EntryId id) const {
  const auto it = entries_.find(id);
  return it == entries_.end() ? nullptr : &it->second;
}

RetentionStats RetentionIndex::Stats() const {
  return RetentionStats{
      .hits = hits_,
      .misses = misses_,
      .entries = class_counts_,
      .metadata_bytes = metadata_bytes_,
  };
}

// The victim order's key (smaller goes first): expired entries, then
// superseded continuations past their grace, then the least recently
// refreshed; ids break ties.
RetentionIndex::VictimRank RetentionIndex::VictimKey(const RetainedEntry& entry,
                                                     RetentionClock::time_point now) const {
  return std::tuple(!Expired(entry, now), !PastGrace(entry), entry.last_refresh, entry.id);
}

std::vector<EntryId> RetentionIndex::Victims(RetentionClock::time_point now) const {
  std::vector<const RetainedEntry*> order;
  order.reserve(entries_.size());
  for (const auto& [id, entry] : entries_) order.push_back(&entry);
  std::ranges::sort(order, [&](const RetainedEntry* a, const RetainedEntry* b) {
    return VictimKey(*a, now) < VictimKey(*b, now);
  });
  std::vector<EntryId> out;
  out.reserve(order.size());
  for (const RetainedEntry* entry : order) out.push_back(entry->id);
  return out;
}

// Makes room for one more entry of `entry_class` under the count caps
// (continuations: the scope's share first, then the total), in victim
// order within the class.
std::vector<EndedEntry> RetentionIndex::MakeRoom(EntryClass entry_class, std::string_view scope,
                                                 RetentionClock::time_point now) {
  std::vector<EndedEntry> ended;
  for (;;) {
    bool within_scope = false;
    if (entry_class == EntryClass::kPrefix) {
      if (class_counts_[ClassIndex(entry_class)] < bounds_.prefix_entries) break;
    } else {
      const auto it = scope_counts_.find(std::string(scope));
      within_scope =
          it != scope_counts_.end() && it->second >= bounds_.continuation_entries_per_scope;
      if (!within_scope && class_counts_[ClassIndex(entry_class)] < bounds_.continuation_entries) {
        break;
      }
    }
    const RetainedEntry* victim = nullptr;
    for (const auto& [id, entry] : entries_) {
      if (entry.entry_class != entry_class || (within_scope && entry.scope != scope)) continue;
      if (victim == nullptr || VictimKey(entry, now) < VictimKey(*victim, now)) victim = &entry;
    }
    if (victim == nullptr) break;  // unreachable: a cap is positive
    ended.push_back(
        Remove(victim->id, Expired(*victim, now) ? MissReason::kExpired : MissReason::kEvicted));
  }
  return ended;
}

RetainedEntry& RetentionIndex::Insert(RetainedEntry entry) {
  entry.id = ++sequence_;
  metadata_bytes_ += MetadataBytes(entry);
  ++class_counts_[ClassIndex(entry.entry_class)];
  if (entry.entry_class == EntryClass::kContinuation) ++scope_counts_[entry.scope];
  const EntryId id = entry.id;
  return entries_.emplace(id, std::move(entry)).first->second;
}

EndedEntry RetentionIndex::Remove(EntryId id, MissReason reason) {
  auto node = entries_.extract(id);
  RetainedEntry& entry = node.mapped();
  metadata_bytes_ -= MetadataBytes(entry);
  --class_counts_[ClassIndex(entry.entry_class)];
  if (entry.entry_class == EntryClass::kContinuation) {
    const auto it = scope_counts_.find(entry.scope);
    if (--it->second == 0) scope_counts_.erase(it);
  }
  // Remember, by digest only, what ended and why, for the miss reasons of
  // later requests that would have reused it.
  const std::size_t length =
      entry.entry_class == EntryClass::kContinuation ? entry.input_end : entry.length();
  const PrefixEndpointKey key = ComputePrefixEndpointKey(
      ArtifactOnly(entry.artifact_id, entry.conditioning), entry.tokens, length);
  Tombstone tombstone{
      .entry_class = entry.entry_class,
      .reason = reason,
      .domain_digest = entry.domain_digest,
      .parent = key.parent_digest,
      .endpoint = key.endpoint_digest,
      .length = length,
      .scope = entry.scope,
  };
  metadata_bytes_ += sizeof(Tombstone) + tombstone.scope.size();
  tombstones_.push_back(std::move(tombstone));
  while (tombstones_.size() > bounds_.prefix_entries + bounds_.continuation_entries) {
    metadata_bytes_ -= sizeof(Tombstone) + tombstones_.front().scope.size();
    tombstones_.pop_front();
  }
  return EndedEntry{
      .id = entry.id, .entry_class = entry.entry_class, .state = entry.state, .reason = reason};
}

}  // namespace llmp::runtime
