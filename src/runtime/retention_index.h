// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The retention index (D-024, D-031, D-055; docs/retention-policy.md): the
// host-side record of retained shared-prefix and continuation entries, their
// identity, restore points, lineages and branches, the two-turn supersession
// grace window, idle expiry, entry-count caps and miss reasons. It never
// interprets state: an entry names its state by an opaque handle that the
// catalog's retention claims (R2) resolve to blocks and bytes, and every entry
// the index ends is handed back so its claims can be dropped. Admitted state
// is outside it entirely (D-050): a lookup pins nothing, and ending an entry
// never touches a request that forked from it.
//
// Not thread-safe: it lives inside D-048's single writer, where lookup,
// protection and promotion form one transaction.
//
// It replaces, when serving adopts it (M6 slice R4): turn_reuse.h's
// branch-local turn boundaries, PrefixBucketTable and Llm's shared-prefix
// checkpoint list (serving.h), and the cohort's reuse-based branch choice
// (service_cohort.cc).

#ifndef LLMP_RUNTIME_RETENTION_INDEX_H_
#define LLMP_RUNTIME_RETENTION_INDEX_H_

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "base/xxh3.h"
#include "runtime/prefix_key.h"

namespace llmp::runtime {

// The idle clock, which keeps running through system suspend (D-055;
// platform::SinceBoot).
struct RetentionClock {
  using duration = std::chrono::nanoseconds;
  using rep = duration::rep;
  using period = duration::period;
  using time_point = std::chrono::time_point<RetentionClock>;
  static constexpr bool is_steady = true;
  static time_point now() noexcept;
};

// docs/retention-policy.md "Bounds and defaults" (M0 idle caps, M5-exit
// counts). `[memory] retention_hours` sets both idle caps until the
// configuration names them separately.
struct RetentionBounds {
  RetentionClock::duration continuation_idle = std::chrono::hours(168);  // T_cont
  RetentionClock::duration prefix_idle = std::chrono::hours(168);        // T_prefix
  std::size_t prefix_entries = 256;                                      // N_prefix, node-wide
  std::size_t continuation_entries = 1024;                               // N_cont, all scopes
  std::size_t continuation_entries_per_scope = 256;  // each caller scope's share of N_cont
  std::size_t min_prefix_tokens = 256;               // L_prefix
};

// The longest idle cap the configuration accepts (`retention_hours` 8,760).
inline constexpr RetentionClock::duration kMaxRetentionIdle = std::chrono::hours(8760);

enum class EntryClass : std::uint8_t { kPrefix, kContinuation };

// Why a request reused less than an entry once held for it (D-055
// "Misses, fallback and reporting"). kNone: nothing better was retained.
enum class MissReason : std::uint8_t {
  kNone,
  kExpired,
  kReleased,
  kEvicted,
  kSpillFull,
  kWriteBudget,
  kIncompatibleIdentity,
  kInsufficientCoverage,
  kIntegrityFailure,
};
inline constexpr std::size_t kMissReasons = 9;
std::string_view MissReasonName(MissReason reason) noexcept;

// Where an entry's state can resume, as its representation's adapter
// declares ("Restore boundaries"). kAnyPosition: any m with
// `lowest_resume <= m <= length` (full-attention KV: 0; sliding window: the
// first position whose whole window the entry still holds). kSnapshots:
// exactly the recorded snapshot endpoints (recurrent, compressed and hybrid
// state), ascending, each in [1, length]. An unvalidated representation
// publishes nothing.
struct RestorePoints {
  enum class Rule : std::uint8_t { kAnyPosition, kSnapshots };
  Rule rule = Rule::kAnyPosition;
  std::size_t lowest_resume = 0;
  std::vector<std::size_t> snapshots;

  // The largest resumable position in [1, limit], if any.
  std::optional<std::size_t> Resume(std::size_t limit) const;
};

// Opaque: the catalog's handle for the state an entry claims (R2).
using StateHandle = std::uint64_t;
using EntryId = std::uint64_t;
using LineageId = std::uint64_t;

// Release affinity (D-045): fixed-size keyed hashes of the session and agent
// IDs, computed by the caller; the index never sees the IDs.
using AffinityHash = std::array<std::uint8_t, 16>;
struct Affinity {
  AffinityHash session{};
  std::optional<AffinityHash> agent;  // absent matches only absent
  bool operator==(const Affinity&) const noexcept = default;
};

struct RetainedEntry {
  EntryId id = 0;  // never reused
  EntryClass entry_class = EntryClass::kPrefix;
  StateHandle state = 0;
  base::Xxh3Digest domain_digest{};
  std::string artifact_id;
  std::vector<ConditioningInput> conditioning;  // positions below the length
  std::vector<std::int32_t> tokens;
  std::vector<base::Xxh3Digest> chain;  // ComputePrefixBlockChain(domain, tokens)
  RestorePoints restore;
  RetentionClock::time_point last_refresh;
  // Continuations only.
  std::size_t input_end = 0;  // where the admitted request's input ended
  std::string scope;
  LineageId lineage = 0;
  std::uint64_t branch = 0;
  bool tip = true;               // false once superseded
  std::uint8_t grace_turns = 0;  // superseded: continuation turns of grace left
  std::optional<Affinity> affinity;

  std::size_t length() const noexcept { return tokens.size(); }
};

// A superseded continuation past its two-turn grace window: demoted ahead of
// active tips (R6's victim order).
bool PastGrace(const RetainedEntry& entry);

// Whether an input under `domain_digest` and `conditioning` whose tokens are
// `tokens` reaches a non-empty `reached` input: it holds exactly its tokens,
// and under the same domain its media, through `reached`'s end (D-055 "Release").
bool ReachesInput(const base::Xxh3Digest& domain_digest,
                  std::span<const ConditioningInput> conditioning,
                  std::span<const std::int32_t> tokens, const base::Xxh3Digest& reached_digest,
                  std::span<const ConditioningInput> reached_conditioning,
                  std::span<const std::int32_t> reached);

// ReachesInput for continuation `entry`'s recorded input end.
bool ReachesInputEnd(const RetainedEntry& entry, const base::Xxh3Digest& domain_digest,
                     std::span<const ConditioningInput> conditioning,
                     std::span<const std::int32_t> tokens);

struct EndedEntry {
  EntryId id = 0;
  EntryClass entry_class = EntryClass::kPrefix;
  StateHandle state = 0;
  MissReason reason = MissReason::kNone;
};

struct RetentionQuery {
  const PrefixDomain& domain;
  std::string_view scope;  // the caller's authorized inference scope (D-042)
  std::span<const std::int32_t> tokens;
  // false for final, no-retain and auxiliary requests: their hit never
  // refreshes the continuation entry it continues.
  bool refreshes_continuation = true;
};

// What admission carries to retirement. Holds no entry: an entry ended in
// between is simply not superseded. Serving keeps it in ReleaseLedger, which
// withholds a continuation that a close or compaction signal covered; only
// the ledger publishes continuations.
struct RetentionTicket {
  PrefixDomain domain;
  std::string scope;
  LineageId lineage = 0;  // continued, or newly started
  std::optional<EntryId> continued;
};

struct RetentionHit {
  EntryId entry = 0;
  EntryClass entry_class = EntryClass::kPrefix;
  StateHandle state = 0;
  std::size_t reuse = 0;   // tokens of state reused (< the prompt's length)
  bool continues = false;  // continuation reused through its recorded input end
};

struct RetentionLookup {
  std::optional<RetentionHit> hit;
  MissReason reason = MissReason::kNone;
  RetentionTicket ticket;
  // R5b6: all shared-prefix entries refreshed by this lookup (a longer hit
  // also refreshes shorter prefixes it covers).
  std::vector<EntryId> refreshed_prefixes{};
};

struct Publication {
  std::span<const std::int32_t> tokens;
  RestorePoints restore;
  StateHandle state = 0;
};

struct PublishResult {
  EntryId entry = 0;
  bool created = true;            // false: an equal entry was refreshed instead; its state stands
  std::vector<EndedEntry> ended;  // displaced by the entry-count caps
};

// R5b2c: an entry an earlier process spilled and kept, as its record
// describes it (spill::EntrySpec::meta): adopted at startup with its state
// on the entry store. Its idle clock runs from `last_refresh`.
struct AdoptedEntry {
  EntryClass entry_class = EntryClass::kContinuation;
  PrefixDomain domain;
  std::vector<std::int32_t> tokens;
  RestorePoints restore;
  RetentionClock::time_point last_refresh;
  std::size_t input_end = 0;  // continuations only
  std::string scope;
  std::optional<Affinity> affinity;
};

struct RetentionStats {
  std::array<std::uint64_t, 2> hits{};  // by EntryClass
  std::array<std::uint64_t, kMissReasons> misses{};
  std::array<std::size_t, 2> entries{};
  std::size_t metadata_bytes = 0;
};

// Shared-prefix entry ends for a request that covered `covered` tokens
// ("Shared-prefix boundaries"): the leading segment's end and at most four of
// the client's cache breakpoints inside it, those the request covered, each
// moved to the largest
// resumable position at or below it that is a whole `block_tokens` multiple
// (1 for representations without blocks), dropped below `min_tokens`;
// ascending, unique.
std::vector<std::size_t> SharedPrefixEnds(std::size_t segment_end,
                                          std::span<const std::size_t> breakpoints,
                                          std::size_t covered, const RestorePoints& restore,
                                          std::size_t block_tokens, std::size_t min_tokens);

class RetentionIndex {
 public:
  static std::expected<RetentionIndex, std::string> Create(const RetentionBounds& bounds);

  // Admission's lookup: the longest valid reuse across both classes within
  // identity (continuations within scope), refreshing what the hit's class
  // rules allow. Never ends an entry: an expired one only misses.
  RetentionLookup Lookup(const RetentionQuery& query, RetentionClock::time_point now);

  // A retiring request's continuation entry: it supersedes the continued
  // entry if that is still the same active tip, else starts a new branch in
  // the ticket's lineage. `input_end` is where the request's input ended
  // (the rest is its generated tail, which a client may return rewritten): a
  // later request whose reuse reaches it continues this entry, so its state
  // must resume there.
  std::expected<PublishResult, std::string> PublishContinuation(const RetentionTicket& ticket,
                                                                const Publication& publication,
                                                                std::size_t input_end,
                                                                std::optional<Affinity> affinity,
                                                                RetentionClock::time_point now);

  // A shared-prefix entry at one of SharedPrefixEnds. Only a request that
  // did not continue a continuation entry may publish one.
  std::expected<PublishResult, std::string> PublishPrefix(const RetentionTicket& ticket,
                                                          const Publication& publication,
                                                          RetentionClock::time_point now);
  // R5b6: refreshes an existing unexpired shared-prefix entry equal to
  // `tokens` under `domain` without creating or claiming state. Returns the
  // refreshed entry's id, if any.
  std::optional<EntryId> RefreshPrefix(const PrefixDomain& domain,
                                       std::span<const std::int32_t> tokens,
                                       RetentionClock::time_point now);
  // BP-19: publishes or refreshes a scoped continuation snapshot (never global
  // kPrefix, D-055) at `tokens`' end within `ticket.scope` and
  // `ticket.lineage` without requiring `!ticket.continued` and without
  // superseding `ticket.continued`.
  std::optional<EntryId> RefreshScopedSnapshot(
      const PrefixDomain& domain, std::string_view scope, LineageId lineage,
      std::span<const std::int32_t> tokens, RetentionClock::time_point now,
      const std::function<bool(EntryId)>& accept = {});
  std::expected<PublishResult, std::string> PublishScopedSnapshot(
      const RetentionTicket& ticket, const Publication& publication,
      std::optional<Affinity> affinity, RetentionClock::time_point now,
      const std::function<bool(EntryId)>& accept = {});
  // BP-19: read-only lookup for the longest unexpired shared-prefix entry
  // matching `tokens` strictly below its final token under `domain`.
  // When `accept` is provided, only entries for which it returns true qualify.
  struct PrefixHit {
    EntryId entry = 0;
    StateHandle state = 0;
    std::size_t length = 0;
  };
  std::optional<PrefixHit> FindLongestPrefix(const PrefixDomain& domain,
                                             std::span<const std::int32_t> tokens,
                                             RetentionClock::time_point now,
                                             const std::function<bool(EntryId)>& accept = {}) const;
  std::size_t min_prefix_tokens() const noexcept { return bounds_.min_prefix_tokens; }

  // An entry adopted from an earlier process (startup, R5b2c): validated as
  // a publication of its class is, a new lineage and branch of its own (an
  // earlier process's handles name nothing here), the count caps making
  // room. Its state is 0: the caller's (the entry store's).
  std::expected<PublishResult, std::string> Adopt(const AdoptedEntry& adopted,
                                                  RetentionClock::time_point now);

  // A final request's retirement: releases the entry it continued if that is
  // still the same active tip.
  std::optional<EndedEntry> RetireFinal(const RetentionTicket& ticket,
                                        RetentionClock::time_point now);

  // What a close or a compaction signal releases (D-041, D-045): the
  // continuation entries of `scope` in `lineage`, or with `affinity`; none
  // for a foreign or unknown one. ReleaseLedger ends them with End, after
  // matching the requests they suppress.
  std::vector<EntryId> LineageEntries(std::string_view scope, LineageId lineage) const;
  std::vector<EntryId> AffinityEntries(std::string_view scope, const Affinity& affinity) const;

  // Ends one entry for a reason found outside the index (capacity, spill,
  // integrity); unknown ids end nothing.
  std::optional<EndedEntry> End(EntryId id, MissReason reason);
  // An artifact removed or replaced: every entry that depends on it.
  std::vector<EndedEntry> InvalidateArtifact(std::string_view artifact_id);
  // Maintenance: ends every entry past its idle cap.
  std::vector<EndedEntry> Sweep(RetentionClock::time_point now);
  // Every entry, both classes, in the victim order (D-055 "Victims, spill
  // and exhaustion"; M6 R6): entries past their idle cap first, then
  // superseded continuations past their two-turn grace window, then the
  // least recently refreshed. The count caps evict in this order within a
  // class; serving's M_state cap and the reclaim order across classes.
  std::vector<EntryId> Victims(RetentionClock::time_point now) const;

  // Past its class's idle cap: ended for lookup whether or not swept.
  bool Expired(const RetainedEntry& entry, RetentionClock::time_point now) const;
  const RetainedEntry* Get(EntryId id) const;
  RetentionStats Stats() const;

 private:
  struct Tombstone {
    EntryClass entry_class = EntryClass::kPrefix;
    MissReason reason = MissReason::kNone;
    base::Xxh3Digest domain_digest{};
    // ComputePrefixEndpointKey under the artifact and media alone, at the
    // point a later request would have reused through (a continuation's
    // input end, a prefix's end): matches the same tokens under another plan.
    base::Xxh3Digest parent{};
    base::Xxh3Digest endpoint{};
    std::size_t length = 0;
    std::string scope;
  };

  explicit RetentionIndex(const RetentionBounds& bounds) : bounds_(bounds) {}

  using VictimRank = std::tuple<bool, bool, RetentionClock::time_point, EntryId>;
  VictimRank VictimKey(const RetainedEntry& entry, RetentionClock::time_point now) const;
  RetainedEntry* ContinuedTip(const RetentionTicket& ticket, RetentionClock::time_point now);
  MissReason ExplainShortfall(const RetentionQuery& query, std::size_t reuse, std::size_t lost,
                              MissReason lost_reason) const;
  std::vector<EndedEntry> MakeRoom(EntryClass entry_class, std::string_view scope,
                                   RetentionClock::time_point now);
  RetainedEntry& Insert(RetainedEntry entry);
  EndedEntry Remove(EntryId id, MissReason reason);
  template <typename Match>
  std::vector<EndedEntry> RemoveWhere(Match match, MissReason reason);
  template <typename Match>
  std::vector<EntryId> ContinuationsWhere(std::string_view scope, Match match) const;

  RetentionBounds bounds_;
  std::uint64_t sequence_ = 0;  // ids, lineages and branches
  std::map<EntryId, RetainedEntry> entries_;
  std::unordered_map<std::string, std::size_t> scope_counts_;
  std::array<std::size_t, 2> class_counts_{};
  std::deque<Tombstone> tombstones_;  // bounded by the two entry caps
  std::size_t metadata_bytes_ = 0;
  std::array<std::uint64_t, 2> hits_{};
  std::array<std::uint64_t, kMissReasons> misses_{};
};

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_RETENTION_INDEX_H_
