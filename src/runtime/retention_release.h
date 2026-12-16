// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Release (D-041, D-045; docs/retention-policy.md "Retention, release and
// expiry"): the in-flight request records that carry retention tickets from
// enqueue to retirement, the opaque lineage handles clients close, and the
// publication suppression that keeps a closed or compacted conversation from
// being recreated by a request already queued or running.
//
// Handles are stateless: an HMAC-authenticated encryption of the lineage
// under the caller's scope and a process-ephemeral random key, so the raw
// lineage counter never leaves the process, a handle opens only in the scope
// it was issued to, and there is no handle table to bound or expire. A
// lineage's handle stays meaningful exactly as long as the lineage has
// entries or in-flight requests; afterwards, and after a restart, closing it
// is the same no-op as closing an unknown handle.
//
// A close or a compaction signal sets an idempotent suppression flag on every
// matched request record; the flag follows the request through admission and
// retirement, so its continuation is withheld. Admitted work still completes
// or cancels normally: release never touches admitted state (D-050).
//
// Not thread-safe: it lives beside the RetentionIndex inside D-048's single
// writer, and every call that changes entries takes that index. Records are
// bounded by the caller's queue and admission bounds; each keeps a copy of
// its request's input tokens, which a close matches against released entries.

#ifndef LLMP_RUNTIME_RETENTION_RELEASE_H_
#define LLMP_RUNTIME_RETENTION_RELEASE_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "base/xxh3.h"
#include "runtime/prefix_key.h"
#include "runtime/retention_index.h"

namespace llmp::runtime {

// What a request may retain. kFinal (the final-request flag) publishes no
// continuation and releases the active tip it continued at retirement;
// kNoRetain (the no-retain hint, and Claude Code's `auxiliary` request class
// by default) withholds only its own continuation. Neither refreshes the
// continuation it reuses; both still use, create and refresh shared prefixes.
enum class RetainMode : std::uint8_t { kRetain, kFinal, kNoRetain };

using RequestId = std::uint64_t;

struct TrackedRequest {
  PrefixDomain domain;
  std::string scope;                 // the caller's authorized inference scope (D-042)
  std::vector<std::int32_t> tokens;  // the rendered input
  std::optional<Affinity> affinity;  // ReleaseLedger::HashAffinity of the client's IDs
  RetainMode mode = RetainMode::kRetain;
  bool context_compacted = false;  // the client signalled a compaction (D-045)
};

struct Enqueued {
  RequestId id = 0;
  std::vector<EndedEntry> ended;  // released by the request's compaction signal
};

struct Admission {
  RetentionLookup lookup;
  // The lineage handle to return to the client, only for a request that may
  // leave a continuation entry.
  std::optional<std::string> handle;
};

// What a retiring request processed into state, and where its input ended.
struct Continuation {
  Publication publication;
  std::size_t input_end = 0;
};

struct Retirement {
  std::optional<EntryId> entry;   // the continuation entry published
  bool withheld = false;          // a close or compaction signal covered the request
  std::vector<EndedEntry> ended;  // a final request's release; entries the caps displaced
};

class ReleaseLedger {
 public:
  // Draws the process-ephemeral handle key; fails only without system randomness.
  static std::expected<ReleaseLedger, std::string> Create();

  // Move-only: one ledger owns its key and its requests' records.
  ReleaseLedger(ReleaseLedger&&) noexcept = default;
  ReleaseLedger& operator=(ReleaseLedger&&) noexcept = default;
  ReleaseLedger(const ReleaseLedger&) = delete;
  ReleaseLedger& operator=(const ReleaseLedger&) = delete;
  ~ReleaseLedger() = default;

  // The release affinity of a client's session and agent IDs: fixed-size keyed
  // hashes, so neither ID is stored.
  Affinity HashAffinity(std::string_view session_id,
                        std::optional<std::string_view> agent_id) const;

  // A request arrives (queued or about to be admitted). With a compaction
  // signal, it first releases every continuation entry of its scope and
  // affinity and suppresses every request already tracked with that exact
  // affinity (an absent agent ID matches only absent); the signalled request
  // itself may publish.
  Enqueued Enqueue(RetentionIndex& index, TrackedRequest request, RetentionClock::time_point now);

  // The request is admitted: admission's lookup (it pinned nothing while
  // queued) and its lineage handle. Once per request.
  std::expected<Admission, std::string> Admit(RetentionIndex& index, RequestId id,
                                              RetentionClock::time_point now);

  // The admitted request's ticket, for its shared-prefix publications
  // (RetentionIndex::PublishPrefix); null before admission. Valid until the
  // request retires or is dropped.
  const RetentionTicket* Ticket(RequestId id) const;

  // A successful (or cancelled, with a confirmed prefix) retirement: publishes
  // `continuation` unless the mode or a release withholds it, and applies a
  // final request's release. Ends the record whatever the result.
  std::expected<Retirement, std::string> Retire(RetentionIndex& index, RequestId id,
                                                const std::optional<Continuation>& continuation,
                                                RetentionClock::time_point now);

  // The request leaves without retiring (failed, uncertain completion, left
  // the queue): ends its record and publishes nothing. Unknown ids are a no-op.
  void Drop(RequestId id);

  // Closes a lineage handle (idempotent): releases the lineage's continuation
  // entries and suppresses every tracked request that received the handle or
  // whose input reaches an unexpired released entry's recorded end or the
  // whole input of a request that received it and no earlier close covered.
  // A malformed, unknown,
  // expired, released or foreign handle changes nothing; the caller answers
  // every close alike. Returns the entries ended, whose claims the caller drops.
  std::vector<EndedEntry> Close(RetentionIndex& index, std::string_view scope,
                                std::string_view handle, RetentionClock::time_point now);

  std::size_t size() const noexcept { return records_.size(); }

 private:
  struct Record {
    PrefixDomain domain;
    base::Xxh3Digest domain_digest{};
    std::string scope;
    std::vector<std::int32_t> tokens;
    std::optional<Affinity> affinity;
    RetainMode mode = RetainMode::kRetain;
    std::optional<RetentionTicket> ticket;  // once admitted
    bool withheld = false;
    bool handle_issued = false;  // admission returned its lineage's handle
    bool handle_closed = false;  // a close of that handle already covered it
  };

  using Key = std::array<std::uint8_t, 32>;

  explicit ReleaseLedger(const Key& key) : key_(key) {}

  std::string Handle(std::string_view scope, LineageId lineage) const;
  std::optional<LineageId> Open(std::string_view scope, std::string_view handle) const;
  template <typename Match>
  void Withhold(std::string_view scope, Match match);

  Key key_{};
  RequestId next_id_ = 0;
  std::map<RequestId, Record> records_;
};

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_RETENTION_RELEASE_H_
