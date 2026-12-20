// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/retention_release.h"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <utility>

#include "base/sha256.h"
#include "platform/sockets.h"

namespace llmp::runtime {

namespace {

constexpr std::size_t kTagBytes = 16;
constexpr std::size_t kHandleBytes = kTagBytes + sizeof(std::uint64_t);
constexpr std::string_view kHexDigits = "0123456789abcdef";

void AppendU64(std::vector<std::byte>& out, std::uint64_t value) {
  for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::byte>(value >> (8 * i)));
}

// Length-prefixed, so no two field sequences share an encoding.
void AppendField(std::vector<std::byte>& out, std::string_view field) {
  AppendU64(out, field.size());
  const auto bytes = std::as_bytes(std::span(field));
  out.insert(out.end(), bytes.begin(), bytes.end());
}

std::uint64_t LoadU64(std::span<const std::uint8_t> bytes) {
  std::uint64_t value = 0;
  for (std::size_t i = 0; i < 8; ++i) value |= std::uint64_t{bytes[i]} << (8 * i);
  return value;
}

// The lineage's mask under a handle's tag (the synthetic IV).
std::uint64_t Pad(std::span<const std::uint8_t> key, std::span<const std::uint8_t> tag) {
  std::vector<std::byte> message;
  AppendField(message, "llmp.release.lineage-pad");
  const auto bytes = std::as_bytes(tag);
  message.insert(message.end(), bytes.begin(), bytes.end());
  return LoadU64(base::HmacSha256(key, message));
}

std::array<std::uint8_t, kTagBytes> Tag(std::span<const std::uint8_t> key, std::string_view scope,
                                        LineageId lineage) {
  std::vector<std::byte> message;
  AppendField(message, "llmp.release.lineage-tag");
  AppendField(message, scope);
  AppendU64(message, lineage);
  const base::Sha256Digest mac = base::HmacSha256(key, message);
  std::array<std::uint8_t, kTagBytes> tag{};
  std::ranges::copy(std::span(mac).first(kTagBytes), tag.begin());
  return tag;
}

int HexValue(char c) {
  const std::size_t at = kHexDigits.find(c);
  return at == std::string_view::npos ? -1 : static_cast<int>(at);
}

// Ends released entries; one already past its idle cap as expired, so a
// later miss names the truer reason.
std::vector<EndedEntry> EndReleased(RetentionIndex& index, const std::vector<EntryId>& ids,
                                    RetentionClock::time_point now) {
  std::vector<EndedEntry> ended;
  ended.reserve(ids.size());
  for (EntryId id : ids) {
    const RetainedEntry* entry = index.Get(id);
    const bool expired = entry != nullptr && index.Expired(*entry, now);
    if (auto end = index.End(id, expired ? MissReason::kExpired : MissReason::kReleased)) {
      ended.push_back(*end);
    }
  }
  return ended;
}

}  // namespace

std::expected<ReleaseLedger, std::string> ReleaseLedger::Create() {
  Key key{};
  if (!platform::FillRandom(std::as_writable_bytes(std::span(key)))) {
    return std::unexpected("cannot draw the release handle key from system randomness");
  }
  return ReleaseLedger(key);
}

Affinity ReleaseLedger::HashAffinity(std::string_view session_id,
                                     std::optional<std::string_view> agent_id) const {
  const auto hash = [&](std::string_view label, std::string_view id) {
    std::vector<std::byte> message;
    AppendField(message, label);
    AppendField(message, id);
    const base::Sha256Digest mac = base::HmacSha256(key_, message);
    AffinityHash out{};
    std::ranges::copy(std::span(mac).first(out.size()), out.begin());
    return out;
  };
  Affinity affinity{.session = hash("llmp.release.session", session_id), .agent = std::nullopt};
  if (agent_id) affinity.agent = hash("llmp.release.agent", *agent_id);
  return affinity;
}

// tag || (lineage XOR Pad(tag)), lower-case hex: a deterministic
// authenticated encryption (SIV) of the lineage, bound to the scope.
std::string ReleaseLedger::Handle(std::string_view scope, LineageId lineage) const {
  const auto tag = Tag(key_, scope, lineage);
  std::array<std::uint8_t, kHandleBytes> bytes{};
  std::ranges::copy(tag, bytes.begin());
  const std::uint64_t masked = lineage ^ Pad(key_, tag);
  for (std::size_t i = 0; i < 8; ++i) {
    bytes[kTagBytes + i] = static_cast<std::uint8_t>(masked >> (8 * i));
  }
  std::string hex;
  hex.reserve(2 * bytes.size());
  for (const std::uint8_t byte : bytes) {
    hex.push_back(kHexDigits[byte >> 4]);
    hex.push_back(kHexDigits[byte & 0xf]);
  }
  return hex;
}

std::optional<LineageId> ReleaseLedger::Open(std::string_view scope,
                                             std::string_view handle) const {
  if (handle.size() != 2 * kHandleBytes) return std::nullopt;
  std::array<std::uint8_t, kHandleBytes> bytes{};
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    const int high = HexValue(handle[2 * i]);
    const int low = HexValue(handle[(2 * i) + 1]);
    if (high < 0 || low < 0) return std::nullopt;
    bytes[i] = static_cast<std::uint8_t>((high << 4) | low);
  }
  const std::span<const std::uint8_t> tag = std::span(bytes).first(kTagBytes);
  const LineageId lineage = LoadU64(std::span(bytes).subspan(kTagBytes)) ^ Pad(key_, tag);
  const auto expected = Tag(key_, scope, lineage);
  std::uint8_t differ = 0;  // constant time
  for (std::size_t i = 0; i < kTagBytes; ++i) {
    differ = static_cast<std::uint8_t>(differ | (expected[i] ^ tag[i]));
  }
  if (differ != 0 || lineage == 0) return std::nullopt;
  return lineage;
}

// Sets the suppression flag of every tracked request of `scope` that
// `match`es (idempotent).
template <typename Match>
void ReleaseLedger::Withhold(std::string_view scope, Match match) {
  for (auto& [id, record] : records_) {
    if (!record.withheld && record.scope == scope && match(record)) record.withheld = true;
  }
}

Enqueued ReleaseLedger::Arrive(RetentionIndex& index, ArrivingRequest request,
                               RetentionClock::time_point now) {
  Enqueued out;
  if (request.context_compacted && request.affinity) {
    // By affinity alone: a subagent's fork of the compacted conversation
    // (another agent ID) keeps its continuation.
    const Affinity affinity = *request.affinity;
    Withhold(request.scope, [&](const Record& record) { return record.affinity == affinity; });
    out.ended = EndReleased(index, index.AffinityEntries(request.scope, affinity), now);
  }
  out.id = ++next_id_;
  Record record;
  record.scope = std::move(request.scope);
  record.affinity = request.affinity;
  record.mode = request.mode;
  records_.emplace(out.id, std::move(record));
  return out;
}

std::expected<void, std::string> ReleaseLedger::Render(RequestId id, PrefixDomain domain,
                                                       std::vector<std::int32_t> tokens) {
  const auto it = records_.find(id);
  if (it == records_.end()) return std::unexpected("unknown request");
  Record& record = it->second;
  if (record.rendered) return std::unexpected("the request's input was already rendered");
  record.domain = std::move(domain);
  record.domain_digest = ComputePrefixDomainDigest(record.domain);
  record.tokens = std::move(tokens);
  record.rendered = true;
  // The closes that arrived while it waited, as they would have matched it.
  const auto reaches = [&](const ReachedInput& reached) {
    return ReachesInput(record.domain_digest, record.domain.conditioning, record.tokens,
                        reached.domain_digest, reached.conditioning, reached.tokens);
  };
  for (const Reached& close : record.closes_since) {
    if (record.withheld) break;
    record.withheld = std::ranges::any_of(*close, reaches);
  }
  record.closes_since.clear();
  return {};
}

Enqueued ReleaseLedger::Enqueue(RetentionIndex& index, TrackedRequest request,
                                RetentionClock::time_point now) {
  Enqueued out = Arrive(index,
                        ArrivingRequest{.scope = std::move(request.scope),
                                        .affinity = request.affinity,
                                        .mode = request.mode,
                                        .context_compacted = request.context_compacted},
                        now);
  (void)Render(out.id, std::move(request.domain), std::move(request.tokens));  // a fresh record
  return out;
}

std::expected<Admission, std::string> ReleaseLedger::Admit(RetentionIndex& index, RequestId id,
                                                           RetentionClock::time_point now) {
  const auto it = records_.find(id);
  if (it == records_.end()) return std::unexpected("unknown request");
  Record& record = it->second;
  if (record.ticket) return std::unexpected("the request was already admitted");
  if (!record.rendered) return std::unexpected("the request's input is not rendered");
  // A withheld request is treated as no-retain: its lookup refreshes no
  // continuation and it gets no handle.
  const bool retains = record.mode == RetainMode::kRetain && !record.withheld;
  Admission out;
  out.lookup = index.Lookup(RetentionQuery{.domain = record.domain,
                                           .scope = record.scope,
                                           .tokens = record.tokens,
                                           .refreshes_continuation = retains},
                            now);
  record.ticket = out.lookup.ticket;
  if (retains) {
    out.handle = Handle(record.scope, record.ticket->lineage);
    record.handle_issued = true;
  }
  return out;
}

const RetentionTicket* ReleaseLedger::Ticket(RequestId id) const {
  const auto it = records_.find(id);
  return it == records_.end() || !it->second.ticket ? nullptr : &*it->second.ticket;
}

std::expected<Retirement, std::string> ReleaseLedger::Retire(
    RetentionIndex& index, RequestId id, const std::optional<Continuation>& continuation,
    RetentionClock::time_point now) {
  auto node = records_.extract(id);
  if (node.empty()) return std::unexpected("unknown request");
  const Record& record = node.mapped();
  if (!record.ticket) return std::unexpected("a request retires only after admission");
  Retirement out;
  out.withheld = record.withheld;
  if (record.mode == RetainMode::kFinal) {
    // Releases the tip it continued if that is still the same active tip (a
    // close or compaction may have ended it already).
    if (auto released = index.RetireFinal(*record.ticket, now)) out.ended.push_back(*released);
  } else if (record.mode == RetainMode::kRetain && !record.withheld && continuation) {
    auto published = index.PublishContinuation(*record.ticket, continuation->publication,
                                               continuation->input_end, record.affinity, now);
    if (!published) return std::unexpected(published.error());
    out.entry = published->entry;
    out.ended = std::move(published->ended);
  }
  return out;
}

bool ReleaseLedger::Publishes(RequestId id) const {
  const auto it = records_.find(id);
  return it != records_.end() && it->second.ticket && it->second.mode == RetainMode::kRetain &&
         !it->second.withheld;
}

std::optional<ReleaseLedger::ReleaseKey> ReleaseLedger::ReleaseKeyOf(RequestId id) const {
  const auto it = records_.find(id);
  if (it == records_.end() || !it->second.ticket || it->second.mode != RetainMode::kRetain ||
      it->second.withheld) {
    return std::nullopt;
  }
  return ReleaseKey{.scope = it->second.scope,
                    .affinity = it->second.affinity,
                    .lineage = it->second.ticket->lineage};
}

void ReleaseLedger::Drop(RequestId id) { records_.erase(id); }

std::vector<EndedEntry> ReleaseLedger::Close(RetentionIndex& index, std::string_view scope,
                                             std::string_view handle,
                                             RetentionClock::time_point now) {
  const std::optional<LineageId> lineage = Open(scope, handle);
  if (!lineage) return {};
  const std::vector<EntryId> ids = index.LineageEntries(scope, *lineage);
  // An expired entry covers nothing (as if maintenance had already swept
  // it), but the close still ends it, as expired.
  std::vector<const RetainedEntry*> live;
  live.reserve(ids.size());
  for (EntryId id : ids) {
    const RetainedEntry* entry = index.Get(id);
    if (entry != nullptr && !index.Expired(*entry, now)) live.push_back(entry);
  }
  // Requests that were issued the handle, and those (queued ones above all)
  // whose input reaches a live released entry's recorded end or the whole
  // input of a holder no earlier close covered (a retry or next turn of a
  // turn still in flight, which has published nothing yet). A request that
  // arrived after an earlier close of the handle is a new conversation.
  const auto holds = [&](const Record& record) {
    return record.handle_issued && record.ticket->lineage == *lineage;
  };
  std::vector<const Record*> holders;
  for (const auto& [id, record] : records_) {
    if (record.scope == scope && holds(record) && !record.handle_closed) {
      holders.push_back(&record);
    }
  }
  // A request not yet rendered keeps those inputs, matched when it is
  // (Render); one list, shared by every such request of the scope.
  Reached reached;
  for (auto& [id, record] : records_) {
    if (record.rendered || record.withheld || record.scope != scope) continue;
    if (!reached) {
      auto inputs = std::make_shared<std::vector<ReachedInput>>();
      for (const RetainedEntry* entry : live) {
        if (entry->entry_class != EntryClass::kContinuation ||
            entry->input_end > entry->tokens.size()) {
          continue;  // matches nothing (ReachesInputEnd)
        }
        inputs->push_back({.domain_digest = entry->domain_digest,
                           .conditioning = entry->conditioning,
                           .tokens = {entry->tokens.begin(),
                                      entry->tokens.begin() +
                                          static_cast<std::ptrdiff_t>(entry->input_end)}});
      }
      for (const Record* holder : holders) {
        inputs->push_back({.domain_digest = holder->domain_digest,
                           .conditioning = holder->domain.conditioning,
                           .tokens = holder->tokens});
      }
      if (inputs->empty()) break;  // nothing a rendering could reach
      reached = std::move(inputs);
    }
    record.closes_since.push_back(reached);
  }
  Withhold(scope, [&](const Record& record) {
    if (!record.rendered) return false;  // matched at its Render
    return holds(record) ||
           std::ranges::any_of(live,
                               [&](const RetainedEntry* entry) {
                                 return ReachesInputEnd(*entry, record.domain_digest,
                                                        record.domain.conditioning, record.tokens);
                               }) ||
           std::ranges::any_of(holders, [&](const Record* holder) {
             return ReachesInput(record.domain_digest, record.domain.conditioning, record.tokens,
                                 holder->domain_digest, holder->domain.conditioning,
                                 holder->tokens);
           });
  });
  for (auto& [id, record] : records_) {
    if (record.scope == scope && holds(record)) record.handle_closed = true;
  }
  return EndReleased(index, ids, now);
}

}  // namespace llmp::runtime
