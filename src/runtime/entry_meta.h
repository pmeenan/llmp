// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// What an entry spilled onto the entry store (runtime/spill_store.h)
// carries of its own beside its blocks (M6 R5b2c, R5b2f3,
// spill::EntrySpec::meta): its retention identity (class, prefix domain,
// restore points, scope, input end, release affinity hashes) and per-stage
// state description (`stages`: always non-empty, stage 0 is the target;
// each stage carries its sealed count, packing flag, shared/private block
// counts, and region/pack-order block indices in store order).
//
// Conversation spills (`conversation == true`, R5b2f3) carry the slot and
// saved DraftSchedule words so non-entry, snapshot-contract, paused-request,
// swap and eviction write-backs share the one durable entry store format.
//
// The encoding is strict JSON in a string the record quotes: an object of
// exactly its fields, parsed with bounds, anything else refused (the entry
// is then not adopted).

#ifndef LLMP_RUNTIME_ENTRY_META_H_
#define LLMP_RUNTIME_ENTRY_META_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "engine/tap_rows.h"
#include "runtime/retention_index.h"

namespace llmp::runtime {

struct EntryStageMeta {
  std::uint32_t count = 0;              // sealed positions this stage holds (0: none claimed)
  bool packed = false;                  // private blocks hold packed snapshot copies
  std::uint32_t shared_blocks = 0;      // count of shared whole blocks for this stage
  std::uint32_t private_blocks = 0;     // count of private blocks for this stage
  std::vector<std::uint64_t> blocks{};  // region (or pack order) indices, shared then private
  // The two per-row feature spans beside a conversation's saved tap cells.
  engine::TapRows held{}, previous{};
  std::uint32_t lag = 0;  // saved cells beyond the drafter's catch-up cursor
  bool operator==(const EntryStageMeta&) const noexcept = default;
};

struct PairEntry {
  std::uint64_t pair_entry_id{};
  std::string pair_digest{};
  std::uint32_t rank{};
  std::uint64_t positions_hash{};
  bool operator==(const PairEntry&) const = default;
};
struct EntryMeta {
  std::optional<PairEntry> pair{};
  EntryClass entry_class = EntryClass::kContinuation;
  PrefixDomain domain;
  RestorePoints restore;
  std::size_t input_end = 0;
  std::string scope;
  std::optional<Affinity> affinity;
  // Unified per-stage description (always non-empty; stage 0 is the target).
  std::vector<EntryStageMeta> stages{};
  // R5b2f3: true for a branch conversation spill (snapshot-contract,
  // past-/no-entry, paused-request, swap/eviction write-back) not registered
  // in RetentionIndex.
  bool conversation = false;
  std::uint32_t slot = 0;
  std::vector<std::uint64_t> decoding{};  // DraftSchedule::Save() words when conversation is true

  std::uint32_t count() const noexcept { return stages.empty() ? 0U : stages[0].count; }
  bool any_packed() const noexcept { return std::ranges::any_of(stages, &EntryStageMeta::packed); }
  std::size_t total_shared() const noexcept {
    std::size_t sum = 0;
    for (const auto& s : stages) sum += s.shared_blocks;
    return sum;
  }
  std::size_t total_private() const noexcept {
    std::size_t sum = 0;
    for (const auto& s : stages) sum += s.private_blocks;
    return sum;
  }
};

std::string EncodeEntryMeta(const EntryMeta& meta);
std::expected<EntryMeta, std::string> ParseEntryMeta(std::string_view text);

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_ENTRY_META_H_
