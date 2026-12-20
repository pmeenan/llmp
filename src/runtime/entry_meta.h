// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// What a retained entry spilled onto the entry store (runtime/spill_store.h)
// carries of its own beside its blocks (M6 R5b2c, spill::EntrySpec::meta):
// its retention identity (class, prefix domain, restore points, scope,
// input end, release affinity hashes) and where each of its store blocks
// lies in its state (its state's region extent, in the store's block
// order: its shared lineage, then its private blocks), and the count its
// blocks hold. Kept verbatim in the entry's record, so the next process can
// register it again (startup adoption) and restore it into a branch. No
// prompt text: the tokens are the record's own, as before; affinity is the
// keyed hash the ledger already holds (D-045).
//
// The encoding is strict JSON in a string the record quotes: an object of
// exactly its fields, parsed with bounds, anything else refused (the entry
// is then not adopted).

#ifndef LLMP_RUNTIME_ENTRY_META_H_
#define LLMP_RUNTIME_ENTRY_META_H_

#include <cstdint>
#include <expected>
#include <string>
#include <string_view>
#include <vector>

#include "runtime/retention_index.h"

namespace llmp::runtime {

struct EntryStageMeta {
  std::uint32_t count = 0;              // sealed positions this stage holds (0: none claimed)
  bool packed = false;                  // private blocks hold packed snapshot copies
  std::uint32_t shared_blocks = 0;      // count of shared whole blocks for this stage
  std::uint32_t private_blocks = 0;     // count of private blocks for this stage
  std::vector<std::uint64_t> blocks{};  // region (or pack order) indices, shared then private
  bool operator==(const EntryStageMeta&) const noexcept = default;
};

struct EntryMeta {
  EntryClass entry_class = EntryClass::kContinuation;
  PrefixDomain domain;
  RestorePoints restore;
  std::size_t input_end = 0;
  std::string scope;
  std::optional<Affinity> affinity;
  std::uint32_t count = 0;            // the positions its blocks hold
  std::vector<std::uint64_t> blocks;  // each store block's region (or pack order) index
  bool packed = false;                // R5b5: private blocks hold packed snapshot copies
  // R5b2f2: per-stage metadata for multi-stage entries (empty for single-stage).
  std::vector<EntryStageMeta> stages{};
};

std::string EncodeEntryMeta(const EntryMeta& meta);
std::expected<EntryMeta, std::string> ParseEntryMeta(std::string_view text);

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_ENTRY_META_H_
