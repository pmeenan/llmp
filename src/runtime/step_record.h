// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_RUNTIME_STEP_RECORD_H_
#define LLMP_RUNTIME_STEP_RECORD_H_

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

#include "execution/step_shape.h"
#include "runtime/pair_protocol.h"
namespace llmp::runtime::pair {
enum class Verb : std::uint8_t {
  kSelectSlots,
  kClear,
  kFork,
  kForkEntry,
  kSnapshotEntry,
  kAccept,
  kDiscardVerify,
  kSettle,
  kSaveTapRows,
  kRestoreTapRows,
  kSpill,
  kRestore,
  kDrop,
  kDropCorrupt,
  kReleaseModel
};
// Step inputs are per row, slots and entry IDs per batch member.
// State verbs carry source then destination IDs and optional row ranges.
struct StepRecord {
  std::uint32_t rows{};
  std::uint32_t outputs{};
  std::uint32_t batch{};
  bool greedy{};
  execution::Phase phase{};
  std::vector<std::uint32_t> token_ids{};
  std::vector<std::uint32_t> positions{};
  std::vector<std::uint32_t> slot_ids{};
  std::uint64_t seed{};
  float temperature{};
  float top_p{};
  std::uint32_t top_k{};
  std::vector<std::uint64_t> pair_entry_ids{};
  std::uint64_t positions_hash{};
  std::vector<std::uint32_t> segment_rows{}, segment_outputs{}, read_cells{}, flags{};
  std::uint32_t read_align = 256;
  bool row_invariant = false;
  // SHA-256 of the prefix for one slot. For joined steps hash each
  // ordered (prefix length, prefix SHA-256) pair.
  std::string history_digest{};
  std::uint16_t stage{};
  bool advance = true;
  std::uint64_t txn_id{};
  std::vector<std::uint32_t> feature_kind{}, feature_position{}, history_sizes{}, history_tokens{};
  // Up to two predictions. Each starts with alignment, flags (row invariant 1,
  // verify 2, decode 4) and segment count,
  // followed by (slot, past, rows, outputs, read cells, flags) per owner.
  std::vector<std::uint32_t> ahead{};
  bool operator==(const StepRecord&) const = default;
};
struct StateRecord {
  Verb verb{};
  std::vector<std::uint32_t> slot_ids{};
  std::vector<std::uint64_t> pair_entry_ids{};
  std::uint64_t positions_hash{};
  std::uint32_t rows{};
  std::uint32_t offset{};
  std::vector<std::uint32_t> tap_rows{};
  std::uint64_t txn_id{};
  std::vector<std::uint32_t> keep{};
  bool operator==(const StateRecord&) const = default;
};
// Variant order is the wire tag in version 0.
using Record = std::variant<StepRecord, StateRecord>;
std::optional<Bytes> EncodeRecord(const Record& value);
std::optional<Record> DecodeRecord(std::span<const std::uint8_t> bytes);

}  // namespace llmp::runtime::pair
#endif  // LLMP_RUNTIME_STEP_RECORD_H_
