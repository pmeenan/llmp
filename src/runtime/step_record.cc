// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/step_record.h"

#include "runtime/pair_codec.h"
namespace llmp::runtime::pair {
namespace {
struct Fields {
  template <class Codec, class Value>
  bool operator()(Codec& codec, Value& v) const {
    using T = std::remove_const_t<Value>;
    if constexpr (std::is_same_v<T, StepRecord>)
      return codec(v.rows, v.outputs, v.batch, v.greedy, v.decode, v.token_ids, v.positions,
                   v.slot_ids, v.seed, v.temperature, v.top_p, v.top_k, v.pair_entry_ids,
                   v.positions_hash, v.segment_rows, v.segment_outputs, v.read_cells, v.flags,
                   v.read_align, v.row_invariant, v.history_digest);
    if constexpr (std::is_same_v<T, StateRecord>)
      return codec(v.verb, v.slot_ids, v.pair_entry_ids, v.positions_hash, v.rows, v.offset,
                   v.tap_rows);
  }
};
bool Valid(const Record& record) {
  if (auto* s = std::get_if<StepRecord>(&record))
    return s->history_digest.size() == 64 && s->rows > 0 && s->batch > 0 && s->batch <= s->rows &&
           s->outputs <= s->rows && s->token_ids.size() == s->rows &&
           s->positions.size() == s->rows && s->slot_ids.size() == s->batch &&
           s->pair_entry_ids.size() == s->batch && s->segment_rows.size() == s->batch &&
           s->segment_outputs.size() == s->batch && s->read_cells.size() == s->batch &&
           s->flags.size() == s->batch && s->read_align && s->read_align % 256 == 0 &&
           s->temperature >= 0 && s->top_p >= 0 && s->top_p <= 1;
  const auto& state = std::get<StateRecord>(record);
  if (state.rows > UINT32_MAX - state.offset) return false;
  switch (state.verb) {
    case Verb::kFork:
      return state.slot_ids.size() >= 2;
    case Verb::kForkEntry:
    case Verb::kSnapshotEntry:
      return !state.slot_ids.empty() && !state.pair_entry_ids.empty();
    case Verb::kReleaseModel:
      return state.slot_ids.empty() && state.pair_entry_ids.empty() && !state.rows &&
             !state.offset && state.tap_rows.empty();
    case Verb::kSpill:
    case Verb::kRestore:
    case Verb::kDropCorrupt:
    case Verb::kDrop:
      return !state.pair_entry_ids.empty();
    case Verb::kSelectSlots:
    case Verb::kClear:
    case Verb::kAccept:
    case Verb::kDiscardVerify:
    case Verb::kSettle:
    case Verb::kSaveTapRows:
    case Verb::kRestoreTapRows:
      return !state.slot_ids.empty();
  }
  return false;
}
}  // namespace
std::optional<Bytes> EncodeRecord(const Record& value) {
  if (!Valid(value)) return {};
  return wire::Encode(value, Fields{});
}
std::optional<Record> DecodeRecord(std::span<const std::uint8_t> bytes) {
  auto value = wire::Decode<Record>(bytes, Fields{});
  if (value && !Valid(*value)) return {};
  return value;
}

}  // namespace llmp::runtime::pair
