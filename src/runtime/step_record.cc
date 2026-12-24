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
      return codec(v.rows, v.outputs, v.batch, v.greedy, v.phase, v.token_ids, v.positions,
                   v.slot_ids, v.seed, v.temperature, v.top_p, v.top_k, v.pair_entry_ids,
                   v.positions_hash, v.segment_rows, v.segment_outputs, v.read_cells, v.flags,
                   v.read_align, v.row_invariant, v.history_digest, v.stage, v.advance, v.txn_id,
                   v.feature_kind, v.feature_position, v.history_sizes, v.history_tokens, v.ahead);
    if constexpr (std::is_same_v<T, StateRecord>)
      return codec(v.verb, v.slot_ids, v.pair_entry_ids, v.positions_hash, v.rows, v.offset,
                   v.tap_rows, v.txn_id, v.keep);
  }
};
bool Valid(const Record& record) {
  if (auto* s = std::get_if<StepRecord>(&record)) {
    using enum execution::Phase;
    const bool draft = s->phase == kDraft, verify = s->phase == kVerify;
    if ((!draft && !verify && s->phase != kDecode && s->phase != kPrefill) ||
        draft != (s->stage != 0) || s->advance == (draft || verify) || !s->txn_id ||
        s->segment_rows.size() != s->batch || s->segment_outputs.size() != s->batch ||
        s->positions.size() != s->rows || s->token_ids.size() != s->rows ||
        s->slot_ids.size() != s->batch || s->flags.size() != s->batch ||
        s->feature_kind.size() != (draft ? s->batch : 0) ||
        s->feature_position.size() != s->feature_kind.size() ||
        (!s->history_sizes.empty() && s->history_sizes.size() != s->batch))
      return false;
    std::uint64_t rows = 0, outputs = 0, history = 0;
    for (std::size_t i = 0; i < s->batch; ++i) {
      auto n = s->segment_rows[i];
      if (!n || rows + n > s->rows || s->positions[rows] > UINT32_MAX - n ||
          s->segment_outputs[i] > n || (s->phase == kDecode && n != 1) ||
          (verify && (s->segment_outputs[i] != n || !(s->flags[i] & 1U))) ||
          (!(s->flags[i] & 1U) && s->segment_outputs[i]) || s->slot_ids[i] > UINT8_MAX ||
          (i && s->slot_ids[i] <= s->slot_ids[i - 1]) || s->flags[i] > 1023 ||
          (draft && (s->feature_kind[i] > 2 || s->feature_position[i] > UINT32_MAX - n)))
        return false;
      for (std::size_t j = 0; j < n; ++j)
        if (s->positions[rows + j] != s->positions[rows] + j || s->token_ids[rows + j] > INT32_MAX)
          return false;
      if (!s->history_sizes.empty()) history += s->history_sizes[i];
      rows += n;
      outputs += s->segment_outputs[i];
    }
    if (rows != s->rows || outputs != s->outputs || history != s->history_tokens.size())
      return false;
    for (auto t : s->history_tokens)
      if (t > INT32_MAX) return false;
    return s->history_digest.size() == 64 && s->rows > 0 && s->batch > 0 && s->batch <= s->rows &&
           s->pair_entry_ids.size() == s->batch && s->read_cells.size() == s->batch &&
           s->read_align && s->read_align % 256 == 0 && s->temperature >= 0 && s->top_p >= 0 &&
           s->top_p <= 1;
  }
  const auto& state = std::get<StateRecord>(record);
  if (state.rows > UINT32_MAX - state.offset) return false;
  if (state.verb == Verb::kAccept || state.verb == Verb::kDiscardVerify) {
    if (!state.txn_id || !state.rows || state.offset || !state.pair_entry_ids.empty() ||
        !state.tap_rows.empty() || state.slot_ids.size() > UINT8_MAX + 1U)
      return false;
    for (std::size_t i = 0; i < state.slot_ids.size(); ++i)
      if (state.slot_ids[i] > UINT8_MAX || (i && state.slot_ids[i] <= state.slot_ids[i - 1]))
        return false;
  }
  if (state.verb == Verb::kAccept) {
    if (state.keep.size() != state.slot_ids.size() || state.keep.empty()) return false;
    for (auto k : state.keep)
      if (!k || k > state.rows) return false;
  } else if (!state.keep.empty())
    return false;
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
