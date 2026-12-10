// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Multi-row Whisper decoder port packing, greedy speculative verification, and
// history-copy draft proposal helpers (M3.9 Wave 5a).

#ifndef LLMP_RUNTIME_WHISPER_SPEC_H_
#define LLMP_RUNTIME_WHISPER_SPEC_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "execution/cross_history.h"
#include "execution/history_drafts.h"

namespace llmp::runtime {

// Precomputed byte masks over [0, max_id) replacing std::vector<bool> checks
// in the per-step Whisper logit selection inner loop.
struct WhisperAllowedMask {
  std::size_t vocab_size = 0;
  std::size_t max_id = 0;
  std::vector<std::uint8_t> normal;  // 1 = selectable on normal steps
  std::vector<std::uint8_t> first;   // 1 = selectable on first generated token

  static WhisperAllowedMask Build(std::uint32_t vocab_size, std::int32_t no_timestamps_token_id,
                                  std::span<const std::int32_t> suppress_tokens,
                                  std::span<const std::int32_t> begin_suppress_tokens);
};

// Incremental 1-row causal attention mask buffer that updates only newly
// unmasked positions when cur_pos advances monotonically.
struct WhisperMaskCache {
  std::vector<float> buf;
  std::uint32_t last_pos = std::numeric_limits<std::uint32_t>::max();

  void Reset(std::uint32_t max_target_positions);
  void Update(std::uint32_t cur_pos, std::uint32_t max_target_positions);
};

// Packs Whisper decoder stage inputs for `stage_rows` rows (1, 4, 8, ...):
//   - token_bytes:     I32 [1, stage_rows, 1, 1] (`tokens` padded with `pad_token_id`)
//   - layer_pos_bytes: I32 [stage_rows, dec_layers, 1, 1]
//                      pos[l * stage_rows + r] = l * max_target_positions + cur_pos + r
//   - mask_bytes:      F32 [max_target_positions, stage_rows, 1, 1]
//                      mask[r * max_target_positions + k] = (k <= cur_pos + r) ? 0.0F : -inf
void FillWhisperDecoderPorts(std::uint32_t stage_rows, std::span<const std::int32_t> tokens,
                             std::int32_t pad_token_id, std::uint32_t cur_pos,
                             std::uint32_t dec_layers, std::uint32_t max_target_positions,
                             std::vector<std::byte>& token_bytes,
                             std::vector<std::byte>& layer_pos_bytes,
                             std::vector<std::byte>& mask_bytes,
                             WhisperMaskCache* one_row_cache = nullptr);

// Selects greedy argmax for row `row` (0 <= row < stage_rows) from WHCN
// [stage_rows, 1, vocab_size, 1] logits using the exact suppression mask,
// non-finite check, and strict `>` tie-break of 1-row Whisper decode.
std::expected<std::int32_t, std::string> SelectWhisperGreedyRow(
    std::span<const float> raw, std::uint32_t stage_rows, std::uint32_t row,
    std::size_t vocab_size, std::span<const std::uint8_t> allowed);

struct WhisperVerifyOutcome {
  std::vector<std::int32_t> emitted;
  std::uint32_t pos_advance = 0;
  std::uint32_t accepted_drafts = 0;
  bool hit_eos_or_limit = false;
  std::int32_t next_token = 0;
};

// Verifies 1 + proposed.size() rows of greedy Whisper decoder output.
// Row 0 predicts the token after cur_pos; row r (1 <= r <= proposed.size())
// predicts the token after proposed[r - 1]. Bit-for-bit identical to 1-row
// greedy decoding.
std::expected<WhisperVerifyOutcome, std::string> VerifyWhisperGreedyRows(
    std::span<const float> raw, std::uint32_t stage_rows, std::uint32_t cur_pos,
    std::uint32_t max_target_positions, std::int32_t eos_token_id, bool is_first_token,
    std::span<const std::int32_t> proposed, const WhisperAllowedMask& mask);

// Proposes up to `max_drafts` history-copy tokens by querying both
// `local_index` over `local_history` and `cross_pool` (when non-null), picking
// the winner by longest-suffix tie-break (own wins when unambiguous and
// `own.match_len >= cross.match_len`; unambiguous cross wins whenever
// `cross.match_len > own.match_len`, even if own was ambiguous at a shorter
// length). Truncates at any suppressed or out-of-range token.
std::vector<std::int32_t> ProposeWhisperHistoryDrafts(
    std::span<const std::int32_t> local_history, execution::HistoryIndex& local_index,
    execution::CrossHistoryPool* cross_pool, const execution::CrossHistoryKey* cross_key,
    std::uint64_t conv_id, std::uint32_t max_drafts, std::span<const std::uint8_t> allowed_normal);

// Picks the smallest canonical stage row count >= min(desired_rows, max_allowed_rows)
// that fits within `max_allowed_rows` (falling back to the largest canonical
// row count <= max_allowed_rows, always >= 1).
std::uint32_t ChooseWhisperStageRows(std::span<const std::uint32_t> canonical_rows,
                                     std::uint32_t desired_rows, std::uint32_t max_allowed_rows);

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_WHISPER_SPEC_H_
