// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/whisper_spec.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>

namespace llmp::runtime {

WhisperAllowedMask WhisperAllowedMask::Build(std::uint32_t vocab_size,
                                             std::int32_t no_timestamps_token_id,
                                             std::span<const std::int32_t> suppress_tokens,
                                             std::span<const std::int32_t> begin_suppress_tokens) {
  WhisperAllowedMask out;
  out.vocab_size = vocab_size;
  const std::size_t bound =
      no_timestamps_token_id >= 0 ? static_cast<std::size_t>(no_timestamps_token_id) + 1U : 0U;
  out.max_id = std::min<std::size_t>(vocab_size, bound);
  out.normal.assign(out.max_id, 1U);
  for (const std::int32_t id : suppress_tokens) {
    if (id >= 0 && std::cmp_less(id, out.max_id)) {
      out.normal[static_cast<std::size_t>(id)] = 0U;
    }
  }
  out.first = out.normal;
  for (const std::int32_t id : begin_suppress_tokens) {
    if (id >= 0 && std::cmp_less(id, out.max_id)) {
      out.first[static_cast<std::size_t>(id)] = 0U;
    }
  }
  return out;
}

void WhisperMaskCache::Reset(std::uint32_t max_target_positions) {
  buf.assign(max_target_positions, -std::numeric_limits<float>::infinity());
  last_pos = std::numeric_limits<std::uint32_t>::max();
}

void WhisperMaskCache::Update(std::uint32_t cur_pos, std::uint32_t max_target_positions) {
  if (buf.size() != max_target_positions) Reset(max_target_positions);
  if (max_target_positions == 0) return;
  const std::uint32_t clamped = std::min(cur_pos, max_target_positions - 1U);
  if (last_pos == std::numeric_limits<std::uint32_t>::max() || clamped < last_pos) {
    std::fill_n(buf.begin(), clamped + 1U, 0.0F);
    std::fill(buf.begin() + static_cast<std::ptrdiff_t>(clamped) + 1, buf.end(),
              -std::numeric_limits<float>::infinity());
  } else if (clamped > last_pos) {
    std::fill(buf.begin() + static_cast<std::ptrdiff_t>(last_pos) + 1,
              buf.begin() + static_cast<std::ptrdiff_t>(clamped) + 1, 0.0F);
  }
  last_pos = clamped;
}

void FillWhisperDecoderPorts(std::uint32_t stage_rows, std::span<const std::int32_t> tokens,
                             std::int32_t pad_token_id, std::uint32_t cur_pos,
                             std::uint32_t dec_layers, std::uint32_t max_target_positions,
                             std::vector<std::byte>& token_bytes,
                             std::vector<std::byte>& layer_pos_bytes,
                             std::vector<std::byte>& mask_bytes, WhisperMaskCache* one_row_cache) {
  const std::size_t rows = stage_rows;
  const std::size_t max_tgt = max_target_positions;
  token_bytes.resize(rows * sizeof(std::int32_t));
  layer_pos_bytes.resize(rows * dec_layers * sizeof(std::int32_t));
  mask_bytes.resize(rows * max_tgt * sizeof(float));

  auto* tok_out = reinterpret_cast<std::int32_t*>(token_bytes.data());
  for (std::size_t r = 0; r < rows; ++r) {
    tok_out[r] = r < tokens.size() ? tokens[r] : pad_token_id;
  }

  auto* pos_out = reinterpret_cast<std::int32_t*>(layer_pos_bytes.data());
  for (std::uint32_t l = 0; l < dec_layers; ++l) {
    const std::uint32_t base = l * max_target_positions;
    for (std::uint32_t r = 0; r < stage_rows; ++r) {
      const std::uint32_t p =
          max_target_positions > 0 ? std::min(cur_pos + r, max_target_positions - 1U) : 0U;
      pos_out[(static_cast<std::size_t>(l) * rows) + r] = static_cast<std::int32_t>(base + p);
    }
  }

  if (stage_rows == 1U && one_row_cache != nullptr) {
    one_row_cache->Update(cur_pos, max_target_positions);
    std::memcpy(mask_bytes.data(), one_row_cache->buf.data(), max_tgt * sizeof(float));
    return;
  }

  auto* mask_out = reinterpret_cast<float*>(mask_bytes.data());
  const float neg_inf = -std::numeric_limits<float>::infinity();
  for (std::uint32_t r = 0; r < stage_rows; ++r) {
    float* row_dst = mask_out + (static_cast<std::size_t>(r) * max_tgt);
    const std::uint32_t unmasked =
        max_target_positions > 0 ? std::min(cur_pos + r + 1U, max_target_positions) : 0U;
    std::fill_n(row_dst, unmasked, 0.0F);
    std::fill(row_dst + unmasked, row_dst + max_tgt, neg_inf);
  }
}

std::expected<std::int32_t, std::string> SelectWhisperGreedyRow(
    std::span<const float> raw, std::uint32_t stage_rows, std::uint32_t row,
    std::size_t vocab_size, std::span<const std::uint8_t> allowed) {
  if (stage_rows == 0 || row >= stage_rows)
    return std::unexpected("whisper decoder row index out of range");
  if (raw.size() < vocab_size * static_cast<std::size_t>(stage_rows))
    return std::unexpected("whisper decoder logits shorter than vocab_size * rows");

  const std::size_t max_id = allowed.size();
  const std::uint8_t* allow = allowed.data();
  const float* logits = raw.data();
  float best_val = -std::numeric_limits<float>::infinity();
  std::int32_t best_id = 0;
  bool found = false;

  if (stage_rows == 1U) {
    for (std::size_t id = 0; id < max_id; ++id) {
      if (allow[id] == 0U) continue;
      const float v = logits[id];
      if (!std::isfinite(v)) return std::unexpected("whisper decoder produced non-finite logits");
      if (!found || v > best_val) {
        best_val = v;
        best_id = static_cast<std::int32_t>(id);
        found = true;
      }
    }
  } else {
    const std::size_t stride = stage_rows;
    const std::size_t offset = row;
    for (std::size_t id = 0; id < max_id; ++id) {
      if (allow[id] == 0U) continue;
      const float v = logits[(id * stride) + offset];
      if (!std::isfinite(v)) return std::unexpected("whisper decoder produced non-finite logits");
      if (!found || v > best_val) {
        best_val = v;
        best_id = static_cast<std::int32_t>(id);
        found = true;
      }
    }
  }

  if (!found) return std::unexpected("whisper decoder had no selectable token");
  return best_id;
}

std::expected<WhisperVerifyOutcome, std::string> VerifyWhisperGreedyRows(
    std::span<const float> raw, std::uint32_t stage_rows, std::uint32_t cur_pos,
    std::uint32_t max_target_positions, std::int32_t eos_token_id, bool is_first_token,
    std::span<const std::int32_t> proposed, const WhisperAllowedMask& mask) {
  const std::size_t w = proposed.size();
  if (w + 1U > stage_rows)
    return std::unexpected("whisper verify proposed count exceeds stage_rows");
  WhisperVerifyOutcome out;
  out.emitted.reserve(w + 1U);

  std::uint32_t pos = cur_pos;
  bool first = is_first_token;
  for (std::size_t r = 0; r <= w; ++r) {
    const auto allowed = first ? std::span<const std::uint8_t>(mask.first)
                               : std::span<const std::uint8_t>(mask.normal);
    auto picked = SelectWhisperGreedyRow(raw, stage_rows, static_cast<std::uint32_t>(r),
                                         mask.vocab_size, allowed);
    if (!picked) return std::unexpected(std::move(picked.error()));
    ++pos;
    ++out.pos_advance;
    const std::int32_t target = *picked;
    if (target == eos_token_id || pos >= max_target_positions) {
      out.hit_eos_or_limit = true;
      break;
    }
    out.emitted.push_back(target);
    out.next_token = target;
    first = false;
    if (r < w) {
      if (target == proposed[r]) {
        ++out.accepted_drafts;
      } else {
        break;
      }
    }
  }
  return out;
}

std::vector<std::int32_t> ProposeWhisperHistoryDrafts(
    std::span<const std::int32_t> local_history, execution::HistoryIndex& local_index,
    execution::CrossHistoryPool* cross_pool, const execution::CrossHistoryKey* cross_key,
    std::uint64_t conv_id, std::uint32_t max_drafts, std::span<const std::uint8_t> allowed_normal) {
  std::vector<std::int32_t> out;
  if (max_drafts == 0 || local_history.size() < execution::HistoryIndex::kMinNgram) return out;

  local_index.Sync(local_history);
  auto match = local_index.ProposeMatch(local_history, max_drafts);
  if (match.proposals.empty() && cross_pool != nullptr && cross_key != nullptr) {
    // Extract trailing contiguous non-sentinel suffix (up to kMaxSuffixMatch).
    std::size_t start = local_history.size();
    const std::size_t floor = local_history.size() > execution::HistoryIndex::kMaxSuffixMatch
                                  ? local_history.size() - execution::HistoryIndex::kMaxSuffixMatch
                                  : 0U;
    while (start > floor && local_history[start - 1U] >= 0) --start;
    const auto suffix = local_history.subspan(start);
    if (suffix.size() >= execution::HistoryIndex::kMinNgram) {
      match = cross_pool->ProposeMatch(*cross_key, conv_id, suffix, max_drafts);
    }
  }

  out.reserve(match.proposals.size());
  for (const auto& prop : match.proposals) {
    if (prop.token < 0 || std::cmp_greater_equal(prop.token, allowed_normal.size()) ||
        allowed_normal[static_cast<std::size_t>(prop.token)] == 0U) {
      break;
    }
    out.push_back(prop.token);
  }
  return out;
}

std::uint32_t ChooseWhisperStageRows(std::span<const std::uint32_t> canonical_rows,
                                     std::uint32_t desired_rows, std::uint32_t max_allowed_rows) {
  if (canonical_rows.empty() || max_allowed_rows == 0) return 1U;
  const std::uint32_t target = std::clamp(desired_rows, 1U, max_allowed_rows);
  std::uint32_t best_ge = 0U;
  std::uint32_t largest_le = 1U;
  for (const std::uint32_t r : canonical_rows) {
    if (r == 0 || r > max_allowed_rows) continue;
    if (r > largest_le) largest_le = r;
    if (r >= target && (best_ge == 0U || r < best_ge)) best_ge = r;
  }
  return best_ge != 0U ? best_ge : largest_le;
}

}  // namespace llmp::runtime
