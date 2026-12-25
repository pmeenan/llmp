// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/engine_embedding.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "engine/model_runner.h"
#include "planner/plan.h"
#include "tokenizer/tokenizer.h"

namespace llmp::runtime {
namespace {

api::Error EmbeddingError(int status, std::string message, std::string code = {},
                          std::string param = {}) {
  return {.status = status,
          .type = status >= 500 ? "server_error" : "invalid_request_error",
          .message = std::move(message),
          .param = std::move(param),
          .code = std::move(code)};
}

}  // namespace

std::expected<std::vector<std::int32_t>, api::Error> EmbeddingModel::TokenizeInput(
    std::string_view text, api::Truncation truncate) const {
  if (!has_paged()) {
    return std::unexpected(EmbeddingError(500, "embedding model is not set up", "server_error"));
  }
  if (text.empty()) {
    return std::unexpected(
        EmbeddingError(400, "input must not be empty", "invalid_input", "input"));
  }
  const std::uint32_t limit = max_input_tokens();
  // Whole-fragment tokenizers allocate scratch proportional to input bytes.
  // Keep a bounded window at the requested end, allowing for multi-byte
  // tokens and moving the cut inward to the nearest UTF-8 boundary.
  const std::size_t window = std::size_t{16} * limit;
  if (truncate != api::Truncation::kNone && text.size() > window) {
    const auto continuation = [&](std::size_t i) {
      return (static_cast<unsigned char>(text[i]) & 0xc0U) == 0x80U;
    };
    if (truncate == api::Truncation::kStart) {
      auto start = text.size() - window;
      while (start < text.size() && continuation(start)) ++start;
      text.remove_prefix(start);
    } else {
      auto end = window;
      while (end && continuation(end)) --end;
      text = text.substr(0, end);
    }
  }
  const tokenizer::EncodeOptions opts{
      .special = tokenizer::SpecialTokens::kUserDefinedOnly,
      .add_bos_eos = true,
      .max_tokens = truncate == api::Truncation::kNone
                        ? limit
                        : tokenizer().OutputTokensBound(text.size(), true)};
  std::vector<std::int32_t> tokens;
  if (auto ok = tokenizer().Encode(text, opts, tokens); !ok) {
    if (ok.error().rule == tokenizer::Rule::kOutputTooLarge) {
      return std::unexpected(EmbeddingError(
          400, std::format("input exceeds the model's context length of {} tokens", limit),
          "context_length_exceeded", "input"));
    }
    return std::unexpected(
        EmbeddingError(400, std::format("failed to tokenize input: {}", ok.error().ToString()),
                       "invalid_input", "input"));
  }
  if (tokens.empty()) {
    return std::unexpected(
        EmbeddingError(400, "input tokenized to zero tokens", "invalid_input", "input"));
  }
  if (tokens.size() > limit && truncate != api::Truncation::kNone) {
    // User text cannot inject control tokens. Keep the framing tokens
    // inserted by the source tokenizer at both ends.
    const auto control = [&](auto id) {
      return tokenizer().Kind(id) == tokenizer::TokenKind::kControl;
    };
    auto first = std::find_if_not(tokens.begin(), tokens.end(), control);
    auto last = std::find_if_not(tokens.rbegin(), tokens.rend(), control).base();
    const auto excess = static_cast<std::ptrdiff_t>(tokens.size() - limit);
    if (last - first > excess) {
      auto from = truncate == api::Truncation::kStart ? first : last - excess;
      tokens.erase(from, from + excess);
    }
  }
  if (tokens.size() > limit) {
    return std::unexpected(
        EmbeddingError(400,
                       std::format("input of {} tokens exceeds the model's context length of {}",
                                   tokens.size(), limit),
                       "context_length_exceeded", "input"));
  }
  // shrink_to_fit is nonbinding and leaves the full scratch capacity in
  // our no-exceptions build. Retain only the emitted tokens across inputs.
  if (tokens.capacity() > tokens.size())
    return std::vector<std::int32_t>(tokens.begin(), tokens.end());
  return tokens;
}

std::expected<std::vector<float>, std::string> EmbeddingModel::PoolAndNormalize(
    std::span<const float> token_embeddings, std::uint32_t rows, std::uint32_t dim,
    std::optional<std::uint32_t> dimensions, bool normalize) {
  if (rows == 0 || dim == 0) {
    return std::unexpected("embedding pooling requires non-empty rows and width");
  }
  if (token_embeddings.size() < static_cast<std::size_t>(rows) * dim) {
    return std::unexpected("embedding buffer smaller than rows * dim");
  }
  const std::uint32_t out_dim = dimensions.value_or(dim);
  if (out_dim == 0 || out_dim > dim) {
    return std::unexpected(std::format("requested dimensions {} outside [1, {}]", out_dim, dim));
  }
  std::vector<double> mean(out_dim, 0.0);
  for (std::uint32_t r = 0; r < rows; ++r) {
    const float* row = token_embeddings.data() + (static_cast<std::size_t>(r) * dim);
    for (std::uint32_t d = 0; d < out_dim; ++d) {
      mean[d] += static_cast<double>(row[d]);
    }
  }
  const double inv_rows = 1.0 / static_cast<double>(rows);
  double sq_sum = 0.0;
  for (std::uint32_t d = 0; d < out_dim; ++d) {
    mean[d] *= inv_rows;
    sq_sum += mean[d] * mean[d];
  }
  constexpr double kNormEps = 1e-12;
  const double norm = std::max(std::sqrt(sq_sum), kNormEps);
  const double inv_norm = normalize ? 1.0 / norm : 1.0;
  std::vector<float> out(out_dim);
  for (std::uint32_t d = 0; d < out_dim; ++d) {
    out[d] = static_cast<float>(mean[d] * inv_norm);
  }
  return out;
}

std::expected<std::vector<std::vector<float>>, api::Error> EmbeddingModel::EmbedTokens(
    std::span<const std::vector<std::int32_t>> sequences, std::optional<std::uint32_t> dimensions,
    const std::function<bool()>& go_on) {
  std::vector<std::optional<std::uint32_t>> per_seq(sequences.size(), dimensions);
  return EmbedTokens(sequences, per_seq, go_on);
}

std::expected<std::vector<std::vector<float>>, api::Error> EmbeddingModel::EmbedTokens(
    std::span<const std::vector<std::int32_t>> sequences,
    std::span<const std::optional<std::uint32_t>> per_sequence_dimensions,
    const std::function<bool()>& go_on, std::span<const std::uint8_t> normalize) {
  if (!normalize.empty() && normalize.size() != sequences.size())
    return std::unexpected(EmbeddingError(500, "invalid normalization count", "server_error"));
  if (!has_paged()) {
    return std::unexpected(
        EmbeddingError(500, std::format("model {} is not set up", name()), "server_error"));
  }
  const std::uint32_t dim = embedding_dim();
  if (dim == 0) {
    return std::unexpected(
        EmbeddingError(500, "embedding model has zero output width", "server_error"));
  }
  if (per_sequence_dimensions.size() != sequences.size()) {
    return std::unexpected(EmbeddingError(
        500, "per-sequence dimensions count does not match sequences count", "server_error"));
  }
  const std::uint32_t max_wave_rows = std::max<std::uint32_t>(max_input_tokens(), 1U);
  for (std::size_t i = 0; i < sequences.size(); ++i) {
    if (const auto req_dim = per_sequence_dimensions[i];
        req_dim && (*req_dim == 0 || *req_dim > dim)) {
      return std::unexpected(EmbeddingError(400,
                                            std::format("dimensions must be between 1 and {}", dim),
                                            "invalid_dimensions", "dimensions"));
    }
    if (sequences[i].empty()) {
      return std::unexpected(EmbeddingError(400, "empty token sequence", "invalid_input", "input"));
    }
    if (sequences[i].size() > max_wave_rows) {
      return std::unexpected(
          EmbeddingError(400,
                         std::format("input of {} tokens exceeds the model's context length of {}",
                                     sequences[i].size(), max_wave_rows),
                         "context_length_exceeded", "input"));
    }
  }
  std::vector<std::vector<float>> results(sequences.size());
  if (sequences.empty()) return results;

  const std::size_t max_batch = batch_capacity();

  std::size_t next = 0;
  while (next < sequences.size()) {
    if (go_on && !go_on()) {
      return std::unexpected(EmbeddingError(499, "embedding request cancelled", "cancelled"));
    }
    // Pack as many sequences as fit within max_batch and max_wave_rows (always at least 1).
    std::size_t count = 0;
    std::uint64_t wave_rows = 0;
    while (next + count < sequences.size() && count < max_batch) {
      const std::size_t len = sequences[next + count].size();
      if (count > 0 && wave_rows + len > max_wave_rows) break;
      wave_rows += len;
      ++count;
    }

    engine::PagedNode* const node = paged_node();
    const auto stream = paged().stream();
    struct RequestGuard {
      engine::PagedNode* node = nullptr;
      std::uint32_t stream = 0;
      bool opened = false;
      RequestGuard(engine::PagedNode* n, std::uint32_t s) : node(n), stream(s) {}
      RequestGuard(const RequestGuard&) = delete;
      RequestGuard& operator=(const RequestGuard&) = delete;
      RequestGuard(RequestGuard&&) = delete;
      RequestGuard& operator=(RequestGuard&&) = delete;
      ~RequestGuard() {
        if (opened && node != nullptr && node->InRequest(stream)) {
          std::ignore = node->EndRequest(stream);
        }
      }
    } guard{node, stream};

    const std::array<std::uint32_t, 1> active_slots{0U};
    if (auto selected = runner().slots().SelectSlots(active_slots); !selected) {
      return std::unexpected(
          EmbeddingError(500, std::format("failed to select embedding slots: {}", selected.error()),
                         "server_error"));
    }
    if (node != nullptr) {
      if (node->InRequest(stream)) {
        if (auto refreshed = node->RefreshRequest(stream, request_closure()); !refreshed) {
          return std::unexpected(EmbeddingError(
              500, std::format("failed to refresh embedding request: {}", refreshed.error()),
              "server_error"));
        }
      } else {
        if (auto begun =
                node->BeginRequest(stream, request_closure(), std::format("{} embedding", name()));
            !begun) {
          return std::unexpected(EmbeddingError(
              500, std::format("failed to begin embedding request: {}", begun.error()),
              "server_error"));
        }
        guard.opened = true;
      }
    }

    const bool packed = count > 1;
    std::vector<std::int32_t> concat_tokens;
    std::vector<std::uint32_t> packed_lengths;
    std::span<const std::int32_t> wave_tokens;
    if (packed) {
      concat_tokens.reserve(static_cast<std::size_t>(wave_rows));
      packed_lengths.reserve(count);
      for (std::size_t s = 0; s < count; ++s) {
        const auto& seq = sequences[next + s];
        concat_tokens.insert(concat_tokens.end(), seq.begin(), seq.end());
        packed_lengths.push_back(static_cast<std::uint32_t>(seq.size()));
      }
      wave_tokens = concat_tokens;
    } else {
      wave_tokens = sequences[next];
    }

    const auto total_rows = static_cast<std::uint32_t>(wave_rows);
    planner::StepShape shape{};
    shape.stage = 0;
    shape.phase = planner::Phase::kPrefill;
    shape.segments.push_back({.slot = 0U,
                              .rows = total_rows,
                              .past = 0,
                              .read_cells = total_rows,
                              .outputs = total_rows,
                              .want_head = true,
                              .greedy = false,
                              .packed = packed});
    std::array<engine::SegmentWork, 1> work{};
    work[0].tokens = wave_tokens;
    work[0].history = wave_tokens;
    if (packed) work[0].packed_lengths = packed_lengths;

    const engine::StepRequest req{.shape = shape, .work = work, .advance = false, .ahead = {}};
    auto ran = runner().RunStep(req);
    if (!ran) {
      return std::unexpected(EmbeddingError(
          500, std::format("embedding forward pass failed: {}", ran.error().what), "server_error"));
    }
    if (ran->outputs.empty()) {
      return std::unexpected(
          EmbeddingError(500, "embedding forward pass returned no output buffer", "server_error"));
    }

    const engine::HostBuffer& buf = ran->outputs[0];
    const std::size_t expected_bytes = static_cast<std::size_t>(total_rows) * dim * sizeof(float);
    if (buf.size() < expected_bytes) {
      return std::unexpected(
          EmbeddingError(500,
                         std::format("embedding output buffer too small: got {} bytes, need {}",
                                     buf.size(), expected_bytes),
                         "server_error"));
    }
    std::vector<float> all_floats(static_cast<std::size_t>(total_rows) * dim);
    std::memcpy(all_floats.data(), buf.data(), expected_bytes);
    std::size_t row_offset = 0;
    for (std::size_t s = 0; s < count; ++s) {
      const auto rows = static_cast<std::uint32_t>(sequences[next + s].size());
      const std::span<const float> seq_floats(all_floats.data() + (row_offset * dim),
                                              static_cast<std::size_t>(rows) * dim);
      auto pooled = PoolAndNormalize(seq_floats, rows, dim, per_sequence_dimensions[next + s],
                                     normalize.empty() || normalize[next + s] != 0);
      if (!pooled) {
        return std::unexpected(EmbeddingError(500, pooled.error(), "server_error"));
      }
      results[next + s] = std::move(*pooled);
      row_offset += rows;
    }
    next += count;
  }
  return results;
}

}  // namespace llmp::runtime
