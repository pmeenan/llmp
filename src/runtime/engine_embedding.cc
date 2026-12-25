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
#include <limits>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "engine/model_runner.h"
#include "execution/step_shape.h"
#include "planner/plan.h"
#include "runtime/model_settings.h"
#include "spec/mapping.h"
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

const spec::TokenRowRecipe* QueryRows(const ModelSettings& settings) {
  const auto* recipe = RecipeOf(settings.architecture, settings.container);
  return recipe == nullptr ? nullptr : recipe->token_rows;
}

}  // namespace

bool EmbeddingModel::DocumentRows::ValidFor(std::size_t tokens, std::uint32_t rotary_sections,
                                            std::uint64_t row_bytes) const {
  if (patches.rows == 0)
    return patches.first == 0 && patches.values.empty() && !patches.device &&
           !patches.device_bytes && !patches.layer_count && grid.first == 0 && grid.t == 1 &&
           grid.h == 0 && grid.w == 0;
  if (rotary_sections <= 1 || !engine::ValidRotary({&grid, 1}) || grid.first != patches.first ||
      grid.rows() != patches.rows || grid.first + grid.rows() > tokens || !row_bytes)
    return false;
  const auto bytes = patches.device ? patches.device_bytes : patches.values.size_bytes();
  return (!patches.device || patches.values.empty()) && bytes % patches.rows == 0 &&
         bytes / patches.rows == row_bytes;
}

Status EmbeddingModel::Setup() {
  if (auto ok = VisionLlm::Setup(); !ok) return ok;
  if (!has_encoder()) return {};
  const auto* recipe = QueryRows(settings());
  if (!recipe || recipe->image_pad.empty() || !image() || audio() ||
      runner().rotary_sections() <= 1 || !tokenizer().Find(recipe->image_pad))
    return std::unexpected("embedding artifact does not support this image encoder");
  return {};
}

std::expected<std::vector<std::int32_t>, api::Error> EmbeddingModel::DocumentTokens(
    const VisionImage& page, DocumentRows& rows) const {
  const auto* recipe = QueryRows(settings());
  if (!recipe || !image() || !page.rows || page.rows > max_input_tokens() ||
      std::uint64_t{page.grid_w} * page.grid_h != page.rows)
    return std::unexpected(EmbeddingError(400, "invalid document geometry"));
  auto pad = tokenizer().Find(recipe->image_pad);
  if (!pad) return std::unexpected(EmbeddingError(400, "missing image token"));
  std::vector<std::int32_t> tokens;
  std::string prompt(recipe->document_prefix);
  prompt += image()->begin;
  for (std::uint32_t j = 0; j < page.rows; ++j) prompt += recipe->image_pad;
  prompt += image()->end;
  prompt += recipe->document_suffix;
  if (auto ok = tokenizer().Encode(prompt,
                                   {.special = tokenizer::SpecialTokens::kParse,
                                    .add_bos_eos = false,
                                    .max_tokens = max_input_tokens()},
                                   tokens);
      !ok)
    return std::unexpected(EmbeddingError(400, ok.error().ToString()));
  const auto first = static_cast<std::uint32_t>(std::ranges::find(tokens, *pad) - tokens.begin());
  if (std::ranges::count(tokens, *pad) != page.rows || first + page.rows > tokens.size() ||
      !std::ranges::all_of(std::span(tokens).subspan(first, page.rows),
                           [&](auto id) { return id == *pad; }))
    return std::unexpected(EmbeddingError(400, "invalid image padding"));
  rows = {.patches = {.first = first, .rows = page.rows},
          .grid = {.first = first, .h = page.grid_h, .w = page.grid_w}};
  return tokens;
}

bool EmbeddingModel::token_rows() const { return QueryRows(settings()) != nullptr; }

void EmbeddingModel::ReleaseCachedState(bool clear_slots) {
  if (!clear_slots || !has_paged() || !token_rows()) return;
  auto& state = runner().slots();
  for (std::uint32_t slot = 0; slot < state.slots(); ++slot) {
    if (state.usable(slot) && !state.positions(slot) && !state.used_bytes(slot)) continue;
    if (state.held(slot))
      std::ignore = state.Clear(slot);
    else
      std::ignore = state.ClearIdle(slot, false);
  }
}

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
  std::string query;
  const auto* rows = QueryRows(settings());
  if (rows) {
    if (truncate != api::Truncation::kNone)
      return std::unexpected(EmbeddingError(400, "token embeddings require untruncated queries"));
    query = std::format("{}{}", rows->prefix, text);
    text = query;
  }
  const tokenizer::EncodeOptions opts{
      .special = tokenizer::SpecialTokens::kUserDefinedOnly,
      .add_bos_eos = !rows,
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
  if (rows && rows->repetitions) {
    const auto pad = tokenizer().Find(rows->augmentation_token);
    if (!pad) return std::unexpected(EmbeddingError(500, "missing query augmentation token"));
    tokens.insert(tokens.end(), rows->repetitions, *pad);
  }
  if (tokens.size() > limit && truncate != api::Truncation::kNone) {
    // User text cannot inject control tokens. Keep the framing tokens
    // inserted by the source tokenizer at both ends.
    const auto control = [&](auto id) {
      return tokenizer().Kind(id) == tokenizer::TokenKind::kControl;
    };
    auto first = std::ranges::find_if_not(tokens, control);
    auto last = std::ranges::find_if_not(tokens | std::views::reverse, control).base();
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

std::expected<std::vector<float>, std::string> EmbeddingModel::NormalizeRows(
    std::span<const float> projected, std::uint32_t width) {
  if (!width || projected.empty() || projected.size() % width)
    return std::unexpected("expected non-empty complete embedding rows");
  std::vector<float> out(projected.size());
  for (std::size_t i = 0; i < projected.size(); i += width) {
    double squared = 0;
    for (float v : projected.subspan(i, width)) squared += static_cast<double>(v) * v;
    if (!std::isfinite(squared) || squared == 0)
      return std::unexpected("invalid projected embedding norm");
    const double norm = std::sqrt(squared);
    for (std::size_t j = 0; j < width; ++j)
      out[i + j] = static_cast<float>(projected[i + j] / norm);
  }
  return out;
}

std::expected<double, std::string> EmbeddingModel::MaxSim(std::span<const float> query,
                                                          std::span<const float> document,
                                                          std::uint32_t width) {
  if (!width || query.empty() || document.empty() || query.size() % width ||
      document.size() % width)
    return std::unexpected("expected non-empty complete embedding rows");
  double score = 0;
  for (std::size_t i = 0; i < query.size(); i += width) {
    double best = -std::numeric_limits<double>::infinity();
    for (std::size_t j = 0; j < document.size(); j += width) {
      double dot = 0;
      for (std::size_t k = 0; k < width; ++k)
        dot += static_cast<double>(query[i + k]) * document[j + k];
      if (!std::isfinite(dot)) return std::unexpected("invalid embedding dot product");
      best = std::max(best, dot);
    }
    score += best;
  }
  return score;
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
    const std::function<bool()>& go_on, std::span<const std::uint8_t> normalize,
    const std::function<bool(std::size_t)>& active, std::uint64_t* short_bytes,
    std::span<const DocumentRows> documents) {
  if (!documents.empty() && (!token_rows() || documents.size() != sequences.size()))
    return std::unexpected(EmbeddingError(400, "invalid document batch"));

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
    if (!documents.empty() &&
        !documents[i].ValidFor(sequences[i].size(), runner().rotary_sections(),
                               runner().embeds_row_bytes()))
      return std::unexpected(EmbeddingError(400, "invalid document patch grid"));
    if (const auto req_dim = per_sequence_dimensions[i];
        req_dim && (*req_dim == 0 || *req_dim > dim || (token_rows() && *req_dim != dim))) {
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

  const bool causal = token_rows();
  const std::size_t max_batch = batch_capacity();
  std::size_t next = 0;
  while (next < sequences.size()) {
    if (go_on && !go_on())
      return std::unexpected(EmbeddingError(499, "embedding request cancelled", "cancelled"));
    std::vector<std::size_t> indices;
    std::uint32_t wave_rows = 0;
    while (next < sequences.size() && indices.size() < max_batch) {
      const auto len = sequences[next].size();
      if (len > max_wave_rows - wave_rows) break;
      if (!active || active(next)) {
        indices.push_back(next);
        wave_rows += static_cast<std::uint32_t>(len);
      }
      ++next;
    }
    if (indices.empty()) continue;
    const auto count = indices.size();
    engine::PagedNode* const node = paged_node();
    const auto stream = paged().stream();
    struct RequestGuard {
      engine::PagedNode* node = nullptr;
      std::uint32_t stream = 0;
      bool opened = false;
      EmbeddingModel& model;
      RequestGuard(engine::PagedNode* n, std::uint32_t s, EmbeddingModel& m)
          : node(n), stream(s), model(m) {}
      RequestGuard(const RequestGuard&) = delete;
      RequestGuard& operator=(const RequestGuard&) = delete;
      RequestGuard(RequestGuard&&) = delete;
      RequestGuard& operator=(RequestGuard&&) = delete;
      ~RequestGuard() {
        if (opened && node != nullptr && node->InRequest(stream)) {
          std::ignore = node->EndRequest(stream);
        }
        model.ReleaseCachedState(true);
      }
    } guard{node, stream, *this};

    std::vector<std::uint32_t> active_slots(causal ? count : 1);
    std::ranges::iota(active_slots, 0U);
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

    const bool packed = !causal && count > 1;
    std::vector<std::int32_t> concat_tokens;
    std::vector<std::uint32_t> packed_lengths;
    if (packed) {
      concat_tokens.reserve(wave_rows);
      packed_lengths.reserve(count);
      for (const auto index : indices) {
        const auto& seq = sequences[index];
        concat_tokens.insert(concat_tokens.end(), seq.begin(), seq.end());
        packed_lengths.push_back(static_cast<std::uint32_t>(seq.size()));
      }
    }
    const auto& state = runner().slots();
    planner::StepShape shape{};
    shape.phase = planner::Phase::kPrefill;
    std::vector<engine::SegmentWork> work(active_slots.size());
    for (const auto slot : active_slots) {
      const auto& tokens = packed ? concat_tokens : sequences[indices[slot]];
      const auto rows = static_cast<std::uint32_t>(tokens.size());
      const auto cells = state.layout(0).items.empty()
                             ? rows
                             : execution::ReadCellsFor(rows, state.read_align(),
                                                       state.read_buckets(), state.context(0));
      shape.segments.push_back({.slot = static_cast<std::uint8_t>(slot),
                                .rows = rows,
                                .past = 0,
                                .read_cells = cells,
                                .outputs = rows,
                                .want_head = true,
                                .greedy = false,
                                .packed = packed});
      work[slot].tokens = tokens;
      work[slot].history = tokens;
      if (!documents.empty() && documents[indices[slot]].patches.rows) {
        const auto& doc = documents[indices[slot]];
        shape.segments.back().embeds = true;
        work[slot].injected = {&doc.patches, 1};
        work[slot].rotary = {&doc.grid, 1};
      }
      if (packed) work[slot].packed_lengths = packed_lengths;
    }

    const engine::StepRequest req{.shape = shape, .work = work, .advance = false, .ahead = {}};
    auto ran = runner().RunStep(req);
    if (!ran) {
      const auto& error = ran.error();
      if (error.capacity_refused || error.state_refused) {
        if (short_bytes && error.clean)
          *short_bytes = std::max<std::uint64_t>(1, error.short_bytes);
        return std::unexpected(EmbeddingError(503, error.what, "capacity_refused"));
      }
      return std::unexpected(EmbeddingError(
          500, std::format("embedding forward pass failed: {}", error.what), "server_error"));
    }
    if (ran->outputs.size() != active_slots.size())
      return std::unexpected(
          EmbeddingError(500, "missing embedding segment output", "server_error"));

    std::size_t offset = 0;
    for (std::size_t s = 0; s < count; ++s) {
      const auto index = indices[s];
      const auto rows = static_cast<std::uint32_t>(sequences[index].size());
      const auto buf = ran->outputs[packed ? 0 : s];
      std::size_t elements = 0;
      std::size_t bytes = 0;
      if (__builtin_mul_overflow(std::size_t{rows}, dim, &elements) ||
          __builtin_mul_overflow(elements, sizeof(float), &bytes) || offset > buf.size() ||
          bytes > buf.size() - offset)
        return std::unexpected(
            EmbeddingError(500, "invalid embedding output size", "server_error"));
      std::vector<float> values(elements);
      std::memcpy(values.data(), buf.data() + offset, bytes);
      auto pooled = causal ? NormalizeRows(values, dim)
                           : PoolAndNormalize(values, rows, dim, per_sequence_dimensions[index],
                                              normalize.empty() || normalize[index] != 0);
      if (!pooled) {
        return std::unexpected(EmbeddingError(500, pooled.error(), "server_error"));
      }
      results[index] = std::move(*pooled);
      if (packed) offset += bytes;
    }
  }
  return results;
}

}  // namespace llmp::runtime
