// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Serving adapter for standalone text embedding models (PipelineKind::kEmbedding,
// e.g. Google's EmbeddingGemma 2): runs on the shared ModelRunner via Llm's
// paged-node lifecycle, overrides llm() to false so chat/completion routes
// refuse it, and serves batched /v1/embeddings with mean pooling, optional
// Matryoshka dimension truncation, and L2 normalization.

#ifndef LLMP_RUNTIME_ENGINE_EMBEDDING_H_
#define LLMP_RUNTIME_ENGINE_EMBEDDING_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "runtime/api.h"
#include "runtime/engine_vision.h"
#include "runtime/serving.h"

namespace llmp::runtime {

class EmbeddingModel final : public VisionLlm {
 public:
  using VisionLlm::VisionLlm;
  struct DocumentRows;
  Status Setup() override;
  std::expected<std::vector<std::int32_t>, api::Error> DocumentTokens(const VisionImage& page,
                                                                      DocumentRows& rows) const;

  bool token_rows() const;
  void ReleaseCachedState(bool clear_slots) override;
  bool llm() const override { return false; }

  std::uint32_t embedding_dim() const { return logit_width(); }
  std::uint32_t max_input_tokens() const {
    const std::uint32_t ctx = usable_context();
    const std::uint32_t rows = max_rows();
    if (rows == 0) return ctx;
    return ctx == 0 ? rows : std::min(ctx, rows);
  }
  std::size_t batch_capacity() const {
    if (token_rows()) return slots();
    // Stateless embedding models pack multiple sequences into a single packed
    // segment (Segment::packed) without needing per-sequence KV slots, so the
    // wave capacity is bounded by the token/row budget rather than
    // kMaxRequestSlots (D-102).
    return std::max<std::size_t>(max_input_tokens(), 1U);
  }

  // Tokenize one text input with BOS and EOS (matching EmbeddingGemma 2's
  // AutoTokenizer default add_special_tokens=True). Refuses empty or
  // over-context inputs with 400 unless truncation is requested.
  std::expected<std::vector<std::int32_t>, api::Error> TokenizeInput(
      std::string_view text, api::Truncation truncate = api::Truncation::kNone) const;

  // Preserve projected token rows for late interaction. Inputs to MaxSim
  // are unpadded, row-normalized query and document matrices.
  static std::expected<std::vector<float>, std::string> NormalizeRows(
      std::span<const float> projected, std::uint32_t width);
  static std::expected<double, std::string> MaxSim(std::span<const float> query,
                                                   std::span<const float> document,
                                                   std::uint32_t width);

  // Mean-pool, optionally truncate to `dimensions` (Matryoshka), and L2-normalize
  // (eps = 1e-12) one sequence's projected token embeddings [rows * dim].
  static std::expected<std::vector<float>, std::string> PoolAndNormalize(
      std::span<const float> token_embeddings, std::uint32_t rows, std::uint32_t dim,
      std::optional<std::uint32_t> dimensions = std::nullopt, bool normalize = true);

  struct DocumentRows {
    engine::InjectedRows patches;
    engine::RotaryGrid grid;
    bool ValidFor(std::size_t tokens, std::uint32_t rotary_sections, std::uint64_t row_bytes) const;
  };

  // Run a batch of tokenized inputs on the shared ModelRunner in waves bounded
  // by batch_capacity() and max_input_tokens(), applying per-sequence Matryoshka
  // truncation and L2 normalization after each wave.
  std::expected<std::vector<std::vector<float>>, api::Error> EmbedTokens(
      std::span<const std::vector<std::int32_t>> sequences,
      std::span<const std::optional<std::uint32_t>> per_sequence_dimensions,
      const std::function<bool()>& go_on = {}, std::span<const std::uint8_t> normalize = {},
      const std::function<bool(std::size_t)>& active = {}, std::uint64_t* short_bytes = nullptr,
      std::span<const DocumentRows> documents = {});

  // Convenience overload when every sequence shares the same `dimensions`.
  std::expected<std::vector<std::vector<float>>, api::Error> EmbedTokens(
      std::span<const std::vector<std::int32_t>> sequences,
      std::optional<std::uint32_t> dimensions = std::nullopt,
      const std::function<bool()>& go_on = {});
};

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_ENGINE_EMBEDDING_H_
