// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Bounded literal prompt admission and compact score metadata, independent
// of the device/model runner so CPU controls exercise BOS and byte tokens.
// The bounds are the model's (its context and vocabulary) and the
// response's bytes (`response_bytes`: the request memory's, D-102): score
// rows and their top scores are figured against it before any work, and
// charged as they are made.

#ifndef LLMP_RUNTIME_COMPLETION_TOKENS_H_
#define LLMP_RUNTIME_COMPLETION_TOKENS_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "execution/sampling.h"
#include "runtime/api.h"
#include "tokenizer/tokenizer.h"

namespace llmp::runtime::api {

struct LiteralPrompt {
  std::vector<std::int32_t> tokens;
  std::string text;
  bool added_bos = false;
  std::uint32_t max_tokens = 0;   // after tokenization, including any BOS
  std::uint64_t score_bytes = 0;  // what its score rows are charged, at most
};
// With `memory`, a text prompt's tokenization is charged to it while it
// runs (Tokenizer::WorkingBytes and the tokens), and refused when it
// does not fit.
std::expected<LiteralPrompt, Error> PrepareLiteralPrompt(const CompletionRequest& request,
                                                         const tokenizer::Tokenizer& tokenizer,
                                                         std::uint32_t context,
                                                         std::size_t response_bytes,
                                                         RequestMemory* memory = nullptr);
std::expected<std::string, Error> InspectPrompt(const tokenizer::Tokenizer& tokenizer,
                                                std::uint32_t context, RequestMemory& memory,
                                                const CompletionRequest* raw, bool decode,
                                                std::span<const std::int32_t> ids,
                                                std::string_view text, bool add_special_tokens);
std::size_t TextCharacters(std::string_view text);

// No borrowed vocabulary row survives Add. Offset tracks decoded Unicode
// characters, including shared offsets for tokens within a UTF-8 sequence.
// Finish flushes a trailing partial sequence at the prompt/output boundary.
class LiteralRows {
 public:
  // `budget` is the response bytes charged so far, shared by the request's
  // rows, which may reach `limit`.
  LiteralRows(const tokenizer::Tokenizer& tokenizer, bool as_id, bool controls, std::size_t offset,
              std::size_t& budget, std::size_t limit);
  std::expected<TokenLogprob, Error> Add(std::int32_t id, std::span<const float> logits,
                                         std::uint32_t top, bool first = false,
                                         bool hidden = false);
  // A row scored elsewhere (the device's record, T6a-3), as Add would have
  // scored it.
  std::expected<TokenLogprob, Error> AddScores(std::int32_t id,
                                               const execution::TokenScores& scores,
                                               bool hidden = false);
  void Finish();
  std::size_t offset() const { return offset_; }
  // Rows also keep their tokens' raw bytes (TokenLogprob::raw, the chat
  // route's `bytes`, T6a-4).
  void KeepBytes() { bytes_ = true; }

 private:
  bool Token(std::int32_t id) const;
  static Error InvalidRow();
  std::expected<TokenLogprob, Error> Publish(std::int32_t id, const execution::TokenScores* scored,
                                             bool hidden);
  const tokenizer::Tokenizer& tokenizer_;
  tokenizer::StreamDecoder decoder_;
  bool as_id_;
  bool bytes_ = false;
  std::size_t offset_;
  std::size_t& budget_;
  std::size_t limit_;
};

// Host-owned literal response state shared by completed-unit continuations.
// It borrows the model's tokenizer, never an Exchange or request descriptor.
// Text/row decoder offsets and the charged score buffers survive a pause;
// TakeResult ends that charge before serialization charges the final body.
class LiteralOutput final {
 public:
  ~LiteralOutput() = default;
  using Send = std::function<bool(std::string_view)>;
  static std::expected<std::shared_ptr<LiteralOutput>, Error> Create(
      const CompletionRequest& request, LiteralPrompt& prompt,
      const tokenizer::Tokenizer& tokenizer, RequestMemory& memory);
  LiteralOutput(const LiteralOutput&) = delete;
  LiteralOutput& operator=(const LiteralOutput&) = delete;
  LiteralOutput(LiteralOutput&&) = delete;
  LiteralOutput& operator=(LiteralOutput&&) = delete;
  bool score_prompt() const { return score_prompt_; }
  bool score_generation() const { return logprobs_.has_value(); }
  bool prompt_started() const { return prompt_started_; }
  void PromptStarted() { prompt_started_ = true; }
  // Position is the supplied token's index, not the preceding distribution's.
  // Rebuilding cleared state may revisit already reported prompt rows.
  // With `scores`, the row was scored elsewhere (the device, T6a-3) and
  // `row` is empty.
  bool PromptRow(std::size_t position, std::int32_t id, std::span<const float> row,
                 bool first = false, bool hidden = false,
                 const execution::TokenScores* scores = nullptr);
  void EndPrompt();
  bool GeneratedRow(std::int32_t id, std::span<const float> row,
                    const execution::TokenScores* scores = nullptr);
  // The top counts its rows ask for: the prompt's and the generation's.
  std::uint32_t prompt_top() const { return prompt_top_; }
  std::optional<std::uint32_t> generated_top() const { return logprobs_; }
  bool Push(std::span<const std::int32_t> fresh, const Send& send);
  bool Finish(const Send& send);
  const std::optional<Error>& error() const { return error_; }
  LiteralResult TakeResult();

 private:
  LiteralOutput(const CompletionRequest& request, LiteralPrompt& prompt,
                const tokenizer::Tokenizer& tokenizer, std::size_t limit);
  bool Text(std::string_view piece, const Send& send);
  LiteralResult result_;
  std::size_t budget_;
  const std::size_t limit_;
  MemoryCharge charge_;
  const bool echo_;
  const std::optional<std::uint32_t> logprobs_;
  const std::optional<std::uint32_t> prompt_logprobs_;
  const std::uint32_t prompt_top_;
  const bool score_prompt_;
  LiteralRows prompt_rows_;
  LiteralRows generated_rows_;
  tokenizer::StreamDecoder decoder_;
  std::optional<Error> error_;
  std::size_t prompt_rows_seen_ = 0;
  bool prompt_ended_ = false;
  bool prompt_started_ = false;
};

}  // namespace llmp::runtime::api

#endif  // LLMP_RUNTIME_COMPLETION_TOKENS_H_
