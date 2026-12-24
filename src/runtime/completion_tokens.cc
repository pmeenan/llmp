// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/completion_tokens.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <utility>

#include "base/check.h"
#include "chat/fim.h"
#include "execution/sampling.h"
#include "tokenizer/unicode.h"

namespace llmp::runtime::api {
namespace {

Error BadPrompt(std::string message, std::string code = {}) {
  return {.status = 400,
          .type = "invalid_request_error",
          .message = std::move(message),
          .param = "prompt",
          .code = std::move(code)};
}

std::string TokenText(const tokenizer::Tokenizer& tokenizer, std::int32_t id, bool as_id) {
  if (as_id) {
    return std::format("token_id:{}", id);
  }
  std::string bytes;
  if (!tokenizer.Decode(std::span(&id, 1), {.control_tokens = true}, bytes)) {
    return std::format("token_id:{}", id);
  }
  return tokenizer::unicode::ReplaceInvalidUtf8(bytes);
}

std::string TokenBytes(const tokenizer::Tokenizer& tokenizer, std::int32_t id) {
  std::string bytes;
  if (!tokenizer.Decode(std::span(&id, 1), {.control_tokens = true}, bytes)) bytes.clear();
  return bytes;
}

}  // namespace

std::expected<std::string, Error> InspectPrompt(const tokenizer::Tokenizer& tokenizer,
                                                std::uint32_t context, RequestMemory& memory,
                                                const CompletionRequest* raw, bool decode,
                                                std::span<const std::int32_t> ids,
                                                std::string_view text, bool add_special_tokens) {
  MemoryCharge charge;
  if (decode) {
    if (!raw || raw->token_ids.size() > context)
      return detail::Bad("expected tokens within the model context", "tokens");
    std::uint64_t bytes = 0;
    for (auto id : raw->token_ids) {
      if (id < 0 || std::cmp_greater_equal(id, tokenizer.size()) ||
          tokenizer.Kind(id) == tokenizer::TokenKind::kUnused)
        return detail::Bad("token outside the model vocabulary", "tokens");
      bytes += tokenizer.Piece(id, {.control_tokens = true}).size();
    }
    const auto need = 16 * bytes + 64;
    if (!charge.Add(memory, need))
      return std::unexpected(MemoryRefusal(memory, need, "detokenizing"));
    std::string decoded;
    if (!tokenizer.Decode(raw->token_ids, {.control_tokens = true, .remove_space_prefix = true},
                          decoded))
      return detail::Bad("invalid token sequence", "tokens");
    return std::format(R"({{"prompt":{}}})",
                       detail::Quoted(tokenizer::unicode::ReplaceInvalidUtf8(decoded)));
  }
  LiteralPrompt literal;
  if (raw) {
    auto prepared = PrepareLiteralPrompt(*raw, tokenizer, context, memory.capacity(), &memory);
    if (!prepared) return std::unexpected(std::move(prepared.error()));
    literal = std::move(*prepared);
    ids = literal.tokens;
    text = *raw->prompt;
  }
  const auto bos = tokenizer.bos();
  const bool prepend = !raw && add_special_tokens && tokenizer.adds_bos() && bos &&
                       (ids.empty() || ids.front() != *bos);
  const auto count = ids.size() + static_cast<std::size_t>(prepend);
  if (count > context) return detail::Bad("prompt exceeds context", "messages");
  const auto need = 512 + 32 * count + 16 * text.size();
  if (!charge.Add(memory, need))
    return std::unexpected(MemoryRefusal(memory, need, "serializing tokens"));
  const auto optional_id = [](auto id) { return id ? std::to_string(*id) : std::string("null"); };
  std::string out = std::format(
      R"({{"count":{},"max_model_len":{},"tokenizer":{{"vocab_size":{},"bos_token_id":{},"eos_token_id":{},"add_bos_token":{}}},"prompt":{},"tokens":[)",
      count, context, tokenizer.size(), optional_id(bos), optional_id(tokenizer.eos()),
      tokenizer.adds_bos(), detail::Quoted(text));
  if (prepend) out += std::to_string(*bos);
  for (auto id : ids) {
    if (out.back() != '[') out += ',';
    out += std::to_string(id);
  }
  out += "]}";
  return out;
}

std::size_t TextCharacters(std::string_view text) {
  return static_cast<std::size_t>(
      std::ranges::count_if(text, [](unsigned char c) { return (c & 0xC0U) != 0x80U; }));
}

std::expected<LiteralPrompt, Error> PrepareLiteralPrompt(const CompletionRequest& request,
                                                         const tokenizer::Tokenizer& tokenizer,
                                                         std::uint32_t context,
                                                         std::size_t response_bytes,
                                                         RequestMemory* memory) {
  // Top scores up to the model's vocabulary (D-102); the response's bytes
  // bound how many rows may carry them (below).
  for (const auto& [name, count] : {std::pair{"logprobs", request.logprobs},
                                    std::pair{"prompt_logprobs", request.prompt_logprobs}}) {
    if (count && std::cmp_greater(*count, tokenizer.size())) {
      return std::unexpected(
          Error{.status = 400,
                .type = "invalid_request_error",
                .message = std::format("{} must be at most the model's vocabulary size, {}", name,
                                       tokenizer.size()),
                .param = name,
                .code = {}});
    }
  }
  LiteralPrompt prompt{.tokens = request.token_ids, .text = {}, .added_bos = false};
  std::optional<std::string> effective_prompt = request.prompt;
  std::vector<tokenizer::SpecialSpan> fim_spans;
  bool use_marked_fim = false;
  if (request.fim_required || request.suffix.has_value()) {
    const auto fim = chat::DetectFimTokens(tokenizer);
    if (!fim) {
      return std::unexpected(Error{.status = 400,
                                   .type = "invalid_request_error",
                                   .message =
                                       "this model's tokenizer does not support fill-in-the-middle "
                                       "(no FIM tokens found)",
                                   .param = "model",
                                   .code = "unsupported_fim"});
    }
    auto formatted = chat::FormatFimPromptMarked(*fim, request.prompt.value_or(""),
                                                 request.suffix.value_or(""), request.extra_files);
    effective_prompt = std::move(formatted.text);
    fim_spans = std::move(formatted.special_spans);
    use_marked_fim = true;
  }
  if (effective_prompt) {
    // The text's bytes are the body's; its tokens the context's (D-102),
    // and its tokenization's working set the request memory's.
    MemoryCharge charge;
    if (memory != nullptr) {
      const auto output =
          std::min<std::uint64_t>(tokenizer.OutputTokensBound(effective_prompt->size()), context);
      const auto output_bytes = std::uint64_t{2 * sizeof(std::int32_t)} * (output + 1);
      std::uint64_t need = 0;
      if (__builtin_add_overflow(tokenizer.WorkingBytes(*effective_prompt), output_bytes, &need))
        need = std::numeric_limits<std::uint64_t>::max();
      if (!charge.Add(*memory, need)) {
        return std::unexpected(MemoryRefusal(*memory, need, "tokenizing the prompt"));
      }
    }
    const tokenizer::EncodeOptions encoding{.special = tokenizer::SpecialTokens::kParse,
                                            .add_bos_eos = false,
                                            .max_bytes = effective_prompt->size(),
                                            .max_tokens = context};
    if (auto reserved = tokenizer.ReserveOutput(*effective_prompt, encoding, prompt.tokens, 1);
        !reserved)
      return std::unexpected(BadPrompt("the literal prompt cannot be tokenized"));
    auto encoded = use_marked_fim ? tokenizer.EncodeMarked(*effective_prompt, fim_spans, encoding,
                                                           prompt.tokens)
                                  : tokenizer.Encode(*effective_prompt, encoding, prompt.tokens);
    if (!encoded && encoded.error().rule == tokenizer::Rule::kOutputTooLarge) {
      return std::unexpected(BadPrompt(
          std::format("the prompt is longer than the model's context of {} tokens", context),
          "context_length_exceeded"));
    }
    if (!encoded) {
      return std::unexpected(BadPrompt("the literal prompt cannot be tokenized"));
    }
    const auto bos = tokenizer.bos();
    if (request.add_special_tokens && tokenizer.adds_bos() && bos &&
        (prompt.tokens.empty() || prompt.tokens.front() != *bos)) {
      prompt.tokens.insert(prompt.tokens.begin(), *bos);
      prompt.added_bos = true;
    }
  }
  for (const auto id : prompt.tokens) {
    if (id < 0 || std::cmp_greater_equal(id, tokenizer.size()) ||
        tokenizer.Kind(id) == tokenizer::TokenKind::kUnused) {
      return std::unexpected(
          BadPrompt("a prompt token ID is outside the model vocabulary", "invalid_token_id"));
    }
  }
  // Legacy callers set their default at intake. Raw Ollama requests
  // without a limit can use all remaining context.
  const auto max_tokens = request.options.max_tokens.value_or(
      prompt.tokens.size() < context ? context - static_cast<std::uint32_t>(prompt.tokens.size())
                                     : 0);
  prompt.max_tokens = max_tokens;
  if (prompt.tokens.empty() || prompt.tokens.size() + std::uint64_t{max_tokens} > context) {
    return std::unexpected(
        BadPrompt("prompt and completion must fit the model context; an empty prompt needs an "
                  "enabled model BOS",
                  "context_length_exceeded"));
  }
  // Score rows: the context bounds their number (prompt plus output, as
  // checked above); the response's bytes, with their top scores, bound
  // what they may hold. Each row is charged as LiteralRows::Add charges
  // it, at least: twice its own bytes and its top scores' (the supplied
  // token's among them).
  const bool score_prompt = request.prompt_logprobs || (request.echo && request.logprobs);
  const std::uint64_t prompt_top = std::max(request.prompt_logprobs.value_or(0),
                                            request.echo ? request.logprobs.value_or(0) : 0);
  const auto row_bytes = [](std::uint64_t top) {
    return 2 * (kScoreRowBytes + ((top + 1) * kTopScoreBytes));
  };
  const std::uint64_t charged =
      (score_prompt ? prompt.tokens.size() * row_bytes(prompt_top) : 0) +
      (request.logprobs ? std::uint64_t{max_tokens} * row_bytes(*request.logprobs) : 0);
  if (charged > response_bytes) {
    return std::unexpected(BadPrompt(
        std::format("the score rows would pass the response's {} bytes (the request memory, "
                    "[client] request_memory_bytes); use explicit rolling windows or fewer top "
                    "scores",
                    response_bytes),
        "score_limit_exceeded"));
  }
  prompt.score_bytes = charged;
  std::string decoded;
  tokenizer::StreamDecoder decoder(tokenizer, {.control_tokens = true});
  for (const auto id : std::span(prompt.tokens).subspan(prompt.added_bos ? 1 : 0)) {
    if (!decoder.Push(id, decoded)) {
      return std::unexpected(BadPrompt("the prompt cannot be decoded"));
    }
    if (decoded.size() > response_bytes / 6) {
      return std::unexpected(
          BadPrompt("decoded prompt exceeds the bounded response size", "response_too_large"));
    }
  }
  decoder.Finish(decoded);
  if (decoded.size() > response_bytes / 6) {
    return std::unexpected(
        BadPrompt("decoded prompt exceeds the bounded response size", "response_too_large"));
  }
  if (score_prompt && effective_prompt && decoded != *effective_prompt) {
    return std::unexpected(
        BadPrompt("scored text must round-trip through the model tokenizer; use exact token IDs "
                  "for normalized text",
                  "tokenization_changes_text"));
  }
  prompt.text = effective_prompt.value_or(decoded);
  return prompt;
}

LiteralRows::LiteralRows(const tokenizer::Tokenizer& tokenizer, bool as_id, bool controls,
                         std::size_t offset, std::size_t& budget, std::size_t limit)
    : tokenizer_(tokenizer),
      decoder_(tokenizer, {.control_tokens = controls}),
      as_id_(as_id),
      offset_(offset),
      budget_(budget),
      limit_(limit) {}

std::expected<TokenLogprob, Error> LiteralRows::Add(std::int32_t id, std::span<const float> logits,
                                                    std::uint32_t top, bool first, bool hidden) {
  if (!Token(id) || std::cmp_greater(top, tokenizer_.size())) return std::unexpected(InvalidRow());
  if (first) return Publish(id, nullptr, hidden);
  // Scored over the tokenizer's tokens alone: a wider head's padding rows
  // are never ranked and carry no probability (RE-050).
  auto scored = execution::ScoreToken(execution::VocabularyRow(logits, tokenizer_.size()), id, top);
  if (!scored) {
    return std::unexpected(Error{.status = 500,
                                 .type = "server_error",
                                 .message = "a target row is not a finite scoreable distribution",
                                 .param = "logprobs",
                                 .code = "invalid_model_logits"});
  }
  return Publish(id, &*scored, hidden);
}

std::expected<TokenLogprob, Error> LiteralRows::AddScores(std::int32_t id,
                                                          const execution::TokenScores& scores,
                                                          bool hidden) {
  if (!Token(id)) return std::unexpected(InvalidRow());
  for (const auto& value : scores.top) {
    if (value.id < 0 || std::cmp_greater_equal(value.id, tokenizer_.size()) ||
        !std::isfinite(value.logprob))
      return std::unexpected(InvalidRow());
  }
  if (!std::isfinite(scores.logprob)) return std::unexpected(InvalidRow());
  return Publish(id, &scores, hidden);
}

bool LiteralRows::Token(std::int32_t id) const {
  return id >= 0 && std::cmp_less(id, tokenizer_.size()) &&
         tokenizer_.Kind(id) != tokenizer::TokenKind::kUnused;
}

Error LiteralRows::InvalidRow() {
  return Error{.status = 500,
               .type = "server_error",
               .message = "a score row has an invalid token or top-score count",
               .param = "logprobs",
               .code = "invalid_model_token"};
}

std::expected<TokenLogprob, Error> LiteralRows::Publish(std::int32_t id,
                                                        const execution::TokenScores* scored,
                                                        bool hidden) {
  if (!Token(id)) return std::unexpected(InvalidRow());
  TokenLogprob row{.id = id,
                   .token = TokenText(tokenizer_, id, as_id_),
                   .logprob = std::nullopt,
                   .top = {},
                   .text_offset = offset_,
                   .raw = {},
                   .text_bytes = 0};
  if (bytes_) row.raw = TokenBytes(tokenizer_, id);
  if (scored != nullptr) {
    row.logprob = scored->logprob;
    for (const auto& value : scored->top) {
      row.top.push_back({.id = value.id,
                         .token = TokenText(tokenizer_, value.id, as_id_),
                         .logprob = value.logprob,
                         .rank = value.rank,
                         .raw = bytes_ ? TokenBytes(tokenizer_, value.id) : std::string()});
    }
  }
  std::size_t bytes = kScoreRowBytes + (6 * row.token.size()) + (4 * row.raw.size());
  for (const auto& value : row.top) {
    bytes += kTopScoreBytes + (6 * value.token.size()) + (4 * value.raw.size());
  }
  bytes *= 2;  // prompt metadata can appear in both response forms
  if (budget_ > limit_ || bytes > limit_ - budget_) {
    return std::unexpected(Error{.status = 413,
                                 .type = "invalid_request_error",
                                 .message = "completion scores exceed the bounded response size",
                                 .param = "logprobs",
                                 .code = "response_too_large"});
  }
  budget_ += bytes;
  if (!hidden) {
    std::string piece;
    if (!decoder_.Push(id, piece)) {
      return std::unexpected(Error{.status = 500,
                                   .type = "server_error",
                                   .message = "a token cannot be decoded",
                                   .param = "logprobs",
                                   .code = "invalid_model_token"});
    }
    offset_ += TextCharacters(piece);
  }
  return row;
}

void LiteralRows::Finish() {
  std::string rest;
  decoder_.Finish(rest);
  offset_ += TextCharacters(rest);
}

LiteralOutput::LiteralOutput(const CompletionRequest& request, LiteralPrompt& prompt,
                             const tokenizer::Tokenizer& tokenizer, std::size_t limit)
    : result_{.prompt_text = std::move(prompt.text), .logprobs = {}, .prompt_logprobs = {}},
      budget_(1024 + (6 * result_.prompt_text.size())),
      limit_(limit),
      echo_(request.echo),
      logprobs_(request.logprobs),
      prompt_logprobs_(request.prompt_logprobs),
      prompt_top_(std::max(request.prompt_logprobs.value_or(0),
                           request.echo ? request.logprobs.value_or(0) : 0)),
      score_prompt_(prompt_logprobs_ || (echo_ && logprobs_)),
      prompt_rows_(tokenizer, request.return_tokens_as_token_ids, true, 0, budget_, limit_),
      generated_rows_(tokenizer, request.return_tokens_as_token_ids, false,
                      echo_ ? TextCharacters(result_.prompt_text) : 0, budget_, limit_),
      decoder_(tokenizer, {}) {}

std::expected<std::shared_ptr<LiteralOutput>, Error> LiteralOutput::Create(
    const CompletionRequest& request, LiteralPrompt& prompt, const tokenizer::Tokenizer& tokenizer,
    RequestMemory& memory) {
  if (prompt.tokens.empty()) {
    return std::unexpected(BadPrompt("literal response needs a nonempty prompt"));
  }
  const auto limit = static_cast<std::size_t>(memory.capacity());
  if (limit < 1024 || prompt.text.size() > (limit - 1024) / 6) {
    return std::unexpected(Error{.status = 413,
                                 .type = "invalid_request_error",
                                 .message = "prompt echo exceeds the response size",
                                 .param = "prompt",
                                 .code = "response_too_large"});
  }
  auto output =
      std::shared_ptr<LiteralOutput>(new LiteralOutput(request, prompt, tokenizer, limit));
  const std::uint64_t held = prompt.score_bytes + output->budget_;
  if (!output->charge_.Add(memory, held)) {
    return std::unexpected(MemoryRefusal(memory, held, "the completion's scores"));
  }
  if (output->score_prompt_ &&
      !output->PromptRow(0, prompt.tokens.front(), {}, true, prompt.added_bos)) {
    if (!output->error_) {
      base::Fatal("a failed initial literal row has no error");
    }
    return std::unexpected(*output->error_);
  }
  return output;
}

bool LiteralOutput::PromptRow(std::size_t position, std::int32_t id, std::span<const float> row,
                              bool first, bool hidden, const execution::TokenScores* scores) {
  if (error_) {
    return false;
  }
  if (position < prompt_rows_seen_) {
    return true;  // a capacity rebuild, not another row in the response
  }
  if (position != prompt_rows_seen_ || prompt_ended_) {
    error_ = Error{.status = 500,
                   .type = "server_error",
                   .message = "literal prompt rows arrived out of order",
                   .param = "prompt_logprobs",
                   .code = "invalid_score_row"};
    return false;
  }
  auto scored = scores != nullptr ? prompt_rows_.AddScores(id, *scores, hidden)
                                  : prompt_rows_.Add(id, row, prompt_top_, first, hidden);
  if (!scored) {
    error_ = scored.error();
    return false;
  }
  if (echo_ && logprobs_) {
    result_.logprobs.push_back(*scored);
  }
  if (prompt_logprobs_) {
    result_.prompt_logprobs.push_back(std::move(*scored));
  }
  ++prompt_rows_seen_;
  return true;
}

void LiteralOutput::EndPrompt() {
  if (!prompt_ended_) {
    prompt_rows_.Finish();
    prompt_ended_ = true;
  }
}

bool LiteralOutput::GeneratedRow(std::int32_t id, std::span<const float> row,
                                 const execution::TokenScores* scores) {
  if (error_) {
    return false;
  }
  if (!logprobs_) {
    return true;
  }
  auto scored = scores != nullptr ? generated_rows_.AddScores(id, *scores)
                                  : generated_rows_.Add(id, row, *logprobs_);
  if (!scored) {
    error_ = scored.error();
    return false;
  }
  result_.logprobs.push_back(std::move(*scored));
  return true;
}

bool LiteralOutput::Text(std::string_view piece, const Send& send) {
  if (budget_ > limit_ || piece.size() > (limit_ - budget_) / 6) {
    error_ = Error{.status = 413,
                   .type = "invalid_request_error",
                   .message = "completion text exceeds the response size",
                   .param = "prompt",
                   .code = "response_too_large"};
    return false;
  }
  budget_ += 6 * piece.size();
  return piece.empty() || send(piece);
}

bool LiteralOutput::Push(std::span<const std::int32_t> fresh, const Send& send) {
  if (error_) {
    return false;
  }
  std::string piece;
  for (const auto id : fresh) {
    if (!decoder_.Push(id, piece)) {
      error_ = Error{.status = 500,
                     .type = "server_error",
                     .message = "a generated token cannot be decoded",
                     .param = "logprobs",
                     .code = "invalid_model_token"};
      return false;
    }
  }
  return Text(piece, send);
}

bool LiteralOutput::Finish(const Send& send) {
  if (error_) {
    return false;
  }
  EndPrompt();
  generated_rows_.Finish();
  std::string rest;
  decoder_.Finish(rest);
  return Text(rest, send);
}

LiteralResult LiteralOutput::TakeResult() {
  charge_.Reset();
  return std::move(result_);
}

}  // namespace llmp::runtime::api
