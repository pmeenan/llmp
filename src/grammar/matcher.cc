// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "grammar/matcher.h"

#include <dlpack/dlpack.h>
#include <xgrammar/matcher.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "grammar/internal.h"

namespace llmp::grammar {
namespace {

std::size_t BitmaskWordCount(std::int32_t vocab_size) {
  if (vocab_size <= 0) return 0;
  return (static_cast<std::size_t>(vocab_size) + 31U) / 32U;
}

}  // namespace

// -------------------- BitmaskBuffer --------------------

BitmaskBuffer::BitmaskBuffer(std::int32_t vocab_size) { Resize(vocab_size); }

void BitmaskBuffer::Resize(std::int32_t vocab_size) {
  vocab_size_ = std::max<std::int32_t>(0, vocab_size);
  words_.assign(BitmaskWordCount(vocab_size_), -1);
}

void BitmaskBuffer::FillAllAllowed() { std::ranges::fill(words_, -1); }

void ApplyBitmaskToLogits(std::span<float> logits, BitmaskView bitmask) {
  const std::size_t limit = std::min<std::size_t>(
      logits.size(), static_cast<std::size_t>(std::max(0, bitmask.vocab_size)));
  const float neg_inf = -std::numeric_limits<float>::infinity();
  const std::size_t num_words = (limit + 31U) / 32U;
  for (std::size_t w = 0; w < num_words; ++w) {
    const std::uint32_t mask =
        w < bitmask.words.size() ? static_cast<std::uint32_t>(bitmask.words[w]) : 0U;
    if (mask == 0xFFFFFFFFU) {
      continue;
    }
    const std::size_t base = w * 32U;
    const std::size_t end = std::min<std::size_t>(base + 32U, limit);
    for (std::size_t idx = base; idx < end; ++idx) {
      const auto bit = static_cast<std::uint32_t>(idx - base);
      if ((mask & (std::uint32_t{1} << bit)) == 0U) {
        logits[idx] = neg_inf;
      }
    }
  }
}

// -------------------- GrammarMatcher --------------------

struct GrammarMatcher::Impl {
  struct HistoryStep {
    bool triggered_on_this_step = false;
    bool fed_to_matcher = false;
    std::string prev_trigger_tail;
  };

  xgrammar::GrammarMatcher matcher;
  std::shared_ptr<const VocabularyAdapter::Impl> vocab;
  std::int32_t vocab_size = 0;
  std::string trigger;
  bool triggered = true;
  std::string trigger_tail;
  std::vector<HistoryStep> history;

  Impl(xgrammar::GrammarMatcher m, std::shared_ptr<const VocabularyAdapter::Impl> v,
       std::string trig)
      : matcher(std::move(m)),
        vocab(std::move(v)),
        vocab_size(vocab->vocab_size),
        trigger(std::move(trig)),
        triggered(trigger.empty()) {}

  bool AdvanceTriggerText(std::string_view piece) {
    std::string prev_tail = trigger_tail;
    trigger_tail.append(piece);
    const std::size_t pos = trigger_tail.find(trigger);
    if (pos == std::string::npos) {
      if (trigger_tail.size() >= trigger.size()) {
        trigger_tail.erase(0, trigger_tail.size() - (trigger.size() - 1));
      }
      history.push_back(HistoryStep{
          .triggered_on_this_step = false,
          .fed_to_matcher = false,
          .prev_trigger_tail = std::move(prev_tail),
      });
      return true;
    }

    const std::string remainder = trigger_tail.substr(pos + trigger.size());
    bool fed = false;
    if (!remainder.empty()) {
      if (!matcher.AcceptString(remainder)) {
        trigger_tail = std::move(prev_tail);
        return false;
      }
      fed = true;
    }
    triggered = true;
    trigger_tail.clear();
    history.push_back(HistoryStep{
        .triggered_on_this_step = true,
        .fed_to_matcher = fed,
        .prev_trigger_tail = std::move(prev_tail),
    });
    return true;
  }
};

GrammarMatcher::GrammarMatcher(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
GrammarMatcher::GrammarMatcher(GrammarMatcher&&) noexcept = default;
GrammarMatcher& GrammarMatcher::operator=(GrammarMatcher&&) noexcept = default;
GrammarMatcher::~GrammarMatcher() = default;

std::expected<GrammarMatcher, Error> GrammarMatcher::Create(const CompiledGrammarHandle& compiled,
                                                            MatcherOptions options) {
  if (!compiled.impl() || !compiled.impl()->vocab) {
    return std::unexpected(
        Error{.code = ErrorCode::kInvalidArgument, .message = "compiled grammar handle is empty"});
  }
  const std::int32_t vocab_size = compiled.impl()->vocab->vocab_size;

  std::optional<std::vector<int>> stop_override;
  if (options.override_stop_tokens.has_value()) {
    if (options.override_stop_tokens->empty()) {
      return std::unexpected(Error{
          .code = ErrorCode::kInvalidArgument,
          .message = "override_stop_tokens must not be empty",
      });
    }
    std::vector<int> stops;
    stops.reserve(options.override_stop_tokens->size());
    for (std::int32_t id : *options.override_stop_tokens) {
      if (id < 0 || id >= vocab_size) {
        return std::unexpected(Error{
            .code = ErrorCode::kInvalidArgument,
            .message = "override stop token id out of vocabulary range",
        });
      }
      stops.push_back(static_cast<int>(id));
    }
    stop_override = std::move(stops);
  }

  xgrammar::GrammarMatcher xg_matcher(compiled.impl()->compiled, std::move(stop_override),
                                      options.terminate_without_stop_token);
  std::string trig = options.trigger_sequence.value_or(std::string{});
  auto impl =
      std::make_unique<Impl>(std::move(xg_matcher), compiled.impl()->vocab, std::move(trig));
  return GrammarMatcher(std::move(impl));
}

bool GrammarMatcher::FillNextTokenBitmask(BitmaskBuffer& out) {
  if (!impl_) return false;
  if (out.vocab_size() != impl_->vocab_size) {
    out.Resize(impl_->vocab_size);
  }
  if (!impl_->triggered) {
    out.FillAllAllowed();
    return false;
  }
  if (impl_->matcher.IsTerminated()) {
    std::ranges::fill(out.words(), 0);
    return true;
  }

  std::int64_t shape[1] = {static_cast<std::int64_t>(out.word_count())};
  DLTensor tensor{};
  tensor.data = out.data();
  tensor.device = DLDevice{kDLCPU, 0};
  tensor.ndim = 1;
  tensor.dtype = xgrammar::GetBitmaskDLType();
  tensor.shape = shape;
  tensor.strides = nullptr;
  tensor.byte_offset = 0;

  return impl_->matcher.FillNextTokenBitmask(&tensor);
}

bool GrammarMatcher::AcceptToken(std::int32_t token_id) {
  if (!impl_ || token_id < 0 || token_id >= impl_->vocab_size) {
    return false;
  }
  if (!impl_->triggered) {
    const auto& decoded = impl_->vocab->tokenizer_info.GetDecodedVocab();
    const auto idx = static_cast<std::size_t>(token_id);
    const std::string_view piece = idx < decoded.size() ? std::string_view(decoded[idx]) : "";
    return impl_->AdvanceTriggerText(piece);
  }

  if (!impl_->matcher.AcceptToken(token_id)) {
    return false;
  }
  impl_->history.push_back(Impl::HistoryStep{
      .triggered_on_this_step = false,
      .fed_to_matcher = true,
      .prev_trigger_tail = {},
  });
  return true;
}

bool GrammarMatcher::AcceptString(std::string_view text) {
  if (!impl_) return false;
  if (!impl_->triggered) {
    return impl_->AdvanceTriggerText(text);
  }
  if (!impl_->matcher.AcceptString(std::string(text))) {
    return false;
  }
  impl_->history.push_back(Impl::HistoryStep{
      .triggered_on_this_step = false,
      .fed_to_matcher = true,
      .prev_trigger_tail = {},
  });
  return true;
}

std::expected<void, Error> GrammarMatcher::Rollback(int num_tokens) {
  if (!impl_) {
    return std::unexpected(
        Error{.code = ErrorCode::kInvalidArgument, .message = "matcher is empty"});
  }
  if (num_tokens < 0 || static_cast<std::size_t>(num_tokens) > impl_->history.size()) {
    return std::unexpected(Error{
        .code = ErrorCode::kInvalidArgument,
        .message = "rollback count exceeds accepted token history",
    });
  }
  int matcher_steps = 0;
  for (int i = 0; i < num_tokens; ++i) {
    Impl::HistoryStep step = std::move(impl_->history.back());
    impl_->history.pop_back();
    if (step.fed_to_matcher) {
      ++matcher_steps;
    }
    if (step.triggered_on_this_step) {
      impl_->triggered = false;
      impl_->trigger_tail = std::move(step.prev_trigger_tail);
    } else if (!impl_->triggered) {
      impl_->trigger_tail = std::move(step.prev_trigger_tail);
    }
  }
  if (matcher_steps > 0) {
    impl_->matcher.Rollback(matcher_steps);
  }
  return {};
}

void GrammarMatcher::Reset() {
  if (!impl_) return;
  impl_->matcher.Reset();
  impl_->history.clear();
  impl_->trigger_tail.clear();
  impl_->triggered = impl_->trigger.empty();
}

bool GrammarMatcher::IsTriggered() const { return impl_ && impl_->triggered; }

bool GrammarMatcher::IsCompleted() const {
  return impl_ && impl_->triggered && impl_->matcher.IsCompleted();
}

bool GrammarMatcher::IsTerminated() const {
  return impl_ && impl_->triggered && impl_->matcher.IsTerminated();
}

std::int32_t GrammarMatcher::vocab_size() const { return impl_ ? impl_->vocab_size : 0; }

}  // namespace llmp::grammar
