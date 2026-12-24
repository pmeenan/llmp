// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <format>
#include <functional>
#include <limits>
#include <optional>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "artifact/artifact.h"
#include "base/check.h"
#include "chat/chat.h"
#include "engine/checkpoint_file.h"
#include "engine/live_state.h"
#include "engine/plan_account.h"
#include "execution/draft_schedule.h"
#include "execution/sampling.h"
#include "memory/reclaim.h"
#include "platform/files.h"
#include "platform/kept_files.h"
#include "runtime/intake_limits.h"
#include "runtime/llm_internal.h"
#include "runtime/model_settings.h"
#include "runtime/prefill.h"
#include "runtime/serving.h"
#include "runtime/serving_support.h"
#include "runtime/turn_reuse.h"
#include "tokenizer/tokenizer.h"

namespace llmp::runtime {
namespace {
using serving_support::Error;
using serving_support::Seconds;
}  // namespace
Llm::GenerationSession::GenerationSession(Llm& model, Branch& branch,
                                          const GenerateOptions& options, Generation& out)
    : model_(model), branch_(branch), options_(options), out_(out) {}

Llm::GenerationSession::~GenerationSession() {
  base::Check(finished_, "an unfinished generation session was destroyed");
}

std::expected<std::unique_ptr<Llm::GenerationSession>, std::string> Llm::BeginGeneration(
    Branch& branch, const std::vector<float>& last, const GenerateOptions& options, Generation& out,
    bool resume, std::optional<std::int32_t> chosen) {
  CheckBranch(branch);
  // A resumed generation chooses nothing from `last`: after a restore of its
  // spilled state (no prefill) there are none.
  if (last.empty() && !resume && !chosen) {
    return Error(std::format("{} has no prefill's logits to generate from", name_));
  }
  if (chosen && (resume || options.keep_logits || options.on_logits || options.tool_sampling ||
                 options.grammar_constraint || options.modifiers ||
                 (options.sampling && options.sampling->temperature > 0) ||
                 !execution::InVocabulary(*chosen, tokenizer_ ? tokenizer_->size() : 0) ||
                 std::cmp_greater_equal(*chosen, logit_width_)))
    return Error("the prompt token does not satisfy the generation output contract");
  // R5b3: an entry snapshot this turn wants is this generation's to owe,
  // a fresh one's only (a resumption's state is past its input's end).
  const std::uint64_t snapshot_room = std::exchange(branch.entry_snapshot_room_, 0);
  branch.entry_snapshot_pending_ = 0;
  if (options.max_tokens == 0) {
    return Error("generation needs a positive token budget");
  }
  if (branch.generation_active_ || branch.prompt_session_ != nullptr) {
    return Error("the conversation already has an active session");
  }
  if (resume && (out.tokens.empty() || out.stopped || out.tokens.size() >= options.max_tokens ||
                 branch.history_.size() + 1 >= context_)) {
    return Error("a resumed generation needs an unfinished generation within the context");
  }
  if (options.principal_scope && branch.principal_scope_ != *options.principal_scope) {
    // `branch.history_` already holds the new request's prompt tokens; switch
    // scope without publishing them under the previous principal's scope.
    branch.principal_scope_ = *options.principal_scope;
    branch.cross_published_len_ = 0;
    branch.conv_id_ = NextCrossHistoryConvId();
  }
  // Publish the prompt tokens immediately after Prefill / ReusePrompt (once
  // principal_scope is reconciled) so parallel sibling requests get live
  // CrossHistoryPool hits before this generation finishes.
  PublishCrossHistory(branch);
  branch.generation_active_ = true;
  auto session =
      std::unique_ptr<GenerationSession>(new GenerationSession(*this, branch, options, out));
  branch.generation_session_ = session.get();
  if (auto began = session->Begin(last, resume, chosen); !began) {
    session->Close();
    return std::unexpected(began.error());
  }
  // Taken once the first token is out, before the first decode step
  // changes the state (CaptureEntrySnapshot), off that token's path.
  if (!resume && snapshot_room != 0 && SnapshotEntries()) {
    branch.entry_snapshot_pending_ = snapshot_room;
  }
  return session;
}

bool Llm::GenerationReadyFor(const Branch& branch) const {
  CheckBranch(branch);
  return branch.generation_active_ && branch.generation_session_ &&
         !branch.generation_session_->done() && branch.generation_session_->initialized_ &&
         !branch.generation_session_->prepared_ && !branch.generation_session_->publishing_;
}

std::optional<std::uint32_t> Llm::RemainingGenerationRowsFor(const Branch& branch) const {
  CheckBranch(branch);
  if (!branch.generation_session_) return std::nullopt;
  if (branch.generation_session_->done()) return 0;
  if (!branch.generation_session_->initialized_ || branch.generation_session_->prepared_ ||
      branch.generation_session_->publishing_)
    return std::nullopt;
  const auto& session = *branch.generation_session_;
  const auto rows = session.options_.max_tokens > session.out_.tokens.size()
                        ? session.options_.max_tokens - session.out_.tokens.size()
                        : 0;
  if (rows > UINT32_MAX) return std::nullopt;
  return static_cast<std::uint32_t>(rows);
}

bool Llm::GenerationSession::IsStop(std::int32_t token,
                                    const chat::ToolSampling* constraint) const {
  if (constraint == nullptr) constraint = options_.tool_sampling.get();
  return !(constraint && constraint->ReasoningBoundary(token)) && options_.stop &&
         (std::ranges::find(model_.stops_, token) != model_.stops_.end() ||
          (std::ranges::find(options_.extra_stops, token) != options_.extra_stops.end() &&
           !(constraint && constraint->ContinuesRouteStop(token))));
}

bool Llm::GenerationSession::Report() {
  // The new tokens since the last call, to on_tokens: false ends the
  // generation.
  if (!options_.on_tokens) {
    return true;
  }
  std::size_t visible = std::min<std::size_t>(out_.tokens.size(), options_.max_tokens);
  if (out_.stopped && visible == out_.tokens.size() && visible > 0 &&
      !(options_.tool_sampling && options_.tool_sampling->Preserves(out_.tokens.back()))) {
    --visible;  // the stop token
  }
  const std::span<const std::int32_t> fresh =
      std::span<const std::int32_t>(out_.tokens).subspan(reported_, visible - reported_);
  reported_ = visible;
  return options_.on_tokens(fresh);
}

Status Llm::GenerationSession::Begin(const std::vector<float>& last, bool resume,
                                     std::optional<std::int32_t> chosen) {
  if (!model_.ReserveTokens(branch_, all_, all_charge_, branch_.history_.size() + 1)) {
    return Error("native generation history exceeds the execution budget");
  }
  branch_.sampling_.reset();
  branch_.tool_sampling_ = options_.tool_sampling.get();
  branch_.modifiers_ = options_.modifiers;
  branch_.grammar_constraint_ = options_.grammar_constraint.get();
  if (options_.sampling && options_.sampling->temperature > 0) {
    branch_.sampling_ = options_.sampling;
    branch_.seed_ = options_.seed;
  }
  if (resume) {
    // The anchor was chosen and reported before the preemption; the state
    // now holds exactly the tokens before it again. Sampling stays keyed by
    // absolute position, so the continuation draws as it would have.
    out_.cancelled = false;
    all_ = branch_.history_;
    all_.push_back(out_.tokens.back());
    position_ = static_cast<std::uint32_t>(branch_.history_.size());
    reported_ = std::min<std::size_t>(out_.tokens.size(), options_.max_tokens);
    start_ = Clock::now();
    initialized_ = true;
    return {};
  }
  if (options_.prepare_output && !options_.prepare_output(1)) {
    out_ = {};  // a fresh request never exposes a caller's previous generation
    out_.cancelled = true;
    all_ = branch_.history_;
    position_ = static_cast<std::uint32_t>(branch_.history_.size());
    start_ = Clock::now();
    initialized_ = true;
    return {};
  }
  if (options_.tool_sampling)
    options_.tool_sampling->Budget(options_.max_tokens, model_.context_ - branch_.history_.size());
  base::Check(options_.teacher.empty() || !options_.tool_sampling,
              "a teacher-forced generation with tool sampling");
  auto first = [&]() -> std::expected<std::int32_t, std::string> {
    if (!options_.teacher.empty()) return options_.teacher[0];
    if (chosen) return *chosen;
    return model_.Choose(branch_, last, branch_.history_.size());
  }();
  if (!first) {
    return std::unexpected(first.error());
  }
  if (options_.tool_sampling) {
    auto plan = options_.tool_sampling->Plan(*first);
    if (!plan) return std::unexpected(plan.error());
    *first = plan->tokens.front();
    options_.tool_sampling->Certain({plan->tokens.begin() + 1, plan->tokens.end()});
    if (auto accepted = options_.tool_sampling->Accept(*first); !accepted)
      return std::unexpected(accepted.error());
  }
  if (options_.grammar_constraint) {
    if (!options_.grammar_constraint->AcceptToken(*first) && !IsStop(*first)) {
      options_.grammar_constraint->Refuse();
      return Error("grammar matcher rejected sampled token");
    }
  }
  out_.tokens = {*first};
  ++model_.counts_.generated_tokens;  // committed: /metrics' generation tokens
  if (options_.on_unit) options_.on_unit();
  if (options_.keep_logits) {
    out_.logits = {last};
  }
  out_.stopped = IsStop(out_.tokens.back()) ||
                 (options_.grammar_constraint && options_.grammar_constraint->IsTerminated());
  out_.cancelled = options_.on_logits && !options_.on_logits(*first, last);
  out_.cancelled = !Report() || out_.cancelled;
  // Every token so far, the anchor (the last generated, not yet in the
  // state) last; pos: how many the state holds.
  all_ = branch_.history_;
  all_.push_back(out_.tokens.back());
  position_ = static_cast<std::uint32_t>(branch_.history_.size());
  start_ = Clock::now();
  initialized_ = true;
  return {};
}

bool Llm::GenerationSession::done() const {
  return finished_ || !ran_ || out_.stopped || out_.cancelled ||
         out_.tokens.size() >= options_.max_tokens;
}

std::expected<Llm::GenerationSession::Step, std::string> Llm::GenerationSession::PrepareStep(
    bool defer_capacity) {
  base::Check(!prepared_ && !done(), "preparing a generation without a next step");
  refusal_.clear();
  if (position_ + 1 >= model_.usable_context()) {
    ran_ = Error(std::format("{}'s conversation reached its context of {}", model_.name_,
                             model_.usable_context()));
    failed_prefix_valid_ = true;
    return std::unexpected(ran_.error());
  }
  left_ = static_cast<std::uint32_t>(options_.max_tokens - out_.tokens.size());
  certain_rows_ = 0;
  if (options_.tool_sampling) {
    options_.tool_sampling->Budget(left_, model_.context_ - position_ - 1);
    const auto cap = model_.caps_.max_segment_rows != 0 ? model_.caps_.max_segment_rows : left_;
    certain_rows_ = std::min({options_.tool_sampling->certain().size(), std::size_t{left_ - 1},
                              std::size_t{cap - 1}, std::size_t{model_.context_ - position_ - 2}});
    if (certain_rows_ != 0) {
      auto tentative = *options_.tool_sampling;
      for (std::size_t i = 0; i < certain_rows_; ++i) {
        const auto token = options_.tool_sampling->certain()[i];
        if (IsStop(token, &tentative) || !tentative.Accept(token)) {
          certain_rows_ = i;
          break;
        }
      }
    }
  }
  const bool need_logits = options_.keep_logits || static_cast<bool>(options_.on_logits) ||
                           !options_.teacher.empty() || branch_.HostOnly();
  // Rows asked for only to be scored may be scored on the device instead
  // (T6a-3): plain steps and device-sampled verifies, with no kept rows or
  // teacher. A tool constraint may plan another token than the drawn one:
  // host rows.
  const bool device_scores = options_.on_logits && options_.on_scores && !options_.keep_logits &&
                             !options_.tool_sampling && !branch_.HostOnly() &&
                             options_.teacher.empty() && certain_rows_ == 0 &&
                             options_.score_top <= execution::kSampleTopMost;
  const bool speculative = options_.teacher.empty() &&
                           model_.SpeculatesFrom(all_, branch_, need_logits && !device_scores);
  // A greedy drafterless step that proposes nothing may still verify its
  // anchor in a wave, filled to the verify rows (DecodeWork::fill_verify):
  // it reserves a verify's tokens and state as a proposing step does.
  const bool verify_rows =
      speculative ||
      (certain_rows_ == 0 && (!need_logits || (device_scores && model_.samples_on_device())) &&
       model_.FillsVerifyFor(branch_));
  const auto step_tokens = [&]() -> std::uint32_t {
    if (certain_rows_ != 0) return static_cast<std::uint32_t>(certain_rows_ + 1);
    return verify_rows ? model_.StepTokenBoundFor(branch_, left_, true) : 1U;
  }();
  if (options_.prepare_output && !options_.prepare_output(step_tokens)) {
    out_.cancelled = true;
    return std::unexpected("generation output preparation cancelled");
  }
  if (!model_.ReserveTokens(branch_, all_, all_charge_, all_.size() + step_tokens)) {
    refusal_ = "native generation history exceeds the execution budget";
    if (defer_capacity) {
      return std::unexpected(refusal_);
    }
    ran_ = Error(refusal_);
    failed_prefix_valid_ = true;
    return std::unexpected(ran_.error());
  }
  if (auto prepared = model_.PrepareDecodeStateFor(
          branch_, position_, left_, static_cast<std::uint32_t>(certain_rows_), verify_rows);
      !prepared) {
    if (defer_capacity && model_.StateRefusedFor(branch_) && model_.StateUsableFor(branch_)) {
      // Refused before dispatch: the session stays active and unprepared,
      // its state and history as the last completed step left them.
      refusal_ = prepared.error().empty() ? "the state's capacity refused it" : prepared.error();
      return std::unexpected(refusal_);
    }
    ran_ = prepared;
    failed_prefix_valid_ = model_.StateUsableFor(branch_);
    return std::unexpected(ran_.error());
  }
  prepared_ = true;
  speculative_ = speculative;
  return Step{.all = all_,
              .position = position_,
              .left = left_,
              .speculative = speculative_,
              .need_logits = need_logits,
              .certain = certain_rows_ != 0 ? options_.tool_sampling->certain().first(certain_rows_)
                                            : std::span<const std::int32_t>{},
              .forced = options_.tool_sampling && !options_.tool_sampling->certain().empty(),
              .device_top = device_scores ? std::max(options_.score_top, 1U) : 0U};
}

Status Llm::GenerationSession::FailStep(std::string error, bool prefix_valid) {
  base::Check(prepared_, "failing a generation without a prepared step");
  prepared_ = false;
  ran_ = Error(std::move(error));
  failed_prefix_valid_ = prefix_valid;
  return ran_;
}

Status Llm::GenerationSession::FailAfterAnchor(std::string error) {
  base::Check(prepared_, "failing a generation without a prepared step");
  prepared_ = false;
  ran_ = Error(std::move(error));
  if (certain_rows_ != 0 && options_.tool_sampling) {
    const auto known = options_.tool_sampling->certain().first(certain_rows_);
    all_.insert(all_.end(), known.begin(), known.end());
  }
  position_ += static_cast<std::uint32_t>(certain_rows_ + 1);
  failed_prefix_valid_ = model_.StateUsableFor(branch_);
  return ran_;
}

bool Llm::ToolsUnrestricted(const chat::ToolSampling* mask) {
  return mask == nullptr || (mask->certain().empty() && mask->Identity());
}

bool Llm::ToolsUnrestricted(const Branch& branch) {
  return !branch.HostOnly() && ToolsUnrestricted(branch.tool_sampling_);
}

bool Llm::GreedyWithoutRows(const PreparedGeneration& unit) {
  return unit.branch != nullptr && unit.session != nullptr && !unit.step.need_logits &&
         !unit.step.forced && !unit.branch->sampling_.has_value() &&
         ToolsUnrestricted(*unit.branch);
}

bool Llm::PaddedHead() const {
  return tokenizer_ && tokenizer_->size() < logit_width_ &&
         choice_vocabulary_ != tokenizer_->size();
}

bool Llm::DeviceChooses(const chat::ToolSampling* mask) const {
  // A served head's device argmax chooses within its tokenizer's
  // vocabulary (RE-050), never a padding row. Only an unbounded head wider
  // than the tokenizer may pick one: the host then chooses again from that
  // row's read-back logits, so without retained head rows the host chooses
  // every token.
  if (!head_rows_ && PaddedHead()) return false;
  return mask == nullptr || (mask->certain().empty() && (head_rows_ || mask->Identity()));
}

bool Llm::DeviceChooses(const Branch& branch) const {
  return !branch.HostOnly() && DeviceChooses(branch.tool_sampling_);
}

Llm::DecodeOutputMode Llm::ResolveDecodeOutput(bool sampling, bool need_logits,
                                               std::uint32_t device_top, bool forced,
                                               const chat::ToolSampling* mask,
                                               const GrammarConstraint* grammar) const {
  if (grammar != nullptr) {
    return DecodeOutputMode{};
  }
  DecodeOutputMode out;
  const bool plain_greedy = !need_logits && !forced && !sampling && DeviceChooses(mask);
  const bool plain_sampled =
      device_sampling_ && !caps_.mixed_causal && (!need_logits || device_top != 0) && !forced &&
      (sampling || device_top != 0) && !PaddedHead() && ToolsUnrestricted(mask);
  out.decode_greedy = device_greedy_ && (plain_greedy || plain_sampled);
  out.decode_sampled = out.decode_greedy && plain_sampled;

  const bool scored = need_logits && device_top != 0;
  bool verify_device = device_verify_ && (!need_logits || scored);
  if (verify_device && scored &&
      (!device_sampling_ || caps_.mixed_causal || PaddedHead() || !ToolsUnrestricted(mask))) {
    verify_device = false;
  }
  if (verify_device) {
    const bool sampled_mode = sampled_spec_ == SampledSpeculation::kDevice ||
                              (sampled_spec_ == SampledSpeculation::kAuto &&
                               (history_only_ || SupportsDeviceSampledDrafters()));
    verify_device = sampling ? (sampled_mode && device_sampling_ && !caps_.mixed_causal &&
                                !PaddedHead() && ToolsUnrestricted(mask) && DeviceChooses(mask))
                             : DeviceChooses(mask);
  }
  out.verify_greedy = verify_device;
  out.verify_sampled = verify_device && (sampling || device_top != 0);
  return out;
}

Llm::DecodeOutputMode Llm::DecodeOutputFor(const GenerateOptions& options) const {
  if (options.grammar_constraint || options.modifiers) {
    return DecodeOutputMode{};
  }
  const bool sampled = options.sampling && options.sampling->temperature > 0;
  const bool need_logits =
      options.keep_logits || static_cast<bool>(options.on_logits) || !options.teacher.empty();
  const bool device_scores = options.on_logits && options.on_scores && !options.keep_logits &&
                             !options.tool_sampling && options.teacher.empty() &&
                             options.score_top <= execution::kSampleTopMost;
  const std::uint32_t device_top = device_scores ? std::max(options.score_top, 1U) : 0U;
  const bool forced = options.tool_sampling && !options.tool_sampling->certain().empty();
  return ResolveDecodeOutput(sampled, need_logits, device_top, forced, options.tool_sampling.get(),
                             options.grammar_constraint.get());
}

bool Llm::DeviceGreedy(const PreparedGeneration& unit) const {
  return unit.branch != nullptr && unit.session != nullptr && !unit.step.need_logits &&
         !unit.step.forced && !unit.branch->sampling_.has_value() && DeviceChooses(*unit.branch);
}

bool Llm::DeviceSampled(const PreparedGeneration& unit) const {
  // The mixed causal trial dispatches decode rows as prompt rows, which the
  // device sampler does not take. A row asked for only to be scored is
  // scored by the record (T6a-3), a greedy owner's at temperature 0.
  return device_sampling_ && !caps_.mixed_causal && unit.branch != nullptr &&
         unit.session != nullptr && (!unit.step.need_logits || unit.step.device_top != 0) &&
         !unit.step.forced && (unit.branch->sampling_.has_value() || unit.step.device_top != 0) &&
         !PaddedHead() && ToolsUnrestricted(*unit.branch);
}

bool Llm::DeviceSampledVerify(const Branch& branch, bool need_logits,
                              [[maybe_unused]] std::size_t wave) const {
  // As DeviceSampled, for a verify's rows: the record's token is the
  // target's draw at each row, which a point-mass draft must equal.
  // kAuto: drafterless models and models supporting device-sampled drafters;
  // other drafter models keep main's path at every width. Whether a sampled wave speculates at all
  // is the speed policy's, by sampled waves' own measured costs (execution/adaptive_wave_mode.h);
  // which verify it takes stays this proxy until SpeedPolicy-2 costs both.
  const bool mode = sampled_spec_ == SampledSpeculation::kDevice ||
                    (sampled_spec_ == SampledSpeculation::kAuto &&
                     (history_only_ || SupportsDeviceSampledDrafters()));
  return mode && device_verify_ && device_sampling_ && !caps_.mixed_causal &&
         branch.sampling_.has_value() && !need_logits && !PaddedHead() &&
         ToolsUnrestricted(branch) && DeviceChooses(branch);
}

Status Llm::GenerationSession::ApplyChosen(std::int32_t token,
                                           std::optional<execution::TokenScores> scores) {
  base::Check(prepared_ && !speculative_, "applying an unprepared ordinary generation step");
  prepared_ = false;
  return ApplyTokens({token}, {}, 0,
                     scores ? std::span<const execution::TokenScores>(&*scores, 1)
                            : std::span<const execution::TokenScores>{});
}

Status Llm::GenerationSession::ApplyPlain(std::vector<float> row) {
  base::Check(prepared_ && !speculative_, "applying an unprepared ordinary generation step");
  prepared_ = false;
  const std::size_t made = out_.tokens.size();
  auto next = made < options_.teacher.size()
                  ? std::expected<std::int32_t, std::string>(options_.teacher[made])
                  : model_.Choose(branch_, row, position_ + 1);
  if (!next) {
    ran_ = std::unexpected(next.error());
    ++position_;  // the anchor was processed before sampling failed
    failed_prefix_valid_ = model_.StateUsableFor(branch_);
    return ran_;
  }
  std::vector<std::vector<float>> logits;
  if (options_.keep_logits || options_.on_logits) {
    logits.push_back(std::move(row));
  }
  return ApplyTokens({*next}, std::move(logits));
}

Status Llm::GenerationSession::ApplyCertain(std::vector<float> row,
                                            std::vector<std::vector<float>> logits) {
  base::Check(prepared_ && options_.tool_sampling,
              "applying a certain span without prepared canonical tokens");
  auto& constraint = *options_.tool_sampling;
  auto tentative = constraint;
  const auto known = constraint.certain().first(certain_rows_);
  for (const auto token : known) {
    if (auto accepted = tentative.Accept(token); !accepted) {
      constraint.Refuse();  // the request's refusal, not the copy's
      return FailAfterAnchor(accepted.error());
    }
  }
  tentative.Budget(left_ - certain_rows_, model_.context_ - position_ - certain_rows_ - 1);
  const bool more = constraint.certain().size() > certain_rows_;
  auto next = more ? std::expected<std::int32_t, std::string>(constraint.certain()[certain_rows_])
                   : model_.Choose(branch_, row, position_ + certain_rows_ + 1, &tentative);
  if (!next) return FailAfterAnchor(next.error());
  std::vector<std::int32_t> kept(known.begin(), known.end());
  kept.push_back(*next);
  // Their IDs remain in this completed unit until publication; consuming the
  // queue cannot change any borrowed engine span because all work has retired.
  constraint.ConsumeCertain(certain_rows_ + (more ? 1 : 0));
  prepared_ = false;
  return ApplyTokens(std::move(kept), std::move(logits), certain_rows_ + (more ? 1 : 0));
}

Status Llm::GenerationSession::ApplySpeculative(std::vector<std::int32_t> kept,
                                                std::vector<std::vector<float>> logits,
                                                std::uint64_t drafted, std::uint64_t filler_kept,
                                                std::vector<execution::TokenScores> scores) {
  base::Check(prepared_ && speculative_, "applying an unprepared speculative generation step");
  prepared_ = false;
  out_.drafted += drafted;
  if (kept.empty() || kept.size() > left_ ||
      (options_.keep_logits && logits.size() != kept.size()) ||
      (options_.on_logits && logits.size() != kept.size() &&
       (!options_.on_scores || scores.size() != kept.size()))) {
    // Refuse a broken runner contract before indexing borrowed rows.
    // The completed verify still retires its owed commit/restore.
    constexpr std::string_view reason =
        "a speculative step returned inconsistent token/logit counts";
    if (auto settled = model_.SettleFor(branch_); !settled) {
      ran_ = Error(std::format("{}; settling failed: {}", reason, settled.error()));
    } else {
      ran_ = Error(std::string(reason));
    }
    return ran_;
  }
  // A filled verify's kept filler is reply, not accepted drafts.
  out_.accepted += kept.size() - 1 - std::min<std::uint64_t>(filler_kept, kept.size() - 1);
  return ApplyTokens(std::move(kept), std::move(logits), 0, scores);
}

Status Llm::GenerationSession::ApplyTokens(std::vector<std::int32_t> kept,
                                           std::vector<std::vector<float>> logits,
                                           std::size_t known,
                                           std::span<const execution::TokenScores> scores) {
  // User callbacks may reenter the model. Its partially published token
  // batch is not an independently completed peer until this method returns.
  struct Publishing {
    explicit Publishing(bool& flag) : active(flag) { active = true; }
    Publishing(const Publishing&) = delete;
    Publishing& operator=(const Publishing&) = delete;
    Publishing(Publishing&&) = delete;
    Publishing& operator=(Publishing&&) = delete;
    ~Publishing() { active = false; }
    bool& active;
  } publication(publishing_);
  if (++out_.steps == 1) {
    out_.first_step = Clock::now();
  }
  // The anchor and the accepted drafts are in the state now; the last
  // kept token is the next anchor. The generation ends at a stop token,
  // though the state holds what was accepted after it.
  base::Check(kept.size() <= all_.capacity() - all_.size(),
              "completed generation exceeded its funded token bound");
  position_ += static_cast<std::uint32_t>(kept.size());
  all_.insert(all_.end(), kept.begin(), kept.end());
  constexpr std::size_t kLiveCrossPublishStride = 32U;
  if (position_ >= branch_.cross_published_len_ + kLiveCrossPublishStride) {
    model_.PublishCrossHistory(branch_, std::span<const std::int32_t>(all_).first(position_));
  }
  bool unit_noted = false;  // on_unit, once for the unit's committed tokens
  for (std::size_t i = 0; i < kept.size() && out_.tokens.size() < options_.max_tokens; ++i) {
    std::int32_t token = kept[i];
    if (options_.tool_sampling && i + 1 == kept.size() &&
        options_.tool_sampling->certain().empty()) {
      options_.tool_sampling->Budget(options_.max_tokens - out_.tokens.size(),
                                     model_.context_ - position_);
      auto planned = options_.tool_sampling->Plan(token);
      if (!planned) {
        ran_ = std::unexpected(planned.error());
        out_.cancelled = true;
        break;
      }
      token = planned->tokens.front();
      all_.back() = token;  // the local, not-yet-processed anchor only
      options_.tool_sampling->Certain({planned->tokens.begin() + 1, planned->tokens.end()});
    }
    if (options_.tool_sampling) {
      if (auto accepted = options_.tool_sampling->Accept(token); !accepted) {
        ran_ = std::unexpected(accepted.error());
        out_.cancelled = true;
        break;
      }
    }
    if (options_.grammar_constraint) {
      if (!options_.grammar_constraint->AcceptToken(token) && !IsStop(token)) {
        options_.grammar_constraint->Refuse();
        ran_ = Error("grammar matcher rejected sampled token");
        out_.cancelled = true;
        break;
      }
    }
    out_.tokens.push_back(token);
    ++model_.counts_.generated_tokens;
    if (!std::exchange(unit_noted, true) && options_.on_unit) options_.on_unit();
    if (options_.keep_logits) {
      out_.logits.push_back(logits[i]);
    }
    if (options_.on_logits) {
      // The device's scores for a device-scored row (T6a-3), else its row.
      if (i < scores.size() && options_.on_scores) {
        if (!options_.on_scores(token, scores[i])) out_.cancelled = true;
      } else if (i < logits.size()) {
        if (!options_.on_logits(token, logits[i])) out_.cancelled = true;
      } else {
        ran_ = Error("a scored token returned neither its row nor its scores");
        out_.cancelled = true;
        break;
      }
    }
    if (IsStop(token) ||
        (options_.grammar_constraint && options_.grammar_constraint->IsTerminated())) {
      out_.stopped = true;
    }
    // A scoring response associates each visible token with its row.
    // Deliver it now, so a stop string cannot collect later verify rows.
    // The entire accepted verify is already complete and is still settled.
    if (options_.on_logits || options_.tool_sampling) {
      out_.cancelled = !Report() || out_.cancelled;
    }
    if (out_.stopped || out_.cancelled) {
      if (options_.tool_sampling && i + 1 < known) {
        // A callback can yield within this completed unit. Only delivered IDs
        // advanced the lexical cursor; preserve its still-known suffix for the
        // restored public prefix, rather than resampling or losing the grammar.
        std::vector<std::int32_t> pending(kept.begin() + static_cast<std::ptrdiff_t>(i + 1),
                                          kept.begin() + static_cast<std::ptrdiff_t>(known));
        const auto tail = options_.tool_sampling->certain();
        pending.insert(pending.end(), tail.begin(), tail.end());
        options_.tool_sampling->Certain(std::move(pending));
      }
      break;
    }
  }
  if (!options_.on_logits && !options_.tool_sampling) {
    out_.cancelled = !Report() || out_.cancelled;
  }
  return {};
}

void Llm::GenerationSession::EndRefused() {
  base::Check(refused() && !prepared_ && ran_.has_value(),
              "ending a generation that was not refused");
  // Named as a prefill's refusal names its chunk (positions only, D-014).
  ran_ = Error(std::format("{}'s decode step at {}: {}", model_.name_, position_,
                           std::exchange(refusal_, {})));
  failed_prefix_valid_ = model_.StateUsableFor(branch_);
}

Status Llm::GenerationSession::RunScalarStep(bool defer_capacity) {
  model_.CaptureEntrySnapshot(branch_);  // R5b3: before the state moves on
  auto step = PrepareStep(defer_capacity);
  if (!step) {
    if (out_.cancelled && ran_) return {};
    return std::unexpected(step.error());
  }
  const auto started = Clock::now();
  // A lone step follows the speed policy as a wave of one does
  // (RunPreparedGenerationWave): plain where speculation does not win.
  const bool sampled = model_.sampling(branch_);
  const std::uint64_t plan_mark = model_.wave_mode_ ? engine::NextPlanUse() : 0;
  const std::uint64_t members = execution::AdaptiveWaveMode::Identity(policy_serial_);
  // A probe waits for a step that can fill its verify, at a shape whose
  // draft-verify graphs exist (as a wave's does).
  if (step->speculative && !step->forced && step->left > 1 && model_.wave_mode_ &&
      (model_.wave_mode_->Choose(1, sampled) == execution::AdaptiveWaveMode::Mode::kPlain ||
       (model_.wave_mode_->probing(1, sampled) &&
        (step->left < model_.verify_rows_ ||
         !model_.wave_mode_->ProbeReady(1, members, sampled))))) {
    PreparedGeneration unit{.session = this,
                            .branch = &branch_,
                            .step = *step,
                            .row = {},
                            .kept = {},
                            .logits = {},
                            .drafted = 0,
                            .result = {},
                            .failed_prefix_valid = false,
                            .anchor_processed = false,
                            .chosen = std::nullopt};
    model_.RunPlain(std::span(&unit, 1));
    if (!unit.result) {
      return unit.anchor_processed ? FailAfterAnchor(unit.result.error())
                                   : FailStep(unit.result.error(), unit.failed_prefix_valid);
    }
    auto token = unit.chosen ? std::expected<std::int32_t, std::string>(*unit.chosen)
                             : model_.Choose(branch_, unit.row, std::uint64_t{step->position} + 1);
    if (!token) return FailAfterAnchor(token.error());
    if (model_.wave_mode_) {
      model_.wave_mode_->Observe(1, execution::AdaptiveWaveMode::Mode::kPlain, 0, 0, sampled);
      model_.wave_mode_->Shaped(1, execution::AdaptiveWaveMode::Mode::kPlain,
                                model_.PlansUsedSince(plan_mark), members, sampled);
    }
    ++model_.wave_forms_[1].lone_plain;
    model_.calibration_samples_.DecodeStep(step->position, 1.0, Seconds(Clock::now() - started));
    std::vector<std::vector<float>> logits;
    std::vector<execution::TokenScores> scores;
    if (unit.scores) {
      scores.push_back(std::move(*unit.scores));
    } else if (step->need_logits) {
      logits.push_back(std::move(unit.row));
    }
    return ApplySpeculative({*token}, std::move(logits), 0, 0, std::move(scores));
  }
  if (step->speculative && !step->forced) {
    std::vector<std::int32_t> kept;
    std::vector<std::vector<float>> logits;
    bool prefix_kept = false;
    bool anchor_processed = false;
    auto ran = model_.SpecStepFor(branch_, step->all, step->position, step->left, kept,
                                  step->need_logits ? &logits : nullptr, out_.drafted, &prefix_kept,
                                  &anchor_processed);
    if (!ran) {
      return anchor_processed ? FailAfterAnchor(ran.error()) : FailStep(ran.error(), prefix_kept);
    }
    if (model_.wave_mode_) {
      ++model_.wave_forms_[1].lone_speculative;
      model_.wave_mode_->Shaped(1, execution::AdaptiveWaveMode::Mode::kSpeculative,
                                model_.PlansUsedSince(plan_mark), members, sampled);
    }
    // Its decode speed (calibration.h: the decode floor's).
    model_.calibration_samples_.DecodeStep(step->position, static_cast<double>(kept.size()),
                                           Seconds(Clock::now() - started));
    // SpecStep already updated the legacy counter, including partial failures.
    return ApplySpeculative(std::move(kept), std::move(logits), 0);
  }
  PreparedGeneration unit{.session = this,
                          .branch = &branch_,
                          .step = *step,
                          .row = {},
                          .kept = {},
                          .logits = {},
                          .drafted = 0,
                          .result = {},
                          .failed_prefix_valid = false,
                          .anchor_processed = false,
                          .chosen = std::nullopt};
  model_.RunPlain(std::span(&unit, 1));
  if (!unit.result) {
    return unit.anchor_processed ? FailAfterAnchor(unit.result.error())
                                 : FailStep(unit.result.error(), unit.failed_prefix_valid);
  }
  model_.calibration_samples_.DecodeStep(
      step->position, static_cast<double>(step->forced ? step->certain.size() + 1 : 1),
      Seconds(Clock::now() - started));
  if (unit.step.forced) return ApplyCertain(std::move(unit.row), std::move(unit.logits));
  return unit.chosen ? ApplyChosen(*unit.chosen, std::move(unit.scores))
                     : ApplyPlain(std::move(unit.row));
}

Status Llm::RunGenerationWave(std::span<GenerationSession* const> sessions, bool defer_capacity) {
  if (sessions.empty() || sessions.size() > kMaxBranches ||
      sessions.size() > generation_wave_capacity() ||
      (sessions.size() > 1 && !supports_generation_waves())) {
    return Error("the generation cohort exceeds this model's capability");
  }
  std::array<bool, kMaxBranches> selected{};
  for (GenerationSession* session : sessions) {
    if (session == nullptr || &session->model_ != this || session->done() || session->prepared_ ||
        session->finished_) {
      return Error("a generation cohort contains an inactive or foreign session");
    }
    const std::size_t slot = BranchIndex(session->branch_);
    if (selected[slot]) {
      return Error("a generation cohort repeats a native branch");
    }
    selected[slot] = true;
  }
  // R5b3: any entry snapshot owed, before any step is prepared.
  for (GenerationSession* session : sessions) CaptureEntrySnapshot(session->branch_);
  std::vector<PreparedGeneration> prepared;
  prepared.reserve(sessions.size());
  const auto fail_cohort = [&](const std::string& error) {
    for (GenerationSession* session : sessions) {
      if (session->prepared_) {
        [[maybe_unused]] const auto failed = session->FailStep(error);
      } else {
        session->ran_ = Error(error);
        session->refusal_.clear();  // ended, no longer retryable
        session->failed_prefix_valid_ = false;
      }
    }
  };
  for (GenerationSession* session : sessions) {
    auto step = session->PrepareStep(defer_capacity);
    if (!step) {
      // PrepareStep records this session's own terminal error, or with
      // defer_capacity its retryable refusal. A refusal confined to its
      // branch does not discard another prepared step.
      if (!GenerationCohortUsable()) {
        fail_cohort(step.error());
        return std::unexpected(step.error());
      }
      continue;
    }
    prepared.push_back({.session = session,
                        .branch = &session->branch_,
                        .step = *step,
                        .row = {},
                        .kept = {},
                        .logits = {},
                        .drafted = 0,
                        .result = {},
                        .failed_prefix_valid = false,
                        .anchor_processed = false,
                        .chosen = std::nullopt});
  }
  if (prepared.empty()) {
    return {};  // every session retains its own preparation error
  }
  std::ranges::sort(prepared, {},
                    [this](const PreparedGeneration& unit) { return BranchIndex(*unit.branch); });
  const auto started = Clock::now();
  if (auto ran = RunPreparedGenerationWave(prepared); !ran) {
    for (PreparedGeneration& unit : prepared) {
      unit.session->out_.drafted += unit.drafted;
    }
    fail_cohort(ran.error());
    return ran;
  }
  {
    // Each request's decode speed in the wave (calibration.h: the decode
    // floor's): the tokens it committed, on average, over the wave's time.
    const double seconds = Seconds(Clock::now() - started);
    std::size_t tokens = 0;
    std::uint32_t at = std::numeric_limits<std::uint32_t>::max();
    for (const PreparedGeneration& unit : prepared) {
      if (unit.result) {
        if (unit.step.forced) {
          tokens += unit.step.certain.size() + 1;
        } else if (unit.step.speculative) {
          tokens += unit.kept.size();
        } else {
          tokens += 1;
        }
      }
      at = std::min(at, unit.step.position);
    }
    calibration_samples_.DecodeStep(
        at, static_cast<double>(tokens) / static_cast<double>(prepared.size()), seconds);
  }
  for (PreparedGeneration& unit : prepared) {
    if (!unit.result) {
      unit.session->out_.drafted += unit.drafted;
      [[maybe_unused]] const auto failed =
          unit.anchor_processed
              ? unit.session->FailAfterAnchor(unit.result.error())
              : unit.session->FailStep(unit.result.error(), unit.failed_prefix_valid);
    } else {
      // Apply owns any ordinary sampling/callback error on this session.
      // Completed peers still receive their results in branch order.
      if (unit.step.forced) {
        std::ignore = unit.session->ApplyCertain(std::move(unit.row), std::move(unit.logits));
      } else if (unit.step.speculative) {
        std::ignore = unit.session->ApplySpeculative(std::move(unit.kept), std::move(unit.logits),
                                                     unit.drafted, unit.filler_kept,
                                                     std::move(unit.kept_scores));
      } else if (unit.chosen) {
        std::ignore = unit.session->ApplyChosen(*unit.chosen, std::move(unit.scores));
      } else {
        std::ignore = unit.session->ApplyPlain(std::move(unit.row));
      }
    }
    if (!GenerationCohortUsable()) {
      const std::string error = "the native generation cohort became unusable";
      fail_cohort(error);
      return Error(error);
    }
  }
  return {};
}

void Llm::GenerationSession::Cancel() {
  base::Check(!finished_ && !prepared_, "cancelling a generation away from a completed boundary");
  out_.cancelled = true;
  if (model_.runner_) {
    model_.runner_->CancelPipelined();
  }
}

void Llm::GenerationSession::Close() {
  base::Check(branch_.generation_session_ == this, "a generation lost its branch ownership");
  if (model_.runner_) {
    (void)model_.runner_->DrainPipelined(/*discard_if_ran=*/true);
  }
  branch_.generation_session_ = nullptr;
  branch_.sampling_.reset();
  branch_.tool_sampling_ = nullptr;
  branch_.modifiers_ = nullptr;
  branch_.grammar_constraint_ = nullptr;
  std::vector<float>().swap(branch_.constrained_logits_);
  model_.RetireSamplingScratchFor(branch_);
  model_.ReleaseTokens(all_, all_charge_);
  branch_.generation_active_ = false;
  finished_ = true;
}

Status Llm::GenerationSession::Finish() {
  if (finished_) {
    return ran_;
  }
  base::Check(!prepared_, "finishing a generation before its prepared step was applied");
  base::Check(done(), "finishing an active generation without cancellation");
  out_.decode_seconds = Seconds(Clock::now() - start_);
  branch_.sampling_.reset();
  if (!ran_) {
    if (failed_prefix_valid_) {
      if (auto settled = model_.SettleFor(branch_); !settled) {
        ran_ = Error(std::format("{}; settling failed: {}", ran_.error(), settled.error()));
      } else {
        model_.PublishTokens(branch_, all_, all_charge_, position_);
        model_.PublishCrossHistory(branch_);
        branch_.needs_clear_ = false;
        Close();
        return ran_;
      }
    }
    branch_.needs_clear_ = true;
    model_.ReleaseHistory(branch_);
    Close();
    return ran_;
  }
  model_.PublishTokens(branch_, all_, all_charge_, position_);
  model_.PublishCrossHistory(branch_);
  branch_.history_used_ = Clock::now();
  if (out_.tokens.size() > options_.max_tokens) {
    out_.tokens.resize(options_.max_tokens);
  }
  if (out_.logits.size() > out_.tokens.size()) {
    out_.logits.resize(out_.tokens.size());
  }
  if (auto settled = model_.SettleFor(branch_); !settled) {
    branch_.needs_clear_ = true;
    model_.ReleaseHistory(branch_);
    ran_ = settled;
  }
  Close();
  return ran_;
}

Status Llm::Generate(Branch& branch, const std::vector<float>& last, const GenerateOptions& options,
                     Generation& out, bool resume) {
  CheckBranch(branch);
  branch.capacity_refused_ = false;
  auto began = BeginGeneration(branch, last, options, out, resume);
  if (!began) {
    return std::unexpected(began.error());
  }
  auto& session = **began;
  std::size_t reclaimed = 0;
  while (!session.done()) {
    if (auto ran = session.RunScalarStep(true); ran) {
      reclaimed = 0;
      continue;
    }
    if (session.refused()) {
      // The same step again once capacity was freed; otherwise it ends at
      // its completed prefix, as an undeferred refusal does.
      if (reclaimed < kMaxBranches && ReclaimFor(branch)) {
        ++reclaimed;
        continue;
      }
      branch.capacity_refused_ = true;
      session.EndRefused();
    }
    break;
  }
  auto finished = session.Finish();
  // Settling the refused generation can still fail; that failure (the
  // branch then owes a clear) is not capacity's.
  branch.capacity_refused_ = branch.capacity_refused_ && !branch.needs_clear_;
  return finished;
}

}  // namespace llmp::runtime
