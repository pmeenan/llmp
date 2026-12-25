// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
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
#include "engine/step_transaction.h"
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
using llm_detail::HistoryFundingGuard;
using serving_support::Error;
using serving_support::Seconds;
}  // namespace
Status Llm::PreparePrompt(Branch& branch, std::span<const std::int32_t> tokens,
                          std::uint32_t stable_boundary, std::vector<float>& last,
                          std::uint32_t& reused, const PrefillGoOn& go_on, PrefillRun* run,
                          bool fresh, bool resume, std::uint32_t prefix_boundary) {
  CheckIdleGeneration(branch);
  branch.capacity_refused_ = false;
  auto opened =
      BeginPrompt(branch, tokens, stable_boundary, fresh, resume, false, {}, prefix_boundary);
  if (!opened) {
    return std::unexpected(opened.error());
  }
  auto& session = **opened;
  std::size_t reclaimed = 0;
  while (!session.done()) {
    auto advanced = session.Advance(go_on, true);
    if (advanced) {
      reclaimed = 0;
      continue;
    }
    if (session.refused()) {
      // The same unit again once capacity was freed; otherwise it ends at
      // its completed prefix, as an undeferred refusal does.
      if (reclaimed < kMaxBranches && ReclaimFor(branch)) {
        ++reclaimed;
        continue;
      }
      branch.capacity_refused_ = true;
      [[maybe_unused]] const auto failed = session.Fail(std::move(advanced.error()));
    }
    break;
  }
  auto result = session.Finish();
  last = std::move(session.last_);
  reused = session.reused();
  if (run != nullptr) {
    *run = session.run();
  }
  return result;
}

Llm::PromptSession::PromptSession(Llm& model, Branch& branch, std::uint32_t stable_boundary,
                                  bool fresh, bool resume, bool scoring,
                                  std::function<bool(std::int32_t, std::span<const float>)> on_row,
                                  std::uint32_t prefix_boundary)
    : model_(model),
      branch_(branch),
      stable_boundary_(stable_boundary),
      prefix_boundary_(prefix_boundary),
      fresh_(fresh),
      resume_(resume),
      scoring_(scoring),
      on_row_(std::move(on_row)),
      chunk_rows_(scoring_ ? 0U : model_.max_rows_) {}

namespace {
// Whether a hidden prompt's chunk [at, at + rows) publishes rows: every
// chunk without a selection, else one holding a selected row.
bool HiddenHead(std::span<const engine::RowSpan> select, std::uint32_t at, std::uint32_t rows) {
  return select.empty() || std::ranges::any_of(select, [&](const engine::RowSpan& s) {
           return std::uint64_t{s.first} < std::uint64_t{at} + rows &&
                  std::uint64_t{s.first} + s.rows > at;
         });
}
}  // namespace

bool Llm::PromptSession::HeadAt(std::uint32_t at, std::uint32_t rows) const {
  // A side step's head runs on its last chunk alone (its last row's logits
  // and final-norm row); a hidden prompt's where it publishes.
  if (hidden_logits_) return std::size_t{at} + rows == tokens_.size();
  if (hidden_) return HiddenHead(select_, at, rows);
  return scoring_ || std::size_t{at} + rows == tokens_.size();
}

std::uint32_t Llm::PromptSession::MediaSafePrefix(std::uint32_t rows) const {
  for (const engine::RowSpan& s : media_spans_)
    if (s.first < rows && std::uint64_t{s.first} + s.rows > rows) return s.first;
  return rows;
}

std::uint32_t Llm::PromptSession::PlanRows(std::uint32_t at, std::uint32_t end,
                                           std::uint32_t cap) const {
  std::uint32_t rows = PrefillRows(end - at, cap);
  // No chunk splits a bidirectional span: one starting after `at` that the
  // chunk would cut ends the chunk before it; one starting at `at` (or
  // holding it) is taken whole when it fits the chunk bound, raised to the
  // model's media chunk for it (media_rows, D-129), and `end` (PrefillRows'
  // tiling may round below it), else the chunk is left as it is and
  // RunPrefill refuses it.
  for (const engine::RowSpan& s : media_spans_) {
    const std::uint64_t span_end = std::uint64_t{s.first} + s.rows;
    if (span_end <= at || s.first >= std::uint64_t{at} + rows ||
        span_end <= std::uint64_t{at} + rows)
      continue;
    if (s.first > at)
      rows = s.first - at;
    else if (span_end - at <= std::max(cap, model_.media_rows()) && span_end <= end)
      rows = static_cast<std::uint32_t>(span_end - at);
  }
  // RingW: a sub-segmented window ring attends the chunk in sub-segments of
  // its RingSubRows from the chunk's first row, and a span must not cross
  // one's end (its slack holds the widest span, so one starting a chunk
  // fits): the chunk ends before a later span that would.
  for (const engine::RowSpan& s : media_spans_) {
    if (s.first <= at || s.first >= std::uint64_t{at} + rows) continue;
    const std::uint64_t first = s.first - at;
    const std::uint64_t last = first + s.rows - 1;
    if (std::ranges::any_of(model_.ring_sub_rows_,
                            [&](std::uint32_t sub) { return first / sub != last / sub; }))
      rows = std::min(rows, static_cast<std::uint32_t>(first));  // spans in any order
  }
  return rows;
}

void Llm::PromptSession::MediaShape(std::uint32_t at, std::uint32_t rows, bool& embeds,
                                    bool& spans) const {
  const auto holds = [&](const auto& parts) {
    return std::ranges::any_of(parts, [&](const auto& s) {
      return std::uint64_t{s.first} < std::uint64_t{at} + rows &&
             std::uint64_t{s.first} + s.rows > at;
    });
  };
  embeds = holds(injected_);
  spans = holds(media_spans_);
}

Llm::PromptSession::~PromptSession() {
  base::Check(finished_, "an unfinished prompt session was destroyed");
}

std::expected<std::unique_ptr<Llm::PromptSession>, std::string> Llm::BeginPrompt(
    Branch& branch, std::span<const std::int32_t> tokens, std::uint32_t stable_boundary, bool fresh,
    bool resume, bool scoring, std::function<bool(std::int32_t, std::span<const float>)> on_row,
    std::uint32_t prefix_boundary, std::span<const std::int32_t> side, std::uint32_t side_first) {
  CheckBranch(branch);
  // An admission's entry offer (R5b2b) is this prompt's or no one's: taken
  // off the branch before anything can refuse the prompt.
  std::optional<Branch::EntryOffer> offer = std::exchange(branch.entry_offer_, std::nullopt);
  // R5b6: a shared-prefix entry publication request is this prompt's alone.
  std::optional<Branch::PrefixEntry> prefix_entry =
      std::exchange(branch.prefix_entry_, std::nullopt);
  std::optional<Branch::PrefixEntry> scoped_snapshot =
      std::exchange(branch.scoped_snapshot_, std::nullopt);
  // A prompt that is not a resumption replaces whatever entry snapshot
  // (R5b3) an earlier turn left unpublished.
  if (!resume) DropEntrySnapshot(branch);
  if (tokens.empty() || tokens.size() > context_ || stable_boundary >= tokens.size()) {
    return Error("the prompt or its turn boundary is outside the context");
  }
  // A token stage reading the caller's side rows takes them on every
  // prompt, from an empty history (Branch::BeginSidePrompt); no other does.
  const bool side_callers = turnless_;
  if (side_callers != !side.empty()) {
    return Error(side_callers ? "this model's prompt rows need their side row IDs (BeginSidePrompt)"
                              : "this model's prompt rows take no side row IDs");
  }
  // A side step's (BeginSideStep) IDs cover its rows after side_first, the
  // branch's history; any other side prompt runs fresh.
  if (!side.empty() && (side_first >= tokens.size() || (side_first == 0) != fresh || resume ||
                        side.size() % (tokens.size() - side_first) != 0 ||
                        side.size() / (tokens.size() - side_first) > UINT32_MAX)) {
    return Error("a side prompt runs fresh, with a whole number of IDs for each of its rows");
  }
  const std::uint32_t valid_prefix_boundary =
      prefix_boundary < tokens.size()
          ? (stable_boundary != 0 ? std::min(prefix_boundary, stable_boundary) : prefix_boundary)
          : 0U;
  if (max_rows_ == 0 || (scoring && ScoreChunkRowsFor(branch) == 0)) {
    return Error("a prompt needs an admitted positive row capacity");
  }
  if (branch.generation_active_ || branch.prompt_session_ != nullptr) {
    return Error("the conversation already has an active session");
  }
  auto session = std::unique_ptr<PromptSession>(
      new PromptSession(*this, branch, stable_boundary, fresh, resume, scoring, std::move(on_row),
                        valid_prefix_boundary));
  branch.prompt_session_ = session.get();
  session->entry_offer_ = std::move(offer);
  session->prefix_entry_ = std::move(prefix_entry);
  session->scoped_snapshot_ = std::move(scoped_snapshot);
  if (!ReserveTokens(branch, session->tokens_, session->tokens_charge_, tokens.size())) {
    session->Cancel();
    std::ignore = session->Finish();
    return Error("native prompt history exceeds the execution budget");
  }
  session->tokens_.assign(tokens.begin(), tokens.end());
  if (!side.empty()) {
    if (!ReserveTokens(branch, session->side_, session->side_charge_, side.size())) {
      session->Cancel();
      std::ignore = session->Finish();
      return Error("native prompt side rows exceed the execution budget");
    }
    session->side_.assign(side.begin(), side.end());
    session->side_heads_ = static_cast<std::uint32_t>(side.size() / (tokens.size() - side_first));
    session->side_first_ = side_first;
  }
  // A prompt without media rows has no grids: none of its rows, nor any
  // it reuses (media rows' keys are never a token's), is placed by one.
  // BeginMediaPrompt sets its own map after this.
  branch.ReleaseRotary();
  // Admit a doubled chunk before Chunk 0 PLE prefetch and PromptSession chunk
  // planning so the very first 8K prompt runs with the doubled chunk immediately.
  if (!scoring) {
    const std::uint32_t reusable = ReusableFor(branch, tokens, fresh, resume);
    const std::size_t remaining_tokens = tokens.size() > reusable ? tokens.size() - reusable : 0U;
    session->chunk_rows_ = MaybeAdmitDoubledPrefillChunk(remaining_tokens, scoring);
  }
  // Kick off Chunk 0's cold PLE row reads as soon as tokenization finishes so
  // NVMe I/O overlaps with KV slot setup, state admission, and plan lookup.
  if (runner_ && fresh && !resume && side.empty() && !scoring) {
    const std::size_t chunk0_rows =
        std::min<std::size_t>(prefill_.chunk_rows > 0 ? prefill_.chunk_rows : session->chunk_rows_,
                              session->tokens_.size());
    engine::StepTransaction::StartUpcomingPlePrefetch(*runner_, 0, session->tokens_, 0,
                                                      chunk0_rows);
  }
  return session;
}

void Llm::PromptSession::ScoreOnDevice(
    std::function<bool(std::int32_t, const execution::TokenScores&)> on_scores, std::uint32_t top,
    bool final_row) {
  base::Check(!started(), "the prompt output contract changes only before work");
  if (!scoring_ || !on_scores || top > execution::kSampleTopMost || !model_.samples_on_device())
    return;
  on_scores_ = std::move(on_scores);
  device_top_ = std::max(top, 1U);
  final_row_ = final_row;
}

std::span<const std::int32_t> Llm::SideOf(const PromptSession* session, std::uint32_t past,
                                          std::uint32_t rows) {
  if (session == nullptr || session->side_.empty()) return {};
  const std::size_t heads = session->side_heads_;
  // Rows before side_first_ are a side step's kept history (never a chunk's:
  // its reuse keeps them whole); none are returned for them.
  if (past < session->side_first_) return {};
  return std::span(session->side_)
      .subspan(std::size_t{past - session->side_first_} * heads, std::size_t{rows} * heads);
}

void Llm::PromptSession::SetGenerationOutput(const GenerateOptions& options) {
  base::Check(!started(), "the prompt output contract changes only before work");
  device_first_ = !resume_ && !scoring_ && !hidden_ && model_.device_greedy_ &&
                  !model_.PaddedHead() && options.max_tokens != 0 && !options.keep_logits &&
                  !options.on_logits && !options.tool_sampling && !options.grammar_constraint &&
                  !options.modifiers && (!options.sampling || !(options.sampling->temperature > 0));
  continuation_output_ = model_.DecodeOutputFor(options);
}

std::expected<std::unique_ptr<Llm::GenerationSession>, std::string>
Llm::PromptSession::BeginGeneration(const GenerateOptions& options, Generation& out) {
  if (!done() || run_.stopped || !ran_)
    return Error("generation needs a successfully completed prompt");
  if (hidden_) return Error("a hidden prompt generates nothing");
  // Capture only under this session's live branch ownership. Finish discards
  // the publication, so it can never outlive a later prompt or state mutation.
  const auto chosen = chosen_;
  if (chosen && (finished_ || branch_.prompt_session_ != this))
    return Error("the prompt token lost its branch ownership");
  if (auto finished = Finish(); !finished) return Error(finished.error());
  return model_.BeginGeneration(branch_, last_, options, out, false, chosen);
}

bool Llm::PromptSession::done() const { return complete_ || finished_; }

bool Llm::PromptSession::started() const { return phase_ != Phase::kReuse; }

std::expected<Llm::PromptSession::Unit, std::string> Llm::PromptSession::NextUnit() const {
  if (done() || advancing_) {
    return Error("the prompt has no next unit");
  }
  Unit unit{.phase = phase_};
  if (phase_ == Phase::kChunk) {
    const auto at = static_cast<std::uint32_t>(branch_.history_.size());
    auto end = static_cast<std::uint32_t>(tokens_.size());
    if (prefix_split_ && prefix_boundary_ > at) {
      end = prefix_boundary_;
    } else if (stable_split_ && stable_boundary_ > at) {
      end = stable_boundary_;
    }
    base::Check(at < end, "a prompt chunk has no rows");
    unit.rows = PlanRows(at, end, chunk_rows());
    // A device-scored prompt's last row, whose logits the continuation
    // chooses from, is a host-scored chunk of its own (ScoreOnDevice).
    if (scoring_ && device_top_ != 0 && final_row_ && std::size_t{at} + 1 < tokens_.size() &&
        std::size_t{at} + unit.rows == tokens_.size())
      unit.rows = static_cast<std::uint32_t>(tokens_.size() - 1 - at);
    if (unit.rows == 0) return Error("the model has no admitted scoring row capacity");
    unit.want_head = HeadAt(at, unit.rows);
  }
  return unit;
}

std::uint32_t Llm::PromptSession::remaining_rows() const {
  if (done()) {
    return 0;
  }
  std::size_t at = branch_.history_.size();
  if (phase_ == Phase::kReuse) {
    // Not reused yet: what the reuse would keep (none of a stale history
    // that merely shares a few tokens with the prompt).
    at = model_.ReusableFor(branch_, tokens_, fresh_, resume_);
    // ReusePrompt's media rule: none past a span's start it would end in.
    if (MediaSafePrefix(static_cast<std::uint32_t>(at)) != at) at = 0;
  }
  return at >= tokens_.size() ? 0 : static_cast<std::uint32_t>(tokens_.size() - at);
}

void Llm::PromptSession::NextPhase() {
  const auto at = branch_.history_.size();
  if (prefix_checkpoint_pending_ && (prefix_boundary_ == 0 || prefix_boundary_ < at)) {
    prefix_checkpoint_pending_ = false;
    prefix_entry_pending_ = false;
  }
  if (checkpoint_pending_ && (stable_boundary_ == 0 || stable_boundary_ < at)) {
    checkpoint_pending_ = false;
  }
  if (scoped_snapshot_pending_ && (stable_boundary_ == 0 || stable_boundary_ < at)) {
    scoped_snapshot_pending_ = false;
  }
  const bool under_pressure = !model_.spill_writes_.pressure || model_.spill_writes_.pressure();
  prefix_split_ = prefix_entry_pending_ || (prefix_checkpoint_pending_ && under_pressure);
  stable_split_ = scoped_snapshot_pending_ || (checkpoint_pending_ && under_pressure);
  if (scoring_ && !branch_.score_rows_.bytes.empty()) {
    phase_ = Phase::kScores;
  } else if ((prefix_split_ && at == prefix_boundary_) ||
             (stable_split_ && at == stable_boundary_)) {
    phase_ = Phase::kCheckpoint;
  } else if (at < tokens_.size()) {
    phase_ = Phase::kChunk;
  } else {
    complete_ = true;
    const std::uint32_t expected_chunk_rows = chunk_rows();
    run_.expected_chunks = PredictPrefillLaunches(
        reused_, static_cast<std::uint32_t>(tokens_.size()), expected_chunk_rows);
    run_.hit_launches_verified =
        !scoring_ && !run_.stopped &&
        VerifyPrefillHitLaunches(static_cast<std::uint32_t>(tokens_.size()), reused_,
                                 expected_chunk_rows, run_.chunks)
            .matched;
  }
}

Status Llm::PromptSession::Fail(std::string error) {
  branch_.needs_clear_ = branch_.needs_clear_ || !model_.StateUsableFor(branch_);
  if (branch_.needs_clear_) {
    model_.ReleaseHistory(branch_);
  }
  last_.clear();
  chosen_.reset();
  complete_ = true;
  ran_ = std::unexpected(std::move(error));
  return ran_;
}

bool Llm::PromptSession::CanJoin(const PromptSession& peer) const {
  if (&model_ != &peer.model_ || this == &peer || scoring_ || peer.scoring_ ||
      hidden_ != peer.hidden_ || hidden_logits_ != peer.hidden_logits_)
    return false;
  const auto a = NextUnit();
  const auto b = peer.NextUnit();
  using Labels = std::span<const std::int32_t>;
  return a && b && a->phase == Phase::kChunk && b->phase == Phase::kChunk &&
         std::ranges::equal(a->want_head ? Labels{labels_} : Labels{},
                            b->want_head ? Labels{peer.labels_} : Labels{}) &&
         model_.CompatiblePrefill(static_cast<std::uint32_t>(branch_.history_.size()), a->rows,
                                  static_cast<std::uint32_t>(peer.branch_.history_.size()), b->rows,
                                  a->want_head, b->want_head);
}

std::optional<std::size_t> Llm::PromptSession::SelectForWave(
    bool decode, std::optional<std::size_t> chosen, std::span<PromptSession* const> sessions) {
  if (decode || !chosen || *chosen >= sessions.size() || sessions[*chosen] == nullptr)
    return std::nullopt;
  const auto& anchor = *sessions[*chosen];
  const auto unit = anchor.NextUnit();
  if (!unit || unit->phase != Phase::kChunk || anchor.scoring_ ||
      anchor.model_.prefill_wave_capacity() <= 1)
    return chosen;
  for (std::size_t i = 0; i < sessions.size(); ++i) {
    const auto* peer = sessions[i];
    if (peer == nullptr || peer == &anchor || &peer->model_ != &anchor.model_ || peer->scoring_ ||
        peer->hidden_ != anchor.hidden_ || peer->hidden_logits_ != anchor.hidden_logits_)
      continue;
    const auto next = peer->NextUnit();
    if (!next || (next->phase != Phase::kReuse && next->phase != Phase::kCheckpoint)) continue;
    const auto remaining = peer->remaining_rows();
    if (remaining == 0) continue;
    const auto at = static_cast<std::uint32_t>(peer->tokens_.size()) - remaining;
    // Reuse is a hint until its ordinary unit actually settles. A cache
    // miss may change this geometry; CanJoin checks the resulting chunks.
    const auto end = [&] {
      if (next->phase == Phase::kReuse && peer->prefix_split_ && peer->prefix_boundary_ > at) {
        return peer->prefix_boundary_;
      }
      if (next->phase == Phase::kReuse && peer->stable_split_ && peer->stable_boundary_ > at) {
        return peer->stable_boundary_;
      }
      return static_cast<std::uint32_t>(peer->tokens_.size());
    }();
    const auto rows = peer->PlanRows(at, end, peer->chunk_rows());
    const bool want_head = at + rows == peer->tokens_.size();
    if (anchor.model_.CompatiblePrefill(static_cast<std::uint32_t>(anchor.branch_.history_.size()),
                                        unit->rows, at, rows, unit->want_head, want_head))
      return i;
  }
  return chosen;
}

PrefillHint Llm::PromptSession::NextPrefillHint(std::uint32_t current_end) const {
  PrefillHint hint;
  auto boundary = static_cast<std::uint32_t>(tokens_.size());
  if (prefix_split_ && prefix_boundary_ >= current_end) {
    boundary = prefix_boundary_;
  } else if (stable_split_ && stable_boundary_ >= current_end) {
    boundary = stable_boundary_;
  }
  if (scoring_) return hint;  // Paid scoring batches admit their next capacity on demand.
  if (current_end < boundary) {
    hint.rows = scoring_ ? 1U : PlanRows(current_end, boundary, chunk_rows());
    hint.want_head = HeadAt(current_end, hint.rows);
    MediaShape(current_end, hint.rows, hint.embeds, hint.spans);
    if (const auto after = current_end + hint.rows; after < boundary) {
      hint.after_rows = scoring_ ? 1U : PlanRows(after, boundary, chunk_rows());
      hint.after_want_head = HeadAt(after, hint.after_rows);
      MediaShape(after, hint.after_rows, hint.after_embeds, hint.after_spans);
    }
  }
  return hint;
}

Status Llm::PromptSession::PrepareChunk(std::uint32_t rows, bool defer_capacity) {
  const auto end = branch_.history_.size() + rows;
  if (!model_.ReserveTokens(branch_, branch_.history_, branch_.history_charge_, end)) {
    refused_ = defer_capacity;
    if (defer_capacity) return Error("native retained history exceeds the execution budget");
    return Fail("native retained history exceeds the execution budget");
  }
  return {};
}

Status Llm::PromptSession::CompleteChunk(std::uint32_t rows, double wall_seconds,
                                         double accounted_seconds, Status result,
                                         bool defer_capacity, ScoreRows scored) {
  const auto at = static_cast<std::uint32_t>(branch_.history_.size());
  const auto end = at + rows;
  if (!result) {
    std::string error =
        scoring_
            ? std::format("{}'s scoring: the row at {}: {}", model_.name_, at, result.error())
            : std::format("{}'s prefill: the chunk at {}: {}", model_.name_, at, result.error());
    if (defer_capacity && model_.StateRefusedFor(branch_) && model_.StateUsableFor(branch_)) {
      refused_ = true;
      return std::unexpected(std::move(error));
    }
    return Fail(std::move(error));
  }
  branch_.history_.insert(branch_.history_.end(), tokens_.begin() + at, tokens_.begin() + end);
  model_.MarkStoreEntryDirty(branch_);
  branch_.history_used_ = Clock::now();
  run_.end = end;
  ++run_.chunks;
  model_.counts_.prompt_rows += rows;  // /metrics' prompt tokens, as each chunk completes
  run_.longest = std::max(run_.longest, wall_seconds);
  if (!scoring_) model_.calibration_samples_.PrefillChunk(at, rows, accounted_seconds);
  from_zero_ = from_zero_ || at == 0;
  chunk_seconds_ += accounted_seconds;
  if (!scoring_) {
    if (from_zero_ && end == tokens_.size()) {
      model_.calibration_samples_.Prefill(end, chunk_seconds_);
      model_.ObservePrefillTelemetry(end, chunk_seconds_, /*full_prompt=*/true);
    } else if (!from_zero_) {
      model_.ObservePrefillTelemetry(rows, accounted_seconds, /*full_prompt=*/false);
    }
  }
  if (scoring_) {
    if (!scored.bytes.empty()) {
      if (!scored.valid() || scored.first != at || scored.rows != rows) {
        branch_.needs_clear_ = true;
        return Fail("the retired scoring batch has inconsistent owned rows");
      }
      scored.published = branch_.score_rows_.published;
      branch_.score_rows_ = std::move(scored);
      return PublishScores();
    }
    if (rows != 1) {
      branch_.needs_clear_ = true;
      return Fail("a multirow scoring step returned no owned distributions");
    }
    if (end < tokens_.size()) {
      run_.published = branch_.score_rows_.published = end;
      if (on_row_ && !on_row_(tokens_[end], last_)) Stop();
    }
  }
  return {};
}

Status Llm::PromptSession::PublishScores() {
  auto& scored = branch_.score_rows_;
  if (!scored.valid() || std::uint64_t{scored.first} + scored.rows > branch_.history_.size())
    return Fail("pending score publication has no retired history");
  if (scored.records && (!on_scores_ || scored.width != execution::kSampleRecordWords))
    return Fail("device score records have no device scorer");
  while (scored.next < scored.rows) {
    const auto row_index = scored.next++;
    const auto position = scored.first + row_index + 1;
    if (position >= tokens_.size()) continue;  // final head, no following prompt token
    run_.published = scored.published = position;
    if (scored.records) {
      // The device sampler's record of the supplied token (T6a-3).
      std::array<std::int32_t, execution::kSampleRecordWords> words{};
      const auto row = scored.row(row_index);
      std::memcpy(words.data(), row.data(), sizeof(words));
      const execution::SampleRecord record = execution::UnpackSampleRecord(words);
      if (record.status != 0 || record.token != tokens_[position] || record.rank == 0)
        return Fail(std::format(
            "{}'s device scoring of the row at {} was refused (status {}, "
            "token {} for {})",
            model_.name_, position - 1, record.status, record.token, tokens_[position]));
      if (!on_scores_(tokens_[position], execution::ScoresOf(record))) {
        Stop();
        return {};
      }
      continue;
    }
    if (on_row_ && !on_row_(tokens_[position], scored.row(row_index))) {
      Stop();
      return {};
    }
  }
  if (scored.records) {
    last_.clear();  // a device-scored final row is no continuation's (final_row_ false)
  } else if (std::uint64_t{scored.first} + scored.rows == tokens_.size()) {
    const auto final = scored.row(scored.rows - 1);
    last_.assign(final.begin(), final.end());
  }
  scored.ClearRows();
  return {};
}

Status Llm::RunPromptWave(std::span<PromptSession* const> sessions,
                          std::span<const PrefillGoOn> go_on, bool defer_capacity) {
  if (sessions.empty() || sessions.size() > kMaxBranches ||
      sessions.size() > prefill_wave_capacity() || go_on.size() != sessions.size())
    return Error("the prompt cohort exceeds this model's capability");
  std::array<bool, kMaxBranches> seen{};
  std::array<PromptSession::Unit, kMaxBranches> units{};
  for (std::size_t i = 0; i < sessions.size(); ++i) {
    const auto* session = sessions[i];
    if (!session || &session->model_ != this || session->done() || session->advancing_ ||
        session->scoring_)
      return Error("a prompt cohort contains an inactive, scoring or foreign session");
    const auto next = session->NextUnit();
    if (!next || next->phase != PromptSession::Phase::kChunk ||
        (i != 0 && !sessions.front()->CanJoin(*session)))
      return Error("a prompt cohort needs compatible plain chunks");
    const auto id = BranchIndex(session->branch_);
    if (id >= seen.size() || seen[id]) return Error("a prompt cohort repeats a native branch");
    seen[id] = true;
    units[i] = *next;
  }
  // Keep every session borrowed through dispatch and all peer publication.
  // The HTTP driver may Finish/Cancel/BeginGeneration only after this returns.
  struct CompletedWave {
    std::span<PromptSession* const> sessions;
    explicit CompletedWave(std::span<PromptSession* const> s) : sessions(s) {}
    CompletedWave(const CompletedWave&) = delete;
    CompletedWave& operator=(const CompletedWave&) = delete;
    CompletedWave(CompletedWave&&) = delete;
    CompletedWave& operator=(CompletedWave&&) = delete;
    ~CompletedWave() {
      for (auto* session : sessions) session->advancing_ = false;
    }
  } completed{sessions};
  for (auto* session : sessions) {
    session->refused_ = false;
    session->unit_result_ = {};
    session->advancing_ = true;
  }
  std::array<PreparedPrefill, kMaxBranches> storage{};
  std::size_t count = 0;
  const auto fail_cohort = [&](const std::string& error) {
    for (auto* session : sessions) {
      session->unit_result_ = Error(error);
      session->branch_.needs_clear_ = true;
      std::ignore = session->Fail(error);
    }
  };
  const auto started = Clock::now();
  for (std::size_t i = 0; i < sessions.size(); ++i) {
    auto& session = *sessions[i];
    const auto& next = units[i];
    CheckIdleGeneration(session.branch_, &session);
    if (go_on[i] && !go_on[i](next.rows)) {
      session.Stop();
      continue;
    }
    if (auto funded = session.PrepareChunk(next.rows, defer_capacity); !funded) {
      session.unit_result_ = std::move(funded);
      continue;
    }
    const auto at = static_cast<std::uint32_t>(session.branch_.history_.size());
    if (auto state = PreparePrefillStateFor(session.branch_, at, next.rows); !state) {
      session.unit_result_ =
          session.CompleteChunk(next.rows, 0, 0, std::move(state), defer_capacity);
      if (!GenerationCohortUsable()) {
        const std::string error = "the native prompt cohort became unusable during preparation";
        fail_cohort(error);
        return Error(error);
      }
      continue;
    }
    storage[count++] = {.session = &session,
                        .branch = &session.branch_,
                        .all = std::span(session.tokens_).first(at + next.rows),
                        .past = at,
                        .rows = next.rows,
                        .want_head = next.want_head,
                        .next = session.NextPrefillHint(at + next.rows),
                        .logits = &session.last_,
                        .result = {}};
  }
  auto prepared = std::span(storage).first(count);
  if (prepared.empty()) return {};
  std::ranges::sort(prepared, {}, [this](const auto& unit) { return BranchIndex(*unit.branch); });
  if (auto ran = RunPreparedPrefillWave(prepared); !ran) {
    fail_cohort(ran.error());
    return ran;
  }
  if (!GenerationCohortUsable()) {
    const std::string error = "the native prompt cohort became unusable after dispatch";
    fail_cohort(error);
    return Error(error);
  }
  const double seconds = Seconds(Clock::now() - started);
  std::uint32_t total_rows = 0;
  for (const auto& unit : prepared) total_rows += unit.rows;
  for (auto& unit : prepared) {
    // Wall latency belongs to every participant; calibration apportions the
    // shared cost by actual rows rather than charging the same work twice.
    const double attributed = seconds * unit.rows / total_rows;
    unit.session->unit_result_ = unit.session->CompleteChunk(
        unit.rows, seconds, attributed, std::move(unit.result), defer_capacity);
    if (unit.session->unit_result_) unit.session->NextPhase();
  }
  return {};
}

Status Llm::PromptSession::Advance(const PrefillGoOn& go_on, bool defer_capacity) {
  refused_ = false;
  auto next = NextUnit();
  if (!next) {
    return Fail(next.error());
  }
  model_.CheckIdleGeneration(branch_, this);
  advancing_ = true;
  struct CompletedUnit {
    explicit CompletedUnit(bool& value) noexcept : advancing(value) {}
    CompletedUnit(const CompletedUnit&) = delete;
    CompletedUnit& operator=(const CompletedUnit&) = delete;
    CompletedUnit(CompletedUnit&&) = delete;
    CompletedUnit& operator=(CompletedUnit&&) = delete;
    bool& advancing;
    ~CompletedUnit() { advancing = false; }
  } completed{advancing_};
  if (go_on && !go_on(next->rows)) {
    Stop();
    return {};
  }
  if (next->phase == Phase::kReuse) {
    Status reused;
    // Literal and selected-label scoring both retire completed work with
    // a clear. Preserve that healthy boundary instead of clearing twice.
    const bool empty_scorer = (scoring_ || !labels_.empty()) && fresh_ &&
                              branch_.history_.empty() && !branch_.needs_clear_ &&
                              !model_.SpilledFor(branch_) && model_.StateUsableFor(branch_) &&
                              model_.CursorFor(branch_) == 0;
    branch_.last_reuse_ = "nothing";
    if (!empty_scorer)
      reused =
          model_.ReusePrompt(branch_, tokens_, reused_, fresh_, resume_, go_on, run_.stopped, this);
    if (!reused) {
      if (defer_capacity && model_.StateRefusedFor(branch_) && model_.StateUsableFor(branch_)) {
        // State restore (spilled state, turn checkpoint, or shared-prefix
        // checkpoint) refused for capacity before completing: retry this unit
        // once reclaim or peer completion makes room.
        refused_ = true;
        return std::unexpected(reused.error());
      }
      return Fail(reused.error());
    }
    // A side step continues its live history whole (restored if spilled) or
    // not at all: its kept rows' side IDs are not here to rebuild them.
    if (hidden_logits_ && side_first_ != 0 &&
        (reused_ != side_first_ || run_.stopped || branch_.last_reuse_ != "live history"))
      return Fail(run_.stopped ? "a side step was cancelled before its rows"
                               : std::format("{}: a side step's history of {} rows was not kept "
                                             "(kept {}): its state is lost",
                                             model_.name(), side_first_, reused_));
    run_.end = reused_;
    // Which reuse the prompt took, by position only (never its content).
    model_.Say(std::format("{}: branch {} keeps {} of {} prompt tokens ({})", model_.name(),
                           branch_.slot_, reused_, tokens_.size(), branch_.last_reuse_));
    if (scoring_) run_.published = branch_.score_rows_.published;
    if (run_.stopped) {
      Stop();
      return {};
    }
    const bool want_prefix_entry = !scoring_ && prefix_entry_.has_value() &&
                                   prefix_entry_->request_id != 0 && prefix_boundary_ != 0 &&
                                   prefix_boundary_ >= prefix_entry_->min_tokens &&
                                   prefix_boundary_ >= branch_.history_.size();
    prefix_entry_pending_ = want_prefix_entry;
    // Keep pressure-driven checkpoint intent alive so pressure rising mid-prefill
    // can still split and capture at the boundary; NextPhase() enables the split
    // only while pressure holds (or a block-backed prefix entry is wanted).
    prefix_checkpoint_pending_ =
        want_prefix_entry ||
        (!scoring_ && model_.turn_checkpoints_ && model_.prefix_checkpoints_ &&
         prefix_boundary_ != 0 && prefix_boundary_ >= branch_.history_.size() &&
         !model_.HasSharedPrefixCheckpoint(std::span(tokens_).first(prefix_boundary_)));
    checkpoint_pending_ = model_.turn_checkpoint_capture_ && stable_boundary_ != 0 &&
                          stable_boundary_ >= branch_.history_.size();
    scoped_snapshot_pending_ =
        !scoring_ && scoped_snapshot_.has_value() && scoped_snapshot_->request_id != 0 &&
        stable_boundary_ > prefix_boundary_ && stable_boundary_ >= scoped_snapshot_->min_tokens &&
        stable_boundary_ >= branch_.history_.size();
  } else if (next->phase == Phase::kCheckpoint) {
    if (prefix_split_ && prefix_checkpoint_pending_ &&
        branch_.history_.size() == prefix_boundary_) {
      bool handled = false;
      if (prefix_entry_pending_) {
        handled = model_.CapturePrefixEntry(branch_, prefix_entry_->request_id, prefix_boundary_);
        prefix_entry_pending_ = false;
        prefix_checkpoint_attempted_ = prefix_boundary_;
        prefix_entry_published_ = handled;
      }
      if (!handled && model_.turn_checkpoints_ && model_.prefix_checkpoints_ &&
          (!model_.spill_writes_.pressure || model_.spill_writes_.pressure()) &&
          !model_.HasSharedPrefixCheckpoint(std::span(tokens_).first(prefix_boundary_))) {
        auto captured = model_.CaptureSharedPrefixCheckpoint(branch_, go_on, run_.stopped, this);
        prefix_checkpoint_pending_ = false;
        if (!captured) {
          return Fail(captured.error());
        }
        if (run_.stopped) {
          Stop();
          return {};
        }
      }
      prefix_checkpoint_pending_ = false;
    }
    if (stable_split_ && (scoped_snapshot_pending_ || checkpoint_pending_) &&
        branch_.history_.size() == stable_boundary_) {
      if (scoped_snapshot_pending_) {
        std::ignore =
            model_.CaptureScopedSnapshot(branch_, scoped_snapshot_->request_id, stable_boundary_);
        scoped_snapshot_pending_ = false;
      }
      if (checkpoint_pending_ && model_.turn_checkpoint_capture_ && model_.turn_checkpoints_ &&
          (!model_.spill_writes_.pressure || model_.spill_writes_.pressure())) {
        auto captured = model_.CaptureTurnCheckpoint(branch_, go_on, run_.stopped, this);
        checkpoint_pending_ = false;
        if (!captured) {
          return Fail(captured.error());
        }
        if (run_.stopped) {
          Stop();
          return {};
        }
      }
      checkpoint_pending_ = false;
    }
  } else if (next->phase == Phase::kScores) {
    if (auto published = PublishScores(); !published) return published;
  } else {
    const auto at = static_cast<std::uint32_t>(branch_.history_.size());
    auto rows = next->rows;
    for (;;) {
      auto prepared = PrepareChunk(rows, scoring_ || defer_capacity);
      if (prepared) break;
      if (scoring_ && rows > 1) {
        rows = std::max(1U, rows / 2);
        continue;
      }
      if (scoring_ && !defer_capacity) return Fail(prepared.error());
      return prepared;
    }
    refused_ = false;
    const auto end = at + rows;
    const auto hint = NextPrefillHint(end);
    const auto started = Clock::now();
    // Scalar sessions carry the same authoritative continuation facts as a
    // shared prompt wave, including scoring/speculative sessions that cannot
    // join the public RunPromptWave entry point.
    PreparedPrefill unit{.session = this,
                         .branch = &branch_,
                         .all = std::span(tokens_).first(end),
                         .past = at,
                         .rows = rows,
                         .want_head = HeadAt(at, rows),
                         .next = hint,
                         .logits = &last_,
                         .result = {}};
    auto dispatched = model_.RunPreparedPrefillWave(std::span(&unit, 1));
    auto chunk = !dispatched && unit.result ? std::move(dispatched) : std::move(unit.result);
    const double seconds = Seconds(Clock::now() - started);
    if (auto completed_chunk = CompleteChunk(unit.rows, seconds, seconds, std::move(chunk),
                                             defer_capacity, std::move(unit.scored));
        !completed_chunk)
      return completed_chunk;
  }
  NextPhase();
  return {};
}

void Llm::PromptSession::Cancel() {
  base::Check(!advancing_, "cancelling a prompt before its unit completed");
  Stop();
}

void Llm::PromptSession::Stop() {
  if (finished_) {
    return;
  }
  run_.stopped = true;
  last_.clear();
  chosen_.reset();
  complete_ = true;
}

Status Llm::PromptSession::Finish() {
  base::Check(!advancing_, "finishing a prompt before its unit completed");
  if (!done()) {
    return Error("a prompt still has unprocessed units");
  }
  if (!finished_) {
    base::Check(branch_.prompt_session_ == this, "a prompt lost its branch ownership");
    if (scoring_ && ran_ && run_.chunks != 0) {
      if (auto settled = model_.SettleFor(branch_); !settled) {
        branch_.needs_clear_ = true;
        model_.ReleaseHistory(branch_);
        last_.clear();
        ran_ = std::move(settled);
      }
    }
    chosen_.reset();
    model_.ReleaseTokens(tokens_, tokens_charge_);
    model_.ReleaseTokens(step_tokens_, step_tokens_charge_);
    model_.ReleaseTokens(side_, side_charge_);
    branch_.prompt_session_ = nullptr;
    finished_ = true;
  }
  return ran_;
}

Status Llm::Prefill(Branch& branch, std::span<const std::int32_t> tokens, std::vector<float>& last,
                    const PrefillGoOn& go_on, PrefillRun* run) {
  CheckIdleGeneration(branch);
  const HistoryFundingGuard funding(branch.funding_history_);
  branch.capacity_refused_ = false;
  if (branch.needs_clear_) {
    if (auto r = Clear(branch); !r) {
      return r;
    }
  }
  if (tokens.empty()) {
    return Error("nothing to prefill");
  }
  const std::size_t total = branch.history_.size() + tokens.size();
  if (total > context_) {
    return Error("the prompt exceeds the context");
  }
  MemoryCharge all_charge;
  std::vector<std::int32_t> all;
  if (!ReserveTokens(branch, all, all_charge, total)) {
    branch.capacity_refused_ = true;
    return Error("native prefill history exceeds the execution budget");
  }
  all.insert(all.end(), branch.history_.begin(), branch.history_.end());
  all.insert(all.end(), tokens.begin(), tokens.end());
  if (all.size() > context_) {
    return Error(
        std::format("{} tokens do not fit {}'s context of {}", all.size(), name_, context_));
  }
  last.clear();
  const std::uint32_t active_chunk = MaybeAdmitDoubledPrefillChunk(tokens.size());
  auto completed = static_cast<std::uint32_t>(branch.history_.size());
  const bool from_zero = branch.history_.empty();
  double chunk_seconds = 0;
  auto ran = RunPrefillChunks(
      static_cast<std::uint32_t>(branch.history_.size()), static_cast<std::uint32_t>(all.size()),
      active_chunk,
      [&](std::uint32_t at, std::uint32_t n) {
        const auto remaining = static_cast<std::uint32_t>(all.size()) - at - n;
        const auto next_rows = PrefillRows(remaining, active_chunk);
        const auto after_rows = PrefillRows(remaining - next_rows, active_chunk);
        const PrefillHint hint{next_rows, next_rows == remaining, after_rows,
                               after_rows == remaining - next_rows};
        auto started = Clock::now();
        auto chunk = RunPrefillChunkFor(branch, std::span(all).first(at + n), at,
                                        at + n == all.size(), last, hint);
        // A capacity refusal ran nothing: the same chunk again once freed.
        for (std::size_t reclaimed = 0;
             !chunk && CapacityRefused(branch) && reclaimed < kMaxBranches && ReclaimFor(branch);
             ++reclaimed) {
          started = Clock::now();
          chunk = RunPrefillChunkFor(branch, std::span(all).first(at + n), at, at + n == all.size(),
                                     last, hint);
        }
        if (chunk) {
          completed = at + n;
          counts_.prompt_rows += n;  // /metrics' prompt tokens, as each chunk completes
          // Its speed, and a whole prefill's cost a token (calibration.h).
          const double seconds = Seconds(Clock::now() - started);
          calibration_samples_.PrefillChunk(at, n, seconds);
          chunk_seconds += seconds;
          if (from_zero && completed == all.size()) {
            calibration_samples_.Prefill(completed, chunk_seconds);
            ObservePrefillTelemetry(completed, chunk_seconds, /*full_prompt=*/true);
          } else if (!from_zero) {
            ObservePrefillTelemetry(n, seconds, /*full_prompt=*/false);
          }
        } else {
          branch.capacity_refused_ = CapacityRefused(branch);
        }
        return chunk;
      },
      go_on);
  if (!ran) {
    branch.needs_clear_ = !StateUsableFor(branch);
    if (branch.needs_clear_) {
      ReleaseHistory(branch);
    } else {
      PublishTokens(branch, all, all_charge, completed);
    }
    ReleaseTokens(all, all_charge);
    last.clear();
    return Error(std::format("{}'s prefill: {}", name_, ran.error()));
  }
  if (run != nullptr) {
    *run = *ran;
  }
  // The state holds exactly the chunks that ran: stopped between chunks,
  // the history is their prefix (which the next prefill continues from,
  // through the same chunk boundaries), and there are no logits to
  // generate from.
  PublishTokens(branch, all, all_charge, ran->end);
  branch.history_used_ = Clock::now();
  if (ran->stopped) {
    last.clear();
  }
  return {};
}

Status Llm::ScorePrompt(Branch& branch, std::span<const std::int32_t> tokens,
                        std::vector<float>& last,
                        const std::function<bool(std::int32_t, std::span<const float>)>& on_row,
                        const PrefillGoOn& go_on, PrefillRun* run) {
  CheckIdleGeneration(branch);
  const HistoryFundingGuard funding(branch.funding_history_);
  branch.capacity_refused_ = false;
  if (!branch.history_.empty())
    return Error("literal scoring needs an empty history and a nonempty prompt within context");
  auto opened = branch.BeginScoringPrompt(tokens, on_row);
  if (!opened) return Error(opened.error());
  auto& session = **opened;
  std::size_t reclaimed = 0;
  while (!session.done()) {
    const PrefillGoOn score_go_on =
        go_on ? PrefillGoOn([&](std::uint32_t rows) { return rows == 0 || go_on(rows); })
              : PrefillGoOn{};
    auto advanced = session.Advance(score_go_on, true);
    if (advanced) {
      reclaimed = 0;
      continue;
    }
    if (session.refused()) {
      if (reclaimed < kMaxBranches && ReclaimFor(branch)) {
        ++reclaimed;
        continue;
      }
      branch.capacity_refused_ = true;
      std::ignore = session.Fail(std::move(advanced.error()));
    }
    break;
  }
  auto finished = session.Finish();
  last = std::move(session.last_);
  if (run) *run = session.run();
  return finished;
}

}  // namespace llmp::runtime
