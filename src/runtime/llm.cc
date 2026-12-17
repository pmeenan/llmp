// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The concrete LLM's host conversation ownership: branches, prompt and
// generation sessions, turn checkpoints, spills and kept conversations.
// Native work and state are implemented by the same Llm in llm_execution.cc,
// through the shared runner and slot lifecycle, in every build profile.

#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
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
#include <type_traits>
#include <utility>
#include <vector>

#include "artifact/artifact.h"
#include "base/check.h"
#include "base/trace.h"
#include "base/xxh3.h"
#include "chat/chat.h"
#include "engine/checkpoint_file.h"
#include "engine/live_state.h"
#include "execution/draft_schedule.h"
#include "execution/sampling.h"
#include "memory/reclaim.h"
#include "platform/files.h"
#include "platform/host_probe.h"
#include "platform/kept_files.h"
#include "runtime/intake_limits.h"
#include "runtime/kept_record.h"
#include "runtime/llm_internal.h"
#include "runtime/media_key.h"
#include "runtime/model_settings.h"
#include "runtime/prefill.h"
#include "runtime/prefix_key.h"
#include "runtime/serving.h"
#include "runtime/serving_support.h"
#include "runtime/state_keeper.h"
#include "runtime/turn_reuse.h"
#include "tokenizer/tokenizer.h"

namespace llmp::runtime {
namespace {

using serving_support::Error;
using serving_support::KeptId;
using serving_support::KeptRanges;
using serving_support::kExtent;
using serving_support::LiveRanges;
using serving_support::Seconds;
using serving_support::SteadyAt;
using serving_support::UnixMs;

namespace ja = llmp::artifact;

// strftime_now's clock for an interpreted chat template: local time, as
// Python's datetime.now() gives it.
std::optional<chat::jinja::CivilTime> LocalTime() {
  const std::time_t now = std::time(nullptr);
  std::tm tm{};
  if (localtime_r(&now, &tm) == nullptr) {
    return std::nullopt;
  }
  return chat::jinja::CivilTime{.year = tm.tm_year + 1900,
                                .month = tm.tm_mon + 1,
                                .day = tm.tm_mday,
                                .hour = tm.tm_hour,
                                .minute = tm.tm_min,
                                .second = tm.tm_sec,
                                .weekday = tm.tm_wday,
                                .yearday = tm.tm_yday};
}

using llm_detail::HistoryFundingGuard;

}  // namespace

// ---------------------------------------------------------------- an LLM

void Llm::SetTokenMemory(RequestMemory& memory) {
  base::Check(token_history_bytes() == 0, "changing a model's token pool with live history");
  for (std::size_t slot = 0; slot < branches(); ++slot) {
    const auto b = branch(slot);
    base::Check(b && !(*b)->generation_active_ && (*b)->prompt_session_ == nullptr &&
                    !(*b)->funding_history_,
                "changing a model's token pool with an active session");
  }
  token_memory_ = &memory;
}

std::uint64_t Llm::token_history_bytes() const {
  std::uint64_t bytes = 0;
  for (std::uint32_t slot = 0; slot < branch_count_; ++slot) {
    const Branch& b = slot == 0 ? default_branch_ : *extra_branches_[slot - 1];
    bytes += b.history_charge_.bytes() + b.saved_history_charge_.bytes() +
             b.history_index_charge_.bytes();
  }
  for (const auto& c : shared_prefix_checkpoints_) {
    bytes += c.tokens_charge.bytes();
  }
  return bytes;
}

std::uint64_t Llm::IdleHistoryBytes(const Branch& branch) const {
  CheckBranch(branch);
  // Its history index goes with it (ReleaseIdleState's ReleaseHistory).
  return branch.history_charge_.bytes() + branch.history_index_charge_.bytes();
}

bool Llm::HistoryReclaimable(const Branch& branch) const {
  return BranchIdle(branch) && !branch.HeldByContinuation() && !branch.funding_history_ &&
         !branch.saved_valid_;
}

bool Llm::ReserveTokens(Branch& branch, std::vector<std::int32_t>& tokens, MemoryCharge& charge,
                        std::size_t capacity) {
  if (capacity <= tokens.capacity()) {
    return true;
  }
  const bool was_funding = std::exchange(branch.funding_history_, true);
  // Preserve amortized growth under pressure too: exact one-token growth
  // would repeatedly copy the whole conversation near the budget limit.
  const std::size_t grown =
      std::max(capacity, std::min(std::size_t{context_} + 1, tokens.capacity() * 2));
  const bool funded = ReserveTokenStorage(tokens, charge, *token_memory_, grown);
  token_memory_->Settle(0, std::chrono::milliseconds{0});
  branch.funding_history_ = was_funding;
  return funded;
}

void Llm::ReleaseTokens(std::vector<std::int32_t>& tokens, MemoryCharge& charge) {
  ReleaseTokenStorage(tokens, charge);
  token_memory_->Settle(0, std::chrono::milliseconds{0});
}

bool Llm::FundHistoryIndex(Branch& branch, std::size_t tokens, bool granted) {
  if (!has_history_ || !speculate_) return false;
  const std::uint64_t need = execution::HistoryIndex::BytesFor(tokens);
  MemoryCharge& charge = branch.history_index_charge_;
  if (need <= charge.bytes()) return true;
  return charge.Add(*token_memory_, need - charge.bytes(), granted);
}

void Llm::DropHistoryIndex(Branch& branch, bool settle) {
  branch.history_index_.Reset();
  if (history_probe_) {
    // The diagnostic probe's state is the conversation's too.
    auto& probe = history_probes_[Slot(branch)];
    probe.index.Reset();
    probe.pending.clear();
    probe.length = 0;
  }
  if (branch.history_index_charge_.bytes() == 0) return;
  branch.history_index_charge_.Reset();
  if (settle) token_memory_->Settle(0, std::chrono::milliseconds{0});
}

void Llm::ReleaseHistory(Branch& branch) {
  SourceChanged(branch, SourceChange::kLost);
  PublishCrossHistory(branch);
  branch.cross_published_len_ = 0;
  branch.conv_id_ = NextCrossHistoryConvId();
  DropHistoryIndex(branch, /*settle=*/false);  // ReleaseTokens settles
  ReleaseTokens(branch.history_, branch.history_charge_);
}

void Llm::PublishTokens(Branch& branch, std::vector<std::int32_t>& tokens, MemoryCharge& charge,
                        std::size_t size) {
  base::Check(size <= tokens.size(), "publishing beyond the funded history");
  if (size == 0) {
    ReleaseTokens(tokens, charge);
    ReleaseHistory(branch);
    return;
  }
  tokens.resize(size);
  if (size < branch.cross_published_len_) {
    PublishCrossHistory(branch);
    branch.cross_published_len_ = 0;
  }
  branch.history_.swap(tokens);
  std::swap(branch.history_charge_, charge);
  ReleaseTokens(tokens, charge);
}

execution::CrossHistoryPool& Llm::SharedCrossHistoryPool() {
  static auto* pool = new execution::CrossHistoryPool(
      execution::CrossHistoryPool::ConfigForHostBytes(
          platform::TotalMemoryBytes().value_or(0), platform::AvailableMemoryBytes().value_or(0)));
  return *pool;
}

std::string Llm::PrincipalScopeForApiKey(std::string_view api_key) {
  return api::PrincipalScopeForApiKey(api_key);
}

std::uint64_t Llm::NextCrossHistoryConvId() noexcept {
  static std::atomic<std::uint64_t> next_id{1};
  std::uint64_t id = next_id.fetch_add(1, std::memory_order_relaxed);
  if (id == 0) id = next_id.fetch_add(1, std::memory_order_relaxed);
  return id;
}

execution::CrossHistoryPool& Llm::cross_history_pool() const noexcept {
  return cross_history_pool_ != nullptr ? *cross_history_pool_ : SharedCrossHistoryPool();
}

void Llm::AddExcludedHistoryTokens(std::span<const std::int32_t> tokens) {
  for (const std::int32_t tok : tokens) {
    if (tok < 0) continue;
    if (std::ranges::find(excluded_history_tokens_, tok) == excluded_history_tokens_.end()) {
      excluded_history_tokens_.push_back(tok);
    }
  }
  std::ranges::sort(excluded_history_tokens_);
}

void Llm::InitCrossHistoryMetadata() {
  excluded_history_tokens_.clear();
  if (tokenizer_ != nullptr) {
    base::Xxh3 hasher;
    const auto vocab_size = static_cast<std::uint64_t>(tokenizer_->size());
    const auto pre_tok = static_cast<std::uint8_t>(tokenizer_->pre_tokenizer());
    const auto norm = static_cast<std::uint8_t>(tokenizer_->normalization());
    const std::int32_t bos = tokenizer_->bos().value_or(-1);
    const std::int32_t eos = tokenizer_->eos().value_or(-1);
    hasher.Update(std::as_bytes(std::span(&vocab_size, 1)));
    hasher.Update(std::as_bytes(std::span(&pre_tok, 1)));
    hasher.Update(std::as_bytes(std::span(&norm, 1)));
    hasher.Update(std::as_bytes(std::span(&bos, 1)));
    hasher.Update(std::as_bytes(std::span(&eos, 1)));
    for (std::size_t id = 0; id < tokenizer_->size(); ++id) {
      const auto tid = static_cast<tokenizer::TokenId>(id);
      const auto kind = static_cast<std::uint8_t>(tokenizer_->Kind(tid));
      const std::string_view text = tokenizer_->Text(tid);
      const auto len = static_cast<std::uint32_t>(text.size());
      hasher.Update(std::as_bytes(std::span(&kind, 1)));
      hasher.Update(std::as_bytes(std::span(&len, 1)));
      if (!text.empty()) hasher.Update(text);
    }
    tokenizer_fingerprint_ = base::ToHex(hasher.Finish());

    // Media-token guard: collect known multimodal placeholder and wrap token
    // IDs so `<image_pad>` and other media placeholders are never matched
    // across or proposed by HistoryIndex or CrossHistoryPool.
    static constexpr std::array<std::string_view, 28> kMediaTokenNames = {
        "<|image_pad|>",     "<|video_pad|>",      "<|audio_pad|>",    "<|vision_pad|>",
        "<|vision_start|>",  "<|vision_end|>",     "<|video_start|>",  "<|video_end|>",
        "<|image|>",         "<|video|>",          "<|audio|>",        "<image>",
        "<video>",           "<audio>",            "<image_soft_token>", "<video_soft_token>",
        "<audio_soft_token>", "<start_of_image>",  "<end_of_image>",   "<start_of_audio>",
        "<end_of_audio>",    "<boi>",              "<eoi>",            "<boa>",
        "<eoa>",             "<|audio_bos|>",      "<|audio_eos|>",    "<|img_pad|>",
    };
    for (const std::string_view spelling : kMediaTokenNames) {
      if (const auto id = tokenizer_->Find(spelling); id && *id >= 0) {
        excluded_history_tokens_.push_back(*id);
      }
    }
    std::ranges::sort(excluded_history_tokens_);
    const auto dup = std::ranges::unique(excluded_history_tokens_);
    excluded_history_tokens_.erase(dup.begin(), dup.end());
  } else if (tokenizer_fingerprint_.empty()) {
    tokenizer_fingerprint_ = std::format("vocab:{}", logit_width_);
  }
}

execution::CrossHistoryKey Llm::CrossHistoryKeyFor(const Branch& branch) const {
  return {.principal_scope = branch.principal_scope_,
          .tokenizer_fingerprint = tokenizer_fingerprint_};
}

void Llm::PublishCrossHistory(Branch& branch, std::span<const std::int32_t> committed) {
  if (!has_history_ || tokenizer_fingerprint_.empty()) return;
  if (committed.size() <= branch.cross_published_len_) return;
  const auto delta = committed.subspan(branch.cross_published_len_);
  cross_history_pool().AppendSegment(CrossHistoryKeyFor(branch), branch.conv_id_, delta,
                                     excluded_history_tokens_);
  branch.cross_published_len_ = committed.size();
}

void Llm::PublishCrossHistory(Branch& branch) { PublishCrossHistory(branch, branch.history_); }

void Llm::Branch::set_principal_scope(std::string scope) {
  if (principal_scope_ == scope) return;
  model_.PublishCrossHistory(*this);
  principal_scope_ = std::move(scope);
  // Mark any retained tokens from the previous principal as already published
  // so a subsequent ReleaseHistory/ReusePrompt/destructor never publishes them
  // under the new principal's scope.
  cross_published_len_ = history_.size();
  conv_id_ = Llm::NextCrossHistoryConvId();
}

void Llm::Branch::InvalidateStateSnapshot() {
  snapshot_issuer_ = std::make_shared<const std::byte>();
  saved_valid_ = false;
  saved_score_rows_ = {};
  model_.ReleaseTokens(saved_history_, saved_history_charge_);
  saved_ranges_.clear();
}

Llm::Branch::~Branch() {
  model_.PublishCrossHistory(*this);
  snapshot_issuer_.reset();  // invalidate capabilities before releasing branch metadata
  base::Check(!generation_active_, "a branch with an active generation was destroyed");
  base::Check(prompt_session_ == nullptr, "a branch with an active prompt was destroyed");
}

Status Llm::Branch::Clear() { return model_.Clear(*this); }

Status Llm::Branch::ReleaseIdleState() { return model_.ReleaseIdleState(*this); }

bool Llm::Branch::spilled() const { return model_.SpilledFor(*this); }

void Llm::Branch::Forget() { model_.Forget(*this); }

Status Llm::Branch::Prefill(std::span<const std::int32_t> tokens, std::vector<float>& last,
                            const PrefillGoOn& go_on, PrefillRun* run) {
  return model_.Prefill(*this, tokens, last, go_on, run);
}

Status Llm::Branch::ScorePrompt(
    std::span<const std::int32_t> tokens, std::vector<float>& last,
    const std::function<bool(std::int32_t, std::span<const float>)>& on_row,
    const PrefillGoOn& go_on, PrefillRun* run) {
  return model_.ScorePrompt(*this, tokens, last, on_row, go_on, run);
}

Status Llm::Branch::PreparePrompt(std::span<const std::int32_t> tokens,
                                  std::uint32_t stable_boundary, std::vector<float>& last,
                                  std::uint32_t& reused, const PrefillGoOn& go_on, PrefillRun* run,
                                  bool fresh, bool resume, std::uint32_t prefix_boundary) {
  return model_.PreparePrompt(*this, tokens, stable_boundary, last, reused, go_on, run, fresh,
                              resume, prefix_boundary);
}

std::expected<std::unique_ptr<Llm::PromptSession>, std::string> Llm::Branch::BeginPrompt(
    std::span<const std::int32_t> tokens, std::uint32_t stable_boundary, bool fresh, bool resume,
    std::uint32_t prefix_boundary) & {
  return model_.BeginPrompt(*this, tokens, stable_boundary, fresh, resume, false, {},
                            prefix_boundary);
}

std::expected<std::unique_ptr<Llm::PromptSession>, std::string> Llm::Branch::BeginScoringPrompt(
    std::span<const std::int32_t> tokens,
    std::function<bool(std::int32_t, std::span<const float>)> on_row, bool resume) & {
  return model_.BeginPrompt(*this, tokens, 0, !resume, resume, true, std::move(on_row));
}

std::expected<std::unique_ptr<Llm::PromptSession>, std::string> Llm::Branch::BeginSidePrompt(
    std::span<const std::int32_t> tokens, std::span<const std::int32_t> side,
    std::function<bool(std::int32_t, std::span<const float>)> on_row) & {
  if (side.empty()) return Error("a side prompt needs its side row IDs");
  if (model_.drafted_) return Error("a side prompt runs on a target without drafters");
  const bool scoring = static_cast<bool>(on_row);
  return model_.BeginPrompt(*this, tokens, 0, /*fresh=*/true, false, scoring, std::move(on_row), 0,
                            side);
}

std::expected<std::unique_ptr<Llm::PromptSession>, std::string> Llm::Branch::BeginSideStep(
    std::span<const std::int32_t> tokens, std::span<const std::int32_t> side,
    engine::HiddenPort port, bool start, std::span<const PromptMedia> media) & {
  if (tokens.empty() || side.empty()) return Error("a side step needs its rows and their side IDs");
  if (!media.empty() && !start)
    return Error("a side step takes injected media rows on its prompt step only");
  // A continuation needs the history its earlier steps built: an emptied
  // one (cleared, forgotten, released) is refused, never restarted from
  // these rows alone.
  if (!start && history_.empty())
    return Error(
        "a side step's history is gone (its state was lost): the generation cannot "
        "continue");
  if (model_.drafted_) return Error("a side step runs on a target without drafters");
  if (port.bytes == 0) return Error("a side step needs its device port");
  // The side-step shapes were measured at setup (ComponentSetupShapes'
  // side_steps), which sized the output staging for a row's logits and
  // final norm.
  const std::uint64_t row = model_.runner_ ? model_.runner_->hidden_row_bytes() : 0;
  if (row == 0 || !model_.side_steps_)
    return Error("this model was not set up for side steps (no side-step shape was measured)");
  if (port.bytes < row)
    return Error(
        std::format("a side step's port holds {} bytes, its row needs {}", port.bytes, row));
  if ((start ? 0 : history_.size()) + tokens.size() > model_.context_)
    return Error("a side step passes the context");
  if (!media.empty()) {
    const std::uint64_t embed_row = model_.runner_->embeds_row_bytes();
    if (embed_row == 0 || embed_row % sizeof(float) != 0)
      return Error("this talker was not set up for injected rows (no such shape was measured)");
    const auto width = static_cast<std::size_t>(embed_row / sizeof(float));
    std::uint64_t end = 0;
    for (const PromptMedia& m : media) {
      if (m.rows == 0 || m.first < end || std::uint64_t{m.first} + m.rows > tokens.size())
        return Error("a side step's injected rows are not sorted, disjoint spans of its prompt");
      if (m.bidirectional) return Error("a side step takes causal injected rows only");
      if (m.device != 0 ? !m.values.empty() || m.device_bytes != std::uint64_t{m.rows} * embed_row
                        : m.values.size() != std::size_t{m.rows} * width)
        return Error(std::format("{} injected rows need {} values of width {}, given {}", m.rows,
                                 std::size_t{m.rows} * width, width, m.values.size()));
      end = std::uint64_t{m.first} + m.rows;
    }
  }
  // Its prompt: the branch's history, then its rows (only those carry IDs).
  const auto kept = start ? 0U : static_cast<std::uint32_t>(history_.size());
  std::vector<std::int32_t> all;
  all.reserve(kept + tokens.size());
  if (!start) all.assign(history_.begin(), history_.end());
  all.insert(all.end(), tokens.begin(), tokens.end());
  auto opened =
      model_.BeginPrompt(*this, all, 0, /*fresh=*/kept == 0, false, false, {}, 0, side, kept);
  if (!opened) return opened;
  auto& session = **opened;
  if (!media.empty()) {
    if (!model_.ReserveTokens(*this, session.step_tokens_, session.step_tokens_charge_,
                              all.size())) {
      session.Cancel();
      std::ignore = session.Finish();
      return Error("native prompt tokens exceed the execution budget");
    }
    session.step_tokens_.assign(all.begin(), all.end());
    constexpr std::uint64_t kAllocationMetadata = 64;
    auto media_paid = model_.node_ref_.PrepayHost(
        (std::uint64_t{media.size()} * sizeof(engine::InjectedRows)) + kAllocationMetadata);
    if (!media_paid) {
      session.Cancel();
      std::ignore = session.Finish();
      return Error(std::string(kMediaMetadataRefusal));
    }
    session.media_payment_ = std::move(*media_paid);
    session.injected_.reserve(media.size());
    for (const PromptMedia& m : media) {
      session.injected_.push_back({.first = m.first,
                                   .rows = m.rows,
                                   .values = m.values,
                                   .device = m.device,
                                   .device_bytes = m.device_bytes});
    }
  }
  session.hidden_ = true;
  session.hidden_logits_ = true;
  session.port_ = port;
  session.port_.bytes = row;
  return opened;
}

std::expected<std::unique_ptr<Llm::PromptSession>, std::string> Llm::Branch::BeginHiddenPrompt(
    std::span<const std::int32_t> tokens, std::span<const engine::RowSpan> select,
    engine::HiddenPort port, std::span<const PromptMedia> media,
    std::span<const std::int32_t> side) & {
  if (model_.drafted_) return Error("a hidden prompt runs on a target without drafters");
  if (!side.empty() && !media.empty())
    return Error("a hidden prompt takes media rows or side row IDs, not both");
  if (port.bytes == 0) return Error("a hidden prompt needs its device port");
  // Its chunk shapes were measured at setup (ComponentSetupShapes'
  // hidden_prompts), which sized the output staging for every row's
  // final norm; else it would step unmeasured shapes.
  const std::uint64_t row = model_.runner_ ? model_.runner_->hidden_row_bytes() : 0;
  if (row == 0)
    return Error("this model was not set up for hidden prompts (no hidden shape was measured)");
  const engine::PromptWork work{
      .tokens = tokens, .all_outputs = true, .hidden = true, .select = select};
  if (!engine::ValidSelection(work))
    return Error("a hidden prompt's selection is not sorted, disjoint spans of its rows");
  // The port holds every row it publishes, checked before any work.
  std::uint64_t need = 0;
  if (__builtin_mul_overflow(engine::PublishedRows(work), row, &need) || need > port.bytes)
    return Error(std::format("a hidden prompt's port holds {} bytes, its {} rows need {}",
                             port.bytes, engine::PublishedRows(work), need));
  // Media rows: the media prompt's own checks, rows and rotary map, from an
  // empty history (fresh), then this session publishes its hidden rows.
  auto opened = media.empty() ? model_.BeginPrompt(*this, tokens, 0, /*fresh=*/true, false, false,
                                                   {}, 0, side)
                              : BeginMediaPrompt(tokens, media, 0, /*fresh=*/true);
  if (!opened) return opened;
  auto& session = **opened;
  session.hidden_ = true;
  session.select_.assign(select.begin(), select.end());
  session.port_ = port;
  return opened;
}

std::int32_t Llm::MediaKey(const base::Sha256Digest& digest, std::uint32_t rows,
                           std::uint32_t row) {
  return MediaKeys().Key(digest, rows, row);
}

void Llm::MediaKeysOf(const base::Sha256Digest& digest, std::span<std::int32_t> out) {
  MediaKeys().Fill(digest, out);
}

std::expected<std::unique_ptr<Llm::PromptSession>, std::string> Llm::Branch::BeginMediaPrompt(
    std::span<const std::int32_t> tokens, std::span<const PromptMedia> media,
    std::uint32_t stable_boundary, bool fresh, std::uint32_t prefix_boundary) & {
  if (media.empty()) return Error("a media prompt names no media rows");
  // A drafter's steps read the prompt's tokens (and a placeholder is not
  // what the media holds): refused rather than speculating on them.
  if (model_.drafted_) return Error("a media prompt runs on a target without drafters");
  // Its chunk shapes were measured at setup (ComponentSetupShapes'
  // injected_prompts), which sized the staging of their rows.
  const std::uint64_t row = model_.runner_ ? model_.runner_->embeds_row_bytes() : 0;
  if (row == 0 || row % sizeof(float) != 0)
    return Error("this model was not set up for injected rows (no such shape was measured)");
  const auto width = static_cast<std::size_t>(row / sizeof(float));
  const std::size_t ds_count = model_.runner_->layer_embeds_count();
  std::uint64_t end = 0;
  for (const PromptMedia& m : media) {
    if (m.rows == 0 || m.first < end || std::uint64_t{m.first} + m.rows > tokens.size())
      return Error("a media prompt's rows are not sorted, disjoint spans of its tokens");
    const std::size_t plain_values = std::size_t{m.rows} * width;
    const std::size_t ds_values = plain_values * (1 + ds_count);
    const bool host_ok =
        m.values.size() == plain_values || (ds_count > 0 && m.values.size() == ds_values);
    if (m.device != 0 ? !m.values.empty() || m.device_bytes != std::uint64_t{m.rows} * row
                      : !host_ok)
      return Error(
          std::format("{} media rows need {} values of width {}, given {} ({} device bytes)",
                      m.rows, plain_values, width, m.values.size(), m.device_bytes));
    end = std::uint64_t{m.first} + m.rows;
    // The chunk holding a span is raised to it, up to the measured media
    // chunk (media_rows; D-129): only a wider span is refused.
    if (const auto widest = std::max(model_.max_rows_, model_.media_rows());
        m.bidirectional && m.rows > widest)
      return Error(std::format("bidirectional media rows ({}) wider than a prefill chunk ({})",
                               m.rows, widest));
    for (const std::uint32_t boundary : {stable_boundary, prefix_boundary}) {
      if (m.bidirectional && boundary > m.first && boundary < m.first + m.rows)
        return Error("a turn boundary inside bidirectional media rows");
    }
  }
  // A target rotating by multi-section positions (M-RoPE) places each
  // media span by its grid: the prompt's rotary map, from its first row
  // (so it covers whatever prefix is reused), paid as host metadata and
  // the branch's once the session opens. Every other target ignores grids.
  const bool multi = model_.runner_->rotary_sections() > 1;
  std::vector<engine::RotaryGrid> rotary;
  engine::HostPayment rotary_paid;
  if (multi) {
    // 2-D spatial media spans (images/video) carry a grid (grid_w x grid_h == rows).
    // Explicit 1-D sequential media spans (audio/embeddings: sequential == true,
    // grid_w == 0 && grid_h == 0) advance all M-RoPE axes sequentially like text
    // tokens, so they add no 2-D rotary grid; a spatial span omitting its grid is
    // still refused.
    std::size_t grid_count = 0;
    for (const PromptMedia& m : media) {
      if (m.sequential && m.grid_w == 0 && m.grid_h == 0) continue;
      if (m.grid_w == 0 || m.grid_h == 0)
        return Error("this model places media rows by their grid, and a media span states none");
      if (std::uint64_t{m.grid_w} * m.grid_h != m.rows)
        return Error(std::format("a media span's grid {} x {} is not its {} rows", m.grid_w,
                                 m.grid_h, m.rows));
      ++grid_count;
    }
    if (grid_count > 0) {
      constexpr std::uint64_t kAllocationMetadata = 64;
      auto paid = model_.node_ref_.PrepayHost(
          (std::uint64_t{grid_count} * sizeof(engine::RotaryGrid)) + kAllocationMetadata);
      if (!paid) return Error(std::string(kMediaMetadataRefusal));
      rotary_paid = std::move(*paid);
      rotary.reserve(grid_count);
      for (const PromptMedia& m : media) {
        if (m.sequential && m.grid_w == 0 && m.grid_h == 0) continue;
        rotary.push_back({.first = m.first, .h = m.grid_h, .w = m.grid_w});
      }
      if (!engine::ValidRotary(rotary)) return Error("a media prompt's grids are not a rotary map");
    }
  }
  auto opened =
      model_.BeginPrompt(*this, tokens, stable_boundary, fresh, false, false, {}, prefix_boundary);
  if (!opened) return opened;
  auto& session = **opened;
  rotary_ = std::move(rotary);
  rotary_payment_ = std::move(rotary_paid);
  if (!model_.ReserveTokens(*this, session.step_tokens_, session.step_tokens_charge_,
                            tokens.size())) {
    session.Cancel();
    std::ignore = session.Finish();
    return Error("native prompt tokens exceed the execution budget");
  }
  session.step_tokens_.assign(tokens.begin(), tokens.end());
  // The session's injected rows and spans are host metadata: paid before
  // they exist, sized exactly (reserved below) so the payment covers them.
  constexpr std::uint64_t kAllocationMetadata = 64;
  auto media_paid = model_.node_ref_.PrepayHost(
      (std::uint64_t{media.size()} * (sizeof(engine::InjectedRows) + sizeof(engine::RowSpan))) +
      (2 * kAllocationMetadata));
  if (!media_paid) {
    session.Cancel();
    std::ignore = session.Finish();
    return Error(std::string(kMediaMetadataRefusal));
  }
  session.media_payment_ = std::move(*media_paid);
  session.injected_.reserve(media.size());
  session.media_spans_.reserve(media.size());
  for (const PromptMedia& m : media) {
    MediaKeysOf(m.digest, std::span(session.tokens_).subspan(m.first, m.rows));
    const std::size_t plain_values = std::size_t{m.rows} * width;
    engine::InjectedRows inj{.first = m.first,
                             .rows = m.rows,
                             .values = m.device != 0 ? m.values : m.values.subspan(0, plain_values),
                             .device = m.device,
                             .device_bytes = m.device_bytes,
                             .owner = m.owner};
    if (m.device == 0 && ds_count > 0 && m.values.size() > plain_values) {
      inj.layer_count = static_cast<std::uint8_t>(ds_count);
      for (std::size_t k = 0; k < ds_count; ++k) {
        inj.layer_values[k] = m.values.subspan((1 + k) * plain_values, plain_values);
      }
    }
    session.injected_.push_back(inj);
    if (m.bidirectional) session.media_spans_.push_back({.first = m.first, .rows = m.rows});
  }
  return opened;
}

std::expected<std::unique_ptr<Llm::GenerationSession>, std::string> Llm::Branch::BeginGeneration(
    const std::vector<float>& last, const GenerateOptions& options, Generation& out) & {
  return model_.BeginGeneration(*this, last, options, out);
}

std::expected<std::unique_ptr<Llm::GenerationSession>, std::string> Llm::Branch::ResumeGeneration(
    const std::vector<float>& last, const GenerateOptions& options, Generation& out) & {
  return model_.BeginGeneration(*this, last, options, out, true);
}

Status Llm::Branch::Generate(const std::vector<float>& last, const GenerateOptions& options,
                             Generation& out) {
  return model_.Generate(*this, last, options, out);
}

std::uint64_t Llm::Branch::state_snapshot_bytes() const {
  model_.CheckBranch(*this);
  return model_.UsedStateBytesFor(*this);
}

Status Llm::Branch::SaveState(void* host) { return model_.SaveState(*this, host); }

Status Llm::Branch::RestoreState(void* host) { return model_.RestoreState(*this, host); }

Status Llm::Clear() { return default_branch_.Clear(); }

void Llm::Forget() { default_branch_.Forget(); }

Status Llm::Prefill(std::span<const std::int32_t> tokens, std::vector<float>& last,
                    const PrefillGoOn& go_on, PrefillRun* run) {
  return default_branch_.Prefill(tokens, last, go_on, run);
}

Status Llm::ScorePrompt(std::span<const std::int32_t> tokens, std::vector<float>& last,
                        const std::function<bool(std::int32_t, std::span<const float>)>& on_row,
                        const PrefillGoOn& go_on, PrefillRun* run) {
  return default_branch_.ScorePrompt(tokens, last, on_row, go_on, run);
}

Status Llm::PreparePrompt(std::span<const std::int32_t> tokens, std::uint32_t stable_boundary,
                          std::vector<float>& last, std::uint32_t& reused, const PrefillGoOn& go_on,
                          PrefillRun* run, bool fresh, bool resume, std::uint32_t prefix_boundary) {
  return default_branch_.PreparePrompt(tokens, stable_boundary, last, reused, go_on, run, fresh,
                                       resume, prefix_boundary);
}

std::uint64_t Llm::turn_checkpoint_bytes() const {
  std::uint64_t bytes = default_branch_.turn_checkpoint_bytes();
  const auto sp = shared_prefix_checkpoint_bytes();
  if (sp > std::numeric_limits<std::uint64_t>::max() - bytes)
    return std::numeric_limits<std::uint64_t>::max();
  return bytes + sp;
}

std::expected<std::unique_ptr<Llm::GenerationSession>, std::string> Llm::BeginGeneration(
    const std::vector<float>& last, const GenerateOptions& options, Generation& out) & {
  return default_branch_.BeginGeneration(last, options, out);
}

Status Llm::Generate(const std::vector<float>& last, const GenerateOptions& options,
                     Generation& out, bool resume) {
  return Generate(default_branch_, last, options, out, resume);
}

std::uint64_t Llm::state_snapshot_bytes() const { return default_branch_.state_snapshot_bytes(); }

Status Llm::SaveState(void* host) { return default_branch_.SaveState(host); }

Status Llm::RestoreState(void* host) { return default_branch_.RestoreState(host); }

std::expected<EncodedText, std::string> Llm::EncodeText(std::string_view text,
                                                        RequestMemory* memory,
                                                        std::uint64_t* needed) const {
  MemoryCharge work_charge;
  EncodedText encoded;
  auto& ids = encoded.tokens;
  const auto output = tokenizer_->OutputTokensBound(text.size(), true);
  const tokenizer::EncodeOptions options{.special = tokenizer::SpecialTokens::kUserDefinedOnly,
                                         .add_bos_eos = true,
                                         .max_bytes = text.size(),
                                         .max_tokens = static_cast<std::size_t>(output)};
  std::uint64_t capacity = 0;
  std::uint64_t output_bytes = 0;
  std::uint64_t need = 0;
  const auto working = tokenizer_->WorkingBytes(text);
  if (__builtin_add_overflow(output, std::uint64_t{1}, &capacity) || capacity > ids.max_size() ||
      __builtin_mul_overflow(capacity, std::uint64_t{sizeof(tokenizer::TokenId)}, &output_bytes) ||
      __builtin_add_overflow(working, output_bytes, &need)) {
    if (needed != nullptr) *needed = std::numeric_limits<std::uint64_t>::max();
    return Error("encoding output capacity overflows its representation");
  }
  if (memory != nullptr) {
    if (!work_charge.Add(*memory, working) || !encoded.charge.Add(*memory, output_bytes)) {
      if (needed != nullptr) {
        *needed = need;
      }
      return Error(std::format("encoding the text needs {} bytes of request memory", need));
    }
  }
  // Exact paid capacity includes the endpoint's extra BOS, so neither source
  // insertion nor the final prepend can trigger geometric vector growth.
  if (auto reserved = tokenizer_->ReserveOutput(text, options, ids, 1); !reserved)
    return Error(reserved.error().ToString());
  if (auto r = tokenizer_->Encode(text, options, ids); !r) {
    return Error(r.error().ToString());
  }
  if (tokenizer_->bos() && (ids.empty() || ids.front() != *tokenizer_->bos())) {
    ids.insert(ids.begin(), *tokenizer_->bos());  // BOS first, as the references fed it
  }
  return encoded;
}

RenderCharge Llm::RenderChargeFor(std::uint64_t message_bytes, std::size_t messages) const {
  constexpr std::uint64_t kMiB = std::uint64_t{1} << 20U;
  // Four times the text, and a message's framing (role headers, turn
  // markers) for each message, however short.
  const std::uint64_t framing = std::uint64_t{messages} * kRenderBytesPerMessage;
  const std::uint64_t scaled = message_bytes > (std::numeric_limits<std::uint64_t>::max() / 8) ||
                                       framing > (std::numeric_limits<std::uint64_t>::max() / 8)
                                   ? std::numeric_limits<std::uint64_t>::max() / 4
                                   : (4 * message_bytes) + framing;
  RenderCharge c;
  c.output = std::min<std::uint64_t>(render_bytes_, scaled + kMinRenderBytes);
  c.bytes = c.output;
  if (template_ && template_->interprets()) {
    c.live = std::min<std::uint64_t>(template_->max_live_bytes(), scaled + (16 * kMiB));
    c.bytes += c.output + c.live + (2 * message_bytes);
  }
  return c;
}

std::expected<std::vector<std::int32_t>, std::string> Llm::RenderChat(
    const chat::Conversation& conversation, std::uint32_t* stable_boundary,
    const ChatRenderOptions& options, ChatRenderFailure* failure) const {
  if (stable_boundary != nullptr) {
    *stable_boundary = 0;
  }
  if (options.prefix_boundary != nullptr) {
    *options.prefix_boundary = 0;
  }
  if (failure != nullptr) {
    *failure = ChatRenderFailure::kOther;
  }
  if (!template_) {
    return Error(std::format("{} has no chat template (D-067)", name_));
  }
  if (auto checked = CheckConversation(conversation); !checked) return Error(checked.error());
  auto rendered = template_->Render(conversation, LocalTime(), options.cancelled);
  if (!rendered) {
    if (failure != nullptr && rendered.error().cancelled) {
      *failure = ChatRenderFailure::kCancelled;
    } else if (failure != nullptr && rendered.error().bound &&
               conversation.max_render_bytes >= render_bytes_) {
      // Longer than any prompt that fits the context could render.
      *failure = ChatRenderFailure::kTooLong;
    }
    return Error(rendered.error().ToString());
  }
  if (options.reasoning != nullptr || options.may_reason != nullptr) {
    bool reasoning = false;
    bool may_reason = false;
    const auto* format = template_->tool_calls();
    if (format != nullptr && !format->reasoning_begin.empty()) {
      for (const auto& boundary : rendered->boundaries) {
        if (boundary.kind != chat::BoundaryKind::kGenerationPrompt) continue;
        const auto suffix = std::string_view(rendered->text).substr(boundary.offset);
        const auto begin = suffix.rfind(format->reasoning_begin);
        const auto end = suffix.rfind(format->reasoning_end);
        reasoning =
            begin != std::string_view::npos && (end == std::string_view::npos || begin > end);
        // Gemma 4's thinking turn renders no channel: the model opens it.
        may_reason = begin == std::string_view::npos && end == std::string_view::npos &&
                     !format->reasoning_end.empty();
      }
    }
    if (options.reasoning != nullptr) *options.reasoning = reasoning;
    if (options.may_reason != nullptr) *options.may_reason = may_reason;
  }
  // The whole-fragment working set and bounded output are charged together.
  MemoryCharge charge;
  if (options.memory != nullptr) {
    const auto output = std::min<std::uint64_t>(
        tokenizer_->OutputTokensBound(rendered->text.size()), options.max_tokens);
    std::uint64_t need = 0;
    std::uint64_t output_bytes = 0;
    std::uint64_t span_bytes = 0;
    if (__builtin_mul_overflow(output, std::uint64_t{2 * sizeof(tokenizer::TokenId)},
                               &output_bytes) ||
        __builtin_mul_overflow(static_cast<std::uint64_t>(rendered->specials.size()),
                               std::uint64_t{2 * sizeof(std::size_t)}, &span_bytes) ||
        __builtin_add_overflow(tokenizer_->WorkingBytes(rendered->text), output_bytes, &need) ||
        __builtin_add_overflow(need, span_bytes, &need))
      need = std::numeric_limits<std::uint64_t>::max();
    if (!charge.Add(*options.memory, need)) {
      if (failure != nullptr) {
        *failure = ChatRenderFailure::kMemory;
      }
      if (options.memory_needed != nullptr) {
        *options.memory_needed = need;
      }
      return Error(std::format("tokenizing the rendering needs {} bytes of request memory", need));
    }
  }
  // The rendering's own bytes (already within its bound) and the caller's
  // token bound, not the tokenizer's library defaults: a prompt is bounded
  // by the model's context (D-102).
  std::vector<tokenizer::TokenId> ids;
  std::vector<std::size_t> span_tokens;
  const bool want_spans = stable_boundary != nullptr || options.prefix_boundary != nullptr ||
                          options.media != nullptr || !rendered->media.empty();
  if (auto r = tokenizer_->EncodeMarked(rendered->text, rendered->specials,
                                        {.special = tokenizer::SpecialTokens::kUserDefinedOnly,
                                         .add_bos_eos = false,
                                         .max_bytes = rendered->text.size(),
                                         .max_tokens = options.max_tokens},
                                        ids, want_spans ? &span_tokens : nullptr);
      !r) {
    if (failure != nullptr && r.error().rule == tokenizer::Rule::kOutputTooLarge) {
      *failure = ChatRenderFailure::kTooLong;
    }
    if (failure != nullptr && r.error().rule == tokenizer::Rule::kCancelled) {
      *failure = ChatRenderFailure::kCancelled;
    }
    return Error(r.error().ToString());
  }
  // A vision model's images: each one's first row, as its special became
  // a token (ChatTemplate::Render's media expansion; D-129).
  if (!rendered->media.empty() || options.media != nullptr) {
    if (options.media == nullptr) return Error("a media rendering needs its rows' positions");
    options.media->clear();
    for (const std::size_t special : rendered->media) {
      if (special >= span_tokens.size() || span_tokens[special] >= ids.size())
        return Error("an image's rows were not tokenized where it renders");
      options.media->push_back(static_cast<std::uint32_t>(span_tokens[special]));
    }
  }
  if (stable_boundary != nullptr) {
    for (const chat::Boundary& boundary : rendered->boundaries) {
      if (boundary.kind != chat::BoundaryKind::kGenerationPrompt) {
        continue;
      }
      for (std::size_t i = 0; i < rendered->specials.size(); ++i) {
        if (rendered->specials[i].offset == boundary.offset && span_tokens[i] < ids.size()) {
          *stable_boundary = static_cast<std::uint32_t>(span_tokens[i]);
          break;
        }
      }
    }
    if (*stable_boundary == 0 && options.memory == nullptr && !conversation.messages.empty() &&
        conversation.messages.back().role == chat::Role::kAssistant) {
      if (auto div = DiscoverReplyDivergenceBoundary(conversation, *template_, *tokenizer_, ids);
          div && 0 < div->next_turn_stable_tokens && div->next_turn_stable_tokens < ids.size()) {
        *stable_boundary = static_cast<std::uint32_t>(div->next_turn_stable_tokens);
      }
    }
  }
  if (options.prefix_boundary != nullptr) {
    for (const chat::Boundary& boundary : rendered->boundaries) {
      if (boundary.kind != chat::BoundaryKind::kPrefixEnd || boundary.offset == 0 ||
          boundary.offset >= rendered->text.size()) {
        continue;
      }
      bool resolved = false;
      for (std::size_t i = 0; i < rendered->specials.size(); ++i) {
        if (rendered->specials[i].offset == boundary.offset && 0 < span_tokens[i] &&
            span_tokens[i] < ids.size()) {
          *options.prefix_boundary = static_cast<std::uint32_t>(span_tokens[i]);
          resolved = true;
          break;
        }
      }
      if (!resolved) {
        std::vector<tokenizer::SpecialSpan> prefix_specials;
        for (const auto& sp : rendered->specials) {
          if (sp.offset + sp.length <= boundary.offset) {
            prefix_specials.push_back(sp);
          }
        }
        std::vector<tokenizer::TokenId> prefix_ids;
        MemoryCharge prefix_charge;
        bool charge_ok = true;
        if (options.memory != nullptr) {
          const auto prefix_text = rendered->text.substr(0, boundary.offset);
          const auto output = std::min<std::uint64_t>(
              tokenizer_->OutputTokensBound(prefix_text.size()), options.max_tokens);
          std::uint64_t need = 0;
          std::uint64_t output_bytes = 0;
          std::uint64_t span_bytes = 0;
          if (__builtin_mul_overflow(output, std::uint64_t{2 * sizeof(tokenizer::TokenId)},
                                     &output_bytes) ||
              __builtin_mul_overflow(static_cast<std::uint64_t>(prefix_specials.size()),
                                     std::uint64_t{2 * sizeof(std::size_t)}, &span_bytes) ||
              __builtin_add_overflow(tokenizer_->WorkingBytes(prefix_text), output_bytes, &need) ||
              __builtin_add_overflow(need, span_bytes, &need)) {
            charge_ok = false;
          } else {
            charge_ok = prefix_charge.Add(*options.memory, need);
          }
        }
        if (charge_ok) {
          if (auto pr = tokenizer_->EncodeMarked(
                  rendered->text.substr(0, boundary.offset), prefix_specials,
                  {.special = tokenizer::SpecialTokens::kUserDefinedOnly,
                   .add_bos_eos = false,
                   .max_bytes = boundary.offset,
                   .max_tokens = options.max_tokens},
                  prefix_ids, nullptr);
              pr) {
            if (!prefix_ids.empty() && prefix_ids.size() < ids.size() &&
                CommonPrefix(prefix_ids, ids) == prefix_ids.size()) {
              *options.prefix_boundary = static_cast<std::uint32_t>(prefix_ids.size());
              resolved = true;
            }
          }
        }
      }
      if (resolved) {
        if (stable_boundary != nullptr && *stable_boundary != 0 &&
            *options.prefix_boundary > *stable_boundary) {
          *options.prefix_boundary = *stable_boundary;
        }
        break;
      }
    }
    if (*options.prefix_boundary == 0 && options.memory == nullptr &&
        conversation.messages.size() >= 2) {
      const PrefixDomain domain{
          .artifact_id = std::string(name()),
          .plan_id = KeptLayout(),
          .conditioning = {},
      };
      if (auto discovered =
              DiscoverMessagePrefixBoundaries(domain, conversation, *template_, *tokenizer_, ids);
          discovered && !discovered->empty() && 0 < discovered->back().token_count &&
          discovered->back().token_count < ids.size()) {
        *options.prefix_boundary = static_cast<std::uint32_t>(discovered->back().token_count);
        if (stable_boundary != nullptr && *stable_boundary != 0 &&
            *options.prefix_boundary > *stable_boundary) {
          *options.prefix_boundary = *stable_boundary;
        }
      }
    }
  }
  return ids;
}

std::string Llm::Detokenize(std::span<const std::int32_t> tokens) const {
  std::string text;
  if (auto r = tokenizer_->Decode(tokens, {}, text); !r) {
    return "(not decodable)";
  }
  return text;
}

void Llm::ReserveBranchSamplingScratch(Branch& branch, std::size_t capacity) {
  CheckBranch(branch);
  branch.scratch_.reserve(capacity);
  if (speculate_) {
    branch.draft_scratch_.reserve(capacity);
    const std::size_t draft_rows =
        verify_rows_ > 1 ? static_cast<std::size_t>(verify_rows_ - 1) : 0;
    branch.draft_logits_scratch_.reserve(draft_rows * std::size_t{logit_width_});
  }
}
void Llm::DropBranchSamplingScratch(Branch& branch) {
  CheckBranch(branch);
  std::vector<execution::SamplingCandidate>().swap(branch.scratch_);
  std::vector<execution::SamplingCandidate>().swap(branch.draft_scratch_);
  std::vector<float>().swap(branch.draft_logits_scratch_);
}

std::expected<std::span<const float>, std::string> Llm::ConstrainedRow(
    Branch& branch, std::span<const float> row, chat::ToolSampling* constraint) {
  auto* mask = constraint ? constraint : branch.tool_sampling_;
  auto* grammar = branch.grammar_constraint_;
  if (!mask && !grammar) return row;
  // A mask must not erase invalid native output or reclassify it as a
  // request-local candidate refusal. Choose and Keep share this boundary.
  if (auto valid = execution::ValidateLogits(row); !valid)
    return Error(std::string(execution::SamplingErrorName(valid.error())));
  std::span<const float> filtered = row;
  if (mask) {
    filtered = mask->Mask(row, branch.constrained_logits_);
    const auto finite = [](float value) { return std::isfinite(value); };
    if (branch.tool_sampling_ && std::ranges::none_of(filtered, finite)) {
      // Verification uses a tentative lexical cursor; the request itself owns
      // this refusal. Invalid native rows never acquire this classification.
      branch.tool_sampling_->Refuse();
    }
  }
  if (grammar) {
    if (filtered.data() != branch.constrained_logits_.data()) {
      branch.constrained_logits_.assign(filtered.begin(), filtered.end());
    }
    if (grammar->MaskLogits(branch.constrained_logits_)) {
      const auto finite = [](float value) { return std::isfinite(value); };
      if (std::ranges::none_of(branch.constrained_logits_, finite)) {
        grammar->Refuse();
      }
      filtered = branch.constrained_logits_;
    }
  }
  return filtered;
}

namespace {
// Lazy constrained choices judge at most this many of a row's leading
// tokens, for a top-k of at most kLazyTopK; beyond either the row is masked.
constexpr std::size_t kLazyRanked = 1024;
constexpr std::size_t kLazyTopK = 256;
// A temperature-only draw the constraint refuses is redrawn from the masked
// row by this stream, independent of the first draw's and distinct from
// kDraftStream (1 << 61), kPitJitterStream (1 << 62) and kAcceptStream (1 << 63).
constexpr std::uint64_t kRedrawStream = std::uint64_t{3} << 61U;
}  // namespace

bool Llm::LeadingAllowed(Branch& branch, std::span<const float> row, const chat::ToolSampling& mask,
                         std::size_t k) {
  if (k == 0 || k > kLazyTopK) return false;
  std::array<std::int32_t, kLazyRanked> ranked{};
  std::array<std::int32_t, kLazyTopK> ids{};
  std::size_t count = 0;
  for (std::size_t want = std::min(kLazyRanked, std::max<std::size_t>(4 * k, 64));;
       want = std::min(kLazyRanked, 4 * want)) {
    execution::Ranked(row, want, branch.scratch_);
    const auto n = branch.scratch_.size();
    for (std::size_t i = 0; i < n; ++i) ranked[i] = branch.scratch_[i].id;
    count = mask.AllowedOf(std::span(ranked).first(n), std::span(ids).first(k));
    // k found, or every finite token judged: what the masked row's top-k keeps.
    if (count == k || n < want) break;
    if (want == kLazyRanked) return false;
  }
  if (count == 0) return false;  // the whole row then decides the refusal
  std::sort(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(count));
  branch.constrained_logits_.resize(count);
  branch.lazy_ids_.assign(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(count));
  for (std::size_t i = 0; i < count; ++i)
    branch.constrained_logits_[i] = row[static_cast<std::size_t>(ids[i])];
  return true;
}

std::expected<std::optional<std::int32_t>, std::string> Llm::LazyChoice(Branch& branch,
                                                                        std::span<const float> row,
                                                                        chat::ToolSampling& mask,
                                                                        std::uint64_t position) {
  if (auto valid = execution::ValidateLogits(row); !valid)
    return Error(std::string(execution::SamplingErrorName(valid.error())));
  if (!branch.sampling_) {
    // The masked argmax is the row's own wherever the constraint allows it.
    auto chosen = execution::Greedy(row);
    if (!chosen) return Error(std::string(execution::SamplingErrorName(chosen.error())));
    if (mask.Allowed(*chosen)) return *chosen;
    // Refused: the masked argmax is the first allowed token in rank order
    // (by logit, then the lower ID, Greedy's tie-break), found among the
    // row's leading tokens rather than by judging every token of the
    // vocabulary (a required call's name: 16 ms on Qwen3.8's). None among
    // them: the whole masked row decides, as before.
    if (auto prepared = PrepareSamplingScratchFor(branch, row.size()); !prepared)
      return std::unexpected(prepared.error());
    if (LeadingAllowed(branch, row, mask, 1)) return branch.lazy_ids_.front();
    return std::nullopt;
  }
  const auto& params = *branch.sampling_;
  if (auto prepared = PrepareSamplingScratchFor(branch, row.size()); !prepared)
    return std::unexpected(prepared.error());
  const execution::SamplingKey key{.seed = branch.seed_, .stream = 0, .position = position};
  if (params.top_k != 0) {
    // Top-k keeps only the k best allowed tokens of the masked row.
    if (!LeadingAllowed(branch, row, mask, params.top_k)) return std::nullopt;
    auto index = execution::Sample(branch.constrained_logits_, params, key, branch.scratch_);
    if (!index)
      return Error(std::format("sampling: {}", execution::SamplingErrorName(index.error())));
    return branch.lazy_ids_[static_cast<std::size_t>(*index)];
  }
  if (params.top_p < 1 || params.min_p > 0) return std::nullopt;
  // Temperature alone: a draw from the row that the constraint allows is
  // distributed as the masked row's (rejection sampling).
  auto token = execution::Sample(row, params, key, branch.scratch_);
  if (!token)
    return Error(std::format("sampling: {}", execution::SamplingErrorName(token.error())));
  if (mask.Allowed(*token)) return *token;
  auto masked = ConstrainedRow(branch, row, &mask);
  if (!masked) return std::unexpected(masked.error());
  auto redrawn = execution::Sample(
      *masked, params, {.seed = branch.seed_, .stream = kRedrawStream, .position = position},
      branch.scratch_);
  if (!redrawn)
    return Error(std::format("sampling: {}", execution::SamplingErrorName(redrawn.error())));
  return *redrawn;
}

std::expected<std::int32_t, std::string> Llm::Choose(Branch& branch, std::span<const float> row,
                                                     std::uint64_t position,
                                                     chat::ToolSampling* constraint) {
  CheckBranch(branch);
  // Only the tokenizer's tokens: a wider head's padding rows are never
  // chosen and carry no probability (RE-050).
  row = execution::VocabularyRow(row, tokenizer_ ? tokenizer_->size() : 0);
  if (auto* mask = constraint ? constraint : branch.tool_sampling_;
      mask && !mask->Identity() && branch.grammar_constraint_ == nullptr) {
    auto lazy = LazyChoice(branch, row, *mask, position);
    if (!lazy) return std::unexpected(lazy.error());
    if (*lazy) return **lazy;
  }
  auto constrained = ConstrainedRow(branch, row, constraint);
  if (!constrained) return std::unexpected(constrained.error());
  row = *constrained;
  if (!branch.sampling_) {
    auto chosen = execution::Greedy(row);
    if (!chosen) return Error(std::string(execution::SamplingErrorName(chosen.error())));
    return *chosen;
  }
  if (auto prepared = PrepareSamplingScratchFor(branch, row.size()); !prepared)
    return std::unexpected(prepared.error());
  auto token =
      execution::Sample(row, *branch.sampling_,
                        {.seed = branch.seed_, .stream = 0, .position = position}, branch.scratch_);
  if (!token) {
    return Error(std::format("sampling: {}", execution::SamplingErrorName(token.error())));
  }
  return *token;
}

std::expected<bool, std::string> Llm::Keep(Branch& branch, std::span<const float> row,
                                           std::int32_t draft, std::uint64_t position,
                                           std::int32_t& next, chat::ToolSampling* constraint,
                                           std::span<const float> draft_logits) {
  CheckBranch(branch);
  // As Choose: the tokenizer's tokens alone (a draft past them has no
  // probability, so it is refused and replaced).
  row = execution::VocabularyRow(row, tokenizer_ ? tokenizer_->size() : 0);
  if (auto* mask = constraint ? constraint : branch.tool_sampling_;
      mask && !mask->Identity() && branch.grammar_constraint_ == nullptr) {
    if (auto valid = execution::ValidateLogits(row); !valid)
      return Error(std::string(execution::SamplingErrorName(valid.error())));
    if (!branch.sampling_) {
      auto chosen = execution::Greedy(row);
      if (!chosen) return Error(std::string(execution::SamplingErrorName(chosen.error())));
      if (mask->Allowed(*chosen)) {
        next = *chosen;
        return next == draft;
      }
      // As LazyChoice: the masked argmax from the row's leading tokens.
      if (auto prepared = PrepareSamplingScratchFor(branch, row.size()); !prepared)
        return std::unexpected(prepared.error());
      if (LeadingAllowed(branch, row, *mask, 1)) {
        next = branch.lazy_ids_.front();
        return next == draft;
      }
    } else if (draft_logits.empty() && branch.sampling_->top_k != 0) {
      if (auto prepared = PrepareSamplingScratchFor(branch, row.size()); !prepared)
        return std::unexpected(prepared.error());
      if (LeadingAllowed(branch, row, *mask, branch.sampling_->top_k)) {
        // The draft's index among the kept tokens (absent: probability 0).
        const auto at = std::ranges::lower_bound(branch.lazy_ids_, draft);
        const auto index = at != branch.lazy_ids_.end() && *at == draft
                               ? static_cast<std::int32_t>(at - branch.lazy_ids_.begin())
                               : -1;
        auto verdict = execution::VerifyDraft(
            branch.constrained_logits_, index, *branch.sampling_,
            {.seed = branch.seed_, .stream = 0, .position = position}, branch.scratch_);
        if (!verdict)
          return Error(std::format("sampling: {}", execution::SamplingErrorName(verdict.error())));
        next = branch.lazy_ids_[static_cast<std::size_t>(verdict->token)];
        return verdict->accepted;
      }
    }
  }
  auto constrained = ConstrainedRow(branch, row, constraint);
  if (!constrained) return std::unexpected(constrained.error());
  row = *constrained;
  if (!branch.sampling_) {
    auto chosen = execution::Greedy(row);
    if (!chosen) return Error(std::string(execution::SamplingErrorName(chosen.error())));
    next = *chosen;
    return next == draft;
  }
  if (auto prepared = PrepareSamplingScratchFor(branch, row.size()); !prepared)
    return std::unexpected(prepared.error());
  const auto draft_vocab =
      execution::VocabularyRow(draft_logits, tokenizer_ ? tokenizer_->size() : 0);
  auto verdict =
      !draft_vocab.empty() && draft_vocab.size() == row.size()
          ? execution::VerifySampledDraft(row, draft_vocab, draft, *branch.sampling_,
                                          {.seed = branch.seed_, .stream = 0, .position = position},
                                          branch.scratch_, branch.draft_scratch_)
          : execution::VerifyDraft(row, draft, *branch.sampling_,
                                   {.seed = branch.seed_, .stream = 0, .position = position},
                                   branch.scratch_);
  if (!verdict) {
    return Error(std::format("sampling: {}", execution::SamplingErrorName(verdict.error())));
  }
  next = verdict->token;
  return verdict->accepted;
}

namespace {
struct ChatTemplateCandidate {
  std::optional<chat::ChatTemplate> chosen;
  chat::ToolOpenerSpelling spelling;
  std::vector<std::int32_t> stops;
  std::size_t longest = 1, render_bytes = 0;
};

std::expected<ChatTemplateCandidate, std::string> MakeChatTemplate(
    const tokenizer::Tokenizer& tokenizer, std::uint32_t context, std::string_view text) {
  ChatTemplateCandidate out;
  out.longest = tokenizer.longest_token_bytes();
  out.render_bytes = static_cast<std::size_t>(RenderBytes(
      context, out.longest, tokenizer.normalization() == tokenizer::Normalization::kNfc));
  chat::jinja::Limits limits;
  limits.max_output_bytes = out.render_bytes;
  limits.max_string_bytes = std::max(limits.max_string_bytes, out.render_bytes);
  limits.max_live_bytes = std::max(limits.max_live_bytes, 2 * out.render_bytes);
  auto chosen = chat::ChatTemplate::ForText(text, chat::TokenFacts::From(tokenizer), limits);
  if (!chosen) return Error(chosen.error());
  out.chosen = std::move(*chosen);
  // Probe renderings, within the template construction's probe scratch.
  if (const auto* format = out.chosen->tool_calls())
    out.spelling = chat::ToolSpellingFor(*out.chosen, *format);
  auto stops = chat::StopTokens(out.chosen->stop(), tokenizer);
  if (!stops) return Error(stops.error().ToString());
  out.stops.assign(stops->begin(), stops->end());
  if (tokenizer.eos() && std::ranges::find(out.stops, *tokenizer.eos()) == out.stops.end())
    out.stops.push_back(*tokenizer.eos());
  return out;
}

void ReportChatTemplate(std::string_view name, const chat::ChatTemplate& chosen) {
  if (chosen.how() != chat::ChatTemplate::How::kNativeByHash)
    std::println(stderr, "{}: chat template {} rendered {} (D-067)", name,
                 chosen.sha256().substr(0, 12),
                 chosen.how() == chat::ChatTemplate::How::kNativeByProbe
                     ? std::format("natively by {}, equal on its probe corpus", chosen.name())
                     : std::string("by the sandboxed template interpreter"));
}
}  // namespace

Status Llm::UseTemplate(std::string_view text) {
  auto candidate = MakeChatTemplate(*tokenizer_, context_, text);
  if (!candidate) return Error(candidate.error());
  template_.swap(candidate->chosen);
  std::swap(tool_spelling_, candidate->spelling);
  stops_.swap(candidate->stops);
  longest_token_ = candidate->longest;
  render_bytes_ = candidate->render_bytes;
  if (template_) ReportChatTemplate(name_, *template_);
  return {};
}

std::uint64_t Llm::startup_host_bytes() const {
  return startup_host_bytes_ +
         (execution_metadata_ ? execution_metadata_->capacity() +
                                    engine::ExecutionMetadataAllowance::OverheadBytes()
                              : 0) +
         (chat_charge_ ? chat_charge_->bytes + engine::ExecutionMetadataAllowance::OverheadBytes()
                       : 0);
}

Status Llm::UseChatAssets(const ja::Artifact& artifact, const config::ModelEntry& entry,
                          std::uint64_t startup_cap) {
  // Reader funding precedes every payload read. Server lends its existing live
  // serialized parser payment; a direct caller or expired view pays locally.
  // Diagnostic cap==0 retains the explicit caller-funded construction mode.
  std::unique_ptr<StartupArtifactPayment> reader;
  if (startup_cap != 0) {
    auto bytes = ChatReaderBytes();
    if (!bytes) return Error(bytes.error());
    if (!chat_reader_.Covers(node_->catalog(), node_->domain(), *bytes)) {
      auto paid = StartupArtifactPayment::AdmitReader(node_->catalog(), node_->domain(), *bytes,
                                                      startup_cap,
                                                      platform::AvailableMemoryBytes().value_or(0));
      if (!paid) return Error(paid.error());
      reader = std::move(*paid);
    }
  }
  return AdoptChatAssets(ReadChatAssets(artifact, entry), entry, startup_cap);
}

Status Llm::AdoptChatAssets(std::expected<ChatAssets, std::string> assets,
                            const config::ModelEntry& entry, std::uint64_t startup_cap) {
  if (!assets) return Error(assets.error());
  struct ChatCandidate {
    // Declared first: every candidate/old payload dies before its live charge.
    std::unique_ptr<serving_support::Paid> charge;
    std::unique_ptr<tokenizer::Tokenizer> tokenizer;
    ReasoningSettings reasoning;
    std::optional<std::int32_t> think_start, think_end;
    ChatTemplateCandidate chat;
  } candidate;
  if (startup_cap != 0) {
    auto bytes = tokenizer::Tokenizer::ConstructionBytes(assets->spec);
    if (!bytes) return Error(bytes.error().ToString());
    constexpr chat::jinja::Limits limits;
    const std::uint64_t template_size =
        assets->chat_template
            ? std::min<std::uint64_t>(assets->chat_template->size(), limits.max_template_bytes)
            : 0;
    const std::uint64_t nodes = std::min<std::uint64_t>(template_size + 1, limits.max_nodes);
    constexpr std::uint64_t kProbeScratchBytes = std::uint64_t{32} << 20U;
    // AST/source/probe plus candidate ownership and stop-token vector growth.
    const std::uint64_t template_bytes = (2048 * nodes) + (4 * template_size) + kProbeScratchBytes +
                                         sizeof(ChatCandidate) + sizeof(serving_support::Paid) +
                                         4096;
    if (__builtin_add_overflow(*bytes, template_bytes, &*bytes))
      return Error("chat asset construction payment overflows");
    // The two resolved settings own their text and override provenance. Include
    // formatting/copy growth before either setting is constructed.
    std::uint64_t reasoning = 1024;
    if (__builtin_add_overflow(reasoning, entry.name.size(), &reasoning))
      return Error("chat reasoning payment overflows");
    for (const auto* const key : {"reasoning_start", "reasoning_end", "chat_template_kwargs"}) {
      const auto setting = entry.overrides.find(key);
      if (setting == entry.overrides.end()) continue;
      const auto* text = std::get_if<std::string>(&setting->second);
      if (text && __builtin_add_overflow(reasoning, text->size(), &reasoning))
        return Error("chat reasoning payment overflows");
    }
    if (__builtin_mul_overflow(reasoning, std::uint64_t{8}, &reasoning) ||
        __builtin_add_overflow(*bytes, reasoning, &*bytes))
      return Error("chat reasoning payment overflows");
    if (!chat_startup_) {
      std::uint64_t total = 0;
      if (__builtin_add_overflow(*bytes, engine::ExecutionMetadataAllowance::OverheadBytes(),
                                 &total))
        return Error("chat asset payment overhead overflows");
      auto pool = serving_support::AdmitExecutionMetadata(*node_, total, startup_cap);
      if (!pool) return Error(pool.error());
      chat_startup_ = std::move(*pool);
    }
    if (!serving_support::ChargeExecutionMetadata(chat_startup_, *bytes, node_, startup_cap))
      return Error("chat asset construction exceeds the node execution cap or available memory");
    candidate.charge = std::make_unique<serving_support::Paid>(chat_startup_, *bytes);
  }
  auto created = tokenizer::Tokenizer::Create(std::move(assets->spec));
  if (!created) return Error(std::format("{}: {}", assets->from, created.error().ToString()));
  candidate.tokenizer = std::make_unique<tokenizer::Tokenizer>(std::move(*created));
  auto reasoning = ResolveReasoning(
      entry, [&](std::string_view text) { return candidate.tokenizer->Find(text); });
  if (!reasoning) return Error(reasoning.error());
  candidate.reasoning = std::move(*reasoning);
  const auto find = [&](const std::string& text) -> std::optional<std::int32_t> {
    return text.empty() ? std::nullopt : candidate.tokenizer->Find(text);
  };
  candidate.think_start = find(candidate.reasoning.start.value);
  candidate.think_end = find(candidate.reasoning.end.value);
  if (settings_.pipeline == spec::PipelineKind::kEmbedding ||
      settings_.pipeline == spec::PipelineKind::kDecision) {
    // An embedding or decision model keeps its tokenizer alone (no chat template).
  } else if (!assets->chat_template) {
    // A turnless model (a speech talker) keeps its tokenizer alone.
    if (!turnless_)
      return Error(
          std::format("{} keeps no chat template and models.{}.chat_template is not set, "
                      "so it has no chat turns",
                      assets->from, entry.name));
  } else {
    auto chosen = MakeChatTemplate(*candidate.tokenizer, context_, *assets->chat_template);
    if (!chosen) return Error(chosen.error());
    candidate.chat = std::move(*chosen);
  }
  // Publication cannot fail or allocate. The candidate takes every old payload
  // and its independent charge, keeping old+new funded through the last swap.
  static_assert(std::is_nothrow_swappable_v<decltype(template_)>);
  static_assert(std::is_nothrow_swappable_v<Setting<std::string>>);
  static_assert(std::is_nothrow_swappable_v<chat::ToolOpenerSpelling>);
  using std::swap;
  chat_charge_.swap(candidate.charge);
  tokenizer_.swap(candidate.tokenizer);
  template_.swap(candidate.chat.chosen);
  swap(tool_spelling_, candidate.chat.spelling);
  stops_.swap(candidate.chat.stops);
  swap(longest_token_, candidate.chat.longest);
  swap(render_bytes_, candidate.chat.render_bytes);
  swap(think_start_, candidate.think_start);
  swap(think_end_, candidate.think_end);
  swap(settings_.reasoning_start, candidate.reasoning.start);
  swap(settings_.reasoning_end, candidate.reasoning.end);
  if (template_) {
    if (template_) ReportChatTemplate(name_, *template_);
  }
  return {};
}

Status Llm::PrepareBranches(std::uint32_t count, std::uint32_t draft_depth) {
  if (branches_prepared_ || count == 0 || count > kMaxBranches || draft_depth == 0 ||
      default_branch_.generation_active_ || !default_branch_.history_.empty()) {
    return Error("native branches must be prepared once before conversation use");
  }
  for (std::uint32_t slot = 1; slot < count; ++slot) {
    extra_branches_[slot - 1] = std::unique_ptr<Branch>(new Branch(*this, slot));
    extra_branches_[slot - 1]->decoding_ = execution::DraftSchedule(draft_depth, depth_cost_ratio_);
    extra_branches_[slot - 1]->saved_decoding_ =
        execution::DraftSchedule(draft_depth, depth_cost_ratio_);
  }
  default_branch_.decoding_ = execution::DraftSchedule(draft_depth, depth_cost_ratio_);
  default_branch_.saved_decoding_ = execution::DraftSchedule(draft_depth, depth_cost_ratio_);
  branch_count_ = count;
  branches_prepared_ = true;
  return {};
}

std::expected<Llm::Branch*, std::string> Llm::branch(std::size_t index) & {
  if (index >= branch_count_) {
    return Error("the model has no native conversation slot at this index");
  }
  return index == 0 ? &default_branch_ : extra_branches_[index - 1].get();
}

void Llm::CheckBranch(const Branch& branch) const {
  base::Check(&branch.model_ == this && branch.slot_ < branch_count_ &&
                  (branch.slot_ == 0 ? &branch == &default_branch_
                                     : &branch == extra_branches_[branch.slot_ - 1].get()),
              "conversation branch does not belong to this model's native slot");
}

std::uint32_t Llm::BranchIndex(const Branch& branch) const {
  CheckBranch(branch);
  return branch.slot_;
}

bool Llm::AnyBranchHasRetainedState() const {
  if (default_branch_.HasRetainedState()) {
    return true;
  }
  for (std::uint32_t slot = 1; slot < branch_count_; ++slot) {
    if (extra_branches_[slot - 1]->HasRetainedState()) {
      return true;
    }
  }
  return false;
}

bool Llm::BranchIdle(const Branch& branch) const {
  CheckBranch(branch);
  return !branch.generation_active_ && branch.prompt_session_ == nullptr &&
         !branch.funding_history_ && !LeasedFor(branch);
}

std::uint64_t Llm::StateBytes(const Branch& branch) const {
  CheckBranch(branch);
  return UsedStateBytesFor(branch);
}

std::uint64_t Llm::ResidentStateBytes(const Branch& branch) const {
  CheckBranch(branch);
  return SpilledFor(branch) ? 0 : UsedStateBytesFor(branch);
}

std::uint64_t Llm::SpilledStateBytes(const Branch& branch) const {
  CheckBranch(branch);
  return SpilledBytesFor(branch);
}

std::uint64_t Llm::RetainedSpillBytes(const Branch& branch) const {
  CheckBranch(branch);
  return RetainedSpillBytesFor(branch);
}

Status Llm::ReleaseRetainedSpill(Branch& branch) {
  CheckBranch(branch);
  return ReleaseRetainedSpillFor(branch);
}

Clock::time_point Llm::LastUsed(const Branch& branch) const {
  CheckBranch(branch);
  return branch.history_used_.at;
}

memory::ReclaimStamp Llm::LastStamp(const Branch& branch) const {
  CheckBranch(branch);
  return branch.history_used_.reclaim;
}

std::uint64_t Llm::SpillWriteBytes(const Branch& branch) const {
  CheckBranch(branch);
  return SpillWriteBytesFor(branch);
}

std::size_t Llm::ReusablePrefix(const Branch& branch, std::span<const std::int32_t> tokens) const {
  CheckBranch(branch);
  const auto now = Clock::now();
  if (branch.needs_clear_ || branch.history_.empty() || !StateUsableFor(branch) ||
      (!branch.HeldByContinuation() && now - branch.history_used_.at >= retention_)) {
    return 0;
  }
  const std::size_t common = CommonPrefix(branch.history_, tokens);
  if (common == branch.history_.size() && common < tokens.size()) {
    return common;
  }
  std::vector<TurnBoundary> boundaries;
  boundaries.reserve(branch.turn_checkpoints_.size());
  for (const TurnCheckpoint& checkpoint : branch.turn_checkpoints_) {
    boundaries.push_back(checkpoint.boundary);
  }
  const auto match = MatchingTurnBoundary(boundaries, common, tokens.size(), now, retention_);
  return match ? boundaries[*match].position : 0;
}

// ------------------------------------------- conversations kept (D-105)

void Llm::set_kept(Kept kept) {
  kept_ = std::move(kept);
  if (kept_.keeper == nullptr) {
    SetStageSpillPlaces({});
    return;
  }
  // Each slot's spill files named beneath the model's private directory
  // (one a stage), kept as they are for the slots whose records validated.
  SetStageSpillPlaces([dir = kept_.directory, adopt = kept_.adopt, files = kept_.files,
                       spill = checkpoint_directory_](std::uint32_t slot, std::uint32_t stage) {
    const auto at = std::ranges::find(adopt, slot);
    const auto index = static_cast<std::size_t>(at - adopt.begin());
    // A stage's file is kept only as the one its record names, which
    // the start checked: without that identity it starts fresh.
    std::optional<platform::FileIdentity> expect;
    if (at != adopt.end() && index < files.size() && stage < files[index].size()) {
      expect = serving_support::FileIdentityOf(files[index][stage]);
    }
    return engine::LiveState::SpillPlace{.directory = spill,
                                         .dir = dir,
                                         .name = kept::StateFileName(slot, stage),
                                         .keep = expect.has_value(),
                                         .expect = expect};
  });
}

void Llm::Unkeep(const Branch& branch) {
  if (kept_.keeper != nullptr) {
    kept_.keeper->Invalidate(kept_.model, BranchIndex(branch));
  }
}

bool Llm::SettleIdle(Branch& branch) {
  if (!OwedFor(branch)) {
    return true;
  }
  if (node_->InRequest(paged().stream()) || !BranchIdle(branch) || SpilledFor(branch) ||
      !StateUsableFor(branch)) {
    return false;
  }
  // Selected alone (no request holds the stream), its owed restore runs as
  // the next job's would have: the same bytes, now.
  std::array<Branch*, 1> alone{&branch};
  if (auto selected = SelectBranches(alone); !selected) {
    return false;
  }
  return SettleFor(branch).has_value();
}

void Llm::KeepBranch(Branch& branch) {
  if (kept_.keeper == nullptr || branch.history_.empty() || branch.needs_clear_ ||
      !branch.score_rows_.bytes.empty() || !KeptWholeFor(branch)) {
    return;
  }
  // One file a stage, each of its stage's one region.
  const std::vector<const engine::LiveState*> lives = KeptLivesFor(branch);
  if (lives.empty() || std::ranges::any_of(lives, [&](const engine::LiveState* live) {
        return live == nullptr || !live->spill_identity() || live->regions() != 1;
      })) {
    return;
  }
  MemoryCharge token_charge;
  kept::Record r;
  if (!ReserveTokens(branch, r.tokens, token_charge, branch.history_.size())) {
    Unkeep(branch);
    Say(std::format("{}: a conversation record was not kept: token history memory refused",
                    name()));
    return;
  }
  r.version = kept::kVersion;
  r.identity = kept_.identity;
  r.slot = BranchIndex(branch);
  for (std::size_t f = 0; f < lives.size(); ++f) {
    const engine::LiveState& live = *lives[f];
    const auto& spill_id = live.spill_identity();
    if (!spill_id) return;
    kept::StateFile file{.name = kept::StateFileName(r.slot, static_cast<std::uint32_t>(f)),
                         .id = KeptId(*spill_id),
                         .bytes = 0};
    for (std::size_t i = 0; i < live.regions(); ++i) {
      r.regions.push_back(live.mapped_bytes(i));
      file.bytes += live.mapped_bytes(i);
    }
    r.files.push_back(std::move(file));
    // An extent's region is its stage.
    for (const engine::LiveState::Range& range : live.used_ranges()) {
      r.extents.push_back({.region = static_cast<std::uint32_t>(f),
                           .index = static_cast<std::uint32_t>(range.offset / kExtent),
                           .digest = {}});
    }
  }
  r.tokens = branch.history_;
  r.cursor = CursorFor(branch);
  const auto decoding = TurnDecodingStateFor(branch).Save();
  r.decoding.assign(decoding.begin(), decoding.end());
  r.used_unix_ms = UnixMs(branch.history_used_.at);
  for (const TurnCheckpoint& c : branch.turn_checkpoints_) {
    if (!c.file.identity() || c.file.name().empty() || c.boundary.position > r.tokens.size()) {
      continue;
    }
    const auto words = c.decoding.Save();
    r.checkpoints.push_back({.file = c.file.name(),
                             .id = KeptId(*c.file.identity()),
                             .file_bytes = c.file.file_bytes(),
                             .position = static_cast<std::uint32_t>(c.boundary.position),
                             .created_unix_ms = UnixMs(c.boundary.created),
                             .ranges = KeptRanges(c.file.ranges()),
                             .footprint = KeptRanges(c.footprint),
                             .cursor = c.cursor,
                             .decoding = {words.begin(), words.end()},
                             .digests = {c.file.digests().begin(), c.file.digests().end()}});
  }
  kept_.keeper->Keep(kept_.model, std::move(r), std::move(token_charge));
}

Status Llm::Adopt(Branch& branch, kept::Record& record, MemoryCharge& token_charge) {
  CheckIdleGeneration(branch);
  const HistoryFundingGuard funding(branch.funding_history_);
  if (KeptLivesFor(branch).empty() || kept_.keeper == nullptr) {
    return Error("this model keeps no conversation across a restart");
  }
  // The slot's turn checkpoint files the branch does not hold (left out,
  // or all of them when nothing was adopted) go: nothing stays unused.
  const std::uint32_t slot = BranchIndex(branch);
  const auto remove_unused_checkpoints = [&]() {
    auto entries = platform::ListPrivateDirectory(kept_.directory);
    if (!entries) {
      return;
    }
    for (const platform::DirectoryEntry& entry : *entries) {
      const auto named = kept::ParseFileName(entry.name);
      if (named && named->kind == kept::NameOf::Kind::kCheckpoint && named->slot == slot &&
          std::ranges::none_of(branch.turn_checkpoints_, [&](const TurnCheckpoint& t) {
            return t.file.name() == entry.name;
          })) {
        std::ignore = platform::RemovePrivate(kept_.directory, entry.name.c_str());
      }
    }
  };
  // A record not adopted goes, so no later start tries it again.
  const auto refused = [&](std::string why) -> Status {
    const std::string name = kept::RecordFileName(slot);
    std::ignore = platform::RemovePrivate(kept_.directory, name.c_str());
    remove_unused_checkpoints();
    return Error(std::move(why));
  };
  // The draft depth's state is the conversation's; its relative cost is the
  // machine's, calibrated (D-103) and perhaps measured again since: the
  // model's own now, never a reason to refuse.
  const double cost = BranchDecoding(branch).relative_cost();
  const auto same = [&](const execution::DraftSchedule& depth) {
    return depth.maximum() == BranchDecoding(branch).maximum();
  };
  if (record.version != kept::kVersion) {
    return refused("its format version is not this model's");
  }
  const auto loaded = execution::DraftSchedule::Load(record.decoding);
  if (!loaded.has_value() || !same(*loaded)) {
    return refused("its draft schedule is not this model's (or not this build's form)");
  }
  const execution::DraftSchedule decoding = loaded->WithCost(cost);
  // The slot's spill files, reopened since the start checked them, are the
  // very ones the record names (a stage each): one put in a name's place
  // since was not used (LiveState::RegisterSpill), and is refused here.
  const std::vector<const engine::LiveState*> lives = KeptLivesFor(branch);
  if (lives.size() != record.files.size()) {
    return refused("its spill files are not this model's");
  }
  for (std::size_t f = 0; f < lives.size(); ++f) {
    if (lives[f] == nullptr) {
      return refused(
          std::format("its spill file {} is not the one its record names", record.files[f].name));
    }
    const auto& spill_id = lives[f]->spill_identity();
    if (!spill_id || KeptId(*spill_id) != record.files[f].id) {
      return refused(
          std::format("its spill file {} is not the one its record names", record.files[f].name));
    }
  }
  // Its extents as the slot's used ranges (version 2: `region` the stage),
  // each bounded to its layout (kept::Check held each inside it).
  const std::vector<std::uint64_t> layouts = KeptLayouts();
  std::vector<engine::LiveState::Range> used;
  used.reserve(record.extents.size());
  for (const kept::Extent& extent : record.extents) {
    const std::uint64_t offset = std::uint64_t{extent.index} * kExtent;
    if (extent.region >= layouts.size() || offset >= layouts[extent.region]) {
      return refused("an extent lies outside this model's layout");
    }
    used.push_back({.region = extent.region,
                    .offset = offset,
                    .bytes = std::min(kExtent, layouts[extent.region] - offset)});
  }
  // Its checkpoints, each opened (one that does not is left out).
  std::vector<TurnCheckpoint> checkpoints;
  for (kept::Checkpoint& c : record.checkpoints) {
    const auto depth = execution::DraftSchedule::Load(c.decoding);
    if (!depth.has_value() || !same(*depth)) {
      Say(
          std::format("{}: a kept turn checkpoint at {} tokens was left out: its draft depth is "
                      "not this model's",
                      name(), c.position));
      continue;
    }
    if (auto checked =
            CheckCheckpointMetadataFor(branch, c.position, c.cursor, LiveRanges(c.footprint));
        !checked) {
      Say(std::format("{}: a kept turn checkpoint at {} was left out: {}", name(), c.position,
                      checked.error()));
      continue;
    }
    auto file = engine::CheckpointFile::Adopt(kept_.directory, c.file, LiveRanges(c.ranges),
                                              serving_support::FileIdentityOf(c.id), c.digests);
    if (!file) {
      Say(std::format("{}: a kept turn checkpoint at {} tokens was left out: {}", name(),
                      c.position, file.error()));
      continue;
    }
    checkpoints.push_back(
        {.boundary = {.position = c.position, .created = SteadyAt(c.created_unix_ms)},
         .file = std::move(*file),
         .footprint = LiveRanges(c.footprint),
         .cursor = c.cursor,
         .decoding = depth->WithCost(cost),
         .layout = record.identity.layout,
         .taps = {}});  // a kept record holds none
    if (const auto named = kept::ParseFileName(c.file); named) {
      checkpoint_serial_ = std::max(checkpoint_serial_, named->serial + 1);
    }
  }
  if (auto adopted =
          AdoptPositionFor(branch, record.tokens, record.cursor, used, record.identity.layout);
      !adopted) {
    return refused(adopted.error());
  }
  ReleaseHistory(branch);
  branch.history_ = std::move(record.tokens);
  branch.history_charge_ = std::move(token_charge);
  branch.needs_clear_ = false;
  branch.history_used_ = SteadyAt(record.used_unix_ms);
  RestoreTurnDecodingStateFor(branch, decoding);
  branch.turn_checkpoints_ = std::move(checkpoints);
  remove_unused_checkpoints();
  // The record stays: it describes the slot's file as it is.
  std::erase_if(record.checkpoints, [&](const kept::Checkpoint& c) {
    return std::ranges::none_of(branch.turn_checkpoints_,
                                [&](const TurnCheckpoint& t) { return t.file.name() == c.file; });
  });
  kept_.keeper->Adopted(kept_.model, record);
  return {};
}

void Llm::ForgetDiscarded(std::uint32_t discarded) {
  for (std::uint32_t slot = 0; slot < branch_count_; ++slot) {
    if ((discarded & (std::uint32_t{1} << slot)) != 0) {
      Branch& branch = slot == 0 ? default_branch_ : *extra_branches_[slot - 1];
      Forget(branch);
      branch.needs_clear_ = false;  // its runner discarded it already
    }
  }
}

std::vector<std::string> Llm::UnkeptSlots() const {
  std::vector<std::string> out;
  if (kept_.keeper == nullptr) {
    return out;
  }
  for (std::uint32_t slot = 0; slot < branch_count_; ++slot) {
    const Branch& branch = slot == 0 ? default_branch_ : *extra_branches_[slot - 1];
    for (const engine::LiveState* live : KeptLivesFor(branch)) {
      if (live != nullptr && !live->spill_note().empty()) {
        out.push_back(std::format("slot {}: {}", slot, live->spill_note()));
        break;
      }
    }
  }
  return out;
}

void Llm::PreserveKeptFiles() {
  const auto preserve = [](Branch& branch) {
    for (TurnCheckpoint& checkpoint : branch.turn_checkpoints_) {
      checkpoint.file.Preserve();
    }
  };
  preserve(default_branch_);
  for (std::uint32_t slot = 1; slot < branch_count_; ++slot) {
    preserve(*extra_branches_[slot - 1]);
  }
}

Status Llm::SpillIdle(Branch& branch) { return Spill(branch, false); }

bool Llm::SpillsIdle(const Branch& branch) const {
  CheckBranch(branch);
  return BranchIdle(branch) && !branch.needs_clear_ && !branch.history_.empty() &&
         StateUsableFor(branch) && !SpilledFor(branch) && ResidentStateBytes(branch) != 0;
}

Status Llm::SpillSetAside(Branch& branch) { return Spill(branch, true); }

Status Llm::Spill(Branch& branch, bool set_aside) {
  CheckIdleGeneration(branch);
  if (!set_aside && !BranchIdle(branch)) {
    return Error("a conversation in use is not spilled");
  }
  if (SpilledFor(branch)) {
    return {};
  }
  // State that may hold anything (a failed step's), or none, is dropped:
  // there is nothing exact to keep. A member set aside is cleared by its
  // caller, within its request (Branch::Clear).
  if (branch.needs_clear_ || branch.history_.empty() || !StateUsableFor(branch)) {
    return set_aside ? Error("no exact state to spill") : ReleaseIdleState(branch);
  }
  // Kept across a restart (D-105): its last verify's owed restore runs
  // first where nothing holds the stream, so the file holds it whole.
  if (!set_aside && kept_.keeper != nullptr) {
    (void)SettleIdle(branch);
  }
  // What it writes (only what changed since its last spill): the measured
  // rate's bytes.
  const std::uint64_t bytes = SpillWriteBytesFor(branch);
  const auto started = Clock::now();
  SourceChanged(branch, SourceChange::kSpilled);
  if (auto spilled = SpillFor(branch); !spilled) {
    if (set_aside || branch.HeldByContinuation()) {
      return spilled;
    }
    // Neither spilled nor known as it was: dropped, its next turn prefills.
    if (auto released = ReleaseIdleState(branch); !released) {
      return Error(std::format("{}; clearing it instead: {}", spilled.error(), released.error()));
    }
    return Error(std::format("{}: cleared instead", spilled.error()));
  }
  ++spill_stats_.spills;
  spill_stats_.spilled_bytes += bytes;
  spill_stats_.spill_seconds += Seconds(Clock::now() - started);
  if (base::trace::Enabled()) {
    base::trace::RecordSpan(base::trace::Track::kState, "spill", name(), base::trace::Ns(started),
                            base::trace::Now(), {{.key = "bytes", .value = bytes}});
  }
  KeepBranch(branch);  // its record follows, in the background
  return {};
}

Status Llm::RestoreSpilled(Branch& branch, bool& refused) {
  refused = false;
  if (!SpilledFor(branch)) {
    return {};
  }
  const std::uint64_t bytes = SpilledBytesFor(branch);
  const auto started = Clock::now();
  if (auto restored = RestoreFor(branch); !restored) {
    refused = StateRefusedFor(branch) && StateUsableFor(branch);
    // Refused for room, it is still wholly spilled and its record (D-105)
    // stands for a restart; anything else may have changed its files.
    if (!refused || !SpilledFor(branch)) {
      Unkeep(branch);
    }
    return restored;
  }
  // Live again: its file may change from here on (D-105).
  Unkeep(branch);
  ++spill_stats_.restores;
  spill_stats_.restored_bytes += bytes;
  spill_stats_.restore_seconds += Seconds(Clock::now() - started);
  if (base::trace::Enabled()) {
    base::trace::RecordSpan(base::trace::Track::kState, "restore", name(), base::trace::Ns(started),
                            base::trace::Now(), {{.key = "bytes", .value = bytes}});
  }
  return {};
}

bool Llm::CapacityRefused(const Branch& branch) const {
  return StateRefusedFor(branch) && StateUsableFor(branch);
}

bool Llm::ReclaimFor(const Branch& branch) {
  return capacity_reclaim_ && capacity_reclaim_(branch);
}

bool Llm::sampling(const Branch& branch) const {
  CheckBranch(branch);
  return branch.sampling_.has_value();
}

execution::DraftSchedule& Llm::BranchDecoding(Branch& branch) {
  CheckBranch(branch);
  return branch.decoding_;
}

const execution::DraftSchedule& Llm::BranchDecoding(const Branch& branch) const {
  CheckBranch(branch);
  return branch.decoding_;
}

void Llm::SaveBranchDecoding(Branch& branch) {
  CheckBranch(branch);
  branch.saved_decoding_ = branch.decoding_;
}

void Llm::RestoreBranchDecoding(Branch& branch) {
  CheckBranch(branch);
  branch.decoding_ = branch.saved_decoding_;
}

void Llm::CheckIdleGeneration(const Branch& branch, const PromptSession* prompt) const {
  CheckBranch(branch);
  base::Check(!branch.generation_active_, "mutating a conversation with an active generation");
  base::Check(branch.prompt_session_ == prompt,
              "mutating a conversation with another active prompt");
}

void Llm::Forget(Branch& branch, const PromptSession* prompt) {
  CheckIdleGeneration(branch, prompt);
  Unkeep(branch);
  branch.turn_checkpoints_.clear();
  branch.score_rows_ = {};
  ReleaseHistory(branch);
  branch.needs_clear_ = true;
}

Status Llm::Clear(Branch& branch, const PromptSession* prompt, Conversation conversation) {
  CheckIdleGeneration(branch, prompt);
  Unkeep(branch);
  branch.turn_checkpoints_.clear();
  if (auto r = ClearStateFor(branch); !r) {
    return r;
  }
  // The conversation boundary: a new conversation's schedule is its own,
  // never the slot's last one's (every drafter's); a continuing one
  // (Conversation::kContinues) keeps what it has learnt.
  if (conversation == Conversation::kNew) ResetDecodingFor(branch);
  branch.score_rows_ = {};
  ReleaseHistory(branch);
  branch.needs_clear_ = false;
  branch.history_used_ = Clock::now();
  return {};
}

Status Llm::ReleaseIdleState(Branch& branch) {
  if (branch.HeldByContinuation()) {
    return Error("an in-flight continuation holds this conversation's state");
  }
  CheckIdleGeneration(branch);
  Unkeep(branch);
  branch.turn_checkpoints_.clear();
  branch.score_rows_ = {};
  ReleaseHistory(branch);
  if (auto released = ReleaseIdleStateFor(branch); !released) {
    branch.needs_clear_ = true;  // its next use clears whatever is left
    return released;
  }
  branch.needs_clear_ = false;
  branch.history_used_ = Clock::now();
  return {};
}

std::size_t Llm::ExpireTurnCheckpoints(Branch& branch, Clock::time_point now) {
  if (!BranchIdle(branch) || branch.HeldByContinuation()) {
    return 0;
  }
  const std::size_t expired = std::erase_if(branch.turn_checkpoints_, [&](const TurnCheckpoint& c) {
    return now - c.boundary.created >= retention_;
  });
  // Their files went with them; a kept record names them no more.
  if (expired != 0 && kept_.keeper != nullptr &&
      kept_.keeper->Kept(kept_.model, BranchIndex(branch))) {
    KeepBranch(branch);
  }
  return expired;
}

std::uint64_t Llm::Branch::turn_checkpoint_bytes() const {
  std::uint64_t bytes = checkpoint_capture_bytes_;
  for (const TurnCheckpoint& checkpoint : turn_checkpoints_) {
    const auto file_bytes = checkpoint.file.file_bytes();
    if (file_bytes > std::numeric_limits<std::uint64_t>::max() - bytes)
      return std::numeric_limits<std::uint64_t>::max();
    bytes += file_bytes;
  }
  return bytes;
}

Status Llm::CaptureTurnCheckpoint(Branch& branch, const PrefillGoOn& go_on, bool& stopped,
                                  const PromptSession* prompt) {
  if (!turn_checkpoint_capture_ || branch.history_.empty()) {
    return {};
  }
  const std::size_t position = branch.history_.size();
  if (std::ranges::any_of(branch.turn_checkpoints_, [&](const TurnCheckpoint& c) {
        return c.boundary.position == position;
      })) {
    return {};  // looking it up does not renew its retention period
  }
  if (auto settled = SettleFor(branch); !settled) {
    return settled;
  }
  auto ranges = MutableCheckpointRangesFor(branch, static_cast<std::uint32_t>(position));
  if (!ranges) {
    return std::unexpected(ranges.error());
  }
  if (!turn_checkpoints_) {
    return {};  // the speed gate's diagnostic: no save, as the M3 Gemma classes'
  }
  std::uint64_t file_bytes = 0;
  for (const auto& range : *ranges) {
    constexpr auto alignment = kept::kFileAlignment;
    const auto most = std::numeric_limits<std::uint64_t>::max();
    if (range.bytes > most - (alignment - 1)) return {};
    const auto padded = (range.bytes + alignment - 1) / alignment * alignment;
    if (padded > most - file_bytes) return {};
    file_bytes += padded;
  }
  if (checkpoint_admission_ && !checkpoint_admission_(file_bytes)) {
    return {};  // the disk budget has no room for this optional cache
  }
  // Staging can synchronously reclaim idle state after the admission.
  // Hold its disk capacity in the branch's accounting throughout capture;
  // release it after a failed file is destroyed, or transfer it to the
  // published file without invoking any intervening callback.
  base::Check(branch.checkpoint_capture_bytes_ == 0, "a checkpoint capture is already under way");
  struct CaptureCapacity {
    std::uint64_t& bytes;
    explicit CaptureCapacity(std::uint64_t& b) : bytes(b) {}
    CaptureCapacity(const CaptureCapacity&) = delete;
    CaptureCapacity& operator=(const CaptureCapacity&) = delete;
    CaptureCapacity(CaptureCapacity&&) = delete;
    CaptureCapacity& operator=(CaptureCapacity&&) = delete;
    ~CaptureCapacity() { bytes = 0; }
  } capacity{branch.checkpoint_capture_bytes_};
  capacity.bytes = file_bytes;
  const engine::CheckpointFile::Continue progress =
      go_on ? engine::CheckpointFile::Continue([&]() { return go_on(0); })
            : engine::CheckpointFile::Continue{};
  // Named, beneath the model's private directory, when conversations are
  // kept across a restart (D-105): a record may name it.
  engine::CheckpointFile::Place place{.directory = checkpoint_directory_, .dir = -1, .name = {}};
  if (kept_.keeper != nullptr) {
    place.dir = kept_.directory;
    place.name = kept::CheckpointFileName(BranchIndex(branch), checkpoint_serial_++);
  }
  auto file = engine::CheckpointFile::CaptureWriteBehind(
      *node_, place, *ranges,
      [&](void* host, std::span<const engine::LiveState::Range> page,
          engine::LiveState::CopyRetirement* retirement, const std::function<void()>& meanwhile) {
        return CopyCheckpointStateFor(branch, host, page, true, retirement, meanwhile);
      },
      progress);
  if (!file) {
    if (file.error().invalid_state) {
      Forget(branch, prompt);
      return Error("saving a turn checkpoint: " + file.error().detail);
    }
    stopped = file.error().cancelled;
    if (!stopped) {
      // Positions only (D-014): the next turn that would continue from it
      // prefills instead.
      Say(std::format("{}: a turn checkpoint at {} tokens was not saved: {}", name(), position,
                      file.error().detail));
    }
    return {};  // optional cache: unavailable staging or disk does not fail the turn
  }
  TurnCheckpoint checkpoint{.boundary = {.position = position, .created = Clock::now()},
                            .file = std::move(*file),
                            .footprint = UsedStateRangesFor(branch),
                            .cursor = CursorFor(branch),
                            .decoding = TurnDecodingStateFor(branch),
                            .layout = KeptLayout(),
                            .taps = runner_->SaveTapRows(Slot(branch))};
  branch.turn_checkpoints_.push_back(std::move(checkpoint));
  capacity.bytes = 0;  // its retained file now carries the charge
  // The kept record's format bound; the disk's is the spill budget's
  // (Server::TrimTurnCheckpoints, between units).
  if (branch.turn_checkpoints_.size() > kept::kMostCheckpoints) {
    branch.turn_checkpoints_.erase(branch.turn_checkpoints_.begin());
  }
  return {};
}

std::optional<Clock::time_point> Llm::OldestTurnCheckpoint(const Branch& branch) const {
  CheckBranch(branch);
  if (branch.turn_checkpoints_.empty() || branch.checkpoint_capture_bytes_ != 0 ||
      !BranchIdle(branch) || branch.HeldByContinuation()) {
    return std::nullopt;
  }
  return std::ranges::min_element(branch.turn_checkpoints_, {},
                                  [](const TurnCheckpoint& c) { return c.boundary.created; })
      ->boundary.created;
}

std::uint64_t Llm::DropOldestTurnCheckpoint(Branch& branch) {
  if (!OldestTurnCheckpoint(branch)) {
    return 0;
  }
  const auto oldest = std::ranges::min_element(
      branch.turn_checkpoints_, {}, [](const TurnCheckpoint& c) { return c.boundary.created; });
  const std::uint64_t bytes = oldest->file.file_bytes();
  branch.turn_checkpoints_.erase(oldest);  // its file with it
  // A kept record names it no more.
  if (kept_.keeper != nullptr && kept_.keeper->Kept(kept_.model, BranchIndex(branch))) {
    KeepBranch(branch);
  }
  return bytes;
}

std::uint32_t Llm::ReusableFor(const Branch& branch, std::span<const std::int32_t> tokens,
                               bool fresh, bool resume) const {
  if (fresh) {
    return 0;
  }
  const std::size_t prefix = ReusablePrefix(branch, tokens);
  if (prefix != 0) {
    return static_cast<std::uint32_t>(prefix);
  }
  // A generation set aside for its peers resumes from its whole prompt.
  if (resume && !branch.history_.empty() && branch.history_.size() == tokens.size() &&
      !branch.needs_clear_ && StateUsableFor(branch) &&
      CommonPrefix(branch.history_, tokens) == tokens.size()) {
    return static_cast<std::uint32_t>(tokens.size());
  }
  if (turnless_) return 0;  // its tokens identify no prefix (ReusePrompt)
  std::size_t best = ReusableSharedPrefix(tokens);
  if (tokens.size() > 1 && branch_count_ > 1) {
    const auto now = Clock::now();
    const std::uint32_t my_slot = Slot(branch);
    for (std::uint32_t s = 0; s < branch_count_; ++s) {
      if (s == my_slot) continue;
      const Branch& peer = s == 0 ? default_branch_ : *extra_branches_[s - 1];
      const bool peer_expired =
          !peer.HeldByContinuation() && now - peer.history_used_.at >= retention_;
      if (BranchIdle(peer) && !peer.needs_clear_ && StateUsableFor(peer) && !SpilledFor(peer) &&
          !peer_expired && !peer.history_.empty() && peer.history_.size() < tokens.size() &&
          peer.history_.size() > best && CursorFor(peer) == peer.history_.size() &&
          CommonPrefix(peer.history_, tokens) == peer.history_.size()) {
        best = peer.history_.size();
      }
    }
  }
  return static_cast<std::uint32_t>(best);
}

Status Llm::ReusePrompt(Branch& branch, std::span<const std::int32_t> tokens, std::uint32_t& reused,
                        bool fresh, bool resume, const PrefillGoOn& go_on, bool& stopped,
                        const PromptSession* prompt) {
  reused = 0;
  branch.last_reuse_ = "nothing";
  const auto now = Clock::now();
  const bool branch_expired =
      !branch.HeldByContinuation() && now - branch.history_used_.at >= retention_;
  const bool branch_usable =
      !fresh && !branch.needs_clear_ && StateUsableFor(branch) && !branch_expired;
  bool live = false;
  std::optional<std::size_t> match;
  std::size_t common = 0;
  // The conversation boundary (Clear's draft-schedule reset): a prompt that
  // extends this branch's history continues its conversation, whether or not
  // its state is reused; any other starts a new one.
  const Conversation conversation =
      !fresh && !branch.history_.empty() &&
              CommonPrefix(branch.history_, tokens) == branch.history_.size()
          ? Conversation::kContinues
          : Conversation::kNew;
  if (branch_usable) {
    std::erase_if(branch.turn_checkpoints_, [&](const TurnCheckpoint& checkpoint) {
      return now - checkpoint.boundary.created >= retention_;
    });
    common = CommonPrefix(branch.history_, tokens);
    // A media prompt reuses no prefix that ends inside one of its
    // bidirectional spans (only a media-key collision, or a digest reused
    // for other rows, makes one): the prefix stops at the span's start, so
    // the span is recomputed whole. The live history can't be cut there,
    // so a turn checkpoint at or before it is reused, else nothing.
    if (prompt != nullptr) common = prompt->MediaSafePrefix(static_cast<std::uint32_t>(common));
    live = !branch.history_.empty() && common == branch.history_.size() &&
           (common < tokens.size() || (resume && common == tokens.size()));
    if (!live) {
      std::vector<TurnBoundary> boundaries;
      boundaries.reserve(branch.turn_checkpoints_.size());
      for (const TurnCheckpoint& checkpoint : branch.turn_checkpoints_) {
        boundaries.push_back(checkpoint.boundary);
      }
      match = MatchingTurnBoundary(boundaries, common, tokens.size(), now, retention_);
    }
  }

  if (live) {
    if (bool refused = false; SpilledFor(branch)) {
      if (auto restored = RestoreSpilled(branch, refused); !restored) {
        if (refused) {
          return restored;
        }
        Say(
            std::format("{}: a spilled conversation of {} tokens was not restored ({}): the "
                        "prompt is prefilled from its start",
                        name(), branch.history_.size(), restored.error()));
        return Clear(branch, prompt, Conversation::kContinues);
      }
    }
    reused = static_cast<std::uint32_t>(common);
    branch.last_reuse_ = "live history";
    branch.history_used_ = now;
    return {};
  }

  if (match) {
    if (bool refused = false; SpilledFor(branch)) {
      if (auto restored = RestoreSpilled(branch, refused); !restored) {
        if (refused) {
          return restored;
        }
        Say(
            std::format("{}: a spilled conversation of {} tokens was not restored ({}): the "
                        "prompt is prefilled from its start",
                        name(), branch.history_.size(), restored.error()));
        return Clear(branch, prompt, Conversation::kContinues);
      }
    }
    TurnCheckpoint& checkpoint = branch.turn_checkpoints_[*match];
    const auto position = static_cast<std::uint32_t>(checkpoint.boundary.position);
    const auto restored_cursor = checkpoint.cursor;
    const auto restored_decoding = checkpoint.decoding;
    const auto restored_taps = checkpoint.taps;
    if (auto settled = SettleFor(branch); !settled) {
      Forget(branch, prompt);
      return settled;
    }
    const engine::CheckpointFile::Continue progress =
        go_on ? engine::CheckpointFile::Continue([&]() { return go_on(0); })
              : engine::CheckpointFile::Continue{};
    auto restored = checkpoint.file.Restore(
        *node_,
        [&]() {
          return PreparePositionRestoreFor(branch, position, restored_cursor, checkpoint.footprint,
                                           checkpoint.layout, /*full_footprint=*/false,
                                           /*mutable_ranges=*/true);
        },
        [&](void* host, std::span<const engine::LiveState::Range> page,
            engine::LiveState::CopyRetirement* retirement, const std::function<void()>& meanwhile) {
          return CopyCheckpointStateFor(branch, host, page, false, retirement, meanwhile);
        },
        progress);
    if (!restored) {
      if (StateRefusedFor(branch) && StateUsableFor(branch)) return Error(restored.error().detail);
      if (restored.error().cancelled) {
        stopped = true;
        return restored.error().invalid_state ? Clear(branch, prompt, Conversation::kContinues)
                                              : Status{};
      }
      Say(
          std::format("{}: the turn checkpoint at {} tokens was not restored ({}): the prompt is "
                      "prefilled from its start",
                      name(), position, restored.error().detail));
      return Clear(branch, prompt, Conversation::kContinues);
    }
    if (auto completed = CompletePositionRestoreFor(branch, position); !completed) {
      Forget(branch, prompt);
      return completed;
    }
    PublishCrossHistory(branch);
    DropHistoryIndex(branch);
    branch.history_.resize(position);
    branch.cross_published_len_ = std::min(branch.cross_published_len_, branch.history_.size());
    RestoreTurnDecodingStateFor(branch, restored_decoding);
    if (restored_taps.stages != 0)
      std::ignore = runner_->RestoreTapRows(Slot(branch), restored_taps);
    std::erase_if(branch.turn_checkpoints_,
                  [&](const TurnCheckpoint& c) { return c.boundary.position > position; });
    reused = static_cast<std::uint32_t>(position);
    branch.last_reuse_ = "turn checkpoint";
    branch.needs_clear_ = false;
    branch.history_used_ = now;
    return {};
  }

  if (!shared_prefix_checkpoints_.empty()) {
    ExpireSharedPrefixCheckpoints(now);
  }
  // A side-caller model's tokens (a talker's codebook 0) identify no prefix:
  // its live history alone is reused (Branch::BeginSideStep), never a
  // shared checkpoint or a peer's pages over the same tokens.
  if (!fresh && !turnless_ && !shared_prefix_checkpoints_.empty() && tokens.size() > 1) {
    auto hit = prefix_index_.LookupLongest(PrefixDomainFor(), tokens, now, retention_);
    if (hit) {
      auto it = std::ranges::find_if(
          shared_prefix_checkpoints_,
          [&](const SharedPrefixCheckpoint& c) { return c.handle == hit->handle; });
      if (it != shared_prefix_checkpoints_.end()) {
        const std::uint64_t target_handle = hit->handle;
        const auto position = static_cast<std::uint32_t>(it->key.token_count);
        if (position < tokens.size() &&
            (prompt == nullptr || prompt->MediaSafePrefix(position) == position) &&
            it->layout == KeptLayout() && it->tokens.size() == position &&
            CommonPrefix(it->tokens, tokens) == position) {
          ++it->active_transfers;
          auto ticket = prefix_transfers_.Acquire(it->key.endpoint_digest);
          std::optional<std::uint32_t> leader_slot{};
          bool joined_follower = false;
          if (!ticket.is_leader) {
            joined_follower = true;
            const bool joined_ok = prefix_transfers_.Join(ticket.ticket_id, &leader_slot);
            if (!joined_ok) {
              auto cur = std::ranges::find_if(
                  shared_prefix_checkpoints_,
                  [&](const SharedPrefixCheckpoint& x) { return x.handle == target_handle; });
              if (cur != shared_prefix_checkpoints_.end() && cur->active_transfers > 0) {
                --cur->active_transfers;
              }
              return Clear(branch, prompt, conversation);
            }
          }
          const std::uint32_t my_slot = Slot(branch);
          Llm& self = *this;
          struct TransferGuard {
            Llm& model;
            SharedPrefixTransfers& transfers;
            std::uint64_t ticket_id;
            std::uint64_t handle;
            std::uint32_t slot;
            bool is_leader;
            bool joined_follower;
            bool ok = false;
            TransferGuard(Llm& m, SharedPrefixTransfers& t, std::uint64_t tid, std::uint64_t h,
                          std::uint32_t s, bool leader, bool follower)
                : model(m),
                  transfers(t),
                  ticket_id(tid),
                  handle(h),
                  slot(s),
                  is_leader(leader),
                  joined_follower(follower) {}
            TransferGuard(const TransferGuard&) = delete;
            TransferGuard& operator=(const TransferGuard&) = delete;
            TransferGuard(TransferGuard&&) = delete;
            TransferGuard& operator=(TransferGuard&&) = delete;
            ~TransferGuard() {
              if (is_leader) {
                if (ok) {
                  transfers.Complete(ticket_id, true, slot);
                } else {
                  transfers.Fail(ticket_id);
                  model.RebuildPrefixIndex();
                }
              } else if (joined_follower) {
                transfers.ReleaseFollower(ticket_id);
              }
              auto cur = std::ranges::find_if(
                  model.shared_prefix_checkpoints_,
                  [&](const SharedPrefixCheckpoint& x) { return x.handle == handle; });
              if (cur != model.shared_prefix_checkpoints_.end() && cur->active_transfers > 0) {
                --cur->active_transfers;
              }
            }
          } guard{self,    prefix_transfers_, ticket.ticket_id, target_handle,
                  my_slot, ticket.is_leader,  joined_follower};

          auto cur_it = std::ranges::find_if(
              shared_prefix_checkpoints_,
              [&](const SharedPrefixCheckpoint& x) { return x.handle == target_handle; });
          if (cur_it == shared_prefix_checkpoints_.end()) {
            return Clear(branch, prompt, conversation);
          }
          SharedPrefixCheckpoint& c = *cur_it;

          // If a follower is on the same slot that the leader already restored,
          // share the restored state directly without redundant device/disk work.
          if (!ticket.is_leader && leader_slot.has_value() && *leader_slot == my_slot &&
              !branch.needs_clear_ && StateUsableFor(branch) && !SpilledFor(branch) &&
              CursorFor(branch) == position && branch.history_.size() == position &&
              CommonPrefix(branch.history_, c.tokens) == position) {
            c.last_used = now;
            c.reuses = hit->reuses;
            reused = position;
            branch.last_reuse_ = "shared prefix";
            branch.history_used_ = now;
            return {};
          }

          if (auto r = Clear(branch, prompt, conversation); !r) {
            return r;
          }

          if (!ReserveTokens(branch, branch.history_, branch.history_charge_, position)) {
            return Clear(branch, prompt, conversation);
          }

          if (auto settled = SettleFor(branch); !settled) {
            Forget(branch, prompt);
            return settled;
          }

          const engine::CheckpointFile::Continue progress =
              go_on ? engine::CheckpointFile::Continue([&]() { return go_on(0); })
                    : engine::CheckpointFile::Continue{};
          const auto restored_cursor = c.cursor;
          const auto restored_taps = c.taps;

          bool shared_from_leader = false;
          std::optional<std::uint32_t> source_slot{};
          if (!ticket.is_leader && leader_slot.has_value() && *leader_slot != my_slot &&
              *leader_slot < branch_count_) {
            source_slot = leader_slot;
          } else {
            for (std::uint32_t s = 0; s < branch_count_; ++s) {
              if (s == my_slot) continue;
              Branch& candidate = s == 0 ? default_branch_ : *extra_branches_[s - 1];
              if (BranchIdle(candidate) && !candidate.HeldByContinuation() &&
                  !candidate.needs_clear_ && StateUsableFor(candidate) && !SpilledFor(candidate) &&
                  CursorFor(candidate) == position && candidate.history_.size() == position &&
                  CommonPrefix(candidate.history_, c.tokens) == position) {
                source_slot = s;
                break;
              }
            }
          }
          if (source_slot.has_value() && *source_slot != my_slot && *source_slot < branch_count_) {
            Branch& leader_branch =
                *source_slot == 0 ? default_branch_ : *extra_branches_[*source_slot - 1];
            struct PeerSelectionGuard {
              engine::ModelRunner* runner = nullptr;
              engine::PagedNode* node = nullptr;
              std::uint32_t stream = 0;
              std::vector<std::uint32_t> original_slots;
              bool changed = false;
              bool refreshed = false;
              bool ok = false;
              PeerSelectionGuard(engine::ModelRunner* r, engine::PagedNode* n, std::uint32_t s_id,
                                 std::uint32_t count, std::uint32_t peer_slot)
                  : runner(r), node(n), stream(s_id) {
                if (runner == nullptr) return;
                const engine::SlotMask active_mask = runner->slots().active();
                if ((active_mask & (engine::SlotMask{1} << peer_slot)) != 0) {
                  ok = true;
                  return;
                }
                std::vector<std::uint32_t> with_peer;
                for (std::uint32_t s = 0; s < count; ++s) {
                  if ((active_mask & (engine::SlotMask{1} << s)) != 0) {
                    original_slots.push_back(s);
                    with_peer.push_back(s);
                  }
                }
                with_peer.push_back(peer_slot);
                if (runner->slots().SelectSlots(with_peer)) {
                  if (node != nullptr && node->InRequest(stream)) {
                    if (node->TryRefreshRequest(stream, runner->slots().execution())) {
                      refreshed = true;
                      changed = true;
                      ok = true;
                    } else {
                      std::ignore = runner->slots().SelectSlots(original_slots);
                    }
                  } else {
                    changed = true;
                    ok = true;
                  }
                }
              }
              PeerSelectionGuard(const PeerSelectionGuard&) = delete;
              PeerSelectionGuard& operator=(const PeerSelectionGuard&) = delete;
              PeerSelectionGuard(PeerSelectionGuard&&) = delete;
              PeerSelectionGuard& operator=(PeerSelectionGuard&&) = delete;
              ~PeerSelectionGuard() {
                if (changed && runner != nullptr) {
                  std::ignore = runner->slots().SelectSlots(original_slots);
                  if (refreshed && node != nullptr && node->InRequest(stream)) {
                    std::ignore = node->TryRefreshRequest(stream, runner->slots().execution());
                  }
                }
              }
            } peer_selection{runner_ ? &*runner_ : nullptr, node_, paged().stream(), branch_count_,
                             *source_slot};
            if (peer_selection.ok && BranchIdle(leader_branch) &&
                !leader_branch.HeldByContinuation() && !leader_branch.needs_clear_ &&
                StateUsableFor(leader_branch) && !SpilledFor(leader_branch) &&
                SettleFor(leader_branch) && CursorFor(leader_branch) == position &&
                leader_branch.history_.size() == position &&
                CommonPrefix(leader_branch.history_, c.tokens) == position) {
              const std::uint64_t kStagingBytes = engine::CheckpointStagingBytes();
              struct SlotCopyStaging {
                engine::PagedNode& node;
                void* base = nullptr;
                bool reserved = false;
                bool proven = true;
                explicit SlotCopyStaging(engine::PagedNode& n, std::uint64_t bytes) : node(n) {
                  if (void* taken = node.TakeStaging(bytes); taken != nullptr) {
                    base = taken;
                    reserved = true;
                  } else {
                    std::vector<catalog::ExtentId> extents;
                    if (auto pinned = node.Pinned(bytes, engine::kShared, extents); pinned) {
                      base = *pinned;
                    }
                  }
                }
                SlotCopyStaging(const SlotCopyStaging&) = delete;
                SlotCopyStaging& operator=(const SlotCopyStaging&) = delete;
                SlotCopyStaging(SlotCopyStaging&&) = delete;
                SlotCopyStaging& operator=(SlotCopyStaging&&) = delete;
                ~SlotCopyStaging() {
                  if (base == nullptr) return;
                  if (reserved) {
                    node.ReturnStaging(base, proven);
                  } else if (!proven || !node.FreePinned(base)) {
                    node.KeepPinned(base);
                  }
                }
              } staging_guard{*node_, kStagingBytes};
              void* staging_base = staging_guard.base;
              if (staging_base != nullptr) {
                if (auto prep = PreparePositionRestoreFor(branch, position, restored_cursor,
                                                          c.footprint, c.layout,
                                                          /*full_footprint=*/true);
                    prep) {
                  bool copy_ok = true;
                  for (const auto& page : c.footprint) {
                    if (page.bytes == 0) {
                      copy_ok = false;
                      break;
                    }
                    std::uint64_t sub_off = 0;
                    while (sub_off < page.bytes) {
                      if (go_on && !go_on(0)) {
                        copy_ok = false;
                        break;
                      }
                      const std::uint64_t chunk_bytes =
                          std::min<std::uint64_t>(kStagingBytes, page.bytes - sub_off);
                      const engine::LiveState::Range chunk{
                          .region = page.region,
                          .offset = page.offset + sub_off,
                          .bytes = chunk_bytes,
                      };
                      auto ret = engine::LiveState::CopyRetirement::kProven;
                      if (!CopyCheckpointStateFor(leader_branch, staging_base, std::span(&chunk, 1),
                                                  /*to_host=*/true, &ret)) {
                        if (ret == engine::LiveState::CopyRetirement::kUnproven)
                          staging_guard.proven = false;
                        copy_ok = false;
                        break;
                      }
                      ret = engine::LiveState::CopyRetirement::kProven;
                      if (!CopyCheckpointStateFor(branch, staging_base, std::span(&chunk, 1),
                                                  /*to_host=*/false, &ret)) {
                        if (ret == engine::LiveState::CopyRetirement::kUnproven)
                          staging_guard.proven = false;
                        copy_ok = false;
                        break;
                      }
                      sub_off += chunk_bytes;
                    }
                    if (!copy_ok) break;
                  }
                  if (copy_ok && CompletePositionRestoreFor(branch, position)) {
                    shared_from_leader = true;
                  } else {
                    std::ignore = Clear(branch, prompt, conversation);
                    if (!ReserveTokens(branch, branch.history_, branch.history_charge_, position) ||
                        !SettleFor(branch)) {
                      return Clear(branch, prompt, conversation);
                    }
                  }
                } else if (StateRefusedFor(branch) && StateUsableFor(branch)) {
                  return Error(prep.error());
                }
              }
            }
          }

          if (!shared_from_leader) {
            auto restored = c.file.Restore(
                *node_,
                [&]() {
                  return PreparePositionRestoreFor(branch, position, restored_cursor, c.footprint,
                                                   c.layout, /*full_footprint=*/true);
                },
                [&](void* host, std::span<const engine::LiveState::Range> page,
                    engine::LiveState::CopyRetirement* retirement,
                    const std::function<void()>& meanwhile) {
                  return CopyCheckpointStateFor(branch, host, page, false, retirement, meanwhile);
                },
                progress);
            if (!restored) {
              if (StateRefusedFor(branch) && StateUsableFor(branch))
                return Error(restored.error().detail);
              if (restored.error().cancelled) {
                stopped = true;
                return restored.error().invalid_state ? Clear(branch, prompt, conversation)
                                                      : Status{};
              }
              Say(std::format(
                  "{}: the shared prefix checkpoint at {} tokens was not restored ({}): "
                  "the prompt is prefilled from its start",
                  name(), position, restored.error().detail));
              return Clear(branch, prompt, conversation);
            }
            if (auto completed = CompletePositionRestoreFor(branch, position); !completed) {
              Forget(branch, prompt);
              return completed;
            }
          }
          c.last_used = now;
          c.reuses = hit->reuses;
          PublishCrossHistory(branch);
          DropHistoryIndex(branch);
          branch.history_.assign(c.tokens.begin(), c.tokens.end());
          branch.cross_published_len_ = 0;
          branch.conv_id_ = NextCrossHistoryConvId();
          // The branch's adaptive draft depth stays as its Clear left it
          // (the default), as for an uncached prefill: another request's
          // acceptance statistics are not carried over (D-055, 2026-11-13).
          if (restored_taps.stages != 0 && position == tokens.size())
            std::ignore = runner_->RestoreTapRows(Slot(branch), restored_taps);
          branch.turn_checkpoints_.clear();
          reused = position;
          branch.last_reuse_ = "shared prefix";
          branch.needs_clear_ = false;
          branch.history_used_ = now;
          if (ticket.is_leader) guard.ok = true;
          return {};
        }
      }
      RebuildPrefixIndex();
    }
  }

  // Copy-on-fork: if an idle resident peer branch holds a prefix of this
  // request's prompt, copy its live KV and recurrent state pages into this
  // branch's slot so the forked turn skips re-prefilling the shared prefix.
  if (!fresh && !turnless_ && tokens.size() > 1 && branch_count_ > 1) {
    const std::uint32_t my_slot = Slot(branch);
    std::optional<std::uint32_t> best_slot{};
    std::size_t best_len = 0;
    for (std::uint32_t s = 0; s < branch_count_; ++s) {
      if (s == my_slot) continue;
      const Branch& candidate = s == 0 ? default_branch_ : *extra_branches_[s - 1];
      const bool peer_expired =
          !candidate.HeldByContinuation() && now - candidate.history_used_.at >= retention_;
      if (BranchIdle(candidate) && !candidate.needs_clear_ && StateUsableFor(candidate) &&
          !SpilledFor(candidate) && !peer_expired && !candidate.history_.empty() &&
          candidate.history_.size() < tokens.size() && candidate.history_.size() > best_len &&
          CursorFor(candidate) == candidate.history_.size() &&
          CommonPrefix(candidate.history_, tokens) == candidate.history_.size()) {
        best_slot = s;
        best_len = candidate.history_.size();
      }
    }
    if (best_slot.has_value()) {
      Branch& peer = *best_slot == 0 ? default_branch_ : *extra_branches_[*best_slot - 1];
      const auto position = static_cast<std::uint32_t>(best_len);
      struct PeerSelectionGuard {
        engine::ModelRunner* runner = nullptr;
        engine::PagedNode* node = nullptr;
        std::uint32_t stream = 0;
        std::vector<std::uint32_t> original_slots;
        bool changed = false;
        bool refreshed = false;
        bool ok = false;
        PeerSelectionGuard(engine::ModelRunner* r, engine::PagedNode* n, std::uint32_t s_id,
                           std::uint32_t count, std::uint32_t peer_slot)
            : runner(r), node(n), stream(s_id) {
          if (runner == nullptr) return;
          const engine::SlotMask active_mask = runner->slots().active();
          if ((active_mask & (engine::SlotMask{1} << peer_slot)) != 0) {
            ok = true;
            return;
          }
          std::vector<std::uint32_t> with_peer;
          for (std::uint32_t s = 0; s < count; ++s) {
            if ((active_mask & (engine::SlotMask{1} << s)) != 0) {
              original_slots.push_back(s);
              with_peer.push_back(s);
            }
          }
          with_peer.push_back(peer_slot);
          if (runner->slots().SelectSlots(with_peer)) {
            if (node != nullptr && node->InRequest(stream)) {
              if (node->TryRefreshRequest(stream, runner->slots().execution())) {
                refreshed = true;
                changed = true;
                ok = true;
              } else {
                std::ignore = runner->slots().SelectSlots(original_slots);
              }
            } else {
              changed = true;
              ok = true;
            }
          }
        }
        PeerSelectionGuard(const PeerSelectionGuard&) = delete;
        PeerSelectionGuard& operator=(const PeerSelectionGuard&) = delete;
        PeerSelectionGuard(PeerSelectionGuard&&) = delete;
        PeerSelectionGuard& operator=(PeerSelectionGuard&&) = delete;
        ~PeerSelectionGuard() {
          if (changed && runner != nullptr) {
            std::ignore = runner->slots().SelectSlots(original_slots);
            if (refreshed && node != nullptr && node->InRequest(stream)) {
              std::ignore = node->TryRefreshRequest(stream, runner->slots().execution());
            }
          }
        }
      } peer_selection{runner_ ? &*runner_ : nullptr, node_, paged().stream(), branch_count_,
                       *best_slot};
      if (peer_selection.ok && SettleFor(peer) && CursorFor(peer) == position &&
          peer.history_.size() == position) {
        if (auto r = Clear(branch, prompt, conversation); !r) {
          return r;
        }
        if (ReserveTokens(branch, branch.history_, branch.history_charge_, position) &&
            SettleFor(branch)) {
          const std::uint64_t kStagingBytes = engine::CheckpointStagingBytes();
          struct SlotCopyStaging {
            engine::PagedNode& node;
            void* base = nullptr;
            bool reserved = false;
            bool proven = true;
            explicit SlotCopyStaging(engine::PagedNode& n, std::uint64_t bytes) : node(n) {
              if (void* taken = node.TakeStaging(bytes); taken != nullptr) {
                base = taken;
                reserved = true;
              } else {
                std::vector<catalog::ExtentId> extents;
                if (auto pinned = node.Pinned(bytes, engine::kShared, extents); pinned) {
                  base = *pinned;
                }
              }
            }
            SlotCopyStaging(const SlotCopyStaging&) = delete;
            SlotCopyStaging& operator=(const SlotCopyStaging&) = delete;
            SlotCopyStaging(SlotCopyStaging&&) = delete;
            SlotCopyStaging& operator=(SlotCopyStaging&&) = delete;
            ~SlotCopyStaging() {
              if (base == nullptr) return;
              if (reserved) {
                node.ReturnStaging(base, proven);
              } else if (!proven || !node.FreePinned(base)) {
                node.KeepPinned(base);
              }
            }
          } staging_guard{*node_, kStagingBytes};
          void* staging_base = staging_guard.base;
          if (staging_base != nullptr) {
            const auto peer_footprint = UsedStateRangesFor(peer);
            const auto restored_cursor = CursorFor(peer);
            const auto restored_taps = runner_->SaveTapRows(Slot(peer));
            const auto layout = KeptLayout();
            if (PreparePositionRestoreFor(branch, position, restored_cursor, peer_footprint, layout,
                                          /*full_footprint=*/true)) {
              bool copy_ok = true;
              for (const auto& page : peer_footprint) {
                if (page.bytes == 0) {
                  copy_ok = false;
                  break;
                }
                std::uint64_t sub_off = 0;
                while (sub_off < page.bytes) {
                  if (go_on && !go_on(0)) {
                    copy_ok = false;
                    break;
                  }
                  const std::uint64_t chunk_bytes =
                      std::min<std::uint64_t>(kStagingBytes, page.bytes - sub_off);
                  const engine::LiveState::Range chunk{
                      .region = page.region,
                      .offset = page.offset + sub_off,
                      .bytes = chunk_bytes,
                  };
                  auto ret = engine::LiveState::CopyRetirement::kProven;
                  if (!CopyCheckpointStateFor(peer, staging_base, std::span(&chunk, 1),
                                              /*to_host=*/true, &ret)) {
                    if (ret == engine::LiveState::CopyRetirement::kUnproven)
                      staging_guard.proven = false;
                    copy_ok = false;
                    break;
                  }
                  ret = engine::LiveState::CopyRetirement::kProven;
                  if (!CopyCheckpointStateFor(branch, staging_base, std::span(&chunk, 1),
                                              /*to_host=*/false, &ret)) {
                    if (ret == engine::LiveState::CopyRetirement::kUnproven)
                      staging_guard.proven = false;
                    copy_ok = false;
                    break;
                  }
                  sub_off += chunk_bytes;
                }
                if (!copy_ok) break;
              }
              if (copy_ok && CompletePositionRestoreFor(branch, position)) {
                PublishCrossHistory(branch);
                DropHistoryIndex(branch);
                branch.history_.assign(peer.history_.begin(), peer.history_.end());
                branch.cross_published_len_ = 0;
                branch.conv_id_ = NextCrossHistoryConvId();
                // The draft schedule stays the branch's (Clear's), as for an
                // uncached prefill: the peer's statistics are its own.
                if (restored_taps.stages != 0 && position == tokens.size())
                  std::ignore = runner_->RestoreTapRows(Slot(branch), restored_taps);
                branch.turn_checkpoints_.clear();
                reused = position;
                branch.last_reuse_ = "peer pages";
                branch.needs_clear_ = false;
                branch.history_used_ = now;
                return {};
              }
            }
          }
        }
      }
    }
  }

  return Clear(branch, prompt, conversation);
}

Status Llm::CaptureSharedPrefixCheckpoint(Branch& branch, const PrefillGoOn& go_on, bool& stopped,
                                          const PromptSession* prompt) {
  if (branch.history_.empty()) {
    return {};
  }
  const std::size_t position = branch.history_.size();
  if (runner_) {
    for (std::size_t s = 0; s < runner_->slots().stages(); ++s) {
      const auto& layout = runner_->slots().layout(s);
      for (const auto& item : layout.items) {
        if (item.contract.block_ratio > 1 && (position % item.contract.block_ratio) != 0) {
          return {};
        }
      }
    }
  }
  if (HasSharedPrefixCheckpoint(branch.history_)) {
    return {};
  }
  if (!turn_checkpoints_ || !prefix_checkpoints_) {
    return {};
  }
  if (auto settled = SettleFor(branch); !settled) {
    return settled;
  }
  auto ranges = FullCheckpointRangesFor(branch, static_cast<std::uint32_t>(position));
  if (!ranges) {
    return std::unexpected(ranges.error());
  }
  std::uint64_t file_bytes = 0;
  for (const auto& range : *ranges) {
    constexpr auto alignment = kept::kFileAlignment;
    const auto most = std::numeric_limits<std::uint64_t>::max();
    if (range.bytes > most - (alignment - 1)) return {};
    const auto padded = (range.bytes + alignment - 1) / alignment * alignment;
    if (padded > most - file_bytes) return {};
    file_bytes += padded;
  }
  if (checkpoint_admission_) {
    (void)ExpireSharedPrefixCheckpoints(Clock::now());
    while (!checkpoint_admission_(file_bytes)) {
      if (DropOldestSharedPrefixCheckpoint() == 0) {
        return {};
      }
    }
  }
  base::Check(shared_prefix_capture_bytes_ == 0,
              "a shared prefix checkpoint capture is already under way");
  struct CaptureCapacity {
    std::uint64_t& bytes;
    explicit CaptureCapacity(std::uint64_t& b) : bytes(b) {}
    CaptureCapacity(const CaptureCapacity&) = delete;
    CaptureCapacity& operator=(const CaptureCapacity&) = delete;
    CaptureCapacity(CaptureCapacity&&) = delete;
    CaptureCapacity& operator=(CaptureCapacity&&) = delete;
    ~CaptureCapacity() { bytes = 0; }
  } capacity{shared_prefix_capture_bytes_};
  capacity.bytes = file_bytes;

  MemoryCharge tokens_charge;
  std::vector<std::int32_t> tokens;
  if (!ReserveTokens(branch, tokens, tokens_charge, position)) {
    return {};
  }
  tokens.assign(branch.history_.begin(), branch.history_.end());

  const engine::CheckpointFile::Continue progress =
      go_on ? engine::CheckpointFile::Continue([&]() { return go_on(0); })
            : engine::CheckpointFile::Continue{};
  const engine::CheckpointFile::Place place{
      .directory = checkpoint_directory_, .dir = -1, .name = {}};
  auto file = engine::CheckpointFile::CaptureWriteBehind(
      *node_, place, *ranges,
      [&](void* host, std::span<const engine::LiveState::Range> page,
          engine::LiveState::CopyRetirement* retirement, const std::function<void()>& meanwhile) {
        return CopyCheckpointStateFor(branch, host, page, true, retirement, meanwhile);
      },
      progress);
  if (!file) {
    ReleaseTokens(tokens, tokens_charge);
    if (file.error().invalid_state) {
      Forget(branch, prompt);
      return Error("saving a shared prefix checkpoint: " + file.error().detail);
    }
    stopped = file.error().cancelled;
    if (!stopped) {
      Say(std::format("{}: a shared prefix checkpoint at {} tokens was not saved: {}", name(),
                      position, file.error().detail));
    }
    return {};
  }
  const auto now = Clock::now();
  PrefixDomain domain = PrefixDomainFor();
  PrefixEndpointKey key = ComputePrefixEndpointKey(domain, tokens, position);
  const std::uint64_t handle = next_shared_prefix_handle_++;
  SharedPrefixCheckpoint cp{
      .handle = handle,
      .key = key,
      .tokens_charge = std::move(tokens_charge),
      .tokens = std::move(tokens),
      .file = std::move(*file),
      .footprint = UsedStateRangesFor(branch),
      .cursor = CursorFor(branch),
      .layout = KeptLayout(),
      .taps = runner_->SaveTapRows(Slot(branch)),
      .created = now,
      .last_used = now,
      .reuses = 0,
  };
  shared_prefix_checkpoints_.push_back(std::move(cp));
  prefix_index_.Insert(key, handle, now, now, 0);
  capacity.bytes = 0;
  return {};
}

std::uint64_t Llm::shared_prefix_checkpoint_bytes(bool held_only) const {
  std::uint64_t bytes = shared_prefix_capture_bytes_;
  for (const auto& cp : shared_prefix_checkpoints_) {
    if (held_only && cp.active_transfers == 0) continue;
    const auto file_bytes = cp.file.file_bytes();
    if (file_bytes > std::numeric_limits<std::uint64_t>::max() - bytes)
      return std::numeric_limits<std::uint64_t>::max();
    bytes += file_bytes;
  }
  return bytes;
}

std::uint64_t Llm::shared_prefix_reuses() const {
  std::uint64_t total = 0;
  for (const auto& cp : shared_prefix_checkpoints_) {
    total += cp.reuses;
  }
  return total;
}

std::size_t Llm::ReusableSharedPrefix(std::span<const std::int32_t> tokens) const {
  if (turnless_ || tokens.size() <= 1 || shared_prefix_checkpoints_.empty()) return 0;
  const auto now = Clock::now();
  if (const auto hit = prefix_index_.FindLongest(PrefixDomainFor(), tokens, now, retention_)) {
    const auto it = std::ranges::find_if(
        shared_prefix_checkpoints_,
        [&](const SharedPrefixCheckpoint& cp) { return cp.handle == hit->handle; });
    if (it != shared_prefix_checkpoints_.end() && now >= it->last_used &&
        now - it->last_used < retention_ && it->layout == KeptLayout() &&
        it->tokens.size() < tokens.size() &&
        CommonPrefix(it->tokens, tokens) == it->tokens.size()) {
      return it->tokens.size();
    }
  }
  return 0;
}

bool Llm::HasSharedPrefixCheckpoint(std::span<const std::int32_t> prefix) const {
  if (prefix.empty() || shared_prefix_checkpoints_.empty()) return false;
  const auto now = Clock::now();
  const PrefixEndpointKey key = ComputePrefixEndpointKey(PrefixDomainFor(), prefix, prefix.size());
  if (const auto handle = prefix_index_.FindExact(key, now, retention_)) {
    const auto it = std::ranges::find_if(
        shared_prefix_checkpoints_,
        [&](const SharedPrefixCheckpoint& cp) { return cp.handle == *handle; });
    if (it != shared_prefix_checkpoints_.end() && now >= it->last_used &&
        now - it->last_used < retention_ && it->layout == KeptLayout() &&
        it->tokens.size() == prefix.size() && CommonPrefix(it->tokens, prefix) == prefix.size()) {
      return true;
    }
  }
  return false;
}

PrefixDomain Llm::PrefixDomainFor() const {
  return PrefixDomain{
      .artifact_id = entry_.artifact.value_or(name_),
      .plan_id = KeptLayout(),
      .conditioning = {},
  };
}

void Llm::RebuildPrefixIndex() const {
  prefix_index_.Clear();
  for (const auto& cp : shared_prefix_checkpoints_) {
    prefix_index_.Insert(cp.key, cp.handle, cp.created, cp.last_used, cp.reuses);
  }
}

std::size_t Llm::ExpireSharedPrefixCheckpoints(Clock::time_point now) {
  std::size_t expired = 0;
  for (auto it = shared_prefix_checkpoints_.begin(); it != shared_prefix_checkpoints_.end();) {
    if (it->active_transfers == 0 && (now < it->last_used || now - it->last_used >= retention_)) {
      ReleaseTokens(it->tokens, it->tokens_charge);
      it = shared_prefix_checkpoints_.erase(it);
      ++expired;
    } else {
      ++it;
    }
  }
  if (expired != 0) {
    RebuildPrefixIndex();
  }
  return expired;
}

std::optional<Clock::time_point> Llm::OldestSharedPrefixCheckpoint() const {
  if (shared_prefix_checkpoints_.empty()) {
    return std::nullopt;
  }
  std::optional<Clock::time_point> oldest{};
  for (const auto& c : shared_prefix_checkpoints_) {
    if (c.active_transfers == 0 && (!oldest.has_value() || c.last_used < *oldest)) {
      oldest = c.last_used;
    }
  }
  return oldest;
}

std::uint64_t Llm::DropOldestSharedPrefixCheckpoint() {
  if (shared_prefix_checkpoints_.empty()) {
    return 0;
  }
  auto oldest = shared_prefix_checkpoints_.end();
  for (auto it = shared_prefix_checkpoints_.begin(); it != shared_prefix_checkpoints_.end(); ++it) {
    if (it->active_transfers == 0 &&
        (oldest == shared_prefix_checkpoints_.end() || it->last_used < oldest->last_used)) {
      oldest = it;
    }
  }
  if (oldest == shared_prefix_checkpoints_.end()) {
    return 0;
  }
  const std::uint64_t bytes = oldest->file.file_bytes();
  ReleaseTokens(oldest->tokens, oldest->tokens_charge);
  shared_prefix_checkpoints_.erase(oldest);
  RebuildPrefixIndex();
  return bytes;
}

Status Llm::SaveState(Branch& branch, void* host) {
  // A diagnostic snapshot holds no rotary map: a conversation placed by
  // media grids (M-RoPE) is refused rather than restored misplaced.
  if (!branch.rotary_.empty())
    return Error("a snapshot of a conversation with media grids is not implemented");
  auto identity = ExecutionIdentity();
  if (!identity) return Error(identity.error());
  if (*identity) return Error("this source requires an opaque snapshot capture");
  CheckIdleGeneration(branch);
  const HistoryFundingGuard funding(branch.funding_history_);
  if (!ReserveTokens(branch, branch.saved_history_, branch.saved_history_charge_,
                     branch.history_.size())) {
    return Error("native snapshot history exceeds the execution budget");
  }
  branch.saved_valid_ = false;
  if (auto r = SettleFor(branch); !r) {
    branch.InvalidateStateSnapshot();
    return r;
  }
  auto ranges = UsedStateRangesFor(branch);
  if (auto r = SaveUsedStateFor(branch, host, ranges); !r) {
    branch.InvalidateStateSnapshot();
    return r;
  }
  branch.saved_ranges_ = std::move(ranges);
  branch.saved_history_ = branch.history_;
  if (branch.saved_history_.empty()) {
    ReleaseTokens(branch.saved_history_, branch.saved_history_charge_);
  }
  branch.saved_cursor_ = CursorFor(branch);
  branch.saved_taps_ = runner_->SaveTapRows(Slot(branch));
  branch.saved_score_rows_ = branch.score_rows_;
  SaveDecodingStateFor(branch);
  branch.saved_valid_ = true;
  return {};
}

Status Llm::RestoreState(Branch& branch, void* host) {
  auto identity = ExecutionIdentity();
  if (!identity) return Error(identity.error());
  if (*identity) return Error("this source requires an authenticated snapshot capability");
  CheckIdleGeneration(branch);
  const HistoryFundingGuard funding(branch.funding_history_);
  if (!branch.saved_valid_) {
    return Error("no completed conversation snapshot to restore");
  }
  if (host == nullptr && !branch.saved_ranges_.empty()) {
    return Error("the conversation snapshot has no source buffer");
  }
  if (!ReserveTokens(branch, branch.history_, branch.history_charge_,
                     branch.saved_history_.size())) {
    return Error("native restored history exceeds the execution budget");
  }
  Unkeep(branch);
  if (auto r = SettleFor(branch); !r) {
    return r;
  }
  if (auto r = RestoreSnapshotFor(branch, host, branch.saved_ranges_, branch.saved_cursor_,
                                  KeptLayout());
      !r) {
    if (StateRefusedFor(branch) && StateUsableFor(branch)) return r;
    branch.needs_clear_ = true;
    ReleaseHistory(branch);
    return r;
  }
  DropHistoryIndex(branch);
  branch.history_ = branch.saved_history_;
  branch.ReleaseRotary();  // the snapshot's conversation had none
  branch.score_rows_ = branch.saved_score_rows_;
  branch.turn_checkpoints_.clear();  // a full diagnostic restore may replace the branch
  branch.history_used_ = Clock::now();
  RestoreDecodingStateFor(branch);
  // As RestoreState from a SnapshotStore: the saved tap cells, described.
  if (branch.saved_taps_.stages != 0)
    std::ignore = runner_->RestoreTapRows(Slot(branch), branch.saved_taps_);
  branch.needs_clear_ = false;
  return {};
}

std::expected<StateSnapshot, std::string> Llm::Branch::CaptureState(SnapshotStore& store) {
  return model_.CaptureState(*this, store);
}

Status Llm::Branch::RestoreState(SnapshotStore& store, const StateSnapshot& snapshot) {
  return model_.RestoreState(*this, store, snapshot);
}

std::expected<StateSnapshot, std::string> Llm::CaptureState(Branch& branch, SnapshotStore& store) {
  // As SaveState: no rotary map is captured, so none is refused silently.
  if (!branch.rotary_.empty())
    return std::unexpected("a snapshot of a conversation with media grids is not implemented");
  auto identity = ExecutionIdentity();
  if (!identity) return std::unexpected(identity.error());
  if (auto checked = store.CheckNode(node_); !checked) return std::unexpected(checked.error());
  CheckIdleGeneration(branch);
  const HistoryFundingGuard funding(branch.funding_history_);
  // Opaque captures never allocate branch.saved_history_: the single
  // snapshot allocation funds history and all other captured metadata.
  if (auto settled = SettleFor(branch); !settled) return std::unexpected(settled.error());
  const auto ranges = UsedStateRangesFor(branch);
  if (branch.history_.size() > std::numeric_limits<std::uint32_t>::max()) {
    return std::unexpected("the snapshot history exceeds its position representation");
  }
  if (auto metadata = CheckCheckpointMetadataFor(
          branch, static_cast<std::uint32_t>(branch.history_.size()), CursorFor(branch), ranges);
      !metadata) {
    return std::unexpected(metadata.error());
  }
  if (auto prepared =
          store.Prepare(branch.snapshot_issuer_, *identity, KeptLayout(), CursorFor(branch), ranges,
                        branch.history_, TurnDecodingStateFor(branch));
      !prepared) {
    return std::unexpected(prepared.error());
  }
  auto retirement = engine::LiveState::CopyRetirement::kProven;
  if (auto saved = SaveUsedStateFor(branch, store.WriteAddress(), ranges, &retirement); !saved) {
    // A copy refused before it ran leaves the store's allocation its own,
    // unpublished; one whose end is unproven is the node's quarantine's.
    if (retirement == engine::LiveState::CopyRetirement::kUnproven)
      store.Unproven(runner_->stream());
    return std::unexpected(saved.error());
  }
  auto snapshot = store.Publish();
  snapshot.score_rows_ = branch.score_rows_;
  snapshot.taps_ = runner_->SaveTapRows(Slot(branch));
  return snapshot;
}

Status Llm::RestoreState(Branch& branch, SnapshotStore& store, const StateSnapshot& snapshot) {
  // All capability/issuer/identity checks precede funding, reads of payload,
  // owed-state settlement, kept-file mutation and any device submission.
  auto identity = ExecutionIdentity();
  if (!identity) return Error(identity.error());
  if (auto checked = store.CheckNode(node_); !checked) return checked;
  auto captured = store.Read(snapshot, branch.snapshot_issuer_, *identity, KeptLayout());
  if (!captured) return Error(captured.error());
  if (captured->history.size() > std::numeric_limits<std::uint32_t>::max()) {
    return Error("the captured history exceeds its position representation");
  }
  if (auto metadata =
          CheckCheckpointMetadataFor(branch, static_cast<std::uint32_t>(captured->history.size()),
                                     captured->cursor, captured->ranges);
      !metadata) {
    return metadata;
  }
  CheckIdleGeneration(branch);
  const HistoryFundingGuard funding(branch.funding_history_);
  if (!ReserveTokens(branch, branch.history_, branch.history_charge_, captured->history.size())) {
    return Error("native restored history exceeds the execution budget");
  }
  Unkeep(branch);
  if (auto settled = SettleFor(branch); !settled) return settled;
  auto retirement = engine::LiveState::CopyRetirement::kProven;
  if (auto restored = RestoreSnapshotFor(branch, captured->payload, captured->ranges,
                                         captured->cursor, captured->layout, &retirement);
      !restored) {
    if (StateRefusedFor(branch) && StateUsableFor(branch)) return restored;
    if (retirement == engine::LiveState::CopyRetirement::kUnproven)
      store.Unproven(runner_->stream());
    branch.needs_clear_ = true;
    ReleaseHistory(branch);
    return restored;
  }
  PublishCrossHistory(branch);
  DropHistoryIndex(branch);
  branch.history_.assign(captured->history.begin(), captured->history.end());
  branch.cross_published_len_ = 0;
  branch.conv_id_ = NextCrossHistoryConvId();
  branch.ReleaseRotary();  // the snapshot's conversation had none
  branch.score_rows_ = snapshot.score_rows_;
  branch.turn_checkpoints_.clear();
  branch.history_used_ = Clock::now();
  RestoreTurnDecodingStateFor(branch, captured->decoding);
  // The restored tap cells are the captured ones: the drafter catches up
  // from them as it would have at the capture (the swap table's exact
  // continuation). A refusal (another slot shape) leaves them forgotten,
  // which costs only draft acceptance.
  if (snapshot.taps_.stages != 0)
    std::ignore = runner_->RestoreTapRows(Slot(branch), snapshot.taps_);
  branch.needs_clear_ = false;
  return {};
}

std::expected<grammar::VocabularyAdapter, grammar::Error> Llm::GrammarVocabulary() const {
  {
    std::lock_guard<std::mutex> lock(grammar_vocab_mu_);
    if (auto cached = grammar::VocabularyAdapter::FromSharedImpl(grammar_vocab_.lock())) {
      return std::move(*cached);
    }
  }
  std::vector<tokenizer::TokenId> stop_ids(stops_.begin(), stops_.end());
  stop_ids.insert(stop_ids.end(), chat_stops_.begin(), chat_stops_.end());
  auto vocab = grammar::VocabularyAdapter::FromTokenizer(tokenizer(), stop_ids);
  if (!vocab) {
    return std::unexpected(std::move(vocab.error()));
  }
  {
    std::lock_guard<std::mutex> lock(grammar_vocab_mu_);
    if (auto cached = grammar::VocabularyAdapter::FromSharedImpl(grammar_vocab_.lock())) {
      return std::move(*cached);
    }
    grammar_vocab_ = vocab->impl();
  }
  return vocab;
}

}  // namespace llmp::runtime
