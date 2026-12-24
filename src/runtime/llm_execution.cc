// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <format>
#include <print>
#include <ranges>
#include <tuple>
#include <utility>

#include "base/check.h"
#include "engine/plan_account.h"
#include "engine/prompt_wave.h"
#include "engine/step_transaction.h"
#include "execution/acceptance_profile.h"
#include "execution/confidence_budget.h"
#include "execution/history_drafts.h"
#include "execution/sampling.h"
#include "model/state_contract.h"
#include "runtime/adaptive_draft_prior.h"
#include "runtime/model_settings.h"
#include "runtime/serving.h"
#include "runtime/serving_support.h"

namespace llmp::runtime {
namespace {

namespace en = llmp::engine;
namespace pl = llmp::planner;
using serving_support::Error;

std::int32_t Argmax(std::span<const float> row) {
  return static_cast<std::int32_t>(std::ranges::max_element(row) - row.begin());
}

}  // namespace

Llm::Llm(en::PagedNode& node, const config::ModelEntry& entry, const ModelSettings& settings,
         const config::RuntimeRoles& roles, int index, LlmBuild build, StartupReaderLoan reader)
    : chat_reader_(std::move(reader)),
      default_branch_(*this),
      node_ref_(node),
      entry_(entry),
      store_(roles.installed),
      spill_(roles.spill),
      state_dir_(roles.state),
      index_(index),
      build_(std::move(build)) {
  name_ = entry.name;
  settings_ = settings;
  node_ = &node;
  context_ = settings.context.value;
  tuning_device_fingerprint_ = CurrentDeviceFingerprint();
  if (!state_dir_.empty()) {
    if (const auto loaded = LoadRuntimeTuning(state_dir_, TuningKey())) {
      tuning_tracker_.Seed(*loaded);
      ApplyRuntimeTuning(settings_, *loaded);
    }
  }
  max_rows_ = std::max<std::uint32_t>(settings_.prefill_chunk.value, 1);
  configured_rows_ = settings_.prefill_chunk.value;
  checkpoint_directory_ = roles.spill;
  slots_ = std::clamp<std::uint32_t>(settings.max_slots.value, 1,
                                     static_cast<std::uint32_t>(kMaxBranches));
}

Llm::~Llm() {
  if (speculative_ && !adaptive_drafter_kind_.empty() && !state_dir_.empty()) {
    en::AdaptiveDraftPrior prior = adaptive_draft_prior_.value_or(en::AdaptiveDraftPrior{});
    bool folded = false;
    for (std::uint32_t slot = 0; slot < slots_; ++slot) {
      const en::AdaptiveDraftController* ctrl = nullptr;
      if (history_only_) {
        ctrl = &speculative_->ema_history(slot);
      } else if (!drafter_specs_.empty() && drafter_specs_.front().adaptive_ema) {
        ctrl = &speculative_->ema_draft(slot, 0);
      }
      if (ctrl != nullptr && ctrl->FoldIntoPrior(prior)) folded = true;
    }
    if (folded) {
      adaptive_draft_prior_ = prior;
      (void)SaveAdaptiveDraftPrior(
          state_dir_,
          {.model_id = entry_.artifact.value_or(name_), .drafter_kind = adaptive_drafter_kind_},
          prior);
    }
  }
  PersistRuntimeTuning();
  for (auto& c : shared_prefix_checkpoints_) {
    ReleaseTokens(c.tokens, c.tokens_charge);
  }
  shared_prefix_checkpoints_.clear();
  // These chat-owned payloads live in the base settings. Retire them before
  // member destruction returns the chat charge (the base dies last).
  // Empty assignment may retain string capacity; swaps transfer the buffers
  // into locals whose destruction precedes every member's destruction.
  ReasoningSettings retired;
  static_assert(noexcept(std::swap(settings_.reasoning_start, retired.start)));
  std::swap(settings_.reasoning_start, retired.start);
  std::swap(settings_.reasoning_end, retired.end);
}

Status Llm::Built() const {
  if (!runner_ || !composer_ || !plain_) return Error(name_ + " is not set up");
  if (auto identity = ExecutionIdentity(); !identity) return Error(identity.error());
  return {};
}

// ------------------------------------------------------------------ its life

en::PagedModel& Llm::paged() {
  base::Check(static_cast<bool>(runner_), "an engine-backed model's runner before its Setup");
  return *runner_;
}

Status Llm::Setup() {
  if (static_cast<bool>(runner_)) return Error(std::format("model {}: set up already", name_));
  if (!build_) return Error(std::format("model {}: no component pipeline builds it", name_));
  auto parts = build_(settings_);
  if (!parts) return Error(std::format("model {}: {}", name_, parts.error()));
  if (parts->logit_width == 0) return Error(std::format("model {}: its head has no logits", name_));
  // Its tokenizer and chat template, from its artifact (D-067): as its build
  // read them, which then bounded its device's greedy choices at the
  // tokenizer's vocabulary (RE-050), else read here; a model without one
  // (the tests') has no chat turns. Nor has a token stage whose rows take
  // the caller's side IDs (a speech talker: its runner builds its prompts),
  // which may keep a tokenizer without a chat template.
  const bool paired = parts->target_artifact && parts->target_artifact->partition().has_value();
  if (paired && !parts->target_artifact->cells().empty()) {
    cell_partition_ = *parts->target_artifact->partition();
    cell_index_ = base::ToHex(parts->target_artifact->index_digest());
  }
  const bool matches_target =
      parts->target_artifact && entry_.artifact &&
      (parts->target_artifact->id() == *entry_.artifact ||
       (paired && parts->target_artifact->content_digest() == *entry_.artifact));
  if (matches_target) artifact_content_ = parts->target_artifact->content_digest();
  turnless_ = parts->source && parts->source->SideRowsAreCallers(0);
  side_steps_ = turnless_ && parts->side_steps;
  if (parts->chat_assets) {
    auto used = AdoptChatAssets(std::move(*parts->chat_assets), entry_, parts->startup_cap);
    parts->chat_assets.reset();
    parts->chat_reader.reset();
    if (!used) return used;
  } else if (entry_.artifact) {
    std::shared_ptr<const artifact::Artifact> artifact;
    if (matches_target) {
      artifact = std::move(parts->target_artifact);
    } else {
      auto opened = OpenInstalled(store_, *entry_.artifact);
      if (!opened) return Error(opened.error());
      artifact = std::make_shared<const artifact::Artifact>(std::move(*opened));
      if (artifact_content_.empty()) artifact_content_ = artifact->content_digest();
    }
    if (auto used = UseChatAssets(*artifact, entry_, parts->startup_cap); !used) return used;
  }
  parts->target_artifact.reset();
  if (parts->choice_vocabulary != 0 &&
      (parts->choice_vocabulary >= parts->logit_width || tokenizer_ == nullptr ||
       tokenizer_->size() != parts->choice_vocabulary))
    return Error(std::format(
        "model {}: its head of {} rows chooses among {}, not among its "
        "tokenizer's {} tokens",
        name_, parts->logit_width, parts->choice_vocabulary, tokenizer_ ? tokenizer_->size() : 0));
  logit_width_ = parts->logit_width;
  InitCrossHistoryMetadata();
  if (const auto avail = platform::AvailableMemoryBytes()) {
    cross_history_pool().TrimToAvailableHostBytes(*avail);
  }
  choice_vocabulary_ = parts->choice_vocabulary;
  caps_ = parts->caps;
  prefill_ = parts->prefill;
  device_greedy_ = parts->device_greedy;
  device_sampling_ = !paired && parts->device_greedy && parts->device_sampling;
  device_verify_ = parts->device_verify;
  branch_depth_ = parts->branch_depth;
  if (branch_depth_) depth_cost_ratio_ = settings_.depth_cost_ratio.value;
  drafter_specs_ = parts->mode.drafters;
  wave_mode_ = parts->wave_mode;
  if (wave_mode_) {
    const RuntimeTuningRecord& tr = tuning_tracker_.record();
    for (std::size_t i = settings_.wave_costs_override_count;
         i < config::kMaxWaveCostWidths && i + 1 <= execution::AdaptiveWaveMode::kMaxWidth; ++i) {
      if (tr.wave_costs[i] > 0.0 &&
          tr.plain_wave_samples[i] >= RuntimeTuningTracker::kMinWaveSamples &&
          tr.verify_wave_samples[i] >= RuntimeTuningTracker::kMinWaveSamples) {
        wave_mode_->Calibrate(static_cast<std::uint32_t>(i + 1), tr.wave_costs[i], false, false,
                              true);
      }
    }
  }
  // A recorded (or configured) steady greedy plain wave's time: probes are
  // charged from the service's first, before its own plain waves are timed.
  plain_wave_seconds_ = {};
  for (std::size_t i = 0;
       i < settings_.plain_wave_ms.value.size() && i + 1 < plain_wave_seconds_[0].size(); ++i)
    plain_wave_seconds_[0][i + 1] = settings_.plain_wave_ms.value[i] / 1000;
  if (branch_depth_ > 7 || (branch_depth_ && drafter_specs_.size() > 1))
    return Error("a conversation-owned depth requires exactly one drafter");
  architecture_ = parts->architecture;
  chat_ = std::move(parts->chat);
  keep_ = std::move(parts->keep);
  startup_host_bytes_ = parts->startup_host_bytes;
  execution_metadata_ = std::move(parts->execution_metadata);
  // Control tokens that end a chat reply (a channel the slice does not
  // parse), where the tokenizer has them.
  chat_stops_.clear();
  if (tokenizer_ != nullptr) {
    for (const std::string& text : chat_.stops) {
      if (const auto token = tokenizer_->Find(text)) chat_stops_.push_back(*token);
    }
  }
  en::SlotLifecycleOptions& slots = parts->config.slots;
  slots.model = name_;
  slots.slots = slots_;
  if (slots.spill_directory.empty()) slots.spill_directory = spill_;
  // Named files kept across a restart once the server says where (D-105:
  // set before Register), else unnamed ones.
  slots.spill_place = [this, directory = slots.spill_directory](std::uint32_t slot,
                                                                std::uint32_t stage) {
    return stage_place_ ? stage_place_(slot, stage)
                        : en::LiveState::SpillPlace{
                              .directory = directory, .dir = -1, .name = {}, .keep = false};
  };
  slots.content_changed = [this, also = std::move(slots.content_changed)](std::uint32_t slot) {
    if (slot < reset_.size()) reset_[slot] = true;
    if (also) also(slot);
  };
  // A fork's blocks about to become its own (D-146): its entries' claims on
  // them are the source's backing, so they drop first, own entries' too
  // (R5b2b: kEnded, so no claim pins its own region through the spill or
  // the source's take-back that follows).
  slots.before_unshare = [this, also = std::move(slots.before_unshare)](std::uint32_t slot) {
    if (slot < branch_count_) {
      SourceChanged(slot == 0 ? default_branch_ : *extra_branches_[slot - 1], SourceChange::kEnded);
    }
    if (also) also(slot);
  };
  // A clear whose move off blocks entries' claims keep was refused: those
  // entries end, so the slot takes the blocks back (R5b2b).
  slots.release_claims =
      [this, also = std::move(slots.release_claims)](std::span<const catalog::ExtentId> blocks) {
        EndClaimsOn(blocks);
        if (also) also(blocks);
      };
  const bool drafters =
      parts->mode.kind == en::DecodingMode::Kind::kSpeculative && !parts->mode.drafters.empty();
  // Speculation on names a drafter (the settings', D-103): a model whose
  // parts have none refuses rather than serving plain in its place.
  if (settings_.speculation.value && !drafters) {
    return Error(std::format("model {}: speculation is on but its parts have no drafter", name_));
  }
  // History-copy speculation: alone (history_only_) or hybrid alongside drafters.
  has_history_ = !paired && parts->mode.kind == en::DecodingMode::Kind::kSpeculative &&
                 parts->mode.history_depth != 0;
  history_only_ = has_history_ && parts->mode.drafters.empty();
  const bool speculate = (drafters && settings_.speculation.value) || history_only_;
  if (!speculate) {
    has_history_ = false;
    history_only_ = false;
  }
  min_draft_confidence_ =
      std::clamp(static_cast<float>(settings_.min_draft_confidence.value), 0.0f, 1.0f);
  context_margin_ = 0;
  if (speculate) {
    for (const auto& drafter : drafter_specs_)
      if (drafter.draft_before_limit)
        context_margin_ = std::max(context_margin_, drafter.max_depth);
  }
  // A complete draft pass needs this tail even when the reply ends sooner.
  // Reserve the configured depth, independently of the adaptive policy ceiling.
  const auto effective_context =
      slots.stages.empty() ? context_ : std::min(context_, slots.stages.front().layout.context);
  if (context_margin_ != 0 && context_margin_ >= effective_context)
    return Error("the complete draft schedule does not fit the target context");
  verify_rows_ = speculate ? parts->mode.verify_rows() : 1;
  if (plan_report_sink_) parts->config.plan_report_sink = plan_report_sink_;
  if (recording_observer_) parts->config.recording_observer = recording_observer_;
  auto runner =
      en::ModelRunner::Create(node_ref_, std::move(parts->config), std::move(parts->source), index_,
                              static_cast<std::uint32_t>(index_));
  if (!runner) return Error(std::format("model {}: {}", name_, runner.error()));
  auto retained = en::RunnerOwner::Adopt(node_ref_, *runner, keep_);
  if (!retained) return Error(retained.error());
  runner_ = std::move(*retained);
  if (auto set = runner_->Setup(); !set) return set;
  head_rows_ = device_greedy_ && runner_->retains_head_rows();
  auto identity = runner_->ExecutionIdentity();
  if (!identity) return Error(identity.error());
  execution_identity_ = *identity;
  // The settings' context and chunk, as the target's layout holds them.
  const model::StateLayoutDerived& layout = runner_->slots().layout(0);
  context_ = std::min(context_, layout.context);
  max_rows_ = std::max<std::uint32_t>(std::min(max_rows_, layout.max_rows), 1);
  if (caps_.max_segment_rows != 0) max_rows_ = std::min(max_rows_, caps_.max_segment_rows);
  ring_sub_rows_ = model::SubSegmentRows(layout);
  // A full chunk as the prompts cut it (tiled, PrefillRows): the prefill
  // lookahead records ahead only a next chunk of these rows.
  prefill_.chunk_rows = PrefillRows(max_rows_, max_rows_);
  auto composer = en::WaveComposer::For(caps_, runner_->slots());
  if (!composer) return Error(std::format("model {}: {}", name_, composer.error()));
  auto& comp = composer_.emplace(std::move(*composer));
  // A plain step's policy reads back the head rows of refused device choices.
  auto plain_policy = Policy();
  plain_policy.propose = {};
  plain_policy.history_propose = {};
  plain_policy.history_propose_match = {};
  plain_policy.judge = {};
  plain_policy.admit = {};
  plain_policy.depth = {};
  plain_policy.observe = {};
  plain_policy.history_probe = {};
  plain_policy.kept_probe = {};
  auto plain = en::DecodingOrchestrator::Make(
      *runner_, comp, {.kind = en::DecodingMode::Kind::kPlain}, std::move(plain_policy));
  if (!plain) return Error(std::format("model {}: {}", name_, plain.error()));
  plain_.emplace(std::move(*plain));
  if (speculate) {
    if (settings_.wave_form.value == config::WaveForm::kSpeculative) {
      for (auto& d : parts->mode.drafters) d.adaptive_verify_allow_plain = false;
    }
    auto speculative =
        en::DecodingOrchestrator::Make(*runner_, comp, std::move(parts->mode), Policy());
    if (!speculative) return Error(std::format("model {}: {}", name_, speculative.error()));
    speculative_.emplace(std::move(*speculative));
    if (!tuning_tracker_.record().verify_width_costs.empty()) {
      speculative_->SeedVerifyCosts(tuning_tracker_.record().verify_width_costs);
    }
    if (!tuning_tracker_.record().verify_bucket_costs.empty()) {
      speculative_->SeedVerifyBucketCosts(tuning_tracker_.record().verify_bucket_costs);
    }
    if (history_only_) {
      adaptive_drafter_kind_ = "history";
    } else if (!drafter_specs_.empty() && drafter_specs_.front().adaptive_ema) {
      adaptive_drafter_kind_ = drafter_specs_.front().catch_up ? "mtp" : "drafter";
    } else {
      adaptive_drafter_kind_.clear();
    }
    if (!adaptive_drafter_kind_.empty() && !state_dir_.empty()) {
      adaptive_draft_prior_ = LoadAdaptiveDraftPrior(
          state_dir_,
          {.model_id = entry_.artifact.value_or(name_), .drafter_kind = adaptive_drafter_kind_});
      if (adaptive_draft_prior_) speculative_->SeedAdaptivePrior(*adaptive_draft_prior_);
    }
  }
  speculate_ = speculate;
  drafted_ = drafters && settings_.speculation.value;
  std::uint32_t drafter_rows = 0;
  if (drafted_) {
    const bool cascade =
        speculative_ && speculative_->mode().combine == en::DecodingMode::Drafters::kCascade;
    for (const auto& d : drafter_specs_) {
      drafter_rows = cascade ? drafter_rows + d.max_depth : std::max(drafter_rows, d.max_depth);
    }
  }
  drafter_verify_rows_ = drafted_ ? (drafter_rows + 1U) : verify_rows_;
  return PrepareBranches(
      slots_, branch_depth_ ? branch_depth_ : std::clamp<std::uint32_t>(verify_rows_ - 1, 1, 7));
}

Status Llm::Register() {
  if (auto built = Built(); !built) return built;
  return runner_->Register();
}

Status Llm::Bind() {
  if (auto built = Built(); !built) return built;
  return runner_->Bind();
}

std::uint64_t Llm::activations_needed() const {
  return runner_ ? runner_->activations_needed() : 0;
}
std::uint64_t Llm::pool_needed() const { return runner_ ? runner_->pool_needed() : 0; }
std::uint64_t Llm::host_input_bytes() const {
  // Beside the runner's staging: per slot a retained frontier and a
  // prepared row, the sampling candidates' bound (2 × vocabulary; 4 × when
  // speculative sampling also scores draft distributions), and the speculative
  // draft rows' logits bound ((verify_rows - 1) × vocabulary).
  const std::uint64_t draft_rows = (speculate_ && verify_rows_ > 1) ? (verify_rows_ - 1) : 0;
  const std::uint64_t candidate_factor = speculate_ ? 4 : 2;
  const std::uint64_t kept_q_cap =
      draft_rows * std::uint64_t{execution::kMaxCachedKeptQ} * sizeof(execution::SamplingCandidate);
  const std::uint64_t heap =
      std::uint64_t{slots_} *
      ((logit_width_ * (((2 + draft_rows) * sizeof(float)) +
                        (candidate_factor * sizeof(execution::SamplingCandidate)))) +
       kept_q_cap);
  return (runner_ ? runner_->host_input_bytes() : 0) + heap;
}
std::uint64_t Llm::plan_floor_bytes() const { return runner_ ? runner_->plan_floor_bytes() : 0; }
std::uint64_t Llm::host_plan_floor_bytes() const {
  return runner_ ? runner_->host_plan_floor_bytes() : 0;
}
std::uint64_t Llm::device_plan_floor_bytes() const {
  return runner_ ? runner_->device_plan_floor_bytes() : 0;
}

std::string Llm::plan_report() const { return runner_ ? runner_->plan_report() : ""; }
void Llm::set_plan_report_sink(kernels::PlanRecordSink sink) {
  plan_report_sink_ = std::move(sink);
}
void Llm::set_recording_observer(en::RecordingObserver observer) {
  recording_observer_ = std::move(observer);
}
void Llm::ReportPlans(const kernels::PlanRecordSink& sink) const {
  if (runner_) runner_->ReportPlans(sink);
}

std::string Llm::slots_report() const {
  return std::format("{} request slot{} ({}: {})", slots_, slots_ == 1 ? "" : "s",
                     SourceName(settings_.max_slots.source), settings_.max_slots.basis);
}

void Llm::ReclaimCandidates(std::uint32_t owner, bool running,
                            std::vector<memory::ReclaimCandidate>& out) {
  if (runner_) runner_->ReclaimCandidates(owner, running, out);
}
std::uint64_t Llm::Reclaim(memory::ReclaimKind kind, std::uint64_t id) {
  return runner_ ? runner_->Reclaim(kind, id) : 0;
}
std::vector<catalog::ExtentId> Llm::weights() const {
  return runner_ ? runner_->weights() : std::vector<catalog::ExtentId>{};
}
std::vector<catalog::ExtentId> Llm::drafter_weights() const {
  return runner_ ? runner_->slots().drafter_weight_extents() : std::vector<catalog::ExtentId>{};
}
bool Llm::has_separate_drafter() const noexcept {
  return runner_ && !runner_->slots().drafter_weight_extents().empty();
}
void Llm::ResetDeferredDrafters() {
  if (!speculative_) return;
  for (std::uint32_t slot = 0; slot < slots_; ++slot) {
    speculative_->Reset(slot);
    for (const auto& d : drafter_specs_) {
      if (d.catch_up && !d.borrows_target && d.shape == en::DrafterSpec::Shape::kAutoregressive &&
          !d.anchored) {
        speculative_->SetStageCursor(slot, d.stage, 0);
      }
    }
    if (slot < reset_.size()) reset_[slot] = false;
  }
}
Status Llm::SetDrafterPending(bool pending) {
  if (auto built = Built(); !built) return built;
  if (!pending) {
    if (auto valid = runner_->slots().CheckDrafterPlaces(); !valid) return valid;
    if (auto updated = runner_->slots().SetDrafterDeferred(false); !updated) return updated;
    ResetDeferredDrafters();
    drafter_pending_ = false;
    return {};
  }
  if (!has_separate_drafter()) return {};
  if (auto updated = runner_->slots().SetDrafterDeferred(true); !updated) return updated;
  drafter_pending_ = true;
  return {};
}
Status Llm::CheckDrafterPlaces() {
  if (auto built = Built(); !built) return built;
  return runner_->slots().CheckDrafterPlaces();
}
Status Llm::ClearDrafterDeferred() {
  if (auto built = Built(); !built) return built;
  if (auto updated = runner_->slots().SetDrafterDeferred(false); !updated) return updated;
  ResetDeferredDrafters();
  drafter_pending_ = false;
  return {};
}
std::vector<catalog::ExtentId> Llm::state() const {
  return runner_ ? runner_->slots().state() : std::vector<catalog::ExtentId>{};
}
std::vector<catalog::ExtentId> Llm::kept_state() const {
  return runner_ ? runner_->slots().kept_state() : std::vector<catalog::ExtentId>{};
}
std::vector<catalog::ExtentId> Llm::unchanged_state() const {
  return runner_ ? runner_->slots().unchanged_state() : std::vector<catalog::ExtentId>{};
}
void Llm::StateWrittenBack(bool whole) {
  if (runner_) runner_->slots().StateWrittenBack(whole);
}
const catalog::Closure& Llm::everything() const {
  base::Check(static_cast<bool>(runner_), "an engine-backed model's closure before its Setup");
  return runner_->slots().everything();
}
const catalog::Closure& Llm::activation_closure() const {
  base::Check(static_cast<bool>(runner_), "an engine-backed model's closure before its Setup");
  return drafter_pending_ ? runner_->slots().activation_everything() : everything();
}
const catalog::Closure& Llm::request_closure() const {
  base::Check(static_cast<bool>(runner_), "an engine-backed model's closure before its Setup");
  return runner_->slots().execution();
}
Status Llm::PrepareDefaultRequest() {
  std::array<Branch*, 1> selected{&default_branch()};
  return SelectBranches(selected);
}
std::uint64_t Llm::weight_read_bytes() const { return runner_ ? runner_->weight_read_bytes() : 0; }
Status Llm::CheckPlaces() {
  if (auto built = Built(); !built) return built;
  return runner_->slots().CheckPlaces();
}
void Llm::set_layer_swap(engine::LayerSwapContext* ctx) noexcept {
  if (runner_) runner_->set_layer_swap(ctx);
}
std::span<const engine::PagedWeights* const> Llm::weight_sets() const noexcept {
  return runner_ ? runner_->slots().weight_sets() : std::span<const engine::PagedWeights* const>{};
}
void Llm::DropPlans() {
  if (runner_) runner_->DropPlans();
}

Status Llm::PrewarmPaired(const std::function<bool()>& stop) {
  if (!runner_ || !composer_) return {};
  std::vector<en::ModelRunner::PrewarmItem> items;
  auto add = [&](planner::Phase phase, std::uint32_t width, std::uint32_t rows) {
    if (!rows || rows > context_) return;
    std::vector<en::PendingWork> work;
    for (std::uint32_t i = 0; i < width; ++i)
      work.push_back({.slot = i,
                      .phase = phase,
                      .past = 0,
                      .rows = rows,
                      .outputs = phase == planner::Phase::kVerify ? rows : 1U,
                      .want_head = true,
                      .greedy = device_greedy_,
                      .row_invariant =
                          phase == planner::Phase::kVerify && speculative_->mode().row_invariant});
    auto composed = composer_->Compose(work);
    if (composed.refused.empty() && composed.steps.size() == 1)
      items.push_back({.shape = std::move(composed.steps.front().shape)});
  };
  // Measure the actual joined shape under a request. PrewarmHotPlans skips
  // shapes without headroom and never captures an unbound collective.
  add(planner::Phase::kPrefill, 1, prefill_.chunk_rows);
  if (slots() > 1) add(planner::Phase::kPrefill, slots(), prefill_.chunk_rows);
  if (speculative_) {
    for (std::uint32_t width = 1; width <= slots() && !stop(); ++width)
      for (auto rows = runner_->max_verify_rows(); rows > 1 && !stop(); --rows)
        add(planner::Phase::kVerify, width, rows);
  }
  auto report = runner_->PrewarmHotPlans(items, stop);
  if (!report) return std::unexpected(report.error());
  return {};
}

Status Llm::Prewarm(const std::function<bool()>& stop, bool* stopped) {
  if (stopped != nullptr) *stopped = false;
  if (!runner_ || !composer_) {
    return {};
  }

  std::vector<en::ModelRunner::PrewarmItem> items;
  const auto push_unique = [&](planner::StepShape shape,
                               en::ModelRunner::PrewarmItem::Capture capture) {
    for (auto& existing : items) {
      if (existing.shape != shape) continue;
      if (capture == en::ModelRunner::PrewarmItem::Capture::kNone || existing.capture == capture) {
        return;
      }
      if (existing.capture == en::ModelRunner::PrewarmItem::Capture::kNone) {
        existing.capture = capture;
        return;
      }
    }
    items.push_back({.shape = std::move(shape), .capture = capture});
  };
  const auto add_composed_rows_slots =
      [&](std::uint16_t stage, planner::Phase phase, std::span<const std::uint32_t> seg_rows,
          std::span<const std::uint32_t> slot_ids, bool all_outputs, std::uint32_t fixed_outputs,
          bool greedy, bool sampled, bool row_invariant,
          en::ModelRunner::PrewarmItem::Capture capture, std::uint32_t past = 1U) {
        const auto width = static_cast<std::uint32_t>(seg_rows.size());
        if (width == 0 || slot_ids.size() != width || width > caps_.max_segments) return;
        for (const std::uint32_t s : slot_ids) {
          if (s >= slots_) return;
        }
        if (stage >= runner_->slots().stages()) return;
        const auto& layout = runner_->slots().layout(stage);
        std::uint64_t total_rows = 0;
        for (const std::uint32_t r : seg_rows) {
          if (r == 0 || r > layout.max_rows) return;
          if (caps_.max_segment_rows != 0 && r > caps_.max_segment_rows) return;
          total_rows += r;
        }
        if (caps_.max_step_rows != 0 && total_rows > caps_.max_step_rows) return;
        if (phase == planner::Phase::kVerify && row_invariant) {
          constexpr std::uint32_t kRowInvariantMaxRows = 32;
          if (total_rows > kRowInvariantMaxRows) return;
        }
        std::vector<en::PendingWork> work;
        work.reserve(width);
        for (std::uint32_t i = 0; i < width; ++i) {
          const std::uint32_t outputs = all_outputs ? seg_rows[i] : fixed_outputs;
          work.push_back({.slot = slot_ids[i],
                          .stage = stage,
                          .phase = phase,
                          .past = past,
                          .rows = seg_rows[i],
                          .outputs = outputs,
                          .want_head = outputs != 0,
                          .greedy = greedy,
                          .sampled = sampled,
                          .row_invariant = row_invariant});
        }
        auto composed = composer_->Compose(work);
        if (!composed.refused.empty() || composed.steps.size() != 1) return;
        push_unique(std::move(composed.steps.front().shape), capture);
      };
  const auto add_composed_rows = [&](std::uint16_t stage, planner::Phase phase,
                                     std::span<const std::uint32_t> seg_rows, bool all_outputs,
                                     std::uint32_t fixed_outputs, bool greedy, bool sampled,
                                     bool row_invariant,
                                     en::ModelRunner::PrewarmItem::Capture capture,
                                     std::uint32_t past = 1U, std::uint32_t first_slot = 0U) {
    const auto width = seg_rows.size();
    std::array<std::uint32_t, 4> slot_ids{};
    if (width == 0 || width > slot_ids.size()) return;
    for (std::size_t i = 0; i < width; ++i) {
      slot_ids[i] = first_slot + static_cast<std::uint32_t>(i);
    }
    add_composed_rows_slots(stage, phase, seg_rows, std::span(slot_ids).first(width), all_outputs,
                            fixed_outputs, greedy, sampled, row_invariant, capture, past);
  };
  const auto add_composed_slots =
      [&](std::uint16_t stage, planner::Phase phase, std::span<const std::uint32_t> slot_ids,
          std::uint32_t rows, std::uint32_t outputs, bool greedy, bool sampled, bool row_invariant,
          en::ModelRunner::PrewarmItem::Capture capture, std::uint32_t past = 1U) {
        std::array<std::uint32_t, 4> seg_rows{};
        const auto width = slot_ids.size();
        if (width == 0 || width > seg_rows.size()) return;
        for (std::size_t i = 0; i < width; ++i) seg_rows[i] = rows;
        add_composed_rows_slots(stage, phase, std::span(seg_rows).first(width), slot_ids, false,
                                outputs, greedy, sampled, row_invariant, capture, past);
      };
  const auto add_composed = [&](std::uint16_t stage, planner::Phase phase, std::uint32_t width,
                                std::uint32_t rows, std::uint32_t outputs, bool greedy,
                                bool sampled, bool row_invariant,
                                en::ModelRunner::PrewarmItem::Capture capture,
                                std::uint32_t past = 1U, std::uint32_t first_slot = 0U) {
    std::array<std::uint32_t, 4> seg_rows{};
    if (width == 0 || width > seg_rows.size()) return;
    for (std::uint32_t i = 0; i < width; ++i) seg_rows[i] = rows;
    add_composed_rows(stage, phase, std::span(seg_rows).first(width), false, outputs, greedy,
                      sampled, row_invariant, capture, past, first_slot);
  };

  const auto add_primary_prefill = [&]() {
    if (max_rows_ == 0) return;
    add_composed(0, planner::Phase::kPrefill, 1U, max_rows_, 1U, device_greedy_, false, false,
                 en::ModelRunner::PrewarmItem::Capture::kNone, /*past=*/0U);
  };
  const auto add_doubled_prefill = [&]() -> std::uint32_t {
    if (max_rows_ == 0) return 0U;
    if (settings_.prefill_chunk.source == SettingSource::kOverride) return max_rows_;
    std::uint32_t layout_max = std::min(context_, runner_->slots().layout(0).max_rows);
    if (caps_.max_segment_rows != 0) {
      layout_max = std::min(layout_max, caps_.max_segment_rows);
    }
    const std::uint32_t doubled = max_rows_ <= layout_max / 2U ? max_rows_ * 2U : layout_max;
    if (doubled > max_rows_) {
      add_composed(0, planner::Phase::kPrefill, 1U, doubled, 1U, device_greedy_, false, false,
                   en::ModelRunner::PrewarmItem::Capture::kNone, /*past=*/0U);
      return doubled;
    }
    return max_rows_;
  };
  const auto add_tail_prefill = [&]() {
    constexpr std::uint32_t kTailRows = 4096U;
    std::uint32_t layout_max = std::min(context_, runner_->slots().layout(0).max_rows);
    if (caps_.max_segment_rows != 0) {
      layout_max = std::min(layout_max, caps_.max_segment_rows);
    }
    if (kTailRows > layout_max) return;
    // Plan-only (0 graph bytes): eliminates first-hit tail lowering on 4K
    // remainder chunks in long-context chunked prefill (e.g. 8K + 4K = 12K).
    if (max_rows_ != kTailRows) {
      add_composed(0, planner::Phase::kPrefill, 1U, kTailRows, 1U, device_greedy_, false, false,
                   en::ModelRunner::PrewarmItem::Capture::kNone, /*past=*/0U);
    }
    if (context_ >= 8192U + kTailRows) {
      add_composed(0, planner::Phase::kPrefill, 1U, kTailRows, 1U, device_greedy_, false, false,
                   en::ModelRunner::PrewarmItem::Capture::kNone, /*past=*/8192U);
    }
  };

  constexpr std::array<std::uint32_t, 3> kWidths{1U, 2U, 4U};
  if (!speculate_ || drafter_pending_ || (!drafted_ && !has_history_) || !speculative_ ||
      verify_rows_ <= 1) {
    // Non-speculative models: lower the primary full-chunk prefill plan (and
    // its doubled adaptive chunk when not overridden, so long prefills pay no
    // lazy lowering) and capture C=1/2/4 decode graphs.
    add_primary_prefill();
    (void)add_doubled_prefill();
    add_tail_prefill();
    for (const std::uint32_t w : {1U, 2U, 3U, 4U}) {
      if (w <= slots_) {
        add_composed(0, planner::Phase::kDecode, w, 1U, 1U, device_greedy_, false, false,
                     en::ModelRunner::PrewarmItem::Capture::kFull);
      }
    }
    for (std::uint32_t slot = 1U; slot < slots_; ++slot) {
      add_composed(0, planner::Phase::kDecode, 1U, 1U, 1U, device_greedy_, false, false,
                   en::ModelRunner::PrewarmItem::Capture::kFull, /*past=*/1U, slot);
    }
    if (const std::uint32_t ctx = runner_->slots().context(0); ctx > 8192U) {
      const std::uint32_t align0 = runner_->slots().read_align(0);
      const std::uint32_t buckets0 = runner_->slots().read_buckets();
      const std::uint32_t base_cells = execution::ReadCellsFor(2U, align0, buckets0, ctx);
      const std::uint32_t long_past = std::min<std::uint32_t>(8192U + 256U, ctx - 1U);
      const std::uint32_t long_cells =
          execution::ReadCellsFor(long_past + 1U, align0, buckets0, ctx);
      if (execution::ReadCellsFor(8193U, align0, buckets0, ctx) != base_cells) {
        for (std::uint32_t slot = 0U; slot < slots_; ++slot) {
          add_composed(0, planner::Phase::kDecode, 1U, 1U, 1U, device_greedy_, false, false,
                       en::ModelRunner::PrewarmItem::Capture::kFull, long_past, slot);
        }
        if (align0 < 8192U) {
          const std::uint32_t below_past = 8192U - 256U;
          const std::uint32_t below_cells =
              execution::ReadCellsFor(below_past + 1U, align0, buckets0, ctx);
          if (below_cells != base_cells && below_cells != long_cells) {
            for (std::uint32_t slot = 0U; slot < slots_; ++slot) {
              add_composed(0, planner::Phase::kDecode, 1U, 1U, 1U, device_greedy_, false, false,
                           en::ModelRunner::PrewarmItem::Capture::kFull, below_past, slot);
            }
          }
        }
      }
    }
    if (items.empty()) return {};
    const auto report = runner_->PrewarmHotPlans(items, stop);
    if (!report) return Error(report.error());
    if (stopped != nullptr) *stopped = report->stopped;
    if (log_ && (report->planned != 0 || report->captured != 0 || report->skipped != 0)) {
      log_(
          std::format("model {}: prewarmed {} hot plans and {} graphs ({} skipped{}) in {:.2f} s{}",
                      name_, report->planned, report->captured, report->skipped,
                      report->first_skip.empty() ? "" : ": " + report->first_skip, report->seconds,
                      report->stopped ? " (stopped for work)" : ""));
    }
    return {};
  }
  const auto& mode = speculative_->mode();
  if (mode.drafters.empty() && mode.history_depth == 0) return {};
  const bool adaptive_verify = mode.drafters.size() == 1 && mode.drafters[0].adaptive_verify;
  const bool full_block = adaptive_verify && mode.drafters[0].anchor_row &&
                          speculative_->verify_width().buckets().size() == 2U;
  const bool moe_block_drafter = adaptive_verify && speculative_->verify_width().is_moe() &&
                                 mode.drafters[0].shape == en::DrafterSpec::Shape::kBlock;
  std::uint32_t drafter_rows = 0;
  for (const auto& d : mode.drafters) {
    drafter_rows = mode.combine == en::DecodingMode::Drafters::kCascade
                       ? drafter_rows + d.max_depth
                       : std::max(drafter_rows, d.max_depth);
  }
  const std::uint32_t hi = mode.drafters.empty() ? verify_rows_ : drafter_rows + 1U;
  const std::uint32_t lo = hi >= 3 ? hi - 1 : hi;
  const auto add_canonical_history_verify = [&](std::uint32_t w, bool sampled,
                                                std::uint32_t past = 1U) {
    std::uint32_t w_cap = (w == 1U) ? verify_rows_
                                    : ((w == 2U) ? std::min<std::uint32_t>(verify_rows_, 8U)
                                                 : std::min<std::uint32_t>(verify_rows_, 4U));
    if (moe_block_drafter && w >= 2U) {
      const std::size_t band = execution::VerifyWidthSelector::ContextBand(past);
      w_cap = std::min(w_cap, 1U + execution::VerifyWidthSelector::MoeBlockCap(w, band));
    }
    const auto capture = sampled && !history_only_ ? en::ModelRunner::PrewarmItem::Capture::kNone
                                                   : en::ModelRunner::PrewarmItem::Capture::kFull;
    for (const std::uint32_t rows : {2U, 4U, 8U, 16U}) {
      if (rows > w_cap) continue;
      if (mode.drafters.empty() && w >= 2U && rows < 4U && w_cap >= 4U) continue;
      const bool invariant = mode.row_invariant && (rows > 1 || w > 1);
      add_composed(0, planner::Phase::kVerify, w, rows, rows, device_greedy_, sampled, invariant,
                   capture, past);
    }
  };
  const auto add_verify_uniform = [&](bool sampled) {
    if (adaptive_verify) {
      // Order by hit probability across all wave widths first so C=4's compact
      // verify buckets (w=2,3 -> rows=3,4) are prewarmed before secondary C=1/C=2
      // buckets exhaust graph headroom.
      const auto buckets = speculative_->verify_width().buckets();
      const auto compact_cap = speculative_->verify_width().compact_wave_cap();
      const bool block_drafter =
          mode.drafters.size() == 1U && mode.drafters[0].shape == en::DrafterSpec::Shape::kBlock;
      const auto verify_capture = sampled ? en::ModelRunner::PrewarmItem::Capture::kNone
                                          : en::ModelRunner::PrewarmItem::Capture::kFull;
      const auto add_bucket = [&](std::uint32_t w, std::uint32_t b,
                                  en::ModelRunner::PrewarmItem::Capture cap) {
        if (std::ranges::find(buckets, b) == buckets.end()) return;
        if (moe_block_drafter && b > execution::VerifyWidthSelector::MoeBlockCap(w, 0U)) return;
        if (w >= 4U && b > compact_cap) return;
        const std::uint32_t rows = 1U + b;
        const std::uint32_t moe_verify_budget =
            block_drafter
                ? std::min<std::uint32_t>(32U, w * drafter_verify_rows_)
                : std::min<std::uint32_t>(32U, w * std::max(verify_rows_, drafter_verify_rows_));
        if (w >= 4U && speculative_->verify_width().is_moe() && rows * w > moe_verify_budget) {
          return;
        }
        const bool invariant = mode.row_invariant && (rows > 1 || w > 1);
        add_composed(0, planner::Phase::kVerify, w, rows, rows, device_greedy_, sampled, invariant,
                     cap);
      };
      // Tier 1: primary operating widths across C=1,2,4 (including b=0 plain
      // 1-row verify so the one-time plain calibration probe runs steady-state).
      const std::uint32_t max_b = hi > 0U ? hi - 1U : 0U;
      for (const std::uint32_t w : kWidths) {
        if (!sampled) add_bucket(w, 0U, verify_capture);
        if (moe_block_drafter) {
          const std::uint32_t moe_cap = execution::VerifyWidthSelector::MoeBlockCap(w, 0U);
          for (std::uint32_t b = moe_cap; b >= 1U; --b) {
            add_bucket(w, b, verify_capture);
          }
        } else if (w == 1U) {
          add_bucket(w, max_b, verify_capture);  // high-acceptance code (w=max)
          if (!sampled && compact_cap > 3U && compact_cap < max_b) {
            add_bucket(w, compact_cap, verify_capture);
          }
          add_bucket(w, 4U, verify_capture);  // MoE C1 cold-start / optimal verify bucket
          if (!sampled && block_drafter) {
            add_bucket(w, 5U, verify_capture);  // block-drafter b=4 -> b=5 cold-start transition
          }
          add_bucket(w, 3U, verify_capture);  // prose/moderate sweet spot
          add_bucket(w, 2U, verify_capture);
        } else {
          // Include compact_wave_cap() (e.g. 7 on parallel block drafters) in
          // Tier 1 for C>=2 so C=4 cold-start shapes prewarm alongside b=2,3
          // before sampled plans consume graph headroom. When total verify rows
          // at w>=4 are constrained, include b=1 in Tier 1 as well.
          const std::uint32_t moe_verify_budget =
              block_drafter
                  ? std::min<std::uint32_t>(32U, w * drafter_verify_rows_)
                  : std::min<std::uint32_t>(32U, w * std::max(verify_rows_, drafter_verify_rows_));
          if (w >= 4U && speculative_->verify_width().is_moe() && moe_verify_budget < w * 3U) {
            add_bucket(w, 1U, verify_capture);
          }
          add_bucket(w, 2U, verify_capture);  // C>=2 initial / prose sweet spot
          add_bucket(w, 3U, verify_capture);  // C>=2 high-acceptance autoregressive cap
          if (!sampled && compact_cap > 3U) {
            const std::uint32_t w_cap = std::min(max_b, compact_cap);
            add_bucket(w, w_cap, verify_capture);
            for (std::uint32_t b = w_cap; b-- > 3U;) {
              add_bucket(w, b, verify_capture);
            }
          }
        }
      }
      if (sampled) return;
      // Tier 2: remaining buckets (w=5, w=1, etc.) — prewarm plans without
      // pre-capturing graphs until actually stepped.
      for (const std::uint32_t w : kWidths) {
        for (const std::uint32_t b : std::views::reverse(buckets)) {
          add_bucket(w, b, en::ModelRunner::PrewarmItem::Capture::kNone);
        }
      }
      if (slots_ >= 4U) {
        for (const std::uint32_t b : std::views::reverse(buckets)) {
          if (b > compact_cap) continue;
          add_bucket(3U, b, en::ModelRunner::PrewarmItem::Capture::kNone);
        }
      }
      if (mode.history_depth != 0) {
        for (const std::uint32_t w : kWidths) add_canonical_history_verify(w, sampled);
      }
      if (!moe_block_drafter && slots_ >= 3U && verify_rows_ >= 4U) {
        add_composed(0, planner::Phase::kVerify, 3U, 4U, 4U, device_greedy_, sampled,
                     mode.row_invariant, verify_capture);
      }
      return;
    }
    const auto uniform_capture = sampled ? en::ModelRunner::PrewarmItem::Capture::kNone
                                         : en::ModelRunner::PrewarmItem::Capture::kFull;
    for (const std::uint32_t w : kWidths) {
      if (mode.drafters.empty()) {
        add_canonical_history_verify(w, sampled);
        continue;
      }
      for (const std::uint32_t rows : {hi, lo}) {
        const bool invariant = mode.row_invariant && (rows > 1 || w > 1);
        add_composed(0, planner::Phase::kVerify, w, rows, rows, device_greedy_, sampled, invariant,
                     uniform_capture);
      }
      if (lo > 2U) {
        const bool invariant = mode.row_invariant;
        add_composed(0, planner::Phase::kVerify, w, 2U, 2U, device_greedy_, sampled, invariant,
                     uniform_capture);
      }
      if (mode.history_depth != 0) {
        add_canonical_history_verify(w, sampled);
      }
    }
    if (slots_ >= 3U && verify_rows_ >= 4U) {
      add_composed(0, planner::Phase::kVerify, 3U, 4U, 4U, device_greedy_, sampled,
                   mode.row_invariant, uniform_capture);
    }
  };
  const auto add_verify_mixed = [&](bool sampled) {
    if (adaptive_verify || lo == hi || mode.drafters.empty()) return;
    const auto mixed_capture = sampled ? en::ModelRunner::PrewarmItem::Capture::kNone
                                       : en::ModelRunner::PrewarmItem::Capture::kFull;
    // C=2 mixed {hi, lo} pairs: [hi, lo] and [lo, hi].
    const bool inv2 = mode.row_invariant;
    const std::array<std::uint32_t, 2> p_hl{hi, lo};
    const std::array<std::uint32_t, 2> p_lh{lo, hi};
    add_composed_rows(0, planner::Phase::kVerify, p_hl, true, 0, device_greedy_, sampled, inv2,
                      mixed_capture);
    add_composed_rows(0, planner::Phase::kVerify, p_lh, true, 0, device_greedy_, sampled, inv2,
                      mixed_capture);
    // C=4 single-slot depth transitions (1-off from uniform [hi..hi] or [lo..lo]).
    const bool inv4 = mode.row_invariant;
    for (const std::pair<std::uint32_t, std::uint32_t> base_other :
         {std::pair{hi, lo}, std::pair{lo, hi}}) {
      for (std::size_t pos = 0; pos < 4; ++pos) {
        std::array<std::uint32_t, 4> quad{base_other.first, base_other.first, base_other.first,
                                          base_other.first};
        quad[pos] = base_other.second;
        add_composed_rows(0, planner::Phase::kVerify, quad, true, 0, device_greedy_, sampled, inv4,
                          mixed_capture);
      }
    }
  };
  // Order prewarm by hit probability and bytes-per-plan so small high-hit
  // kCommit and kDraft plans fit alongside greedy & sampled kVerify plans
  // within plan_floor_bytes headroom:
  // 1. Canonical kCommit shapes (single-slot and batched) for C=1, 2, 4.
  if (runner_->has_commit_places(0)) {
    const std::uint32_t ctx = runner_->slots().context(0);
    const bool runtime_keep = runner_->can_batch_commit(0);
    const std::uint32_t commit_hi =
        std::min<std::uint32_t>(verify_rows_, std::max<std::uint32_t>(hi, 4U));
    for (std::uint32_t keep = 1; keep <= commit_hi; ++keep) {
      planner::StepShape shape{.stage = 0,
                               .phase = planner::Phase::kCommit,
                               .segments = {{.slot = 0,
                                             .rows = runtime_keep ? verify_rows_ : keep,
                                             .past = runtime_keep ? keep : 0U,
                                             .read_cells = ctx,
                                             .want_head = false}},
                               .row_invariant = runtime_keep};
      push_unique(std::move(shape), en::ModelRunner::PrewarmItem::Capture::kFull);
    }
    if (runtime_keep) {
      const auto add_commit_slots = [&](std::span<const std::uint32_t> slot_ids) {
        planner::StepShape shape{
            .stage = 0, .phase = planner::Phase::kCommit, .segments = {}, .row_invariant = true};
        shape.segments.reserve(slot_ids.size());
        for (const std::uint32_t s : slot_ids) {
          shape.segments.push_back({.slot = static_cast<std::uint8_t>(s),
                                    .rows = verify_rows_,
                                    .past = 1U,
                                    .read_cells = ctx,
                                    .want_head = false});
        }
        push_unique(std::move(shape), en::ModelRunner::PrewarmItem::Capture::kFull);
      };
      for (const std::uint32_t w : {2U, 3U, 4U}) {
        if (w > slots_) continue;
        const std::array<std::uint32_t, 4> base_slots{0U, 1U, 2U, 3U};
        add_commit_slots(std::span(base_slots).first(w));
      }
      if (slots_ >= 4U) {
        // Non-zero tail-drain subsets (0 extra lowered plans with SlotFree).
        for (const std::array<std::uint32_t, 3> triple :
             {std::array<std::uint32_t, 3>{1U, 2U, 3U}, {0U, 2U, 3U}, {0U, 1U, 3U}}) {
          add_commit_slots(triple);
        }
        for (const std::array<std::uint32_t, 2> pair :
             {std::array<std::uint32_t, 2>{1U, 2U}, {2U, 3U}, {0U, 2U}, {0U, 3U}, {1U, 3U}}) {
          add_commit_slots(pair);
        }
      } else if (slots_ == 3U) {
        for (const std::array<std::uint32_t, 2> pair :
             {std::array<std::uint32_t, 2>{1U, 2U}, {0U, 2U}}) {
          add_commit_slots(pair);
        }
      }
    }
  }
  // 2. Canonical uniform and headless excess catch-up kDraft shapes (keeping
  // uniform peers without prewarming ~250 cold 4-slot mixed Stage-1 permutations).
  for (const auto& draft : mode.drafters) {
    const bool block = draft.shape == en::DrafterSpec::Shape::kBlock;
    const bool greedy = draft.device_tokens && device_greedy_;
    const auto capture = (!block && draft.max_depth >= 2 && greedy)
                             ? en::ModelRunner::PrewarmItem::Capture::kBody
                             : en::ModelRunner::PrewarmItem::Capture::kFull;
    const std::uint32_t base_rows = block ? draft.max_depth + (draft.anchor_row ? 1U : 0U) : 1U;
    const std::uint32_t base_outs = block ? draft.max_depth : 1U;
    if (block && adaptive_verify) {
      const auto buckets = speculative_->verify_width().buckets();
      const auto compact_cap = speculative_->verify_width().compact_wave_cap();
      const std::uint32_t anchor = draft.anchor_row ? 1U : 0U;
      const auto add_draft_bucket = [&](std::uint32_t w, std::uint32_t b) {
        if (b == 0U || b > draft.max_depth) return;
        if (std::ranges::find(buckets, b) == buckets.end()) return;
        if (moe_block_drafter && b > execution::VerifyWidthSelector::MoeBlockCap(w, 0U)) return;
        if (w >= 4U && b > compact_cap) return;
        const std::uint32_t moe_verify_budget =
            std::min<std::uint32_t>(32U, w * (1U + draft.max_depth));
        if (w >= 4U && speculative_->verify_width().is_moe() && (1U + b) * w > moe_verify_budget) {
          return;
        }
        add_composed(draft.stage, planner::Phase::kDraft, w, b + anchor, b, greedy, false, false,
                     capture);
      };
      // Tier 1: primary active operating widths ONLY (leaving headroom for all
      // greedy kVerify & 8K plans before secondary Tier-2 kDraft buckets).
      for (const std::uint32_t w : kWidths) {
        if (moe_block_drafter) {
          const std::uint32_t moe_cap = execution::VerifyWidthSelector::MoeBlockCap(w, 0U);
          for (std::uint32_t b = moe_cap; b >= 1U; --b) {
            add_draft_bucket(w, b);
          }
        } else if (w == 1U) {
          add_draft_bucket(w, 4U);
          add_draft_bucket(w, 5U);
          add_draft_bucket(w, draft.max_depth);
          add_draft_bucket(w, 3U);
          add_draft_bucket(w, 2U);
        } else {
          const std::uint32_t moe_verify_budget =
              std::min<std::uint32_t>(32U, w * (1U + draft.max_depth));
          if (w >= 4U && speculative_->verify_width().is_moe() && moe_verify_budget < w * 3U) {
            add_draft_bucket(w, 1U);
          }
          if (compact_cap > 3U) {
            add_draft_bucket(w, std::min(draft.max_depth, compact_cap));
          }
          add_draft_bucket(w, 2U);
          add_draft_bucket(w, 3U);
        }
      }
      continue;
    }
    const auto add_ar_draft_width = [&](std::uint32_t w) {
      add_composed(draft.stage, planner::Phase::kDraft, w, base_rows, base_outs, greedy, false,
                   false, capture);
      if (capture == en::ModelRunner::PrewarmItem::Capture::kBody) {
        add_composed(draft.stage, planner::Phase::kDraft, w, base_rows, base_outs, greedy, false,
                     false, en::ModelRunner::PrewarmItem::Capture::kFull);
      }
      if (draft.catch_up && !block) {
        for (std::uint32_t r = 2; r <= drafter_verify_rows_; ++r) {
          add_composed(draft.stage, planner::Phase::kDraft, w, r, 1U, greedy, false, false,
                       capture);
        }
      }
    };
    for (const std::uint32_t w : kWidths) {
      add_ar_draft_width(w);
    }
    if (!block && slots_ >= 3U) {
      add_ar_draft_width(3U);
    }
    if (draft.catch_up && !block && slots_ >= 2U && draft.draft_wave_max != 1U) {
      // Headless uniform excess catch-up shapes (outputs=0, want_head=false)
      // used by DecodingOrchestrator to decouple heterogeneous C>=2 catch-up
      // backlogs before uniform [min_b, min_b, ...] pass 0.
      constexpr std::uint32_t kMaxExcess = 3U;
      const std::uint32_t max_drain_w = std::min<std::uint32_t>(slots_ - 1U, 3U);
      for (std::uint32_t w = 1U; w <= max_drain_w; ++w) {
        for (std::uint32_t r = 1U; r <= kMaxExcess; ++r) {
          add_composed(draft.stage, planner::Phase::kDraft, w, r, 0U, false, false, false,
                       en::ModelRunner::PrewarmItem::Capture::kFull);
        }
      }
    }
  }
  // Warm full-chunk prefill (lowering only) and C=1/2/3/4 plain decode for all
  // speculative models (first decode, adaptive_ema pause, or selector w=0).
  add_primary_prefill();
  for (const std::uint32_t w : {1U, 2U, 3U, 4U}) {
    if (w <= slots_) {
      add_composed(0, planner::Phase::kDecode, w, 1U, 1U, device_greedy_, false, false,
                   en::ModelRunner::PrewarmItem::Capture::kFull);
    }
  }
  // Cover the first decode after a short prompt as well as the first
  // read class. With fine-grained KV reads these are distinct graph keys.
  // Compose checks the stage and wave limits and push_unique folds aliases.
  constexpr std::uint32_t kShortPrompt = 1024U;
  if (history_only_ && context_ > kShortPrompt) {
    for (const auto w : kWidths) {
      if (w > slots_) continue;
      add_composed(0, planner::Phase::kDecode, w, 1U, 1U, device_greedy_, false, false,
                   en::ModelRunner::PrewarmItem::Capture::kFull, kShortPrompt);
      add_canonical_history_verify(w, false, kShortPrompt);
    }
  }
  // 3. Canonical uniform kVerify (greedy all + sampled hi), then hybrid
  // history catch-up kDraft rows (r > drafter_verify_rows_), then greedy mixed
  // {hi, lo} kVerify, then sampled lo/mixed kVerify.
  add_verify_uniform(/*sampled=*/false);
  if (verify_rows_ > drafter_verify_rows_) {
    for (const auto& draft : mode.drafters) {
      const bool block = draft.shape == en::DrafterSpec::Shape::kBlock;
      if (!draft.catch_up || block) continue;
      const bool greedy = draft.device_tokens && device_greedy_;
      const auto capture = (draft.max_depth >= 2 && greedy)
                               ? en::ModelRunner::PrewarmItem::Capture::kBody
                               : en::ModelRunner::PrewarmItem::Capture::kFull;
      for (std::uint32_t r = drafter_verify_rows_ + 1U; r <= verify_rows_; ++r) {
        add_composed(draft.stage, planner::Phase::kDraft, 1U, r, 1U, greedy, false, false, capture);
      }
      const std::uint32_t w2_max = std::min<std::uint32_t>(verify_rows_, 8U);
      for (std::uint32_t r = drafter_verify_rows_ + 1U; r <= w2_max; ++r) {
        add_composed(draft.stage, planner::Phase::kDraft, 2U, r, 1U, greedy, false, false, capture);
      }
    }
  }
  // Long-context (8K) buckets whenever ReadCellsFor diverges past 8192
  // (either via read_buckets or read_align stepping) so the first 8K decode
  // request avoids cold lowering/capture. Placed ahead of sampled/mixed verify
  // shapes so greedy 8K plans land before secondary verify shapes exhaust
  // prewarm headroom.
  std::optional<std::uint32_t> long_past_opt;
  std::optional<std::uint32_t> below_past_opt;
  if (const std::uint32_t ctx = runner_->slots().context(0); ctx > 8192U) {
    const std::uint32_t align0 = runner_->slots().read_align(0);
    const std::uint32_t buckets0 = runner_->slots().read_buckets();
    const std::uint32_t base_cells = execution::ReadCellsFor(2U, align0, buckets0, ctx);
    if (execution::ReadCellsFor(8193U, align0, buckets0, ctx) != base_cells) {
      const std::uint32_t margin = std::max<std::uint32_t>(verify_rows_, 1U);
      // Start at the first verify after an 8K prompt. Adding 256 can cross
      // the next read boundary before a single decoding wave has run.
      const std::uint32_t desired_past = full_block ? 8192U : 8192U + 256U;
      const std::uint32_t long_past = ctx > margin ? std::min(desired_past, ctx - margin) : 1U;
      long_past_opt = long_past;
      const auto add_long_context = [&](std::uint32_t past_pos, bool include_secondary) {
        add_composed(0, planner::Phase::kDecode, 1U, 1U, 1U, device_greedy_, false, false,
                     en::ModelRunner::PrewarmItem::Capture::kFull, past_pos);
        for (const auto& draft : mode.drafters) {
          const bool block = draft.shape == en::DrafterSpec::Shape::kBlock;
          const bool greedy = draft.device_tokens && device_greedy_;
          const auto capture = (!block && draft.max_depth >= 2 && greedy)
                                   ? en::ModelRunner::PrewarmItem::Capture::kBody
                                   : en::ModelRunner::PrewarmItem::Capture::kFull;
          const std::uint32_t base_rows =
              block ? draft.max_depth + (draft.anchor_row ? 1U : 0U) : 1U;
          const std::uint32_t base_outs = block ? draft.max_depth : 1U;
          if (block && adaptive_verify) {
            const auto buckets = speculative_->verify_width().buckets();
            const std::uint32_t anchor = draft.anchor_row ? 1U : 0U;
            const auto add_long_draft = [&](std::uint32_t b) {
              if (b == 0U || b > draft.max_depth) return;
              if (moe_block_drafter && b > execution::VerifyWidthSelector::MoeBlockCap(1U, 2U)) {
                return;
              }
              if (std::ranges::find(buckets, b) == buckets.end()) return;
              add_composed(
                  draft.stage, planner::Phase::kDraft, 1U, b + anchor, b, greedy, false, false,
                  include_secondary ? capture : en::ModelRunner::PrewarmItem::Capture::kNone,
                  past_pos);
            };
            add_long_draft(4U);
            add_long_draft(5U);
            if (include_secondary) add_long_draft(draft.max_depth);
            add_long_draft(3U);
            add_long_draft(2U);
            add_long_draft(1U);
          } else {
            add_composed(draft.stage, planner::Phase::kDraft, 1U, base_rows, base_outs, greedy,
                         false, false, capture, past_pos);
          }
          if (capture == en::ModelRunner::PrewarmItem::Capture::kBody) {
            add_composed(draft.stage, planner::Phase::kDraft, 1U, base_rows, base_outs, greedy,
                         false, false, en::ModelRunner::PrewarmItem::Capture::kFull, past_pos);
          }
          if (draft.catch_up && !block) {
            for (std::uint32_t r = 2; r <= drafter_verify_rows_; ++r) {
              add_composed(draft.stage, planner::Phase::kDraft, 1U, r, 1U, greedy, false, false,
                           capture, past_pos);
            }
          }
        }
        if (adaptive_verify) {
          const auto buckets = speculative_->verify_width().buckets();
          // The dense anchor block has only two operating points. Warm both at
          // each joined width in the same read bucket as the single-slot graph.
          if (include_secondary && full_block) {
            const auto& draft = mode.drafters[0];
            const auto full = en::ModelRunner::PrewarmItem::Capture::kFull;
            for (const auto w : kWidths) {
              if (w == 1U || w > slots_) continue;
              const auto b = buckets.back();
              add_composed(draft.stage, planner::Phase::kDraft, w, b + 1U, b,
                           draft.device_tokens && device_greedy_, false, false, full, past_pos);
              for (const auto rows : {1U, b + 1U}) {
                add_composed(0, planner::Phase::kVerify, w, rows, rows, device_greedy_, false,
                             mode.row_invariant, full, past_pos);
              }
            }
          }
          const auto add_long_bucket = [&](std::uint32_t b,
                                           en::ModelRunner::PrewarmItem::Capture cap) {
            if (std::ranges::find(buckets, b) == buckets.end()) return;
            if (moe_block_drafter && b > execution::VerifyWidthSelector::MoeBlockCap(1U, 2U)) {
              return;
            }
            const std::uint32_t rows = 1U + b;
            const bool invariant = mode.row_invariant && rows > 1U;
            add_composed(0, planner::Phase::kVerify, 1U, rows, rows, device_greedy_, false,
                         invariant, cap, past_pos);
          };
          // Tier 1: primary 8K greedy verify buckets first.
          const auto long_tier1_cap = include_secondary
                                          ? en::ModelRunner::PrewarmItem::Capture::kFull
                                          : en::ModelRunner::PrewarmItem::Capture::kNone;
          const auto compact_cap = speculative_->verify_width().compact_wave_cap();
          const std::uint32_t max_b = hi > 0U ? hi - 1U : 0U;
          add_long_bucket(0U, long_tier1_cap);
          if (include_secondary) {
            add_long_bucket(max_b, long_tier1_cap);
            if (compact_cap > 3U && compact_cap < max_b) {
              add_long_bucket(compact_cap, long_tier1_cap);
            }
          }
          const bool long_block_drafter = mode.drafters.size() == 1U &&
                                          mode.drafters[0].shape == en::DrafterSpec::Shape::kBlock;
          add_long_bucket(4U, long_tier1_cap);
          if (long_block_drafter) add_long_bucket(5U, long_tier1_cap);
          add_long_bucket(3U, long_tier1_cap);
          add_long_bucket(2U, long_tier1_cap);
          add_long_bucket(1U, long_tier1_cap);
          if (include_secondary) {
            // Tier 2: remaining buckets (e.g., w=5) — prewarm plans only.
            for (const std::uint32_t b : std::views::reverse(buckets)) {
              add_long_bucket(b, en::ModelRunner::PrewarmItem::Capture::kNone);
            }
            for (const auto& draft : mode.drafters) {
              if (draft.shape != en::DrafterSpec::Shape::kBlock) continue;
              const bool greedy = draft.device_tokens && device_greedy_;
              const std::uint32_t anchor = draft.anchor_row ? 1U : 0U;
              for (const std::uint32_t b : std::views::reverse(buckets)) {
                if (b == 0U || b > draft.max_depth) continue;
                if (moe_block_drafter && b > execution::VerifyWidthSelector::MoeBlockCap(1U, 2U)) {
                  continue;
                }
                add_composed(draft.stage, planner::Phase::kDraft, 1U, b + anchor, b, greedy, false,
                             false, en::ModelRunner::PrewarmItem::Capture::kNone, past_pos);
              }
            }
          }
        } else if (!mode.drafters.empty()) {
          for (const std::uint32_t rows : {hi, lo}) {
            const bool invariant = mode.row_invariant && rows > 1U;
            add_composed(0, planner::Phase::kVerify, 1U, rows, rows, device_greedy_, false,
                         invariant, en::ModelRunner::PrewarmItem::Capture::kFull, past_pos);
          }
          if (lo > 2U) {
            add_composed(0, planner::Phase::kVerify, 1U, 2U, 2U, device_greedy_, false,
                         mode.row_invariant, en::ModelRunner::PrewarmItem::Capture::kFull,
                         past_pos);
          }
        }
        if (include_secondary && mode.history_depth != 0) {
          add_canonical_history_verify(1U, /*sampled=*/false, past_pos);
        }
      };
      add_long_context(long_past, /*include_secondary=*/true);
      const std::uint32_t long_cells =
          execution::ReadCellsFor(long_past + 1U, align0, buckets0, ctx);
      std::uint32_t below_cells = 0U;
      if (align0 < 8192U) {
        const std::uint32_t below_past = 8192U - 256U;
        below_cells = execution::ReadCellsFor(below_past + 1U, align0, buckets0, ctx);
        if (below_cells != base_cells && below_cells != long_cells) {
          below_past_opt = below_past;
          add_long_context(below_past, /*include_secondary=*/true);
        }
      }
      if (ctx >= 16384U) {
        const std::uint32_t past_16k =
            ctx > margin ? std::min<std::uint32_t>(16384U - 256U, ctx - margin) : 1U;
        const std::uint32_t cells_16k =
            execution::ReadCellsFor(past_16k + 1U, align0, buckets0, ctx);
        if (cells_16k != base_cells && cells_16k != long_cells && cells_16k != below_cells) {
          add_long_context(past_16k, /*include_secondary=*/true);
        }
      }
    }
  }
  // Per-slot C=1 graph pre-capture for slots 1..slots_-1: with shared_plans on,
  // peer slots share slot 0's lowered plan (0 extra plan_host_bytes) so
  // pre-capturing primary C=1 graphs eliminates live mid-serve captures when a
  // single-request turn lands on slot > 0.
  if (slots_ > 1U) {
    const std::uint32_t ctx = runner_->slots().context(0);
    const bool runtime_commit = runner_->has_commit_places(0) && runner_->can_batch_commit(0);
    const std::uint32_t max_b = hi > 0U ? hi - 1U : 0U;
    for (std::uint32_t slot = 1U; slot < slots_; ++slot) {
      if (runtime_commit) {
        planner::StepShape shape{.stage = 0,
                                 .phase = planner::Phase::kCommit,
                                 .segments = {{.slot = static_cast<std::uint8_t>(slot),
                                               .rows = verify_rows_,
                                               .past = 1U,
                                               .read_cells = ctx,
                                               .want_head = false}},
                                 .row_invariant = true};
        push_unique(std::move(shape), en::ModelRunner::PrewarmItem::Capture::kFull);
      }
      add_composed(0, planner::Phase::kDecode, 1U, 1U, 1U, device_greedy_, false, false,
                   en::ModelRunner::PrewarmItem::Capture::kFull, /*past=*/1U, slot);
      if (long_past_opt) {
        add_composed(0, planner::Phase::kDecode, 1U, 1U, 1U, device_greedy_, false, false,
                     en::ModelRunner::PrewarmItem::Capture::kFull, *long_past_opt, slot);
      }
      if (below_past_opt) {
        add_composed(0, planner::Phase::kDecode, 1U, 1U, 1U, device_greedy_, false, false,
                     en::ModelRunner::PrewarmItem::Capture::kFull, *below_past_opt, slot);
      }
      if (adaptive_verify) {
        const auto buckets = speculative_->verify_width().buckets();
        for (const auto& draft : mode.drafters) {
          if (draft.shape != en::DrafterSpec::Shape::kBlock) continue;
          const bool greedy = draft.device_tokens && device_greedy_;
          const std::uint32_t anchor = draft.anchor_row ? 1U : 0U;
          const auto add_slot_draft = [&](std::uint32_t b, std::uint32_t past_pos) {
            if (b == 0U || b > draft.max_depth) return;
            if (std::ranges::find(buckets, b) == buckets.end()) return;
            add_composed(draft.stage, planner::Phase::kDraft, 1U, b + anchor, b, greedy, false,
                         false, en::ModelRunner::PrewarmItem::Capture::kFull, past_pos, slot);
          };
          if (moe_block_drafter) {
            for (const std::uint32_t b : {5U, 4U, 3U, 2U, 1U}) {
              add_slot_draft(b, /*past_pos=*/1U);
            }
          } else {
            for (const std::uint32_t b : {4U, 3U, draft.max_depth}) {
              add_slot_draft(b, /*past_pos=*/1U);
            }
          }
          for (const std::optional<std::uint32_t> past_opt : {long_past_opt, below_past_opt}) {
            if (!past_opt) continue;
            if (full_block) add_slot_draft(max_b, *past_opt);
            for (const std::uint32_t b : {3U, 2U, 1U}) {
              add_slot_draft(b, *past_opt);
            }
          }
        }
        const auto add_slot_verify = [&](std::uint32_t b, std::uint32_t past_pos) {
          if (std::ranges::find(buckets, b) == buckets.end()) return;
          const std::uint32_t rows = 1U + b;
          const bool invariant = mode.row_invariant && rows > 1U;
          add_composed(0, planner::Phase::kVerify, 1U, rows, rows, device_greedy_, false, invariant,
                       en::ModelRunner::PrewarmItem::Capture::kFull, past_pos, slot);
        };
        if (moe_block_drafter) {
          for (const std::uint32_t b : {0U, 5U, 4U, 3U, 2U, 1U}) {
            add_slot_verify(b, /*past_pos=*/1U);
          }
        } else {
          for (const std::uint32_t b : {0U, 4U, 3U, 2U, 5U, max_b}) {
            add_slot_verify(b, /*past_pos=*/1U);
          }
        }
        for (const std::optional<std::uint32_t> past_opt : {long_past_opt, below_past_opt}) {
          if (!past_opt) continue;
          if (full_block) add_slot_verify(max_b, *past_opt);
          for (const std::uint32_t b : {0U, 3U, 2U, 1U}) {
            add_slot_verify(b, *past_opt);
          }
        }
      }
      if (mode.history_depth != 0) {
        const auto add_slot_history_verify = [&](std::uint32_t past_pos) {
          for (const std::uint32_t rows : {8U, 16U}) {
            if (rows > verify_rows_) continue;
            const bool invariant = mode.row_invariant && rows > 1U;
            add_composed(0, planner::Phase::kVerify, 1U, rows, rows, device_greedy_, false,
                         invariant, en::ModelRunner::PrewarmItem::Capture::kFull, past_pos, slot);
          }
        };
        add_slot_history_verify(/*past_pos=*/1U);
        if (long_past_opt) add_slot_history_verify(*long_past_opt);
        if (below_past_opt) add_slot_history_verify(*below_past_opt);
      }
    }
    // C4 can drain to any pair or triple. Dense anchor blocks need their
    // full draft and verify shapes at both short and long read boundaries.
    if ((moe_block_drafter || full_block) && slots_ >= 3U) {
      const std::uint32_t drain_slots = std::min<std::uint32_t>(slots_, 4U);
      const auto buckets = speculative_->verify_width().buckets();
      const auto& draft = mode.drafters[0];
      const bool draft_greedy = draft.device_tokens && device_greedy_;
      const std::uint32_t anchor = draft.anchor_row ? 1U : 0U;
      const auto add_drain_combo = [&](std::span<const std::uint32_t> slot_ids,
                                       std::uint32_t max_bucket) {
        if (runtime_commit) {
          planner::StepShape shape{
              .stage = 0, .phase = planner::Phase::kCommit, .segments = {}, .row_invariant = true};
          shape.segments.reserve(slot_ids.size());
          for (const std::uint32_t s : slot_ids) {
            shape.segments.push_back({.slot = static_cast<std::uint8_t>(s),
                                      .rows = verify_rows_,
                                      .past = 1U,
                                      .read_cells = ctx,
                                      .want_head = false});
          }
          push_unique(std::move(shape), en::ModelRunner::PrewarmItem::Capture::kFull);
        }
        if (full_block) max_bucket = draft.max_depth;
        const auto add_at = [&](std::uint32_t past) {
          add_composed_slots(0, planner::Phase::kDecode, slot_ids, 1U, 1U, device_greedy_, false,
                             false, en::ModelRunner::PrewarmItem::Capture::kFull, past);
          for (std::uint32_t b = max_bucket; b >= 1U; --b) {
            if (b > draft.max_depth || std::ranges::find(buckets, b) == buckets.end()) continue;
            add_composed_slots(draft.stage, planner::Phase::kDraft, slot_ids, b + anchor, b,
                               draft_greedy, false, false,
                               en::ModelRunner::PrewarmItem::Capture::kFull, past);
          }
          for (std::uint32_t b = 0U; b <= max_bucket; ++b) {
            if (std::ranges::find(buckets, b) == buckets.end()) continue;
            const std::uint32_t rows = 1U + b;
            const bool invariant = mode.row_invariant && (rows > 1U || slot_ids.size() > 1U);
            add_composed_slots(0, planner::Phase::kVerify, slot_ids, rows, rows, device_greedy_,
                               false, invariant, en::ModelRunner::PrewarmItem::Capture::kFull,
                               past);
          }
        };
        add_at(1U);
        if (full_block && long_past_opt) add_at(*long_past_opt);
      };
      for (std::uint32_t s0 = 0U; s0 < drain_slots; ++s0) {
        for (std::uint32_t s1 = s0 + 1U; s1 < drain_slots; ++s1) {
          const std::array<std::uint32_t, 2> pair{s0, s1};
          add_drain_combo(pair, execution::VerifyWidthSelector::MoeBlockCap(2U, 0U));
          for (std::uint32_t s2 = s1 + 1U; s2 < drain_slots; ++s2) {
            const std::array<std::uint32_t, 3> triple{s0, s1, s2};
            add_drain_combo(triple, execution::VerifyWidthSelector::MoeBlockCap(3U, 0U));
          }
        }
      }
    }
  }
  // Prewarm all greedy mixed verify shapes before secondary Tier-2 kDraft and
  // sampled verify shapes so temperature=0 decode/verify never misses capture.
  add_verify_mixed(/*sampled=*/false);
  for (const auto& draft : mode.drafters) {
    const bool block = draft.shape == en::DrafterSpec::Shape::kBlock;
    if (!(block && adaptive_verify)) continue;
    const bool greedy = draft.device_tokens && device_greedy_;
    const auto buckets = speculative_->verify_width().buckets();
    const auto compact_cap = speculative_->verify_width().compact_wave_cap();
    const std::uint32_t anchor = draft.anchor_row ? 1U : 0U;
    const auto add_draft_bucket = [&](std::uint32_t w, std::uint32_t b,
                                      en::ModelRunner::PrewarmItem::Capture cap) {
      if (b == 0U || b > draft.max_depth) return;
      if (std::ranges::find(buckets, b) == buckets.end()) return;
      if (moe_block_drafter && b > execution::VerifyWidthSelector::MoeBlockCap(w, 0U)) return;
      if (w >= 4U && b > compact_cap) return;
      const std::uint32_t moe_verify_budget =
          std::min<std::uint32_t>(32U, w * (1U + draft.max_depth));
      if (w >= 4U && speculative_->verify_width().is_moe() && (1U + b) * w > moe_verify_budget) {
        return;
      }
      add_composed(draft.stage, planner::Phase::kDraft, w, b + anchor, b, greedy, false, false,
                   cap);
    };
    for (const std::uint32_t w : kWidths) {
      if (w > slots_) continue;
      for (const std::uint32_t b : std::views::reverse(buckets)) {
        add_draft_bucket(w, b, en::ModelRunner::PrewarmItem::Capture::kFull);
      }
    }
    if (slots_ >= 4U) {
      for (const std::uint32_t b : std::views::reverse(buckets)) {
        if (b > compact_cap) continue;
        add_draft_bucket(3U, b,
                         moe_block_drafter ? en::ModelRunner::PrewarmItem::Capture::kFull
                                           : en::ModelRunner::PrewarmItem::Capture::kNone);
      }
    }
  }
  if (device_sampling_) {
    // Scored greedy requests use the sampler at temperature zero. Give
    // the 8K greedy plans first claim on prewarm headroom. History hits
    // can finish owners out of order, leaving noncontiguous decode slots.
    if (history_only_ && context_ > kShortPrompt && !caps_.mixed_causal && !PaddedHead()) {
      for (const auto w : kWidths) {
        if (w > slots_) continue;
        add_composed(0, planner::Phase::kDecode, w, 1U, 1U, true, true, false,
                     en::ModelRunner::PrewarmItem::Capture::kFull, kShortPrompt);
        add_canonical_history_verify(w, true, kShortPrompt);
      }
      // Only subsets of the canonical prewarmed wave, never 2^slots_.
      std::array<std::uint32_t, 4> ids{};
      const auto width = std::min<std::uint32_t>(slots_, ids.size());
      for (unsigned mask = 1; mask < (1U << width) - 1U; ++mask) {
        std::size_t count = 0;
        for (unsigned i = 0; i < width; ++i) {
          if (mask & (1U << i)) ids[count++] = i;
        }
        add_composed_slots(0, planner::Phase::kDecode, std::span(ids).first(count), 1U, 1U, true,
                           true, false, en::ModelRunner::PrewarmItem::Capture::kFull, kShortPrompt);
      }
    }
    add_verify_uniform(/*sampled=*/true);
    add_verify_mixed(/*sampled=*/true);
  }
  // Secondary lowering-only plans (doubled adaptive prefill chunk and headless
  // autoregressive drafter catch-up/drain plans) are queued after hot captured
  // decode/verify/long-context plans so they never starve captured plans under
  // tight plan_floor_bytes headroom.
  // Joined prompts have a distinct lowering from the same total number
  // of rows on one slot. Warm both output modes of the short read class,
  // after decode graphs, so requesting logprobs does not pay to lower
  // a second prefill plan on the first generation.
  if (history_only_ && max_rows_ >= kShortPrompt) {
    for (const auto w : kWidths) {
      if (w > slots_) continue;
      add_composed(0, planner::Phase::kPrefill, w, kShortPrompt, 1U, device_greedy_, false, false,
                   en::ModelRunner::PrewarmItem::Capture::kNone, 0U);
      if (device_greedy_) {
        add_composed(0, planner::Phase::kPrefill, w, kShortPrompt, 1U, false, false, false,
                     en::ModelRunner::PrewarmItem::Capture::kNone, 0U);
      }
    }
  }
  const std::uint32_t prewarmed_chunk = add_doubled_prefill();
  add_tail_prefill();
  for (const auto& draft : mode.drafters) {
    if (!draft.catch_up || draft.shape != en::DrafterSpec::Shape::kAutoregressive ||
        draft.anchored || draft.borrows_target) {
      continue;
    }
    if (draft.stage >= runner_->slots().stages()) continue;
    const std::uint32_t draft_ctx = runner_->slots().context(draft.stage);
    const std::uint32_t draft_cap = std::min(runner_->slots().layout(draft.stage).max_rows,
                                             draft_ctx > 1U ? draft_ctx - 1U : 0U);
    if (draft_cap == 0U) continue;
    if (max_rows_ > 1U) {
      add_composed(draft.stage, planner::Phase::kDraft, 1U, std::min(max_rows_ - 1U, draft_cap), 0U,
                   false, false, false, en::ModelRunner::PrewarmItem::Capture::kNone);
    }
    if (prewarmed_chunk > max_rows_ && prewarmed_chunk > 1U) {
      add_composed(draft.stage, planner::Phase::kDraft, 1U,
                   std::min(prewarmed_chunk - 1U, draft_cap), 0U, false, false, false,
                   en::ModelRunner::PrewarmItem::Capture::kNone);
    }
    for (const std::uint32_t drain_rows : {4U, 8U, 16U}) {
      if (drain_rows <= draft_cap) {
        add_composed(draft.stage, planner::Phase::kDraft, 1U, drain_rows, 0U, false, false, false,
                     en::ModelRunner::PrewarmItem::Capture::kNone);
      }
    }
  }
  if (items.empty()) return {};
  const auto report = runner_->PrewarmHotPlans(items, stop);
  if (!report) return Error(report.error());
  if (stopped != nullptr) *stopped = report->stopped;
  if (log_ && (report->planned != 0 || report->captured != 0 || report->skipped != 0)) {
    log_(std::format("model {}: prewarmed {} hot plans and {} graphs ({} skipped{}) in {:.2f} s{}",
                     name_, report->planned, report->captured, report->skipped,
                     report->first_skip.empty() ? "" : ": " + report->first_skip, report->seconds,
                     report->stopped ? " (stopped for work)" : ""));
  }
  return {};
}

Status Llm::RecoverInPlace() {
  if (auto built = Built(); !built) return built;
  // Each slot it discards loses its state there: the retention hook hears
  // of it first (M6 R4) as a fault, so its entries end, own ones too
  // (R5b2b: nothing vouches for the blocks the faulted step wrote beside),
  // their claims drop and the discard frees their blocks instead of leaving
  // them detached to a claim that then ends.
  auto discarded = runner_->slots().RecoverInPlace([this](std::uint32_t slot) {
    // In-process runner recovery drops conversations' state.
    if (slot < branch_count_) {
      SourceChanged(slot == 0 ? default_branch_ : *extra_branches_[slot - 1], SourceChange::kEnded);
    }
  });
  if (!discarded) return std::unexpected(discarded.error());
  ForgetDiscarded(*discarded);
  reset_.fill(true);
  // The lifecycle's recovery drops every plan (its drop_plans); again here
  // in case it kept every slot.
  runner_->DropPlans();
  return {};
}

GraphCounts Llm::graphs() const {
  if (!runner_) return {};
  const en::GraphStats& g = runner_->graph_stats();
  return {.eager = g.eager,
          .captured = g.captured,
          .replayed = g.replayed,
          .refused = g.refused,
          .kept = runner_->plans().graphs()};
}

std::string Llm::violations() const {
  return runner_ ? runner_->coverage().first_violation : std::string();
}

std::string Llm::extra() const {
  return std::format(
      R"({{"engine":"component","architecture":"{}","slots":{},"speculative":{},"verify_rows":{},"prefill_steps":{},"prefill_chunks":{},"prefill_rows":{},"joined_prefill_steps":{},"joined_prefill_rows":{},"joined_causal_steps":{},"joined_causal_rows":{},"joined_waves":{},"joined_units":{},"speculative_units":{},"drafted":{},"accepted":{},"discarded":{},"budget_trimmed":{},"greedy_tokens":{},"sampled_tokens":{},"sampled_verify_rows":{},"scored_rows":{},"head_rows":{},"history_calls":{},"history_extends":{},"history_rebuilds":{},"history_ns":{},"reads_head_rows":{},"waves":[{}],"runner":{}}})",
      architecture_, slots_, speculate_, verify_rows_, counts_.prefill_steps,
      counts_.prefill_chunks, counts_.prefill_rows, counts_.joined_prefill_steps,
      counts_.joined_prefill_rows, counts_.joined_causal_steps, counts_.joined_causal_rows,
      counts_.joined_waves, counts_.joined_units, counts_.speculative_units, counts_.drafted,
      counts_.accepted, counts_.discarded, counts_.budget_trimmed, counts_.greedy_tokens,
      counts_.sampled_tokens, counts_.sampled_verify_rows, counts_.scored_rows, counts_.head_rows,
      counts_.history_calls, counts_.history_extends, counts_.history_rebuilds, counts_.history_ns,
      head_rows_, WaveFormsJson(), runner_ ? runner_->report_json() : std::string("{}"));
}

std::string Llm::WaveFormsJson() const {
  std::string out;
  for (std::uint32_t w = 1; w < wave_forms_.size(); ++w) {
    const WaveForms& f = wave_forms_[w];
    if (f.speculative + f.plain + f.lone_speculative + f.lone_plain == 0) continue;
    const auto cost = [&](bool sampled) { return wave_mode_ ? wave_mode_->cost(w, sampled) : 0.0; };
    const auto kept = [&](bool sampled) { return wave_mode_ ? wave_mode_->kept(w, sampled) : 0.0; };
    out += std::format(
        R"({}{{"width":{},"speculative":{},"plain":{},"explored_speculative":{},"explored_plain":{},"lone_speculative":{},"lone_plain":{},"timed_speculative":{},"timed_plain":{},"unsteady":{},"full_members":{},"cut_members":{},"cost":{:.3f},"kept":{:.3f},"sampled_cost":{:.3f},"sampled_kept":{:.3f}}})",
        out.empty() ? "" : ",", w, f.speculative, f.plain, f.explored_speculative, f.explored_plain,
        f.lone_speculative, f.lone_plain, f.timed_speculative, f.timed_plain, f.unsteady,
        f.full_members, f.cut_members, cost(false), kept(false), cost(true), kept(true));
  }
  return out;
}

// ------------------------------------------------------------------ the LLM

void Llm::Defaults(chat::Conversation& conversation) const {
  if (conversation.enable_thinking) return;
  if (!chat_.thinking) {
    conversation.enable_thinking = false;
  } else if (chat_.default_thinking) {
    conversation.enable_thinking = chat_.default_thinking;
  }
}

Status Llm::CheckConversation(const chat::Conversation& conversation) const {
  if (!chat_.thinking && conversation.enable_thinking.value_or(false)) {
    return Error(std::format("{}'s thought-channel output is not served yet", name_));
  }
  if (!tool_format() && !conversation.tools.empty()) {
    return Error(std::format("{}'s generated tool calls are not served yet", name_));
  }
  return {};
}

void Llm::CatchUpPrompt(std::span<const en::PromptCatchUp> chunks) {
  if (chunks.empty() || !speculative_) return;
  catching_up_ = chunks;
  speculative_->CatchUpPrompt(chunks);
  catching_up_ = {};
}

Status Llm::SelectBranches(std::span<Branch* const> active) {
  if (auto built = Built(); !built) return built;
  if (active.size() > slots()) return Error(std::format("too many {} conversation owners", name_));
  std::array<std::uint32_t, en::kMaxRequestSlots> ids{};
  for (std::size_t i = 0; i < active.size(); ++i) {
    if (active[i] == nullptr || &active[i]->model() != this) {
      return Error(std::format("a conversation that is not {}'s", name_));
    }
    ids[i] = Slot(*active[i]);
    if (ids[i] >= slots()) return Error("conversation exceeds the negotiated slot range");
  }
  auto selected = runner_->ApplyState(en::ModelRunner::StateAction::kSelect,
                                      std::span(ids).first(active.size()));
  if (selected) active_branches_.assign(active.begin(), active.end());
  return selected;
}

std::uint32_t Llm::StatePositions(const Branch& branch) const {
  return runner_ ? runner_->slots().positions(Slot(branch)) : 0;
}

std::expected<std::uint64_t, std::string> Llm::StateBytesThrough(std::uint32_t positions) const {
  if (!runner_) return std::unexpected(std::format("{} is not built", name_));
  const en::SlotLifecycle& slots = runner_->slots();
  std::uint64_t total = 0;
  for (std::size_t s = 0; s < slots.stages(); ++s) {
    const model::StateLayoutDerived& layout = slots.layout(s);
    auto used =
        model::UsedThrough(layout, std::min(positions, layout.context), slots.read_align(s));
    if (!used) {
      return std::unexpected(std::format("{}'s stage {} state through {} positions: {}", name_, s,
                                         positions, used.error()));
    }
    std::vector<en::LiveState::Range> ranges;
    ranges.reserve(used->size());
    for (const auto& r : *used)
      ranges.push_back({.region = 0, .offset = r.offset, .bytes = r.bytes});
    auto bytes = slots.live(0, s).UsedBytesOf(ranges);
    if (!bytes) {
      return std::unexpected(std::format("{}'s stage {} state through {} positions: {}", name_, s,
                                         positions, bytes.error()));
    }
    total += *bytes;
  }
  return total;
}

std::size_t Llm::generation_wave_capacity() const { return slots(); }

std::size_t Llm::prefill_wave_capacity() const {
  return caps_.join_prefill ? std::min<std::size_t>(slots(), std::max(caps_.max_segments, 1U)) : 1;
}

bool Llm::CompatiblePrefill(std::uint32_t past, std::uint32_t rows, std::uint32_t peer_past,
                            std::uint32_t peer_rows, bool want_head, bool peer_want_head) const {
  return composer_ &&
         composer_->CanJoinPrefill(past, rows, want_head, peer_past, peer_rows, peer_want_head);
}

std::uint32_t Llm::StepTokenBoundFor(const Branch& /*branch*/, std::uint32_t left,
                                     bool speculative) const {
  return std::min(left, speculative ? verify_rows_ : 1U);
}

// ------------------------------------------------------------- D-105

std::expected<std::optional<base::Sha256Digest>, std::string> Llm::ExecutionIdentity() const {
  if (!runner_) return std::unexpected("the execution source is not set up");
  auto actual = runner_->ExecutionIdentity();
  if (!actual) return std::unexpected(actual.error());
  if (*actual != execution_identity_)
    return std::unexpected("the execution identity changed after setup");
  return execution_identity_;
}

std::string Llm::KeptLayout() const {
  return runner_ ? runner_->slots().kept_layout_id() : std::string();
}

std::vector<const en::LiveState*> Llm::KeptLivesFor(const Branch& branch) const {
  std::vector<const en::LiveState*> out;
  if (!runner_) return out;
  for (std::size_t s = 0; s < runner_->slots().stages(); ++s) {
    out.push_back(&runner_->slots().live(Slot(branch), s));
  }
  return out;
}

bool Llm::KeptWholeFor(const Branch& branch) const {
  return runner_ && runner_->slots().kept_whole(Slot(branch));
}

bool Llm::OwedFor(const Branch& branch) const {
  return runner_ && runner_->slots().owed(Slot(branch));
}

void Llm::SetStageSpillPlaces(const StageSpillPlace& place) { stage_place_ = place; }

// ------------------------------------------------------------- outputs

std::expected<std::size_t, std::string> Llm::HeadRows(std::span<const std::byte> outputs) const {
  const std::size_t row = std::size_t{logit_width_} * sizeof(float);
  if (row == 0 || outputs.empty() || outputs.size() % row != 0) {
    return Error(std::format("{}'s step returned {} output bytes, not rows of {} logits", name_,
                             outputs.size(), logit_width_));
  }
  return outputs.size() / row;
}

std::expected<std::span<const float>, std::string> Llm::LogitsRow(
    std::span<const std::byte> outputs, std::size_t row) const {
  auto rows = HeadRows(outputs);
  if (!rows) return std::unexpected(rows.error());
  if (row >= *rows) return Error(std::format("{}'s step returned no row {}", name_, row));
  const std::size_t width = logit_width_;
  const std::byte* at = outputs.data() + (row * width * sizeof(float));
  if (reinterpret_cast<std::uintptr_t>(at) % alignof(float) != 0)
    return Error(std::format("{}'s step returned misaligned logits", name_));
  return std::span(reinterpret_cast<const float*>(at), width);
}

// ------------------------------------------------------------- decoding

// Queries both the branch's own HistoryIndex and the process-wide
// CrossHistoryPool using the last <= 32 tokens of `[...history, ...drafted]`,
// enforcing `excluded_history_tokens_` (media-token guard) and longest-suffix
// tie-breaking: own wins on `own.match_len >= cross.match_len` when
// unambiguous; cross wins whenever unambiguous and `cross.match_len >
// own.match_len` (even if own was ambiguous at a shorter match length).
en::HistoryProposal Llm::HistoryProposalsMatch(Branch& branch,
                                               std::span<const std::int32_t> history,
                                               std::span<const std::int32_t> drafted,
                                               std::size_t want, std::size_t min_match_own,
                                               std::size_t min_match_cross) {
  en::HistoryProposal result;
  // Only propose. The usual history-copy verifier still judges every token.
  if (auto tokens = branch.prediction_.lock()) {
    result = en::PredictedContinuation(*tokens, branch.prediction_start_, history, drafted, want,
                                       logit_width_, excluded_history_tokens_, min_match_own);
    if (!result.tokens.empty()) return result;
  }
  if (want == 0 || (history.empty() && drafted.empty())) return result;
  const auto started = std::chrono::steady_clock::now();

  std::array<std::int32_t, execution::HistoryIndex::kMaxSuffixMatch> query_buf{};
  std::span<const std::int32_t> query;
  if (drafted.empty()) {
    const std::size_t n = std::min(history.size(), execution::HistoryIndex::kMaxSuffixMatch);
    query = history.last(n);
  } else if (drafted.size() >= execution::HistoryIndex::kMaxSuffixMatch) {
    query = drafted.last(execution::HistoryIndex::kMaxSuffixMatch);
  } else {
    const std::size_t h_take =
        std::min(history.size(), execution::HistoryIndex::kMaxSuffixMatch - drafted.size());
    if (h_take > 0) {
      std::copy_n(history.end() - static_cast<std::ptrdiff_t>(h_take), h_take, query_buf.begin());
    }
    std::copy(drafted.begin(), drafted.end(),
              query_buf.begin() + static_cast<std::ptrdiff_t>(h_take));
    query = std::span<const std::int32_t>(query_buf.data(), h_take + drafted.size());
  }

  execution::HistoryMatch own;
  if (!history.empty() && FundHistoryIndex(branch, history.size(), /*granted=*/true)) {
    const auto synced = branch.history_index_.Sync(history);
    own = branch.history_index_.ProposeMatch(
        history, want,
        {.min_ngram = std::max<std::size_t>(min_match_own, execution::HistoryIndex::kMinNgram),
         .query_suffix = drafted.empty() ? std::span<const std::int32_t>{} : query,
         .excluded_tokens = excluded_history_tokens_});
    counts_.history_extends += synced == execution::HistoryIndex::Synced::kExtended ? 1 : 0;
    counts_.history_rebuilds += synced == execution::HistoryIndex::Synced::kRebuilt ? 1 : 0;
  } else if (!history.empty()) {
    DropHistoryIndex(branch, /*settle=*/false);  // mid-unit: release only
  }

  execution::HistoryMatch cross;
  if (!tokenizer_fingerprint_.empty()) {
    cross = cross_history_pool().ProposeMatch(
        CrossHistoryKeyFor(branch), branch.conv_id_, query, want,
        {.min_ngram = std::max<std::size_t>(min_match_cross, execution::HistoryIndex::kMinNgram),
         .excluded_tokens = excluded_history_tokens_});
  }

  ++counts_.history_calls;
  counts_.history_ns +=
      static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now() - started)
                                     .count());

  const bool own_ok = !own.ambiguous && !own.proposals.empty();
  const bool cross_ok = !cross.ambiguous && !cross.proposals.empty();
  const execution::HistoryMatch* chosen = nullptr;
  execution::ProposalSource source = execution::ProposalSource::kHistoryCopy;
  if (own_ok && (!cross_ok || own.match_len >= cross.match_len)) {
    chosen = &own;
    source = execution::ProposalSource::kHistoryCopy;
  } else if (cross_ok && cross.match_len > own.match_len) {
    chosen = &cross;
    source = execution::ProposalSource::kCrossHistory;
  }
  if (chosen == nullptr) return result;

  result.match_len = chosen->match_len;
  result.source = source;
  result.tokens.reserve(chosen->proposals.size());
  for (const auto& p : chosen->proposals) {
    if (p.token < 0 || std::cmp_greater_equal(p.token, logit_width_)) break;
    result.tokens.push_back(p.token);
  }
  return result;
}

std::vector<std::int32_t> Llm::HistoryProposals(Branch& branch,
                                                std::span<const std::int32_t> history,
                                                std::uint32_t want) {
  return HistoryProposalsMatch(branch, history, {}, want).tokens;
}

// Whether a unit with this history speculates: always with a drafter; without
// one, when its history proposes something. A sampled owner speculates on
// history copies (point masses, exact under the sampled verdict) only where
// its verify is drawn on the device (SampSpec: a host verdict reads back
// every row); SampledSpeculation::kPlain decodes every sampled owner plain.
bool Llm::SpeculatesFrom(std::span<const std::int32_t> history, Branch& branch, bool need_logits) {
  if (branch.HostOnly()) return false;
  if (!speculate_ || drafter_pending_) return false;
  if (sampling(branch) && sampled_spec_ == SampledSpeculation::kPlain) return false;
  if (!history_only_) {
    // Hybrid mode: fund the history index at Prepare time (where the token pool
    // may grow its grant) so mid-unit HistoryProposals can use it; a refusal
    // costs only history proposals, never the drafter.
    if (has_history_ &&
        !(branch.tool_sampling_ != nullptr && !branch.tool_sampling_->certain().empty())) {
      if (!FundHistoryIndex(branch, history.size(), /*granted=*/false)) {
        DropHistoryIndex(branch);
      }
    }
    return true;
  }
  // A forced span (a tool call's certain tokens) runs plain whatever its history
  // says, so it neither needs nor asks a wave to verify (the wave splits it off).
  if (branch.tool_sampling_ != nullptr && !branch.tool_sampling_->certain().empty()) return false;
  if (sampling(branch) && !DeviceSampledVerify(branch, need_logits)) return false;
  if (speculative_ && speculative_->HistoryDraftDepth(Slot(branch)) == 0U) return false;
  // Funded here, where the token pool may grow its grant (a step's Prepare);
  // a refusal costs only this step's proposals.
  if (!FundHistoryIndex(branch, history.size(), /*granted=*/false)) {
    DropHistoryIndex(branch);
    return false;
  }
  return !HistoryProposals(branch, history, 1).empty();
}

en::DecodingPolicy Llm::Policy() {
  en::DecodingPolicy policy;
  policy.confidence_early_stop = min_draft_confidence_ > 0.0f;
  if (has_history_) {
    policy.history_propose = [this](std::uint32_t slot, std::span<const std::int32_t> history,
                                    std::uint32_t want) -> std::vector<std::int32_t> {
      const auto branch = this->branch(slot);
      // A sampled owner's copies are point masses its verdict judges exactly.
      if (!branch || anchor_only_[slot]) return {};
      auto given = HistoryProposalsMatch(**branch, history, {}, want);
      history_given_.at(slot) =
          static_cast<std::uint32_t>(std::min<std::size_t>(given.tokens.size(), want));
      history_source_.at(slot) = given.source;
      return given.tokens;
    };
    policy.history_propose_match = [this](std::uint32_t slot, std::span<const std::int32_t> history,
                                          std::span<const std::int32_t> drafted, std::size_t want,
                                          std::size_t min_match_own,
                                          std::size_t min_match_cross) -> en::HistoryProposal {
      const auto branch = this->branch(slot);
      if (!branch || anchor_only_[slot]) return {};
      auto given =
          HistoryProposalsMatch(**branch, history, drafted, want, min_match_own, min_match_cross);
      history_given_.at(slot) =
          static_cast<std::uint32_t>(std::min<std::size_t>(given.tokens.size(), want));
      history_source_.at(slot) = given.source;
      return given;
    };
  }
  policy.trim_drafts = [this](std::uint32_t slot, std::size_t keep) {
    if (draft_proposals_.at(slot).size() > keep) {
      draft_proposals_.at(slot).resize(keep);
    }
    if (draft_confidences_.at(slot).size() > keep) {
      draft_confidences_.at(slot).resize(keep);
    }
  };
  // A drafter's proposal a row: its head's most likely token (or sampled draft
  // under stochastic sampling).
  // (A drafter that returns its next features has them after its logits.)
  policy.propose = [this](std::uint32_t slot, std::size_t drafter,
                          std::span<const std::byte> outputs, std::uint32_t want,
                          std::span<const float> confidences)
      -> std::expected<std::vector<std::int32_t>, std::string> {
    if (drafter >= drafter_specs_.size()) return Error("unknown drafter output mode");
    // A drafter is handling this slot (any earlier hybrid preemption probe did
    // not fire), so clear history_given_ before judge classifies the source.
    history_given_.at(slot) = 0;
    const auto b = this->branch(slot);
    // The drafter's per-row confidences of `rows` proposals, from the step's
    // typed confidence output (none: the drafter has no confidence head).
    const auto confidences_of =
        [&](std::size_t rows) -> std::expected<std::span<const float>, std::string> {
      if (confidences.empty()) return std::span<const float>{};
      auto checked = execution::DraftConfidences(confidences, static_cast<std::uint32_t>(rows));
      if (!checked) return Error(std::format("{}'s draft: {}", name_, checked.error()));
      return *checked;
    };
    const bool drafter_supports_sampled_readback = [&]() {
      const auto& d = drafter_specs_[drafter];
      if (!d.device_tokens || d.point_mass) return false;
      const bool identity = !d.head_ids || d.head_ids->empty();
      const bool injective =
          !identity && d.head_ids->size() > 1 && (*d.head_ids)[0] != (*d.head_ids)[1];
      return identity || injective;
    }();
    std::vector<float> retained_draft_logits;
    // A device-sampled verify judges point masses (the device argmax): a row
    // read back for a peer is dropped.
    const bool point_mass = verify_sampled_.at(slot);
    if (drafter_supports_sampled_readback && b && sampling(**b) && runner_ &&
        en::TakeDraftLogitsReadback(*runner_, slot, retained_draft_logits) && !point_mass) {
      outputs = std::as_bytes(std::span<const float>(retained_draft_logits));
    } else if (drafter_specs_[drafter].device_tokens) {
      if (want == 0 || outputs.size() < std::size_t{want} * sizeof(std::int32_t))
        return Error("a draft returned fewer native tokens than requested");
      std::vector<std::int32_t> tokens(want);
      std::memcpy(tokens.data(), outputs.data(), tokens.size() * sizeof(tokens.front()));
      for (const auto token : tokens)
        if (token < 0 || std::cmp_greater_equal(token, logit_width_))
          return Error("a draft returned a token outside the target vocabulary");
      // The drafter's per-row confidences, for the wave's admission
      // (policy.admit) and the calibration record.
      auto confs = confidences_of(want);
      if (!confs) return std::unexpected(confs.error());
      auto& slot_confs = draft_confidences_.at(slot);
      slot_confs.insert(slot_confs.end(), confs->begin(), confs->end());
      auto& slot_proposals = draft_proposals_.at(slot);
      if (slot_proposals.empty() && b) {
        (*b)->draft_logits_scratch_.clear();
        (*b)->draft_kept_q_scratch_.clear();
      }
      const std::uint64_t base_pos = std::uint64_t{runner_->slots().positions(slot)} + 1;
      slot_proposals.reserve(slot_proposals.size() + tokens.size());
      for (const auto tok : tokens) {
        slot_proposals.push_back(DraftProposalMeta{.kind = DraftProposalKind::kPointMass,
                                                   .token = tok,
                                                   .position = base_pos + slot_proposals.size(),
                                                   .logits_offset = 0,
                                                   .logits_size = 0});
      }
      return tokens;
    }
    const auto& drafter_spec = drafter_specs_[drafter];
    auto checked_width = en::DrafterHeadRows(drafter_spec, logit_width_);
    if (!checked_width) return Error(checked_width.error());
    const std::size_t width = *checked_width;
    const std::size_t row_bytes = width * sizeof(float);
    const std::size_t rows =
        row_bytes == 0 ? 0 : std::min<std::size_t>(outputs.size() / row_bytes, want);
    if (rows == 0) {
      return Error(std::format("{}'s draft returned {} output bytes, no row of {} logits", name_,
                               outputs.size(), logit_width_));
    }
    auto& slot_proposals = draft_proposals_.at(slot);
    if (slot_proposals.empty() && b) {
      (*b)->draft_logits_scratch_.clear();
      (*b)->draft_kept_q_scratch_.clear();
    }
    struct ProposalLoopRollback {
      std::vector<DraftProposalMeta>& proposals;
      std::vector<float>* logits_scratch = nullptr;
      std::vector<execution::SamplingCandidate>* kept_q_scratch = nullptr;
      std::vector<float>& confidences;
      std::size_t initial_proposals = 0;
      std::size_t initial_logits = 0;
      std::size_t initial_kept_q = 0;
      std::size_t initial_confidences = 0;
      bool committed = false;
      ProposalLoopRollback(std::vector<DraftProposalMeta>& p, std::vector<float>* ls,
                           std::vector<execution::SamplingCandidate>* kq, std::vector<float>& c,
                           std::size_t ip, std::size_t il, std::size_t ikq, std::size_t ic)
          : proposals(p),
            logits_scratch(ls),
            kept_q_scratch(kq),
            confidences(c),
            initial_proposals(ip),
            initial_logits(il),
            initial_kept_q(ikq),
            initial_confidences(ic) {}
      ProposalLoopRollback(const ProposalLoopRollback&) = delete;
      ProposalLoopRollback& operator=(const ProposalLoopRollback&) = delete;
      ProposalLoopRollback(ProposalLoopRollback&&) = delete;
      ProposalLoopRollback& operator=(ProposalLoopRollback&&) = delete;
      ~ProposalLoopRollback() {
        if (!committed) {
          proposals.resize(initial_proposals);
          if (logits_scratch != nullptr) {
            logits_scratch->resize(initial_logits);
          }
          if (kept_q_scratch != nullptr) {
            kept_q_scratch->resize(initial_kept_q);
          }
          confidences.resize(initial_confidences);
        }
      }
    } rollback_guard{
        slot_proposals,
        b ? &(*b)->draft_logits_scratch_ : nullptr,
        b ? &(*b)->draft_kept_q_scratch_ : nullptr,
        draft_confidences_.at(slot),
        slot_proposals.size(),
        b ? (*b)->draft_logits_scratch_.size() : 0,
        b ? (*b)->draft_kept_q_scratch_.size() : 0,
        draft_confidences_.at(slot).size(),
    };
    const std::size_t max_rows = rows;
    {
      auto confs = confidences_of(rows);
      if (!confs) return std::unexpected(confs.error());
      auto& slot_confs = draft_confidences_.at(slot);
      slot_confs.insert(slot_confs.end(), confs->begin(), confs->end());
    }
    // A head's rows that are its tokens (no selected-ID map): only the
    // tokenizer's, as a bounded device argmax proposes (RE-050). A padding
    // row's proposal would only be refused by every verdict.
    const bool identity = !drafter_spec.head_ids || drafter_spec.head_ids->empty();
    const bool injective_shortlist = !identity && drafter_spec.head_ids->size() > 1 &&
                                     (*drafter_spec.head_ids)[0] != (*drafter_spec.head_ids)[1];
    const std::size_t vocabulary = tokenizer_ ? tokenizer_->size() : 0;
    const std::size_t full_vocab =
        vocabulary != 0 && vocabulary < logit_width_ ? vocabulary : logit_width_;
    std::vector<std::int32_t> proposed;
    const std::uint64_t base_pos = std::uint64_t{runner_->slots().positions(slot)} + 1;
    for (std::size_t i = 0; i < max_rows; ++i) {
      auto row = std::span(reinterpret_cast<const float*>(outputs.data() + (i * row_bytes)), width);
      if (identity) row = execution::VocabularyRow(row, vocabulary);
      const std::uint64_t position = base_pos + slot_proposals.size();
      std::uint32_t selected_index = 0;
      std::int32_t selected_token = 0;
      bool sampled_distribution = false;
      std::size_t sampled_offset = 0;
      std::size_t sampled_size = 0;
      std::size_t kept_q_offset = 0;
      std::size_t kept_q_size = 0;
      if (b && sampling(**b) && !point_mass && (identity || injective_shortlist)) {
        auto& scratch_logits = (*b)->draft_logits_scratch_;
        auto& kept_q_scratch = (*b)->draft_kept_q_scratch_;
        auto& row_kept_q = (*b)->draft_scratch_;
        const bool direct_row = identity && row.size() >= full_vocab;
        if (auto prepared = PrepareSamplingScratchFor(**b, direct_row ? row.size() : full_vocab);
            !prepared) {
          return std::unexpected(prepared.error());
        }
        const std::size_t row_base = scratch_logits.size();
        std::span<const float> draft_vocab{};
        if (direct_row) {
          draft_vocab = row;
        } else {
          scratch_logits.resize(row_base + full_vocab, -std::numeric_limits<float>::infinity());
          if (identity) {
            std::copy(row.begin(), row.end(),
                      scratch_logits.begin() + static_cast<std::ptrdiff_t>(row_base));
          } else {
            for (std::size_t k = 0; k < row.size() && k < drafter_spec.head_ids->size(); ++k) {
              const std::int32_t tid = (*drafter_spec.head_ids)[k];
              if (tid >= 0 && std::cmp_less(tid, full_vocab)) {
                scratch_logits[row_base + static_cast<std::size_t>(tid)] = row[k];
              }
            }
          }
          draft_vocab = std::span<const float>(scratch_logits.data() + row_base, full_vocab);
        }
        row_kept_q.clear();
        auto sampled = execution::SampleDraft(
            draft_vocab, *(*b)->sampling_, {.seed = (*b)->seed_, .stream = 0, .position = position},
            (*b)->scratch_, row_kept_q);
        if (!sampled) {
          return Error(std::format("sampling: {}", execution::SamplingErrorName(sampled.error())));
        }
        selected_token = *sampled;
        const std::size_t kept_q_budget =
            (verify_rows_ > 1 ? static_cast<std::size_t>(verify_rows_ - 1) : 0) *
            execution::kMaxCachedKeptQ;
        if (!row_kept_q.empty() && row_kept_q.size() <= execution::kMaxCachedKeptQ &&
            kept_q_scratch.size() + row_kept_q.size() <= kept_q_budget) {
          if (!direct_row) {
            scratch_logits.resize(row_base);
          }
          kept_q_offset = kept_q_scratch.size();
          kept_q_scratch.insert(kept_q_scratch.end(), row_kept_q.begin(), row_kept_q.end());
          kept_q_size = row_kept_q.size();
          sampled_distribution = true;
        } else if (!row_kept_q.empty()) {
          if (direct_row) {
            sampled_offset = row_base;
            sampled_size = row.size();
            scratch_logits.insert(scratch_logits.end(), row.begin(), row.end());
          } else {
            sampled_offset = row_base;
            sampled_size = full_vocab;
          }
          kept_q_offset = 0;
          kept_q_size = 0;
          sampled_distribution = true;
        } else if (!direct_row) {
          scratch_logits.resize(row_base);
        }
      } else {
        selected_index = static_cast<std::uint32_t>(Argmax(row));
        auto token = en::DrafterHeadToken(drafter_spec, selected_index, logit_width_);
        if (!token) return Error(token.error());
        selected_token = *token;
      }
      if (selected_token < 0 || std::cmp_greater_equal(selected_token, logit_width_)) {
        return Error("a draft returned a token outside the target vocabulary");
      }
      proposed.push_back(selected_token);
      if (sampled_distribution) {
        slot_proposals.push_back(DraftProposalMeta{.kind = DraftProposalKind::kSampledDistribution,
                                                   .token = selected_token,
                                                   .position = position,
                                                   .logits_offset = sampled_offset,
                                                   .logits_size = sampled_size,
                                                   .kept_q_offset = kept_q_offset,
                                                   .kept_q_size = kept_q_size});
      } else {
        slot_proposals.push_back(DraftProposalMeta{.kind = DraftProposalKind::kPointMass,
                                                   .token = selected_token,
                                                   .position = position,
                                                   .logits_offset = 0,
                                                   .logits_size = 0,
                                                   .kept_q_offset = 0,
                                                   .kept_q_size = 0});
      }
    }
    rollback_guard.committed = true;
    return proposed;
  };
  // The wave's admission of its drafts (confidence-budgeted verification,
  // docs/experiments/m35-dspark-confidence-budget): with the drafter's
  // per-row confidence of every unit's proposals, the one verify checks the
  // prefix of each that the wave's budget chooses on this width's
  // calibrated costs (execution::ChooseWaveConfidenceBudgets; no clock is
  // read), or, without costs, the prefix min_draft_confidence admits. A
  // unit with fewer confidences than proposals (history-copy fill, or a
  // cascade beside a drafter without a confidence head) leaves the whole
  // wave as drafted.
  policy.admit = [this](std::span<const std::uint32_t> slots, std::span<std::uint32_t> keep,
                        std::uint32_t wave_width, std::size_t wave_band) {
    const std::size_t width = slots.size();
    const std::vector<double>* costs = width < budget_costs_.size() && !budget_costs_[width].empty()
                                           ? &budget_costs_[width]
                                           : nullptr;
    const bool live_moe_budget = width >= 1U && costs == nullptr && speculative_ &&
                                 speculative_->verify_width().is_moe() &&
                                 speculative_->mode().drafters.size() == 1U &&
                                 speculative_->mode().drafters[0].adaptive_verify;
    if (costs == nullptr && !live_moe_budget && min_draft_confidence_ <= 0.0f) return;
    std::vector<std::span<const float>> confs(width);
    for (std::size_t i = 0; i < width; ++i) {
      const auto& c = draft_confidences_.at(slots[i]);
      if (c.size() < keep[i]) return;
      confs[i] = std::span<const float>(c).first(keep[i]);
    }
    std::vector<std::uint32_t> admitted;
    if (costs != nullptr) {
      admitted = execution::ChooseWaveConfidenceBudgets(confs, *costs, min_draft_confidence_);
    } else if (live_moe_budget) {
      admitted = speculative_->verify_width().AdmitMoeConfidence(confs, wave_width, wave_band,
                                                                 min_draft_confidence_);
    }
    if (admitted.empty()) {
      if (min_draft_confidence_ <= 0.0f) return;
      admitted.resize(width);
      for (std::size_t i = 0; i < width; ++i)
        admitted[i] = execution::AdmitDraftsByConfidence(confs[i], min_draft_confidence_);
    }
    for (std::size_t i = 0; i < width; ++i) {
      keep[i] = std::min(keep[i], admitted[i]);
      auto& c = draft_confidences_.at(slots[i]);
      if (c.size() > keep[i]) c.resize(keep[i]);
      auto& proposals = draft_proposals_.at(slots[i]);
      if (proposals.size() > keep[i]) proposals.resize(keep[i]);
      counts_.budget_trimmed += confs[i].size() - keep[i];
    }
  };
  // The verdict: each draft kept while the model keeps it (greedy agreement,
  // or speculative sampling seeded by its position), then the token in place
  // of the first one refused, or after the last.
  policy.judge =
      [this](std::uint32_t slot, std::uint32_t pos, std::span<const std::int32_t> verified,
             std::span<const std::byte> outputs) -> std::expected<en::Verdict, std::string> {
    struct ClearDraftProposalsGuard {
      Llm& self;
      std::uint32_t slot;
      ClearDraftProposalsGuard(Llm& s, std::uint32_t sl) : self(s), slot(sl) {}
      ClearDraftProposalsGuard(const ClearDraftProposalsGuard&) = delete;
      ClearDraftProposalsGuard& operator=(const ClearDraftProposalsGuard&) = delete;
      ClearDraftProposalsGuard(ClearDraftProposalsGuard&&) = delete;
      ClearDraftProposalsGuard& operator=(ClearDraftProposalsGuard&&) = delete;
      ~ClearDraftProposalsGuard() {
        self.draft_proposals_.at(slot).clear();
        self.draft_confidences_.at(slot).clear();
      }
    } clear_guard{*this, slot};
    auto branch = this->branch(slot);
    if (!branch) return std::unexpected(branch.error());
    // The calibration screen's record (a diagnostic, set_draft_calibration_log):
    // the drafter's confidences of the judged draft rows and how many the
    // target kept. Not taught by a branch-depth verify (its rows are a tree).
    const auto record_calibration = [&](std::size_t judged_drafts, std::size_t accepted) {
      const auto& confs = draft_confidences_.at(slot);
      if (!draft_calibration_ || judged_drafts == 0) return;
      // A drafter without confidences (an MTP drafter's) records its
      // acceptance of every judged row.
      const std::size_t rows =
          confs.empty() ? judged_drafts : std::min(confs.size(), judged_drafts);
      std::ignore = draft_calibration_->Write(
          {.slot = slot,
           .wave = speculative_waves_,
           // The diagnostic's own clock: the screen's cost table reads it;
           // no schedule does.
           .micros =
               static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                              std::chrono::steady_clock::now().time_since_epoch())
                                              .count()),
           .wave_width = speculative_wave_width_,
           .position = pos,
           .accepted = static_cast<std::uint32_t>(std::min(accepted, rows)),
           .sampled = sampling(**branch),
           .confidences = std::span<const float>(confs).first(confs.empty() ? 0 : rows),
           .judged = static_cast<std::uint32_t>(rows)});
    };
    if (verify_tokens_.at(slot)) {
      std::array<std::int32_t, 64> stack_tokens{};
      std::vector<std::int32_t> heap_tokens;
      std::span<std::int32_t> tokens;
      if (verified.size() <= stack_tokens.size()) {
        tokens = std::span<std::int32_t>(stack_tokens).first(verified.size());
      } else {
        heap_tokens.resize(verified.size());
        tokens = heap_tokens;
      }
      std::vector<execution::TokenScores> row_scores;
      const bool scored = verify_score_top_.at(slot) != 0;
      if (verify_sampled_.at(slot)) {
        // The device sampler's draw at each row (SampSpec, or T6a-3 greedy
        // device scoring at temperature 0): a point-mass draft is kept while
        // it equals the target's draw, and the first draw that differs
        // replaces it, as VerifyDraft judges it.
        constexpr std::size_t kRecordBytes = execution::kSampleRecordWords * sizeof(std::int32_t);
        if (verified.empty() || outputs.size() != verified.size() * kRecordBytes)
          return Error("a sampled verify returned inconsistent record counts");
        if (scored) row_scores.reserve(verified.size());
        for (std::size_t r = 0; r < verified.size(); ++r) {
          const auto rec_bytes = outputs.subspan(r * kRecordBytes, kRecordBytes);
          auto token = RecordToken(rec_bytes);
          if (!token) return std::unexpected(token.error());
          tokens[r] = *token;
          if (scored) {
            std::array<std::int32_t, execution::kSampleRecordWords> words{};
            std::memcpy(words.data(), rec_bytes.data(), kRecordBytes);
            row_scores.push_back(execution::ScoresOf(execution::UnpackSampleRecord(words)));
          }
        }
        if (sampling(**branch)) counts_.sampled_verify_rows += verified.size();
      } else {
        if (verified.empty() || outputs.size() != verified.size() * sizeof(std::int32_t))
          return Error("a verify returned inconsistent native token counts");
        std::memcpy(tokens.data(), outputs.data(), outputs.size());
      }
      for (const auto token : tokens)
        if (token < 0 || std::cmp_greater_equal(token, logit_width_))
          return Error("a verify returned a token outside the target vocabulary");
      const std::size_t drafts = JudgedDrafts(slot, verified.size());
      // SampSpec correctness guard: when fill_verify pads trailing filler
      // tokens onto a sampled branch, slice verified and tokens down to the
      // anchor + real judged drafts so trailing filler drafts are never
      // judged or accepted on a non-greedy branch.
      const std::size_t real_rows = sampling(**branch) ? (1U + drafts) : verified.size();
      const auto& read = read_rows_.at(slot);
      auto verdict = DeviceVerdict(**branch, verified.first(real_rows),
                                   std::span<const std::int32_t>(tokens).first(real_rows),
                                   read ? &*read : nullptr, nullptr);
      if (verdict && scored) {
        auto& kept_scores = verified_scores_.at(slot);
        kept_scores.clear();
        const std::size_t n = std::min(verdict->tokens.size(), row_scores.size());
        kept_scores.reserve(n);
        for (std::size_t r = 0; r < n; ++r) kept_scores.push_back(std::move(row_scores[r]));
      }
      if (verdict && !branch_depth_ && drafts > 0) {
        const std::size_t accepted_drafts =
            std::min<std::size_t>(verdict->keep > 0 ? verdict->keep - 1 : 0, drafts);
        const std::size_t neural_k =
            std::min<std::size_t>(draft_proposals_.at(slot).size(), drafts);
        if (neural_k > 0) {
          const std::size_t neural_acc = std::min(accepted_drafts, neural_k);
          BranchDecoding(**branch).ObserveDrafts(execution::ProposalSource::kLearnedDrafter,
                                                 static_cast<std::uint32_t>(neural_k),
                                                 static_cast<std::uint32_t>(neural_acc));
          record_calibration(neural_k, neural_acc);
          const std::size_t chained_b = drafts - neural_k;
          if (chained_b > 0 && accepted_drafts >= neural_k) {
            BranchDecoding(**branch).ObserveDrafts(
                history_source_.at(slot), static_cast<std::uint32_t>(chained_b),
                static_cast<std::uint32_t>(std::min(accepted_drafts - neural_k, chained_b)));
          }
        } else {
          const auto source = (has_history_ && history_given_.at(slot) > 0)
                                  ? history_source_.at(slot)
                                  : execution::ProposalSource::kLearnedDrafter;
          BranchDecoding(**branch).ObserveDrafts(source, static_cast<std::uint32_t>(drafts),
                                                 static_cast<std::uint32_t>(accepted_drafts));
          if (source == execution::ProposalSource::kLearnedDrafter) {
            record_calibration(drafts, accepted_drafts);
          }
        }
      }
      return verdict;
    }
    auto rows = HeadRows(outputs);
    if (!rows) return std::unexpected(rows.error());
    if (*rows != verified.size() || verified.empty()) {
      return Error(
          std::format("{}'s verify returned {} rows for {} tokens", name_, *rows, verified.size()));
    }
    std::vector<std::vector<float>>& kept_rows = verified_rows_.at(slot);
    kept_rows.clear();
    std::optional<chat::ToolSampling> tentative;
    if ((*branch)->tool_sampling_) tentative = *(*branch)->tool_sampling_;
    const auto& slot_draft_proposals = draft_proposals_.at(slot);
    std::uint32_t m = 0;
    std::uint32_t accepted_drafts = 0;
    std::int32_t next = -1;
    for (;; ++m) {
      auto row = LogitsRow(outputs, m);
      if (!row) return std::unexpected(row.error());
      const std::uint64_t position = std::uint64_t{pos} + m + 1;
      std::int32_t token = -1;
      if (m + 1 < verified.size()) {
        std::span<const float> draft_row{};
        std::span<const execution::SamplingCandidate> cached_kept_q{};
        if (m < slot_draft_proposals.size()) {
          const auto& meta = slot_draft_proposals[m];
          const auto& scratch_logits = (*branch)->draft_logits_scratch_;
          const auto& kept_q_scratch = (*branch)->draft_kept_q_scratch_;
          if (meta.kind == DraftProposalKind::kSampledDistribution &&
              meta.token == verified[m + 1] && meta.position == position) {
            if (meta.kept_q_size > 0 &&
                meta.kept_q_offset + meta.kept_q_size <= kept_q_scratch.size()) {
              cached_kept_q = std::span<const execution::SamplingCandidate>(kept_q_scratch)
                                  .subspan(meta.kept_q_offset, meta.kept_q_size);
            } else if (meta.logits_size > 0 &&
                       meta.logits_offset + meta.logits_size <= scratch_logits.size()) {
              draft_row = std::span<const float>(scratch_logits)
                              .subspan(meta.logits_offset, meta.logits_size);
            }
          }
        }
        auto keep = Keep(**branch, *row, verified[m + 1], position, token,
                         tentative ? &*tentative : nullptr, draft_row, cached_kept_q);
        if (!keep) return std::unexpected(keep.error());
        if (*keep) {
          ++accepted_drafts;
          if (tentative) {
            auto plan = tentative->Plan(verified[m + 1]);
            if (!plan) {
              (*branch)->tool_sampling_->Refuse();  // the request's refusal (B5)
              return Error(plan.error());
            }
            if (plan->tokens.size() != 1 || plan->tokens.front() != verified[m + 1]) {
              token = verified[m + 1];
              if (want_rows_.at(slot)) kept_rows.emplace_back(row->begin(), row->end());
              next = token;
              break;
            }
            if (auto accepted = tentative->Accept(verified[m + 1]); !accepted) {
              (*branch)->tool_sampling_->Refuse();
              return Error(accepted.error());
            }
          }
          // Stop at the first accepted natural terminator. Later verified rows
          // are paid native work, but do not extend this generation's lexical
          // cursor or get sampled after its already accepted end.
          const auto* session = (*branch)->generation_session_;
          token = session && session->IsStop(verified[m + 1], tentative ? &*tentative : nullptr)
                      ? verified[m + 1]
                      : -1;
        }
      } else {
        auto chosen = Choose(**branch, *row, position, tentative ? &*tentative : nullptr);
        if (!chosen) return std::unexpected(chosen.error());
        token = *chosen;
      }
      if (want_rows_.at(slot)) kept_rows.emplace_back(row->begin(), row->end());
      if (token >= 0) {
        next = token;
        break;
      }
    }
    if (const std::size_t drafts = JudgedDrafts(slot, verified.size());
        !branch_depth_ && drafts > 0) {
      const auto accepted = std::min<std::size_t>(accepted_drafts, drafts);
      const std::size_t neural_k = std::min<std::size_t>(slot_draft_proposals.size(), drafts);
      if (neural_k > 0) {
        const std::size_t neural_acc = std::min(accepted, neural_k);
        BranchDecoding(**branch).ObserveDrafts(execution::ProposalSource::kLearnedDrafter,
                                               static_cast<std::uint32_t>(neural_k),
                                               static_cast<std::uint32_t>(neural_acc));
        record_calibration(neural_k, neural_acc);
        const std::size_t chained_b = drafts - neural_k;
        if (chained_b > 0 && accepted >= neural_k) {
          BranchDecoding(**branch).ObserveDrafts(
              history_source_.at(slot), static_cast<std::uint32_t>(chained_b),
              static_cast<std::uint32_t>(std::min(accepted - neural_k, chained_b)));
        }
      } else {
        const auto source = (has_history_ && history_given_.at(slot) > 0)
                                ? history_source_.at(slot)
                                : execution::ProposalSource::kLearnedDrafter;
        BranchDecoding(**branch).ObserveDrafts(source, static_cast<std::uint32_t>(drafts),
                                               static_cast<std::uint32_t>(accepted));
        if (source == execution::ProposalSource::kLearnedDrafter) {
          record_calibration(drafts, accepted);
        }
      }
    }
    draft_proposals_.at(slot).clear();
    draft_confidences_.at(slot).clear();
    en::Verdict verdict{.keep = m + 1, .tokens = {}};
    verdict.tokens.assign(verified.begin() + 1, verified.begin() + 1 + m);
    verdict.tokens.push_back(next);
    return verdict;
  };
  // A refused device choice's head row, read back right after its step
  // (DeviceVerdict names it), for the host to choose from. Only install when
  // the runner retains head rows so plain models never carry a no-op callback.
  if (head_rows_) {
    policy.readback = [this](std::uint32_t slot, std::span<const std::int32_t> tokens,
                             std::span<const std::byte> outputs) -> std::optional<std::uint32_t> {
      auto branch = this->branch(slot);
      // A device choice is refused by the tool constraint, or when it is a
      // padding row past the tokenizer's vocabulary (RE-050), which the
      // device's argmax over the whole head can pick and the host never does.
      const auto vocabulary = tokenizer_ ? tokenizer_->size() : 0;
      if (!head_rows_ || !branch || ((*branch)->tool_sampling_ == nullptr && !PaddedHead()) ||
          tokens.empty() || outputs.size() != tokens.size() * sizeof(std::int32_t))
        return std::nullopt;
      std::vector<std::int32_t> chosen(tokens.size());
      std::memcpy(chosen.data(), outputs.data(), outputs.size());
      for (const auto token : chosen)
        if (token < 0 || std::cmp_greater_equal(token, logit_width_)) return std::nullopt;
      if ((*branch)->tool_sampling_ == nullptr &&
          std::ranges::all_of(chosen, [vocabulary](std::int32_t token) {
            return execution::InVocabulary(token, vocabulary);
          }))
        return std::nullopt;
      std::optional<std::uint32_t> refused;
      std::ignore = DeviceVerdict(**branch, tokens, chosen, nullptr, &refused);
      return refused;
    };
    policy.read = [this](std::uint32_t slot, std::uint32_t row,
                         std::expected<std::span<const std::byte>, std::string> logits) {
      auto& read = read_rows_.at(slot);
      read.emplace(HeadRow{.row = row});
      if (!logits) {
        read->logits = std::unexpected(std::move(logits.error()));
      } else if (logits->size() != std::size_t{logit_width_} * sizeof(float)) {
        read->logits = Error(std::format("{}'s head row read back {} bytes, not {} logits", name_,
                                         logits->size(), logit_width_));
      } else {
        read->logits->resize(logit_width_);
        std::memcpy(read->logits->data(), logits->data(), logits->size());
      }
      ++counts_.head_rows;
    };
  }
  // HDraft-b's diagnostic, installed only when its log is set (the service
  // sets it before Setup builds the policies), so a serving model never calls
  // it: per judged unit, the history rule's proposal length at the anchor, the
  // drafter's depth and its kept count.
  if (history_probe_) {
    policy.kept_probe = [this](std::uint32_t slot, std::size_t drafter, std::uint32_t depth,
                               std::uint32_t kept, bool complete) {
      if (slot < history_probes_.size())
        std::println(history_probe_.get(), "u {} {} {} {} {}", history_probes_[slot].length,
                     drafter, depth, kept, complete ? 1 : 0);
    };
    policy.history_probe = [this](std::uint32_t slot, std::span<const std::int32_t> history) {
      if (slot >= history_probes_.size()) return;
      auto& probe = history_probes_[slot];
      // Resolve earlier proposals whose committed tokens are all known (or
      // that a mismatch or a shorter history already settles).
      std::erase_if(probe.pending, [&](const HistoryProbe::Pending& p) {
        if (history.size() < p.at) return true;  // a new conversation
        std::size_t right = 0;
        while (right < p.tokens.size() && p.at + right < history.size() &&
               history[p.at + right] == p.tokens[right])
          ++right;
        const bool settled = right == p.tokens.size() || p.at + right < history.size();
        if (settled) std::println(history_probe_.get(), "h {} {}", p.tokens.size(), right);
        return settled;
      });
      probe.index.Sync(history);
      const auto proposed = probe.index.Propose(history, 8);
      probe.length = static_cast<std::uint32_t>(proposed.size());
      if (!proposed.empty()) {
        HistoryProbe::Pending p{.at = history.size(), .tokens = {}};
        for (const auto& d : proposed) p.tokens.push_back(d.token);
        probe.pending.push_back(std::move(p));
      }
    };
  }
  if (!drafter_specs_.empty() && drafter_specs_.front().adaptive_verify) {
    policy.profile = [this](std::uint32_t slot,
                            std::size_t) -> const execution::AcceptanceProfile* {
      const auto b = branch(slot);
      return b ? &BranchDecoding(**b).profile() : nullptr;
    };
  }
  if (branch_depth_ && !drafter_specs_.empty()) {
    policy.depth = [this](std::uint32_t slot, std::size_t) {
      const auto b = branch(slot);
      if (!b) return 0U;
      const auto maximum = drafter_specs_.front().max_depth;
      if (sampling(**b) || maximum < 3) {
        const auto recommended = BranchDecoding(**b).profile().RecommendWidth(
            execution::ProposalSource::kLearnedDrafter, std::min(2U, maximum));
        return static_cast<std::uint32_t>(std::max<std::size_t>(1, recommended));
      }
      return BranchDecoding(**b).Choose();
    };
    policy.observe = [this](std::uint32_t slot, std::size_t /*drafter*/, std::uint32_t depth,
                            std::uint32_t kept, bool complete) {
      const auto b = branch(slot);
      const std::uint32_t accepted = kept > 0 ? kept - 1 : 0;
      // The request's schedule: a greedy unit teaches its depth choice (and
      // its profile), a sampled one its profile only; a cut unit nothing.
      if (b && !sampling(**b)) {
        BranchDecoding(**b).Observe(depth, kept, complete);
      } else if (b && complete && kept != 0 && kept <= depth + 1) {
        BranchDecoding(**b).ObserveDrafts(execution::ProposalSource::kLearnedDrafter, depth,
                                          accepted);
      }
      // The calibration screen's record (a diagnostic): an adaptive-depth
      // drafter's judged drafts and how many the target kept (it has no
      // confidences).
      if (draft_calibration_ && b && depth != 0)
        std::ignore =
            draft_calibration_->Write({.slot = slot,
                                       .wave = speculative_waves_,
                                       .micros = static_cast<std::uint64_t>(
                                           std::chrono::duration_cast<std::chrono::microseconds>(
                                               std::chrono::steady_clock::now().time_since_epoch())
                                               .count()),
                                       .wave_width = speculative_wave_width_,
                                       .position = runner_->slots().positions(slot),
                                       .accepted = std::min(accepted, depth),
                                       .sampled = sampling(**b),
                                       .confidences = {},
                                       .judged = depth});
    };
  }
  return policy;
}

std::expected<en::Verdict, std::string> Llm::DeviceVerdict(Branch& branch,
                                                           std::span<const std::int32_t> verified,
                                                           std::span<const std::int32_t> tokens,
                                                           const HeadRow* row,
                                                           std::optional<std::uint32_t>* refused) {
  if (verified.empty() || tokens.size() != verified.size())
    return Error("a device verdict needs one choice a row");
  // As the logits judge: kept drafts stop at the first natural stop token,
  // which is then the verdict's last token, no row after it kept. Each
  // row's device choice is the masked choice where the tool constraint (on
  // a copy, as the rows are kept) allows it; the first it refuses is made on
  // the host from that row's read-back logits, which ends the verdict there.
  // Without them the verdict ends before that row, whose choice the next
  // unit makes on the host (none kept at all is an error: row 0's state
  // is the branch's own, which DeviceChooses admitted).
  const auto* session = branch.generation_session_;
  std::optional<chat::ToolSampling> tentative;
  if (branch.tool_sampling_) tentative = *branch.tool_sampling_;
  const auto verdict = [&](std::size_t kept, std::optional<std::int32_t> last) {
    en::Verdict out{.keep = static_cast<std::uint32_t>(kept + (last ? 1 : 0)), .tokens = {}};
    out.tokens.assign(verified.begin() + 1,
                      verified.begin() + 1 + static_cast<std::ptrdiff_t>(kept));
    if (last) out.tokens.push_back(*last);
    return out;
  };
  // A device choice past the tokenizer's vocabulary (a wider head's padding
  // row, RE-050) is refused as the constraint's are: the host chooses from
  // the row's logits, where it never picks one.
  const auto vocabulary = tokenizer_ ? tokenizer_->size() : 0;
  for (std::size_t m = 0;; ++m) {
    if (!execution::InVocabulary(tokens[m], vocabulary) ||
        (tentative && !tentative->Allowed(tokens[m]))) {
      if (refused != nullptr) {
        *refused = static_cast<std::uint32_t>(m);
        return verdict(m, std::nullopt);
      }
      if (row != nullptr && row->row == m) {
        if (!row->logits) return Error(row->logits.error());
        const std::uint64_t position =
            std::uint64_t{runner_->slots().positions(Slot(branch))} + m + 1;
        auto chosen = Choose(branch, *row->logits, position, tentative ? &*tentative : nullptr);
        if (!chosen) return std::unexpected(chosen.error());
        return verdict(m, *chosen);
      }
      if (m == 0)
        return Error(
            "a device verify chose a token its tool constraint or tokenizer vocabulary refuses");
      return verdict(m, std::nullopt);
    }
    if (m + 1 >= verified.size() || tokens[m] != verified[m + 1]) return verdict(m, tokens[m]);
    if (tentative) {
      auto plan = tentative->Plan(verified[m + 1]);
      if (!plan) {
        branch.tool_sampling_->Refuse();  // the request's refusal (B5)
        return Error(plan.error());
      }
      // Its span is planned again as the last kept token.
      if (plan->tokens.size() != 1 || plan->tokens.front() != verified[m + 1])
        return verdict(m, verified[m + 1]);
      if (auto accepted = tentative->Accept(verified[m + 1]); !accepted) {
        branch.tool_sampling_->Refuse();
        return Error(accepted.error());
      }
    }
    if (session && session->IsStop(verified[m + 1], tentative ? &*tentative : nullptr))
      return verdict(m, verified[m + 1]);
  }
}

void Llm::ResetDrafters(std::uint32_t slot) {
  if (slot < reset_.size()) reset_[slot] = true;
}

void Llm::SyncDrafters(std::span<const en::DecodeWork> work) {
  if (!speculative_) return;
  for (const en::DecodeWork& w : work) {
    if (w.slot < reset_.size() && reset_[w.slot]) {
      speculative_->Reset(w.slot);
      reset_[w.slot] = false;
    }
  }
}

void Llm::RunPlain(std::span<PreparedGeneration> units) {
  std::vector<en::DecodeWork> work;
  std::vector<bool> greedy;
  work.reserve(units.size());
  // The accepted policy uses homogeneous outputs (per-owner kinds measured
  // slower for tool-call waves, docs/experiments/tool-sampling-speed). The
  // internal measured candidate preserves each owner's requested device-token
  // or row result.
  // A sampled owner the device samples (DeviceSampled) returns its token as
  // a greedy one does, so greedy and sampled owners share one step (T6a-2).
  std::vector<DecodeOutputMode> modes;
  modes.reserve(units.size());
  for (const PreparedGeneration& unit : units) {
    if (unit.branch == nullptr || unit.session == nullptr) {
      modes.push_back({});
    } else {
      modes.push_back(ResolveDecodeOutput(
          unit.branch->sampling_.has_value(), unit.step.need_logits, unit.step.device_top,
          unit.step.forced, unit.branch->tool_sampling_, unit.branch->grammar_constraint_));
    }
  }
  const bool device = std::ranges::all_of(modes, &DecodeOutputMode::decode_greedy);
  // Each device-sampled owner's parameters and key, as Choose keys its
  // draw (the seed, stream 0, the generated token's position).
  std::vector<std::array<std::int32_t, execution::kSampleRowWords>> sample_rows(units.size());
  std::vector<std::array<std::int32_t, execution::kSampleRowWords>> next_sample_rows(units.size());
  std::vector<std::vector<std::int32_t>> unit_stops(units.size());
  std::vector<bool> sampled;
  sampled.reserve(units.size());
  const std::uint32_t vocab_bound = [&]() -> std::uint32_t {
    const std::uint64_t tok_size = tokenizer_ ? tokenizer_->size() : 0;
    const std::uint64_t bound =
        tok_size != 0 ? std::min<std::uint64_t>(logit_width_, tok_size) : logit_width_;
    return bound <= UINT32_MAX ? static_cast<std::uint32_t>(bound) : 0U;
  }();
  const bool has_in_place_state = runner_ && runner_->StageHasInPlaceState(0);
  for (std::size_t i = 0; i < units.size(); ++i) {
    PreparedGeneration& unit = units[i];
    unit.chosen.reset();
    unit.scores.reset();
    read_rows_.at(Slot(*unit.branch)).reset();
    const bool owner_device = caps_.mixed_greedy ? modes[i].decode_greedy : device;
    const bool owner_sampled = owner_device && modes[i].decode_sampled;
    greedy.push_back(owner_device);
    sampled.push_back(owner_sampled);
    // A greedy owner whose row is scored (T6a-3) draws at temperature 0.
    if (owner_sampled) {
      sample_rows[i] = execution::PackSampleRow(
          unit.branch->sampling_.value_or(execution::SamplingParams{.temperature = 0.0F}),
          {.seed = unit.branch->seed_, .stream = 0, .position = unit.step.position + 1}, -1,
          unit.step.device_top);
      next_sample_rows[i] = execution::PackSampleRow(
          unit.branch->sampling_.value_or(execution::SamplingParams{.temperature = 0.0F}),
          {.seed = unit.branch->seed_, .stream = 0, .position = unit.step.position + 2}, -1,
          unit.step.device_top);
    }
    bool can_pipe = owner_device && unit.session != nullptr && !unit.session->pipeline_disabled() &&
                    (!has_in_place_state || units.size() == 1) && unit.step.left > 1 &&
                    std::uint64_t{unit.step.position} + 2 <= context_ && !unit.step.forced &&
                    !unit.step.need_logits && unit.step.device_top == 0 &&
                    unit.branch->tool_sampling_ == nullptr && !unit.branch->HostOnly() &&
                    !PaddedHead() && unit.branch->rotary_.empty() && !speculative_ &&
                    vocab_bound != 0;
    if (can_pipe && unit.session->options_.stop) {
      unit_stops[i].reserve(stops_.size() + unit.session->options_.extra_stops.size());
      for (const std::int32_t tok : stops_) unit_stops[i].push_back(tok);
      for (const std::int32_t tok : unit.session->options_.extra_stops) {
        if (std::ranges::find(unit_stops[i], tok) == unit_stops[i].end()) {
          unit_stops[i].push_back(tok);
        }
      }
      if (unit_stops[i].size() > providers::ConditionalRelayParams::kMaxStopTokens) {
        can_pipe = false;
      }
    }
    work.push_back({.slot = Slot(*unit.branch),
                    .history = unit.step.all,
                    .left = std::max<std::uint32_t>(unit.step.left, 1),
                    .greedy = owner_device,
                    .sample = owner_sampled ? std::span<const std::int32_t>(sample_rows[i])
                                            : std::span<const std::int32_t>{},
                    .score = {},
                    .certain = unit.step.certain,
                    .certain_scores = unit.step.need_logits,
                    .rotary = unit.branch->rotary_,
                    .pipeline_next = can_pipe,
                    .pipeline_vocab_size = vocab_bound,
                    .pipeline_stop_tokens = unit_stops[i],
                    .pipeline_next_sample = owner_sampled
                                                ? std::span<const std::int32_t>(next_sample_rows[i])
                                                : std::span<const std::int32_t>{}});
  }
  const bool track_plain_bucket = speculative_.has_value() && !units.empty() &&
                                  std::ranges::all_of(work, [](const en::DecodeWork& w) {
                                    return w.certain.empty() && w.score.empty();
                                  });
  const auto steady_mark = [this]() -> std::array<std::uint64_t, 4> {
    if (!runner_) return {};
    const en::GraphStats& g = runner_->graph_stats();
    return {g.captured + g.refused, g.recordings + OverlapMark(), runner_->plans().size(),
            runner_->graphs() ? g.eager : 0U};
  };
  const auto plain_steady_before =
      track_plain_bucket ? steady_mark() : std::array<std::uint64_t, 4>{};
  const auto plain_started = track_plain_bucket ? std::chrono::steady_clock::now()
                                                : std::chrono::steady_clock::time_point{};
  // Overlap CPU xgrammar next-token bitmask generation with the GPU forward pass
  // (docs/plan.md M5 grammar overlap): invoked on the driver thread immediately
  // after GPU work is queued and before awaiting the step's logits.
  std::optional<en::PagedNode::ScopedStepOverlap> grammar_overlap;
  const bool has_grammar = std::ranges::any_of(units, [](const PreparedGeneration& unit) {
    return unit.branch != nullptr && unit.branch->grammar_constraint_ != nullptr;
  });
  if (has_grammar) {
    grammar_overlap.emplace(node_ref_, [units]() {
      for (const PreparedGeneration& unit : units) {
        if (unit.branch != nullptr && unit.branch->grammar_constraint_ != nullptr) {
          (void)unit.branch->grammar_constraint_->PrepareNextBitmask();
        }
      }
    });
  }
  const en::DecodeReport report = plain_->Step(work);
  grammar_overlap.reset();
  if (track_plain_bucket && report.steps == 1U) {
    bool all_plain_ok = true;
    std::uint32_t max_past = 0U;
    for (std::size_t i = 0; i < units.size(); ++i) {
      if (report.outcomes[i].refusal || report.outcomes[i].verified_rows != 1U) {
        all_plain_ok = false;
        break;
      }
      max_past = std::max(max_past, units[i].step.position);
    }
    if (all_plain_ok) {
      speculative_->TickVerifyBuckets(static_cast<std::uint32_t>(units.size()), max_past);
      if (steady_mark() == plain_steady_before) {
        const double plain_ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - plain_started)
                                    .count();
        if (plain_ms >= 0.5) {
          speculative_->ObserveVerifyOnlyCost(static_cast<std::uint32_t>(units.size()), max_past,
                                              0U, plain_ms);
        }
      }
    }
  }
  for (std::size_t i = 0; i < units.size(); ++i) {
    PreparedGeneration& unit = units[i];
    const en::DecodeOutcome& out = report.outcomes[i];
    if (out.refusal) {
      unit.result = Error(out.refusal->what);
      unit.failed_prefix_valid = StateUsableFor(*unit.branch);
      continue;
    }
    if (history_only_ && speculative_ && !unit.step.forced &&
        speculative_->HistoryDraftDepth(work[i].slot) == 0U) {
      speculative_->TickHistoryPaused(work[i].slot);
    }
    if (sampled[i]) {
      // The device sampler's record (execution::SampleRecord): its token,
      // or the host sampler's refusal of the row or parameters.
      std::array<std::int32_t, execution::kSampleRecordWords> words{};
      if (out.outputs.size() != sizeof(words)) {
        unit.result = Error(std::format("{}'s sampled step returned no record", name_));
        unit.anchor_processed = true;
        continue;
      }
      std::memcpy(words.data(), out.outputs.data(), sizeof(words));
      const execution::SampleRecord record = execution::UnpackSampleRecord(words);
      if (record.status != 0) {
        const bool known =
            record.status > 0 &&
            record.status <= 1 + static_cast<int>(execution::SamplingError::kInvalidParams);
        const auto error = known ? record.status - 1 : 0;
        unit.result =
            known
                ? Error(std::format(
                      "sampling: {}",
                      execution::SamplingErrorName(static_cast<execution::SamplingError>(error))))
                : Error(std::format("{}'s sampled step returned status {}", name_, record.status));
        unit.anchor_processed = true;
        continue;
      }
      if (record.token < 0 || std::cmp_greater_equal(record.token, logit_width_) ||
          !execution::InVocabulary(record.token, tokenizer_ ? tokenizer_->size() : 0)) {
        unit.result = Error(std::format("{}'s sampled step drew token {}", name_, record.token));
        unit.anchor_processed = true;
        continue;
      }
      unit.chosen = record.token;
      if (unit.step.device_top != 0) {
        unit.scores = execution::ScoresOf(record);
        ++counts_.scored_rows;
      }
      if (unit.branch->sampling_.has_value()) {
        ++counts_.sampled_tokens;
      } else {
        ++counts_.greedy_tokens;
      }
    } else if (greedy[i]) {
      std::int32_t token = 0;
      if (out.outputs.size() != sizeof(token)) {
        unit.result = Error(std::format("{}'s greedy step returned no token", name_));
        unit.anchor_processed = true;
        continue;
      }
      std::memcpy(&token, out.outputs.data(), sizeof(token));
      if (token < 0 || std::cmp_greater_equal(token, logit_width_)) {
        unit.result = Error(std::format("{}'s greedy step chose token {}", name_, token));
        unit.anchor_processed = true;
        continue;
      }
      if (auto& read = read_rows_.at(Slot(*unit.branch)); read) {
        // The tool constraint or the tokenizer's vocabulary refused the
        // device's choice: the host chooses from the row it was made from
        // (ApplyPlain).
        auto logits = std::move(read->logits);
        read.reset();
        if (!logits) {
          unit.result = Error(logits.error());
          unit.anchor_processed = true;
          continue;
        }
        unit.row = std::move(*logits);
        unit.result = {};
        continue;
      }
      if (!execution::InVocabulary(token, tokenizer_ ? tokenizer_->size() : 0)) {
        // A padding row past the tokenizer won on the device and no row was
        // read back to choose from (RE-050; a bounded head has none, and
        // DeviceChooses leaves an unbounded one without retained rows no
        // device choice, so a defect): refused, never emitted.
        unit.result = Error(std::format("{}'s greedy step chose token {}, past its tokenizer's {}",
                                        name_, token, tokenizer_->size()));
        unit.anchor_processed = true;
        continue;
      }
      unit.chosen = token;
      ++counts_.greedy_tokens;
    } else {
      if (unit.step.forced && unit.step.need_logits) {
        for (std::size_t r = 0; r < unit.step.certain.size() + 1; ++r) {
          auto scored = LogitsRow(out.outputs, r);
          if (!scored) {
            unit.result = Error(scored.error());
            unit.anchor_processed = true;
            break;
          }
          unit.logits.emplace_back(scored->begin(), scored->end());
        }
        if (!unit.result) continue;
      }
      auto row = LogitsRow(
          out.outputs, unit.step.forced && unit.step.need_logits ? unit.step.certain.size() : 0);
      if (!row) {
        unit.result = Error(row.error());
        unit.anchor_processed = true;
        continue;
      }
      unit.row.assign(row->begin(), row->end());
    }
    unit.result = {};
  }
  if (units.size() > 1) {
    ++counts_.joined_waves;
    counts_.joined_units += units.size();
  }
}

std::expected<std::int32_t, std::string> Llm::RecordToken(std::span<const std::byte> bytes) const {
  // The device sampler's record (execution::SampleRecord): its token, or the
  // host sampler's refusal of the row or parameters.
  std::array<std::int32_t, execution::kSampleRecordWords> words{};
  if (bytes.size() != sizeof(words))
    return Error(std::format("{}'s sampled step returned no record", name_));
  std::memcpy(words.data(), bytes.data(), sizeof(words));
  const execution::SampleRecord record = execution::UnpackSampleRecord(words);
  if (record.status != 0) {
    const bool known =
        record.status > 0 &&
        record.status <= 1 + static_cast<int>(execution::SamplingError::kInvalidParams);
    if (!known)
      return Error(std::format("{}'s sampled step returned status {}", name_, record.status));
    return Error(std::format(
        "sampling: {}",
        execution::SamplingErrorName(static_cast<execution::SamplingError>(record.status - 1))));
  }
  if (record.token < 0 || std::cmp_greater_equal(record.token, logit_width_) ||
      !execution::InVocabulary(record.token, tokenizer_ ? tokenizer_->size() : 0))
    return Error(std::format("{}'s sampled step drew token {}", name_, record.token));
  return record.token;
}

void Llm::RunSpeculative(std::span<PreparedGeneration> units) {
  std::vector<en::DecodeWork> work;
  work.reserve(units.size());
  // The scalar SpecStepFor bridge has no session pointer. Its owned branch
  // still supplies sampling state, and need_logits supplies output intent.
  // A sampled owner's verify is drawn on the device as well (SampSpec,
  // DeviceSampledVerify), its drafts then point masses.
  std::vector<DecodeOutputMode> modes;
  modes.reserve(units.size());
  for (const PreparedGeneration& unit : units) {
    if (unit.branch == nullptr || &unit.branch->model() != this) {
      modes.push_back({});
    } else {
      modes.push_back(ResolveDecodeOutput(
          sampling(*unit.branch), unit.step.need_logits, unit.step.device_top, /*forced=*/false,
          unit.branch->tool_sampling_, unit.branch->grammar_constraint_));
    }
  }
  const bool device = std::ranges::all_of(modes, &DecodeOutputMode::verify_greedy);
  // Each device-sampled (or device-scored, T6a-3) verify's parameters and seed
  // (its rows' positions are the orchestrator's, DecodeWork::sample).
  std::vector<std::array<std::int32_t, execution::kSampleRowWords>> sample_rows(units.size());
  for (std::size_t u = 0; u < units.size(); ++u) {
    PreparedGeneration& unit = units[u];
    const std::uint32_t slot = Slot(*unit.branch);
    read_rows_.at(slot).reset();
    const bool owner_device = caps_.mixed_greedy ? modes[u].verify_greedy : device;
    const bool owner_scored = owner_device && unit.step.device_top != 0;
    const bool owner_sampled = owner_device && modes[u].verify_sampled;
    verify_tokens_.at(slot) = owner_device;
    verify_sampled_.at(slot) = owner_sampled;
    verify_score_top_.at(slot) = owner_scored ? unit.step.device_top : 0U;
    if (owner_sampled)
      sample_rows[u] = execution::PackSampleRow(
          unit.branch->sampling_.value_or(execution::SamplingParams{.temperature = 0.0F}),
          {.seed = unit.branch->seed_, .stream = 0}, -1, verify_score_top_.at(slot));
    want_rows_.at(slot) = unit.step.need_logits && !owner_scored;
    verified_rows_.at(slot).clear();
    verified_scores_.at(slot).clear();
    draft_proposals_.at(slot).clear();
    draft_confidences_.at(slot).clear();
    anchor_only_[slot] = unit.anchor_only;
    history_given_.at(slot) = 0;
    const bool owner_sample_drafts = owner_sampled && sampling(*unit.branch) &&
                                     sampled_spec_ == SampledSpeculation::kAuto &&
                                     SupportsDeviceSampledDrafters();
    work.push_back(
        {.slot = slot,
         .history = unit.step.all,
         .left = std::max<std::uint32_t>(unit.step.left, 1),
         .greedy = owner_device,
         .sample = owner_sampled ? std::span<const std::int32_t>(sample_rows[u])
                                 : std::span<const std::int32_t>{},
         .sample_drafts = owner_sample_drafts,
         .choice_vocabulary = choice_vocabulary_,
         .score = {},
         .rotary = unit.branch->rotary_,
         .fill_verify = FillsVerifyFor(*unit.branch) && (!unit.step.need_logits || owner_scored)});
  }
  SyncDrafters(work);
  const bool can_readback_draft_logits =
      std::ranges::any_of(drafter_specs_, [](const en::DrafterSpec& d) {
        if (!d.device_tokens) return false;
        const bool identity = !d.head_ids || d.head_ids->empty();
        const bool injective =
            !identity && d.head_ids->size() > 1 && (*d.head_ids)[0] != (*d.head_ids)[1];
        return identity || injective;
      });
  // Drafter rows read back for a host-verified sampled owner's draws from q.
  const bool any_sampled =
      can_readback_draft_logits && std::ranges::any_of(units, [this](const auto& unit) {
        return sampling(*unit.branch) && !verify_sampled_.at(Slot(*unit.branch));
      });
  if (any_sampled && runner_) en::SetDraftLogitsReadback(&*runner_, true);
  struct DraftReadbackGuard {
    en::ModelRunner* runner;
    bool active;
    DraftReadbackGuard(en::ModelRunner* r, bool a) : runner(r), active(a) {}
    DraftReadbackGuard(const DraftReadbackGuard&) = delete;
    DraftReadbackGuard& operator=(const DraftReadbackGuard&) = delete;
    DraftReadbackGuard(DraftReadbackGuard&&) = delete;
    DraftReadbackGuard& operator=(DraftReadbackGuard&&) = delete;
    ~DraftReadbackGuard() {
      if (active && runner != nullptr) en::SetDraftLogitsReadback(runner, false);
    }
  } draft_readback_guard{runner_ ? &*runner_ : nullptr, any_sampled};
  speculative_wave_width_ = static_cast<std::uint32_t>(units.size());
  ++speculative_waves_;
  if (!speculative_) return;
  const bool track_adaptive_verify =
      !drafter_specs_.empty() && drafter_specs_.front().adaptive_verify;
  const bool track_verify_cost =
      (track_adaptive_verify || history_only_ || speculative_->mode().history_depth != 0U) &&
      !units.empty();
  const auto steady_mark = [this]() -> std::array<std::uint64_t, 4> {
    if (!runner_) return {};
    const en::GraphStats& g = runner_->graph_stats();
    return {g.captured + g.refused, g.recordings + OverlapMark(), runner_->plans().size(),
            runner_->graphs() ? g.eager : 0U};
  };
  const auto verify_steady_before =
      track_verify_cost ? steady_mark() : std::array<std::uint64_t, 4>{};
  const auto verify_started = track_verify_cost ? std::chrono::steady_clock::now()
                                                : std::chrono::steady_clock::time_point{};
  const en::DecodeReport report = speculative_->Step(work);
  if (track_verify_cost && steady_mark() == verify_steady_before) {
    const double step_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - verify_started)
            .count();
    bool all_ok = true;
    bool all_drafter_free = true;
    bool any_history = false;
    std::uint32_t max_verified_rows = 0U;
    std::uint32_t max_past = 0U;
    for (std::size_t i = 0; i < units.size(); ++i) {
      const en::DecodeOutcome& out = report.outcomes[i];
      const bool draft_refused =
          std::ranges::any_of(out.drafts, [](const auto& d) { return d.refusal.has_value(); });
      if (out.refusal || draft_refused || out.verified_rows == 0U) {
        all_ok = false;
        break;
      }
      if (!history_only_ && !out.drafts.empty()) {
        all_drafter_free = false;
      }
      if (out.history_proposed || out.history_chained > 0U) {
        any_history = true;
      }
      max_verified_rows = std::max(max_verified_rows, out.verified_rows);
      max_past = std::max(max_past, units[i].step.position);
    }
    if (all_ok && step_ms >= 0.5 && max_verified_rows >= 2U) {
      // Never observe bucket 0 (1-row anchor-only kVerify) here: bucket 0 must
      // come exclusively from RunPlain (Phase::kDecode) so plain vs verify
      // comparisons reflect real decode latency and plain baseline probes fire.
      // Observe multi-row waves using max_verified_rows - 1 so multi-slot
      // VerifyWidthSelector never starves total_pos_obs at 0, excluding mixed
      // waves whose draft and verify compositions differ.
      if (all_drafter_free) {
        speculative_->ObserveVerifyOnlyCost(static_cast<std::uint32_t>(units.size()), max_past,
                                            max_verified_rows - 1U, step_ms);
      } else if (track_adaptive_verify && !any_history) {
        speculative_->ObserveVerifyCost(static_cast<std::uint32_t>(units.size()), max_past,
                                        max_verified_rows - 1U, step_ms);
      }
    }
  }
  std::uint32_t complete = 0;
  std::uint32_t committed = 0;
  std::array<std::uint32_t, execution::AdaptiveWaveMode::kMaxWidth> member_kept{};
  std::uint64_t member_sig = 0;
  for (std::size_t i = 0; i < units.size(); ++i) {
    PreparedGeneration& unit = units[i];
    const en::DecodeOutcome& out = report.outcomes[i];
    const std::uint32_t slot = work[i].slot;
    unit.drafted += out.proposed.size();
    counts_.drafted += out.proposed.size();
    ++counts_.speculative_units;
    if (!out.proposed.empty()) ++counts_.drafts;
    if (out.refusal) {
      counts_.discarded += out.discarded ? 1 : 0;
      unit.result = Error(out.refusal->what);
      if (out.anchor_committed) {
        // A width-0 plain decode step already advanced the slot through the
        // anchor before judge/validation refused: account for the consumed
        // anchor via FailAfterAnchor (and never mark the pre-anchor prefix
        // valid for callers without a session).
        unit.anchor_processed = true;
        unit.failed_prefix_valid = false;
      } else {
        // Nothing was kept: the verify did not run or was undone whole.
        unit.failed_prefix_valid = StateUsableFor(*unit.branch);
      }
      verified_rows_.at(slot).clear();
      verified_scores_.at(slot).clear();
      draft_proposals_.at(slot).clear();
      draft_confidences_.at(slot).clear();
      continue;
    }
    // A full verify (en::DecodeOutcome::full: every drafter's whole depth
    // after a wave's shared cap; a history proposal's length is its
    // source's, so any counts, anchor-only members included: the wave's
    // tokens a request are what its cost buys) and not cut by the reply's
    // end. Joined or not: a wave whose owners verify alone (a mapping's
    // owners_alone rule, a recomposed wave) costs what its time says, as
    // its plain form does.
    if (wave_mode_ && units.size() <= execution::AdaptiveWaveMode::kMaxWidth) {
      WaveForms& f = wave_forms_[units.size()];
      f.full_members += out.full ? 1 : 0;
      f.cut_members += out.full && unit.step.left <= out.proposed.size() ? 1 : 0;
    }
    if (wave_mode_ && out.full && unit.step.left > out.proposed.size()) {
      if (complete < member_kept.size()) member_kept[complete] = out.kept;
      if (unit.session != nullptr)
        member_sig = (member_sig * 0x9e3779b97f4a7c15ULL) ^
                     execution::AdaptiveWaveMode::Identity(unit.session->policy_serial_);
      ++complete;
      committed += out.kept;
    }
    // A filled verify's filler rows are not drafts (fill_verify).
    counts_.accepted += std::min<std::size_t>(out.kept - 1, out.proposed.size());
    unit.filler_kept = out.kept - 1 - std::min<std::size_t>(out.kept - 1, out.proposed.size());
    unit.kept = out.tokens;
    if (verify_score_top_.at(slot) != 0) {
      unit.kept_scores = std::move(verified_scores_.at(slot));
      if (unit.kept_scores.size() > unit.kept.size()) unit.kept_scores.resize(unit.kept.size());
      counts_.scored_rows += unit.kept_scores.size();
    } else if (unit.step.need_logits) {
      unit.logits = std::move(verified_rows_.at(slot));
      // A whole-block verify (DSpark) may judge more rows than the request
      // has tokens left; the orchestrator keeps only `left` of them, and
      // the rows beyond are not the request's (a row a kept token).
      if (unit.logits.size() > unit.kept.size()) unit.logits.resize(unit.kept.size());
    }
    verified_rows_.at(slot).clear();
    verified_scores_.at(slot).clear();
    unit.result = {};
  }
  if (complete == units.size()) ++complete_waves_;
  if (wave_mode_) {
    const auto width = static_cast<std::uint32_t>(units.size());
    const std::span<const std::uint32_t> members =
        (complete == width && width <= member_kept.size())
            ? std::span<const std::uint32_t>(member_kept.data(), complete)
            : std::span<const std::uint32_t>{};
    wave_mode_->Observe(
        width, execution::AdaptiveWaveMode::Mode::kSpeculative, committed, complete,
        std::ranges::any_of(units, [this](const auto& unit) { return sampling(*unit.branch); }),
        members, member_sig);
  }
  if (units.size() > 1) {
    ++counts_.joined_waves;
    counts_.joined_units += units.size();
  }
}

Status Llm::RunPreparedGenerationWave(std::span<PreparedGeneration> prepared) {
  if (auto built = Built(); !built) return built;
  if (prepared.empty() || prepared.size() > slots() || prepared.size() > kMaxBranches) {
    return Error(std::format("{}'s generation wave exceeds its request slots", name_));
  }
  // A drafterless model's units speculate only where their history proposes
  // something (SpeculatesFrom). In a wave of both kinds the others verify
  // their anchor alone beside the proposing ones, as a drafter model's unit
  // with no room for a draft does: one wave, not a plain one and a verify.
  // Host-only units always decode via plain 1-token host-logit steps
  // (never speculative verify); when mixed with speculative peers in a cohort,
  // split them off to RunPlain so neither path blocks or faults the other.
  if (std::ranges::any_of(prepared, [](const auto& unit) { return unit.step.speculative; }) &&
      std::ranges::any_of(prepared, [](const auto& unit) {
        return unit.branch != nullptr && unit.branch->HostOnly();
      })) {
    std::array<PreparedGeneration, kMaxBranches> grammar_units{};
    std::array<PreparedGeneration, kMaxBranches> ordinary{};
    std::array<std::size_t, kMaxBranches> gi{};
    std::array<std::size_t, kMaxBranches> oi{};
    std::size_t ng = 0;
    std::size_t no = 0;
    for (std::size_t i = 0; i < prepared.size(); ++i) {
      if (prepared[i].branch != nullptr && prepared[i].branch->HostOnly()) {
        gi[ng] = i;
        grammar_units[ng++] = std::move(prepared[i]);
      } else {
        oi[no] = i;
        ordinary[no++] = std::move(prepared[i]);
      }
    }
    RunPlain(std::span(grammar_units).first(ng));
    Status rest;
    if (no != 0) rest = RunPreparedGenerationWave(std::span(ordinary).first(no));
    for (std::size_t i = 0; i < ng; ++i) prepared[gi[i]] = std::move(grammar_units[i]);
    for (std::size_t i = 0; i < no; ++i) prepared[oi[i]] = std::move(ordinary[i]);
    return rest;
  }
  if (history_only_ && std::ranges::any_of(prepared, [&prepared](const auto& unit) {
        return unit.step.speculative != prepared.front().step.speculative;
      })) {
    // The proposing units are not forced (SpeculatesFrom); the others, forced
    // spans included, ride the same kind and the forced ones are split off below.
    for (PreparedGeneration& unit : prepared) {
      if (!unit.step.speculative && !unit.step.forced) {
        unit.step.speculative = true;
        unit.anchor_only = true;
        if (unit.session != nullptr) unit.session->VerifyAnchorAlone();
      } else if (unit.step.forced) {
        unit.step.speculative = true;
      }
    }
  }
  const bool speculative = prepared.front().step.speculative;
  for (const PreparedGeneration& unit : prepared) {
    if (unit.branch == nullptr || &unit.branch->model() != this ||
        unit.step.speculative != speculative ||
        unit.step.all.size() != std::size_t{unit.step.position} + 1) {
      return Error(
          std::format("{}'s generation wave needs its own one-anchor units of one kind", name_));
    }
  }
  if (std::ranges::any_of(prepared, [](const auto& unit) { return unit.step.forced; })) {
    std::array<PreparedGeneration, kMaxBranches> known{};
    std::array<PreparedGeneration, kMaxBranches> ordinary{};
    std::array<std::size_t, kMaxBranches> ki{};
    std::array<std::size_t, kMaxBranches> oi{};
    std::size_t nk = 0;
    std::size_t no = 0;
    for (std::size_t i = 0; i < prepared.size(); ++i) {
      if (!prepared[i].step.forced) {
        oi[no] = i;
        ordinary[no++] = std::move(prepared[i]);
      } else {
        ki[nk] = i;
        known[nk++] = std::move(prepared[i]);
      }
    }
    RunPlain(std::span(known).first(nk));
    Status rest;
    if (no != 0) rest = RunPreparedGenerationWave(std::span(ordinary).first(no));
    for (std::size_t i = 0; i < nk; ++i) prepared[ki[i]] = std::move(known[i]);
    for (std::size_t i = 0; i < no; ++i) prepared[oi[i]] = std::move(ordinary[i]);
    return rest;
  }
  if (speculative) {
    if (!speculative_) return Error(std::format("{} has no drafter to speculate with", name_));
    const auto width = static_cast<std::uint32_t>(prepared.size());
    const bool sampled =
        std::ranges::any_of(prepared, [this](const auto& unit) { return sampling(*unit.branch); });
    // The form by the speed policy (execution/adaptive_wave_mode.h): a width
    // with no measured cost alternates both forms until one is measured.
    // A wave whose every member is on its reply's final step can keep no
    // drafted token: plain, at any width (a draft-verify wave there costs
    // its verify, and a new composition's graph, for nothing: DeepSeek V4's
    // C4 replies ended on a 0.62 s probe, SpeedPolicy-1's gate).
    const bool last = !prepared.empty() && std::ranges::all_of(prepared, [](const auto& unit) {
      return unit.step.left == 1;
    });
    using WaveMode = execution::AdaptiveWaveMode::Mode;
    // Greedy waves measure the record's costs; sampled waves (another
    // verify) their own, in this service.
    WaveCostExploration& explore = sampled ? sampled_exploration_ : wave_exploration_;
    std::uint32_t at = UINT32_MAX;
    std::uint32_t max_past = 0;
    std::uint64_t context = 0;
    for (const auto& unit : prepared) {
      at = std::min(at, unit.step.position);
      max_past = std::max(max_past, unit.step.position);
      context += unit.step.position;
    }
    // The wave's requests (their sessions: a slot's branch is reused by
    // the next request), its run's identity (AdaptiveWaveMode::Shaped).
    std::uint64_t members = 0;
    for (const auto& unit : prepared)
      members += execution::AdaptiveWaveMode::Identity(unit.session->policy_serial_);
    WaveMode mode = WaveMode::kSpeculative;
    bool probe_deferred = false;
    const bool verify_width_managed = speculative_ && speculative_->mode().drafters.size() == 1 &&
                                      speculative_->mode().drafters[0].adaptive_verify;
    if (wave_mode_ && !last) {
      const WaveMode selected = wave_mode_->Choose(width, sampled);
      // A wave that could not be timed (long context) does not explore,
      // nor does one whose form is forced. Also defer forced plain-wave
      // exploration when a shallow drafter (drafter_verify_rows_ <= 4, e.g. MTP
      // depth <= 3) already demonstrates high acceptance (kept >= 1.8 after
      // kFewSamples waves), avoiding unused plain decode lowering/capture and
      // wasted plain waves on fresh starts while keeping full protection if
      // acceptance drops.
      const bool high_kept_shallow =
          drafter_verify_rows_ <= 4 && selected == WaveMode::kSpeculative &&
          wave_mode_->seen(width, sampled) >= CalibrationSamples::kFewSamples &&
          wave_mode_->kept(width, sampled) >= 1.8;
      const std::size_t verify_band = execution::VerifyWidthSelector::ContextBand(max_past);
      const bool need_history_plain_baseline =
          history_only_ && !wave_mode_->forced(width) && width >= 1U &&
          width <= execution::AdaptiveWaveMode::kMaxWidth &&
          verify_band < execution::VerifyBucketCosts::kContextBands &&
          !speculative_->verify_buckets().IsObserved(width, verify_band, 0U) &&
          history_plain_probes_[width][verify_band] < 3U;
      if (verify_width_managed && !wave_mode_->forced(width)) {
        // VerifyWidthSelector owns per-(wave_width, context_band) cost
        // calibration and w == 0 plain fallback; never let context-blind
        // single-depth AdaptiveWaveMode override it to kPlain.
        mode = WaveMode::kSpeculative;
      } else if (need_history_plain_baseline) {
        mode = WaveMode::kPlain;
        ++history_plain_probes_[width][verify_band];
      } else if (history_only_ || at >= CalibrationSamples::kShortContext ||
                 wave_mode_->forced(width) || high_kept_shallow) {
        mode = selected;
        if (history_only_ && mode == WaveMode::kSpeculative && !wave_mode_->forced(width) &&
            width >= 1U && width <= execution::AdaptiveWaveMode::kMaxWidth &&
            verify_band < execution::VerifyBucketCosts::kContextBands &&
            speculative_->verify_buckets().IsObserved(width, verify_band, 0U)) {
          std::array<en::DecodeWork, kMaxBranches> probe_work{};
          for (std::size_t i = 0; i < prepared.size(); ++i) {
            const PreparedGeneration& unit = prepared[i];
            const std::uint32_t slot = Slot(*unit.branch);
            anchor_only_[slot] = unit.anchor_only;
            probe_work[i] = en::DecodeWork{.slot = slot,
                                           .history = unit.step.all,
                                           .left = std::max<std::uint32_t>(unit.step.left, 1),
                                           .greedy = !sampling(*unit.branch)};
          }
          if (speculative_->HistoryPrefersPlain(
                  std::span<const en::DecodeWork>(probe_work.data(), prepared.size()))) {
            mode = WaveMode::kPlain;
          }
        }
      } else {
        mode = sampled
                   ? explore.Choose(selected, width,
                                    settings_.wave_form.value == config::WaveForm::kAuto &&
                                        !sampled_samples_.measured(width))
                   : explore.Choose(selected, width, false, settings_, calibration_record_.known);
      }
      // A probe waits for a wave whose every member can fill its verify:
      // one whose reply ends inside it keeps no more than plain, is not
      // counted (Observe), and builds a new shape (DeepSeek V4's C4 replies
      // ended on a 0.64 s probe keeping 6 tokens, SpeedPolicy-1).
      // Nor does one at a shape whose draft-verify graphs do not exist
      // yet (AdaptiveWaveMode::ProbeReady): planning and capture are
      // warm-up, not speculation's cost (DeepSeek V4's C4 probe at a new
      // turn's shape took 0.63 s + 0.28 s for 26 tokens, SpeedPolicy-1).
      if (!verify_width_managed && mode == WaveMode::kSpeculative &&
          wave_mode_->probing(width, sampled) &&
          (!wave_mode_->ProbeReady(width, members, sampled) ||
           std::ranges::any_of(prepared, [this](const auto& unit) {
             return unit.step.left < drafter_verify_rows_;
           }))) {
        mode = WaveMode::kPlain;
        probe_deferred = true;
      }
    }
    bool verify_width_plain = false;
    std::array<en::DecodeWork, kMaxBranches> verify_plain_work{};
    if (!last && verify_width_managed && !(wave_mode_ && wave_mode_->forced(width)) &&
        mode == WaveMode::kSpeculative) {
      for (std::size_t i = 0; i < prepared.size(); ++i) {
        const PreparedGeneration& unit = prepared[i];
        verify_plain_work[i] = en::DecodeWork{.slot = Slot(*unit.branch),
                                              .history = unit.step.all,
                                              .left = std::max<std::uint32_t>(unit.step.left, 1),
                                              .greedy = !sampling(*unit.branch)};
      }
      if (speculative_->VerifyWidthPrefersPlain(
              std::span<const en::DecodeWork>(verify_plain_work.data(), prepared.size()))) {
        mode = WaveMode::kPlain;
        verify_width_plain = true;
      }
    }
    // Each form's wave time at this width: its cost's calibration
    // (calibration.h). Only steady waves count, matched between the forms:
    // none that planned or captured a graph (a shape's first waves) or ran
    // another model's units beside a step (OverlapMark, M6 P4c), at
    // short context, and not a turn's first speculative wave after plain
    // ones (WaveCostExploration::Timeable).
    const auto steady = [this] {
      const en::GraphStats& g = runner_->graph_stats();
      return std::array<std::uint64_t, 4>{g.captured + g.refused, g.recordings + OverlapMark(),
                                          runner_->plans().size(),
                                          runner_->graphs() ? g.eager : 0U};
    };
    const auto before = steady();
    // Whether another model's step ran beside this wave (M6 P4c): its host
    // time then holds that work, so no cost is charged from it, not even a
    // known shape's probe (which the steady mark alone does not gate).
    const std::uint64_t overlap_before = OverlapMark();
    // The plans this wave uses (Shaped): those used from here on.
    const std::uint64_t plan_mark = wave_mode_ ? en::NextPlanUse() : 0;
    const auto started = std::chrono::steady_clock::now();
    const auto timed = [&](bool speculative) {
      if (width <= execution::AdaptiveWaveMode::kMaxWidth && steady() != before)
        ++wave_forms_[width].unsteady;
      if (!explore.Timeable(width, mode) || at >= CalibrationSamples::kShortContext ||
          steady() != before ||
          !std::ranges::all_of(prepared, [](const auto& unit) { return unit.result.has_value(); }))
        return false;
      const double seconds =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
      ++(speculative ? wave_forms_[width].timed_speculative : wave_forms_[width].timed_plain);
      // Greedy waves measure the record's costs; sampled waves this
      // service's own. A settled cost is in force at once.
      CalibrationSamples& samples = sampled ? sampled_samples_ : calibration_samples_;
      samples.Wave(width, speculative, seconds, at, context);
      const double kept = wave_mode_->seen(width, sampled) >= CalibrationSamples::kFewSamples
                              ? wave_mode_->kept(width, sampled)
                              : 0.0;
      if (const auto cost = samples.SettleWave(width, kept)) {
        explore.Settle(width);
        // A bound is replaced once this width's own waves measure the cost;
        // their measurement then replaces any cost in force but a
        // configured one (wave_costs).
        wave_mode_->Calibrate(
            width, *cost, sampled, samples.bounded(width),
            samples.measured(width) && (sampled || width > settings_.wave_costs_override_count));
      }
      return true;
    };
    if (wave_mode_ && !last && width <= execution::AdaptiveWaveMode::kMaxWidth) {
      WaveForms& f = wave_forms_[width];
      const bool plain = mode == WaveMode::kPlain;
      ++(plain ? f.plain : f.speculative);
      if (!probe_deferred && mode != wave_mode_->Choose(width, sampled))
        ++(plain ? f.explored_plain : f.explored_speculative);
    }
    if (mode == execution::AdaptiveWaveMode::Mode::kPlain || last) {
      // Sessions still consume a speculative result, but this selected form
      // commits one target row. Its target step writes the drafters' taps as
      // any does, and their next catch-up starts from what the taps hold; no
      // draft state is substituted or copied from another owner.
      RunPlain(prepared);
      for (auto& unit : prepared) {
        if (!unit.result) continue;
        auto token = unit.chosen
                         ? std::expected<std::int32_t, std::string>(*unit.chosen)
                         : Choose(*unit.branch, unit.row, std::uint64_t{unit.step.position} + 1);
        if (!token) {
          unit.result = Error(token.error());
          unit.anchor_processed = true;
          continue;
        }
        unit.kept = {*token};
        if (unit.scores) {
          unit.kept_scores.push_back(std::move(*unit.scores));
        } else if (unit.step.need_logits) {
          unit.logits.push_back(std::move(unit.row));
        }
      }
      if (verify_width_plain &&
          std::ranges::all_of(prepared, [](const auto& unit) { return unit.result.has_value(); })) {
        speculative_->ObserveVerifyPlainStep(
            std::span<const en::DecodeWork>(verify_plain_work.data(), prepared.size()));
      }
      const bool steady_wave = steady() == before;
      if (wave_mode_ && !last) explore.Ran(width, mode, timed(false));
      // A wave on its replies' last steps ends the run (no shape).
      if (wave_mode_)
        wave_mode_->Shaped(width, WaveMode::kPlain, last ? 0 : PlansUsedSince(plan_mark), members,
                           sampled);
      if (wave_mode_ &&
          std::ranges::all_of(prepared, [](const auto& unit) { return unit.result.has_value(); })) {
        // A steady, short-context plain wave's time at this width, what a
        // probe is charged against (AdaptiveWaveMode::ChargeProbe).
        if (steady_wave && at < CalibrationSamples::kShortContext &&
            width <= execution::AdaptiveWaveMode::kMaxWidth) {
          const double seconds =
              std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
          double& plain_s = plain_wave_seconds_[sampled ? 1 : 0][width];
          plain_s = plain_s > 0 ? plain_s + ((seconds - plain_s) / 8) : seconds;
          if (!sampled) {
            calibration_samples_.PlainWave(width, plain_s);
            if (const auto ratio = tuning_tracker_.ObservePlainWave(width, seconds);
                ratio && width > settings_.wave_costs_override_count) {
              wave_mode_->Calibrate(width, *ratio, false, false, false);
            }
          }
        }
        wave_mode_->Observe(width, execution::AdaptiveWaveMode::Mode::kPlain, 0, 0, sampled);
      }
    } else {
      const bool probe = wave_mode_ && !last && wave_mode_->probing(width, sampled);
      // A probe at a shape with draft-verify graphs that still planned or
      // captured pays that each probe (a catch-up shape): its charge.
      const bool probe_known = probe && wave_mode_->ShapeKnown(width, members, sampled);
      const std::uint64_t complete_before = complete_waves_;
      RunSpeculative(prepared);
      // The service's own greedy average, recorded for the next one
      // (AdaptiveWaveMode::RecordedKept).
      if (wave_mode_ && !sampled && wave_mode_->kept_measured(width))
        calibration_samples_.WaveKept(width, wave_mode_->kept(width));
      // A draft-verify wave counts only when every member's verify was full
      // (not one cut by a mask width or the reply's end), joined or not.
      const bool steady_wave = steady() == before;
      if (wave_mode_ && !last)
        explore.Ran(width, mode, complete_waves_ != complete_before && timed(true));
      if (wave_mode_ && !sampled && steady_wave && complete_waves_ != complete_before &&
          at < CalibrationSamples::kShortContext &&
          width <= execution::AdaptiveWaveMode::kMaxWidth &&
          std::ranges::all_of(prepared, [](const auto& unit) { return unit.result.has_value(); })) {
        const double verify_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        if (const auto ratio = tuning_tracker_.ObserveVerifyWave(width, verify_seconds);
            ratio && width > settings_.wave_costs_override_count) {
          wave_mode_->Calibrate(width, *ratio, false, false, false);
        }
      }
      if (wave_mode_) wave_mode_->Shaped(width, mode, PlansUsedSince(plan_mark), members, sampled);
      // Only a short-context, all-OK probe is charged, as plain's time is
      // measured (a long context is not the probe's cost), and one that
      // planned or captured a graph only at a shape known to have its
      // graphs (otherwise warm-up, AdaptiveWaveMode::ProbeReady).
      if (probe && (steady_wave || probe_known) && OverlapMark() == overlap_before &&
          width <= execution::AdaptiveWaveMode::kMaxWidth &&
          at < CalibrationSamples::kShortContext &&
          std::ranges::all_of(prepared, [](const auto& unit) { return unit.result.has_value(); })) {
        const double plain_s = plain_wave_seconds_[sampled ? 1 : 0][width];
        if (plain_s > 0) {
          wave_mode_->ChargeProbe(
              width,
              std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count() /
                  plain_s,
              sampled);
          // The service's own measurement (from its first charged pair, and
          // as later pairs raise it), recorded for the next one.
          if (!sampled && wave_mode_->charge_measured(width))
            calibration_samples_.ProbeCharge(width, wave_mode_->probe_charge(width));
        }
      }
    }
  } else {
    RunPlain(prepared);
  }
  return GenerationCohortUsable() ? Status{}
                                  : Error(std::format("{}'s request cohort faulted", name_));
}

std::uint64_t Llm::PlansUsedSince(std::uint64_t mark) const {
  std::uint64_t plans = 0;
  runner_->plans().ForEach([&](const en::ModelRunner::Plans::Entry& entry) {
    if (entry.used >= mark) plans += execution::AdaptiveWaveMode::Identity(entry.serial);
  });
  return plans == 0 ? 1 : plans;
}

Status Llm::SpecStepFor(Branch& branch, std::span<const std::int32_t> all, std::uint32_t pos,
                        std::uint32_t left, std::vector<std::int32_t>& kept,
                        std::vector<std::vector<float>>* logits, std::uint64_t& drafted,
                        bool* prefix_kept, bool* anchor_processed) {
  if (auto built = Built(); !built) return built;
  if (!speculative_) return Error(std::format("{} has no drafter to speculate with", name_));
  PreparedGeneration unit{.session = nullptr,
                          .branch = &branch,
                          .step = {.all = all,
                                   .position = pos,
                                   .left = left,
                                   .speculative = true,
                                   .need_logits = logits != nullptr},
                          .row = {},
                          .kept = {},
                          .logits = {},
                          .drafted = 0,
                          .result = {},
                          .failed_prefix_valid = false,
                          .anchor_processed = false,
                          .chosen = std::nullopt};
  RunSpeculative(std::span(&unit, 1));
  drafted += unit.drafted;
  if (!unit.result) {
    if (prefix_kept != nullptr) *prefix_kept = unit.failed_prefix_valid;
    if (anchor_processed != nullptr) *anchor_processed = unit.anchor_processed;
    return unit.result;
  }
  kept = std::move(unit.kept);
  if (logits != nullptr) *logits = std::move(unit.logits);
  return {};
}

bool Llm::GenerationCohortUsable() const {
  return static_cast<bool>(runner_) && !runner_->slots().faulted();
}

Status Llm::PrepareSamplingScratchFor(Branch& branch, std::size_t rows) {
  const std::size_t vocab_rows =
      tokenizer_ && tokenizer_->size() > 0 && tokenizer_->size() < logit_width_
          ? tokenizer_->size()
          : std::size_t{logit_width_};
  if (rows != logit_width_ && rows != vocab_rows) {
    return Error(std::format("{}'s sampling needs its whole head row", name_));
  }
  // Top-k may reserve 2k: the whole bound, before the first sample.
  ReserveBranchSamplingScratch(branch, 2 * std::size_t{logit_width_});
  return {};
}

void Llm::RetireSamplingScratchFor(Branch& branch) { DropBranchSamplingScratch(branch); }

// ------------------------------------------------------------- prompts

Status Llm::RunPrefill(std::span<PreparedPrefill> prepared) {
  if (prepared.empty()) return {};
  if (auto built = Built(); !built) return built;
  constexpr std::uint64_t kAllocatorMetadata = 64;
  std::uint64_t bytes = 0;
  std::uint64_t peer_bytes = 0;
  if (__builtin_mul_overflow(
          std::uint64_t{prepared.size()},
          std::uint64_t{sizeof(en::PrefillUnit) + sizeof(std::size_t) + sizeof(en::PromptCatchUp)},
          &bytes) ||
      __builtin_mul_overflow(std::uint64_t{active_branches_.size()},
                             std::uint64_t{sizeof(en::PrefillPeer)}, &peer_bytes) ||
      __builtin_add_overflow(bytes, peer_bytes, &bytes) ||
      __builtin_add_overflow(bytes, 4 * kAllocatorMetadata, &bytes))
    return Error("prefill adapter metadata extent overflows");
  auto metadata_payment = node_ref_.PrepayHost(bytes);
  if (!metadata_payment) {
    for (auto& unit : prepared) {
      if (unit.branch) MarkCapacityRefused(*unit.branch, true);
      unit.capacity_refused = true;
      unit.result = Error(metadata_payment.error());
    }
    return Error(metadata_payment.error());
  }
  // Hidden prompts' port writes (PrefillOrchestrator::Writes: at most one
  // per selected span, or one), paid before they are made.
  std::size_t hidden_writes = 0;
  for (const auto& unit : prepared)
    if (unit.session && unit.session->hidden())
      hidden_writes += std::max<std::size_t>(1, unit.session->select_.size());
  auto writes_payment = node_ref_.PrepayHost((hidden_writes * sizeof(en::HiddenWrite)) + 64);
  if (!writes_payment) {
    for (auto& unit : prepared) {
      if (unit.branch) MarkCapacityRefused(*unit.branch, true);
      unit.capacity_refused = true;
      unit.result = Error(writes_payment.error());
    }
    return Error(writes_payment.error());
  }
  std::vector<en::HiddenWrite> writes;
  writes.reserve(hidden_writes);
  // Media prompts' injected rows and spans within their chunks, paid
  // before they are made.
  std::size_t media_parts = 0;
  for (const auto& unit : prepared)
    if (unit.session && unit.session->media())
      media_parts += unit.session->injected_.size() + unit.session->media_spans_.size();
  // Paid only when a unit has them: plain prompts pay nothing new.
  auto media_payment =
      media_parts == 0
          ? decltype(node_ref_.PrepayHost(0)){}
          : node_ref_.PrepayHost((media_parts * (sizeof(en::InjectedRows) + sizeof(en::RowSpan))) +
                                 128);
  if (!media_payment) {
    for (auto& unit : prepared) {
      if (unit.branch) MarkCapacityRefused(*unit.branch, true);
      unit.capacity_refused = true;
      unit.result = Error(media_payment.error());
    }
    return Error(media_payment.error());
  }
  std::vector<en::InjectedRows> injected;
  std::vector<en::RowSpan> spans;
  injected.reserve(media_parts);
  spans.reserve(media_parts);
  // Declared after its payment: all temporary capacity dies before refund.
  std::vector<en::PrefillUnit> units;
  std::vector<std::size_t> of;
  std::vector<en::PrefillOrchestrator::Publication> published;
  units.reserve(prepared.size());
  of.reserve(prepared.size());
  published.reserve(prepared.size());
  for (std::size_t i = 0; i < prepared.size(); ++i) {
    auto& unit = prepared[i];
    unit.capacity_refused = false;
    if (unit.branch) MarkCapacityRefused(*unit.branch, false);
    const bool scoring = unit.session && unit.session->scoring();
    const bool hidden = unit.session && unit.session->hidden();
    // A side step's (Branch::BeginSideStep, P6a-2f): its last row's logits
    // and final-norm row, both from one head.
    const bool hidden_logits = hidden && unit.session->hidden_logits_;
    const bool media = unit.session && unit.session->media();
    // A scoring chunk the device scores (T6a-3): each output row's record of
    // the prompt token after it (a temperature-0 draw past the prompt's end).
    unit.device_scored = scoring && unit.want_head && !media && unit.chosen == nullptr &&
                         unit.session->DeviceScores(unit.past, unit.rows);
    unit.sample.clear();
    if (unit.device_scored) {
      const auto& tokens = unit.session->tokens_;
      unit.sample.reserve(std::size_t{unit.rows} * execution::kSampleRowWords);
      for (std::uint32_t r = 0; r < unit.rows; ++r) {
        const std::size_t next_position = std::size_t{unit.past} + r + 1;
        const auto words = execution::PackSampleRow(
            {.temperature = 0.0F}, {}, next_position < tokens.size() ? tokens[next_position] : -1,
            unit.session->device_top_);
        unit.sample.insert(unit.sample.end(), words.begin(), words.end());
      }
    }
    if (unit.branch == nullptr || &unit.branch->model() != this || unit.rows == 0 ||
        unit.all.size() != std::size_t{unit.past} + unit.rows ||
        (media && unit.session->step_tokens_.size() < unit.all.size())) {
      unit.result = Error(std::format("{} needs its own nonempty prompt chunks", name_));
      continue;
    }
    // A media prompt's chunk: its injected rows and spans in its rows, and
    // the caller's placeholder tokens (the history keeps the media keys).
    const std::size_t first_injected = injected.size();
    const std::size_t first_span = spans.size();
    if (media) {
      const auto& session = *unit.session;
      en::SpansWithin(std::span<const en::InjectedRows>(session.injected_), unit.past, unit.rows,
                      injected, &en::InjectedRowsPart);
      // A chunk holds each bidirectional span it touches whole (PlanRows):
      // one it would cut, or start inside, is refused, never clipped. A
      // first-row media key belongs to one full span identity
      // (MediaKeyRegistry) and ReusePrompt rounds any reuse down to a span's
      // start (MediaSafePrefix), so only a 31-bit collision with a history
      // restored from a previous process reaches the second case (N2).
      bool cut = false;
      for (const en::RowSpan& s : session.media_spans_) {
        const std::uint64_t end = std::uint64_t{s.first} + s.rows;
        if (end > unit.past && s.first < std::uint64_t{unit.past} + unit.rows &&
            (s.first < unit.past || end > std::uint64_t{unit.past} + unit.rows)) {
          cut = true;
        } else if (end > unit.past && s.first < std::uint64_t{unit.past} + unit.rows) {
          // RingW: nor may a span inside the chunk cross the end of a
          // sub-segment of a sub-segmented window ring (PlanRows ends the
          // chunk before one): refused for this unit, not the whole step.
          const std::uint64_t first = s.first - unit.past;
          const std::uint64_t last = end - 1 - unit.past;
          if (std::ranges::any_of(ring_sub_rows_,
                                  [&](std::uint32_t sub) { return first / sub != last / sub; })) {
            cut = true;
          }
        }
      }
      if (cut) {
        unit.result = Error(std::format(
            "{}'s prompt chunk [{}, {}) splits a bidirectional span or a ring sub-segment", name_,
            unit.past, unit.past + unit.rows));
        injected.resize(first_injected);
        continue;
      }
      en::SpansWithin(std::span<const en::RowSpan>(session.media_spans_), unit.past, unit.rows,
                      spans,
                      [](const en::RowSpan&, std::uint32_t first, std::uint32_t rows,
                         std::uint32_t) { return en::RowSpan{.first = first, .rows = rows}; });
    }
    if (unit.session && unit.session->device_first_ && unit.want_head && !scoring &&
        unit.all.size() == unit.session->tokens_.size()) {
      unit.session->chosen_.reset();
      unit.chosen = &unit.session->chosen_;
    }
    en::PrefillHint next{.rows = unit.next.rows,
                         .want_head = unit.next.want_head,
                         .after_rows = unit.next.after_rows,
                         .after_want_head = unit.next.after_want_head,
                         .embeds = unit.next.embeds,
                         .spans = unit.next.spans,
                         .after_embeds = unit.next.after_embeds,
                         .after_spans = unit.next.after_spans};
    if (prepared.size() == 1 && unit.session && !scoring && !unit.generation) {
      const auto prompt_rows = unit.session->prompt_rows();
      const auto current_end = unit.past + unit.rows;
      const auto session_chunk = unit.session->chunk_rows();
      if (next.rows == 0 && current_end < prompt_rows) {
        next.rows = unit.session->PlanRows(current_end, prompt_rows, session_chunk);
        next.want_head = current_end + next.rows == prompt_rows;
        unit.session->MediaShape(current_end, next.rows, next.embeds, next.spans);
      }
      const auto after = current_end + next.rows;
      if (next.rows != 0 && next.after_rows == 0 && after < prompt_rows) {
        next.after_rows = unit.session->PlanRows(after, prompt_rows, session_chunk);
        next.after_want_head = after + next.after_rows == prompt_rows;
        unit.session->MediaShape(after, next.after_rows, next.after_embeds, next.after_spans);
      }
    }
    const auto phase = [&] {
      if (scoring) return pl::Phase::kScore;
      return unit.generation ? pl::Phase::kDecode : pl::Phase::kPrefill;
    }();
    const auto outputs = [&]() -> std::uint32_t {
      if ((scoring || hidden) && !hidden_logits) return unit.want_head ? unit.rows : 0U;
      return unit.want_head ? 1U : 0U;
    }();
    const DecodeOutputMode continuation_mode = [&]() -> DecodeOutputMode {
      if (!unit.session) return {};
      if (unit.session->continuation_output_) return *unit.session->continuation_output_;
      if (!unit.session->has_continuation()) return {};
      return ResolveDecodeOutput(unit.session->continuation_sampling().value_or(true),
                                 /*need_logits=*/false, /*device_top=*/0, /*forced=*/false,
                                 unit.branch->tool_sampling_, unit.branch->grammar_constraint_);
    }();
    units.push_back(
        {.current = {.slot = Slot(*unit.branch),
                     .stage = 0,
                     .phase = phase,
                     .past = unit.past,
                     .rows = unit.rows,
                     .outputs = outputs,
                     .want_head = unit.want_head,
                     .greedy = unit.chosen != nullptr || unit.device_scored,
                     .sampled = unit.device_scored,
                     .row_invariant = false,
                     .alone = false,
                     .hidden = hidden && unit.want_head,
                     .hidden_logits = hidden_logits && unit.want_head,
                     .embeds = injected.size() != first_injected,
                     .spans = spans.size() != first_span},
         .work = {.tokens = media ? std::span<const std::int32_t>(unit.session->step_tokens_)
                                        .subspan(unit.past, unit.rows)
                                  : unit.all.subspan(unit.past, unit.rows),
                  .bytes = {},
                  .feature = {},
                  .history = unit.all,
                  .side = SideOf(unit.session, unit.past, unit.rows),
                  .injected = std::span(injected).subspan(first_injected),
                  .spans = std::span(spans).subspan(first_span),
                  .rotary = unit.branch->rotary_,
                  .sample = unit.sample},
         .next = next,
         .prompt_end = unit.session ? std::optional(unit.session->prompt_rows()) : std::nullopt,
         .remaining = unit.session ? unit.session->continuation_rows() : std::nullopt,
         .prompt_greedy = unit.session && unit.session->device_first_,
         .decode_greedy = continuation_mode.decode_greedy,
         .decode_sampled = continuation_mode.decode_sampled,
         .verify_greedy = continuation_mode.verify_greedy,
         .verify_sampled = continuation_mode.verify_sampled,
         .all_outputs = scoring || (hidden && !hidden_logits),
         .generation_expected = unit.session && unit.session->has_continuation(),
         .sampling = unit.session && unit.session->continuation_sampling().value_or(false),
         .hidden = hidden,
         .hidden_logits = hidden_logits});
    // A hidden chunk's rows to its port: its selected prompt rows, packed.
    published.push_back({});
    if (hidden) {
      const auto& session = *unit.session;
      const en::PromptWork prompt{.tokens = session.tokens_,
                                  .want_head = true,
                                  .all_outputs = !hidden_logits,
                                  .hidden = true,
                                  .select = session.select_,
                                  .port = session.port_};
      const std::size_t first = writes.size();
      published.back() =
          en::PrefillOrchestrator::Writes(prompt, unit.past, units.back().current, writes);
      units.back().work.port = session.port_;
      units.back().work.writes = std::span(writes).subspan(first);
    }
    of.push_back(i);
  }
  std::vector<en::PrefillPeer> peers;
  peers.reserve(active_branches_.size());
  for (const auto* branch : active_branches_) {
    if (!branch || !GenerationReadyFor(*branch) ||
        std::ranges::any_of(of, [&](auto i) { return prepared[i].branch == branch; }))
      continue;
    const auto past = CursorFor(*branch);
    if (past == 0 || past >= context_) continue;
    const DecodeOutputMode peer_mode = DecodeOutputFor(branch->generation_session_->options_);
    peers.push_back({.next = {.slot = Slot(*branch),
                              .stage = 0,
                              .phase = pl::Phase::kDecode,
                              .past = past,
                              .rows = 1,
                              .outputs = 1,
                              .want_head = true,
                              .greedy = peer_mode.decode_greedy,
                              .sampled = peer_mode.decode_sampled,
                              .row_invariant = false,  // decodes are ordinary (decoding.cc)
                              .alone = false},
                     .ready = true,
                     .verify_greedy = peer_mode.verify_greedy,
                     .verify_sampled = peer_mode.verify_sampled,
                     .sampling = sampling(*branch),
                     .remaining = RemainingGenerationRowsFor(*branch)});
  }
  // The drafter whose prompt rows CatchUpPrompt writes after each chunk.
  std::uint16_t catch_up_stage = 0;
  if (speculative_ && !drafter_pending_) {
    for (const auto& d : drafter_specs_) {
      if (d.catch_up && d.features && d.shape == en::DrafterSpec::Shape::kAutoregressive &&
          !d.anchored && !d.borrows_target) {
        catch_up_stage = d.stage;
        break;
      }
    }
  }
  const en::PrefillContinuation continuation{
      .speculate = speculate_ && !drafter_pending_ && verify_rows_ > 1,
      .row_invariant = speculative_ && speculative_->mode().row_invariant,
      .verify_rows = verify_rows_,
      .min_verify_rows =
          (branch_depth_ || (!drafter_specs_.empty() && drafter_specs_.front().adaptive_verify))
              ? 1U
              : drafter_verify_rows_,
      .drafter_verify_rows = (drafted_ && !drafter_pending_) ? drafter_verify_rows_ : 0U,
      .plain =
          [&](std::uint32_t owners, bool sampled) {
            // A probe never runs in a wave joined with a prompt: a new
            // composition, whose graphs are warm-up (ProbeReady).
            const bool verify_width_managed = speculative_ &&
                                              speculative_->mode().drafters.size() == 1 &&
                                              speculative_->mode().drafters[0].adaptive_verify;
            return !speculate_ || drafter_pending_ || history_only_ ||
                   (wave_mode_ && !(verify_width_managed && !wave_mode_->forced(owners)) &&
                    (wave_mode_->Choose(owners, sampled) ==
                         execution::AdaptiveWaveMode::Mode::kPlain ||
                     wave_mode_->probing(owners, sampled)));
          },
      .catch_up_stage = catch_up_stage};
  struct ClearScheduledPlePrefetch {
    en::ModelRunner* runner = nullptr;
    ~ClearScheduledPlePrefetch() {
      if (runner != nullptr) en::StepTransaction::ClearUpcomingPlePrefetch(*runner);
    }
  } clear_ple_prefetch{runner_.get()};
  if (of.size() == 1) {
    const auto& unit = prepared[of.front()];
    const std::size_t upcoming_rows =
        units.front().next.rows > 0 ? units.front().next.rows : prefill_.chunk_rows;
    en::StepTransaction::ScheduleUpcomingPlePrefetch(*runner_, 0, unit.all, unit.past + unit.rows,
                                                     upcoming_rows);
  }
  en::PrefillOrchestrator prefill(*runner_, *composer_, prefill_);
  const auto report = prefill.StepPrepared(units, peers, continuation);
  if (report.refusal) {
    for (const auto i : of) {
      prepared[i].result = Error(report.refusal->what);
      prepared[i].capacity_refused = report.refusal->capacity_refused;
      prepared[i].short_bytes = report.refusal->short_bytes;
      MarkCapacityRefused(*prepared[i].branch, prepared[i].capacity_refused);
    }
    return Error(report.refusal->what);
  }
  std::size_t completed = 0;
  // The prompt rows each committed chunk gives its drafters (CatchUpPrompt).
  std::vector<en::PromptCatchUp> drafted_prompts;
  drafted_prompts.reserve(units.size());
  for (std::size_t j = 0; j < units.size(); ++j) {
    auto& unit = prepared[of[j]];
    const auto& outcome = report.outcomes()[j];
    if (outcome.refusal) {
      unit.result = Error(outcome.refusal->what);
      unit.capacity_refused = outcome.refusal->capacity_refused;
      unit.short_bytes = outcome.refusal->short_bytes;
      MarkCapacityRefused(*unit.branch, unit.capacity_refused);
      continue;
    }
    ++completed;
    unit.retired = true;
    if (!unit.generation) {
      const auto slot = units[j].current.slot;
      // A score that generates nothing leaves its drafters' rows stale.
      const bool generates =
          !unit.session || !unit.session->scoring() || unit.session->has_continuation();
      if (speculative_ && !drafter_pending_ && generates) {
        const bool restart = unit.past == 0 || (slot < reset_.size() && reset_[slot]);
        if (slot < reset_.size()) reset_[slot] = false;
        drafted_prompts.push_back(
            {.slot = slot, .first = unit.past, .history = unit.all, .restart = restart});
      } else {
        ResetDrafters(slot);
      }
    }
    if (unit.session && unit.session->hidden_logits_) {
      // A side step's last chunk: its head's row of logits, then its
      // final-norm row (in its port too); earlier chunks are state only.
      if (unit.want_head) {
        const std::size_t logits = std::size_t{logit_width_} * sizeof(float);
        const std::uint64_t row = runner_ ? runner_->hidden_row_bytes() : 0;
        if (units[j].current.outputs != 1 || row == 0 || outcome.outputs.size() != logits + row) {
          unit.result = Error("a side step returned no complete logits and final-norm row");
          unit.branch->needs_clear_ = true;
          continue;
        }
        unit.session->published_ += published[j].rows;
        if (unit.logits) {
          const auto* first = reinterpret_cast<const float*>(outcome.outputs.data());
          unit.logits->assign(first, first + logit_width_);
        }
      } else if (unit.logits) {
        unit.logits->clear();
      }
      unit.result = {};
      continue;
    }
    if (unit.session && unit.session->hidden()) {
      // Its rows are in its port (and the host outputs); no head row.
      const auto outputs = units[j].current.outputs;
      if (unit.want_head &&
          (outputs == 0 || outcome.outputs.empty() ||
           outcome.outputs.size() % (std::size_t{outputs} * sizeof(float)) != 0)) {
        unit.result = Error("a hidden chunk returned no complete final-norm rows");
        unit.branch->needs_clear_ = true;
        continue;
      }
      unit.session->published_ += published[j].rows;
      if (unit.logits) unit.logits->clear();
      unit.result = {};
      continue;
    }
    if (unit.chosen) {
      std::int32_t token = 0;
      if (outcome.outputs.size() != sizeof(token)) {
        unit.result = Error("causal step returned no complete device token");
        if (unit.session) unit.branch->needs_clear_ = true;
        continue;
      }
      std::memcpy(&token, outcome.outputs.data(), sizeof(token));
      if (!execution::InVocabulary(token, tokenizer_ ? tokenizer_->size() : 0) ||
          std::cmp_greater_equal(token, logit_width_)) {
        unit.result = Error("causal step returned an invalid device token");
        // Native work already advanced the slot, but CompleteChunk will not
        // publish the failed prompt's history. Reuse must clear that unmatched
        // state before admitting another prompt, leaving healthy peers intact.
        if (unit.session) unit.branch->needs_clear_ = true;
        continue;
      }
      *unit.chosen = token;
      if (unit.logits) unit.logits->clear();
      ++counts_.greedy_tokens;
    } else if (unit.want_head && unit.device_scored) {
      // Each row's record (T6a-3): published as the session's records.
      if (outcome.outputs.size() !=
          std::size_t{unit.rows} * execution::kSampleRecordWords * sizeof(std::int32_t)) {
        unit.result = Error("a device-scored chunk returned no record a row");
        unit.branch->needs_clear_ = true;
        continue;
      }
      unit.scored = {.bytes = outcome.outputs,
                     .first = unit.past,
                     .rows = unit.rows,
                     .width = static_cast<std::uint32_t>(execution::kSampleRecordWords),
                     .records = true};
      counts_.scored_rows += unit.rows;
      if (unit.logits) unit.logits->clear();
    } else if (unit.want_head) {
      const bool scoring = unit.session && unit.session->scoring();
      const auto expected_rows = scoring ? unit.rows : 1U;
      auto actual_rows = HeadRows(outcome.outputs);
      if (!actual_rows || *actual_rows != expected_rows) {
        unit.result = Error(actual_rows ? "scoring result row count differs from retired work"
                                        : actual_rows.error());
        continue;
      }
      if (scoring)
        unit.scored = {
            .bytes = outcome.outputs, .first = unit.past, .rows = unit.rows, .width = logit_width_};
      auto row = LogitsRow(outcome.outputs, expected_rows - 1);
      if (!row) {
        unit.result = Error(row.error());
        continue;
      }
      if (unit.logits) unit.logits->assign(row->begin(), row->end());
    } else if (unit.logits) {
      unit.logits->clear();
    }
    unit.result = {};
  }
  // Each drafter that keeps prompt rows of its own writes them now, while
  // the target's tap still holds their features.
  CatchUpPrompt(drafted_prompts);
  // Every prompt dispatch: its steps, the chunks they ran and their rows
  // (alone and joined alike; the report's view of how prompts joined).
  counts_.prefill_steps += report.steps;
  counts_.prefill_chunks += completed;
  for (std::size_t j = 0; j < units.size(); ++j)
    if (!report.outcomes()[j].refusal) counts_.prefill_rows += units[j].current.rows;
  if (completed > 1 && report.steps < completed) {
    const bool mixed =
        std::ranges::any_of(prepared, [](const auto& unit) { return unit.generation != nullptr; });
    auto& steps = mixed ? counts_.joined_causal_steps : counts_.joined_prefill_steps;
    auto& rows = mixed ? counts_.joined_causal_rows : counts_.joined_prefill_rows;
    ++steps;
    for (std::size_t j = 0; j < units.size(); ++j)
      if (!report.outcomes()[j].refusal) rows += units[j].current.rows;
  }
  return GenerationCohortUsable() ? Status{}
                                  : Error(std::format("{}'s request cohort faulted", name_));
}

Status Llm::RunPreparedCausalWave(std::span<PreparedPrefill> prompts,
                                  std::span<PreparedGeneration> generations) {
  if (!supports_causal_waves() || prompts.size() + generations.size() > caps_.max_segments ||
      prompts.size() + generations.size() > kMaxBranches)
    return Error("mixed causal dispatch exceeds its actual mechanical policy");
  if (std::ranges::any_of(generations, [](const auto& unit) { return unit.step.forced; })) {
    // Certain causal spans have their own semantic rows (and possibly genuine
    // all-row scores). Keep those owners together in the common decoder;
    // ordinary mixed prompt/decode owners retain their existing joined wave.
    std::array<PreparedGeneration, kMaxBranches> certain{};
    std::array<PreparedGeneration, kMaxBranches> ordinary{};
    std::array<std::size_t, kMaxBranches> ci{};
    std::array<std::size_t, kMaxBranches> oi{};
    std::size_t nc = 0;
    std::size_t no = 0;
    for (std::size_t i = 0; i < generations.size(); ++i) {
      if (generations[i].step.forced) {
        ci[nc] = i;
        certain[nc++] = std::move(generations[i]);
      } else {
        oi[no] = i;
        ordinary[no++] = std::move(generations[i]);
      }
    }
    auto result = RunPreparedGenerationWave(std::span(certain).first(nc));
    if (result && (!prompts.empty() || no != 0))
      result = RunPreparedCausalWave(prompts, std::span(ordinary).first(no));
    for (std::size_t i = 0; i < nc; ++i) generations[ci[i]] = std::move(certain[i]);
    for (std::size_t i = 0; i < no; ++i) generations[oi[i]] = std::move(ordinary[i]);
    return result;
  }
  const bool any_speculative =
      std::ranges::any_of(generations, [](const auto& unit) { return unit.step.speculative; });
  const auto width = static_cast<std::uint32_t>(prompts.size() + generations.size());
  const bool sampled =
      std::ranges::any_of(generations, [this](const auto& unit) { return sampling(*unit.branch); });
  const bool verify_width_managed = speculative_ && speculative_->mode().drafters.size() == 1 &&
                                    speculative_->mode().drafters[0].adaptive_verify;
  bool plain = any_speculative &&
               ((wave_mode_ && !(verify_width_managed && !wave_mode_->forced(width)) &&
                 (wave_mode_->Choose(width, sampled) == execution::AdaptiveWaveMode::Mode::kPlain ||
                  wave_mode_->probing(width, sampled))) ||
                (generations.size() == 1 && generations[0].step.left == 1));
  bool verify_width_plain = false;
  std::array<en::DecodeWork, kMaxBranches> verify_plain_work{};
  std::size_t verify_plain_count = 0;
  if (any_speculative && !plain && verify_width_managed &&
      !(wave_mode_ && wave_mode_->forced(width))) {
    for (std::size_t i = 0; i < generations.size(); ++i) {
      const PreparedGeneration& unit = generations[i];
      if (!unit.step.speculative) continue;
      verify_plain_work[verify_plain_count++] =
          en::DecodeWork{.slot = Slot(*unit.branch),
                         .history = unit.step.all,
                         .left = std::max<std::uint32_t>(unit.step.left, 1),
                         .greedy = !sampling(*unit.branch)};
    }
    if (verify_plain_count > 0 &&
        speculative_->VerifyWidthPrefersPlain(
            std::span<const en::DecodeWork>(verify_plain_work.data(), verify_plain_count))) {
      plain = true;
      verify_width_plain = true;
    }
  }
  if (any_speculative && !plain && history_only_ && speculative_ &&
      !(wave_mode_ && wave_mode_->forced(width))) {
    const auto gen_width = static_cast<std::uint32_t>(generations.size());
    std::uint32_t max_past = 0U;
    for (const auto& unit : generations) max_past = std::max(max_past, unit.step.position);
    const std::size_t verify_band = execution::VerifyWidthSelector::ContextBand(max_past);
    if (gen_width >= 1U && gen_width <= execution::AdaptiveWaveMode::kMaxWidth &&
        verify_band < execution::VerifyBucketCosts::kContextBands &&
        speculative_->verify_buckets().IsObserved(gen_width, verify_band, 0U)) {
      std::array<en::DecodeWork, kMaxBranches> probe_work{};
      for (std::size_t i = 0; i < generations.size(); ++i) {
        const PreparedGeneration& unit = generations[i];
        const std::uint32_t slot = Slot(*unit.branch);
        anchor_only_[slot] = unit.anchor_only;
        probe_work[i] = en::DecodeWork{.slot = slot,
                                       .history = unit.step.all,
                                       .left = std::max<std::uint32_t>(unit.step.left, 1),
                                       .greedy = !sampling(*unit.branch)};
      }
      if (speculative_->HistoryPrefersPlain(
              std::span<const en::DecodeWork>(probe_work.data(), generations.size()))) {
        plain = true;
      }
    }
  }

  if (!any_speculative || plain) {
    const bool track_plain_cost = plain && prompts.empty() && !generations.empty() && speculative_;
    const auto plain_steady_mark = [this]() -> std::array<std::uint64_t, 4> {
      if (!runner_) return {};
      const en::GraphStats& g = runner_->graph_stats();
      return {g.captured + g.refused, g.recordings + OverlapMark(), runner_->plans().size(),
              runner_->graphs() ? g.eager : 0U};
    };
    const auto plain_steady_before =
        track_plain_cost ? plain_steady_mark() : std::array<std::uint64_t, 4>{};
    const auto plain_started = track_plain_cost ? std::chrono::steady_clock::now()
                                                : std::chrono::steady_clock::time_point{};
    std::array<PreparedPrefill, kMaxBranches> storage{};
    std::array<std::size_t, kMaxBranches> source{};
    std::size_t count = 0;
    for (std::size_t i = 0; i < prompts.size(); ++i) {
      storage[count] = std::move(prompts[i]);
      source[count++] = i;
    }
    for (std::size_t i = 0; i < generations.size(); ++i) {
      auto& unit = generations[i];
      unit.chosen.reset();
      storage[count] = {.session = nullptr,
                        .branch = unit.branch,
                        .all = unit.step.all,
                        .past = unit.step.position,
                        .rows = 1,
                        .want_head = true,
                        .next = {},
                        .logits = &unit.row,
                        .result = {},
                        .generation = unit.session,
                        // An unbounded padded head's joined decode returns its row:
                        // no head row is read back here to choose again from
                        // (RE-050; a served head is bounded, so this is defensive).
                        .chosen = device_greedy_ && !PaddedHead() && GreedyWithoutRows(unit)
                                      ? &unit.chosen
                                      : nullptr};
      source[count++] = prompts.size() + i;
    }
    // Both maps are caller-bounded by the existing slot representation; all
    // dynamic native dispatch metadata is paid by RunPrefill before construction.
    auto prepared = std::span(storage).first(count);
    // Keep the source map in the same order as each moved descriptor.
    for (std::size_t i = 1; i < count; ++i)
      for (std::size_t j = i; j && Slot(*prepared[j].branch) < Slot(*prepared[j - 1].branch); --j) {
        std::swap(prepared[j], prepared[j - 1]);
        std::swap(source[j], source[j - 1]);
      }
    const auto result = RunPrefill(prepared);
    for (std::size_t i = 0; i < count; ++i) {
      if (source[i] < prompts.size()) {
        prompts[source[i]] = std::move(prepared[i]);
      } else {
        auto& unit = generations[source[i] - prompts.size()];
        unit.result = std::move(prepared[i].result);
        unit.anchor_processed = !unit.result && prepared[i].retired;
        if (!unit.result) {
          unit.failed_prefix_valid = StateUsableFor(*unit.branch);
        } else if (unit.step.speculative) {
          auto token = unit.chosen
                           ? std::expected<std::int32_t, std::string>(*unit.chosen)
                           : Choose(*unit.branch, unit.row, std::uint64_t{unit.step.position} + 1);
          if (!token) {
            unit.result = Error(token.error());
            unit.anchor_processed = true;
            continue;
          }
          unit.kept = {*token};
          unit.drafted = 0;
          unit.filler_kept = 0;
          if (unit.step.need_logits) unit.logits.push_back(std::move(unit.row));
          ++counts_.speculative_units;
        }
      }
    }
    const bool all_gen_ok =
        std::ranges::all_of(generations, [](const auto& unit) { return unit.result.has_value(); });
    if (track_plain_cost && all_gen_ok) {
      std::uint32_t max_past = 0U;
      for (const auto& unit : generations) max_past = std::max(max_past, unit.step.position);
      double plain_ms = 0.0;
      if (plain_steady_mark() == plain_steady_before) {
        const double step_ms = std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - plain_started)
                                   .count();
        if (step_ms >= 0.5) plain_ms = step_ms;
      }
      if (verify_width_plain && verify_plain_count > 0) {
        const bool all_verify_plain = verify_plain_count == generations.size();
        speculative_->ObserveVerifyPlainStep(
            std::span<const en::DecodeWork>(verify_plain_work.data(), verify_plain_count),
            all_verify_plain ? plain_ms : 0.0);
        if (!all_verify_plain && plain_ms > 0.0) {
          speculative_->ObserveVerifyCost(static_cast<std::uint32_t>(generations.size()), max_past,
                                          0U, plain_ms);
        }
      } else if (plain_ms > 0.0) {
        speculative_->ObserveVerifyCost(static_cast<std::uint32_t>(generations.size()), max_past,
                                        0U, plain_ms);
      }
    }
    if (plain && wave_mode_ && all_gen_ok)
      wave_mode_->Observe(width, execution::AdaptiveWaveMode::Mode::kPlain, 0, 0, sampled);
    return result;
  }

  if (!speculative_) return Error(std::format("{} has no drafter to speculate with", name_));

  std::vector<en::DecodeWork> spec_work;
  std::vector<std::size_t> spec_indices;
  spec_work.reserve(generations.size());
  spec_indices.reserve(generations.size());
  const auto device_for = [this](const PreparedGeneration& unit) {
    return device_verify_ && unit.branch != nullptr && &unit.branch->model() == this &&
           !unit.step.need_logits && !sampling(*unit.branch) && DeviceChooses(*unit.branch);
  };
  for (std::size_t i = 0; i < generations.size(); ++i) {
    auto& unit = generations[i];
    if (unit.step.speculative) {
      const bool owner_device = device_for(unit);
      const auto slot = Slot(*unit.branch);
      read_rows_.at(slot).reset();
      verify_tokens_.at(slot) = owner_device;
      // A prompt wave's continuation verifies a sampled owner on the host.
      verify_sampled_.at(slot) = false;
      verify_score_top_.at(slot) = 0;
      want_rows_.at(slot) = unit.step.need_logits;
      verified_rows_.at(slot).clear();
      verified_scores_.at(slot).clear();
      draft_proposals_.at(slot).clear();
      draft_confidences_.at(slot).clear();
      anchor_only_[slot] = unit.anchor_only;
      history_given_.at(slot) = 0;
      spec_work.push_back({.slot = slot,
                           .history = unit.step.all,
                           .left = std::max<std::uint32_t>(unit.step.left, 1),
                           .greedy = owner_device,
                           .score = {},
                           .certain = {},
                           .certain_scores = false,
                           .rotary = unit.branch->rotary_,
                           .fill_verify = FillsVerifyFor(*unit.branch) && !unit.step.need_logits});
      spec_indices.push_back(i);
    }
  }
  SyncDrafters(spec_work);

  std::uint32_t mixed_wave_steps = 0;
  bool verify_ran = false;
  auto verify_runner = [&](std::span<const en::PendingWork> verify_pending,
                           std::span<const en::SegmentWork> verify_segments,
                           const en::WaveReadback& verify_readback) -> en::WaveReport {
    verify_ran = true;
    std::vector<en::PendingWork> combined_pending;
    std::vector<en::SegmentWork> combined_segments;
    std::vector<std::span<const std::int32_t>> combined_histories;
    const std::size_t total_count =
        prompts.size() + (generations.size() - spec_indices.size()) + verify_pending.size();
    combined_pending.reserve(total_count);
    combined_segments.reserve(total_count);
    combined_histories.reserve(total_count);

    // 1. Prompts
    for (auto& p : prompts) {
      const bool scoring = p.session && p.session->scoring();
      combined_pending.push_back({
          .slot = Slot(*p.branch),
          .stage = 0,
          .phase = pl::Phase::kPrefill,
          .past = p.past,
          .rows = p.rows,
          .outputs = [&]() -> std::uint32_t {
            if (scoring) return p.rows;
            return p.want_head ? 1U : 0U;
          }(),
          .want_head = p.want_head,
          .greedy = false,
          .row_invariant = false,
          .alone = false,
      });
      combined_segments.push_back({
          .tokens = p.all.subspan(p.past, p.rows),
          .bytes = {},
          .feature = {},
          .history = p.all,
          .side = SideOf(p.session, p.past, p.rows),
          .rotary = p.branch->rotary_,
      });
      combined_histories.push_back(p.all);
    }

    // 2. Non-speculative generations
    std::vector<std::size_t> non_spec_indices;
    // Whether each one's segment returns its device-chosen token (4 bytes)
    // rather than its logits row: decided here, read when its outcome maps
    // back (`chosen` is empty until then).
    std::vector<bool> non_spec_greedy;
    for (std::size_t i = 0; i < generations.size(); ++i) {
      if (!generations[i].step.speculative) {
        auto& g = generations[i];
        g.chosen.reset();
        const bool greedy = device_greedy_ && !PaddedHead() && GreedyWithoutRows(g);
        non_spec_greedy.push_back(greedy);
        combined_pending.push_back({
            .slot = Slot(*g.branch),
            .stage = 0,
            .phase = pl::Phase::kDecode,
            .past = g.step.position,
            .rows = 1,
            .outputs = 1,
            .want_head = true,
            .greedy = greedy,
            .row_invariant = false,
            .alone = false,
        });
        combined_segments.push_back({
            .tokens = g.step.all.subspan(g.step.position, 1),
            .bytes = {},
            .feature = {},
            .history = g.step.all,
            .rotary = g.branch->rotary_,
        });
        combined_histories.push_back(g.step.all);
        non_spec_indices.push_back(i);
      }
    }

    // 3. Speculative verify
    const std::size_t v_start = combined_pending.size();
    for (std::size_t i = 0; i < verify_pending.size(); ++i) {
      combined_pending.push_back(verify_pending[i]);
      combined_segments.push_back(verify_segments[i]);
      combined_histories.push_back(verify_segments[i].history);
    }

    en::WaveReadback combined_readback;
    if (verify_readback.want && verify_readback.take) {
      combined_readback.want =
          [verify_readback, v_start, v_count = verify_pending.size()](
              std::size_t j, std::span<const std::int32_t> tokens,
              std::span<const std::byte> outputs) -> std::optional<std::uint32_t> {
        if (j >= v_start && j < v_start + v_count) {
          return verify_readback.want(j - v_start, tokens, outputs);
        }
        return std::nullopt;
      };
      combined_readback.take = [verify_readback, v_start, v_count = verify_pending.size()](
                                   std::size_t j, std::uint32_t row,
                                   std::expected<std::span<const std::byte>, std::string> logits) {
        if (j >= v_start && j < v_start + v_count) {
          verify_readback.take(j - v_start, row, std::move(logits));
        }
      };
    }

    auto wave = en::RunPromptWave(*runner_, *composer_, combined_pending, combined_segments,
                                  combined_histories, {}, combined_readback);
    mixed_wave_steps = wave.steps;

    // Partition outcomes back to prompts
    for (std::size_t i = 0; i < prompts.size(); ++i) {
      auto& p = prompts[i];
      const auto& outcome = wave.outcomes[i];
      if (outcome.refusal) {
        p.result = Error(outcome.refusal->what);
        p.capacity_refused = outcome.refusal->capacity_refused;
        MarkCapacityRefused(*p.branch, p.capacity_refused);
        continue;
      }
      p.retired = true;
      if (p.want_head) {
        const bool scoring = p.session && p.session->scoring();
        const auto expected_rows = scoring ? p.rows : 1U;
        auto actual_rows = HeadRows(outcome.outputs);
        if (!actual_rows || *actual_rows != expected_rows) {
          p.result = Error(actual_rows ? "scoring result row count differs from retired work"
                                       : actual_rows.error());
          continue;
        }
        if (scoring)
          p.scored = {
              .bytes = outcome.outputs, .first = p.past, .rows = p.rows, .width = logit_width_};
        auto row = LogitsRow(outcome.outputs, expected_rows - 1);
        if (!row) {
          p.result = Error(row.error());
          continue;
        }
        if (p.logits) p.logits->assign(row->begin(), row->end());
      } else if (p.logits) {
        p.logits->clear();
      }
      p.result = {};
    }

    // Partition outcomes back to non-speculative generations
    for (std::size_t k = 0; k < non_spec_indices.size(); ++k) {
      auto& g = generations[non_spec_indices[k]];
      const auto& outcome = wave.outcomes[prompts.size() + k];
      if (outcome.refusal) {
        g.result = Error(outcome.refusal->what);
        g.failed_prefix_valid = StateUsableFor(*g.branch);
        continue;
      }
      if (non_spec_greedy[k]) {
        std::int32_t token = 0;
        if (outcome.outputs.size() != sizeof(token)) {
          g.result = Error("causal step returned no complete device token");
          continue;
        }
        std::memcpy(&token, outcome.outputs.data(), sizeof(token));
        if (!execution::InVocabulary(token, tokenizer_ ? tokenizer_->size() : 0) ||
            std::cmp_greater_equal(token, logit_width_)) {
          g.result = Error("causal step returned an invalid device token");
          continue;
        }
        g.chosen = token;
        ++counts_.greedy_tokens;
      } else {
        auto row = LogitsRow(outcome.outputs, 0);
        if (!row) {
          g.result = Error(row.error());
          continue;
        }
        g.row.assign(row->begin(), row->end());
      }
      g.result = {};
    }

    en::WaveReport verify_report;
    verify_report.steps = wave.steps;
    verify_report.recomposed = wave.recomposed;
    verify_report.outcomes.assign(
        wave.outcomes.begin() + static_cast<std::ptrdiff_t>(v_start),
        wave.outcomes.begin() + static_cast<std::ptrdiff_t>(v_start + verify_pending.size()));
    return verify_report;
  };

  const bool can_readback_draft_logits =
      std::ranges::any_of(drafter_specs_, [](const en::DrafterSpec& d) {
        if (!d.device_tokens) return false;
        const bool identity = !d.head_ids || d.head_ids->empty();
        const bool injective =
            !identity && d.head_ids->size() > 1 && (*d.head_ids)[0] != (*d.head_ids)[1];
        return identity || injective;
      });
  const bool any_sampled_wave =
      can_readback_draft_logits && std::ranges::any_of(spec_indices, [&](std::size_t idx) {
        return generations[idx].branch != nullptr && sampling(*generations[idx].branch);
      });
  if (any_sampled_wave && runner_) en::SetDraftLogitsReadback(&*runner_, true);
  struct WaveDraftReadbackGuard {
    en::ModelRunner* runner;
    bool active;
    WaveDraftReadbackGuard(en::ModelRunner* r, bool a) : runner(r), active(a) {}
    WaveDraftReadbackGuard(const WaveDraftReadbackGuard&) = delete;
    WaveDraftReadbackGuard& operator=(const WaveDraftReadbackGuard&) = delete;
    WaveDraftReadbackGuard(WaveDraftReadbackGuard&&) = delete;
    WaveDraftReadbackGuard& operator=(WaveDraftReadbackGuard&&) = delete;
    ~WaveDraftReadbackGuard() {
      if (active && runner != nullptr) en::SetDraftLogitsReadback(runner, false);
    }
  } wave_draft_readback_guard{runner_ ? &*runner_ : nullptr, any_sampled_wave};
  if (!speculative_) return Error("speculative engine unavailable");
  const bool track_adaptive_verify =
      !drafter_specs_.empty() && drafter_specs_.front().adaptive_verify;
  const bool track_verify_cost =
      (track_adaptive_verify || history_only_ || speculative_->mode().history_depth != 0U) &&
      prompts.empty() && !spec_work.empty() && spec_indices.size() == generations.size();
  const auto steady_mark = [this]() -> std::array<std::uint64_t, 4> {
    if (!runner_) return {};
    const en::GraphStats& g = runner_->graph_stats();
    return {g.captured + g.refused, g.recordings + OverlapMark(), runner_->plans().size(),
            runner_->graphs() ? g.eager : 0U};
  };
  const auto verify_steady_before =
      track_verify_cost ? steady_mark() : std::array<std::uint64_t, 4>{};
  const auto verify_started = track_verify_cost ? std::chrono::steady_clock::now()
                                                : std::chrono::steady_clock::time_point{};
  const en::DecodeReport report = speculative_->Step(spec_work, verify_runner);
  if (track_verify_cost && verify_ran && steady_mark() == verify_steady_before) {
    const double step_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - verify_started)
            .count();
    bool all_ok = true;
    bool all_drafter_free = true;
    bool any_history = false;
    std::uint32_t max_verified_rows = 0U;
    std::uint32_t max_past = 0U;
    for (std::size_t k = 0; k < spec_work.size(); ++k) {
      const PreparedGeneration& unit = generations[spec_indices[k]];
      const en::DecodeOutcome& out = report.outcomes[k];
      const bool draft_refused =
          std::ranges::any_of(out.drafts, [](const auto& d) { return d.refusal.has_value(); });
      if (out.refusal || draft_refused || out.verified_rows == 0U) {
        all_ok = false;
        break;
      }
      if (!history_only_ && !out.drafts.empty()) {
        all_drafter_free = false;
      }
      if (out.history_proposed || out.history_chained > 0U) {
        any_history = true;
      }
      max_verified_rows = std::max(max_verified_rows, out.verified_rows);
      max_past = std::max(max_past, unit.step.position);
    }
    if (all_ok && step_ms >= 0.5 && max_verified_rows >= 2U) {
      if (all_drafter_free) {
        speculative_->ObserveVerifyOnlyCost(static_cast<std::uint32_t>(spec_work.size()), max_past,
                                            max_verified_rows - 1U, step_ms);
      } else if (track_adaptive_verify && !any_history) {
        speculative_->ObserveVerifyCost(static_cast<std::uint32_t>(spec_work.size()), max_past,
                                        max_verified_rows - 1U, step_ms);
      }
    }
  }
  if (!verify_ran && (!prompts.empty() || spec_indices.size() < generations.size())) {
    (void)verify_runner({}, {}, {});
  }
  std::uint32_t complete = 0;
  std::uint32_t committed = 0;
  std::array<std::uint32_t, execution::AdaptiveWaveMode::kMaxWidth> member_kept{};
  std::uint64_t member_sig = 0;
  for (std::size_t k = 0; k < spec_work.size(); ++k) {
    PreparedGeneration& unit = generations[spec_indices[k]];
    const en::DecodeOutcome& out = report.outcomes[k];
    const std::uint32_t slot = spec_work[k].slot;
    unit.drafted += out.proposed.size();
    counts_.drafted += out.proposed.size();
    ++counts_.speculative_units;
    if (!out.proposed.empty()) ++counts_.drafts;
    if (out.refusal) {
      counts_.discarded += out.discarded ? 1 : 0;
      unit.result = Error(out.refusal->what);
      if (out.anchor_committed) {
        unit.anchor_processed = true;
        unit.failed_prefix_valid = false;
      } else {
        unit.failed_prefix_valid = StateUsableFor(*unit.branch);
      }
      verified_rows_.at(slot).clear();
      draft_proposals_.at(slot).clear();
      draft_confidences_.at(slot).clear();
      continue;
    }
    // A full verify that joined its wave: unlike RunSpeculative's count,
    // which times a wave joined or not, a causal wave's kept average counts
    // joined verifies only (this site times nothing).
    if (wave_mode_ && out.full && unit.step.left > out.proposed.size() &&
        out.joined.size() > out.outputs.size()) {
      if (complete < member_kept.size()) member_kept[complete] = out.kept;
      if (unit.session != nullptr)
        member_sig = (member_sig * 0x9e3779b97f4a7c15ULL) ^
                     execution::AdaptiveWaveMode::Identity(unit.session->policy_serial_);
      ++complete;
      committed += out.kept;
    }
    {
      const std::size_t kept_rows = out.kept > 0 ? out.kept - 1 : 0;
      counts_.accepted += std::min<std::size_t>(kept_rows, out.proposed.size());
      unit.filler_kept = kept_rows - std::min<std::size_t>(kept_rows, out.proposed.size());
    }
    unit.kept = out.tokens;
    if (unit.step.need_logits) {
      unit.logits = std::move(verified_rows_.at(slot));
      if (unit.logits.size() > unit.kept.size()) unit.logits.resize(unit.kept.size());
    }
    verified_rows_.at(slot).clear();
    unit.result = {};
  }
  if (wave_mode_) {
    const std::span<const std::uint32_t> members =
        (complete == width && width <= member_kept.size())
            ? std::span<const std::uint32_t>(member_kept.data(), complete)
            : std::span<const std::uint32_t>{};
    wave_mode_->Observe(width, execution::AdaptiveWaveMode::Mode::kSpeculative, committed, complete,
                        sampled, members, member_sig);
    if (!sampled && wave_mode_->kept_measured(width))
      calibration_samples_.WaveKept(width, wave_mode_->kept(width));
  }

  std::vector<en::PromptCatchUp> drafted_prompts;
  drafted_prompts.reserve(prompts.size());
  for (auto& p : prompts) {
    if (p.result) {
      const auto slot = Slot(*p.branch);
      const bool generates = !p.session || !p.session->scoring() || p.session->has_continuation();
      if (speculative_ && !drafter_pending_ && generates) {
        const bool restart = p.past == 0 || (slot < reset_.size() && reset_[slot]);
        if (slot < reset_.size()) reset_[slot] = false;
        drafted_prompts.push_back(
            {.slot = slot, .first = p.past, .history = p.all, .restart = restart});
      } else {
        ResetDrafters(slot);
      }
    }
  }
  CatchUpPrompt(drafted_prompts);

  if (mixed_wave_steps > 0) {
    ++counts_.joined_causal_steps;
    for (const auto& p : prompts) {
      if (p.result) counts_.joined_causal_rows += p.rows;
    }
    for (const auto& g : generations) {
      if (g.result) counts_.joined_causal_rows += g.step.speculative ? g.kept.size() : 1;
    }
    if (generations.size() > 1) {
      ++counts_.joined_waves;
      counts_.joined_units += generations.size();
    }
  }
  return GenerationCohortUsable() ? Status{}
                                  : Error(std::format("{}'s request cohort faulted", name_));
}

std::uint32_t Llm::ScoreChunkRowsFor(const Branch& /*branch*/) const {
  if (!runner_) return 0;
  return std::min(max_rows_, runner_->slots().layout(0).max_rows);
}

Status Llm::RunPreparedPrefillWave(std::span<PreparedPrefill> prepared) {
  if (prepared.empty() || prepared.size() > prefill_wave_capacity()) {
    return Error(std::format("{}'s prompt wave exceeds its capability", name_));
  }
  if (prepared.size() != 1 || !prepared[0].session || !prepared[0].session->scoring())
    return RunPrefill(prepared);
  auto& unit = prepared[0];
  const auto original = unit.all;
  // This only chooses a candidate; the exact selected target resources and
  // all results still go through complete-batch admission before progress.
  // A head row needs device output, pinned DMA and immutable host publication.
  // A device-scored row (T6a-3) keeps its logits on the device only and
  // publishes a record.
  const bool device_scored = unit.session->device_top_ != 0;
  std::uint64_t row_cost = 0;
  if (__builtin_mul_overflow(std::uint64_t{logit_width_},
                             std::uint64_t{(device_scored ? 1U : 3U) * sizeof(float)}, &row_cost) ||
      __builtin_add_overflow(
          row_cost, device_scored ? execution::kSampleRecordWords * sizeof(std::int32_t) : 0U,
          &row_cost) ||
      row_cost == 0) {
    unit.result = Error("scoring head resource extent overflows");
    return unit.result;
  }
  // Room is asked for in whole extents (the reclaim's granule).
  const auto granule = [](std::uint64_t bytes) {
    const std::uint64_t extent = en::kPagedExtent;
    return bytes > UINT64_MAX - extent ? bytes : (bytes + extent - 1) / extent * extent;
  };
  // Idle conversations' retained state gives way before the batch shrinks
  // (D-007's order, D3a-j): the rows a request scores together, and so
  // their arithmetic, do not depend on what idle conversations retain. A
  // clean capacity refusal asks for the measured shortfall only: what the
  // refused batch still had to allocate less what was free when it was
  // refused, as the engine measured it (Llm::RoomReclaim). It asks once a
  // batch size, all of it or nothing, so a spill is made only when it lets
  // that size run; when it does not, the batch halves and the next size
  // asks for its own shortfall. The largest size that fits once idle state
  // gives way is the one a fresh process runs. The head estimate alone
  // leaves out the batch's workspace, pool and staging, so it never asks.
  std::uint32_t asked_at = 0;  // the size that last asked
  const auto relieve = [&](std::uint64_t bytes) {
    if (asked_at == unit.rows || bytes == 0 || !room_reclaim_) return false;
    asked_at = unit.rows;
    return room_reclaim_(bytes) >= bytes;
  };
  // Without an ask (no request's reclaim set), the head estimate still
  // chooses the first candidate, sparing attempts that cannot fit.
  if (!room_reclaim_) {
    std::uint64_t estimate = 0;
    if (__builtin_mul_overflow(std::uint64_t{unit.rows}, row_cost, &estimate)) {
      unit.result = Error("scoring head resource extent overflows");
      return unit.result;
    }
    const auto free = node_ref_.FreeBytes();
    if (!free) {
      unit.result = Error(free.error());
      return unit.result;
    }
    if (estimate > *free) {
      const auto candidate = std::max<std::uint64_t>(1, *free / row_cost);
      unit.rows = static_cast<std::uint32_t>(std::min(std::uint64_t{unit.rows}, candidate));
    }
  }
  for (;;) {
    unit.all = original.first(std::size_t{unit.past} + unit.rows);
    unit.next = {};
    unit.result = {};
    unit.scored = {};
    unit.short_bytes = 0;
    const auto result = RunPrefill(prepared);
    if (!unit.capacity_refused || unit.rows == 1) return result;
    // A clean capacity refusal happened before every numeric batch child.
    // When the engine measured the refused batch's shortfall, it is asked
    // of idle state once at this size and the same rows run again;
    // otherwise (or when it cannot be covered) the complete schedule is
    // retried smaller, preserving the exact token/history prefix.
    if (relieve(granule(unit.short_bytes))) continue;
    unit.rows = std::max(1U, unit.rows / 2);
  }
}

Status Llm::RunPrefillChunkFor(Branch& branch, std::span<const std::int32_t> all,
                               std::uint32_t past, bool want_head, std::vector<float>& logits,
                               PrefillHint next) {
  if (past >= all.size()) return Error(std::format("{} needs a nonempty prompt chunk", name_));
  PreparedPrefill unit{.session = nullptr,
                       .branch = &branch,
                       .all = all,
                       .past = past,
                       .rows = static_cast<std::uint32_t>(all.size() - past),
                       .want_head = want_head,
                       .next = next,
                       .logits = &logits,
                       .result = {}};
  if (auto ran = RunPrefill(std::span(&unit, 1)); !ran && unit.result) return ran;
  return unit.result;
}

Status Llm::PreparePrefillStateFor(Branch& branch, std::uint32_t past, std::uint32_t rows) {
  if (auto built = Built(); !built) return built;
  const std::uint32_t slot = Slot(branch);
  if (past != runner_->slots().positions(slot) || rows == 0 || past > context_ ||
      rows > context_ - past) {
    return Error(std::format("{}'s prefill funding needs an owned bounded continuation", name_));
  }
  return runner_->slots().ReserveStateThrough(slot, past + rows);
}

namespace {

std::uint32_t MaxAllowedPrefillChunk(std::uint32_t context, std::uint32_t max_rows,
                                     const en::ModelRunner* runner,
                                     std::uint32_t max_segment_rows) {
  std::uint32_t max_allowed = context > 0 ? context : max_rows;
  if (runner != nullptr) {
    max_allowed = std::min(max_allowed, runner->slots().layout(0).max_rows);
  }
  if (max_segment_rows != 0) {
    max_allowed = std::min(max_allowed, max_segment_rows);
  }
  return max_allowed;
}

std::uint64_t LongPromptDoubleThreshold(std::uint32_t active_chunk) {
  return std::max<std::uint64_t>(std::uint64_t{active_chunk} + (active_chunk / 4U), 5120U);
}

constexpr std::uint64_t kImmediateDoubleHeadroomBytes = std::uint64_t{8} << 30U;

}  // namespace

std::uint32_t Llm::MaybeAdmitDoubledPrefillChunk(std::size_t remaining_tokens, bool scoring) {
  if (scoring || settings_.prefill_chunk.source == SettingSource::kOverride || max_rows_ == 0) {
    return max_rows_;
  }
  const std::uint32_t max_allowed =
      MaxAllowedPrefillChunk(context_, max_rows_, runner_.get(), caps_.max_segment_rows);
  if (max_allowed / 2U < max_rows_) {
    return max_rows_;
  }
  const std::uint32_t doubled = max_rows_ * 2U;
  if (doubled > tuning_tracker_.record().prefill_chunk_probed_max &&
      remaining_tokens >= LongPromptDoubleThreshold(max_rows_)) {
    const auto free_bytes = node_ref_.FreeBytes();
    if (free_bytes.has_value() && *free_bytes >= kImmediateDoubleHeadroomBytes) {
      max_rows_ = doubled;
      prefill_.chunk_rows = PrefillRows(max_rows_, max_rows_);
      settings_.prefill_chunk = {max_rows_, SettingSource::kCalibrated,
                                 "live-observed adaptive prefill_chunk"};
    }
  }
  return max_rows_;
}

Status Llm::RunChunkFor(Branch& branch, std::span<const std::int32_t> all, std::uint32_t past,
                        std::vector<float>& logits) {
  if (auto built = Built(); !built) return built;
  if (past >= all.size()) return Error(std::format("{} needs a nonempty chunk", name_));
  // One row after the state: a decode row (a generation's, a scorer's).
  if (all.size() == std::size_t{past} + 1) {
    PreparedGeneration unit{.session = nullptr,
                            .branch = &branch,
                            .step = {.all = all,
                                     .position = past,
                                     .left = 1,
                                     .speculative = false,
                                     .need_logits = true},
                            .row = {},
                            .kept = {},
                            .logits = {},
                            .drafted = 0,
                            .result = {},
                            .failed_prefix_valid = false,
                            .anchor_processed = false,
                            .chosen = std::nullopt};
    RunPlain(std::span(&unit, 1));
    if (!unit.result) return unit.result;
    logits = std::move(unit.row);
    return {};
  }
  // Admit a doubled prefill chunk immediately on the first long prompt that
  // eliminates a second chunk when slot layout permits and >= 8 GiB VRAM is free.
  const std::uint32_t previous_rows = max_rows_;
  const std::uint32_t chunk_limit = MaybeAdmitDoubledPrefillChunk(all.size() - past);
  const bool admitted_doubled = chunk_limit > previous_rows;
  const auto chunk_start = Clock::now();
  // A longer chunk: prompt steps of the model's chunk, the last headed.
  for (std::uint32_t at = past; at < all.size();) {
    const auto rows =
        static_cast<std::uint32_t>(std::min<std::size_t>(chunk_limit, all.size() - at));
    const bool last = std::size_t{at} + rows == all.size();
    PreparedPrefill unit{.session = nullptr,
                         .branch = &branch,
                         .all = all.first(std::size_t{at} + rows),
                         .past = at,
                         .rows = rows,
                         .want_head = last,
                         .next = {},
                         .logits = &logits,
                         .result = {}};
    if (auto ran = RunPrefill(std::span(&unit, 1)); !ran && unit.result) return ran;
    if (!unit.result) return unit.result;
    at += rows;
  }
  if (admitted_doubled) {
    const double elapsed_seconds = serving_support::Seconds(Clock::now() - chunk_start);
    const auto tokens_run = static_cast<std::uint32_t>(all.size() - past);
    const std::uint32_t max_allowed =
        MaxAllowedPrefillChunk(context_, max_rows_, runner_.get(), caps_.max_segment_rows);
    if (const auto next_chunk = tuning_tracker_.ObservePrefillChunk(
            chunk_limit, tokens_run, elapsed_seconds, max_allowed, /*free_vram_ok=*/false)) {
      if (*next_chunk > 0 && *next_chunk <= max_allowed) {
        max_rows_ = *next_chunk;
        prefill_.chunk_rows = PrefillRows(max_rows_, max_rows_);
        settings_.prefill_chunk = {max_rows_, SettingSource::kCalibrated,
                                   "live-observed adaptive prefill_chunk"};
      }
    }
  }
  return {};
}

// ------------------------------------------------------------- the state

Status Llm::SettleFor(Branch& branch) {
  if (auto built = Built(); !built) return built;
  const std::uint32_t slot = Slot(branch);
  en::SlotLifecycle& slots = runner_->slots();
  if (!slots.spilled(slot) && slots.owed(slot)) {
    if (auto settled =
            runner_->ApplyState(en::ModelRunner::StateAction::kSettle, std::span(&slot, 1));
        !settled)
      return settled;
  }
  return slots.usable(slot) ? Status{}
                            : Error(std::format("{}'s conversation state is unusable", name_));
}

// A new conversation's draft schedule: its own acceptance profile, never the
// slot's last conversation's (every drafter's, DSpark's included).
void Llm::PersistAdaptivePriorForSlot(std::uint32_t slot) {
  if (!speculative_ || adaptive_drafter_kind_.empty() || state_dir_.empty()) return;
  const en::AdaptiveDraftController* ctrl = nullptr;
  if (history_only_) {
    ctrl = &speculative_->ema_history(slot);
  } else if (!drafter_specs_.empty() && drafter_specs_.front().adaptive_ema) {
    ctrl = &speculative_->ema_draft(slot, 0);
  }
  if (ctrl == nullptr) return;
  en::AdaptiveDraftPrior prior = adaptive_draft_prior_.value_or(en::AdaptiveDraftPrior{});
  if (!ctrl->FoldIntoPrior(prior)) return;
  adaptive_draft_prior_ = prior;
  (void)SaveAdaptiveDraftPrior(
      state_dir_,
      {.model_id = entry_.artifact.value_or(name_), .drafter_kind = adaptive_drafter_kind_}, prior);
}

RuntimeTuningKey Llm::TuningKey() const {
  return {.model_id = entry_.artifact.value_or(name_),
          .device_fingerprint = tuning_device_fingerprint_};
}

void Llm::PersistRuntimeTuning() {
  if (state_dir_.empty()) return;
  if (speculative_) {
    auto verify_costs = speculative_->verify_width().ExportCosts();
    if (!verify_costs.empty()) {
      tuning_tracker_.SetVerifyWidthCosts(std::move(verify_costs));
    }
    auto bucket_costs = speculative_->verify_buckets().ExportCosts();
    if (!bucket_costs.empty()) {
      tuning_tracker_.SetVerifyBucketCosts(std::move(bucket_costs));
    }
  }
  if (!tuning_tracker_.dirty()) return;
  if (SaveRuntimeTuning(state_dir_, TuningKey(), tuning_tracker_.record()).has_value()) {
    tuning_tracker_.ClearDirty();
  }
}

void Llm::ObservePrefillTelemetry(std::uint32_t tokens, double elapsed_seconds, bool full_prompt) {
  if (tokens == 0 || elapsed_seconds <= 0.0 || samples_held_) return;
  if (tuning_tracker_.ObservePrefill(tokens, elapsed_seconds) &&
      settings_.recompute_ms_per_token.source != SettingSource::kOverride) {
    settings_.recompute_ms_per_token = {tuning_tracker_.record().recompute_ms_per_token,
                                        SettingSource::kCalibrated, "live-observed EMA"};
  }
  if (full_prompt && tokens >= RuntimeTuningTracker::kLongPrefillTokens &&
      settings_.prefill_chunk.source != SettingSource::kOverride) {
    const std::uint32_t max_allowed =
        MaxAllowedPrefillChunk(context_, max_rows_, runner_.get(), caps_.max_segment_rows);
    constexpr std::uint64_t kSafeHeadroomBytes = std::uint64_t{2} << 30U;
    const auto free_bytes = node_ref_.FreeBytes();
    const bool has_two_gib = free_bytes.has_value() && *free_bytes >= kSafeHeadroomBytes;
    const bool has_generous_vram =
        free_bytes.has_value() && *free_bytes >= kImmediateDoubleHeadroomBytes;
    // Keep 2-sample calibration under tight (2-8 GiB) headroom, while allowing
    // 1-sample immediate step-up only when >= 8 GiB free VRAM is available.
    const bool allow_probe =
        has_two_gib && (has_generous_vram || tuning_tracker_.record().prefill_chunk_samples >= 1 ||
                        tokens < LongPromptDoubleThreshold(max_rows_));
    if (const auto next_chunk = tuning_tracker_.ObservePrefillChunk(
            max_rows_, tokens, elapsed_seconds, max_allowed, allow_probe)) {
      if (*next_chunk > 0 && *next_chunk <= max_allowed) {
        max_rows_ = *next_chunk;
        prefill_.chunk_rows = PrefillRows(max_rows_, max_rows_);
        settings_.prefill_chunk = {max_rows_, SettingSource::kCalibrated,
                                   "live-observed adaptive prefill_chunk"};
      }
    }
  }
}

void Llm::ResetDecodingFor(Branch& branch) {
  // The history index is the conversation's too (Clear's ReleaseHistory
  // has dropped it already; dropping it here keeps the boundary exact).
  DropHistoryIndex(branch);
  const std::uint32_t slot = Slot(branch);
  PersistAdaptivePriorForSlot(slot);
  if (speculative_) speculative_->ResetAdaptive(slot, adaptive_draft_prior_);
  const auto& now = BranchDecoding(branch);
  BranchDecoding(branch) = branch_depth_
                               ? execution::DraftSchedule(branch_depth_, depth_cost_ratio_)
                               : execution::DraftSchedule(now.maximum(), now.relative_cost());
}

Status Llm::ClearStateFor(Branch& branch) {
  if (auto built = Built(); !built) return built;
  // The draft schedule is the conversation's, not the state's: Clear resets
  // it at the conversation boundary (Conversation::kNew), never here.
  SourceChanged(branch, SourceChange::kLost);
  return runner_->slots().Clear(Slot(branch));
}

bool Llm::StateUsableFor(const Branch& branch) const {
  // Prefix reuse includes healthy kept state that still needs hydration.
  // Execution guards continue to reject its pending progress replacement.
  return runner_ &&
         (runner_->slots().usable(Slot(branch)) || runner_->slots().restorable(Slot(branch)));
}

bool Llm::StateRefusedFor(const Branch& branch) const {
  return branch.capacity_refused() || (runner_ && runner_->slots().state_refused(Slot(branch)));
}

Status Llm::ReleaseIdleStateFor(Branch& branch, bool may_write_orphaned) {
  // A drop (the reclaim order's, the sweep's, a failed spill's): its
  // entries end with it, own ones too (R5b2b), so their blocks free with
  // the state the drop is credited for instead of moving to a retired
  // region under a claim no candidate of this reclaim would take.
  SourceChanged(branch, SourceChange::kEnded);
  if (auto built = Built(); !built) return built;
  // Releasing state leaves the draft schedule alone, as a spill does. The
  // released conversation's history goes too (ReleaseIdleState), so no
  // later prompt continues it: the next one is a new conversation, whose
  // Clear (Conversation::kNew) restarts the schedule.
  return runner_->slots().ClearIdle(Slot(branch), may_write_orphaned);
}

Status Llm::SpillFor(Branch& branch) {
  if (auto built = Built(); !built) return built;
  return runner_->slots().Spill(Slot(branch));
}

Status Llm::RestoreFor(Branch& branch) {
  if (auto built = Built(); !built) return built;
  DropHistoryIndex(branch);
  return runner_->slots().Restore(Slot(branch));
}

bool Llm::SpilledFor(const Branch& branch) const {
  return branch.store_entry_evicted_ || (runner_ && runner_->slots().spilled(Slot(branch)));
}

std::uint64_t Llm::SpilledBytesFor(const Branch& branch) const {
  if (branch.store_entry_evicted_) return 0;  // counted in entry_store_->used_bytes()
  return runner_ ? runner_->slots().spilled_bytes(Slot(branch)) : 0;
}

std::uint64_t Llm::RetainedSpillBytesFor(const Branch& branch) const {
  if (branch.store_entry_ != 0) return 0;  // counted in entry_store_->used_bytes()
  return runner_ ? runner_->slots().retained_spill_bytes(Slot(branch)) : 0;
}

Status Llm::ReleaseRetainedSpillFor(Branch& branch) {
  if (auto built = Built(); !built) return built;
  return runner_->slots().ReleaseSpillFiles(Slot(branch));
}

bool Llm::LeasedFor(const Branch& branch) const {
  return runner_ && runner_->slots().held(Slot(branch));
}

std::uint64_t Llm::RefusedBytesFor(const Branch& branch) const {
  if (!runner_) return 0;
  const en::SlotLifecycle& slots = runner_->slots();
  const std::uint32_t slot = Slot(branch);
  // A refused restore asks for what the slot's files hold.
  return slots.spilled(slot) ? slots.spilled_bytes(slot) : slots.refused_bytes(slot);
}

std::uint64_t Llm::SpillWriteBytesFor(const Branch& branch) const {
  if (branch.store_entry_evicted_ || (branch.store_entry_ != 0 && branch.store_entry_clean_)) {
    return 0;
  }
  return runner_ ? runner_->slots().spill_write_bytes(Slot(branch)) : 0;
}

Status Llm::PrepareDecodeStateFor(Branch& branch, std::uint32_t pos, std::uint32_t left,
                                  std::uint32_t certain_rows, bool speculative) {
  if (auto built = Built(); !built) return built;
  const std::uint32_t slot = Slot(branch);
  if (pos != runner_->slots().positions(slot) || pos >= context_) {
    return Error(std::format("{}'s decode position differs from its completed state", name_));
  }
  // A verify's rows (the anchor and every proposal) at most, within the
  // context: the decoding orchestrator never takes more.
  const std::uint32_t rows = [&]() -> std::uint32_t {
    if (certain_rows != 0) return certain_rows + 1;
    if (speculative)
      return std::max<std::uint32_t>(std::min({left, verify_rows_, context_ - pos}), 1);
    return 1;
  }();
  return runner_->slots().ReserveStateThrough(slot, pos + rows);
}

std::uint64_t Llm::UsedStateBytesFor(const Branch& branch) const {
  return runner_ ? runner_->slots().used_bytes(Slot(branch)) : 0;
}

std::vector<en::LiveState::Range> Llm::UsedStateRangesFor(const Branch& branch) const {
  std::vector<en::LiveState::Range> out;
  if (!runner_) return out;
  const en::SlotLifecycle& slots = runner_->slots();
  for (std::size_t s = 0; s < slots.stages(); ++s) {
    for (const en::LiveState::Range& r : slots.live(Slot(branch), s).used_ranges()) {
      out.push_back({.region = s, .offset = r.offset, .bytes = r.bytes});
    }
  }
  return out;
}

Status Llm::SaveUsedStateFor(Branch& branch, void* host,
                             std::span<const en::LiveState::Range> ranges,
                             en::LiveState::CopyRetirement* retirement) {
  if (auto built = Built(); !built) return built;
  return runner_->slots().CopyState(Slot(branch), host, ranges, /*to_host=*/true, retirement);
}

std::expected<std::vector<en::LiveState::Range>, std::string> Llm::CheckpointRangesFor(
    const Branch& branch, std::uint32_t positions) const {
  if (auto built = Built(); !built) return std::unexpected(built.error());
  const std::uint32_t slot = Slot(branch);
  if (positions != runner_->slots().positions(slot)) {
    return Error(std::format("{}'s checkpoint boundary differs from its completed state", name_));
  }
  return runner_->slots().CheckpointRanges(slot, positions);
}

std::expected<std::vector<en::LiveState::Range>, std::string> Llm::MutableCheckpointRangesFor(
    const Branch& branch, std::uint32_t positions) const {
  if (auto built = Built(); !built) return std::unexpected(built.error());
  const std::uint32_t slot = Slot(branch);
  if (positions != runner_->slots().positions(slot)) {
    return Error(std::format("{}'s checkpoint boundary differs from its completed state", name_));
  }
  return runner_->slots().MutableCheckpointRanges(slot, positions);
}

std::expected<std::vector<en::LiveState::Range>, std::string> Llm::FullCheckpointRangesFor(
    const Branch& branch, std::uint32_t positions) const {
  if (auto built = Built(); !built) return std::unexpected(built.error());
  const std::uint32_t slot = Slot(branch);
  if (positions != runner_->slots().positions(slot)) {
    return Error(std::format("{}'s checkpoint boundary differs from its completed state", name_));
  }
  return UsedStateRangesFor(branch);
}

Status Llm::CopyCheckpointStateFor(Branch& branch, void* host,
                                   std::span<const en::LiveState::Range> ranges, bool to_host,
                                   en::LiveState::CopyRetirement* retirement,
                                   const std::function<void()>& meanwhile) {
  if (auto built = Built(); !built) return built;
  return runner_->slots().CopyState(Slot(branch), host, ranges, to_host, retirement, meanwhile);
}

Status Llm::CheckCheckpointMetadataFor(const Branch& /*branch*/, std::uint32_t position,
                                       std::uint32_t cursor,
                                       std::span<const en::LiveState::Range> footprint) const {
  if (auto built = Built(); !built) return built;
  if (position != cursor) {
    return Error(std::format("{}'s checkpoint cursor differs from its positions", name_));
  }
  return runner_->slots().ValidateFootprint(position, footprint);
}

Status Llm::PreparePositionRestoreFor(Branch& branch, std::uint32_t position, std::uint32_t cursor,
                                      std::span<const en::LiveState::Range> footprint,
                                      std::string_view layout, bool full_footprint,
                                      bool mutable_ranges,
                                      std::span<const en::LiveState::Range> needed) {
  SourceChanged(branch, SourceChange::kLost);
  if (auto checked = CheckCheckpointMetadataFor(branch, position, cursor, footprint); !checked) {
    return checked;
  }
  return runner_->slots().PrepareRestore(Slot(branch), position, footprint, layout, full_footprint,
                                         mutable_ranges, needed);
}

Status Llm::CompletePositionRestoreFor(Branch& branch, std::uint32_t position) {
  if (auto built = Built(); !built) return built;
  if (auto completed = runner_->slots().CompleteRestore(Slot(branch), position); !completed) {
    return completed;
  }
  ResetDrafters(Slot(branch));
  DropHistoryIndex(branch);
  return {};
}

Status Llm::RestoreSnapshotFor(Branch& branch, void* host,
                               std::span<const en::LiveState::Range> ranges, std::uint32_t cursor,
                               std::string_view layout, en::LiveState::CopyRetirement* retirement) {
  if (retirement != nullptr) *retirement = en::LiveState::CopyRetirement::kProven;
  // The authenticated capture names its original layout.
  if (auto prepared = PreparePositionRestoreFor(branch, cursor, cursor, ranges, layout,
                                                /*full_footprint=*/true);
      !prepared) {
    return prepared;
  }
  if (auto copied = CopyCheckpointStateFor(branch, host, ranges, /*to_host=*/false, retirement);
      !copied) {
    return copied;
  }
  return CompletePositionRestoreFor(branch, cursor);
}

Status Llm::AdoptPositionFor(Branch& branch, std::span<const std::int32_t> tokens,
                             std::uint32_t cursor, std::span<const en::LiveState::Range> ranges,
                             std::string_view layout) {
  if (auto built = Built(); !built) return built;
  if (cursor == 0 || cursor != tokens.size()) {
    return Error(std::format("{}'s kept positions differ from its token history", name_));
  }
  SourceChanged(branch, SourceChange::kLost);
  if (auto adopted = runner_->slots().Adopt(Slot(branch), cursor, ranges, layout); !adopted) {
    return adopted;
  }
  ResetDrafters(Slot(branch));
  return {};
}

std::uint32_t Llm::CursorFor(const Branch& branch) const {
  return runner_ ? runner_->slots().positions(Slot(branch)) : 0;
}

}  // namespace llmp::runtime
