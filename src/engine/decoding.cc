// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "engine/decoding.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <format>
#include <utility>

#include "engine/prompt_wave.h"
#include "engine/step_transaction.h"
#include "engine/support.h"
#include "execution/sampling.h"
#include "execution/step_shape.h"
#include "model/state_contract.h"

namespace llmp::engine {

namespace {

namespace pl = llmp::planner;
using support::Error;
using Kind = DecodingMode::Kind;

StepRefusal Refusal(std::string what, std::optional<std::uint32_t> slot = std::nullopt) {
  return {.what = std::move(what), .clean = true, .slot = slot};
}

// The step's outputs and where its owner sat in it.
void Place(DecodeOutcome& out, WaveOutcome& ran) {
  out.outputs = std::move(ran.outputs);
  out.joined = std::move(ran.joined);
  out.segment = ran.segment;
  out.first_row = ran.first_row;
  out.first_output = ran.first_output;
  out.path = ran.path;
}

}  // namespace

std::expected<std::uint32_t, std::string> DrafterHeadRows(const DrafterSpec& drafter,
                                                          std::uint32_t target_vocabulary) {
  if (target_vocabulary == 0 || target_vocabulary > std::uint32_t{INT32_MAX})
    return Error("a drafter head has no supported target vocabulary");
  const auto rows = drafter.head_rows ? drafter.head_rows : target_vocabulary;
  if (rows > target_vocabulary ||
      (drafter.head_ids && !drafter.head_ids->empty() && drafter.head_ids->size() != rows))
    return Error("a drafter head width differs from its source vocabulary map");
  return rows;
}

std::expected<std::int32_t, std::string> DrafterHeadToken(const DrafterSpec& drafter,
                                                          std::uint32_t row,
                                                          std::uint32_t target_vocabulary) {
  auto rows = DrafterHeadRows(drafter, target_vocabulary);
  if (!rows) return Error(rows.error());
  if (row >= *rows) return Error("a draft head row is out of range");
  if (!drafter.head_ids || drafter.head_ids->empty()) return static_cast<std::int32_t>(row);
  const auto token = drafter.head_ids->at(row);
  if (token < 0 || std::cmp_greater_equal(token, target_vocabulary))
    return Error("a selected draft head token is outside the target vocabulary");
  return token;
}

std::uint32_t DecodingMode::verify_rows() const {
  std::uint32_t rows = 0;
  for (const DrafterSpec& d : drafters) {
    rows = combine == Drafters::kCascade ? rows + d.max_depth : std::max(rows, d.max_depth);
  }
  return std::max(rows, history_depth) + 1;
}

// --------------------------------------------------------------- the choice

DrafterChoice::DrafterChoice(std::vector<double> costs) {
  stats_.resize(costs.size());
  for (std::size_t i = 0; i < costs.size(); ++i) {
    stats_[i].cost = std::isfinite(costs[i]) && costs[i] > 0 ? costs[i] : 1.0;
  }
}

std::size_t DrafterChoice::Choose() const {
  for (std::size_t i = 0; i < stats_.size(); ++i) {
    if (stats_[i].seen < kExplore) return i;
  }
  return preferred_;
}

void DrafterChoice::Observe(std::size_t drafter, std::uint32_t committed) {
  if (drafter >= stats_.size() || committed == 0) return;
  Stats& s = stats_[drafter];
  ++s.seen;
  s.kept = s.seen == 1 ? committed : s.kept + ((committed - s.kept) / 8);
  if (std::ranges::any_of(stats_, [](const Stats& t) { return t.seen < kExplore; })) {
    preferred_ = 0;
    return;
  }
  const auto worth = [&](std::size_t i) { return stats_[i].kept / stats_[i].cost; };
  std::size_t best = preferred_;
  for (std::size_t i = 0; i < stats_.size(); ++i) {
    if (worth(i) > worth(best)) best = i;
  }
  // Only past a 3% margin, as the adaptive depth's.
  if (best != preferred_ && worth(best) > 1.03 * worth(preferred_)) preferred_ = best;
}

namespace {

std::size_t SnapHistoryDrafts(std::size_t n) noexcept {
  return n == 0U ? 0U : (std::bit_floor(n + 1U) - 1U);
}

std::uint32_t EffectiveHistoryPreemptMin(const DecodingMode& mode) {
  if (mode.history_preempt_min != 0U) return mode.history_preempt_min;
  const bool cascade = mode.combine == DecodingMode::Drafters::kCascade;
  std::uint32_t drafter_max_rows = 0;
  bool has_block = false;
  for (const DrafterSpec& d : mode.drafters) {
    if (d.shape == DrafterSpec::Shape::kBlock) has_block = true;
    drafter_max_rows =
        cascade ? drafter_max_rows + d.max_depth : std::max(drafter_max_rows, d.max_depth);
  }
  if (has_block || drafter_max_rows >= 5U) {
    return mode.history_depth != 0U ? std::min(drafter_max_rows, mode.history_depth)
                                    : drafter_max_rows;
  }
  std::uint32_t min_len = std::max<std::uint32_t>(drafter_max_rows + 1U, 4U);
  if (mode.history_depth >= drafter_max_rows && mode.history_depth >= 4U) {
    min_len = std::min(min_len, mode.history_depth);
  }
  return min_len;
}

// The plain fast path, split pricing and actual draft must agree on both
// the verify shape (all owners) and the draft shape (neural owners).
std::uint32_t BlockWaveDepthCap(const DecodingMode& mode,
                                const execution::VerifyWidthSelector& selector, std::uint32_t depth,
                                std::uint32_t wave_c, std::size_t drafting, std::size_t band) {
  if (wave_c < 2U) return depth;
  if (wave_c >= 4U && mode.drafters[0].max_depth > 4U) {
    // Setup always fits the drafter's own verify rows.
    depth = std::min(depth, selector.compact_wave_cap(wave_c));
    if (mode.is_moe) depth = std::min(depth, std::max(2U, 32U / wave_c) - 1U);
  }
  if (mode.is_moe)
    depth = std::min(
        {depth, execution::VerifyWidthSelector::MoeBlockCap(wave_c, band),
         execution::VerifyWidthSelector::MoeBlockCap(static_cast<std::uint32_t>(drafting), band)});
  return depth;
}

double ExpectedTokensExtended(const execution::AcceptanceProfile& profile,
                              execution::ProposalSource source, std::size_t width) noexcept {
  constexpr std::size_t kMax = execution::AcceptanceProfile::kMaxDepth;
  if (width <= kMax) return profile.ExpectedTokens(source, width);
  double expected = 1.0;
  double product = 1.0;
  for (std::size_t d = 1; d <= width; ++d) {
    product *= profile.Conditional(source, std::min(d, kMax));
    expected += product;
  }
  return expected;
}

}  // namespace

// ------------------------------------------------------------- orchestrator

DecodingOrchestrator::DecodingOrchestrator(ModelRunner& runner, const WaveComposer& composer,
                                           DecodingMode mode, DecodingPolicy policy)
    : runner_(&runner),
      composer_(&composer),
      mode_(std::move(mode)),
      policy_(std::move(policy)),
      verify_width_((mode_.drafters.size() == 1 && mode_.drafters[0].adaptive_verify)
                        ? mode_.drafters[0].max_depth
                        : 1U,
                    mode_.drafters.size() == 1 &&
                        mode_.drafters[0].shape == DrafterSpec::Shape::kAutoregressive,
                    mode_.is_moe,
                    mode_.drafters.size() == 1U &&
                        mode_.drafters[0].shape == DrafterSpec::Shape::kBlock &&
                        mode_.half_precision_target && mode_.drafters[0].anchor_row &&
                        runner.slots().slots() <= 64U / (1U + mode_.drafters[0].max_depth)) {
  const std::uint32_t slots = runner.slots().slots();
  cursor_.assign(std::size_t{slots} * mode_.drafters.size(), 0);
  std::vector<double> costs;
  costs.reserve(mode_.drafters.size());
  for (const DrafterSpec& d : mode_.drafters) costs.push_back(d.unit_cost);
  const bool drafterless_history = mode_.drafters.empty() && mode_.history_depth != 0U;
  const bool hybrid_history = !mode_.drafters.empty() && mode_.history_depth != 0U;
  const std::uint32_t hybrid_preempt =
      hybrid_history ? std::min(mode_.history_depth, EffectiveHistoryPreemptMin(mode_)) : 0U;
  const std::uint32_t hybrid_probe_depth =
      hybrid_history
          ? std::min(mode_.history_depth,
                     std::max<std::uint32_t>(3U, std::bit_ceil(hybrid_preempt + 1U) - 1U))
          : 3U;
  for (std::uint32_t slot = 0; slot < slots; ++slot) {
    for (const DrafterSpec& d : mode_.drafters) {
      adaptive_.emplace_back((d.adaptive || d.adaptive_verify) ? d.max_depth : 1, d.depth_cost);
      ema_draft_.emplace_back(AdaptiveDraftConfig{
          .max_depth = d.adaptive_ema ? d.max_depth : 0U,
          .min_depth = 0U,
          .initial_depth = d.adaptive_ema ? std::min(d.max_depth, 3U) : 0U,
      });
    }
    ema_history_.emplace_back(AdaptiveDraftConfig{
        .max_depth = mode_.adaptive_history ? mode_.history_depth : 0U,
        .min_depth = (mode_.adaptive_history && drafterless_history)
                         ? std::min<std::uint32_t>(mode_.history_depth, 3U)
                         : 0U,
        // Keep drafterless initial_depth capped at 7 (not 15): starting at 15
        // records bucket 4 on step 1 and lets step 2's Beta-shrunk posterior
        // drop to bucket 3 (7 drafts) against the downward cost prior, causing
        // bimodal -6% to -11% regressions on gemma4-e2b repeat-256/512.
        .initial_depth =
            mode_.adaptive_history
                ? (hybrid_history ? mode_.history_depth : std::min(mode_.history_depth, 7U))
                : 0U,
        .probe_depth = hybrid_history ? hybrid_probe_depth : 3U,
    });
    history_profile_.emplace_back();
    choice_.emplace_back(costs);
  }
}

std::expected<DecodingOrchestrator, std::string> DecodingOrchestrator::Make(
    ModelRunner& runner, const WaveComposer& composer, DecodingMode mode, DecodingPolicy policy) {
  const auto use = [&]() {
    if (mode.kind == Kind::kSpeculative) return NumericalUse::kSpeculative;
    if (mode.kind == Kind::kScored) return NumericalUse::kScore;
    if (mode.kind == Kind::kBlockDiffusion) return NumericalUse::kBlock;
    return NumericalUse::kDecode;
  }();
  if (auto declared = runner.CheckExecutionUse(use); !declared) return Error(declared.error());
  const SlotLifecycle& slots = runner.slots();
  if (mode.kind == Kind::kBlockDiffusion) {
    return Error("block diffusion is a declared decoding mode, not built yet");
  }
  if (composer.stages() != slots.stages())
    return Error("the composer's stages are not the runner's");
  for (std::size_t s = 0; s < slots.stages(); ++s) {
    if (composer.read_align(s) != slots.read_align(s) ||
        composer.read_buckets(s) != slots.read_buckets() ||
        composer.context(s) != slots.context(s)) {
      return Error(std::format("the composer's stage {} reads otherwise than its state", s));
    }
  }
  if (mode.kind != Kind::kSpeculative) {
    if (!mode.drafters.empty()) return Error("only speculation drafts");
    return DecodingOrchestrator(runner, composer, std::move(mode), std::move(policy));
  }
  if (mode.drafters.empty() && mode.history_depth == 0)
    return Error("speculation needs a drafter or a history depth");
  if (mode.history_depth != 0 && !policy.history_propose && !policy.history_propose_match)
    return Error("a history depth needs a history proposer");
  if (!policy.judge || (!mode.drafters.empty() && !policy.propose))
    return Error("speculation needs proposals and a judge");
  const std::uint32_t verify = mode.verify_rows();
  std::vector<bool> seen(slots.stages(), false);
  for (const DrafterSpec& d : mode.drafters) {
    if (d.stage == 0 || d.stage >= slots.stages() || seen[d.stage]) {
      return Error(std::format("a drafter's stage {} is not a drafter stage of its own", d.stage));
    }
    if (d.draft_before_limit && mode.drafters.size() != 1)
      return Error("complete passes before verify truncation need one drafter");
    seen[d.stage] = true;
    const model::StateLayoutDerived& layout = slots.layout(d.stage);
    const std::uint32_t max_allowed_depth =
        (d.adaptive && !d.adaptive_ema)
            ? 7U
            : (d.adaptive_verify
                   ? (d.shape == DrafterSpec::Shape::kBlock
                          ? execution::VerifyWidthSelector::kMaxDepth
                          : static_cast<std::uint32_t>(execution::AcceptanceProfile::kMaxDepth))
                   : (1U << 31U));
    if (d.max_depth == 0 || d.max_depth > max_allowed_depth) {
      return Error(std::format("stage {} drafts 1 to {} rows", d.stage, max_allowed_depth));
    }
    if (d.shared_wave_depth > d.max_depth ||
        (d.shared_wave_depth != 0 && d.shape != DrafterSpec::Shape::kAutoregressive)) {
      return Error("a shared-wave draft depth must bound an autoregressive drafter");
    }
    // Its rows end within its chunk bound past the committed positions
    // (ModelRunner::Admit): a cascade's last drafter's at the verify's.
    if (verify > layout.max_rows) {
      return Error(std::format("a verify of {} rows passes stage {}'s chunk bound of {}", verify,
                               d.stage, layout.max_rows));
    }
    if (!layout.borrowed.empty() && !d.borrows_target) {
      return Error(std::format("stage {} reads the target's state without borrowing it", d.stage));
    }
    if (d.anchored && (d.shape != DrafterSpec::Shape::kAutoregressive || d.catch_up)) {
      return Error(
          std::format("stage {}'s anchored drafter is autoregressive, without catch-up", d.stage));
    }
    if (d.features && model::FeatureTap(layout) == nullptr) {
      return Error(std::format("stage {} reads features but has no feature tap", d.stage));
    }
  }
  if (verify > runner.max_verify_rows() || verify > slots.layout(0).max_rows) {
    return Error(std::format("a verify of {} rows passes the runner's {}", verify,
                             std::min(runner.max_verify_rows(), slots.layout(0).max_rows)));
  }
  return DecodingOrchestrator(runner, composer, std::move(mode), std::move(policy));
}

void DecodingOrchestrator::Reset(std::uint32_t slot) {
  const std::uint32_t positions = runner_->slots().positions(slot);
  for (std::size_t d = 0; d < mode_.drafters.size(); ++d) cursor_.at(At(slot, d)) = positions;
}

void DecodingOrchestrator::SetStageCursor(std::uint32_t slot, std::size_t stage,
                                          std::uint32_t position) {
  const std::uint32_t clamped = std::min(position, runner_->slots().positions(slot));
  for (std::size_t d = 0; d < mode_.drafters.size(); ++d) {
    if (mode_.drafters[d].stage == stage) cursor_.at(At(slot, d)) = clamped;
  }
}

std::uint32_t DecodingOrchestrator::CatchUpPrompt(std::span<const PromptCatchUp> work) {
  const SlotLifecycle& slots = runner_->slots();
  std::uint32_t steps = 0;
  for (std::size_t d = 0; d < mode_.drafters.size(); ++d) {
    const DrafterSpec& spec = mode_.drafters[d];
    // Only a drafter whose committed rows are rewritten from the target's
    // features keeps prompt rows of its own; a borrowing one reads the
    // target's state instead.
    if (!spec.catch_up || spec.shape != DrafterSpec::Shape::kAutoregressive || spec.anchored ||
        spec.borrows_target)
      continue;
    const std::uint32_t chunk = slots.layout(spec.stage).max_rows;
    std::vector<PendingWork> pending;
    std::vector<SegmentWork> segments;
    std::vector<std::uint32_t> of;  // the slot of each pending row set
    std::vector<std::uint32_t> ends;
    for (const PromptCatchUp& w : work) {
      if (w.slot >= slots.slots()) continue;
      std::uint32_t& cursor = cursor_.at(At(w.slot, d));
      const std::uint32_t positions = slots.positions(w.slot);
      if (w.first > positions || w.history.size() < positions) continue;
      std::uint32_t past = w.restart ? w.first : std::min(cursor, w.first);
      // A row reads the target's feature before it: only those this chunk's
      // own step tapped (none at position 0). The chunk's first row would
      // need the previous step's carried feature, which is not always
      // available. Leave it and earlier pending rows untouched on every
      // path. Whole-conversation snapshots preserve those cells.
      if (spec.features) {
        const auto oldest = runner_->OldestTapFeature(w.slot, spec.stage);
        if (!oldest) {
          cursor = positions;  // nothing to read: its rows stay stale
          continue;
        }
        past = std::max({past, *oldest + 1, w.first + 1});
      }
      if (past >= positions) {
        cursor = positions;
        continue;
      }
      if (positions - past > chunk) past = positions - chunk;
      const std::uint32_t rows = positions - past;
      pending.push_back({.slot = w.slot,
                         .stage = spec.stage,
                         .phase = pl::Phase::kDraft,
                         .past = past,
                         .rows = rows,
                         .outputs = 0,
                         .want_head = false,
                         .greedy = false,
                         .row_invariant = false,
                         .alone = false});
      segments.push_back(
          {.tokens = w.history.subspan(past, rows),
           .bytes = {},
           .feature = spec.features
                          ? FeatureFrom{.kind = FeatureFrom::Kind::kTap, .position = past - 1}
                          : FeatureFrom{},
           .history = runner_->ReadsHistory(spec.stage) ? w.history.first(positions)
                                                        : std::span<const std::int32_t>{}});
      of.push_back(w.slot);
      ends.push_back(positions);
      // Until it runs, the drafter's state stops where these rows start.
      cursor = past;
    }
    if (pending.empty()) continue;
    const std::size_t chunk_max = (spec.draft_wave_max > 0 && pending.size() > spec.draft_wave_max)
                                      ? static_cast<std::size_t>(spec.draft_wave_max)
                                      : pending.size();
    for (std::size_t start = 0; start < pending.size(); start += chunk_max) {
      const std::size_t count = std::min(chunk_max, pending.size() - start);
      const WaveReport wave =
          RunWave(*runner_, *composer_, std::span(pending).subspan(start, count),
                  std::span(segments).subspan(start, count), /*advance=*/false);
      steps += wave.steps;
      for (std::size_t j = 0; j < count; ++j) {
        if (!wave.outcomes[j].refusal) {
          cursor_.at(At(of[start + j], d)) = ends[start + j];
        }
      }
    }
  }
  return steps;
}

std::uint32_t DecodingOrchestrator::cursor(std::uint32_t slot, std::size_t drafter) const {
  return cursor_.at(At(slot, drafter));
}

std::uint32_t DecodingOrchestrator::Settled(std::uint32_t slot, std::size_t stage) const {
  std::uint32_t settled = runner_->slots().positions(slot);
  for (std::size_t d = 0; d < mode_.drafters.size(); ++d) {
    if (mode_.drafters[d].stage == stage) settled = std::min(settled, cursor_.at(At(slot, d)));
  }
  return settled;
}

const execution::DraftSchedule& DecodingOrchestrator::depth(std::uint32_t slot,
                                                            std::size_t drafter) const {
  return adaptive_.at(At(slot, drafter));
}

void DecodingOrchestrator::SetDepth(std::uint32_t slot, std::size_t drafter,
                                    const execution::DraftSchedule& depth) {
  adaptive_.at(At(slot, drafter)) = depth;
}

const AdaptiveDraftController& DecodingOrchestrator::ema_draft(std::uint32_t slot,
                                                               std::size_t drafter) const {
  return ema_draft_.at(At(slot, drafter));
}

const AdaptiveDraftController& DecodingOrchestrator::ema_history(std::uint32_t slot) const {
  return ema_history_.at(slot);
}

std::uint32_t DecodingOrchestrator::HistoryDraftDepth(std::uint32_t slot) const {
  if (mode_.history_depth == 0) return 0U;
  if (!mode_.adaptive_history) return mode_.history_depth;
  return slot < ema_history_.size() ? ema_history_[slot].Choose() : mode_.history_depth;
}

void DecodingOrchestrator::TickHistoryPaused(std::uint32_t slot) {
  if (mode_.history_depth != 0 && mode_.adaptive_history && slot < ema_history_.size()) {
    ema_history_[slot].TickPaused();
  }
}

void DecodingOrchestrator::ResetAdaptive(std::uint32_t slot,
                                         const std::optional<AdaptiveDraftPrior>& prior,
                                         const std::optional<AdaptiveDraftPrior>& history_prior) {
  for (std::size_t d = 0; d < mode_.drafters.size(); ++d) {
    if (mode_.drafters[d].adaptive_verify) {
      adaptive_.at(At(slot, d)) =
          execution::DraftSchedule(mode_.drafters[d].max_depth, mode_.drafters[d].depth_cost);
    }
    if (prior) {
      ema_draft_.at(At(slot, d)).SeedFromPrior(*prior);
    } else {
      ema_draft_.at(At(slot, d)).Reset();
    }
  }
  verify_width_.ResetProbeState();
  verify_buckets_.ResetProbeState();
  if (slot < history_profile_.size()) {
    history_profile_[slot] = execution::AcceptanceProfile{};
  }
  if (slot < ema_history_.size()) {
    const std::optional<AdaptiveDraftPrior>& hp =
        history_prior ? history_prior : (mode_.drafters.empty() ? prior : std::nullopt);
    if (hp) {
      ema_history_[slot].SeedFromPrior(*hp);
    } else {
      ema_history_[slot].Reset();
    }
  }
}

void DecodingOrchestrator::SeedAdaptivePrior(
    const AdaptiveDraftPrior& prior, const std::optional<AdaptiveDraftPrior>& history_prior) {
  for (auto& ctrl : ema_draft_) ctrl.SeedFromPrior(prior);
  if (history_prior) {
    for (auto& ctrl : ema_history_) ctrl.SeedFromPrior(*history_prior);
  } else if (mode_.drafters.empty()) {
    for (auto& ctrl : ema_history_) ctrl.SeedFromPrior(prior);
  }
}

void DecodingOrchestrator::ObserveVerifyCost(std::uint32_t wave_width,
                                             std::uint32_t max_past_positions,
                                             std::uint32_t verify_width, double duration_ms) {
  verify_width_.ObserveCost(wave_width,
                            execution::VerifyWidthSelector::ContextBand(max_past_positions),
                            verify_width, duration_ms);
}

void DecodingOrchestrator::ObserveVerifyOnlyCost(std::uint32_t wave_width,
                                                 std::uint32_t max_past_positions,
                                                 std::uint32_t history_drafts, double duration_ms) {
  const std::size_t band = execution::VerifyWidthSelector::ContextBand(max_past_positions);
  verify_buckets_.Observe(wave_width, band, history_drafts, duration_ms);
  verify_width_.ObserveVerifyOnlyCost(wave_width, band, history_drafts, duration_ms);
}

void DecodingOrchestrator::TickVerifyBuckets(std::uint32_t wave_width,
                                             std::uint32_t max_past_positions) {
  verify_buckets_.TickStep(wave_width,
                           execution::VerifyWidthSelector::ContextBand(max_past_positions));
}

bool DecodingOrchestrator::HistoryPrefersPlain(std::span<const DecodeWork> work) {
  const bool has_history_proposer = static_cast<bool>(policy_.history_propose_match) ||
                                    static_cast<bool>(policy_.history_propose);
  if (!mode_.drafters.empty() || mode_.history_depth == 0U || !has_history_proposer ||
      work.empty()) {
    return false;
  }
  const std::uint32_t target_context = runner_->slots().context(0);
  const auto wave_c = static_cast<std::uint32_t>(work.size());
  std::uint32_t wave_max_past = 0U;
  for (const DecodeWork& w : work) {
    if (w.slot >= runner_->slots().slots()) return false;
    wave_max_past = std::max(wave_max_past, runner_->slots().positions(w.slot));
  }
  const std::size_t wave_band = execution::VerifyWidthSelector::ContextBand(wave_max_past);
  if (!verify_buckets_.IsObserved(wave_c, wave_band, 0U)) {
    return false;
  }
  const std::uint32_t multi_slot_setup_verify_rows = [&]() -> std::uint32_t {
    if (work.size() < 2U || (!mode_.is_moe && mode_.history_depth <= 7U)) {
      return mode_.verify_rows();
    }
    const std::uint32_t cap = work.size() == 2U ? 8U : 4U;
    return std::min(mode_.verify_rows(), cap);
  }();
  const std::uint32_t multi_slot_history_cap =
      multi_slot_setup_verify_rows > 1U
          ? std::min(mode_.history_depth, multi_slot_setup_verify_rows - 1U)
          : 0U;

  const std::size_t min_match = (work.size() >= 4U) ? 6U : 4U;
  std::vector<HistoryProposal> given(work.size());
  std::vector<std::size_t> avail(work.size(), 0U);
  std::size_t max_avail = 0U;
  for (std::size_t i = 0; i < work.size(); ++i) {
    const DecodeWork& w = work[i];
    const std::uint32_t pos = runner_->slots().positions(w.slot);
    if (pos >= target_context) continue;
    const auto room = std::min<std::uint64_t>({w.left, target_context - pos, mode_.verify_rows()});
    if (room <= 1U) continue;
    std::uint32_t limit = mode_.history_depth;
    if (mode_.adaptive_history) {
      limit = ema_history_.at(w.slot).Choose();
      if (limit == 0U) continue;
    }
    limit = std::min(limit, multi_slot_history_cap);
    const auto want = static_cast<std::uint32_t>(std::min<std::uint64_t>(limit, room - 1U));
    if (want == 0U) continue;
    if (policy_.history_propose_match) {
      given[i] = policy_.history_propose_match(w.slot, w.history, {}, want, min_match, min_match);
    } else if (policy_.history_propose) {
      given[i] = {.tokens = policy_.history_propose(w.slot, w.history, want), .match_len = 0U};
    }
    avail[i] = std::min<std::size_t>(given[i].tokens.size(), want);
    max_avail = std::max(max_avail, avail[i]);
  }
  const std::size_t min_avail = (work.size() >= 2U && multi_slot_setup_verify_rows >= 4U) ? 3U : 1U;
  if (max_avail < min_avail) return true;

  const auto expected_history_tokens = [&](std::uint32_t slot, std::size_t take,
                                           std::size_t match_len,
                                           execution::ProposalSource source) -> double {
    if (take == 0U) return 1.0;
    const double s0 = (source == execution::ProposalSource::kCrossHistory) ? 3.0 : 2.0;
    const double m =
        (match_len == 0U && !policy_.history_propose_match) ? 8.0 : static_cast<double>(match_len);
    const double p_prior = std::clamp((m > s0) ? ((m - s0) / (m - s0 + 1.5)) : 0.50, 0.50, 0.90);
    double e_prior = 1.0;
    double pk = 1.0;
    for (std::size_t k = 1U; k <= take; ++k) {
      pk *= p_prior;
      e_prior += pk;
    }
    if (!mode_.adaptive_history || slot >= history_profile_.size()) return e_prior;
    const std::uint64_t steps = history_profile_[slot].Steps(source);
    if (steps == 0U) return e_prior;
    const double w_obs = std::min(1.0, static_cast<double>(steps) / 4.0);
    const double e_obs = ExpectedTokensExtended(history_profile_[slot], source, take);
    return ((1.0 - w_obs) * e_prior) + (w_obs * e_obs);
  };
  const auto snap_take = [&](std::size_t i, std::size_t raw_avail) -> std::size_t {
    const DecodeWork& w = work[i];
    const std::uint32_t pos = runner_->slots().positions(w.slot);
    const std::uint64_t boundary =
        pos < target_context ? std::min<std::uint64_t>(w.left, target_context - pos) : 0U;
    const std::size_t bounded =
        boundary > 1U ? std::min<std::size_t>(raw_avail, static_cast<std::size_t>(boundary - 1U))
                      : 0U;
    if (bounded >= 10U && bounded <= 14U && w.greedy && w.sample.empty() && !mode_.row_invariant &&
        multi_slot_setup_verify_rows >= 16U && boundary >= 16U) {
      return bounded;
    }
    return SnapHistoryDrafts(bounded);
  };
  // Prefer a balanced first measurement: an anchor-only peer can force
  // a new graph as the faster owners finish. Give persistent partial waves
  // a chance at the normal rate comparison every 16 opportunities (the
  // initial VerifyBucketCosts probe interval), even across short requests.
  // Never defer a bucket whose cost is already known.
  bool defer_partial = false;
  if (mode_.is_moe && std::ranges::contains(avail, 0U)) {
    auto& waves =
        partial_history_waves_[std::min(wave_c, execution::VerifyBucketCosts::kMaxWaveWidth) - 1U]
                              [wave_band];
    waves = (waves + 1U) % 16U;
    defer_partial = waves != 0U;
  }
  const auto bucket_expected = [&](std::size_t k, bool optimistic) -> double {
    if (defer_partial && !verify_buckets_.IsObserved(wave_c, wave_band, k)) return 0.0;
    const std::size_t k_drafts = execution::VerifyBucketCosts::kBucketDrafts[k];
    double total = 0.0;
    for (std::size_t i = 0; i < work.size(); ++i) {
      const std::size_t take = snap_take(i, std::min(avail[i], k_drafts));
      if (take == 0U) {
        total += 1.0;
        continue;
      }
      if (optimistic) {
        constexpr double kOptP = 0.90;
        double e_opt = 1.0;
        double pk = 1.0;
        for (std::size_t j = 1U; j <= take; ++j) {
          pk *= kOptP;
          e_opt += pk;
        }
        total += std::max(e_opt, expected_history_tokens(work[i].slot, take, given[i].match_len,
                                                         given[i].source));
      } else {
        total += expected_history_tokens(work[i].slot, take, given[i].match_len, given[i].source);
      }
    }
    return total;
  };

  const double cost_0 = verify_buckets_.EstimateMs(wave_c, wave_band, 0U);
  const double rate_0 = cost_0 > 0.0 ? (static_cast<double>(wave_c) / cost_0) : 0.0;
  const std::uint32_t drafterless_min_rows = (work.size() >= 2U) ? 4U : 2U;
  const std::uint32_t drafterless_max_rows =
      (work.size() >= 4U)
          ? std::min<std::uint32_t>(multi_slot_setup_verify_rows, 4U)
          : ((work.size() >= 2U) ? std::min<std::uint32_t>(multi_slot_setup_verify_rows, 8U)
                                 : multi_slot_setup_verify_rows);
  std::size_t best_k = 0U;
  double best_rate = rate_0;
  std::size_t max_eligible_k = 0U;
  bool saw_eligible = false;
  for (std::size_t k = 1U; k < execution::VerifyBucketCosts::kBuckets; ++k) {
    const std::uint32_t rows_k = execution::VerifyBucketCosts::kBucketRows[k];
    if (rows_k > drafterless_max_rows) break;
    if (rows_k < drafterless_min_rows && drafterless_max_rows >= drafterless_min_rows) continue;
    if (saw_eligible && execution::VerifyBucketCosts::kBucketDrafts[k - 1U] >= max_avail) break;
    saw_eligible = true;
    max_eligible_k = k;
    const double cost_k = verify_buckets_.EstimateMs(wave_c, wave_band, k);
    if (cost_k <= 0.0) continue;
    const double rate_k = bucket_expected(k, false) / cost_k;
    if (rate_k > 1.02 * rate_0 && rate_k > best_rate) {
      best_k = k;
      best_rate = rate_k;
    }
  }
  if (best_k > 0U) return false;
  for (std::size_t k_wide = 1U; k_wide <= max_eligible_k; ++k_wide) {
    const std::uint32_t rows_w = execution::VerifyBucketCosts::kBucketRows[k_wide];
    if (rows_w < drafterless_min_rows && drafterless_max_rows >= drafterless_min_rows) continue;
    if (verify_buckets_.IsSettled(wave_c, wave_band, k_wide)) continue;
    if (!verify_buckets_.ShouldProbe(wave_c, wave_band, k_wide)) break;
    const double cost_wide = verify_buckets_.ProbeEstimateMs(wave_c, wave_band, k_wide);
    if (cost_wide > 0.0 && (bucket_expected(k_wide, true) / cost_wide) > 1.03 * best_rate) {
      return false;
    }
    break;
  }
  return true;
}

bool DecodingOrchestrator::VerifyWidthPrefersPlain(std::span<const DecodeWork> work) const {
  if (mode_.drafters.size() != 1U || !mode_.drafters[0].adaptive_verify ||
      !mode_.drafters[0].adaptive_verify_allow_plain || work.empty()) {
    return false;
  }
  const DrafterSpec& spec = mode_.drafters[0];
  const auto& slots = runner_->slots();
  const std::uint32_t target_context = slots.context(0);
  const std::uint32_t drafter_context = slots.context(spec.stage);
  std::size_t live_units = 0U;
  std::uint32_t max_past = 0U;
  std::uint32_t max_allowed = 0U;
  std::vector<const execution::AcceptanceProfile*> profiles;
  profiles.reserve(work.size());
  for (const DecodeWork& w : work) {
    if (w.slot >= slots.slots()) return false;
    const std::uint32_t pos = slots.positions(w.slot);
    if (pos >= target_context || w.left == 0U) continue;
    ++live_units;
    const std::uint32_t budget = static_cast<std::uint32_t>(std::min<std::uint64_t>(
                                     {w.left, target_context - pos, mode_.verify_rows()})) -
                                 1U;
    std::uint32_t want = [&]() -> std::uint32_t {
      if (policy_.depth) return policy_.depth(w.slot, 0);
      if (spec.adaptive_ema) return ema_draft_.at(At(w.slot, 0)).Choose();
      if (spec.adaptive) return adaptive_.at(At(w.slot, 0)).Choose();
      return spec.max_depth;
    }();
    if (want == 0U || want > spec.max_depth) continue;
    if (work.size() > 1U && spec.shared_wave_depth != 0U) {
      want = std::min(want, spec.shared_wave_depth);
    }
    const std::uint32_t room = pos < drafter_context ? drafter_context - pos : 0U;
    const std::uint32_t depth = spec.draft_before_limit ? want : std::min({want, budget, room});
    if (depth == 0U || (verify_width_.full_block() && depth < spec.max_depth)) continue;
    const execution::AcceptanceProfile* prof =
        policy_.profile ? policy_.profile(w.slot, 0) : &adaptive_.at(At(w.slot, 0)).profile();
    if (prof == nullptr) prof = &adaptive_.at(At(w.slot, 0)).profile();
    profiles.push_back(prof);
    max_past = std::max(max_past, pos);
    max_allowed = std::max(max_allowed, depth);
  }
  if (profiles.empty()) return false;
  max_allowed = verify_width_.JoinedDepth(max_allowed, live_units,
                                          execution::VerifyWidthSelector::ContextBand(max_past));
  if (spec.shape == DrafterSpec::Shape::kBlock) {
    max_allowed =
        BlockWaveDepthCap(mode_, verify_width_, max_allowed, static_cast<std::uint32_t>(live_units),
                          profiles.size(), execution::VerifyWidthSelector::ContextBand(max_past));
  }
  const auto sel =
      verify_width_.Choose(profiles, max_past, max_allowed, spec.adaptive_verify_allow_plain);
  return sel.width == 0U;
}

void DecodingOrchestrator::ObserveVerifyPlainStep(std::span<const DecodeWork> work,
                                                  double plain_ms) {
  if (mode_.drafters.size() != 1U || !mode_.drafters[0].adaptive_verify || work.empty()) return;
  const auto& slots = runner_->slots();
  std::uint32_t max_past = 0U;
  std::vector<const execution::AcceptanceProfile*> profiles;
  profiles.reserve(work.size());
  for (const DecodeWork& w : work) {
    if (w.slot >= slots.slots()) return;
    // Use pre-step past position from w.history when available so band lookup
    // matches VerifyWidthPrefersPlain and RunPlain even across band boundaries.
    const std::uint32_t pos = w.history.empty() ? slots.positions(w.slot)
                                                : static_cast<std::uint32_t>(w.history.size() - 1U);
    const execution::AcceptanceProfile* prof =
        policy_.profile ? policy_.profile(w.slot, 0) : &adaptive_.at(At(w.slot, 0)).profile();
    if (prof == nullptr) prof = &adaptive_.at(At(w.slot, 0)).profile();
    profiles.push_back(prof);
    max_past = std::max(max_past, pos);
  }
  if (profiles.empty()) return;
  if (plain_ms > 0.0) {
    verify_width_.ObserveCost(static_cast<std::uint32_t>(profiles.size()),
                              execution::VerifyWidthSelector::ContextBand(max_past), 0U, plain_ms);
  }
  verify_width_.ObserveStep(
      profiles, max_past,
      execution::VerifyWidthSelector::Selection{.width = 0U, .probing = false, .cold_start = false},
      false);
}

DecodeReport DecodingOrchestrator::Step(std::span<const DecodeWork> work,
                                        const VerifyWaveRunner& verify_runner) {
  const auto use = [&]() {
    if (mode_.kind == Kind::kSpeculative) return NumericalUse::kSpeculative;
    if (mode_.kind == Kind::kScored) return NumericalUse::kScore;
    return NumericalUse::kDecode;
  }();
  auto qualified = runner_->CheckExecutionUse(use);
  if (!qualified) {
    DecodeReport report;
    report.outcomes.resize(work.size());
    for (auto& out : report.outcomes) out.refusal = Refusal(qualified.error());
    return report;
  }
  if (std::ranges::any_of(work, [](const auto& unit) { return !unit.certain.empty(); })) {
    auto partition =
        runner_->PayHostMetadata(work.size() * ((2 * sizeof(DecodeWork)) +
                                                (2 * sizeof(std::size_t)) + sizeof(DecodeOutcome)));
    if (!partition) {
      DecodeReport report;
      report.outcomes.resize(work.size());
      for (auto& out : report.outcomes) out.refusal = Refusal(partition.error());
      return report;
    }
    std::vector<DecodeWork> known;
    std::vector<DecodeWork> ordinary;
    known.reserve(work.size());
    ordinary.reserve(work.size());
    std::vector<std::size_t> ki;
    std::vector<std::size_t> oi;
    ki.reserve(work.size());
    oi.reserve(work.size());
    DecodeReport result;
    result.outcomes.resize(work.size());
    for (std::size_t i = 0; i < work.size(); ++i) {
      if (std::ranges::any_of(work.first(i),
                              [&](const DecodeWork& o) { return o.slot == work[i].slot; })) {
        result.outcomes[i].refusal =
            Refusal(std::format("slot {} has no unit of its own here", work[i].slot));
        continue;
      }
      if (work[i].certain.empty()) {
        ordinary.push_back(work[i]);
        oi.push_back(i);
      } else {
        known.push_back(work[i]);
        ki.push_back(i);
      }
    }
    const auto merge = [&](DecodeReport report, const auto& indexes) {
      result.steps += report.steps;
      result.speculated = result.speculated || report.speculated;
      for (std::size_t i = 0; i < indexes.size(); ++i)
        result.outcomes[indexes[i]] = std::move(report.outcomes[i]);
    };
    if (!known.empty()) merge(Certain(known), ki);
    if (!ordinary.empty()) merge(Step(ordinary, verify_runner), oi);
    return result;
  }
  if (mode_.kind != Kind::kSpeculative) {
    return Single(work, mode_.kind == Kind::kScored, mode_.kind == Kind::kPlain);
  }
  // The wave's form: speculation, or a plain decode row each (the target's
  // step still writes the drafters' taps).
  if (policy_.speculate && !policy_.speculate(static_cast<std::uint32_t>(work.size()))) {
    return Single(work, false, true);
  }
  return Speculate(work, verify_runner);
}

WaveReadback DecodingOrchestrator::Readback(std::span<const PendingWork> pending) const {
  if (!policy_.readback || !policy_.read) return {};
  return {.want =
              [this, pending](std::size_t j, std::span<const std::int32_t> tokens,
                              std::span<const std::byte> outputs) {
                return policy_.readback(pending[j].slot, tokens, outputs);
              },
          .take =
              [this, pending](std::size_t j, std::uint32_t row,
                              std::expected<std::span<const std::byte>, std::string> logits) {
                policy_.read(pending[j].slot, row, std::move(logits));
              }};
}

DecodeReport DecodingOrchestrator::Single(std::span<const DecodeWork> work, bool scored,
                                          bool greedy) {
  DecodeReport report;
  report.outcomes.resize(work.size());
  const SlotLifecycle& slots = runner_->slots();
  std::vector<PendingWork> pending;
  std::vector<SegmentWork> segments;
  std::vector<std::size_t> of;
  for (std::size_t i = 0; i < work.size(); ++i) {
    const DecodeWork& w = work[i];
    if (w.slot >= slots.slots()) {
      report.outcomes[i].refusal = Refusal(std::format("no slot {}", w.slot));
      continue;
    }
    if (std::ranges::any_of(work.first(i), [&](const DecodeWork& o) { return o.slot == w.slot; })) {
      report.outcomes[i].refusal =
          Refusal(std::format("slot {} has no unit of its own here", w.slot));
      continue;
    }
    const std::uint32_t positions = slots.positions(w.slot);
    // One row: the anchor at the slot's positions; scored: every given
    // token from them.
    const std::span<const std::int32_t> tokens = [&]() -> std::span<const std::int32_t> {
      if (scored) return w.score;
      if (w.history.size() == std::size_t{positions} + 1) return w.history.last(1);
      return {};
    }();
    if (tokens.empty()) {
      report.outcomes[i].refusal = Refusal(
          std::format("slot {}'s work does not continue its {} positions", w.slot, positions),
          w.slot);
      continue;
    }
    const auto rows = static_cast<std::uint32_t>(tokens.size());
    pending.push_back({.slot = w.slot,
                       .stage = 0,
                       .phase = scored ? pl::Phase::kScore : pl::Phase::kDecode,
                       .past = positions,
                       .rows = rows,
                       .outputs = scored ? rows : 1U,
                       .want_head = true,
                       .greedy = greedy && w.greedy,
                       .sampled = !scored && greedy && w.greedy && !w.sample.empty(),
                       .row_invariant = false,
                       .alone = false});
    segments.push_back(
        {.tokens = tokens,
         .bytes = {},
         .rotary = w.rotary,
         .sample = pending.back().sampled ? w.sample : std::span<const std::int32_t>{}});
    of.push_back(i);
  }
  if (!scored) {
    if (!pending.empty()) {
      if (auto allowed = runner_->CheckExecutionUse(NumericalUse::kDecode); !allowed) {
        for (const auto idx : of)
          report.outcomes[idx].refusal = StepRefusal{.what = allowed.error()};
        return report;
      }
    }
    for (std::size_t j = 0; j < pending.size(); ++j) segments[j].history = work[of[j]].history;
    StepRequest::PipelineHint pipeline_hint{};
    std::array<std::int32_t, providers::ConditionalRelayParams::kMaxStopTokens> merged_stops{};
    std::size_t merged_stop_count = 0;
    if (!pending.empty() && pending.size() <= pipeline_hint.next_sample.size() &&
        std::ranges::all_of(of, [&](std::size_t idx) { return work[idx].pipeline_next; })) {
      bool stops_fit = true;
      std::uint32_t vocab = work[of[0]].pipeline_vocab_size;
      for (std::size_t j = 0; j < of.size(); ++j) {
        const DecodeWork& w = work[of[j]];
        if (w.pipeline_vocab_size != vocab) {
          stops_fit = false;
          break;
        }
        pipeline_hint.next_sample[j] = w.pipeline_next_sample;
        for (const std::int32_t tok : w.pipeline_stop_tokens) {
          bool dup = false;
          for (std::size_t k = 0; k < merged_stop_count; ++k) {
            if (merged_stops[k] == tok) {
              dup = true;
              break;
            }
          }
          if (!dup) {
            if (merged_stop_count >= merged_stops.size()) {
              stops_fit = false;
              break;
            }
            merged_stops[merged_stop_count++] = tok;
          }
        }
        if (!stops_fit) break;
      }
      if (stops_fit) {
        pipeline_hint.enabled = true;
        pipeline_hint.vocab_size = vocab;
        pipeline_hint.stop_tokens = std::span(merged_stops).first(merged_stop_count);
      }
    }
    WaveReport wave = RunWave(*runner_, *composer_, pending, segments, true, {}, {}, {},
                              pipeline_hint.enabled ? WaveReadback{} : Readback(pending),
                              pipeline_hint.enabled ? &pipeline_hint : nullptr);
    report.steps = wave.steps;
    for (std::size_t j = 0; j < pending.size(); ++j) {
      DecodeOutcome& out = report.outcomes[of[j]];
      WaveOutcome& ran = wave.outcomes[j];
      if (ran.refusal) {
        out.refusal = std::move(ran.refusal);
        continue;
      }
      out.kept = pending[j].rows;
      out.verified_rows = pending[j].rows;
      Place(out, ran);
    }
    return report;
  }
  std::vector<std::vector<std::int32_t>> full(pending.size());
  std::vector<std::span<const std::int32_t>> histories;
  for (std::size_t j = 0; j < pending.size(); ++j) {
    const auto& w = work[of[j]];
    if (!scored) {
      histories.push_back(w.history);
    } else if (w.history.size() >= pending[j].past) {
      full[j].assign(w.history.begin(), w.history.begin() + pending[j].past);
      full[j].insert(full[j].end(), w.score.begin(), w.score.end());
      histories.emplace_back(full[j]);
    } else {
      histories.emplace_back();
    }
  }
  WaveReport wave = RunPromptWave(*runner_, *composer_, pending, segments, histories);
  report.steps = wave.steps;
  for (std::size_t j = 0; j < pending.size(); ++j) {
    DecodeOutcome& out = report.outcomes[of[j]];
    WaveOutcome& ran = wave.outcomes[j];
    if (ran.refusal) {
      out.refusal = std::move(ran.refusal);
      continue;
    }
    out.kept = pending[j].rows;
    Place(out, ran);
  }
  return report;
}

DecodeReport DecodingOrchestrator::Certain(std::span<const DecodeWork> work) {
  DecodeReport report;
  report.outcomes.resize(work.size());
  // The rows' tokens (the anchor, then the certain ones), contiguous; the
  // whole history before them only for a target whose steps read it.
  const bool whole = runner_->ReadsHistory(0);
  std::uint64_t bytes = 0;
  for (const auto& unit : work)
    bytes += (((whole ? unit.history.size() : 1) + unit.certain.size()) * sizeof(std::int32_t)) +
             sizeof(PendingWork) + sizeof(SegmentWork) + 256;
  auto payment = runner_->PayHostMetadata(bytes);
  if (!payment) {
    for (auto& out : report.outcomes) out.refusal = Refusal(payment.error());
    return report;
  }
  std::vector<std::vector<std::int32_t>> histories(work.size());
  std::vector<std::span<const std::int32_t>> views;
  std::vector<PendingWork> pending;
  std::vector<SegmentWork> segments;
  std::vector<std::size_t> indexes;
  const auto& slots = runner_->slots();
  views.reserve(work.size());
  pending.reserve(work.size());
  segments.reserve(work.size());
  indexes.reserve(work.size());
  for (std::size_t i = 0; i < work.size(); ++i) {
    const auto& unit = work[i];
    if (std::ranges::any_of(work.first(i),
                            [&](const DecodeWork& o) { return o.slot == unit.slot; })) {
      report.outcomes[i].refusal =
          Refusal(std::format("slot {} has no unit of its own here", unit.slot));
      continue;
    }
    if (unit.slot >= slots.slots() || unit.certain.empty() ||
        unit.history.size() != std::size_t{slots.positions(unit.slot)} + 1 ||
        unit.certain.size() >= unit.left || !unit.score.empty()) {
      report.outcomes[i].refusal =
          Refusal("certain inputs do not continue one anchor within the reply budget");
      continue;
    }
    const auto past = slots.positions(unit.slot);
    const auto kept = whole ? unit.history : unit.history.last(1);
    histories[i].reserve(kept.size() + unit.certain.size());
    histories[i].assign(kept.begin(), kept.end());
    histories[i].insert(histories[i].end(), unit.certain.begin(), unit.certain.end());
    const auto rows = static_cast<std::uint32_t>(1 + unit.certain.size());
    pending.push_back({.slot = unit.slot,
                       .stage = 0,
                       .phase = unit.certain_scores ? pl::Phase::kScore : pl::Phase::kPrefill,
                       .past = past,
                       .rows = rows,
                       .outputs = unit.certain_scores ? rows : 1U,
                       .want_head = true,
                       .greedy = unit.greedy,
                       .row_invariant = false,
                       .alone = false});
    segments.push_back(
        {.tokens = std::span<const std::int32_t>(histories[i]).subspan(whole ? past : 0),
         .bytes = {},
         .rotary = unit.rotary});
    views.push_back(whole ? std::span<const std::int32_t>(histories[i])
                          : std::span<const std::int32_t>{});
    indexes.push_back(i);
  }
  // One target step consumes every known row, writing the drafters' tapped
  // features as any target step does. No drafter runs and no acceptance is
  // drawn; prompt numerical permission covers the causal rows.
  auto wave = RunPromptWave(*runner_, *composer_, pending, segments, views);
  report.steps = wave.steps;
  for (std::size_t j = 0; j < indexes.size(); ++j) {
    auto& out = report.outcomes[indexes[j]];
    auto& ran = wave.outcomes[j];
    if (ran.refusal) {
      out.refusal = std::move(ran.refusal);
      continue;
    }
    out.kept = pending[j].rows;
    Place(out, ran);
  }
  return report;
}

DecodeReport DecodingOrchestrator::Speculate(std::span<const DecodeWork> work,
                                             const VerifyWaveRunner& verify_runner) {
  SlotLifecycle& slots = runner_->slots();
  const std::size_t drafters = mode_.drafters.size();
  const bool cascade = mode_.combine == DecodingMode::Drafters::kCascade;
  DecodeReport report;
  report.outcomes.resize(work.size());
  report.speculated = true;
  struct Unit {
    bool live = false;
    std::uint32_t positions = 0;
    std::vector<std::int32_t> proposed;
    std::vector<std::uint32_t> depth;         // by drafter: asked (0: not run)
    std::vector<bool> full;                   // by drafter: its depth was not cut short
    std::vector<std::uint32_t> first;         // by drafter: its first proposal's index
    std::vector<bool> caught_up;              // by drafter: its catch-up pass ran
    std::vector<bool> ema_paused;             // by drafter: adaptive_ema paused at gamma=0
    std::vector<std::size_t> run;             // by drafter: its DraftRun's index
    std::optional<std::uint32_t> full_depth;  // checked before any replay unit begins
    bool full_cut = false;                    // full_depth was cut at the context's end
    bool history_paused = false;              // adaptive_history paused at gamma=0
    bool history_used = false;                // this unit's proposals came from history_propose
    bool history_padded = false;              // verify rows padded to 16 (slice judge_limit)
    bool slot_padded = false;                 // verify rows padded to wave_fill_width
    bool verify_width_managed = false;        // governed by VerifyWidthSelector this wave
    std::size_t history_match_len = 0;
    execution::ProposalSource history_source = execution::ProposalSource::kHistoryCopy;
    std::uint32_t drafted_count = 0;        // neural-drafted proposals before chained tail
    std::uint32_t sampled_draft_count = 0;  // neural drafts with stashed draft logits in VRAM
    std::uint32_t chained_count = 0;        // bonus history tokens appended post-drafter
    execution::ProposalSource chained_source = execution::ProposalSource::kHistoryCopy;
    std::optional<std::size_t> alternative;  // the drafter chosen
    // The history through the proposals so far, copied once a unit, for
    // stages whose steps read it (ModelRunner::ReadsHistory); else empty.
    std::vector<std::int32_t> history;
  };
  std::vector<Unit> units(work.size());
  const std::uint32_t target_context = slots.context(0);
  const bool target_history = runner_->ReadsHistory(0);
  bool any_history = target_history;
  for (const DrafterSpec& d : mode_.drafters)
    any_history = any_history || runner_->ReadsHistory(d.stage);

  // Each slot's unit: its drafters and their depths, within the verify's
  // rows (the reply's end, the context, the runner's verify).
  for (std::size_t i = 0; i < work.size(); ++i) {
    const DecodeWork& w = work[i];
    DecodeOutcome& out = report.outcomes[i];
    Unit& u = units[i];
    if (w.slot >= slots.slots() ||
        std::ranges::any_of(work.first(i), [&](const DecodeWork& o) { return o.slot == w.slot; })) {
      out.refusal = Refusal(std::format("slot {} has no unit of its own here", w.slot));
      continue;
    }
    u.positions = slots.positions(w.slot);
    if (w.history.size() != std::size_t{u.positions} + 1 || w.left == 0 ||
        u.positions >= target_context) {
      out.refusal = Refusal(
          std::format("slot {}'s work does not continue its {} positions", w.slot, u.positions),
          w.slot);
      continue;
    }
    if (drafters == 1 && mode_.drafters[0].draft_before_limit) {
      const auto& spec = mode_.drafters[0];
      auto want = [&]() {
        if (policy_.depth) return policy_.depth(w.slot, 0);
        if (spec.adaptive_ema) return ema_draft_.at(At(w.slot, 0)).Choose();
        if (spec.adaptive) return adaptive_.at(At(w.slot, 0)).Choose();
        return spec.max_depth;
      }();
      const auto context = slots.context(spec.stage);
      const bool allow_zero = spec.adaptive_ema && !policy_.depth;
      if ((!allow_zero && want == 0) || want > spec.max_depth) {
        out.refusal = Refusal("the requested draft depth exceeds its declared bounds", w.slot);
        continue;
      }
      if (want > 0 && work.size() > 1 && spec.shared_wave_depth != 0) {
        want = std::min(want, spec.shared_wave_depth);
      }
      // Near the context's end the schedule shrinks to the rows left (its
      // stage's, and the target's), and a unit with none left verifies its
      // anchor alone; such a unit teaches nothing (full_cut).
      const std::uint32_t room =
          u.positions < context ? std::min(target_context, context) - u.positions : 0;
      u.full_cut = want > room;
      u.full_depth = std::min(want, room);
    }
    u.live = true;
    u.depth.assign(drafters, 0);
    u.full.assign(drafters, false);
    u.first.assign(drafters, 0);
    u.caught_up.assign(drafters, false);
    u.ema_paused.assign(drafters, false);
    u.run.assign(drafters, 0);
    std::uint32_t budget = static_cast<std::uint32_t>(std::min<std::uint64_t>(
                               {w.left, target_context - u.positions, mode_.verify_rows()})) -
                           1;
    std::vector<std::size_t> chosen;
    if (cascade) {
      for (std::size_t d = 0; d < drafters; ++d) chosen.push_back(d);
    } else {
      std::optional<std::size_t> pick = policy_.choose ? policy_.choose(w.slot) : std::nullopt;
      if (!pick || *pick >= drafters) pick = choice_.at(w.slot).Choose();
      u.alternative = pick;
      chosen.push_back(*pick);
    }
    std::uint32_t proposals = 0;
    for (const std::size_t d : chosen) {
      const DrafterSpec& spec = mode_.drafters[d];
      // A first pass reads the features before its rows: none at position 0.
      if ((spec.anchored || spec.features) && u.positions == 0) continue;
      if (u.full_depth == 0U) {
        if (spec.adaptive_ema && !policy_.depth && !u.full_cut) u.ema_paused[d] = true;
        continue;  // paused at gamma=0 or no row left before the context's end
      }
      std::uint32_t want = [&]() {
        if (u.full_depth) return *u.full_depth;
        if (policy_.depth) return policy_.depth(w.slot, d);
        if (spec.adaptive_ema) return ema_draft_.at(At(w.slot, d)).Choose();
        if (spec.adaptive) return adaptive_.at(At(w.slot, d)).Choose();
        return spec.max_depth;
      }();
      const bool allow_zero = spec.adaptive_ema && !policy_.depth;
      if ((!allow_zero && want == 0) || want > spec.max_depth) {
        u.live = false;
        out.refusal = Refusal("the requested draft depth exceeds its declared bounds", w.slot);
        break;
      }
      if (want == 0) {
        u.ema_paused[d] = true;
        u.full[d] = true;
        continue;
      }
      if (work.size() > 1 && spec.shared_wave_depth != 0) {
        want = std::min(want, spec.shared_wave_depth);
      }
      // Its rows end inside its stage's context.
      const std::uint64_t end = std::uint64_t{u.positions} + proposals;
      const std::uint32_t context = slots.context(spec.stage);
      const std::uint32_t room = end < context ? static_cast<std::uint32_t>(context - end) : 0;
      u.depth[d] = spec.draft_before_limit ? want : std::min({want, budget, room});
      u.full[d] = u.depth[d] == want && !u.full_cut;
      budget -= std::min(budget, u.depth[d]);
      proposals += u.depth[d];
    }
    if (u.live && any_history) {
      u.history.reserve(w.history.size() + std::max(proposals, mode_.history_depth));
      u.history.assign(w.history.begin(), w.history.end());
    }
  }

  // In a joined multi-slot wave with a single adaptive autoregressive drafter,
  // harmonize active per-slot depths to one wave depth (bounded by each slot's
  // context/reply room). Mixed depths within one joined wave break device-
  // chained drafting (RunChainedDraft) and multiply unique verify/draft plan
  // and CUDA graph shapes by 2^C. Apply this even when policy_.depth supplies
  // per-branch schedules (e.g. Llm's persisted DraftSchedule).
  if (work.size() > 1 && drafters == 1 &&
      mode_.drafters[0].shape == DrafterSpec::Shape::kAutoregressive &&
      (mode_.drafters[0].adaptive || mode_.drafters[0].adaptive_ema) &&
      mode_.drafters[0].shared_wave_depth == 0) {
    const DrafterSpec& spec = mode_.drafters[0];
    const auto live_count = static_cast<std::size_t>(
        std::ranges::count_if(units, [](const Unit& u) { return u.live && u.depth[0] > 0; }));
    const std::uint32_t batch_cap = (!spec.adaptive_ema && live_count >= 3)
                                        ? std::max(1U, spec.max_depth - 1U)
                                        : spec.max_depth;
    std::uint32_t wave_depth = 0;
    for (const Unit& u : units) {
      if (u.live && u.depth[0] > wave_depth) wave_depth = u.depth[0];
    }
    wave_depth = std::min(wave_depth, batch_cap);
    if (wave_depth > 0) {
      const std::uint32_t context = slots.context(spec.stage);
      for (std::size_t i = 0; i < work.size(); ++i) {
        Unit& u = units[i];
        if (!u.live || u.depth[0] == 0 || u.depth[0] == wave_depth) continue;
        const std::uint32_t room =
            u.positions < context ? std::min(target_context, context) - u.positions : 0;
        const std::uint32_t budget =
            static_cast<std::uint32_t>(std::min<std::uint64_t>(
                {work[i].left, target_context - u.positions, mode_.verify_rows()})) -
            1;
        const std::uint32_t harmonized = spec.draft_before_limit
                                             ? std::min(wave_depth, room)
                                             : std::min({wave_depth, budget, room});
        if (harmonized != u.depth[0]) {
          u.depth[0] = harmonized;
          if (spec.draft_before_limit) {
            u.full_cut = wave_depth > room;
            u.full_depth = harmonized;
            u.full[0] = !u.full_cut;
          } else {
            u.full[0] = harmonized == wave_depth && !u.full_cut;
          }
          if (any_history && harmonized > 0) u.history.reserve(work[i].history.size() + harmonized);
        }
      }
    }
  }

  if (policy_.history_probe) {
    for (std::size_t i = 0; i < work.size(); ++i)
      if (units[i].live) policy_.history_probe(work[i].slot, work[i].history);
  }

  // History proposals:
  // - Drafterless mode (drafters == 0): history_propose supplies proposals for
  //   every live slot directly.
  // - Hybrid mode: strong matches can replace an entire drafter wave or a
  //   profitable subset. History also covers paused drafters and can extend
  //   the admitted neural prefix before verification.
  const bool has_history_proposer = static_cast<bool>(policy_.history_propose_match) ||
                                    static_cast<bool>(policy_.history_propose);
  const auto query_history = [&](std::uint32_t slot, std::span<const std::int32_t> history,
                                 std::span<const std::int32_t> drafted, std::uint32_t want,
                                 std::size_t min_match_own = 4U,
                                 std::size_t min_match_cross = 4U) -> HistoryProposal {
    if (policy_.history_propose_match) {
      return policy_.history_propose_match(slot, history, drafted, want, min_match_own,
                                           min_match_cross);
    }
    if (drafted.empty() && policy_.history_propose) {
      return HistoryProposal{
          .tokens = policy_.history_propose(slot, history, want),
          .match_len = 0,
          .source = execution::ProposalSource::kHistoryCopy,
      };
    }
    return {};
  };
  const auto live_units =
      static_cast<std::size_t>(std::ranges::count_if(units, [](const Unit& u) { return u.live; }));
  std::uint32_t drafter_max_rows_all = 0U;
  for (const auto& d : mode_.drafters) {
    drafter_max_rows_all =
        cascade ? drafter_max_rows_all + d.max_depth : std::max(drafter_max_rows_all, d.max_depth);
  }
  // Safety ceiling matching ComponentSetupShapes (`src/runtime/component_domain.cc`):
  // multi-slot verify shapes are sized for `max(drafter_verify, 8)` rows at C=2
  // and `max(drafter_verify, 4)` rows at C>=3 when `is_moe || history_depth > 7`,
  // keeping fixed host staging bounded to 16 total output rows. VerifyBucketCosts
  // self-tunes freely within this setup envelope.
  const std::uint32_t multi_slot_setup_verify_rows = [&]() -> std::uint32_t {
    if (live_units < 2U || (!mode_.is_moe && mode_.history_depth <= 7U)) {
      return mode_.verify_rows();
    }
    const std::uint32_t drafter_verify = drafter_max_rows_all > 0U ? drafter_max_rows_all + 1U : 0U;
    const std::uint32_t cap = live_units == 2U ? std::max<std::uint32_t>(drafter_verify, 8U)
                                               : std::max<std::uint32_t>(drafter_verify, 4U);
    return std::min(mode_.verify_rows(), cap);
  }();
  const std::uint32_t multi_slot_history_cap =
      multi_slot_setup_verify_rows > 1U
          ? std::min(mode_.history_depth, multi_slot_setup_verify_rows - 1U)
          : 0U;
  const std::uint32_t wave_c = static_cast<std::uint32_t>(std::max<std::size_t>(live_units, 1U));
  std::uint32_t wave_max_past = 0U;
  for (const Unit& u : units) {
    if (u.live) wave_max_past = std::max(wave_max_past, u.positions);
  }
  const std::size_t wave_band = execution::VerifyWidthSelector::ContextBand(wave_max_past);
  if (drafters == 1 && mode_.drafters[0].adaptive_verify && live_units > 1) {
    for (Unit& u : units) {
      if (!u.live) continue;
      u.depth[0] = verify_width_.JoinedDepth(u.depth[0], live_units, wave_band);
      if (u.full_depth) u.full_depth = u.depth[0];
    }
  }
  const bool has_block = std::ranges::any_of(
      mode_.drafters, [](const DrafterSpec& d) { return d.shape == DrafterSpec::Shape::kBlock; });
  // A split still verifies all owners. Bound both graph shapes when pricing
  // the split and when selecting the actual draft depth.
  const auto wave_depth_cap = [&](std::uint32_t depth, std::size_t drafting) {
    return has_block ? BlockWaveDepthCap(mode_, verify_width_, depth, wave_c, drafting, wave_band)
                     : depth;
  };
  const auto expected_history_tokens = [&](std::uint32_t slot, std::size_t take,
                                           std::size_t match_len,
                                           execution::ProposalSource source) -> double {
    if (take == 0U) return 1.0;
    const double s0 = (source == execution::ProposalSource::kCrossHistory) ? 3.0 : 2.0;
    const double m =
        (match_len == 0U && !policy_.history_propose_match) ? 8.0 : static_cast<double>(match_len);
    const double p_prior = std::clamp((m > s0) ? ((m - s0) / (m - s0 + 1.5)) : 0.50, 0.50, 0.90);
    double e_prior = 1.0;
    double pk = 1.0;
    for (std::size_t k = 1U; k <= take; ++k) {
      pk *= p_prior;
      e_prior += pk;
    }
    if (!mode_.adaptive_history || slot >= history_profile_.size()) return e_prior;
    const std::uint64_t steps = history_profile_[slot].Steps(source);
    if (steps == 0U) return e_prior;
    const double w_obs = std::min(1.0, static_cast<double>(steps) / 4.0);
    const double e_obs = ExpectedTokensExtended(history_profile_[slot], source, take);
    return ((1.0 - w_obs) * e_prior) + (w_obs * e_obs);
  };
  const auto can_pad_16 = [&](std::size_t i, std::size_t avail) -> bool {
    if (avail < 10U || avail > 14U) return false;
    const DecodeWork& w = work[i];
    const Unit& u = units[i];
    if (!w.greedy || !w.sample.empty() || target_history || mode_.row_invariant) return false;
    if (multi_slot_setup_verify_rows < 16U) return false;
    return std::min<std::uint64_t>(w.left, target_context - u.positions) >= 16U;
  };
  const auto snap_history_take = [&](std::size_t i, std::size_t raw_avail) -> std::size_t {
    const DecodeWork& w = work[i];
    const Unit& u = units[i];
    const std::uint64_t boundary = std::min<std::uint64_t>(w.left, target_context - u.positions);
    const std::size_t avail =
        boundary > 1U ? std::min<std::size_t>(raw_avail, static_cast<std::size_t>(boundary - 1U))
                      : 0U;
    if (can_pad_16(i, avail)) return avail;
    return SnapHistoryDrafts(avail);
  };
  const auto drafter_high_acceptance = [&](std::uint32_t slot, std::size_t width) -> bool {
    if (drafters == 0 || width == 0U) return false;
    const execution::AcceptanceProfile* prof =
        policy_.profile ? policy_.profile(slot, 0) : &adaptive_.at(At(slot, 0)).profile();
    if (prof == nullptr) prof = &adaptive_.at(At(slot, 0)).profile();
    if (prof->Steps(execution::ProposalSource::kLearnedDrafter) == 0U) {
      return true;
    }
    const double p1 = prof->Conditional(execution::ProposalSource::kLearnedDrafter, 1U);
    const double e_tok =
        ExpectedTokensExtended(*prof, execution::ProposalSource::kLearnedDrafter, width);
    return p1 >= 0.55 || e_tok >= 1.8;
  };
  const bool hybrid_history = drafters > 0 && mode_.history_depth != 0 && has_history_proposer;
  std::vector<std::optional<HistoryProposal>> history_cache;
  std::vector<std::uint32_t> history_want_cache;
  bool wave_preempted = false;
  if (drafters == 0 && mode_.history_depth != 0 && has_history_proposer) {
    const std::size_t min_match = (live_units >= 4U) ? 6U : 4U;
    std::vector<HistoryProposal> drafterless_given(work.size());
    std::vector<std::size_t> drafterless_avail(work.size(), 0U);
    std::size_t max_avail = 0U;
    for (std::size_t i = 0; i < work.size(); ++i) {
      Unit& u = units[i];
      if (!u.live) continue;
      const DecodeWork& w = work[i];
      const auto room =
          std::min<std::uint64_t>({w.left, target_context - u.positions, mode_.verify_rows()});
      const auto used = static_cast<std::uint32_t>(u.proposed.size());
      if (room <= 1U + used) continue;
      std::uint32_t limit = mode_.history_depth;
      if (mode_.adaptive_history) {
        limit = ema_history_.at(w.slot).Choose();
        if (limit == 0U) {
          u.history_paused = true;
          continue;
        }
      }
      limit = std::min(limit, multi_slot_history_cap);
      const auto want = static_cast<std::uint32_t>(std::min<std::uint64_t>(limit, room - 1 - used));
      if (want == 0U) continue;
      drafterless_given[i] = query_history(w.slot, w.history, {}, want, min_match, min_match);
      drafterless_avail[i] = std::min<std::size_t>(drafterless_given[i].tokens.size(), want);
      max_avail = std::max(max_avail, drafterless_avail[i]);
    }
    const std::size_t min_avail =
        (live_units >= 2U && multi_slot_setup_verify_rows >= 4U) ? 3U : 1U;
    if (max_avail >= min_avail) {
      const auto bucket_expected = [&](std::size_t k, bool optimistic) -> double {
        const std::size_t k_drafts = execution::VerifyBucketCosts::kBucketDrafts[k];
        double total = 0.0;
        for (std::size_t i = 0; i < work.size(); ++i) {
          if (!units[i].live) continue;
          const std::size_t take = snap_history_take(i, std::min(drafterless_avail[i], k_drafts));
          if (take == 0U) {
            total += 1.0;
            continue;
          }
          if (optimistic) {
            constexpr double kOptP = 0.90;
            double e_opt = 1.0;
            double pk = 1.0;
            for (std::size_t j = 1U; j <= take; ++j) {
              pk *= kOptP;
              e_opt += pk;
            }
            total += std::max(
                e_opt, expected_history_tokens(work[i].slot, take, drafterless_given[i].match_len,
                                               drafterless_given[i].source));
          } else {
            total += expected_history_tokens(work[i].slot, take, drafterless_given[i].match_len,
                                             drafterless_given[i].source);
          }
        }
        return total;
      };
      const double cost_0 = verify_buckets_.EstimateMs(wave_c, wave_band, 0U);
      const double rate_0 = cost_0 > 0.0 ? (static_cast<double>(wave_c) / cost_0) : 0.0;
      // For drafterless multi-slot waves (C >= 2), skip b = 1 (rows = 2) and
      // restrict C >= 4 to the single canonical uniform bucket rows = 4 (b = 3)
      // ({4, 8} at C = 2, 3), avoiding ragged C >= 2 verify graph-key explosion.
      const std::uint32_t drafterless_min_rows = (live_units >= 2U) ? 4U : 2U;
      const std::uint32_t drafterless_max_rows =
          (live_units >= 4U)
              ? std::min<std::uint32_t>(multi_slot_setup_verify_rows, 4U)
              : ((live_units >= 2U) ? std::min<std::uint32_t>(multi_slot_setup_verify_rows, 8U)
                                    : multi_slot_setup_verify_rows);
      std::size_t best_k = 0U;
      double best_rate = rate_0;
      std::size_t max_eligible_k = 0U;
      bool saw_eligible = false;
      for (std::size_t k = 1U; k < execution::VerifyBucketCosts::kBuckets; ++k) {
        const std::uint32_t rows_k = execution::VerifyBucketCosts::kBucketRows[k];
        if (rows_k > drafterless_max_rows) break;
        if (rows_k < drafterless_min_rows && drafterless_max_rows >= drafterless_min_rows) {
          continue;
        }
        if (saw_eligible && execution::VerifyBucketCosts::kBucketDrafts[k - 1U] >= max_avail) break;
        saw_eligible = true;
        max_eligible_k = k;
        const double cost_k = verify_buckets_.EstimateMs(wave_c, wave_band, k);
        if (cost_k <= 0.0) continue;
        const double rate_k = bucket_expected(k, false) / cost_k;
        if (rate_k > 1.02 * rate_0 && rate_k > best_rate) {
          best_k = k;
          best_rate = rate_k;
        }
      }
      std::size_t chosen_k = best_k;
      if (chosen_k > 0U && !verify_buckets_.IsObserved(wave_c, wave_band, 0U) &&
          verify_buckets_.IsObserved(wave_c, wave_band, chosen_k) &&
          verify_buckets_.ShouldProbe(wave_c, wave_band, 0U)) {
        // Measure the b = 0 (plain 1-row) baseline before trusting a prior-
        // extrapolated ratio for an observed b > 0 bucket: on MoE models at
        // C >= 2, rows = 4 can cost ~2.5x plain while the unobserved downward
        // prior assumes ~1.3x.
        chosen_k = 0U;
        verify_buckets_.RecordProbe(wave_c, wave_band, 0U, /*won=*/false);
      } else {
        // 1-step exploration of the next unsettled wider bucket when its
        // optimistic throughput could beat best_k by > 3%.
        for (std::size_t k_wide = best_k + 1U; k_wide <= max_eligible_k; ++k_wide) {
          const std::uint32_t rows_w = execution::VerifyBucketCosts::kBucketRows[k_wide];
          if (rows_w < drafterless_min_rows && drafterless_max_rows >= drafterless_min_rows) {
            continue;
          }
          if (verify_buckets_.IsSettled(wave_c, wave_band, k_wide)) continue;
          if (!verify_buckets_.ShouldProbe(wave_c, wave_band, k_wide)) break;
          const double cost_wide = verify_buckets_.ProbeEstimateMs(wave_c, wave_band, k_wide);
          if (cost_wide > 0.0 && (bucket_expected(k_wide, true) / cost_wide) > 1.03 * best_rate) {
            chosen_k = k_wide;
            verify_buckets_.RecordProbe(wave_c, wave_band, k_wide, /*won=*/false);
          }
          break;
        }
      }
      verify_buckets_.TickStep(wave_c, wave_band);
      const std::size_t chosen_drafts = execution::VerifyBucketCosts::kBucketDrafts[chosen_k];
      for (std::size_t i = 0; i < work.size(); ++i) {
        Unit& u = units[i];
        if (!u.live || drafterless_avail[i] == 0U || chosen_drafts == 0U) continue;
        const auto take = static_cast<std::ptrdiff_t>(
            snap_history_take(i, std::min(drafterless_avail[i], chosen_drafts)));
        if (take > 0) {
          u.history_used = true;
          u.history_source = drafterless_given[i].source;
          u.proposed.insert(u.proposed.end(), drafterless_given[i].tokens.begin(),
                            drafterless_given[i].tokens.begin() + take);
          if (any_history) {
            u.history.insert(u.history.end(), drafterless_given[i].tokens.begin(),
                             drafterless_given[i].tokens.begin() + take);
          }
        }
      }
    }
  } else if (hybrid_history) {
    history_cache.resize(work.size());
    history_want_cache.assign(work.size(), 0U);
    const std::uint32_t effective_preempt_min = EffectiveHistoryPreemptMin(mode_);
    std::uint32_t drafter_max_rows = 0;
    for (const DrafterSpec& d : mode_.drafters) {
      drafter_max_rows =
          cascade ? drafter_max_rows + d.max_depth : std::max(drafter_max_rows, d.max_depth);
    }
    const bool moe_compact_block =
        mode_.is_moe && has_block && (live_units >= 2U || wave_band >= 2U);
    const std::size_t min_preempt_match_own = has_block ? 8U : 6U;
    constexpr std::size_t kMinPreemptMatchCross = 8U;
    // Cost-aware preemption gate when VerifyWidthSelector is active for this
    // wave's (width, context_band): history skips the drafter pass so its
    // verify-only cost comes from VerifyBucketCosts (falling back to
    // VerifyWidthSelector's wave-width and context-band cost model even before
    // OLS calibration completes).
    bool cost_calibrated = false;
    bool has_cost_model = false;
    execution::VerifyWidthSelector::LinearCost preempt_cost{};
    std::uint32_t preempt_wave_c = wave_c;
    std::size_t preempt_band = wave_band;
    if (drafters == 1 && mode_.drafters[0].adaptive_verify) {
      std::uint32_t active_drafter_units = 0;
      std::uint32_t max_past = 0;
      for (std::size_t i = 0; i < work.size(); ++i) {
        if (!units[i].live || units[i].depth[0] == 0) continue;
        ++active_drafter_units;
        max_past = std::max(max_past, units[i].positions);
      }
      if (active_drafter_units > 0) {
        preempt_wave_c = active_drafter_units;
        preempt_band = execution::VerifyWidthSelector::ContextBand(max_past);
        preempt_cost = verify_width_.CostModel(preempt_wave_c, preempt_band);
        has_cost_model = preempt_cost.plain_ms > 0.0 && preempt_cost.c0 > 0.0;
        cost_calibrated =
            preempt_cost.calibrated && preempt_cost.plain_calibrated && has_cost_model;
      }
    }
    std::uint32_t min_want = cost_calibrated ? 3U : effective_preempt_min;
    if (moe_compact_block) {
      min_want =
          std::min<std::uint32_t>(3U, execution::VerifyWidthSelector::MoeBlockCap(
                                          static_cast<std::uint32_t>(live_units), wave_band));
    }
    std::vector<std::size_t> hit_take(work.size());
    bool all_profitable = true;
    std::uint32_t hits = 0;
    std::size_t uniform_take = std::numeric_limits<std::size_t>::max();
    for (std::size_t i = 0; i < work.size(); ++i) {
      Unit& u = units[i];
      if (!u.live) continue;
      const DecodeWork& w = work[i];
      const auto room =
          std::min<std::uint64_t>({w.left, target_context - u.positions, mode_.verify_rows()});
      std::uint32_t limit =
          mode_.adaptive_history ? ema_history_.at(w.slot).Choose() : mode_.history_depth;
      if (mode_.adaptive_history && limit == 0U) {
        u.history_paused = true;
      } else if (limit >= min_want) {
        // Ceil active preemption limit to the next canonical bucket so an
        // intermediate AdaptiveDraftController depth (e.g. 6 after 7 -> 6)
        // never down-snaps below effective_preempt_min and stalls pause/EMA.
        limit = std::min(mode_.history_depth, std::bit_ceil(limit + 1U) - 1U);
      }
      limit = std::min(limit, multi_slot_history_cap);
      if (live_units >= 2U && mode_.is_moe && has_block) {
        limit = std::min(limit, execution::VerifyWidthSelector::MoeBlockCap(
                                    static_cast<std::uint32_t>(live_units), wave_band));
      }
      const std::uint32_t want =
          room > 1U ? static_cast<std::uint32_t>(std::min<std::uint64_t>(limit, room - 1U)) : 0U;
      history_want_cache[i] = want;
      if (want < min_want) continue;
      const bool high_acc =
          units[i].depth[0] > 0 && drafter_high_acceptance(work[i].slot, units[i].depth[0]);
      const std::size_t req_own = (!moe_compact_block && high_acc)
                                      ? std::max<std::size_t>(min_preempt_match_own, 12U)
                                      : min_preempt_match_own;
      const std::size_t req_cross = (!moe_compact_block && high_acc)
                                        ? std::max<std::size_t>(kMinPreemptMatchCross, 12U)
                                        : kMinPreemptMatchCross;
      auto given = query_history(work[i].slot, work[i].history, {}, history_want_cache[i], req_own,
                                 req_cross);
      const std::size_t match_len = given.match_len;
      const execution::ProposalSource source = given.source;
      const std::size_t raw_avail =
          std::min<std::size_t>(given.tokens.size(), history_want_cache[i]);
      const std::size_t avail = moe_compact_block ? raw_avail : snap_history_take(i, raw_avail);
      history_cache[i] = std::move(given);
      if (policy_.history_propose_match) {
        const std::size_t min_match =
            source == execution::ProposalSource::kCrossHistory ? req_cross : req_own;
        if (match_len < min_match) {
          continue;
        }
      }
      const std::uint32_t slot = work[i].slot;
      const execution::AcceptanceProfile* prof = nullptr;
      if (has_cost_model && units[i].depth[0] > 0) {
        prof = policy_.profile ? policy_.profile(slot, 0) : &adaptive_.at(At(slot, 0)).profile();
        if (prof == nullptr) prof = &adaptive_.at(At(slot, 0)).profile();
      }
      if (prof != nullptr) {
        std::uint32_t best_w = 0U;
        double best_drafter_rate = -1.0;
        for (const std::uint32_t b : verify_width_.buckets()) {
          if (b > units[i].depth[0]) break;
          const double c = preempt_cost.At(b);
          if (c <= 0.0) continue;
          const double expected =
              b == 0U
                  ? 1.0
                  : ExpectedTokensExtended(*prof, execution::ProposalSource::kLearnedDrafter, b);
          const double rate = expected / c;
          if (rate > best_drafter_rate) {
            best_drafter_rate = rate;
            best_w = b;
          }
        }
        std::size_t min_avail = effective_preempt_min;
        if (moe_compact_block) {
          min_avail = std::min<std::size_t>(min_want, 3U);
        } else if (cost_calibrated) {
          min_avail = ((has_block || drafter_max_rows >= 5U) && best_w > 3U) ? 7U : 3U;
        }
        if (avail < min_avail) {
          continue;
        }
        const std::size_t verify_drafts = can_pad_16(i, avail) ? 15U : avail;
        const std::size_t verify_bucket =
            execution::VerifyBucketCosts::BucketIndex(static_cast<std::uint32_t>(verify_drafts));
        double verify_only_ms = verify_buckets_.EstimateMs(
            preempt_wave_c, preempt_band, verify_bucket, preempt_cost.plain_ms, preempt_cost.c1);
        const double hist_expected = expected_history_tokens(slot, avail, match_len, source);
        if (!mode_.drafters.empty() && mode_.drafters[0].catch_up && !mode_.drafters[0].anchored) {
          const double catchup_per_tok =
              std::max(0.0, (preempt_cost.c0 - preempt_cost.plain_ms) * 0.35);
          verify_only_ms += catchup_per_tok * hist_expected;
        }
        if (!(verify_only_ms > 0.0 && best_drafter_rate > 0.0 &&
              (hist_expected / verify_only_ms) > 1.05 * best_drafter_rate)) {
          all_profitable = false;
        }
      } else if (avail < (moe_compact_block ? min_want : effective_preempt_min)) {
        continue;
      }
      hit_take[i] = avail;
      ++hits;
      uniform_take = std::min(uniform_take, avail);
    }
    wave_preempted = hits == wave_c && all_profitable;
    // A partial hit still pays one residual drafter pass and a joint verify.
    // Compare the actual selector choices, including the non-hitters' yield.
    const auto profitable_split = [&]() {
      if (!hits || hits == wave_c || !policy_.history_propose_match || !cost_calibrated ||
          preempt_wave_c != wave_c || wave_c > execution::VerifyWidthSelector::kMaxWaveWidth)
        return false;
      std::vector<const execution::AcceptanceProfile*> all, residual;
      std::uint32_t residual_past = 0, max_depth = 0, residual_depth = 0;
      for (std::size_t i = 0; i < work.size(); ++i) {
        const auto& u = units[i];
        if (!u.live) continue;
        const auto slot = work[i].slot;
        const auto* prof = policy_.profile ? policy_.profile(slot, 0) : nullptr;
        if (!prof) prof = &adaptive_.at(At(slot, 0)).profile();
        all.push_back(prof);
        max_depth = std::max(max_depth, u.depth[0]);
        if (!hit_take[i]) {
          residual.push_back(prof);
          residual_past = std::max(residual_past, u.positions);
          residual_depth = std::max(residual_depth, u.depth[0]);
        }
      }
      const auto residual_cost = verify_width_.CostModel(
          wave_c - hits, execution::VerifyWidthSelector::ContextBand(residual_past));
      if (!residual_cost.calibrated || !residual_cost.plain_calibrated) return false;
      max_depth = wave_depth_cap(max_depth, all.size());
      residual_depth = wave_depth_cap(residual_depth, residual.size());
      const bool plain = mode_.drafters[0].adaptive_verify_allow_plain;
      const auto base = verify_width_.Choose(all, wave_max_past, max_depth, plain).width;
      const auto peer = verify_width_.Choose(residual, residual_past, residual_depth, plain).width;
      if (peer == 0U || peer < base) return false;
      const auto joint = std::max(peer, static_cast<std::uint32_t>(uniform_take));
      const auto bucket = execution::VerifyBucketCosts::BucketIndex(joint);
      const double verify = verify_buckets_.EstimateMs(wave_c, wave_band, bucket,
                                                       preempt_cost.plain_ms, preempt_cost.c1);
      double draft_ms = std::max(0.0, residual_cost.c0 - residual_cost.plain_ms);
      if (!has_block) {
        const auto residual_c = wave_c - hits;
        const auto band = execution::VerifyWidthSelector::ContextBand(residual_past);
        const auto k = execution::VerifyBucketCosts::BucketIndex(peer);
        // Without a verify-only sample, charge the full per-depth slope.
        const double verify_ms = verify_buckets_.IsObserved(residual_c, band, k)
                                     ? verify_buckets_.EstimateMs(residual_c, band, k)
                                     : residual_cost.plain_ms;
        draft_ms = std::max(draft_ms, residual_cost.At(peer) - verify_ms);
      }
      double split_ms = verify + draft_ms;
      double baseline = 0.0, split = 0.0;
      std::size_t j = 0;
      for (std::size_t i = 0; i < work.size(); ++i) {
        if (!units[i].live) continue;
        const auto& profile = *all[j++];
        const auto neural = [&](std::uint32_t b) {
          return ExpectedTokensExtended(profile, execution::ProposalSource::kLearnedDrafter,
                                        std::min(b, units[i].depth[0]));
        };
        baseline += neural(base);
        if (!hit_take[i]) {
          split += neural(peer);
          continue;
        }
        const auto& hit = *history_cache[i];
        const double expected =
            expected_history_tokens(work[i].slot, uniform_take, hit.match_len, hit.source);
        split += expected;
        if (mode_.drafters[0].catch_up && !mode_.drafters[0].anchored)
          split_ms += 0.35 * std::max(0.0, preempt_cost.c0 - preempt_cost.plain_ms) * expected;
      }
      return verify > 0.0 && split * preempt_cost.At(base) > 1.05 * baseline * split_ms;
    };
    if (wave_preempted || profitable_split()) {
      for (std::size_t i = 0; i < work.size(); ++i) {
        Unit& u = units[i];
        if (!hit_take[i]) continue;
        u.history_used = true;
        u.history_source = history_cache[i]->source;
        u.history_match_len = history_cache[i]->match_len;
        u.depth.assign(drafters, 0U);
        u.ema_paused.assign(drafters, false);
        u.alternative.reset();
        const auto& given = history_cache[i]->tokens;
        const auto take = static_cast<std::ptrdiff_t>(uniform_take);
        u.proposed.insert(u.proposed.end(), given.begin(), given.begin() + take);
        if (any_history) u.history.insert(u.history.end(), given.begin(), given.begin() + take);
      }
    }
  }

  // Adaptive target verify width (execution::VerifyWidthSelector): chosen
  // BEFORE running the drafter so that width == 0 skips the drafter forward
  // pass completely (plain 1-token target decode). When width > 0 or probing,
  // the drafter runs at its trained full width and the verified target prefix
  // is trimmed post-draft to the chosen bucket, harmonizing across active wave
  // slots so verify plans/CUDA graphs stay uniform.
  std::vector<std::size_t> verify_width_units;
  std::vector<const execution::AcceptanceProfile*> verify_width_profiles;
  std::uint32_t verify_width_max_past = 0;
  std::optional<execution::VerifyWidthSelector::Selection> verify_width_sel;
  bool moe_block_confidence = false;
  if (!wave_preempted && drafters == 1 && mode_.drafters[0].adaptive_verify) {
    std::uint32_t max_allowed = 0;
    for (std::size_t i = 0; i < work.size(); ++i) {
      const Unit& u = units[i];
      if (!u.live || u.depth[0] == 0) continue;
      // A clipped anchor changes every proposal in a non-causal block.
      if (verify_width_.full_block() && u.depth[0] < mode_.drafters[0].max_depth) {
        units[i].depth[0] = 0;
        units[i].full_depth = 0;
        continue;
      }
      const std::uint32_t slot = work[i].slot;
      const execution::AcceptanceProfile* prof =
          policy_.profile ? policy_.profile(slot, 0) : &adaptive_.at(At(slot, 0)).profile();
      if (prof == nullptr) prof = &adaptive_.at(At(slot, 0)).profile();
      verify_width_units.push_back(i);
      verify_width_profiles.push_back(prof);
      verify_width_max_past = std::max(verify_width_max_past, u.positions);
      max_allowed = std::max(max_allowed, u.depth[0]);
    }
    if (!verify_width_units.empty()) {
      max_allowed = wave_depth_cap(max_allowed, verify_width_units.size());
      verify_width_sel =
          verify_width_.Choose(verify_width_profiles, verify_width_max_past, max_allowed,
                               mode_.drafters[0].adaptive_verify_allow_plain);
      for (const std::size_t i : verify_width_units) {
        units[i].verify_width_managed = true;
      }
      moe_block_confidence = live_units >= 1U && mode_.is_moe &&
                             mode_.drafters[0].shape == DrafterSpec::Shape::kBlock &&
                             static_cast<bool>(policy_.admit);
      if (verify_width_sel->width == 0U) {
        for (const std::size_t i : verify_width_units) {
          units[i].depth[0] = 0U;
          units[i].full_cut = true;
        }
      } else if (moe_block_confidence) {
        // Cap pre-draft depth to the MoE block cap (<= 5 short C1, <= 3
        // 8K_C1/C2/C4, <= 2 C3; or tighter during cold-start) so kDraft never
        // computes unused rows while policy_.admit dynamically snaps each wave
        // among {0..cap_for_wave}.
        const std::uint32_t cap_for_wave =
            std::min(max_allowed, execution::VerifyWidthSelector::MoeBlockCap(wave_c, wave_band));
        const std::uint32_t draft_cap =
            verify_width_sel->cold_start ||
                    (wave_c > 1U && !verify_width_.CostModel(wave_c, wave_band).calibrated)
                ? std::min(cap_for_wave, verify_width_sel->width)
                : cap_for_wave;
        for (const std::size_t i : verify_width_units) {
          const std::uint32_t capped = std::min(units[i].depth[0], draft_cap);
          if (capped < units[i].depth[0]) {
            units[i].depth[0] = capped;
            if (units[i].full_depth) units[i].full_depth = units[i].depth[0];
          }
        }
      } else {
        // Trim pre-draft depth for both autoregressive and block drafters so
        // kDraft never proposes/computes more rows per slot than Verify needs
        // (`1 + chosen_verify_width` for anchored block drafters).
        for (const std::size_t i : verify_width_units) {
          if (verify_width_sel->width < units[i].depth[0]) {
            units[i].depth[0] = verify_width_sel->width;
            if (units[i].full_depth) units[i].full_depth = units[i].depth[0];
          }
        }
      }
    }
  }

  // Hybrid fallback on drafter drop: if any live slot's drafter(s) yielded
  // depth == 0 (paused by ema_draft_), let history-copy supply proposals for
  // that slot if a match exists. Never hijack a wave where VerifyWidthSelector
  // explicitly chose width == 0 (plain calibration probe or plain fallback).
  if (hybrid_history && !wave_preempted && !(verify_width_sel && verify_width_sel->width == 0U)) {
    for (std::size_t i = 0; i < work.size(); ++i) {
      Unit& u = units[i];
      if (!u.live || u.history_used) continue;
      if (std::ranges::any_of(u.depth, [](std::uint32_t d) { return d > 0U; })) continue;
      const DecodeWork& w = work[i];
      const auto room =
          std::min<std::uint64_t>({w.left, target_context - u.positions, mode_.verify_rows()});
      if (room <= 1U) continue;
      std::uint32_t limit = mode_.history_depth;
      if (mode_.adaptive_history) {
        limit = ema_history_.at(w.slot).Choose();
        if (limit == 0U) {
          u.history_paused = true;
          continue;
        }
      }
      limit = std::min(limit, multi_slot_history_cap);
      if (live_units >= 2U && mode_.is_moe &&
          std::ranges::any_of(mode_.drafters, [](const DrafterSpec& d) {
            return d.shape == DrafterSpec::Shape::kBlock;
          })) {
        limit = std::min(limit, execution::VerifyWidthSelector::MoeBlockCap(
                                    static_cast<std::uint32_t>(live_units), wave_band));
      }
      const auto want = static_cast<std::uint32_t>(std::min<std::uint64_t>(limit, room - 1U));
      if (want == 0U) continue;
      HistoryProposal given;
      if (history_cache[i] && !history_cache[i]->tokens.empty() && history_want_cache[i] >= want) {
        given = std::move(*history_cache[i]);
      } else {
        given = query_history(w.slot, w.history, {}, want, 4U, 4U);
      }
      const std::size_t raw_avail = std::min<std::size_t>(given.tokens.size(), want);
      const auto take = static_cast<std::ptrdiff_t>(snap_history_take(i, raw_avail));
      if (take > 0) {
        u.history_used = true;
        u.history_source = given.source;
        u.history_match_len = given.match_len;
        u.alternative.reset();
        u.proposed.insert(u.proposed.end(), given.tokens.begin(), given.tokens.begin() + take);
        if (any_history)
          u.history.insert(u.history.end(), given.tokens.begin(), given.tokens.begin() + take);
      }
    }
  }

  // Each drafter in order: a cascade's drafter extends what the ones
  // before it proposed.
  for (std::size_t d = 0; d < drafters; ++d) {
    const DrafterSpec& spec = mode_.drafters[d];
    const bool block = spec.shape == DrafterSpec::Shape::kBlock;
    const std::uint32_t chunk = slots.layout(spec.stage).max_rows;
    std::vector<StateBorrow> borrows(work.size());  // returned as this drafter ends
    std::vector<bool> drafting(work.size(), false);
    std::uint32_t passes = 0;
    for (std::size_t i = 0; i < work.size(); ++i) {
      Unit& u = units[i];
      if (!u.live || u.depth[d] == 0) continue;
      DecodeOutcome& out = report.outcomes[i];
      u.first[d] = static_cast<std::uint32_t>(u.proposed.size());
      u.run[d] = out.drafts.size();
      out.drafts.push_back({.drafter = d, .depth = u.depth[d]});
      if (spec.borrows_target && !slots.owed(work[i].slot)) {
        auto borrowed = slots.Borrow(work[i].slot, 0);
        if (!borrowed) {
          out.drafts.back().refusal = Refusal(borrowed.error(), work[i].slot);
          continue;
        }
        borrows[i] = std::move(*borrowed);
      }

      drafting[i] = true;
      passes = std::max(passes, block ? 1U : u.depth[d]);
    }
    // Drain decode-time catch-up backlogs > 4 in canonical power-of-two
    // headless chunks ({64, 32, 16, 8, 4}) so pass 0 always enters with
    // rows in {1, 2, 3, 4} (prewarmed CUDA graph shapes). Processing the
    // largest step_rows bucket first keeps every multi-slot drain wave uniform
    // and coalesces heterogeneous backlogs as they step down.
    if (spec.catch_up && spec.shape == DrafterSpec::Shape::kAutoregressive && !spec.anchored &&
        !spec.borrows_target) {
      constexpr std::uint32_t kMaxCatchUpRowsAtPass0 = 4U;
      constexpr std::uint32_t kMaxHeadlessDrainChunk = 64U;
      const auto compute_catchup_past = [&](std::size_t i) -> std::uint32_t {
        const Unit& u = units[i];
        const DecodeWork& w = work[i];
        const auto last_0 = static_cast<std::uint32_t>(u.positions + u.proposed.size());
        std::uint32_t past = std::min(cursor_.at(At(w.slot, d)), last_0);
        if (spec.features) {
          if (const auto oldest = runner_->OldestTapFeature(w.slot, spec.stage);
              oldest && past < *oldest + 1) {
            past = std::min(*oldest + 1, last_0);
          }
        }
        if (last_0 - past + 1 > chunk) past = last_0 + 1 - chunk;
        return past;
      };
      const auto run_headless_drain = [&](std::uint32_t target_step, auto&& step_rows_for) {
        std::vector<PendingWork> drain_pending;
        std::vector<std::vector<std::int32_t>> drain_tokens;
        std::vector<std::span<const std::int32_t>> drain_histories;
        std::vector<FeatureFrom> drain_features;
        std::vector<std::size_t> drain_of;
        std::vector<std::uint32_t> drain_ends;
        drain_tokens.reserve(work.size());
        for (std::size_t i = 0; i < work.size(); ++i) {
          if (!drafting[i]) continue;
          const Unit& u = units[i];
          const DecodeWork& w = work[i];
          const auto last_0 = static_cast<std::uint32_t>(u.positions + u.proposed.size());
          const std::uint32_t past = compute_catchup_past(i);
          const std::uint32_t backlog = last_0 - past + 1U;
          const std::uint32_t step_rows = step_rows_for(backlog);
          if (step_rows != target_step) continue;
          const auto token = [&](std::uint32_t q) {
            return q <= u.positions ? w.history[q] : u.proposed[q - u.positions - 1];
          };
          std::vector<std::int32_t> in;
          in.reserve(step_rows);
          for (std::uint32_t r = 0; r < step_rows; ++r) in.push_back(token(past + r));
          const std::uint32_t feature_first = past == 0U ? 0U : past - 1U;
          drain_features.push_back(spec.features ? FeatureFrom{.kind = FeatureFrom::Kind::kTap,
                                                               .position = feature_first}
                                                 : FeatureFrom{});
          drain_histories.push_back(runner_->ReadsHistory(spec.stage)
                                        ? std::span<const std::int32_t>(u.history)
                                        : std::span<const std::int32_t>{});
          drain_tokens.push_back(std::move(in));
          drain_pending.push_back({.slot = w.slot,
                                   .stage = spec.stage,
                                   .phase = pl::Phase::kDraft,
                                   .past = past,
                                   .rows = step_rows,
                                   .outputs = 0U,
                                   .want_head = false,
                                   .greedy = false,
                                   .row_invariant = false,
                                   .alone = false});
          drain_of.push_back(i);
          drain_ends.push_back(past + step_rows);
        }
        if (drain_pending.empty()) return false;
        std::vector<SegmentWork> drain_segments;
        drain_segments.reserve(drain_tokens.size());
        for (std::size_t j = 0; j < drain_tokens.size(); ++j) {
          drain_segments.push_back({.tokens = drain_tokens[j],
                                    .bytes = {},
                                    .feature = drain_features[j],
                                    .history = drain_histories[j]});
        }
        const std::size_t drain_chunk_max =
            (spec.draft_wave_max > 0 && drain_pending.size() > spec.draft_wave_max)
                ? static_cast<std::size_t>(spec.draft_wave_max)
                : drain_pending.size();
        for (std::size_t start = 0; start < drain_pending.size(); start += drain_chunk_max) {
          const std::size_t count = std::min(drain_chunk_max, drain_pending.size() - start);
          WaveReport wave =
              RunWave(*runner_, *composer_, std::span(drain_pending).subspan(start, count),
                      std::span(drain_segments).subspan(start, count), /*advance=*/false);
          report.steps += wave.steps;
          for (std::size_t c = 0; c < count; ++c) {
            const std::size_t j = start + c;
            const std::size_t i = drain_of[j];
            Unit& u = units[i];
            DraftRun& run = report.outcomes[i].drafts[u.run[d]];
            WaveOutcome& ran = wave.outcomes[c];
            if (ran.refusal) {
              run.refusal = std::move(ran.refusal);
              drafting[i] = false;
              continue;
            }
            cursor_.at(At(work[i].slot, d)) = drain_ends[j];
            if (drain_ends[j] > u.positions) u.caught_up[d] = true;
          }
        }
        return true;
      };
      for (;;) {
        std::uint32_t target_step = 0U;
        for (std::size_t i = 0; i < work.size(); ++i) {
          if (!drafting[i]) continue;
          const Unit& u = units[i];
          const auto last_0 = static_cast<std::uint32_t>(u.positions + u.proposed.size());
          const std::uint32_t past = compute_catchup_past(i);
          const std::uint32_t backlog = last_0 - past + 1U;
          if (backlog > kMaxCatchUpRowsAtPass0) {
            const std::uint32_t step_rows =
                std::min<std::uint32_t>(kMaxHeadlessDrainChunk, std::bit_floor(backlog - 1U));
            target_step = std::max(target_step, step_rows);
          }
        }
        if (target_step == 0U) break;
        if (!run_headless_drain(target_step, [&](std::uint32_t backlog) -> std::uint32_t {
              if (backlog <= kMaxCatchUpRowsAtPass0) return 0U;
              return std::min<std::uint32_t>(kMaxHeadlessDrainChunk, std::bit_floor(backlog - 1U));
            })) {
          break;
        }
      }
      // Decouple heterogeneous multi-slot catch-up rows (in {1..4}) so pass 0
      // always runs a uniform [min_b, min_b, ...] shape instead of up to 4^4
      // mixed shapes. Equal backlogs (including the k_s == 1 fast path) and
      // solo drafting (draft_wave_max == 1) pay zero extra launches or syncs.
      for (; spec.draft_wave_max != 1U;) {
        std::size_t active_drafting = 0U;
        std::uint32_t min_b = UINT32_MAX;
        std::uint32_t max_b = 0U;
        for (std::size_t i = 0; i < work.size(); ++i) {
          if (!drafting[i]) continue;
          const Unit& u = units[i];
          const auto last_0 = static_cast<std::uint32_t>(u.positions + u.proposed.size());
          const std::uint32_t past = compute_catchup_past(i);
          const std::uint32_t backlog = last_0 - past + 1U;
          ++active_drafting;
          min_b = std::min(min_b, backlog);
          max_b = std::max(max_b, backlog);
        }
        if (active_drafting < 2U || min_b >= max_b) break;
        const std::uint32_t target_step = max_b - min_b;
        if (!run_headless_drain(target_step, [&](std::uint32_t backlog) -> std::uint32_t {
              return backlog > min_b ? backlog - min_b : 0U;
            })) {
          break;
        }
      }
    }
    bool can_chain = !runner_->coordinated() && !block && passes >= 2 && spec.device_tokens &&
                     !spec.features_dynamic && !policy_.confidence_early_stop &&
                     !DraftLogitsReadbackEnabled(*runner_) && !runner_->ReadsHistory(spec.stage);
    const auto unit_samples_draft = [&](std::size_t i) {
      return work[i].greedy && work[i].sample_drafts && spec.device_sampling &&
             work[i].sample.size() == execution::kSampleRowWords;
    };
    const auto make_draft_sample_row = [&](const DecodeWork& w, std::uint64_t position) {
      std::array<std::int32_t, execution::kSampleRowWords> row{};
      std::ranges::copy(w.sample, row.begin());
      const std::uint64_t orig_stream =
          std::uint64_t{std::bit_cast<std::uint32_t>(row[6])} |
          (std::uint64_t{std::bit_cast<std::uint32_t>(row[7])} << 32U);
      const std::uint64_t draft_stream = orig_stream ^ execution::kDraftStream;
      row[6] = std::bit_cast<std::int32_t>(static_cast<std::uint32_t>(draft_stream));
      row[7] = std::bit_cast<std::int32_t>(static_cast<std::uint32_t>(draft_stream >> 32U));
      row[execution::kSampleRowPositionWord] =
          std::bit_cast<std::int32_t>(static_cast<std::uint32_t>(position));
      row[execution::kSampleRowPositionWord + 1] =
          std::bit_cast<std::int32_t>(static_cast<std::uint32_t>(position >> 32U));
      row[10] = -1;  // forced: none
      row[11] = 0;   // score_top: none
      return row;
    };
    static const auto kGreedyDraftSampleRow =
        execution::PackSampleRow({.temperature = 0.0F}, execution::SamplingKey{});
    if (can_chain) {
      if (composer_->stages() > slots.stages()) {
        can_chain = false;
      } else {
        for (std::size_t s = 0; s < composer_->stages(); ++s) {
          if (composer_->read_align(s) != slots.read_align(s) ||
              composer_->read_buckets(s) != slots.read_buckets() ||
              composer_->context(s) != slots.context(s) ||
              composer_->frozen(s) != (s != 0 && model::ReadsFrozen(slots.layout(s)))) {
            can_chain = false;
            break;
          }
        }
      }
    }
    std::vector<std::size_t> active;
    if (can_chain) {
      for (std::size_t i = 0; i < work.size(); ++i) {
        if (!drafting[i]) continue;
        if (!work[i].greedy || (!work[i].sample.empty() && !unit_samples_draft(i)) ||
            units[i].depth[d] != passes) {
          can_chain = false;
          break;
        }
        if (spec.borrows_target && !borrows[i].held()) {
          if (!spec.anchored) {
            can_chain = false;
            break;
          }
          auto borrowed = slots.BorrowAfterOwed(work[i].slot, spec.stage, units[i].positions, 1U);
          if (!borrowed) {
            report.outcomes[i].drafts[units[i].run[d]].refusal =
                Refusal(borrowed.error(), work[i].slot);
            drafting[i] = false;
            can_chain = false;
            break;
          }
          borrows[i] = std::move(*borrowed);
        }
        active.push_back(i);
      }
      if (active.empty()) {
        can_chain = false;
      }
    }
    if (can_chain) {
      const std::size_t chunk_max = (spec.draft_wave_max > 0 && active.size() > spec.draft_wave_max)
                                        ? static_cast<std::size_t>(spec.draft_wave_max)
                                        : active.size();
      for (std::size_t start = 0; start < active.size(); start += chunk_max) {
        const std::span<const std::size_t> chunk_active =
            std::span(active).subspan(start, std::min(chunk_max, active.size() - start));
        bool chunk_can_chain = true;
        const bool chunk_any_sampled =
            std::ranges::any_of(chunk_active, [&](std::size_t i) { return unit_samples_draft(i); });
        std::vector<std::vector<std::int32_t>> pass0_tokens(chunk_active.size());
        std::vector<std::array<std::int32_t, execution::kSampleRowWords>> pass_sample_rows;
        if (chunk_any_sampled) {
          pass_sample_rows.resize(std::size_t{passes} * chunk_active.size());
        }
        std::vector<std::vector<SegmentWork>> pass_segments(passes);
        std::vector<std::vector<StepAuthorization>> pass_auth(passes);
        std::vector<pl::StepShape> pass_shapes(passes);
        std::vector<std::size_t> composed_order;
        for (std::uint32_t p = 0; p < passes && chunk_can_chain; ++p) {
          std::vector<PendingWork> pending;
          std::vector<SegmentWork> raw_work;
          pending.reserve(chunk_active.size());
          raw_work.reserve(chunk_active.size());
          for (std::size_t j = 0; j < chunk_active.size(); ++j) {
            const std::size_t i = chunk_active[j];
            const Unit& u = units[i];
            const DecodeWork& w = work[i];
            const auto last_0 = static_cast<std::uint32_t>(u.positions + u.proposed.size());
            std::uint32_t past = spec.anchored ? u.positions : last_0 + p;
            std::uint32_t rows = 1;
            std::uint32_t feature_first = past == 0 ? 0 : past - 1;
            if (p == 0) {
              const auto token = [&](std::uint32_t q) {
                return q <= u.positions ? w.history[q] : u.proposed[q - u.positions - 1];
              };
              if (!spec.anchored && spec.catch_up) {
                past = std::min(cursor_.at(At(w.slot, d)), last_0);
                if (spec.features) {
                  if (const auto oldest = runner_->OldestTapFeature(w.slot, spec.stage);
                      oldest && past < *oldest + 1)
                    past = std::min(*oldest + 1, last_0);
                }
                if (last_0 - past + 1 > chunk) past = last_0 + 1 - chunk;
                rows = last_0 - past + 1;
                feature_first = past == 0 ? 0 : past - 1;
              }
              pass0_tokens[j].clear();
              pass0_tokens[j].reserve(rows);
              if (spec.anchored) {
                pass0_tokens[j].push_back(token(last_0));
              } else {
                for (std::uint32_t r = 0; r < rows; ++r) pass0_tokens[j].push_back(token(past + r));
              }
            }
            const FeatureFrom feat = spec.features
                                         ? (p == 0 ? FeatureFrom{.kind = FeatureFrom::Kind::kTap,
                                                                 .position = feature_first}
                                                   : FeatureFrom{.kind = FeatureFrom::Kind::kCarry})
                                         : FeatureFrom{};
            std::span<const std::int32_t> seg_sample{};
            std::int32_t stash_row = -1;
            if (chunk_any_sampled) {
              auto& dst = pass_sample_rows[(std::size_t{p} * chunk_active.size()) + j];
              if (unit_samples_draft(i)) {
                const std::uint64_t draw_pos = std::uint64_t{last_0} + 1 + p;
                dst = make_draft_sample_row(w, draw_pos);
                stash_row = static_cast<std::int32_t>(u.proposed.size() + p);
              } else {
                dst = kGreedyDraftSampleRow;
              }
              seg_sample = dst;
            }
            raw_work.push_back({.tokens = p == 0 ? std::span<const std::int32_t>(pass0_tokens[j])
                                                 : std::span<const std::int32_t>{},
                                .bytes = {},
                                .feature = feat,
                                .history = {},
                                .sample = seg_sample,
                                .draft_stash_row = stash_row});
            pending.push_back({.slot = w.slot,
                               .stage = spec.stage,
                               .phase = pl::Phase::kDraft,
                               .past = past,
                               .rows = rows,
                               .outputs = 1U,
                               .want_head = true,
                               .greedy = true,
                               .sampled = chunk_any_sampled,
                               .row_invariant = false,
                               .alone = false});
          }
          const Composition composition = composer_->Compose(pending);
          if (!composition.refused.empty() || composition.steps.size() != 1 ||
              composition.steps[0].work.size() != chunk_active.size()) {
            chunk_can_chain = false;
            break;
          }
          const ComposedStep& step = composition.steps[0];
          pass_shapes[p] = step.shape;
          pass_segments[p].reserve(step.work.size());
          if (spec.borrows_target) pass_auth[p].resize(step.work.size());
          if (p == 0) {
            composed_order.reserve(step.work.size());
            for (std::size_t s = 0; s < step.work.size(); ++s) {
              const std::size_t idx = step.work[s];
              composed_order.push_back(chunk_active[idx]);
              pass_segments[p].push_back(raw_work[idx]);
              if (spec.borrows_target) {
                if (const auto borrowed = borrows[chunk_active[idx]].permit(); borrowed) {
                  auto& permit = pass_auth[p][s];
                  permit.runner_ = runner_;
                  permit.slot_ = pending[idx].slot;
                  permit.stage_ = pending[idx].stage;
                  permit.phase_ = pending[idx].phase;
                  permit.past_ = pending[idx].past;
                  permit.rows_ = pending[idx].rows;
                  permit.outputs_ = pending[idx].outputs;
                  permit.want_head_ = pending[idx].want_head;
                  permit.greedy_ = pending[idx].greedy;
                  permit.sampled_ = pending[idx].sampled;
                  permit.feature_ = raw_work[idx].feature;
                  permit.borrowed_ = borrowed;
                }
              }
            }
          } else {
            for (std::size_t s = 0; s < step.work.size(); ++s) {
              const std::size_t idx = step.work[s];
              if (chunk_active[idx] != composed_order[s]) {
                chunk_can_chain = false;
                break;
              }
              pass_segments[p].push_back(raw_work[idx]);
              if (spec.borrows_target) {
                if (const auto borrowed = borrows[chunk_active[idx]].permit(); borrowed) {
                  auto& permit = pass_auth[p][s];
                  permit.runner_ = runner_;
                  permit.slot_ = pending[idx].slot;
                  permit.stage_ = pending[idx].stage;
                  permit.phase_ = pending[idx].phase;
                  permit.past_ = pending[idx].past;
                  permit.rows_ = pending[idx].rows;
                  permit.outputs_ = pending[idx].outputs;
                  permit.want_head_ = pending[idx].want_head;
                  permit.greedy_ = pending[idx].greedy;
                  permit.sampled_ = pending[idx].sampled;
                  permit.feature_ = raw_work[idx].feature;
                  permit.borrowed_ = borrowed;
                }
              }
            }
          }
        }
        if (chunk_can_chain) {
          std::vector<ChainedDraftPass> chain_passes;
          chain_passes.reserve(passes);
          for (std::uint32_t p = 0; p < passes; ++p) {
            chain_passes.push_back({.shape = std::move(pass_shapes[p]),
                                    .work = pass_segments[p],
                                    .authorization = pass_auth[p]});
          }
          auto chained = runner_->RunChainedDraft(chain_passes);
          if (chained) {
            report.steps += chained->steps;
            const std::size_t seg_count = composed_order.size();
            for (std::uint32_t p = 0; p < passes; ++p) {
              for (std::size_t s = 0; s < seg_count; ++s) {
                const std::size_t i = composed_order[s];
                if (!drafting[i]) continue;
                Unit& u = units[i];
                DraftRun& run = report.outcomes[i].drafts[u.run[d]];
                ++run.steps;
                if (p == 0 && spec.catch_up) u.caught_up[d] = true;
                const std::size_t elem_idx = (std::size_t{p} * seg_count) + s;
                if (chunk_any_sampled && elem_idx < chained->statuses.size() &&
                    chained->statuses[elem_idx] != 0) {
                  run.refusal = Refusal(std::format("a sampled draft failed with status {}",
                                                    chained->statuses[elem_idx]),
                                        work[i].slot);
                  drafting[i] = false;
                  continue;
                }
                const std::int32_t tok = chained->tokens[elem_idx];
                const std::span<const float> conf =
                    chained->confidences.size() == chained->tokens.size()
                        ? std::span<const float>(&chained->confidences[elem_idx], 1)
                        : std::span<const float>{};
                auto proposed =
                    policy_.propose(work[i].slot, d, std::as_bytes(std::span(&tok, 1)), 1U, conf);
                if (!proposed) {
                  run.refusal = Refusal(proposed.error(), work[i].slot);
                  drafting[i] = false;
                  continue;
                }
                const auto take =
                    static_cast<std::uint32_t>(std::min<std::size_t>(proposed->size(), 1U));
                u.proposed.insert(u.proposed.end(), proposed->begin(), proposed->begin() + take);
                if (any_history)
                  u.history.insert(u.history.end(), proposed->begin(), proposed->begin() + take);
                if (unit_samples_draft(i)) u.sampled_draft_count += take;
                run.proposed += take;
                if (take < 1U) drafting[i] = false;
              }
            }
            for (const std::size_t i : composed_order) drafting[i] = false;
          } else if (!chained.error().fallback) {
            for (const std::size_t i : composed_order) {
              Unit& u = units[i];
              report.outcomes[i].drafts[u.run[d]].refusal = chained.error().refusal;
              drafting[i] = false;
            }
          }
        }
      }
    }
    for (std::uint32_t pass = 0; pass < passes; ++pass) {
      std::vector<PendingWork> pending;
      std::vector<std::vector<std::int32_t>> tokens;
      std::vector<std::span<const std::int32_t>> histories;
      std::vector<FeatureFrom> features;
      std::vector<std::array<std::int32_t, execution::kSampleRowWords>> draft_sample_rows;
      std::vector<std::int32_t> draft_stash_rows;
      std::vector<std::size_t> of;
      tokens.reserve(work.size());
      bool pass_any_sampled = false;
      if (!block && spec.device_tokens && spec.device_sampling) {
        for (std::size_t i = 0; i < work.size(); ++i) {
          if (drafting[i] && pass < units[i].depth[d] && unit_samples_draft(i)) {
            pass_any_sampled = true;
            break;
          }
        }
      }
      if (pass_any_sampled) {
        draft_sample_rows.reserve(work.size());
        draft_stash_rows.reserve(work.size());
      }
      for (std::size_t i = 0; i < work.size(); ++i) {
        Unit& u = units[i];
        if (!drafting[i] || pass >= (block ? 1U : u.depth[d])) continue;
        const DecodeWork& w = work[i];
        // The token at position q: the history's, then the proposals'.
        const auto token = [&](std::uint32_t q) {
          return q <= u.positions ? w.history[q] : u.proposed[q - u.positions - 1];
        };
        const auto last = static_cast<std::uint32_t>(u.positions + u.proposed.size());
        // An anchored pass stays at the committed positions.
        std::uint32_t past = spec.anchored ? u.positions : last;
        std::uint32_t rows = block ? u.depth[d] + (spec.anchor_row ? 1U : 0U) : 1;
        std::uint32_t token_first = past;
        std::uint32_t feature_first = past == 0 ? 0 : past - 1;
        if (!block && pass == 0 && spec.catch_up) {
          // Its catch-up: from where its state stops being the committed
          // tokens', through the last token known. One that fell further
          // behind than its chunk bound (an alternative not chosen for some
          // units) catches up its last chunk's rows: its older rows stay
          // stale, which costs acceptance, never what the verify keeps.
          past = std::min(cursor_.at(At(w.slot, d)), last);
          // A plain step since its last verify (a forced or certain span, a
          // plain wave) committed rows its cursor never followed: it catches
          // up those the target's tap still holds, from the oldest held
          // feature; older rows stay stale, which, as below, costs
          // acceptance only.
          if (spec.features) {
            if (const auto oldest = runner_->OldestTapFeature(w.slot, spec.stage);
                oldest && past < *oldest + 1)
              past = std::min(*oldest + 1, last);
          }
          if (last - past + 1 > chunk) past = last + 1 - chunk;
          rows = last - past + 1;
          token_first = past;
          feature_first = past == 0 ? 0 : past - 1;
        }
        if (spec.borrows_target && pass == 0 && !borrows[i].held()) {
          // Coordinates are now concrete for this reader. A guard reserves
          // the exact accepted prefix without publishing a frozen view.
          auto borrowed = slots.BorrowAfterOwed(w.slot, spec.stage, past, rows);
          if (!borrowed) {
            report.outcomes[i].drafts[u.run[d]].refusal = Refusal(borrowed.error(), w.slot);
            drafting[i] = false;
            continue;
          }
          borrows[i] = std::move(*borrowed);
        }
        std::vector<std::int32_t> in;
        if (block) {
          in.assign(rows, spec.fill);
          in.front() = token(last);
        } else if (spec.anchored) {
          in.push_back(token(last));
        } else {
          for (std::uint32_t r = 0; r < rows; ++r) in.push_back(token(token_first + r));
        }
        // Its features: the target's before its rows on the unit's first
        // pass, then its own last pass's.
        if (spec.features) {
          features.push_back(
              pass == 0 ? FeatureFrom{.kind = FeatureFrom::Kind::kTap, .position = feature_first}
                        : FeatureFrom{.kind = FeatureFrom::Kind::kCarry});
        } else {
          features.emplace_back();
        }
        histories.push_back(runner_->ReadsHistory(spec.stage)
                                ? std::span<const std::int32_t>(u.history)
                                : std::span<const std::int32_t>{});
        tokens.push_back(std::move(in));
        if (pass_any_sampled) {
          if (unit_samples_draft(i)) {
            draft_sample_rows.push_back(make_draft_sample_row(w, std::uint64_t{last} + 1));
            draft_stash_rows.push_back(static_cast<std::int32_t>(u.proposed.size()));
          } else {
            draft_sample_rows.push_back(kGreedyDraftSampleRow);
            draft_stash_rows.push_back(-1);
          }
        }
        pending.push_back({.slot = w.slot,
                           .stage = spec.stage,
                           .phase = pl::Phase::kDraft,
                           .past = past,
                           .rows = rows,
                           .outputs = block ? u.depth[d] : 1U,
                           .want_head = true,
                           .greedy = spec.device_tokens,
                           .sampled = pass_any_sampled,
                           .row_invariant = false,
                           .alone = false});
        of.push_back(i);
      }
      if (pending.empty()) break;
      std::vector<SegmentWork> segments;
      segments.reserve(tokens.size());
      for (std::size_t j = 0; j < tokens.size(); ++j) {
        segments.push_back({.tokens = tokens[j],
                            .bytes = {},
                            .feature = features[j],
                            .history = histories[j],
                            .sample = pass_any_sampled
                                          ? std::span<const std::int32_t>(draft_sample_rows[j])
                                          : std::span<const std::int32_t>{},
                            .draft_stash_row = pass_any_sampled ? draft_stash_rows[j] : -1});
      }
      std::vector<StepAuthorization> authorization(pending.size());
      for (std::size_t j = 0; j < pending.size(); ++j) {
        const auto borrowed = borrows[of[j]].permit();
        if (borrowed) {
          auto& permit = authorization[j];
          permit.runner_ = runner_;
          permit.slot_ = pending[j].slot;
          permit.stage_ = pending[j].stage;
          permit.phase_ = pending[j].phase;
          permit.past_ = pending[j].past;
          permit.rows_ = pending[j].rows;
          permit.outputs_ = pending[j].outputs;
          permit.want_head_ = pending[j].want_head;
          permit.greedy_ = pending[j].greedy;
          permit.sampled_ = pending[j].sampled;
          permit.feature_ = segments[j].feature;
          permit.borrowed_ = borrowed;
        }
      }
      const std::size_t chunk_max =
          (spec.draft_wave_max > 0 && pending.size() > spec.draft_wave_max)
              ? static_cast<std::size_t>(spec.draft_wave_max)
              : pending.size();
      for (std::size_t start = 0; start < pending.size(); start += chunk_max) {
        const std::size_t count = std::min(chunk_max, pending.size() - start);
        WaveReport wave = RunWave(*runner_, *composer_, std::span(pending).subspan(start, count),
                                  std::span(segments).subspan(start, count), /*advance=*/false, {},
                                  std::span(authorization).subspan(start, count));
        report.steps += wave.steps;
        for (std::size_t c = 0; c < count; ++c) {
          const std::size_t j = start + c;
          const std::size_t i = of[j];
          Unit& u = units[i];
          DraftRun& run = report.outcomes[i].drafts[u.run[d]];
          WaveOutcome& ran = wave.outcomes[c];
          if (ran.refusal) {
            run.refusal = std::move(ran.refusal);
            drafting[i] = false;
            continue;
          }
          ++run.steps;
          if (pass == 0 && !block && spec.catch_up) {
            u.caught_up[d] = true;
          }
          const std::uint32_t want = block ? u.depth[d] : 1;
          // The step's confidence rows, typed (never found by the outputs' size).
          std::span<const float> confidences;
          if (!ran.confidence.empty()) {
            if (ran.confidence.size() % sizeof(float) != 0 ||
                reinterpret_cast<std::uintptr_t>(ran.confidence.data()) % alignof(float) != 0) {
              run.refusal = Refusal("a draft's confidence rows are not F32 rows", work[i].slot);
              drafting[i] = false;
              continue;
            }
            confidences = std::span(reinterpret_cast<const float*>(ran.confidence.data()),
                                    ran.confidence.size() / sizeof(float));
          }
          std::span<const std::byte> propose_bytes = ran.outputs;
          std::int32_t sampled_tok = 0;
          if (pending[j].sampled) {
            constexpr std::size_t kRecBytes = execution::kSampleRecordWords * sizeof(std::int32_t);
            if (ran.outputs.size() < kRecBytes) {
              run.refusal = Refusal("a sampled draft returned no complete record", work[i].slot);
              drafting[i] = false;
              continue;
            }
            std::int32_t status = 0;
            std::memcpy(&sampled_tok, ran.outputs.data(), sizeof(sampled_tok));
            std::memcpy(&status, ran.outputs.data() + sizeof(sampled_tok), sizeof(status));
            if (status != 0) {
              run.refusal = Refusal(std::format("a sampled draft failed with status {}", status),
                                    work[i].slot);
              drafting[i] = false;
              continue;
            }
            propose_bytes = std::as_bytes(std::span(&sampled_tok, 1));
          }
          auto proposed = policy_.propose(work[i].slot, d, propose_bytes, want, confidences);
          if (!proposed) {
            run.refusal = Refusal(proposed.error(), work[i].slot);
            drafting[i] = false;
            continue;
          }
          const auto take =
              static_cast<std::uint32_t>(std::min<std::size_t>(proposed->size(), want));
          u.proposed.insert(u.proposed.end(), proposed->begin(), proposed->begin() + take);
          if (any_history)
            u.history.insert(u.history.end(), proposed->begin(), proposed->begin() + take);
          if (pending[j].sampled && unit_samples_draft(i)) u.sampled_draft_count += take;
          run.proposed += take;
          if (take < want || block) drafting[i] = false;
        }
      }
    }
    // Keep cascaded drafter cursors bounded to committed target positions so
    // an early verify/sample refusal cannot leak uncommitted drain progress.
    for (std::size_t i = 0; i < work.size(); ++i) {
      if (units[i].live && cursor_.at(At(work[i].slot, d)) > units[i].positions) {
        cursor_.at(At(work[i].slot, d)) = units[i].positions;
      }
    }
  }

  // The wave's admission: the policy may verify fewer of each unit's
  // proposals (a prefix of them).
  if (policy_.admit) {
    std::vector<std::uint32_t> admit_slots;
    std::vector<std::uint32_t> keep;
    std::vector<std::size_t> admit_of;
    admit_slots.reserve(work.size());
    keep.reserve(work.size());
    admit_of.reserve(work.size());
    for (std::size_t i = 0; i < work.size(); ++i) {
      if (!units[i].live || units[i].history_used || units[i].proposed.empty()) continue;
      admit_slots.push_back(work[i].slot);
      keep.push_back(static_cast<std::uint32_t>(units[i].proposed.size()));
      admit_of.push_back(i);
    }
    if (!admit_slots.empty()) policy_.admit(admit_slots, keep, wave_c, wave_band);
    for (std::size_t j = 0; j < admit_of.size(); ++j) {
      Unit& u = units[admit_of[j]];
      if (keep[j] >= u.proposed.size()) continue;
      const std::size_t cut = u.proposed.size() - keep[j];
      u.proposed.resize(keep[j]);
      if (policy_.trim_drafts) policy_.trim_drafts(work[admit_of[j]].slot, keep[j]);
      u.sampled_draft_count = std::min(u.sampled_draft_count, static_cast<std::uint32_t>(keep[j]));
      if (any_history) u.history.resize(u.history.size() - cut);
      u.full.assign(u.full.size(), false);
    }
  }

  // Post-draft verify prefix truncation for adaptive_verify: when the drafter
  // ran (width > 0 or probing), trim proposals to the chosen verify bucket,
  // unless MoE parallel-block confidence budgeting already snapped the verify
  // width from live per-token confidences.
  if (verify_width_sel && verify_width_sel->width > 0U && !moe_block_confidence) {
    for (const std::size_t i : verify_width_units) {
      Unit& u = units[i];
      if (verify_width_sel->width < u.proposed.size()) {
        const std::size_t cut = u.proposed.size() - verify_width_sel->width;
        u.proposed.resize(verify_width_sel->width);
        u.sampled_draft_count = std::min(u.sampled_draft_count, verify_width_sel->width);
        if (any_history) u.history.resize(u.history.size() - cut);
        if (policy_.trim_drafts) policy_.trim_drafts(work[i].slot, u.proposed.size());
      }
    }
  }

  // Record each slot's neural-drafted proposal count before any post-drafter
  // suffix chaining so post-verify accounting stays strictly isolated.
  for (Unit& u : units) {
    if (!u.live) continue;
    u.drafted_count = u.history_used ? 0U : static_cast<std::uint32_t>(u.proposed.size());
  }

  // Post-Drafter Suffix Chaining ("confirmed-trajectory tail extension"):
  // when a neural drafter produced K tokens and verify budget remains, query
  // history using `[..., anchor, d_1, ..., d_K]` without mutating the index.
  // K is the admitted neural prefix, even when the selector trimmed it.
  if (hybrid_history && !wave_preempted && policy_.history_propose_match) {
    double fb_plain = 0.0;
    double fb_c1 = 0.0;
    double t_drafter = 0.25 * verify_buckets_.EstimateMs(wave_c, wave_band, 0U);
    if (drafters == 1 && mode_.drafters[0].adaptive_verify) {
      const auto lc = verify_width_.CostModel(wave_c, wave_band);
      if (lc.plain_ms > 0.0 && lc.c0 > 0.0) {
        fb_plain = lc.plain_ms;
        fb_c1 = lc.c1;
        t_drafter = std::max(0.0, lc.c0 - lc.plain_ms);
      }
    }
    const auto prefix_survival = [&](std::uint32_t slot, std::size_t base_k) -> double {
      const execution::AcceptanceProfile* prof = nullptr;
      if (drafters == 1) {
        prof = policy_.profile ? policy_.profile(slot, 0) : &adaptive_.at(At(slot, 0)).profile();
        if (prof == nullptr) prof = &adaptive_.at(At(slot, 0)).profile();
      }
      double surv = 1.0;
      if (prof != nullptr && prof->Steps(execution::ProposalSource::kLearnedDrafter) >= 1U) {
        for (std::size_t d = 1U; d <= base_k; ++d) {
          surv *= prof->Conditional(execution::ProposalSource::kLearnedDrafter,
                                    std::min(d, execution::AcceptanceProfile::kMaxDepth));
        }
      } else {
        constexpr double kDrafterPriorP = 0.75;
        for (std::size_t d = 1U; d <= base_k; ++d) surv *= kDrafterPriorP;
      }
      return surv;
    };
    const auto neural_tokens = [&](std::uint32_t slot, std::size_t count) {
      const auto* profile = drafters == 1 && policy_.profile ? policy_.profile(slot, 0) : nullptr;
      if (!profile && drafters == 1) profile = &adaptive_.at(At(slot, 0)).profile();
      if (profile && profile->Steps(execution::ProposalSource::kLearnedDrafter))
        return ExpectedTokensExtended(*profile, execution::ProposalSource::kLearnedDrafter, count);
      double total = 1.0, survival = 1.0;
      for (std::size_t d = 0; d < count; ++d) {
        survival *= 0.75;
        total += survival;
      }
      return total;
    };
    const auto chain_rate_gain = [&](std::uint32_t slot, std::size_t orig_k, std::size_t base_k,
                                     std::size_t chain_take, std::size_t match_len,
                                     execution::ProposalSource source) -> double {
      if (mode_.adaptive_history && slot < history_profile_.size() &&
          history_profile_[slot].Steps(source) >= 2U &&
          history_profile_[slot].Conditional(source, 1U) < 0.50) {
        return 0.0;
      }
      const double surv = prefix_survival(slot, base_k);
      if (surv < 0.40) return 0.0;
      // Padding a peer to a wider verify shape adds cost but no tokens.
      // Include any tails already selected for earlier owners in both arms.
      double peers = 0.0;
      std::size_t widest = 0;
      for (std::size_t i = 0; i < work.size(); ++i) {
        const auto& peer = units[i];
        const auto id = work[i].slot;
        if (!peer.live || id == slot) continue;
        widest = std::max(widest, peer.proposed.size());
        if (peer.history_used) {
          peers += expected_history_tokens(id, peer.proposed.size(), peer.history_match_len,
                                           peer.history_source);
        } else {
          peers += neural_tokens(id, peer.drafted_count);
          if (peer.chained_count)
            peers += prefix_survival(id, peer.drafted_count) *
                     (expected_history_tokens(id, peer.chained_count, peer.history_match_len,
                                              peer.chained_source) -
                      1.0);
        }
      }
      const auto cost = [&](std::size_t depth) {
        const auto k = execution::VerifyBucketCosts::BucketIndex(
            static_cast<std::uint32_t>(std::max(widest, depth)));
        return t_drafter + verify_buckets_.EstimateMs(wave_c, wave_band, k, fb_plain, fb_c1);
      };
      const double c_base = cost(orig_k), c_chain = cost(base_k + chain_take);
      if (c_base <= 0.0 || c_chain <= 0.0) return 0.0;
      const double bonus = expected_history_tokens(slot, chain_take, match_len, source) - 1.0;
      const double base_rate = (peers + neural_tokens(slot, orig_k)) / c_base;
      const double chain_rate = (peers + neural_tokens(slot, base_k) + surv * bonus) / c_chain;
      return (chain_rate > 1.03 * base_rate) ? chain_rate : 0.0;
    };
    const auto all_history_sources_cold = [&](std::uint32_t slot) -> bool {
      if (!mode_.adaptive_history || slot >= history_profile_.size()) return false;
      const auto& hp = history_profile_[slot];
      const bool own_cold = hp.Steps(execution::ProposalSource::kHistoryCopy) >= 2U &&
                            hp.Conditional(execution::ProposalSource::kHistoryCopy, 1U) < 0.50;
      const bool cross_cold = hp.Steps(execution::ProposalSource::kCrossHistory) >= 2U &&
                              hp.Conditional(execution::ProposalSource::kCrossHistory, 1U) < 0.50;
      return own_cold && cross_cold;
    };
    for (std::size_t i = 0; i < work.size(); ++i) {
      Unit& u = units[i];
      if (!u.live || u.history_used || u.proposed.empty()) continue;
      const DecodeWork& w = work[i];
      if (all_history_sources_cold(w.slot)) continue;
      std::uint32_t limit = mode_.history_depth;
      if (mode_.adaptive_history) {
        limit = ema_history_.at(w.slot).Choose();
        if (limit == 0U) {
          u.history_paused = true;
          continue;
        }
      }
      limit = std::min(limit, multi_slot_history_cap);
      const auto room = std::min<std::uint64_t>(
          {w.left, target_context - u.positions, multi_slot_setup_verify_rows});
      std::uint32_t verify_budget = room > 1U ? static_cast<std::uint32_t>(room - 1U) : 0U;
      if (mode_.is_moe && has_block && wave_c >= 2U)
        verify_budget =
            std::min(verify_budget, execution::VerifyWidthSelector::MoeBlockCap(wave_c, wave_band));
      bool chained_applied = false;
      if (u.proposed.size() < verify_budget && prefix_survival(w.slot, u.proposed.size()) >= 0.40) {
        const std::uint32_t remaining = std::min<std::uint32_t>(
            verify_budget - static_cast<std::uint32_t>(u.proposed.size()), limit);
        if (remaining > 0U) {
          const bool high_acc = drafter_high_acceptance(w.slot, u.proposed.size());
          const std::size_t min_chain_base = high_acc ? 12U : (wave_band >= 2U ? 8U : 6U);
          const std::size_t min_chain_match_len =
              std::max<std::size_t>(min_chain_base, u.proposed.size() + 3U);
          auto chained = policy_.history_propose_match(w.slot, w.history, u.proposed, remaining,
                                                       min_chain_match_len, min_chain_match_len);
          if (!chained.tokens.empty() && chained.match_len >= min_chain_match_len) {
            const std::size_t raw_take = std::min<std::size_t>(chained.tokens.size(), remaining);
            const std::size_t max_total = u.proposed.size() + raw_take;
            // Pick the argmax profitable canonical bucket for the chained total.
            std::size_t best_take = 0U;
            double best_rate = 0.0;
            for (std::size_t k = 1U; k <= execution::VerifyBucketCosts::kBuckets; ++k) {
              const std::size_t cand_total = std::min(
                  max_total, std::size_t{execution::VerifyBucketCosts::kBucketDrafts[k - 1U]});
              const std::size_t snapped_total = SnapHistoryDrafts(cand_total);
              if (snapped_total <= u.proposed.size()) continue;
              const std::size_t cand_take = snapped_total - u.proposed.size();
              if (cand_take < 2U) continue;
              const double rate = chain_rate_gain(w.slot, u.proposed.size(), u.proposed.size(),
                                                  cand_take, chained.match_len, chained.source);
              if (rate > best_rate) {
                best_rate = rate;
                best_take = cand_take;
              }
            }
            if (best_take >= 2U) {
              u.proposed.insert(u.proposed.end(), chained.tokens.begin(),
                                chained.tokens.begin() + static_cast<std::ptrdiff_t>(best_take));
              if (any_history) {
                u.history.insert(u.history.end(), chained.tokens.begin(),
                                 chained.tokens.begin() + static_cast<std::ptrdiff_t>(best_take));
              }
              u.chained_count = static_cast<std::uint32_t>(best_take);
              u.chained_source = chained.source;
              u.history_match_len = chained.match_len;
              chained_applied = true;
            }
          }
        }
      }
      constexpr std::size_t kPrefix = 3U;
      constexpr std::size_t kRollbackTargetTotal = 15U;
      if (!chained_applied && u.proposed.size() >= 4U && w.greedy && w.sample.empty() &&
          verify_budget >= kRollbackTargetTotal && verify_budget > u.proposed.size() &&
          prefix_survival(w.slot, kPrefix) >= 0.40) {
        const std::size_t orig_k = u.proposed.size();
        const std::uint32_t prefix_remaining =
            std::min<std::uint32_t>(verify_budget - static_cast<std::uint32_t>(kPrefix), limit);
        if (kPrefix + prefix_remaining >= kRollbackTargetTotal &&
            kPrefix + prefix_remaining > orig_k) {
          const std::size_t min_rollback_match = drafter_high_acceptance(w.slot, orig_k) ? 12U : 8U;
          auto prefix_chained = policy_.history_propose_match(
              w.slot, w.history, std::span<const std::int32_t>(u.proposed).first(kPrefix),
              prefix_remaining, min_rollback_match, min_rollback_match);
          if (!prefix_chained.tokens.empty() && prefix_chained.match_len >= min_rollback_match) {
            std::size_t take =
                std::min<std::size_t>(prefix_chained.tokens.size(), prefix_remaining);
            if (kPrefix + take >= kRollbackTargetTotal) {
              take = kRollbackTargetTotal - kPrefix;
              if (chain_rate_gain(w.slot, orig_k, kPrefix, take, prefix_chained.match_len,
                                  prefix_chained.source) > 0.0) {
                const std::size_t cut = orig_k - kPrefix;
                u.proposed.resize(kPrefix);
                u.sampled_draft_count =
                    std::min(u.sampled_draft_count, static_cast<std::uint32_t>(kPrefix));
                if (any_history) u.history.resize(u.history.size() - cut);
                u.drafted_count = static_cast<std::uint32_t>(kPrefix);
                if (policy_.trim_drafts) policy_.trim_drafts(w.slot, kPrefix);
                u.proposed.insert(
                    u.proposed.end(), prefix_chained.tokens.begin(),
                    prefix_chained.tokens.begin() + static_cast<std::ptrdiff_t>(take));
                if (any_history) {
                  u.history.insert(
                      u.history.end(), prefix_chained.tokens.begin(),
                      prefix_chained.tokens.begin() + static_cast<std::ptrdiff_t>(take));
                }
                u.chained_count = static_cast<std::uint32_t>(take);
                u.chained_source = prefix_chained.source;
                u.history_match_len = prefix_chained.match_len;
              }
            }
          }
        }
      }
    }
  }

  // One verify of every slot's anchor and proposals.
  const bool hybrid_any_history =
      hybrid_history && live_units > 1U && std::ranges::any_of(units, [](const Unit& u) {
        return u.live && (u.history_used || u.chained_count > 0U);
      });
  // Precompute the wave's uniform power-of-two fill width for multi-slot greedy
  // waves (drafterless or hybrid history at C >= 2) so slots pad to one uniform
  // shape instead of creating mixed per-slot compositions.
  std::uint64_t wave_fill_width = 1U;
  if (live_units > 1U && (drafters == 0 || (hybrid_any_history && !mode_.row_invariant))) {
    std::uint64_t max_live_rows = 1U;
    for (std::size_t i = 0; i < work.size(); ++i) {
      const Unit& u = units[i];
      if (!u.live) continue;
      const std::size_t c =
          std::min<std::size_t>(u.proposed.size(), target_context - u.positions - 1U);
      max_live_rows = std::max<std::uint64_t>(max_live_rows, 1U + c);
    }
    if (max_live_rows > 1U) {
      if (drafters == 0) {
        const std::uint64_t max_cap =
            live_units >= 4U ? std::min<std::uint64_t>(multi_slot_setup_verify_rows, 4U)
                             : std::min<std::uint64_t>(multi_slot_setup_verify_rows, 8U);
        const std::uint64_t min_cap = std::min<std::uint64_t>(max_cap, 4U);
        wave_fill_width = std::clamp<std::uint64_t>(std::bit_ceil(max_live_rows), min_cap, max_cap);
      } else {
        wave_fill_width =
            std::min<std::uint64_t>(std::bit_ceil(max_live_rows), multi_slot_setup_verify_rows);
      }
    }
  }
  std::vector<PendingWork> pending;
  std::vector<std::vector<std::int32_t>> verified;
  // A sampled verify's rows' parameters and keys (DecodeWork::sample),
  // which outlive the wave.
  std::vector<std::vector<std::int32_t>> sample_rows;
  std::vector<std::vector<std::int32_t>> verify_drafts;
  std::vector<std::span<const std::int32_t>> histories;
  std::vector<std::size_t> of;
  pending.reserve(work.size());
  verified.reserve(work.size());
  sample_rows.reserve(work.size());
  verify_drafts.reserve(work.size());
  histories.reserve(work.size());
  of.reserve(work.size());
  const bool full_block_verify = drafters == 1 && mode_.drafters[0].draft_before_limit;
  for (std::size_t i = 0; i < work.size(); ++i) {
    Unit& u = units[i];
    if (!u.live) continue;
    auto count =
        (full_block_verify && std::uint64_t{u.positions} + 1 + u.proposed.size() <= target_context)
            ? u.proposed.size()
            : std::min<std::size_t>(u.proposed.size(),
                                    std::min(work[i].left, target_context - u.positions) - 1U);
    // D-092's exact verify reads, in every row, the cells its one-row
    // decode step reads: it ends before its rows would cross a read class.
    // A chunked ring's chunk read is a read class too (ChunkReadClass).
    const auto read_class = [&](std::uint64_t rows) {
      const std::uint64_t end = std::uint64_t{u.positions} + rows;
      return std::pair{
          execution::ReadCellsFor(end, slots.read_align(0), slots.read_buckets(), target_context),
          model::ChunkReadClass(slots.layout(0), u.positions, rows, slots.read_align(0))};
    };
    if (mode_.row_invariant) {
      while (count > 0 && read_class(1 + count) != read_class(1)) --count;
      if (u.history_used) {
        const bool moe_block_exact =
            mode_.is_moe && has_block &&
            count <= execution::VerifyWidthSelector::MoeBlockCap(
                         static_cast<std::uint32_t>(live_units), wave_band);
        if (!moe_block_exact) count = SnapHistoryDrafts(count);
      } else if (u.chained_count > 0 && count > u.drafted_count) {
        count = std::max<std::size_t>(u.drafted_count, SnapHistoryDrafts(count));
      }
    }
    std::vector<std::int32_t> rows = {work[i].history.back()};
    rows.insert(rows.end(), u.proposed.begin(),
                u.proposed.begin() + static_cast<std::ptrdiff_t>(count));
    report.outcomes[i].proposed.assign(u.proposed.begin(),
                                       u.proposed.begin() + static_cast<std::ptrdiff_t>(count));
    report.outcomes[i].history_proposed = u.history_used && count > 0;
    report.outcomes[i].history_chained = (u.chained_count > 0 && count > u.drafted_count)
                                             ? static_cast<std::uint32_t>(count - u.drafted_count)
                                             : 0U;
    if (work[i].fill_verify && work[i].greedy && drafters == 0 && live_units > 1) {
      // Up to 8,192 past positions, pad every live slot to the wave's actual
      // power-of-two width (`wave_fill_width`, clamped to `mode_.verify_rows()`)
      // so the wave shares one uniform shape without inflating to 16 rows when
      // slots only proposed <= 3 or <= 7 drafts. Beyond 8,192 past positions,
      // pad each slot to the next power of two of its own rows.
      constexpr std::uint64_t kFullFillPast = 8192;
      const std::uint64_t width = u.positions <= kFullFillPast
                                      ? wave_fill_width
                                      : std::bit_ceil(std::uint64_t{rows.size()});
      auto fill = std::min<std::uint64_t>(
          {width, target_context - u.positions, multi_slot_setup_verify_rows});
      // Exact verify: filler rows must not take the composition across the
      // read class its real rows stopped before (the real rows' cells would
      // change), so the fill stops there too.
      if (mode_.row_invariant)
        while (fill > rows.size() && read_class(fill) != read_class(1)) --fill;
      if (rows.size() > fill) {
        rows.resize(fill);
        if (report.outcomes[i].proposed.size() + 1U > fill) {
          report.outcomes[i].proposed.resize(fill > 0U ? fill - 1U : 0U);
        }
      }
      if (fill > rows.size()) {
        while (rows.size() < fill) rows.push_back(rows.back());
        if (target_history) u.slot_padded = true;
      }
    } else if (hybrid_any_history && work[i].greedy && !mode_.row_invariant) {
      // At C >= 2, pad hybrid waves to the wave's single uniform power-of-two
      // width (`wave_fill_width`, clamped to `multi_slot_setup_verify_rows` and
      // each slot's remaining context) so C2/C3/C4 waves reuse prewarmed
      // uniform CUDA graphs instead of mixed per-slot compositions.
      const std::uint64_t target_width = wave_fill_width;
      const auto fill = std::min<std::uint64_t>(
          {target_width, target_context - u.positions, multi_slot_setup_verify_rows});
      if (fill > rows.size()) {
        while (rows.size() < fill) rows.push_back(rows.back());
        u.slot_padded = true;
      }
    } else if (live_units == 1U && (u.history_used || u.chained_count > 0U) &&
               !mode_.row_invariant && work[i].greedy) {
      // At C == 1, pad greedy history/chained verify up to the next canonical
      // power-of-two width ({4, 8, 16}) within context and verify_rows bounds
      // so C == 1 never emits non-canonical rows = 5..15.
      const std::uint64_t target_width =
          rows.size() > 2U ? std::max<std::uint64_t>(4U, std::bit_ceil(std::uint64_t{rows.size()}))
                           : std::uint64_t{rows.size()};
      const auto fill = std::min<std::uint64_t>(
          {target_width, target_context - u.positions, mode_.verify_rows()});
      if (fill > rows.size()) {
        while (rows.size() < fill) rows.push_back(rows.back());
        u.slot_padded = true;
      }
    } else if (u.history_used && can_pad_16(i, count)) {
      // Pad greedy 10..14 history drafts (11..15 rows) up to the prewarmed
      // canonical 16-row verify graph, slicing judge_limit back to 1 + count.
      while (rows.size() < 16U) rows.push_back(rows.back());
      u.history_padded = true;
    }
    // A sampled verify (SampSpec): each row's draw keyed at the position it
    // generates, as plain decode keys that position's, so a point-mass draft
    // is kept exactly when the target's own draw there is that token.
    if (!work[i].sample.empty() &&
        (!work[i].greedy || work[i].sample.size() != execution::kSampleRowWords)) {
      report.outcomes[i].refusal =
          Refusal("a sampled verify takes one row of sampling parameters", work[i].slot);
      continue;
    }
    const bool sampled = !work[i].sample.empty();
    const bool use_gpu_sampled_verify =
        sampled && work[i].sample_drafts &&
        std::ranges::any_of(mode_.drafters, [](const DrafterSpec& spec) {
          return spec.device_sampling && spec.shape == DrafterSpec::Shape::kAutoregressive;
        });
    sample_rows.emplace_back();
    if (sampled) {
      auto& words = sample_rows.back();
      words.reserve(rows.size() * execution::kSampleRowWords);
      for (std::size_t r = 0; r < rows.size(); ++r) {
        const std::uint64_t position = std::uint64_t{u.positions} + 1 + r;
        words.insert(words.end(), work[i].sample.begin(), work[i].sample.end());
        const std::size_t at = words.size() - execution::kSampleRowWords;
        words[at + execution::kSampleRowPositionWord] =
            std::bit_cast<std::int32_t>(static_cast<std::uint32_t>(position));
        words[at + execution::kSampleRowPositionWord + 1] =
            std::bit_cast<std::int32_t>(static_cast<std::uint32_t>(position >> 32U));
      }
    }
    verify_drafts.emplace_back();
    if (use_gpu_sampled_verify && rows.size() > 1U + count) {
      auto& drafts = verify_drafts.back();
      drafts.reserve(rows.size());
      for (std::size_t r = 0; r < rows.size(); ++r) {
        drafts.push_back(r < count ? rows[r + 1] : -1);
      }
    }
    const std::uint32_t neural_rows =
        use_gpu_sampled_verify
            ? std::min<std::uint32_t>(u.sampled_draft_count, static_cast<std::uint32_t>(count))
            : 0U;
    pending.push_back({.slot = work[i].slot,
                       .stage = 0,
                       .phase = pl::Phase::kVerify,
                       .past = u.positions,
                       .rows = static_cast<std::uint32_t>(rows.size()),
                       .outputs = static_cast<std::uint32_t>(rows.size()),
                       .want_head = true,
                       .greedy = work[i].greedy,
                       .sampled = sampled && !use_gpu_sampled_verify,
                       // A solo one-row verify is the decode step's own shape:
                       // its ordinary plan computes what decode computes, and
                       // stays `.alone` so mixed-wave verify_runner never joins
                       // it with a prefill or non-row-invariant decode (D-092).
                       // A multi-owner or multi-row exact verify stays
                       // row-invariant so peers batch into one step (up to 32 rows).
                       .row_invariant = mode_.row_invariant && (rows.size() > 1 || live_units > 1),
                       .alone = mode_.row_invariant && !(rows.size() > 1 || live_units > 1)});
    if (target_history) {
      u.history.assign(work[i].history.begin(), work[i].history.end());
      if (rows.size() > 1U) u.history.insert(u.history.end(), rows.begin() + 1, rows.end());
    }
    histories.push_back(target_history ? std::span<const std::int32_t>(u.history)
                                       : std::span<const std::int32_t>{});
    verified.push_back(std::move(rows));
    of.push_back(i);
    // Keep neural_rows/use_gpu_sampled_verify synchronized on `u` for SegmentWork.
    u.sampled_draft_count = neural_rows;
  }
  std::vector<SegmentWork> segments;
  segments.reserve(verified.size());
  for (std::size_t i = 0; i < verified.size(); ++i) {
    const std::size_t wi = of[i];
    const bool use_gpu_sampled_verify =
        !work[wi].sample.empty() && work[wi].sample_drafts &&
        std::ranges::any_of(mode_.drafters, [](const DrafterSpec& spec) {
          return spec.device_sampling && spec.shape == DrafterSpec::Shape::kAutoregressive;
        });
    segments.push_back(
        {.tokens = verified[i],
         .bytes = {},
         .history = histories[i],
         .rotary = work[wi].rotary,
         .sample = sample_rows[i],
         .sampled_verify = use_gpu_sampled_verify,
         .sampled_verify_drafts = verify_drafts[i],
         .sampled_verify_neural_rows = use_gpu_sampled_verify ? units[wi].sampled_draft_count : 0U,
         .sampled_verify_vocab = use_gpu_sampled_verify ? work[wi].choice_vocabulary : 0U});
  }
  // When VerifyWidthSelector chose width == 0 and every live unit has zero
  // proposals (no history fallback fired), run Stage 0 in Phase::kDecode with
  // advance = true rather than Phase::kVerify + Phase::kCommit.
  const bool plain_decode_wave =
      verify_width_sel.has_value() && verify_width_sel->width == 0U &&
      mode_.drafters[0].adaptive_verify_allow_plain && !mode_.row_invariant && !verify_runner &&
      !pending.empty() &&
      std::ranges::all_of(pending, [](const PendingWork& p) { return p.rows == 1U; });
  if (plain_decode_wave) {
    for (std::size_t j = 0; j < pending.size(); ++j) {
      pending[j].phase = pl::Phase::kDecode;
      pending[j].row_invariant = false;
      pending[j].alone = false;
      if (segments[j].sampled_verify) {
        pending[j].sampled = true;
        segments[j].sampled_verify = false;
        segments[j].sampled_verify_drafts = {};
        segments[j].sampled_verify_neural_rows = 0U;
        segments[j].sampled_verify_vocab = 0U;
      }
    }
  }
  WaveReport wave = verify_runner
                        ? verify_runner(pending, segments, Readback(pending))
                        : RunWave(*runner_, *composer_, pending, segments,
                                  /*advance=*/plain_decode_wave, {}, {}, {}, Readback(pending));
  report.steps += wave.steps;
  for (std::size_t j = 0; j < pending.size(); ++j) {
    const std::size_t i = of[j];
    const std::uint32_t slot = work[i].slot;
    Unit& u = units[i];
    DecodeOutcome& out = report.outcomes[i];
    WaveOutcome& ran = wave.outcomes[j];
    if (ran.refusal) {
      out.refusal = std::move(ran.refusal);
      continue;
    }
    Place(out, ran);
    // A drafter that caught up rewrote its state from the committed tokens
    // up to the verify's first row; from there its rows were proposals.
    for (std::size_t d = 0; d < drafters; ++d) {
      if (u.caught_up[d]) cursor_.at(At(slot, d)) = u.positions;
    }
    const auto rows = static_cast<std::uint32_t>(verified[j].size());
    out.verified_rows = rows;
    // A full-block verify may hold rows past what the reply may still emit, and
    // a hybrid C > 1 power-of-two padded verify holds trailing filler rows past
    // `1 + out.proposed.size()`: only the real rows within `left` are judged
    // (each row's outputs alike).
    std::span<const std::int32_t> judged_rows = verified[j];
    std::span<const std::byte> judged_outputs = out.outputs;
    std::uint32_t judge_limit = rows;
    if (hybrid_any_history || u.history_padded || u.slot_padded) {
      judge_limit = std::min<std::uint32_t>(judge_limit,
                                            static_cast<std::uint32_t>(1U + out.proposed.size()));
    }
    if (work[i].left > 0U) {
      judge_limit = std::min<std::uint32_t>(judge_limit, work[i].left);
    }
    if (judge_limit < rows) {
      judged_rows = judged_rows.first(judge_limit);
      if (out.outputs.size() % rows == 0) {
        judged_outputs = judged_outputs.first((out.outputs.size() / rows) * judge_limit);
      }
    }
    auto verdict = policy_.judge(slot, u.positions, judged_rows, judged_outputs);
    if (verdict && judge_limit < rows && verdict->keep > judge_limit) {
      verdict->keep = judge_limit;
      if (verdict->tokens.size() > verdict->keep) verdict->tokens.resize(verdict->keep);
    }
    std::string refused;
    if (!verdict) {
      refused = verdict.error();
    } else if (verdict->keep == 0 || verdict->keep > rows) {
      refused = std::format("a verdict keeps {} of {} rows", verdict->keep, rows);
    } else if (!plain_decode_wave) {
      if (auto accepted = runner_->ApplyState(ModelRunner::StateAction::kAccept,
                                              std::span(&slot, 1), verdict->keep);
          !accepted) {
        refused = accepted.error();
      }
    }
    if (!refused.empty()) {
      // Nothing kept: the verify undone whole. When a width-0 plain decode
      // step already ran with advance = true, the anchor is now in state and
      // cannot be undone by DiscardVerify; report it via anchor_committed.
      out.discarded = !plain_decode_wave;
      out.anchor_committed = plain_decode_wave;
      if (!plain_decode_wave) {
        if (auto discarded =
                runner_->ApplyState(ModelRunner::StateAction::kDiscard, std::span(&slot, 1));
            !discarded) {
          refused += "; " + discarded.error();
        }
      }
      out.refusal = Refusal(std::move(refused), slot);
      continue;
    }
    out.kept = verdict->keep;
    out.tokens = std::move(verdict->tokens);
    out.full = !u.full_cut && judged_rows.size() >= u.proposed.size() + 1;
    if (verify_width_sel && u.verify_width_managed && verify_width_sel->width > 0U) {
      if (moe_block_confidence) {
        const std::uint32_t full_target = std::min(
            mode_.drafters[0].max_depth, execution::VerifyWidthSelector::MoeBlockCap(
                                             static_cast<std::uint32_t>(live_units), wave_band));
        if (u.depth[0] == 0 || out.drafts[u.run[0]].refusal || u.drafted_count < full_target) {
          out.full = false;
        }
      } else {
        // Never report VerifyWidthSelector-truncated waves (width < max_depth)
        // as full to AdaptiveWaveMode, so context-blind single-depth tracking
        // cannot mistake a compacted width for a full-depth acceptance collapse.
        if (u.depth[0] == 0 || out.drafts[u.run[0]].refusal ||
            u.drafted_count < verify_width_sel->width ||
            verify_width_sel->width < mode_.drafters[0].max_depth) {
          out.full = false;
        }
      }
    } else {
      for (std::size_t d = 0; d < drafters; ++d)
        if (u.depth[d] != 0 && (!u.full[d] || out.drafts[u.run[d]].refusal ||
                                out.drafts[u.run[d]].proposed != u.depth[d]))
          out.full = false;
    }
    // What each drafter's proposals earned: a cascade's drafter counts only
    // when every proposal before its own was accepted (else its own were
    // never judged), and only a complete step teaches its depth.
    const std::uint32_t accepted = verdict->keep - 1;
    for (std::size_t d = 0; d < drafters; ++d) {
      if (u.depth[d] == 0) {
        if (u.ema_paused[d] && mode_.drafters[d].adaptive_ema && !policy_.observe) {
          ema_draft_.at(At(slot, d)).TickPaused();
        }
        continue;
      }
      const DraftRun& run = out.drafts[u.run[d]];
      const bool judged = accepted >= u.first[d];
      const std::uint32_t verified_own = (u.first[d] < u.drafted_count)
                                             ? std::min(run.proposed, u.drafted_count - u.first[d])
                                             : 0U;
      const std::uint32_t own = judged ? std::min(accepted - u.first[d], verified_own) : 0;
      const bool complete = u.full[d] && judged && !run.refusal && run.proposed == u.depth[d] &&
                            verified_own == run.proposed &&
                            judged_rows.size() >= u.drafted_count + 1;
      if (policy_.kept_probe) policy_.kept_probe(slot, d, u.depth[d], own + 1, complete);
      if (policy_.observe)
        policy_.observe(slot, d, u.depth[d], own + 1, complete);
      else if (mode_.drafters[d].adaptive_ema)
        ema_draft_.at(At(slot, d)).Observe(run.proposed, own, complete);
      else if (mode_.drafters[d].adaptive)
        adaptive_.at(At(slot, d)).Observe(u.depth[d], own + 1, complete);
    }
    if (mode_.history_depth != 0 && mode_.adaptive_history) {
      if (u.history_used && !out.proposed.empty()) {
        const auto proposed = static_cast<std::uint32_t>(out.proposed.size());
        const auto accepted_hist = std::min<std::uint32_t>(accepted, proposed);
        if (slot < history_profile_.size()) {
          history_profile_[slot].Observe(u.history_source, proposed, accepted_hist);
        }
      } else if (u.chained_count > 0 && out.history_chained > 0 && accepted >= u.drafted_count) {
        const std::uint32_t accepted_chained =
            std::min<std::uint32_t>(accepted - u.drafted_count, out.history_chained);
        if (slot < history_profile_.size()) {
          history_profile_[slot].Observe(u.chained_source, out.history_chained, accepted_chained);
        }
      }
    }
    if (mode_.history_depth != 0 && mode_.adaptive_history) {
      if (u.history_paused) {
        ema_history_.at(slot).TickPaused();
      } else if (u.history_used && !out.proposed.empty()) {
        const auto proposed = static_cast<std::uint32_t>(out.proposed.size());
        const auto accepted_hist = std::min<std::uint32_t>(accepted, proposed);
        const bool hist_complete = judged_rows.size() >= proposed + 1 && work[i].left > proposed;
        ema_history_.at(slot).Observe(proposed, accepted_hist, hist_complete);
      } else if (u.chained_count > 0 && out.history_chained > 0 && accepted >= u.drafted_count) {
        // Credit ema_history_ ONLY when the verifier actually reached the
        // chained tail (accepted >= drafted_count), so an early drafter
        // rejection never unfairly penalizes history acceptance.
        const std::uint32_t accepted_chained =
            std::min<std::uint32_t>(accepted - u.drafted_count, out.history_chained);
        const std::uint32_t total_end = u.drafted_count + out.history_chained;
        const bool chain_complete = judged_rows.size() >= total_end + 1 && work[i].left > total_end;
        ema_history_.at(slot).Observe(out.history_chained, accepted_chained, chain_complete);
      }
    }
    if (u.alternative) choice_.at(slot).Observe(*u.alternative, verdict->keep);
  }

  if (verify_width_sel) {
    std::size_t verified_units = 0;
    std::size_t clipped_units = 0;
    for (const std::size_t i : verify_width_units) {
      const DecodeOutcome& out = report.outcomes[i];
      const bool draft_refused =
          std::ranges::any_of(out.drafts, [](const auto& d) { return d.refusal.has_value(); });
      if (out.refusal || draft_refused) continue;
      ++verified_units;
      const auto verified_drafts =
          units[i].history_used
              ? 0U
              : std::min<std::uint32_t>(units[i].drafted_count,
                                        static_cast<std::uint32_t>(out.proposed.size()));
      const std::uint32_t judged_drafts =
          std::min<std::uint32_t>(verified_drafts, work[i].left > 0 ? work[i].left - 1 : 0);
      const std::uint32_t accepted_drafts =
          std::min<std::uint32_t>(out.kept > 0 ? out.kept - 1 : 0, judged_drafts);
      if (verified_drafts > 0 && judged_drafts == verified_drafts &&
          accepted_drafts == verified_drafts) {
        ++clipped_units;
      }
      if (!policy_.profile && judged_drafts > 0) {
        adaptive_.at(At(work[i].slot, 0))
            .ObserveDrafts(execution::ProposalSource::kLearnedDrafter, judged_drafts,
                           accepted_drafts);
      }
    }
    if (verified_units > 0) {
      const bool ceiling_clipped = (clipped_units * 2U) >= verified_units;
      verify_width_.ObserveStep(verify_width_profiles, verify_width_max_past, *verify_width_sel,
                                ceiling_clipped, mode_.drafters[0].adaptive_verify_allow_plain);
    }
  }

  for (std::size_t i = 0; i < report.outcomes.size(); ++i)
    if (auto& refusal = report.outcomes[i].refusal; refusal && work[i].slot < slots.slots())
      refusal->clean = refusal->clean && slots.usable(work[i].slot);
  return report;
}

}  // namespace llmp::engine
