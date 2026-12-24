// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Decoding modes (D-068; docs/engine.md, "Decoding modes";
// docs/engine-components.md, "Execution"): how a unit of generation runs on
// the one model runner, written once for every family.
//
// - Plain, sampled and scored modes are single-pass: one decode row a slot
//   (its token chosen on the device when greedy, else its logits returned
//   for the caller's sampler), or a scored run of given tokens (every row's
//   outputs).
// - Speculative decoding with any number of drafters, each a pipeline stage
//   with its own state (SlotLifecycle): an autoregressive drafter proposes
//   a token a pass (Qwen3.8's MTP, Gemma4's assistant), a block drafter a
//   block of them in one pass from its anchor and a fill token (DSpark).
//   The drafters combine as a cascade (drafter i extends drafter i - 1's
//   proposal; one verify checks them all) or as alternatives (one a unit,
//   chosen by the alias policy, else by the acceptance each has shown).
//   Then one verify on the target (1 + every proposal's rows, its plan
//   row-invariant in the exact mode, D-092) saves what it writes through
//   the stages' state contracts (model::WritesFor), the caller's judge
//   (greedy agreement, speculative sampling) says how many rows stay, and
//   the slot accepts them (truncation, or a snapshot's restore and the
//   model's commit) or, when the judge refuses, discards the verify whole.
// - An autoregressive drafter whose state for committed positions is
//   rewritten from the target's features (`catch_up`: MTP) starts each
//   unit's first pass where its state stops being the committed tokens'
//   (the verify's first row after a verify), so its first pass catches up
//   the rows the last verify kept; its rows of a prompt are written as each
//   prompt chunk commits (CatchUpPrompt). One further behind than its chunk bound
//   (an alternative not chosen for a while) catches up its last chunk's
//   rows only, and one behind what the target's tap still holds (a plain
//   step since: a forced or certain span, a plain wave) from the oldest
//   feature the tap holds; the rows before stay stale, which costs
//   acceptance only.
// - A drafter that reads the target's state (`borrows_target`: Gemma4's
//   assistant reading the target's KV) borrows the target's stage frozen
//   for its passes (SlotLifecycle::Borrow), after what the last verify
//   owes has run. An anchored one (`anchored`: the assistant) runs every
//   pass at the committed positions, its token the latest proposal; one
//   with `features` reads, beside its tokens, the target's tapped features
//   on a unit's first pass and its own last next features after (the
//   runner copies both on the device).
// - Depth adapts between units (execution::DraftSchedule, per slot and
//   drafter), and only complete steps teach it (a verify cut by the
//   reply's end or the context, or a cascade's earlier drafter rejected,
//   says nothing of this drafter's acceptance).
// - Block diffusion (DiffusionGemma's canvas) is a declared kind, not built:
//   a mode of it is refused.
//
// Isolation: every step runs through RunWave (wave_composer.h), so one
// slot's refusal never fails its peers; a drafter refused for a slot
// leaves that slot's unit with the proposals it has (none: a verify of its
// anchor alone, a plain decode in verify form).
//
// What bytes mean (a drafter's proposals, a verify's verdict) is the
// caller's (DecodingPolicy): the serving adapter's samplers, the tests'
// fakes.
//
// Part of the engine core.

#ifndef LLMP_ENGINE_DECODING_H_
#define LLMP_ENGINE_DECODING_H_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "engine/adaptive_draft.h"
#include "engine/injected_rows.h"
#include "engine/model_runner.h"
#include "engine/run_stats.h"
#include "engine/wave_composer.h"
#include "execution/draft_schedule.h"
#include "execution/history_drafts.h"

namespace llmp::engine {

struct DrafterSpec {
  enum class Shape : std::uint8_t {
    kAutoregressive,  // a proposal a pass, each pass one row (its first, a catch-up)
    kBlock,           // max_depth proposals in one pass of that many rows
  };
  std::uint16_t stage = 1;  // its SlotLifecycle stage (a drafter: not 0)
  Shape shape = Shape::kAutoregressive;
  std::uint32_t max_depth = 1;  // proposals a unit, at most
  // Proposals a unit in a wave of more than one slot (0: max_depth).
  std::uint32_t shared_wave_depth = 0;
  // Maximum active draft slots per joined draft sub-wave (0 = any width).
  // Larger waves partition into contiguous sub-waves of at most this many
  // slots (1 drafts each slot alone; the draft_wave_max setting,
  // model_settings.h).
  std::uint32_t draft_wave_max = 0;
  // Autoregressive: its first pass of a unit starts where its state stops
  // being the committed tokens' (its catch-up: MTP).
  bool catch_up = false;
  // Block: the token of every row after its anchor (DSpark's mask token).
  std::int32_t fill = 0;
  // Block: its first row is its anchor and proposes nothing (DFlash's: a
  // pass of depth + 1 rows, its last depth rows the outputs).
  bool anchor_row = false;
  // Its proposals are its head's own choice of each row at any sampling
  // (a candidate selector's walk, as llama.cpp's DFlash2 drafts): point
  // masses, never a sample of its logits.
  bool point_mass = false;
  // Reads the target's state, borrowed frozen while it drafts.
  bool borrows_target = false;
  // Autoregressive: every pass at the slot's committed positions (Gemma 4's
  // assistant, whose stage reads the target's frozen state through them
  // and stores none of its rows): a pass's one row is its latest
  // proposal's token (the anchor's first), at the anchor's position.
  bool anchored = false;
  // Its rows read a feature beside their tokens (ModelRunner FeatureFrom):
  // a unit's first pass its stage's tap at the positions before its rows
  // (the target's features there), a later pass its own last pass's next
  // feature (the runner's carry).
  bool features = false;
  // True when feature routing/shapes vary dynamically between passes and
  // require host mediation between draft passes (disables device-chained draft).
  bool features_dynamic = false;
  // Its depth adapts between units (execution::DraftSchedule over
  // max_depth and max_depth - 1, at that cost ratio); else max_depth.
  bool adaptive = false;
  // EMA-based adaptive draft depth controller (AdaptiveDraftController)
  // scaling gamma dynamically across [0 .. max_depth] (including beyond K=5)
  // based on per-slot acceptance rate.
  bool adaptive_ema = false;
  // Adaptive target verify width (execution::VerifyWidthSelector): chosen
  // pre-draft so width == 0 skips running the drafter completely (plain
  // 1-token target decode), while width > 0 runs the drafter at its trained
  // block/depth and trims the verified target prefix to the bucket maximizing
  // ExpectedTokens(w) / VerifyCost(w, C, context_band).
  bool adaptive_verify = false;
  // When false (e.g. wave_form = "speculative"), VerifyWidthSelector never
  // falls back to width == 0 or runs plain-decode calibration probes.
  bool adaptive_verify_allow_plain = true;
  double depth_cost = 1.16;
  // Alternatives: its unit's cost relative to the others' (the choice
  // weighs the tokens it commits by it).
  double unit_cost = 1.0;
  // Return native I32 vocabulary tokens (including a selected-head ID map),
  // instead of F32 head rows. Any next-feature output follows those tokens.
  bool device_tokens = false;
  // Supports device-native sampled drafting (llmp.sample writing SampleRecord
  // with raw logits retained for GPU speculative rejection verification).
  bool device_sampling = false;
  // Run the complete requested autoregressive pass count before truncating
  // the verify at the reply boundary (a full block verify judges only the
  // rows the reply may still emit); near the context's end the count shrinks
  // to the rows left, and such a unit teaches no adaptive depth. Refused
  // unless this is the sole drafter.
  bool draft_before_limit = false;
  // Source-row -> target-token IDs for a selected head. Its source factory
  // validates the complete table against the holding artifact and vocabulary
  // before publishing this immutable owner. Absent/empty means ordinary rows.
  // Device-token outputs have already applied it and must not be mapped twice.
  // NOLINTBEGIN(readability-redundant-member-init)
  // Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
  // callers using designated initializers.
  std::shared_ptr<const std::vector<std::int32_t>> head_ids{};
  // NOLINTEND(readability-redundant-member-init)
  // Actual emitted F32 row width, independently of whether its IDs are
  // selected or an ordinary prefix. Zero preserves the ordinary full head.
  std::uint32_t head_rows = 0;
};

// Check the source-declared width/map relationship before reading head rows.
std::expected<std::uint32_t, std::string> DrafterHeadRows(const DrafterSpec& drafter,
                                                          std::uint32_t target_vocabulary);

// Translate a completed F32 head's selected row, refusing a missing local row
// or a mapped token outside the actual target vocabulary before it is emitted.
std::expected<std::int32_t, std::string> DrafterHeadToken(const DrafterSpec& drafter,
                                                          std::uint32_t row,
                                                          std::uint32_t target_vocabulary);

// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
// callers using designated initializers.
struct DecodingMode {
  enum class Kind : std::uint8_t { kPlain, kSampled, kScored, kSpeculative, kBlockDiffusion };
  enum class Drafters : std::uint8_t { kCascade, kAlternatives };
  Kind kind = Kind::kPlain;
  std::vector<DrafterSpec> drafters{};
  Drafters combine = Drafters::kCascade;
  // The verify's plan is row-invariant (D-092's exact mode): each owner
  // reads what it reads alone.
  bool row_invariant = false;
  // History-copy speculation (kSpeculative, alone or hybrid alongside
  // `drafters`): proposals come from DecodingPolicy::history_propose over the
  // unit's own history, at most this many a verify. Zero is off. In hybrid
  // mode (!drafters.empty() && history_depth > 0), history-copy acts as a
  // per-step alternative (wave-level opportunistic preemption on strong
  // history matches, or fallback when a drafter pauses/drops to depth 0),
  // never summed into the same verify as drafter proposals.
  std::uint32_t history_depth = 0;
  // When history_depth > 0, gate history-copy draft length per slot using an
  // AdaptiveDraftController (EMA acceptance rate over [0 .. history_depth]).
  bool adaptive_history = true;
  // Hybrid mode (!drafters.empty() && history_depth > 0): minimum history
  // proposal length for a slot to replace neural drafts with history. A
  // partial wave also needs a profitable calibrated residual drafter pass.
  // Zero uses the default: clamp(drafter_max_rows / 2 + 1, 4, history_depth)
  // for block or wide (>= 5) drafters, and max(drafter_max_rows + 1, 4) for
  // narrow autoregressive drafters.
  std::uint32_t history_preempt_min = 0;
  // True when the target model contains Mixture-of-Experts layers; enables
  // MoE-aware verify step-up guardrails above 8 rows.
  bool is_moe = false;
  // Full-block verification assumes the target matrices are bandwidth-bound.
  bool half_precision_target = false;
  // A verify's most rows: the anchor and the wider of drafter proposals
  // (summed for cascade, maxed for alternatives) or history_depth.
  std::uint32_t verify_rows() const;
};

// One slot's work for a unit.
struct DecodeWork {
  std::uint32_t slot = 0;
  // Every token through the anchor (the last sampled token, at the slot's
  // positions, not yet in its state): history.size() == positions + 1.
  std::span<const std::int32_t> history{};
  // Tokens it may still emit (at least 1): a verify takes at most so many
  // rows.
  std::uint32_t left = std::numeric_limits<std::uint32_t>::max();
  bool greedy = false;  // plain or verify: tokens chosen on the device
  // A plain greedy unit's token drawn by the device sampler instead
  // (planner::Segment::sampled): its sampling parameters and key as
  // execution::PackSampleRow writes them (kSampleRowWords), which outlive
  // the step; its outcome's outputs are then its SampleRecord's words.
  // A greedy verify's (SampSpec): its parameters and seed, a row of them,
  // which the verify repeats a row each, keyed at that row's generated
  // position (positions + 1 + row) as the host's verdict keys it; its
  // outcome's outputs are then a record a verified row. Empty: the argmax.
  std::span<const std::int32_t> sample{};
  // When true (with `sample` non-empty and a drafter with `device_sampling`),
  // draft on-device with llmp.sample (kDraftStream), stash raw draft logits in
  // VRAM, and run parallel GPU speculative rejection verification on Stage 0.
  bool sample_drafts = false;
  // Active choice vocabulary bound below the head's logit width (0: full width).
  std::uint32_t choice_vocabulary = 0;
  // Scored: the tokens whose every row's outputs return, from the slot's
  // positions.
  std::span<const std::int32_t> score{};
  // Canonically tokenized, certain continuations after the unpublished-in-KV
  // anchor. They are target inputs, not model drafter proposals. One causal
  // unit processes anchor + these rows and returns only the last free head.
  // The caller bounds rows by the real scheduler/context capacity.
  std::span<const std::int32_t> certain{};
  bool certain_scores = false;  // genuine scores for every known row when requested
  // The slot's rotary map (SegmentWork::rotary), its target steps' own.
  std::span<const RotaryGrid> rotary{};
  // A drafterless (history_depth) unit whose verify verdict is greedy (on the
  // device): in a wave of several live units, its verify is filled by
  // repeating its last row: to the mode's verify rows within 8,192 past
  // positions, beyond to the next power of two of its rows (an anchor alone
  // is not filled there); within `left` and the context. So
  // a wave takes few shapes while its proposals' lengths vary and reuses their
  // plans instead of lowering one per composition (HDraft-b). A filler row is
  // judged like a draft: the target's own greedy token decides it.
  bool fill_verify = false;
  // Optional 1-step-ahead pipelined graph launch hint for plain decode.
  bool pipeline_next = false;
  std::uint32_t pipeline_vocab_size = 0;
  std::span<const std::int32_t> pipeline_stop_tokens{};
  std::span<const std::int32_t> pipeline_next_sample{};
};

// One slot's prompt rows just committed (a prefill chunk), for its
// drafters' prompt catch-up (DecodingOrchestrator::CatchUpPrompt).
struct PromptCatchUp {
  std::uint32_t slot = 0;
  // The chunk's first position.
  std::uint32_t first = 0;
  // Every token through the slot's committed positions (it may hold more).
  std::span<const std::int32_t> history{};
  // The drafters' state before `first` does not follow this history (a new
  // conversation, a restore): catch up from `first`, never the cursor.
  bool restart = false;
};

// A verify's verdict: its first `keep` rows stay (the anchor and the
// accepted drafts, so 1 to its rows), and the tokens they commit.
struct Verdict {
  std::uint32_t keep = 1;
  std::vector<std::int32_t> tokens{};
};
// NOLINTEND(readability-redundant-member-init)

// A history proposer's rich result: proposed tokens, actual backward suffix
// match length (up to HistoryIndex::kMaxSuffixMatch), and proposal source
// (kHistoryCopy for own history, kCrossHistory for CrossHistoryPool).
struct HistoryProposal {
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::vector<std::int32_t> tokens{};
  std::size_t match_len = 0;
  execution::ProposalSource source = execution::ProposalSource::kHistoryCopy;
};

// A predicted continuation starts immediately after the prompt. The
// history includes the current anchor. Never offer excluded media IDs or
// IDs outside the target head. Only the target's verdict can commit them.
inline HistoryProposal PredictedContinuation(
    std::span<const std::int32_t> prediction, std::size_t prompt,
    std::span<const std::int32_t> history, std::span<const std::int32_t> drafted, std::size_t want,
    std::size_t vocab, std::span<const std::int32_t> excluded, std::size_t min_match) {
  HistoryProposal result;
  if (history.size() < prompt || want == 0 || prediction.empty()) return result;
  const auto generated = history.subspan(prompt);
  const auto position = generated.size() + drafted.size();
  const auto limit = std::min(position, execution::HistoryIndex::kMaxSuffixMatch);
  if (limit < min_match || limit == 0) return result;
  // Prefer the original alignment on ties. After an edit, look for the
  // longest recent suffix that still has a continuation in the prediction.
  std::size_t offset = 0;
  const auto consider = [&](std::size_t end) {
    std::size_t matched = 0;
    while (matched < limit && matched < end) {
      const auto j = position - matched - 1;
      const auto id = j < generated.size() ? generated[j] : drafted[j - generated.size()];
      if (prediction[end - matched - 1] != id) break;
      ++matched;
    }
    if (matched > result.match_len) {
      result.match_len = matched;
      offset = end;
    }
  };
  if (position < prediction.size()) consider(position);
  for (std::size_t end = min_match; end < prediction.size() && result.match_len < limit; ++end)
    consider(end);
  if (result.match_len < min_match || offset == 0) return {};
  for (const auto id : prediction.subspan(offset)) {
    if (result.tokens.size() == want || id < 0 || static_cast<std::size_t>(id) >= vocab ||
        std::ranges::binary_search(excluded, id))
      break;
    result.tokens.push_back(id);
  }
  return result;
}

struct DecodingPolicy {
  // A drafter step's proposals from its segment's own outputs: at most
  // `want` (fewer stop the drafter for this unit). `confidences`: the step's
  // per-row confidence output for the segment, typed (OutputKind::
  // kConfidence; empty: the drafter has none).
  std::function<std::expected<std::vector<std::int32_t>, std::string>(
      std::uint32_t slot, std::size_t drafter, std::span<const std::byte> outputs,
      std::uint32_t want, std::span<const float> confidences)>
      propose;
  // The verdict on a verify of `verified` (the anchor, then the proposals)
  // at pre-step slot position `position` (before any plain-decode advance)
  // from its segment's own outputs (every row's); refused: the verify is
  // discarded whole (unless a width-0 plain decode step already advanced the
  // slot, reported via `DecodeOutcome::anchor_committed`).
  std::function<std::expected<Verdict, std::string>(std::uint32_t slot, std::uint32_t position,
                                                    std::span<const std::int32_t> verified,
                                                    std::span<const std::byte> outputs)>
      judge;
  // The wave's admission of its drafts, after every drafter ran and before
  // the one verify: unit i (on slots[i]) proposed keep[i] drafts, and the
  // policy may lower keep[i]; the verify then checks the unit's anchor and
  // its first keep[i] proposals (a prefix: a draft is admitted on what came
  // before it only). A unit cut this way teaches no adaptive depth. Unset:
  // every proposal is verified.
  std::function<void(std::span<const std::uint32_t> slots, std::span<std::uint32_t> keep,
                     std::uint32_t wave_width, std::size_t wave_band)>
      admit;
  // Optional notification when the orchestrator truncates a slot's neural
  // drafter proposals before verification (e.g. adaptive verify-width trim or
  // prefix-rollback tail splice) so policy-owned proposal metadata stays aligned.
  std::function<void(std::uint32_t slot, std::size_t keep)> trim_drafts;
  // A drafterless speculative mode's proposals (DecodingMode::history_depth):
  // for the unit on `slot`, whose `history` is every token through its anchor
  // (generated tokens included), up to `want` tokens that may follow it
  // (fewer or none: the unit verifies what it has). Every proposal is a point
  // mass the verdict judges like a drafter's.
  std::function<std::vector<std::int32_t>(std::uint32_t slot, std::span<const std::int32_t> history,
                                          std::uint32_t want)>
      history_propose;
  // Rich history proposal query supporting match length, proposal source
  // (kHistoryCopy vs kCrossHistory), minimum match floors (`min_match_own` and
  // `min_match_cross`, passed down into `HistoryQueryOptions::min_ngram`), and
  // non-mutating post-drafter suffix chaining when `drafted` is non-empty
  // (`[..., anchor, d_1, ..., d_K]`). When set, preferred over
  // `history_propose` (which remains supported as a fallback when
  // `history_propose_match` is null).
  std::function<HistoryProposal(std::uint32_t slot, std::span<const std::int32_t> history,
                                std::span<const std::int32_t> drafted, std::size_t want,
                                std::size_t min_match_own, std::size_t min_match_cross)>
      history_propose_match;
  // A diagnostic (HDraft-b's side measurement): shown every live unit's
  // history through its anchor before any proposal, whatever the mode.
  std::function<void(std::uint32_t slot, std::span<const std::int32_t> history)> history_probe;
  // The same diagnostic's count: called beside `observe` (or the adaptive
  // observation) for each judged drafter with its depth and kept count.
  std::function<void(std::uint32_t slot, std::size_t drafter, std::uint32_t depth,
                     std::uint32_t kept, bool complete)>
      kept_probe;
  // Alternatives: the drafter for this slot's unit (the alias policy);
  // none: the adaptive choice.
  std::function<std::optional<std::size_t>(std::uint32_t slot)> choose;
  // Whether a unit of `width` slots speculates (execution::
  // AdaptiveWaveMode's choice of a wave's form); false: one plain decode
  // row each, which still feeds the drafters' taps. Unset: always.
  std::function<bool(std::uint32_t width)> speculate;
  // Optional caller-owned schedule (for conversation-persisted adaptation).
  // A depth is validated against the declared maximum before drafting.
  std::function<std::uint32_t(std::uint32_t slot, std::size_t drafter)> depth;
  std::function<void(std::uint32_t slot, std::size_t drafter, std::uint32_t depth,
                     std::uint32_t kept, bool complete)>
      observe;
  // Optional caller-owned acceptance profile (for conversation-persisted
  // adaptive verify-width selection). Unset: the orchestrator uses its own
  // per-slot profile.
  std::function<const execution::AcceptanceProfile*(std::uint32_t slot, std::size_t drafter)>
      profile;
  // A greedy owner's head row, read back right after its plain step or
  // verify (HeadRowReadback): `readback` names one of its output rows from
  // the step's tokens (a plain step's anchor; a verify's anchor and
  // proposals) and its device choices, or none; `read` then receives that
  // row's logits or why they could not be read, before the verify's judge.
  // Unset: never.
  std::function<std::optional<std::uint32_t>(
      std::uint32_t slot, std::span<const std::int32_t> tokens, std::span<const std::byte> outputs)>
      readback;
  std::function<void(std::uint32_t slot, std::uint32_t row,
                     std::expected<std::span<const std::byte>, std::string> logits)>
      read;
  // True when the caller inspects per-pass draft confidences or may stop
  // drafting early between passes (disables device-chained greedy draft).
  bool confidence_early_stop = false;
};

// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
// callers using designated initializers.
// One drafter's part of a slot's unit.
struct DraftRun {
  std::size_t drafter = 0;
  std::uint32_t depth = 0;     // asked
  std::uint32_t proposed = 0;  // given
  std::uint32_t steps = 0;
  std::optional<StepRefusal> refusal{};  // it stopped early: why
};

struct DecodeOutcome {
  // The unit's step (the plain step, or the verify) did not run, or the
  // verdict was not taken: nothing committed.
  std::optional<StepRefusal> refusal{};
  std::vector<DraftRun> drafts{};
  std::vector<std::int32_t> proposed{};  // what the verify checked after its anchor
  std::uint32_t kept = 0;                // positions committed
  std::uint32_t verified_rows = 0;       // target rows executed (including any padding)
  // A verify not cut short (the speed policy's full verify, execution/
  // adaptive_wave_mode.h): every drafter proposed the whole depth it was
  // given after a wave's shared cap, none was cut at the context's end or
  // by a mask width, and the verify took all its rows (filled ones too).
  bool full = false;
  bool history_proposed = false;       // proposals came from history_propose (not a drafter)
  std::uint32_t history_chained = 0;   // bonus history tokens appended after drafter proposals
  std::vector<std::int32_t> tokens{};  // the verdict's
  bool discarded = false;              // the judge refused: the verify undone whole
  bool anchor_committed = false;       // a width-0 plain decode step advanced state before refusal
  // The step's (plain, scored or the verify's) own outputs, its joined
  // outputs and where it sat in its step (WaveOutcome's).
  HostBuffer outputs{};
  HostBuffer joined{};
  std::uint32_t segment = 0, first_row = 0, first_output = 0;
  RunPath path = RunPath::kEager;
};
// NOLINTEND(readability-redundant-member-init)

struct DecodeReport {
  std::vector<DecodeOutcome> outcomes;  // by work
  std::uint32_t steps = 0;              // steps run, every drafter's and the verify's
  bool speculated = false;              // drafted and verified, not a plain decode
};

// The choice among alternative drafters: each explored for four units in
// order, then the one whose units commit the most tokens a unit (a moving
// average) for its cost, switching only past a 3% margin.
class DrafterChoice {
 public:
  // Each alternative's unit cost (DrafterSpec::unit_cost).
  explicit DrafterChoice(std::vector<double> costs = {});
  std::size_t Choose() const;
  // A unit of `drafter` committed `committed` tokens.
  void Observe(std::size_t drafter, std::uint32_t committed);
  double kept(std::size_t drafter) const { return stats_.at(drafter).kept; }
  std::uint64_t seen(std::size_t drafter) const { return stats_.at(drafter).seen; }

 private:
  static constexpr std::uint64_t kExplore = 4;
  struct Stats {
    std::uint64_t seen = 0;
    double kept = 0;
    double cost = 1;
  };
  std::vector<Stats> stats_;
  std::size_t preferred_ = 0;
};

class DecodingOrchestrator {
 public:
  // Over `runner` and `composer`, which outlive it (it keeps both by
  // reference). Refused for a block-diffusion mode (declared, not built),
  // drafters in a mode without speculation, a speculative mode without
  // drafters or a policy, a drafter on the target's stage, a stage twice or
  // none of the runner's, a verify wider than the runner's snapshots or a
  // drafter's chunk bound, a drafter reading the target's state without
  // borrowing it, or a composer whose stages are not the runner's.
  static std::expected<DecodingOrchestrator, std::string> Make(ModelRunner& runner,
                                                               const WaveComposer& composer,
                                                               DecodingMode mode,
                                                               DecodingPolicy policy);

  const DecodingMode& mode() const { return mode_; }
  using VerifyWaveRunner = std::function<WaveReport(std::span<const PendingWork> pending,
                                                    std::span<const SegmentWork> segments,
                                                    const WaveReadback& readback)>;
  // One unit for each work's slot.
  DecodeReport Step(std::span<const DecodeWork> work, const VerifyWaveRunner& verify_runner = {});

  // A slot's drafters' state now matches its committed positions (after a
  // prefill, a clear, a restore): each catch-up starts there.
  void Reset(std::uint32_t slot);
  // Sets every drafter on `stage` to `min(position, slots.positions(slot))`
  // (after a partial or skipped multi-stage restore so CatchUpPrompt rebuilds
  // only missing rows).
  void SetStageCursor(std::uint32_t slot, std::size_t stage, std::uint32_t position);
  // After a prompt chunk: every catch-up drafter (MTP) writes its state for
  // the slot's committed prompt rows, from its cursor (or the chunk's first
  // row, on a restart) to the slot's positions, in one headless step a slot
  // (joined across slots), so its attention reads the prompt as the target
  // saw it; its first pass after the prompt then starts at the committed
  // positions. A drafter with features writes only the rows whose features
  // the chunk's own step tapped (not the chunk's first row, which would read
  // a carry a restored conversation lacks, so restores continue exactly).
  // Rows left out, or past the stage's chunk bound, stay stale (acceptance
  // only); a refused step leaves the cursor where the drafter's state
  // stopped. The steps run.
  std::uint32_t CatchUpPrompt(std::span<const PromptCatchUp> work);
  std::uint32_t cursor(std::uint32_t slot, std::size_t drafter) const;
  // How far a slot's stage holds rows no later step rewrites (D-146's
  // stage count): the slot's positions, or a drafter stage's
  // min(positions, cursor), since its catch-up rewrites from the cursor.
  std::uint32_t Settled(std::uint32_t slot, std::size_t stage) const;
  // A slot's drafter's adaptive depth (a kept conversation's, D-105).
  const execution::DraftSchedule& depth(std::uint32_t slot, std::size_t drafter) const;
  void SetDepth(std::uint32_t slot, std::size_t drafter, const execution::DraftSchedule& depth);
  // Per-slot EMA adaptive draft depth controllers (for DrafterSpec::adaptive_ema
  // and DecodingMode::adaptive_history).
  const AdaptiveDraftController& ema_draft(std::uint32_t slot, std::size_t drafter) const;
  const AdaptiveDraftController& ema_history(std::uint32_t slot) const;
  std::uint32_t HistoryDraftDepth(std::uint32_t slot) const;
  void TickHistoryPaused(std::uint32_t slot);
  // Reset a slot's adaptive controllers at a new-conversation boundary
  // (optionally seeded from persisted per-(model, drafter_kind) priors; in
  // hybrid mode, `prior` seeds drafters only so drafter and history priors
  // never conflate).
  void ResetAdaptive(std::uint32_t slot,
                     const std::optional<AdaptiveDraftPrior>& prior = std::nullopt,
                     const std::optional<AdaptiveDraftPrior>& history_prior = std::nullopt);
  // Seed every slot's adaptive controllers from a loaded prior on startup.
  void SeedAdaptivePrior(const AdaptiveDraftPrior& prior,
                         const std::optional<AdaptiveDraftPrior>& history_prior = std::nullopt);
  const execution::VerifyWidthSelector& verify_width() const { return verify_width_; }
  const execution::VerifyBucketCosts& verify_buckets() const { return verify_buckets_; }
  void SeedVerifyCosts(
      std::span<const execution::VerifyWidthSelector::PersistedCostCell> cells) noexcept {
    verify_width_.SeedCosts(cells);
  }
  void SeedVerifyBucketCosts(
      std::span<const execution::VerifyBucketCosts::PersistedCell> cells) noexcept {
    verify_buckets_.SeedCosts(cells);
  }
  void ObserveVerifyCost(std::uint32_t wave_width, std::uint32_t max_past_positions,
                         std::uint32_t verify_width, double duration_ms);
  void ObserveVerifyOnlyCost(std::uint32_t wave_width, std::uint32_t max_past_positions,
                             std::uint32_t history_drafts, double duration_ms);
  void TickVerifyBuckets(std::uint32_t wave_width, std::uint32_t max_past_positions);
  // True when a drafterless history-only wave has bucket 0 (plain) calibrated
  // and VerifyBucketCosts selects plain (chosen_k == 0, no wider probe due), so
  // the caller can dispatch RunPlain (Phase::kDecode) instead of 1-row kVerify.
  bool HistoryPrefersPlain(std::span<const DecodeWork> work);
  // True when a single-drafter adaptive_verify wave's VerifyWidthSelector
  // selects width == 0 (either for its one-time w == 0 plain calibration probe
  // or because calibrated plain beats draft+verify), so the caller can dispatch
  // true plain Phase::kDecode (skipping state saves and Phase::kCommit).
  bool VerifyWidthPrefersPlain(std::span<const DecodeWork> work) const;
  // Record completion of a plain Phase::kDecode wave dispatched via
  // VerifyWidthPrefersPlain so VerifyWidthSelector advances plain probe
  // attempts and repayment-bound probe spacing. When plain_ms > 0, also
  // records the measured steady plain-decode latency into VerifyWidthSelector
  // (width == 0) before updating probe state.
  void ObserveVerifyPlainStep(std::span<const DecodeWork> work, double plain_ms = 0.0);
  const DrafterChoice& choice(std::uint32_t slot) const { return choice_.at(slot); }

 private:
  DecodingOrchestrator(ModelRunner& runner, const WaveComposer& composer, DecodingMode mode,
                       DecodingPolicy policy);
  // One plain (or sampled, or scored: `scored`) step a slot.
  DecodeReport Single(std::span<const DecodeWork> work, bool scored, bool greedy);
  DecodeReport Speculate(std::span<const DecodeWork> work,
                         const VerifyWaveRunner& verify_runner = {});
  DecodeReport Certain(std::span<const DecodeWork> work);
  // The policy's head-row readbacks for `pending`, by its slots.
  WaveReadback Readback(std::span<const PendingWork> pending) const;
  std::size_t At(std::uint32_t slot, std::size_t drafter) const {
    return (std::size_t{slot} * mode_.drafters.size()) + drafter;
  }

  ModelRunner* runner_;
  const WaveComposer* composer_;
  DecodingMode mode_;
  DecodingPolicy policy_;
  std::vector<std::uint32_t> cursor_;                          // by slot, then drafter
  std::vector<execution::DraftSchedule> adaptive_;             // by slot, then drafter
  std::vector<AdaptiveDraftController> ema_draft_;             // by slot, then drafter
  std::vector<AdaptiveDraftController> ema_history_;           // by slot
  std::vector<execution::AcceptanceProfile> history_profile_;  // by slot (unserialized)
  execution::VerifyWidthSelector verify_width_;
  execution::VerifyBucketCosts verify_buckets_;
  // Count eligible partial waves once per decision, independent of bucket count.
  std::array<std::array<unsigned, execution::VerifyBucketCosts::kContextBands>,
             execution::VerifyBucketCosts::kMaxWaveWidth>
      partial_history_waves_{};
  std::vector<DrafterChoice> choice_;  // by slot
};

}  // namespace llmp::engine

#endif  // LLMP_ENGINE_DECODING_H_
