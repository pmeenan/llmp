// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_EXECUTION_DRAFT_SCHEDULE_H_
#define LLMP_EXECUTION_DRAFT_SCHEDULE_H_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "execution/acceptance_profile.h"

namespace llmp::execution {

// A request's draft schedule: its acceptance profile (conditional acceptance
// per depth and per proposal source, AcceptanceProfile) and the draft depth
// it chooses from it. It travels with conversation state (a kept record, a
// turn checkpoint, D-105), so a restored continuation schedules as an
// uninterrupted one does; wall time never changes it.
//
// The depth is chosen between max - 1 and max, the two whose relative cost
// is calibrated (`relative_cost`, cost(max) / cost(max - 1), D-103), by the
// profile's expected tokens a unit for that cost (E(W) = 1 + p1 + p1·p2 + …).
// It starts at max for four complete units; it changes its preference only
// for a 3% gain. At max every depth's acceptance is observed; at max - 1 the
// deepest's is not, so after 32 units there it probes max for four. A unit of
// another depth than its choice (a joined wave's shared depth cap) teaches the
// profile but not those counts. Only
// complete units teach it (a verify cut by the reply's end or the context, or
// a cascade's earlier drafter refused, says nothing of the drafter's
// acceptance).
//
// The source (ProposalSource) names what proposed the drafts: a learned
// drafter today; history-copy drafts (HDraft) are another source with their
// own conditionals (ObserveDrafts), to be chosen per request by the same
// expected-tokens rule; the depth choice here is the learned drafter's.
class DraftSchedule {
 public:
  static constexpr std::uint32_t kExplore = 4;      // complete units at max before choosing
  static constexpr std::uint32_t kProbeEvery = 32;  // units at max - 1 between probes
  static constexpr std::uint32_t kProbe = 4;        // units a probe of max
  static constexpr double kMargin = 1.03;           // a preference changes past 3%

  explicit DraftSchedule(std::uint32_t maximum = 3, double relative_cost = 1.16);

  // The depth of the request's next unit from its learned drafter.
  std::uint32_t Choose() const;
  // A learned drafter's unit of `depth` drafts whose verify kept `kept` rows
  // (its anchor and the accepted drafts, 1 to depth + 1); `complete`: not
  // cut (see above).
  void Observe(std::uint32_t depth, std::uint32_t kept, bool complete = true);
  // Judged drafts outside the depth choice (a block drafter's verdict, a
  // sampled request's): the profile learns them, the depth's state does not
  // move.
  void ObserveDrafts(ProposalSource source, std::uint32_t proposed, std::uint32_t accepted) {
    profile_.Observe(source, proposed, accepted);
  }

  const AcceptanceProfile& profile() const { return profile_; }
  std::uint32_t maximum() const { return maximum_; }
  std::uint32_t minimum() const { return minimum_; }
  double relative_cost() const { return relative_cost_; }
  // The same state at another relative cost (a calibration measured since
  // it was saved, D-103); an invalid cost keeps its own.
  DraftSchedule WithCost(double relative_cost) const;

  bool operator==(const DraftSchedule&) const = default;

  // Its whole state as words (a kept conversation's record, D-105), and
  // back: Load refuses words that no state Save could give.
  static constexpr std::size_t kProfileWords =
      AcceptanceProfile::kSourceCount * ((2 * AcceptanceProfile::kMaxDepth) + 1);
  static constexpr std::size_t kWords = 7 + kProfileWords;
  std::array<std::uint64_t, kWords> Save() const;
  static std::optional<DraftSchedule> Load(std::span<const std::uint64_t> words);

 private:
  std::uint32_t maximum_;
  std::uint32_t minimum_;
  std::uint32_t preferred_;
  double relative_cost_;
  std::uint32_t units_ = 0;  // complete units observed, counted to kExplore
  std::uint32_t since_probe_ = 0;
  std::uint32_t probe_left_ = 0;
  AcceptanceProfile profile_;
};

// Generalized acceptance-per-cost target verify-width selector.
//
// Decouples a drafter's full draft width (e.g. a block drafter's trained
// block) from the target verify prefix width w in [0, max_depth] (verifying
// 1 + w target rows), chosen pre-draft so w == 0 skips running the drafter
// completely (plain 1-token target decode). Chooses
//
//   w* = argmax_{w in buckets} ExpectedTokens(w) / VerifyCost(w, C, band)
//
// where ExpectedTokens(w) comes from AcceptanceProfile. VerifyCost(w, C, band)
// prices w == 0 (drafter skipped) separately at `plain_ms`, and w >= 1 (fixed
// drafter pass + target verify of 1 + w rows) via a per-(wave_width,
// context_band) linear cost model c_0 + c_1 * w calibrated via OLS once >=
// kMinOlsWidths distinct positive widths are observed, falling back to an
// anchored wave-width- and context-band-aware analytical prior before then.
//
// Zero-regression guards:
// - Cold-start / short-prompt guard: on C == 1 with past < kShortPromptLimit,
//   stays at max_depth until the profile has observed >= kColdStartSteps steps.
// - Multi-slot compact cap: on C >= 4, caps candidate widths to
//   kCompactWaveCap unless the wave's expected tokens at that width already
//   reaches kHighAcceptanceE3.
// - Hopeless-width pruning: never probes a wider width w > w* whose optimistic
//   upper bound E_opt(w) / Cost(w) cannot beat E(w*) / Cost(w*).
// - Repayment-bound backoff: probing a wider non-hopeless width backs off
//   exponentially when probes fail to beat w*, bounded by the probe's relative
//   cost overhead.
class VerifyWidthSelector {
 public:
  static constexpr std::uint32_t kMaxDepth = 16;
  static constexpr std::uint32_t kMaxWaveWidth = 8;
  static constexpr std::size_t kContextBands = 4;
  static constexpr std::uint32_t kShortPromptLimit = 2048;
  static constexpr std::uint64_t kColdStartSteps = 4;
  static constexpr std::size_t kMinOlsWidths = 3;
  static constexpr std::uint32_t kBaseProbeInterval = 16;
  static constexpr std::uint32_t kMaxProbeInterval = 256;
  static constexpr std::uint32_t kCompactWaveCap = 3;
  static constexpr std::uint32_t kBlockCompactWaveCap = 7;
  // Minimum mean per-position acceptance rate at ref_w to lift the C>=4 compact
  // cap (1.0 + 0.80 * ref_w -> 3.4 at ref_w=3, 6.6 at ref_w=7).
  static constexpr double kHighAcceptanceRate = 0.80;
  static constexpr double kHighAcceptanceE3 = 3.4;
  static constexpr std::uint8_t kMaxPlainProbeAttempts = 5;
  // Plain-fallback hysteresis: stay on the narrowest profitable speculative
  // bucket (e.g. b = 1..2) when plain decode is within 5% of speculation, and
  // require kPlainHysteresisSteps consecutive >=5% plain wins before exiting
  // active speculation unless plain wins clearly (>= 9%).
  static constexpr double kPlainHysteresisMargin = 1.05;
  static constexpr double kPlainImmediateMargin = 1.09;
  static constexpr std::uint32_t kPlainHysteresisSteps = 3;

  struct LinearCost {
    double plain_ms = 0.85;         // w == 0 cost (drafter skipped, plain 1-row target decode)
    double c0 = 1.0;                // w >= 1 intercept (fixed drafter pass + base verify floor)
    double c1 = 0.10;               // w >= 1 per-verify-row slope
    bool calibrated = false;        // true when w >= 1 OLS is calibrated
    bool plain_calibrated = false;  // true when w == 0 plain_ms is calibrated
    double At(std::uint32_t w) const noexcept {
      return w == 0U ? plain_ms : (c0 + (c1 * static_cast<double>(w)));
    }
  };

  struct PersistedCostCell {
    std::uint32_t wave_width = 0;    // 1..kMaxWaveWidth
    std::uint32_t context_band = 0;  // 0..kContextBands - 1
    double plain_ms = 0.0;           // > 0 when plain_calibrated
    double c0 = 0.0;                 // > 0 when calibrated
    double c1 = 0.0;                 // >= 0 when calibrated
    bool calibrated = false;
    bool plain_calibrated = false;
    bool operator==(const PersistedCostCell&) const = default;
  };

  struct Selection {
    std::uint32_t width = 0;  // chosen draft prefix w (target verifies 1 + w rows)
    bool probing = false;     // true when probing a wider bucket than the argmax
    bool cold_start = false;  // true when held by the cold-start guard
  };

  explicit VerifyWidthSelector(std::uint32_t max_depth = 7, bool autoregressive = false,
                               bool is_moe = false, bool anchor_block = false);

  std::span<const std::uint32_t> buckets() const noexcept { return buckets_; }
  std::uint32_t max_depth() const noexcept { return max_depth_; }
  bool is_moe() const noexcept { return is_moe_; }
  bool full_block() const noexcept { return dense_anchor_block_; }
  std::uint32_t compact_wave_cap(std::size_t live_units = 1U) const noexcept {
    if (dense_anchor_block_) {
      return live_units <= 64U / (1U + max_depth_) ? max_depth_ : 0U;
    }
    return autoregressive_ ? kCompactWaveCap : kBlockCompactWaveCap;
  }

  static std::size_t ContextBand(std::uint32_t past_positions) noexcept;

  static constexpr std::uint32_t MoeBlockCap(std::uint32_t width, std::size_t band) noexcept {
    if (width <= 1U) return band >= 2U ? 3U : 5U;
    // C4 prewarms up to four rows per owner including the anchor (M=16).
    return width == 3U ? 2U : 3U;
  }

  static constexpr std::uint32_t MoeColdStartCap(std::uint32_t width, std::size_t band) noexcept {
    return std::min(4U, MoeBlockCap(width, band));
  }

  // Share 16 verify rows, including anchors, only during adaptive startup.
  std::uint32_t JoinedDepth(std::uint32_t depth, std::size_t owners,
                            std::size_t band) const noexcept;

  LinearCost CostModel(std::uint32_t wave_width, std::size_t context_band) const noexcept;

  double VerifyCost(std::uint32_t width, std::uint32_t wave_width,
                    std::size_t context_band) const noexcept {
    return CostModel(wave_width, context_band).At(width);
  }

  // Per-total-draft-row wave cost table `costs[r]` (`r` in
  // `0 .. wave_width * max_rows_per_slot`) for ChooseWaveConfidenceBudgets /
  // ChooseSnappedWaveConfidenceBudgets, built from live observed per-bucket
  // EMA timings with CostModel fallback.
  std::vector<double> WaveRowCosts(std::uint32_t wave_width, std::size_t context_band,
                                   std::uint32_t max_rows_per_slot) const;

  // Uniform, prewarmed admission. Multi-owner waves need a fit at their own
  // width. An empty result leaves the caller's confidence floor in effect.
  std::vector<std::uint32_t> AdmitMoeConfidence(std::span<const std::span<const float>> confidences,
                                                std::uint32_t wave_width, std::size_t context_band,
                                                float min_confidence) const;

  bool IsHopeless(std::span<const AcceptanceProfile* const> profiles, std::uint32_t current,
                  std::uint32_t wider, std::uint32_t wave_width,
                  std::size_t context_band) const noexcept;

  Selection Choose(std::span<const AcceptanceProfile* const> profiles,
                   std::uint32_t max_past_positions, std::uint32_t max_allowed_width,
                   bool allow_plain = true) const;

  void ObserveStep(std::span<const AcceptanceProfile* const> profiles,
                   std::uint32_t max_past_positions, Selection chosen, bool ceiling_clipped = false,
                   bool allow_plain = true);

  void ObserveCost(std::uint32_t wave_width, std::size_t context_band, std::uint32_t width,
                   double duration_ms, bool steady = true) noexcept;

  // Records a drafter-free verify-only step timing (e.g., uniform history-copy
  // preemption verifying `1 + history_drafts` rows without running a drafter).
  // When `c1` is calibrated, derives `plain_ms = max(0.01, step_ms - c1 * w_h)`
  // (clamped `< c0` when `step_ms < c0`) and marks `plain_calibrated = true`
  // without needing a dedicated `w == 0` plain-decode probe.
  void ObserveVerifyOnlyCost(std::uint32_t wave_width, std::size_t context_band,
                             std::uint32_t history_drafts, double step_ms) noexcept;

  // Exports calibrated cells (plain_calibrated || calibrated) for persistence
  // across restarts/swaps, and seeds cells from persisted cost models so model
  // swaps start warm with the measured hardware verify slope.
  std::vector<PersistedCostCell> ExportCosts() const;
  void SeedCosts(std::span<const PersistedCostCell> cells) noexcept;

  // Resets C=1 probe state completely; for multi-slot waves (C >= 2) where
  // plain decode already won (last_best_width == 0), resets steps_since_probe
  // and ceiling_hits while preserving the learned backoff_interval across
  // requests.
  void ResetProbeState() noexcept;

 private:
  struct WidthTiming {
    double mean_ms = 0.0;
    std::uint32_t count = 0;
  };
  struct VerifyOnlyTiming {
    double mean_ms = 0.0;
    double mean_drafts = 0.0;
    std::uint32_t count = 0;
  };
  struct CostCell {
    std::array<WidthTiming, kMaxDepth + 1> timings{};
    VerifyOnlyTiming verify_only{};
    WidthTiming derived_plain{};
    std::uint8_t plain_probe_attempts = 0;
    double seeded_plain_ms = 0.0;
    double seeded_c0 = 0.0;
    double seeded_c1 = 0.0;
    bool seeded_calibrated = false;
    bool seeded_plain = false;
  };
  struct ProbeState {
    std::uint32_t steps_since_probe = 0;
    std::uint32_t backoff_interval = kBaseProbeInterval;
    std::uint32_t last_best_width = 0;
    std::uint32_t ceiling_hits = 0;
    std::uint32_t plain_win_streak = 0;
  };

  std::uint32_t EffectiveCap(std::span<const AcceptanceProfile* const> profiles,
                             std::uint32_t wave_width, std::size_t context_band,
                             std::uint32_t max_allowed_width) const noexcept;
  std::uint32_t BestBucket(std::span<const AcceptanceProfile* const> profiles,
                           std::uint32_t wave_width, std::size_t context_band, std::uint32_t cap,
                           bool allow_plain = true) const noexcept;
  double PlainAdvantageRatio(std::span<const AcceptanceProfile* const> profiles,
                             std::uint32_t wave_width, std::size_t context_band,
                             std::uint32_t best_pos_w) const noexcept;

  std::uint32_t max_depth_;
  bool autoregressive_ = false;
  bool is_moe_ = false;
  bool dense_anchor_block_ = false;
  std::vector<std::uint32_t> buckets_;
  std::array<std::array<CostCell, kContextBands>, kMaxWaveWidth> costs_{};
  std::array<ProbeState, kMaxWaveWidth> probes_{};
};

// Runtime-measured drafter-free verify cost table across canonical power-of-two
// row buckets ({1, 2, 4, 8, 16} rows -> {0, 1, 3, 7, 15} drafts) indexed by
// (wave_width, context_band).
//
// Calibrated online from steady plain-decode steps (bucket 0) and drafter-free
// verify steps (history-only, uniform history preemption, or plain probes),
// providing monotone cost estimation with linear interpolation for bracketed
// unobserved buckets, slope or wave-scaled bandwidth-prior extrapolation for
// wider/narrower unobserved buckets, and exponential probe backoff for
// 1-step exploration of unsettled wider buckets.
//
// A bucket settles at its second sample. Timing noise is one-sided (a cold
// first replay, a neighbour's kernels, a clock ramp only slow a wave), so a
// bucket's first two samples keep the faster, and an unsettled bucket is
// explored again as if unobserved: one slow first sample must not price a
// wider bucket out for the rest of a service (M6 F50: Nemotron Bolt's C1
// decode ran at 8 rows instead of 16 in a third of its starts). A persisted
// cost seeds a bucket as one sample, so the next service confirms it once.
class VerifyBucketCosts {
 public:
  static constexpr std::uint32_t kMaxWaveWidth = VerifyWidthSelector::kMaxWaveWidth;
  static constexpr std::size_t kContextBands = VerifyWidthSelector::kContextBands;
  static constexpr std::size_t kBuckets = 5;
  static constexpr std::array<std::uint32_t, kBuckets> kBucketDrafts{0U, 1U, 3U, 7U, 15U};
  static constexpr std::array<std::uint32_t, kBuckets> kBucketRows{1U, 2U, 4U, 8U, 16U};
  static constexpr double kEmaAlpha = 0.25;
  static constexpr double kPriorSlopePerRow = 0.025;
  static constexpr double kMonotoneFloor = 0.98;
  // A persisted cost counts as one sample; a bucket settles at its second.
  static constexpr std::uint32_t kSeededCount = 1;
  static constexpr std::uint32_t kSettledCount = 2;

  struct PersistedCell {
    std::uint32_t wave_width = 0;    // 1..kMaxWaveWidth
    std::uint32_t context_band = 0;  // 0..kContextBands - 1
    std::array<double, kBuckets> bucket_ms{};
    std::uint8_t observed_mask = 0;  // bit k set when bucket k is valid
    bool operator==(const PersistedCell&) const = default;
  };

  static constexpr std::size_t BucketIndex(std::uint32_t drafts) noexcept {
    if (drafts == 0U) return 0U;
    if (drafts == 1U) return 1U;
    if (drafts <= 3U) return 2U;
    if (drafts <= 7U) return 3U;
    return 4U;
  }

  void Observe(std::uint32_t wave_width, std::size_t context_band, std::uint32_t drafts,
               double step_ms) noexcept;

  double EstimateMs(std::uint32_t wave_width, std::size_t context_band, std::size_t bucket,
                    double fallback_plain_ms = 0.0, double fallback_c1 = 0.0) const noexcept;

  bool IsObserved(std::uint32_t wave_width, std::size_t context_band,
                  std::size_t bucket) const noexcept;
  // Observed at least kSettledCount times (a persisted seed counts once).
  bool IsSettled(std::uint32_t wave_width, std::size_t context_band,
                 std::size_t bucket) const noexcept;
  // The bucket's cost as the other buckets predict it, its own samples set
  // aside: what an exploration probe of an unsettled bucket is weighed by.
  double ProbeEstimateMs(std::uint32_t wave_width, std::size_t context_band,
                         std::size_t bucket) const noexcept;
  bool HasAnyObserved(std::uint32_t wave_width, std::size_t context_band) const noexcept;
  std::uint32_t Count(std::uint32_t wave_width, std::size_t context_band,
                      std::size_t bucket) const noexcept;

  bool ShouldProbe(std::uint32_t wave_width, std::size_t context_band,
                   std::size_t bucket) const noexcept;
  void RecordProbe(std::uint32_t wave_width, std::size_t context_band, std::size_t bucket,
                   bool won) noexcept;
  void TickStep(std::uint32_t wave_width, std::size_t context_band) noexcept;
  void ResetProbeState() noexcept;

  std::vector<PersistedCell> ExportCosts() const;
  void SeedCosts(std::span<const PersistedCell> cells) noexcept;

 private:
  struct BucketStat {
    double ema_ms = 0.0;
    std::uint32_t count = 0;
    std::uint32_t probe_interval = 1;
    std::uint32_t steps_since_probe = 1;
  };
  struct Cell {
    std::array<BucketStat, kBuckets> buckets{};
  };

  double EstimateFromCell(const Cell& cell, std::uint32_t wave_width,
                          std::size_t bucket) const noexcept;

  std::array<std::array<Cell, kContextBands>, kMaxWaveWidth> cells_{};
};

}  // namespace llmp::execution

#endif  // LLMP_EXECUTION_DRAFT_SCHEDULE_H_
