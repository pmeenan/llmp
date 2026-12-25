// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "execution/draft_schedule.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <utility>

#include "execution/confidence_budget.h"

namespace llmp::execution {

namespace {

constexpr double kDefaultCost = 1.16;
bool ValidCost(double cost) { return std::isfinite(cost) && cost > 0; }

}  // namespace

DraftSchedule::DraftSchedule(std::uint32_t maximum, double relative_cost)
    : maximum_(std::clamp(maximum, 1U, static_cast<std::uint32_t>(AcceptanceProfile::kMaxDepth))),
      minimum_(std::max(1U, maximum_ - 1)),
      preferred_(maximum_),
      relative_cost_(ValidCost(relative_cost) ? relative_cost : kDefaultCost) {}

std::uint32_t DraftSchedule::Choose() const {
  if (minimum_ == maximum_ || units_ < kExplore || probe_left_ > 0) return maximum_;
  return preferred_;
}

void DraftSchedule::Observe(std::uint32_t depth, std::uint32_t kept, bool complete) {
  if (!complete || depth == 0 || depth > maximum_ || kept == 0 || kept > depth + 1) return;
  // A unit of another depth than the schedule's choice (a wave's shared
  // depth cap, a context's end) still teaches the profile; only the
  // schedule's own units move its explore and probe counts.
  const bool own = depth == Choose();
  profile_.Observe(ProposalSource::kLearnedDrafter, depth, kept - 1);
  if (minimum_ == maximum_ || !own) return;
  if (units_ < kExplore) ++units_;
  if (units_ < kExplore) return;
  bool probed = false;
  if (probe_left_ > 0) {
    --probe_left_;
    probed = true;
  }
  // Expected tokens a unit for its cost: max - 1 at 1, max at relative_cost.
  const double shorter = profile_.ExpectedTokens(ProposalSource::kLearnedDrafter, minimum_);
  const double longer =
      profile_.ExpectedTokens(ProposalSource::kLearnedDrafter, maximum_) / relative_cost_;
  if (preferred_ == maximum_ && shorter > kMargin * longer) {
    preferred_ = minimum_;
    since_probe_ = 0;
    return;
  }
  if (preferred_ == minimum_ && longer > kMargin * shorter) preferred_ = maximum_;
  if (preferred_ == maximum_) {
    since_probe_ = 0;
    probe_left_ = 0;
    return;
  }
  // At max - 1 the deepest's acceptance is not observed: probe it, every
  // kProbeEvery units of max - 1 (a probe's own units do not count).
  if (!probed && ++since_probe_ >= kProbeEvery) {
    since_probe_ = 0;
    probe_left_ = kProbe;
  }
}

DraftSchedule DraftSchedule::WithCost(double relative_cost) const {
  DraftSchedule out = *this;
  if (ValidCost(relative_cost)) out.relative_cost_ = relative_cost;
  return out;
}

std::array<std::uint64_t, DraftSchedule::kWords> DraftSchedule::Save() const {
  std::array<std::uint64_t, kWords> words{};
  words[0] = maximum_;
  words[1] = minimum_;
  words[2] = preferred_;
  words[3] = std::bit_cast<std::uint64_t>(relative_cost_);
  words[4] = units_;
  words[5] = since_probe_;
  words[6] = probe_left_;
  const AcceptanceProfile::State state = profile_.Save();
  std::size_t at = 7;
  for (std::size_t s = 0; s < AcceptanceProfile::kSourceCount; ++s) {
    for (const double p : state.conditional[s]) words[at++] = std::bit_cast<std::uint64_t>(p);
    for (const std::uint64_t n : state.seen[s]) words[at++] = n;
    words[at++] = state.steps[s];
  }
  return words;
}

std::optional<DraftSchedule> DraftSchedule::Load(std::span<const std::uint64_t> words) {
  if (words.size() != kWords || words[0] < 1 || words[0] > AcceptanceProfile::kMaxDepth) {
    return std::nullopt;
  }
  const auto cost = std::bit_cast<double>(words[3]);
  DraftSchedule out(static_cast<std::uint32_t>(words[0]), cost);
  if (out.relative_cost_ != cost || words[1] != out.minimum_ ||
      (words[2] != out.minimum_ && words[2] != out.maximum_) || words[4] > kExplore ||
      words[5] >= kProbeEvery || words[6] > kProbe ||
      (words[2] == out.maximum_ && (words[5] != 0 || words[6] != 0)) ||
      (words[4] < kExplore && words[2] != out.maximum_) || (words[6] != 0 && words[5] != 0) ||
      (out.minimum_ == out.maximum_ && words[4] != 0)) {
    return std::nullopt;
  }
  out.preferred_ = static_cast<std::uint32_t>(words[2]);
  out.units_ = static_cast<std::uint32_t>(words[4]);
  out.since_probe_ = static_cast<std::uint32_t>(words[5]);
  out.probe_left_ = static_cast<std::uint32_t>(words[6]);
  AcceptanceProfile::State state{};
  std::size_t at = 7;
  for (std::size_t s = 0; s < AcceptanceProfile::kSourceCount; ++s) {
    for (double& p : state.conditional[s]) p = std::bit_cast<double>(words[at++]);
    for (std::uint64_t& n : state.seen[s]) n = words[at++];
    state.steps[s] = words[at++];
  }
  if (!out.profile_.Load(state)) return std::nullopt;
  return out;
}

namespace {

double ExpectedTokensExtended(const AcceptanceProfile& profile, ProposalSource source,
                              std::size_t width) noexcept {
  constexpr std::size_t kMax = AcceptanceProfile::kMaxDepth;
  if (width <= kMax) return profile.ExpectedTokens(source, width);
  double expected = 1.0;
  double product = 1.0;
  for (std::size_t d = 1; d <= width; ++d) {
    product *= profile.Conditional(source, std::min(d, kMax));
    expected += product;
  }
  return expected;
}

double AvgExpectedTokens(std::span<const AcceptanceProfile* const> profiles,
                         std::uint32_t width) noexcept {
  double sum = 0.0;
  std::size_t n = 0;
  for (const AcceptanceProfile* p : profiles) {
    if (p == nullptr) continue;
    sum += ExpectedTokensExtended(*p, ProposalSource::kLearnedDrafter, width);
    ++n;
  }
  return n > 0 ? sum / static_cast<double>(n) : 1.0;
}

double AvgPrefixSurvival(std::span<const AcceptanceProfile* const> profiles,
                         std::uint32_t width) noexcept {
  double sum = 0.0;
  std::size_t n = 0;
  for (const AcceptanceProfile* p : profiles) {
    if (p == nullptr) continue;
    double surv = 1.0;
    for (std::uint32_t d = 1; d <= width; ++d) {
      surv *= p->Conditional(ProposalSource::kLearnedDrafter,
                             std::min<std::size_t>(d, AcceptanceProfile::kMaxDepth));
    }
    sum += surv;
    ++n;
  }
  return n > 0 ? sum / static_cast<double>(n) : 0.0;
}

std::size_t WaveIndex(std::uint32_t wave_width) noexcept {
  return static_cast<std::size_t>(std::clamp(wave_width, 1U, VerifyWidthSelector::kMaxWaveWidth)) -
         1U;
}

// Unshrunk empirical expected tokens during cold start (n < kMemory), removing
// AcceptanceProfile's weight-1 0.5 prior drag so high-acceptance code (e.g.
// 2/3 or 80-85% acceptance) never exits cold start prematurely.
double AvgEmpiricalExpectedTokens(std::span<const AcceptanceProfile* const> profiles,
                                  std::uint32_t width) noexcept {
  constexpr std::size_t kMax = AcceptanceProfile::kMaxDepth;
  double sum = 0.0;
  std::size_t count = 0;
  for (const AcceptanceProfile* p : profiles) {
    if (p == nullptr) continue;
    double expected = 1.0;
    double product = 1.0;
    for (std::uint32_t d = 1; d <= width; ++d) {
      const std::size_t depth = std::min<std::size_t>(d, kMax);
      const std::uint64_t seen = p->Seen(ProposalSource::kLearnedDrafter, depth);
      double cond = p->Conditional(ProposalSource::kLearnedDrafter, depth);
      if (seen > 0U && static_cast<double>(seen) < AcceptanceProfile::kMemory) {
        const auto n = static_cast<double>(seen);
        cond =
            std::clamp(((cond * (n + 1.0)) - AcceptanceProfile::kDefaultConditional) / n, 0.0, 1.0);
      }
      product *= cond;
      expected += product;
    }
    sum += expected;
    ++count;
  }
  return count > 0 ? sum / static_cast<double>(count) : 1.0;
}

std::uint32_t RepaymentInterval(const VerifyWidthSelector::LinearCost& cost, std::uint32_t base_w,
                                std::uint32_t probe_w) noexcept {
  const double cost_base = cost.At(base_w);
  const double cost_probe = cost.At(probe_w);
  const double overhead = cost_base > 0.0 ? std::max(0.0, (cost_probe / cost_base) - 1.0) : 0.0;
  // Cap worst-case probe overhead at ~2% via repayment-bound spacing.
  constexpr double kMaxProbeOverheadFraction = 0.02;
  const double raw_repayment = std::ceil(overhead / kMaxProbeOverheadFraction);
  if (!std::isfinite(raw_repayment) ||
      raw_repayment >= static_cast<double>(VerifyWidthSelector::kMaxProbeInterval)) {
    return VerifyWidthSelector::kMaxProbeInterval;
  }
  return static_cast<std::uint32_t>(std::max(0.0, raw_repayment));
}

}  // namespace

VerifyWidthSelector::VerifyWidthSelector(std::uint32_t max_depth, bool autoregressive, bool is_moe,
                                         bool anchor_block)
    : max_depth_(std::clamp(max_depth, 1U, kMaxDepth)),
      autoregressive_(autoregressive),
      is_moe_(is_moe),
      dense_anchor_block_(anchor_block && !autoregressive && !is_moe) {
  if (dense_anchor_block_) {
    // Every row participates in the non-causal draft. Only a full block or plain decode is valid.
    buckets_ = {0U, max_depth_};
    return;
  }
  static constexpr std::array<std::uint32_t, 9> kCanonicalBuckets{0U, 1U, 2U,  3U, 4U,
                                                                  5U, 7U, 11U, 15U};
  buckets_.reserve(kCanonicalBuckets.size() + 1U);
  for (const std::uint32_t b : kCanonicalBuckets) {
    if (b <= max_depth_) buckets_.push_back(b);
  }
  if (buckets_.empty() || buckets_.back() != max_depth_) buckets_.push_back(max_depth_);
}

std::size_t VerifyWidthSelector::ContextBand(std::uint32_t past_positions) noexcept {
  if (past_positions < kShortPromptLimit) return 0U;
  if (past_positions < 8192U) return 1U;
  if (past_positions < 32768U) return 2U;
  return 3U;
}

std::uint32_t VerifyWidthSelector::JoinedDepth(std::uint32_t depth, std::size_t owners,
                                               std::size_t band) const noexcept {
  if (owners < 2 || full_block()) return depth;
  if (owners > 8) return 0;  // No room for one proposal per anchor.
  const auto wave = static_cast<std::uint32_t>(owners);
  if (CostModel(wave, band).calibrated) return depth;
  // Even a single narrow width can finish startup. Waiting for the OLS
  // fit here would prevent wider probes from ever collecting its samples.
  const auto& cell = costs_[WaveIndex(wave)][std::min(band, kContextBands - 1)];
  std::uint64_t samples = 0;
  for (const auto& timing : cell.timings) samples += timing.count;
  return samples >= kColdStartSteps ? depth : std::min(depth, 16U / wave - 1U);
}

VerifyWidthSelector::LinearCost VerifyWidthSelector::CostModel(
    std::uint32_t wave_width, std::size_t context_band) const noexcept {
  const std::uint32_t c = std::clamp(wave_width, 1U, kMaxWaveWidth);
  const std::size_t band = std::min(context_band, kContextBands - 1U);
  // For w >= 1, both c_0 (fixed draft pass + base C-row verify floor) and c_1
  // scale with C, so c_1 / c_0 stays near ~0.11 across wave widths while
  // context band adds KV-read slope; C >= 4's compact cap separately bounds
  // C * (1 + w). For w == 0 (drafter skipped), plain_ms is strictly smaller
  // than c_0 because no drafter forward pass runs.
  const double prior_plain_ratio =
      dense_anchor_block_ ? 0.88 : std::max(0.65, 0.85 - (0.015 * static_cast<double>(c - 1U)));

  const auto has_pos_obs = [](const CostCell& other) noexcept {
    if (other.seeded_calibrated) return true;
    for (std::size_t w = 1; w < other.timings.size(); ++w) {
      if (other.timings[w].count > 0U) return true;
    }
    return false;
  };
  const auto fit_direct = [&](std::size_t b) noexcept -> LinearCost {
    const double base_slope = dense_anchor_block_ ? 0.008 * static_cast<double>(c)
                              : (is_moe_ && !autoregressive_)
                                  ? (0.16 * static_cast<double>(c))
                                  : (0.11 + (0.005 * static_cast<double>(c - 1U)));
    const double b_prior_c1 = base_slope * (1.0 + (0.15 * static_cast<double>(b)));
    const CostCell& cell = costs_[WaveIndex(c)][b];
    const bool has_live_plain = cell.timings[0].count > 0U &&
                                std::isfinite(cell.timings[0].mean_ms) &&
                                cell.timings[0].mean_ms > 1e-6;
    const bool has_derived_plain = cell.derived_plain.count > 0U &&
                                   std::isfinite(cell.derived_plain.mean_ms) &&
                                   cell.derived_plain.mean_ms > 1e-6;
    bool has_plain = has_live_plain || has_derived_plain || cell.seeded_plain;
    double observed_plain_ms =
        has_live_plain ? cell.timings[0].mean_ms
                       : (has_derived_plain ? cell.derived_plain.mean_ms : cell.seeded_plain_ms);

    // Fit OLS strictly over positive widths w >= 1 (which include the fixed
    // drafter pass); w == 0 is priced separately at plain_ms.
    std::size_t n_pos = 0;
    double sum_w = 0.0;
    double sum_y = 0.0;
    double anchor_c0_sum = 0.0;
    for (std::size_t w = 1; w < cell.timings.size(); ++w) {
      if (cell.timings[w].count == 0U) continue;
      ++n_pos;
      sum_w += static_cast<double>(w);
      sum_y += cell.timings[w].mean_ms;
      anchor_c0_sum += cell.timings[w].mean_ms / (1.0 + (b_prior_c1 * static_cast<double>(w)));
    }

    double c0 = 1.0;
    double c1 = b_prior_c1;
    bool calibrated = false;

    const bool two_widths =
        is_moe_ && !autoregressive_ && std::min(max_depth_, MoeBlockCap(c, b)) == 2U;
    if (n_pos >= (two_widths ? 2U : kMinOlsWidths)) {
      const double mean_w = sum_w / static_cast<double>(n_pos);
      const double mean_y = sum_y / static_cast<double>(n_pos);
      double s_ww = 0.0;
      double s_wy = 0.0;
      for (std::size_t w = 1; w < cell.timings.size(); ++w) {
        if (cell.timings[w].count == 0U) continue;
        const double dw = static_cast<double>(w) - mean_w;
        const double dy = cell.timings[w].mean_ms - mean_y;
        s_ww += dw * dw;
        s_wy += dw * dy;
      }
      if (s_ww > 1e-12) {
        double fit_c1 = s_wy / s_ww;
        double fit_c0 = mean_y - (fit_c1 * mean_w);
        if (fit_c1 < 0.0) {
          fit_c1 = 0.0;
          fit_c0 = mean_y;
        }
        if (std::isfinite(fit_c0) && std::isfinite(fit_c1) && fit_c0 > 1e-6) {
          c0 = fit_c0;
          c1 = fit_c1;
          calibrated = true;
        }
      }
    }

    if (!calibrated) {
      if (cell.seeded_calibrated) {
        c0 = cell.seeded_c0;
        c1 = cell.seeded_c1;
        calibrated = true;
      } else if (n_pos > 0U) {
        bool anchored = false;
        if (is_moe_ && !autoregressive_ && has_plain) {
          const double plain_c0 = observed_plain_ms / prior_plain_ratio;
          const double mean_pos_w = sum_w / static_cast<double>(n_pos);
          const double mean_pos_y = sum_y / static_cast<double>(n_pos);
          if (std::isfinite(plain_c0) && std::isfinite(mean_pos_y) && plain_c0 > 1e-6 &&
              mean_pos_y > plain_c0 * 1.05 && mean_pos_w > 0.0) {
            c0 = plain_c0;
            c1 = (mean_pos_y - plain_c0) / mean_pos_w;
            anchored = true;
          }
        }
        if (!anchored) {
          const double anchored_c0 = anchor_c0_sum / static_cast<double>(n_pos);
          if (std::isfinite(anchored_c0) && anchored_c0 > 1e-6) {
            c0 = anchored_c0;
            c1 = anchored_c0 * b_prior_c1;
          }
        }
      } else if (has_plain) {
        c0 = observed_plain_ms / prior_plain_ratio;
        c1 = c0 * b_prior_c1;
      }
    }

    if (!has_plain && !autoregressive_ && calibrated && cell.verify_only.count > 0U &&
        std::isfinite(cell.verify_only.mean_ms) && cell.verify_only.mean_ms > 1e-6) {
      double derived =
          std::max(0.01, cell.verify_only.mean_ms - (c1 * cell.verify_only.mean_drafts));
      if (cell.verify_only.mean_ms < c0) {
        derived = std::min(derived, std::nextafter(c0, 0.0));
      }
      if (std::isfinite(derived) && derived > 1e-6) {
        observed_plain_ms = derived;
        has_plain = true;
      }
    }

    const double plain_ms = has_plain ? observed_plain_ms : (prior_plain_ratio * c0);
    return LinearCost{.plain_ms = plain_ms,
                      .c0 = c0,
                      .c1 = c1,
                      .calibrated = calibrated,
                      .plain_calibrated = has_plain};
  };

  LinearCost direct = fit_direct(band);
  const CostCell& cell = costs_[WaveIndex(c)][band];
  if (!direct.calibrated && !has_pos_obs(cell)) {
    // Nearest-band fallback at the same wave width when this band has no
    // positive-width observations yet, so crossing a context-band boundary
    // preserves the measured draft+verify vs plain ratio without exporting
    // fabricated bands as calibrated.
    for (std::size_t delta = 1U; delta < kContextBands; ++delta) {
      std::optional<std::size_t> neighbor;
      if (band >= delta && has_pos_obs(costs_[WaveIndex(c)][band - delta])) {
        neighbor = band - delta;
      } else if (band + delta < kContextBands && has_pos_obs(costs_[WaveIndex(c)][band + delta])) {
        neighbor = band + delta;
      }
      if (!neighbor) continue;
      const LinearCost nb = fit_direct(*neighbor);
      if (direct.plain_calibrated && nb.plain_ms > 1e-6) {
        const double scale = direct.plain_ms / nb.plain_ms;
        direct.c0 = nb.c0 * scale;
        direct.c1 = nb.c1 * scale;
      } else {
        direct.plain_ms = nb.plain_ms;
        direct.c0 = nb.c0;
        direct.c1 = nb.c1;
      }
      break;
    }
  }
  return direct;
}

std::vector<double> VerifyWidthSelector::WaveRowCosts(std::uint32_t wave_width,
                                                      std::size_t context_band,
                                                      std::uint32_t max_rows_per_slot) const {
  const std::uint32_t c = std::clamp(wave_width, 1U, kMaxWaveWidth);
  const std::size_t band = std::min(context_band, kContextBands - 1U);
  const std::uint32_t max_b = std::min(max_rows_per_slot, max_depth_);
  const LinearCost cost = CostModel(c, band);
  if (!std::isfinite(cost.c0) || !(cost.c0 > 1e-6)) return {};
  const CostCell& cell = costs_[WaveIndex(c)][band];

  std::vector<std::pair<std::uint32_t, double>> points;
  points.reserve(std::size_t{max_b} + 1U);
  // Post-draft admission already paid the fixed drafter pass, so verifying 0
  // draft rows (1 anchor row per owner) still pays the draft + base-verify floor c0.
  points.emplace_back(0U, cost.c0);
  for (std::uint32_t b = 1U; b <= max_b; ++b) {
    const double cb = (b < cell.timings.size() && cell.timings[b].count > 0U &&
                       std::isfinite(cell.timings[b].mean_ms) && cell.timings[b].mean_ms > 1e-6)
                          ? cell.timings[b].mean_ms
                          : cost.At(b);
    if (!std::isfinite(cb) || !(cb > 1e-6)) continue;
    points.emplace_back(b * c, cb);
  }
  return BudgetCostsByTotalRows(points);
}

std::vector<std::uint32_t> VerifyWidthSelector::AdmitMoeConfidence(
    std::span<const std::span<const float>> confidences, std::uint32_t width,
    std::size_t context_band, float min_confidence) const {
  if (!is_moe_ || confidences.empty() || confidences.size() > width || width > kMaxWaveWidth)
    return {};
  if (width > 1U && !CostModel(width, context_band).calibrated) return {};
  std::uint32_t cap =
      autoregressive_ ? max_depth_ : std::min(max_depth_, MoeBlockCap(width, context_band));
  for (const auto rows : confidences) cap = std::min(cap, static_cast<std::uint32_t>(rows.size()));
  auto costs = WaveRowCosts(width, context_band, cap);
  if (costs.empty()) return {};
  // The optimizer indexes by neural rows. Each uniform bucket actually
  // verifies all owners, including those supplied by history.
  if (confidences.size() < width) {
    for (std::size_t b = 1; b <= cap; ++b) costs[b * confidences.size()] = costs[b * width];
  }
  const auto allowed = buckets().first(
      static_cast<std::size_t>(std::ranges::upper_bound(buckets(), cap) - buckets().begin()));
  return ChooseSnappedWaveConfidenceBudgets(confidences, costs, allowed, min_confidence);
}

bool VerifyWidthSelector::IsHopeless(std::span<const AcceptanceProfile* const> profiles,
                                     std::uint32_t current, std::uint32_t wider,
                                     std::uint32_t wave_width,
                                     std::size_t context_band) const noexcept {
  if (wider <= current) return true;
  const LinearCost cost = CostModel(wave_width, context_band);
  const CostCell& cell = costs_[WaveIndex(wave_width)][std::min(context_band, kContextBands - 1U)];
  const auto bucket_cost = [&](std::uint32_t w) noexcept -> double {
    if (w < cell.timings.size() && cell.timings[w].count > 0U &&
        std::isfinite(cell.timings[w].mean_ms) && cell.timings[w].mean_ms > 1e-6) {
      return cell.timings[w].mean_ms;
    }
    return cost.At(w);
  };
  const double cost_cur = bucket_cost(current);
  const double cost_wide = bucket_cost(wider);
  if (cost_cur <= 0.0 || cost_wide <= 0.0) return false;
  const double e_cur = AvgExpectedTokens(profiles, current);
  const double surv = AvgPrefixSurvival(profiles, current);
  const double e_opt = e_cur + (surv * static_cast<double>(wider - current));
  return (e_opt / cost_wide) <= (e_cur / cost_cur);
}

std::uint32_t VerifyWidthSelector::EffectiveCap(std::span<const AcceptanceProfile* const> profiles,
                                                std::uint32_t wave_width, std::size_t context_band,
                                                std::uint32_t max_allowed_width) const noexcept {
  std::uint32_t cap = std::min(max_depth_, max_allowed_width);
  if (is_moe_ && !autoregressive_) {
    cap = std::min(cap, MoeBlockCap(wave_width, context_band));
  }
  const std::uint32_t compact_cap = compact_wave_cap();
  if (wave_width >= 4U && cap > compact_cap) {
    const std::uint32_t ref_w = std::min(compact_cap, max_depth_);
    const double high_acc = 1.0 + (kHighAcceptanceRate * static_cast<double>(ref_w));
    if (AvgExpectedTokens(profiles, ref_w) < high_acc) {
      cap = compact_cap;
    }
  }
  return cap;
}

std::uint32_t VerifyWidthSelector::BestBucket(std::span<const AcceptanceProfile* const> profiles,
                                              std::uint32_t wave_width, std::size_t context_band,
                                              std::uint32_t cap, bool allow_plain) const noexcept {
  const LinearCost cost = CostModel(wave_width, context_band);
  const CostCell& cell = costs_[WaveIndex(wave_width)][std::min(context_band, kContextBands - 1U)];
  std::uint32_t best_w = 0;
  double best_rate = -1.0;
  for (const std::uint32_t w : buckets_) {
    if (w > cap) break;
    if (!allow_plain && w == 0U) continue;
    // Use direct observed mean for any bucket with >= 1 observation (M = 8 ->
    // 12 -> 16 -> 32 is non-linear across GEMV->GEMM and MoeCoop transitions);
    // fall back to the 2-parameter OLS line only for unobserved buckets.
    const double c = (w < cell.timings.size() && cell.timings[w].count > 0U &&
                      std::isfinite(cell.timings[w].mean_ms) && cell.timings[w].mean_ms > 1e-6)
                         ? cell.timings[w].mean_ms
                         : cost.At(w);
    if (c <= 0.0) continue;
    const double rate = AvgExpectedTokens(profiles, w) / c;
    // Strict > breaks ties in favour of the narrower width (less compute/memory).
    if (rate > best_rate) {
      best_rate = rate;
      best_w = w;
    }
  }
  if (!allow_plain && best_w == 0U && cap > 0U) {
    for (const std::uint32_t w : buckets_) {
      if (w > 0U && w <= cap) return w;
    }
    return 1U;
  }
  return best_w;
}

double VerifyWidthSelector::PlainAdvantageRatio(std::span<const AcceptanceProfile* const> profiles,
                                                std::uint32_t wave_width, std::size_t context_band,
                                                std::uint32_t best_pos_w) const noexcept {
  if (best_pos_w == 0U) return std::numeric_limits<double>::infinity();
  const LinearCost cost = CostModel(wave_width, context_band);
  const CostCell& cell = costs_[WaveIndex(wave_width)][std::min(context_band, kContextBands - 1U)];
  const auto bucket_cost = [&](std::uint32_t w) noexcept -> double {
    if (w < cell.timings.size() && cell.timings[w].count > 0U &&
        std::isfinite(cell.timings[w].mean_ms) && cell.timings[w].mean_ms > 1e-6) {
      return cell.timings[w].mean_ms;
    }
    return cost.At(w);
  };
  const double plain_c = bucket_cost(0U);
  const double pos_c = bucket_cost(best_pos_w);
  if (!(plain_c > 0.0) || !(pos_c > 0.0)) return std::numeric_limits<double>::infinity();
  const double plain_rate = 1.0 / plain_c;
  const double pos_rate = AvgExpectedTokens(profiles, best_pos_w) / pos_c;
  return pos_rate > 0.0 ? (plain_rate / pos_rate) : std::numeric_limits<double>::infinity();
}

VerifyWidthSelector::Selection VerifyWidthSelector::Choose(
    std::span<const AcceptanceProfile* const> profiles, std::uint32_t max_past_positions,
    std::uint32_t max_allowed_width, bool allow_plain) const {
  if (max_allowed_width == 0U || profiles.empty()) {
    return Selection{.width = 0U, .probing = false, .cold_start = false};
  }
  const auto wave_width = static_cast<std::uint32_t>(profiles.size());
  const std::size_t band = ContextBand(max_past_positions);

  std::uint64_t min_profile_steps = std::numeric_limits<std::uint64_t>::max();
  bool has_profile = false;
  for (const AcceptanceProfile* p : profiles) {
    if (p == nullptr) continue;
    has_profile = true;
    min_profile_steps = std::min(min_profile_steps, p->Steps(ProposalSource::kLearnedDrafter));
  }
  if (!has_profile) min_profile_steps = 0U;

  const CostCell& cell = costs_[WaveIndex(wave_width)][band];
  const bool has_direct_plain = cell.timings[0].count > 0U || cell.seeded_plain;

  if (dense_anchor_block_) {
    if (max_allowed_width < max_depth_ || compact_wave_cap(wave_width) == 0U)
      return Selection{.width = allow_plain ? 0U : std::min(max_depth_, max_allowed_width)};
    if (min_profile_steps < kColdStartSteps) {
      return Selection{.width = max_depth_, .cold_start = true};
    }
    // Wait for evidence of low acceptance before paying for a plain calibration wave.
    if (!has_direct_plain && AvgExpectedTokens(profiles, max_depth_) >= 1.35) {
      return Selection{.width = max_depth_};
    }
  }

  // Multi-slot (C >= 2) plain-first calibration: measure 1 steady plain wave
  // (w == 0) before running speculative cold-start or uncalibrated multi-slot
  // waves, since plain C2/C4 is cheap and avoids burning speculative waves and
  // graph captures before plain_ms is known.
  if (allow_plain && wave_width >= 2U && !has_direct_plain && !(is_moe_ && autoregressive_) &&
      cell.plain_probe_attempts < kMaxPlainProbeAttempts) {
    return Selection{.width = 0U, .probing = false, .cold_start = false};
  }

  // Cold-start guard: hold through band <= 2 (< 32K) for C == 1 (up to
  // max_depth), C == 2 for autoregressive drafters with max_depth <= 7, and
  // C <= 4 for parallel block drafters up to compact_wave_cap() (unless
  // measured draft/plain overhead c0 > 1.5 * plain_ms indicates contention);
  // cap to <= 3 for wider waves, autoregressive with max_depth > 7, or band >= 3.
  if (has_profile && min_profile_steps < kColdStartSteps) {
    // Parallel block drafters already paid the full draft cost for the block, so
    // cold-start up to compact_wave_cap() remains profitable through C=4 unless
    // verification baseline overhead (c0 > 1.5 * plain_ms) indicates contention.
    const std::uint32_t cold_max_wave = autoregressive_ ? 2U : 4U;
    bool full_cold_start = (wave_width <= cold_max_wave && band <= 2U);
    if (full_cold_start && wave_width >= 2U) {
      if (autoregressive_ && max_depth_ > 7U) {
        full_cold_start = false;
      } else {
        const LinearCost c1_cost = CostModel(1U, band);
        const LinearCost c2_cost = CostModel(2U, band);
        const LinearCost cw_cost = CostModel(wave_width, band);
        if ((c1_cost.plain_ms > 0.0 && c1_cost.c0 > 1.5 * c1_cost.plain_ms) ||
            (c2_cost.plain_ms > 0.0 && c2_cost.c0 > 1.5 * c2_cost.plain_ms) ||
            (cw_cost.plain_ms > 0.0 && cw_cost.c0 > 1.5 * cw_cost.plain_ms)) {
          full_cold_start = false;
        }
      }
    }
    std::uint32_t cap = std::min({max_depth_, max_allowed_width, 3U});
    if (full_cold_start) {
      cap = (!autoregressive_ && wave_width >= 2U)
                ? std::min({max_depth_, max_allowed_width, compact_wave_cap()})
                : std::min(max_depth_, max_allowed_width);
    }
    if (is_moe_ && !autoregressive_) {
      // Parallel block drafters on MoE models cap cold-start by wave width and
      // context band: C1 short -> b=4 (M=5), C1 8K+ -> b=3 (M=4), C2 -> b=3
      // (M=8), C3 -> b=2 (M=9), C>=4 -> b=3 (M=16 at C4).
      cap = std::min(cap, MoeColdStartCap(wave_width, band));
    }
    // When multi-slot (C >= 2) already has calibrated plain_ms and at least
    // 2 verify steps (`min_profile_steps >= 2U` and `>= 4` slot-steps) have
    // observed acceptance across all slots, exit cold-start early only when
    // plain (w == 0) beats every positive bucket under both the shrunk
    // posterior and unshrunk empirical acceptance (so a single noisy wave or
    // the weight-1 0.5 prior never prematurely kills an active drafter).
    bool early_plain_exit = false;
    if (allow_plain && wave_width >= 2U && min_profile_steps >= 2U &&
        (min_profile_steps * wave_width) >= 4U && has_direct_plain &&
        BestBucket(profiles, wave_width, band, cap, /*allow_plain=*/true) == 0U) {
      const LinearCost cost = CostModel(wave_width, band);
      const double plain_rate = cost.plain_ms > 0.0 ? (1.0 / cost.plain_ms) : 0.0;
      early_plain_exit = plain_rate > 0.0;
      for (const std::uint32_t b : buckets_) {
        if (b == 0U) continue;
        if (b > cap) break;
        const double cb = (b < cell.timings.size() && cell.timings[b].count > 0U &&
                           std::isfinite(cell.timings[b].mean_ms) && cell.timings[b].mean_ms > 1e-6)
                              ? cell.timings[b].mean_ms
                              : cost.At(b);
        if (cb > 0.0 && (AvgEmpiricalExpectedTokens(profiles, b) / cb) > plain_rate) {
          early_plain_exit = false;
          break;
        }
      }
    }
    if (!early_plain_exit) {
      std::uint32_t w = 0U;
      for (const std::uint32_t b : buckets_) {
        if (b <= cap) w = b;
      }
      return Selection{.width = w, .probing = false, .cold_start = true};
    }
  }

  const std::uint32_t cap = EffectiveCap(profiles, wave_width, band, max_allowed_width);
  std::uint32_t best_w = BestBucket(profiles, wave_width, band, cap, allow_plain);
  const ProbeState& state = probes_[WaveIndex(wave_width)];

  // A high-acceptance wave can stay at the ceiling indefinitely. Sample
  // missing positive widths before handing admission to the confidence fit.
  if (is_moe_ && !autoregressive_ && wave_width > 1U && best_w > 0U &&
      !CostModel(wave_width, band).calibrated) {
    for (const auto w : buckets_) {
      if (w > cap) break;
      if (w && !cell.timings[w].count) return Selection{.width = w, .probing = true};
    }
  }

  // Intermediate-bucket exploration before plain fallback: when cold-start
  // jumped to a wide bucket (e.g. w=4 at C1 or w=7 at C4) leaving all narrower
  // buckets unobserved (count == 0), the anchored prior / OLS can over-predict
  // intermediate widths and drop straight to w == 0 (plain). Probe the midpoint
  // unobserved intermediate bucket u (0 < u < max_observed_w, u <= cap) once
  // before ever allowing a plain fallback.
  if (allow_plain && best_w == 0U && state.backoff_interval == kBaseProbeInterval) {
    std::uint32_t max_observed_w = 0U;
    for (std::size_t w = 1; w < cell.timings.size(); ++w) {
      if (cell.timings[w].count > 0U) {
        max_observed_w = static_cast<std::uint32_t>(w);
      }
    }
    if (max_observed_w >= 4U) {
      bool has_observed_intermediate = false;
      for (const std::uint32_t w : buckets_) {
        if (w == 0U) continue;
        if (w >= max_observed_w) break;
        if (w < cell.timings.size() && cell.timings[w].count > 0U) {
          has_observed_intermediate = true;
          break;
        }
      }
      if (!has_observed_intermediate) {
        const std::uint32_t target = (max_observed_w + 1U) / 2U;
        std::optional<std::uint32_t> candidate;
        std::uint32_t best_dist = std::numeric_limits<std::uint32_t>::max();
        for (const std::uint32_t w : buckets_) {
          if (w == 0U) continue;
          if (w >= max_observed_w || w > cap) break;
          if (w < cell.timings.size() && cell.timings[w].count == 0U) {
            const std::uint32_t dist = (w >= target) ? (w - target) : (target - w);
            if (!candidate || dist < best_dist) {
              candidate = w;
              best_dist = dist;
            }
          }
        }
        if (candidate) {
          return Selection{.width = *candidate, .probing = true, .cold_start = false};
        }
      }
    }
  }

  // Plain-fallback hysteresis: when speculative decode is only slightly noisy
  // (plain within kPlainHysteresisMargin, or 5%..25% faster without a sustained
  // streak while actively speculating), prefer trimming to the best narrow
  // positive bucket (e.g. b = 1..2) rather than dropping to w == 0 plain decode.
  if (allow_plain && best_w == 0U && cap > 0U) {
    const std::uint32_t best_pos_w = BestBucket(profiles, wave_width, band, cap,
                                                /*allow_plain=*/false);
    if (best_pos_w > 0U) {
      const double ratio = PlainAdvantageRatio(profiles, wave_width, band, best_pos_w);
      if (ratio < kPlainHysteresisMargin ||
          (ratio < kPlainImmediateMargin && state.last_best_width > 0U &&
           state.plain_win_streak < kPlainHysteresisSteps)) {
        best_w = best_pos_w;
      }
    }
  }

  // One-time plain-decode calibration probe for C == 1 (and MoE autoregressive
  // drafters at C >= 2, which skip the plain-first wave during cold-start):
  // once positive-width timings are being recorded in this cell, sample w == 0
  // (drafter skipped) on low-acceptance waves to measure true plain_ms rather
  // than relying on the prior plain/draft ratio (or verify-only derived
  // plain_ms). Non-MoE or block multi-slot (C >= 2) is calibrated plain-first
  // above. Guarded on min_profile_steps >= kColdStartSteps so it never fires
  // before cold-start has observed the actual acceptance profile. Skipped when
  // allow_plain is false (forced speculative).
  if (allow_plain && best_w > 0U && state.steps_since_probe >= 1U &&
      min_profile_steps >= kColdStartSteps &&
      (wave_width == 1U || (is_moe_ && autoregressive_ && wave_width >= 2U)) &&
      AvgExpectedTokens(profiles, best_w) < (dense_anchor_block_ ? 1.35 : 3.0)) {
    if (!has_direct_plain && cell.plain_probe_attempts < kMaxPlainProbeAttempts) {
      std::uint32_t total_pos_obs = 0;
      for (std::size_t w = 1; w < cell.timings.size(); ++w) {
        total_pos_obs += cell.timings[w].count;
      }
      if (total_pos_obs >= 2U) {
        return Selection{.width = 0U, .probing = false, .cold_start = false};
      }
    }
  }

  // Look for the next wider eligible non-hopeless bucket to probe on a
  // repayment-bound schedule.
  std::optional<std::uint32_t> probe_w;
  for (const std::uint32_t w : buckets_) {
    if (w <= best_w) continue;
    if (w > cap) break;
    if (!IsHopeless(profiles, best_w, w, wave_width, band)) {
      probe_w = w;
      break;
    }
  }
  if (probe_w) {
    const LinearCost cost = CostModel(wave_width, band);
    const std::uint32_t repayment_interval = RepaymentInterval(cost, best_w, *probe_w);
    const std::uint32_t interval = std::clamp(std::max(state.backoff_interval, repayment_interval),
                                              kBaseProbeInterval, kMaxProbeInterval);
    if (state.steps_since_probe >= interval) {
      return Selection{.width = *probe_w, .probing = true, .cold_start = false};
    }
  }
  return Selection{.width = best_w, .probing = false, .cold_start = false};
}

void VerifyWidthSelector::ObserveStep(std::span<const AcceptanceProfile* const> profiles,
                                      std::uint32_t max_past_positions, Selection chosen,
                                      bool ceiling_clipped, bool allow_plain) {
  if (profiles.empty() || chosen.cold_start) return;
  const auto wave_width = static_cast<std::uint32_t>(profiles.size());
  const std::size_t band = ContextBand(max_past_positions);
  CostCell& cell = costs_[WaveIndex(wave_width)][band];
  if (chosen.width == 0U && !chosen.probing && cell.timings[0].count == 0U &&
      cell.plain_probe_attempts < kMaxPlainProbeAttempts) {
    ++cell.plain_probe_attempts;
  }
  const std::uint32_t cap = EffectiveCap(profiles, wave_width, band, max_depth_);
  std::uint32_t new_best = BestBucket(profiles, wave_width, band, cap, allow_plain);
  ProbeState& state = probes_[WaveIndex(wave_width)];
  if (allow_plain && new_best == 0U && cap > 0U) {
    const std::uint32_t best_pos_w = BestBucket(profiles, wave_width, band, cap,
                                                /*allow_plain=*/false);
    const double ratio = PlainAdvantageRatio(profiles, wave_width, band, best_pos_w);
    if (ratio >= kPlainImmediateMargin) {
      state.plain_win_streak = kPlainHysteresisSteps;
    } else if (ratio >= kPlainHysteresisMargin) {
      state.plain_win_streak = std::min(state.plain_win_streak + 1U, kPlainHysteresisSteps);
    } else {
      state.plain_win_streak = 0U;
    }
    if (best_pos_w > 0U && (ratio < kPlainHysteresisMargin ||
                            (ratio < kPlainImmediateMargin && state.last_best_width > 0U &&
                             state.plain_win_streak < kPlainHysteresisSteps))) {
      new_best = best_pos_w;
    }
  } else {
    state.plain_win_streak = 0U;
  }
  constexpr std::uint32_t kCeilingProbeTrigger = 3U;
  if (chosen.probing) {
    state.steps_since_probe = 0U;
    if (new_best >= chosen.width) {
      state.backoff_interval = kBaseProbeInterval;
      state.ceiling_hits = ceiling_clipped ? 2U : 0U;
    } else if (ceiling_clipped) {
      // Every verified draft at the probed width was accepted (regime shift
      // from prose to code): keep probing without exponential backoff.
      state.backoff_interval = kBaseProbeInterval;
      state.ceiling_hits = kCeilingProbeTrigger - 1U;
      state.steps_since_probe = kMaxProbeInterval;
    } else {
      const std::uint32_t repayment_interval =
          RepaymentInterval(CostModel(wave_width, band), new_best, chosen.width);
      const std::uint32_t actual_interval =
          std::min(std::max(state.backoff_interval, repayment_interval), kMaxProbeInterval);
      state.backoff_interval =
          actual_interval >= (kMaxProbeInterval / 2U) ? kMaxProbeInterval : (actual_interval * 2U);
      state.ceiling_hits = 0U;
    }
  } else if (new_best > state.last_best_width) {
    state.backoff_interval = kBaseProbeInterval;
    state.steps_since_probe = 0U;
    state.ceiling_hits = ceiling_clipped ? 1U : 0U;
  } else {
    ++state.steps_since_probe;
    if (ceiling_clipped && chosen.width < cap) {
      if (++state.ceiling_hits >= kCeilingProbeTrigger) {
        state.backoff_interval = kBaseProbeInterval;
        state.steps_since_probe = kMaxProbeInterval;
      }
    } else if (state.ceiling_hits > 0U) {
      --state.ceiling_hits;
    }
  }
  state.last_best_width = new_best;
}

void VerifyWidthSelector::ObserveCost(std::uint32_t wave_width, std::size_t context_band,
                                      std::uint32_t width, double duration_ms,
                                      bool steady) noexcept {
  if (!steady || width > max_depth_ || context_band >= kContextBands ||
      !std::isfinite(duration_ms) || duration_ms <= 1e-6) {
    return;
  }
  CostCell& cell = costs_[WaveIndex(wave_width)][context_band];
  // Reject obvious graph-capture / preemption outliers once warm. Keep w == 0
  // (drafter skipped) separate from w >= 1 (drafter + verify) so a fast plain
  // step never rejects a heavier draft+verify observation.
  if (width == 0U) {
    const WidthTiming& plain = cell.timings[0];
    if (plain.count >= 2U && duration_ms > 4.0 * plain.mean_ms) return;
  } else {
    double min_warm = 0.0;
    for (std::size_t w = 1; w < cell.timings.size(); ++w) {
      const WidthTiming& t = cell.timings[w];
      if (t.count >= 2U && (min_warm == 0.0 || t.mean_ms < min_warm)) {
        min_warm = t.mean_ms;
      }
    }
    if (min_warm > 0.0 && duration_ms > 4.0 * min_warm) return;
  }

  WidthTiming& t = cell.timings[width];
  // If sample #1 was a cold/unsteady spike (>2.5x slower than sample #2),
  // replace it rather than averaging the spike into the steady mean.
  if (t.count == 1U && duration_ms * 2.5 < t.mean_ms) {
    t.mean_ms = duration_ms;
    return;
  }
  ++t.count;
  const double alpha = std::max(1.0 / static_cast<double>(t.count), 1.0 / 32.0);
  t.mean_ms = (t.count == 1U) ? duration_ms : (t.mean_ms + (alpha * (duration_ms - t.mean_ms)));
}

void VerifyWidthSelector::ObserveVerifyOnlyCost(std::uint32_t wave_width, std::size_t context_band,
                                                std::uint32_t history_drafts,
                                                double step_ms) noexcept {
  if (context_band >= kContextBands || !std::isfinite(step_ms) || step_ms <= 1e-6) {
    return;
  }
  if (history_drafts == 0U) {
    ObserveCost(wave_width, context_band, 0U, step_ms);
    return;
  }
  // For autoregressive drafters (e.g. MTP), positive-width OLS slope c1
  // includes per-step drafter latency as well as verify-row latency, so
  // subtracting c1 * history_drafts from a drafter-free verify step would
  // underestimate plain_ms. Rely on the direct w == 0 plain probe instead.
  if (autoregressive_) return;
  // Ignore out-of-domain verify-only steps (e.g. 16-row MoE history steps when
  // max_depth_ == 7) so nonlinear row-count regimes never skew [0..max_depth_]
  // linear plain_ms estimation.
  if (history_drafts > max_depth_) return;
  CostCell& cell = costs_[WaveIndex(wave_width)][context_band];
  if (cell.verify_only.count >= 2U && step_ms > 4.0 * cell.verify_only.mean_ms) return;
  const bool had_plain =
      cell.timings[0].count > 0U || cell.derived_plain.count > 0U || cell.seeded_plain;
  ++cell.verify_only.count;
  const double vo_alpha = std::max(1.0 / static_cast<double>(cell.verify_only.count), 1.0 / 32.0);
  cell.verify_only.mean_ms =
      (cell.verify_only.count == 1U)
          ? step_ms
          : (cell.verify_only.mean_ms + (vo_alpha * (step_ms - cell.verify_only.mean_ms)));
  cell.verify_only.mean_drafts =
      (cell.verify_only.count == 1U)
          ? static_cast<double>(history_drafts)
          : (cell.verify_only.mean_drafts +
             (vo_alpha * (static_cast<double>(history_drafts) - cell.verify_only.mean_drafts)));

  const LinearCost lc = CostModel(wave_width, context_band);
  if (lc.calibrated && (!had_plain || history_drafts <= 4U)) {
    double derived = std::max(0.01, step_ms - (lc.c1 * static_cast<double>(history_drafts)));
    if (step_ms < lc.c0) {
      derived = std::min(derived, std::nextafter(lc.c0, 0.0));
    }
    if (!std::isfinite(derived) || derived <= 1e-6) return;
    if (cell.derived_plain.count >= 2U && derived > 4.0 * cell.derived_plain.mean_ms) return;
    ++cell.derived_plain.count;
    const double dp_alpha =
        std::max(1.0 / static_cast<double>(cell.derived_plain.count), 1.0 / 32.0);
    cell.derived_plain.mean_ms =
        (cell.derived_plain.count == 1U)
            ? derived
            : (cell.derived_plain.mean_ms + (dp_alpha * (derived - cell.derived_plain.mean_ms)));
  }
}

std::vector<VerifyWidthSelector::PersistedCostCell> VerifyWidthSelector::ExportCosts() const {
  std::vector<PersistedCostCell> out;
  for (std::uint32_t c = 1; c <= kMaxWaveWidth; ++c) {
    for (std::size_t band = 0; band < kContextBands; ++band) {
      const LinearCost lc = CostModel(c, band);
      if (!lc.calibrated && !lc.plain_calibrated) continue;
      out.push_back(PersistedCostCell{
          .wave_width = c,
          .context_band = static_cast<std::uint32_t>(band),
          .plain_ms = lc.plain_calibrated ? lc.plain_ms : 0.0,
          .c0 = lc.calibrated ? lc.c0 : 0.0,
          .c1 = lc.calibrated ? lc.c1 : 0.0,
          .calibrated = lc.calibrated,
          .plain_calibrated = lc.plain_calibrated,
      });
    }
  }
  return out;
}

void VerifyWidthSelector::SeedCosts(std::span<const PersistedCostCell> cells) noexcept {
  for (const PersistedCostCell& in : cells) {
    if (in.wave_width == 0U || in.wave_width > kMaxWaveWidth || in.context_band >= kContextBands) {
      continue;
    }
    CostCell& dst = costs_[WaveIndex(in.wave_width)][in.context_band];
    if (in.plain_calibrated && std::isfinite(in.plain_ms) && in.plain_ms > 1e-6) {
      dst.seeded_plain_ms = in.plain_ms;
      dst.seeded_plain = true;
    }
    if (in.calibrated && std::isfinite(in.c0) && in.c0 > 1e-6 && std::isfinite(in.c1) &&
        in.c1 >= 0.0) {
      dst.seeded_c0 = in.c0;
      dst.seeded_c1 = in.c1;
      dst.seeded_calibrated = true;
    }
  }
}

void VerifyWidthSelector::ResetProbeState() noexcept {
  probes_[0] = ProbeState{};
  for (std::size_t i = 1; i < probes_.size(); ++i) {
    if (probes_[i].last_best_width == 0U) {
      probes_[i].steps_since_probe = 0U;
      probes_[i].ceiling_hits = 0U;
      probes_[i].plain_win_streak = 0U;
    } else {
      probes_[i] = ProbeState{};
    }
  }
}

void VerifyBucketCosts::Observe(std::uint32_t wave_width, std::size_t context_band,
                                std::uint32_t drafts, double step_ms) noexcept {
  if (context_band >= kContextBands || !std::isfinite(step_ms) || step_ms <= 1e-6) {
    return;
  }
  const std::uint32_t c = std::clamp(wave_width, 1U, kMaxWaveWidth);
  const std::size_t k = BucketIndex(drafts);
  BucketStat& stat = cells_[WaveIndex(c)][context_band].buckets[k];
  // Reject extreme preemption/graph-capture outliers once settled.
  if (stat.count >= kSettledCount && step_ms > 4.0 * stat.ema_ms) return;
  if (stat.count == 0U) {
    stat.ema_ms = step_ms;
  } else if (stat.count < kSettledCount) {
    // Until it settles a bucket keeps its fastest sample: noise only slows a
    // wave, and a cold first one (a first replay, a neighbour's work) would
    // otherwise price the bucket out before a second sample could correct it.
    stat.ema_ms = std::min(stat.ema_ms, step_ms);
  } else {
    stat.ema_ms = stat.ema_ms + (kEmaAlpha * (step_ms - stat.ema_ms));
  }
  ++stat.count;
}

double VerifyBucketCosts::EstimateFromCell(const Cell& cell, std::uint32_t wave_width,
                                           std::size_t bucket) const noexcept {
  const auto observed_monotone = [&](std::size_t idx) noexcept -> double {
    double max_lower = 0.0;
    for (std::size_t j = 0; j <= idx; ++j) {
      if (cell.buckets[j].count > 0U && cell.buckets[j].ema_ms > max_lower) {
        max_lower = cell.buckets[j].ema_ms;
      }
    }
    return std::max(cell.buckets[idx].ema_ms, kMonotoneFloor * max_lower);
  };

  if (cell.buckets[bucket].count > 0U) {
    return observed_monotone(bucket);
  }

  std::optional<std::size_t> lo;
  std::optional<std::size_t> hi;
  for (std::size_t j = bucket; j > 0U; --j) {
    if (cell.buckets[j - 1U].count > 0U) {
      lo = j - 1U;
      break;
    }
  }
  for (std::size_t j = bucket + 1U; j < kBuckets; ++j) {
    if (cell.buckets[j].count > 0U) {
      hi = j;
      break;
    }
  }

  const double c_d = static_cast<double>(wave_width);
  if (lo && hi) {
    const double t_lo = observed_monotone(*lo);
    const double t_hi = std::max(observed_monotone(*hi), kMonotoneFloor * t_lo);
    const double span = static_cast<double>(kBucketRows[*hi] - kBucketRows[*lo]);
    const double frac =
        span > 0.0 ? (static_cast<double>(kBucketRows[bucket] - kBucketRows[*lo]) / span) : 0.0;
    return t_lo + (frac * (t_hi - t_lo));
  }

  if (lo) {
    const double t_hi = observed_monotone(*lo);
    // Find a second observed bucket below *lo for marginal slope extrapolation.
    std::optional<std::size_t> prev;
    for (std::size_t j = *lo; j > 0U; --j) {
      if (cell.buckets[j - 1U].count > 0U) {
        prev = j - 1U;
        break;
      }
    }
    const double delta_rows = static_cast<double>(kBucketRows[bucket] - kBucketRows[*lo]);
    if (prev) {
      const double t_prev = observed_monotone(*prev);
      const double row_span = static_cast<double>(kBucketRows[*lo] - kBucketRows[*prev]);
      const double slope = row_span > 0.0 ? std::max(0.0, (t_hi - t_prev) / row_span) : 0.0;
      return t_hi + (slope * delta_rows);
    }
    return t_hi * (1.0 + (kPriorSlopePerRow * c_d * delta_rows));
  }

  // Only observed buckets are above `bucket`.
  const double t_lo = observed_monotone(*hi);
  const double delta_rows = static_cast<double>(kBucketRows[*hi] - kBucketRows[bucket]);
  return t_lo / (1.0 + (kPriorSlopePerRow * c_d * delta_rows));
}

double VerifyBucketCosts::EstimateMs(std::uint32_t wave_width, std::size_t context_band,
                                     std::size_t bucket, double fallback_plain_ms,
                                     double fallback_c1) const noexcept {
  const std::uint32_t c = std::clamp(wave_width, 1U, kMaxWaveWidth);
  const std::size_t band = std::min(context_band, kContextBands - 1U);
  const std::size_t k = std::min(bucket, kBuckets - 1U);

  const auto cell_has_any = [](const Cell& cell) noexcept {
    for (const BucketStat& s : cell.buckets) {
      if (s.count > 0U) return true;
    }
    return false;
  };

  const Cell& direct = cells_[WaveIndex(c)][band];
  if (cell_has_any(direct)) {
    return EstimateFromCell(direct, c, k);
  }

  // Fallback 1: nearest observed context band at the same wave width.
  for (std::size_t delta = 1U; delta < kContextBands; ++delta) {
    if (band >= delta && cell_has_any(cells_[WaveIndex(c)][band - delta])) {
      return EstimateFromCell(cells_[WaveIndex(c)][band - delta], c, k);
    }
    if (band + delta < kContextBands && cell_has_any(cells_[WaveIndex(c)][band + delta])) {
      return EstimateFromCell(cells_[WaveIndex(c)][band + delta], c, k);
    }
  }

  // Fallback 2: calibrated linear fallback (plain_ms + c1 * drafts).
  if (std::isfinite(fallback_plain_ms) && fallback_plain_ms > 1e-6 && std::isfinite(fallback_c1) &&
      fallback_c1 >= 0.0) {
    return fallback_plain_ms + (fallback_c1 * static_cast<double>(kBucketDrafts[k]));
  }

  // Fallback 3: analytical wave-scaled bandwidth prior.
  return 1.0 +
         (kPriorSlopePerRow * static_cast<double>(c) * static_cast<double>(kBucketRows[k] - 1U));
}

bool VerifyBucketCosts::IsObserved(std::uint32_t wave_width, std::size_t context_band,
                                   std::size_t bucket) const noexcept {
  if (context_band >= kContextBands || bucket >= kBuckets) return false;
  const std::uint32_t c = std::clamp(wave_width, 1U, kMaxWaveWidth);
  return cells_[WaveIndex(c)][context_band].buckets[bucket].count > 0U;
}

bool VerifyBucketCosts::IsSettled(std::uint32_t wave_width, std::size_t context_band,
                                  std::size_t bucket) const noexcept {
  if (context_band >= kContextBands || bucket >= kBuckets) return false;
  const std::uint32_t c = std::clamp(wave_width, 1U, kMaxWaveWidth);
  return cells_[WaveIndex(c)][context_band].buckets[bucket].count >= kSettledCount;
}

double VerifyBucketCosts::ProbeEstimateMs(std::uint32_t wave_width, std::size_t context_band,
                                          std::size_t bucket) const noexcept {
  if (context_band >= kContextBands || bucket >= kBuckets) {
    return EstimateMs(wave_width, context_band, bucket);
  }
  const std::uint32_t c = std::clamp(wave_width, 1U, kMaxWaveWidth);
  Cell cell = cells_[WaveIndex(c)][context_band];
  cell.buckets[bucket] = BucketStat{};
  for (const BucketStat& s : cell.buckets) {
    if (s.count > 0U) return EstimateFromCell(cell, c, bucket);
  }
  // Nothing else in this cell: the usual fallbacks (the bucket's own sample
  // included, as before it settles nothing better is known).
  return EstimateMs(wave_width, context_band, bucket);
}

bool VerifyBucketCosts::HasAnyObserved(std::uint32_t wave_width,
                                       std::size_t context_band) const noexcept {
  if (context_band >= kContextBands) return false;
  const std::uint32_t c = std::clamp(wave_width, 1U, kMaxWaveWidth);
  for (const BucketStat& s : cells_[WaveIndex(c)][context_band].buckets) {
    if (s.count > 0U) return true;
  }
  return false;
}

std::uint32_t VerifyBucketCosts::Count(std::uint32_t wave_width, std::size_t context_band,
                                       std::size_t bucket) const noexcept {
  if (context_band >= kContextBands || bucket >= kBuckets) return 0U;
  const std::uint32_t c = std::clamp(wave_width, 1U, kMaxWaveWidth);
  return cells_[WaveIndex(c)][context_band].buckets[bucket].count;
}

bool VerifyBucketCosts::ShouldProbe(std::uint32_t wave_width, std::size_t context_band,
                                    std::size_t bucket) const noexcept {
  if (context_band >= kContextBands || bucket >= kBuckets) return false;
  const std::uint32_t c = std::clamp(wave_width, 1U, kMaxWaveWidth);
  const BucketStat& s = cells_[WaveIndex(c)][context_band].buckets[bucket];
  return s.steps_since_probe >= s.probe_interval;
}

void VerifyBucketCosts::RecordProbe(std::uint32_t wave_width, std::size_t context_band,
                                    std::size_t bucket, bool won) noexcept {
  if (context_band >= kContextBands || bucket >= kBuckets) return;
  const std::uint32_t c = std::clamp(wave_width, 1U, kMaxWaveWidth);
  BucketStat& s = cells_[WaveIndex(c)][context_band].buckets[bucket];
  s.steps_since_probe = 0U;
  if (won) {
    s.probe_interval = 16U;
  } else if (s.probe_interval <= 1U) {
    s.probe_interval = 16U;
  } else if (s.probe_interval < 64U) {
    s.probe_interval = 64U;
  } else {
    s.probe_interval = 256U;
  }
}

void VerifyBucketCosts::TickStep(std::uint32_t wave_width, std::size_t context_band) noexcept {
  if (context_band >= kContextBands) return;
  const std::uint32_t c = std::clamp(wave_width, 1U, kMaxWaveWidth);
  for (BucketStat& s : cells_[WaveIndex(c)][context_band].buckets) {
    if (s.steps_since_probe < 256U) ++s.steps_since_probe;
  }
}

void VerifyBucketCosts::ResetProbeState() noexcept {
  for (auto& wave : cells_) {
    for (Cell& cell : wave) {
      for (BucketStat& s : cell.buckets) {
        s.probe_interval = 1U;
        s.steps_since_probe = 1U;
      }
    }
  }
}

std::vector<VerifyBucketCosts::PersistedCell> VerifyBucketCosts::ExportCosts() const {
  std::vector<PersistedCell> out;
  for (std::uint32_t c = 1U; c <= kMaxWaveWidth; ++c) {
    for (std::size_t band = 0U; band < kContextBands; ++band) {
      const Cell& cell = cells_[WaveIndex(c)][band];
      PersistedCell pc{.wave_width = c, .context_band = static_cast<std::uint32_t>(band)};
      for (std::size_t k = 0U; k < kBuckets; ++k) {
        if (cell.buckets[k].count > 0U && std::isfinite(cell.buckets[k].ema_ms) &&
            cell.buckets[k].ema_ms > 1e-6) {
          pc.bucket_ms[k] = cell.buckets[k].ema_ms;
          pc.observed_mask |= static_cast<std::uint8_t>(1U << k);
        }
      }
      if (pc.observed_mask != 0U) {
        out.push_back(pc);
      }
    }
  }
  return out;
}

void VerifyBucketCosts::SeedCosts(std::span<const PersistedCell> cells) noexcept {
  for (const PersistedCell& in : cells) {
    if (in.wave_width == 0U || in.wave_width > kMaxWaveWidth || in.context_band >= kContextBands) {
      continue;
    }
    Cell& dst = cells_[WaveIndex(in.wave_width)][in.context_band];
    for (std::size_t k = 0U; k < kBuckets; ++k) {
      if ((in.observed_mask & static_cast<std::uint8_t>(1U << k)) == 0U) continue;
      const double ms = in.bucket_ms[k];
      if (!std::isfinite(ms) || ms <= 1e-6) continue;
      if (dst.buckets[k].count == 0U) {
        dst.buckets[k].ema_ms = ms;
        dst.buckets[k].count = kSeededCount;
      }
    }
  }
}

}  // namespace llmp::execution
