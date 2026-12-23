// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_EXECUTION_ADAPTIVE_WAVE_MODE_H_
#define LLMP_EXECUTION_ADAPTIVE_WAVE_MODE_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>

#include "execution/speed_policy.h"

namespace llmp::execution {

// How a speculative model steps a wave of `width` concurrent requests (a
// lone request is a wave of one): each one's draft (a drafter's, or copied
// from its history) and one joined verify, or one plain decode row each
// (a drafter still fed). Speculation is a speed-only feature, so it follows
// SpeedPolicy: a draft-verify wave commits `kept` tokens a request (its
// anchor and its accepted drafts) and costs cost[width] plain waves, and it
// runs only while kept / cost[width] is at least SpeedPolicy::kWin (taken up
// past kEnter). The cost is measured per model and device (each width's
// draft-verify wave time over its plain wave time; runtime/calibration.h);
// kept is a moving average of the tokens draft-verify waves commit a
// request, counted from the tokens alone, so the same requests in the same
// waves under the same costs, probe charges, recorded averages
// (RecordedKept) and plan-cache state (which shapes have graphs,
// ProbeReady) choose the same forms.
//
// - Each width keeps its own average. Greedy waves and waves with a
//   sampling member keep separate averages and costs (speculative sampling
//   accepts and verifies differently); each chooses by its own.
//   Seeded requests repeat under the same waves and costs; a form switch
//   changes which valid sample a seed gives, never the distribution.
// - Speculation first; after three draft-verify waves at a width its
//   average decides. While plain is chosen at a width, two draft-verify
//   waves (a probe pair) follow 64 of its plain waves, so the average
//   follows acceptance; a pair that leaves plain preferred doubles the
//   interval (to 1,024) unless its own tokens would have won, and
//   stretches it so probes lose at most 1% of plain's time (ChargeProbe);
//   speculation preferred again starts over, and leaving it again starts
//   at the interval that bounds the next probe's measured loss the same
//   way (an average near the line pays one catch-up a long plain run, not
//   one every 64 waves).
//   A width whose average sits near the line (kept over cost within
//   1 / kWin to kWin, Near) backs off further: each pair or speculative
//   run that ends there doubles its interval (to kTieMost), and the
//   interval is at least long enough that the pair's whole time, not only
//   its loss, is at most kProbeShare of plain's (a near tie neither wins
//   nor loses by probing; it spends time on it: DeepSeek V4 C4 at a ratio
//   of 1.02, SpeedPolicy-1 r8).
//   A probe that takes speculation up starts a trial: its draft-verify
//   waves' tokens a request, each a sample; once two or more show that
//   their mean cannot clear kWin x cost (its upper bound, kZ standard
//   errors, below it) plain is taken again at once, rather than when the
//   moving average follows; a lower bound past it ends the trial.
//   A probe runs only at a shape whose draft-verify graphs exist
//   (ProbeReady): graph planning and capture are warm-up, never charged
//   to speculation; a probe due where none occurs waits (the plain run
//   goes on) until one does. A probe's charge beyond its cost (a drafter's
//   catch-up) is measured per width from a service's first three steady
//   probe pairs (their largest) and then held, so after them the spacing
//   reads no clock either; it assumes a catch-up does not keep growing
//   with the plain run past those pairs' intervals. The greedy charge is
//   recorded with the calibration (probe_charges) from the first charged
//   pair on, and a calibrated service starts with it (RecordedCharge)
//   until its own first charged pair replaces it. So is its average
//   (RecordedKept, the calibration's wave_kept): a calibrated service
//   starts in the form the record prefers, not exploring speculation.
// - A width without a measured cost speculates, except in a reply tail (a
//   wave narrower than the run before it), which takes the form of the
//   nearest wider width with a decided cost (Unproven); the runtime
//   measures it (both forms in turns until it has a cost, Calibrate).
// - A forced form (wave_form, an exactness or measurement control) takes
//   every wave of two or more; a lone request follows its cost either way
//   (its plain baseline is `speculation = false`).
class AdaptiveWaveMode {
 public:
  enum class Mode : std::uint8_t { kSpeculative, kPlain };
  enum class Force : std::uint8_t { kNone, kSpeculative, kPlain };
  // The widest wave costed: a speculative model's most request slots (a
  // DSpark verify of at least two of a wave's sixteen rows,
  // docs/runtime-serving.md#request-slots).
  static constexpr std::uint32_t kMaxWidth = 8;
  using Costs = std::array<double, kMaxWidth + 1>;  // by width from 1; 0: unmeasured

  // `cost`: the greedy waves' costs in force (calibrated or configured);
  // sampled waves' are measured in each service (Calibrate).
  explicit AdaptiveWaveMode(Costs cost = {}, Force force = Force::kNone) : force_(force) {
    greedy_.cost = cost;
  }

  Mode Choose(std::uint32_t width, bool sampling = false) const {
    if (force_ != Force::kNone && width >= 2) {
      return force_ == Force::kPlain ? Mode::kPlain : Mode::kSpeculative;
    }
    const Track& t = track(sampling);
    if (width < 1 || width > kMaxWidth) {
      return Mode::kSpeculative;
    }
    if (t.cost[width] <= 0) {
      // A reply tail (narrower than the run before it) takes the form of a
      // wider decided width; any other uncosted wave speculates (and is
      // measured where it can be timed).
      return std::max(t.tail_from, t.run_width) > width ? Unproven(t, width) : Mode::kSpeculative;
    }
    if (t.probe_left[width] > 0 || t.seen[width] < kExplore) {
      return Mode::kSpeculative;
    }
    return t.preferred[width];
  }

  // Window of complete batch waves averaged per member before evaluating skew.
  static constexpr std::uint32_t kMemberWindow = 16;

  // Combines per-member multi-wave mean kept tokens using the minimum of the
  // arithmetic mean and the p=-2 negative-power mean so persistent skew across
  // concurrent requests stops stranding slow members in narrow tail waves.
  static double SkewAdjustedKept(std::span<const double> member_means) {
    if (member_means.empty()) return 1.0;
    double sum = 0.0;
    double inv2_sum = 0.0;
    for (double v : member_means) {
      const double clamped = std::max(v, 1.0);
      sum += clamped;
      const double inv = 1.0 / clamped;
      inv2_sum += inv * inv;
    }
    const auto n = static_cast<double>(member_means.size());
    const double arith = sum / n;
    const double p2 = inv2_sum > 0.0 ? std::sqrt(n / inv2_sum) : arith;
    return std::min(arith, p2);
  }

  // Computes the multiplicative skew damping factor (in (0, 1]) from
  // per-member window means and their sampling variances (s^2 / W). Uses
  // variance-debiased shrinkage and requires between-member variance to exceed
  // 2 * mean(SE^2) so finite-sample noise on balanced cohorts leaves the ratio
  // at 1.0 without biasing winning speculation toward plain waves.
  static double SkewRatio(std::span<const double> member_means,
                          std::span<const double> member_noise_vars) {
    if (member_means.size() < 2 || member_noise_vars.size() != member_means.size()) return 1.0;
    const auto n = static_cast<double>(member_means.size());
    double mu_sum = 0.0;
    double noise_sum = 0.0;
    for (std::size_t m = 0; m < member_means.size(); ++m) {
      mu_sum += member_means[m];
      noise_sum += std::max(member_noise_vars[m], 0.0);
    }
    const double mu_bar = mu_sum / n;
    double total_var_sum = 0.0;
    for (double mu : member_means) {
      const double d = mu - mu_bar;
      total_var_sum += d * d;
    }
    const double total_var = total_var_sum / n;
    const double noise_var = noise_sum / n;
    if (total_var <= 2.0 * noise_var || total_var <= 1e-12) return 1.0;
    const double shrink = std::sqrt((total_var - noise_var) / total_var);
    std::array<double, kMaxWidth> adjusted{};
    double arith_sum = 0.0;
    const std::size_t count = std::min(member_means.size(), adjusted.size());
    for (std::size_t m = 0; m < count; ++m) {
      adjusted[m] = std::max(1.0, mu_bar + (shrink * (member_means[m] - mu_bar)));
      arith_sum += adjusted[m];
    }
    const double arith = arith_sum / static_cast<double>(count);
    if (arith <= 0.0) return 1.0;
    const double skew = SkewAdjustedKept(std::span<const double>(adjusted.data(), count));
    return std::min(1.0, skew / arith);
  }

  // A completed wave of `width` requests in `mode`, with a sampling member
  // or not. For a draft-verify wave, the tokens committed by its `complete`
  // requests: those whose verify took its full rows (as DraftSchedule counts
  // only complete steps: a verify cut short by a mask width or the reply's
  // end says little about acceptance). When `members` carries all `width`
  // complete members' kept counts for a batch wave (width >= 2), averages per
  // member over kMemberWindow waves on the same `member_sig` and multiplies
  // `mean_kept` by the variance-debiased SkewRatio so lucky waves are never
  // clipped and balanced noise matches the no-`members` plain share. A
  // draft-verify wave with none is not observed.
  void Observe(std::uint32_t width, Mode mode, std::uint32_t tokens = 0, std::uint32_t complete = 0,
               bool sampling = false, std::span<const std::uint32_t> members = {},
               std::uint64_t member_sig = 0) {
    if (width < 1 || width > kMaxWidth) {
      return;
    }
    Track& t = track(sampling);
    if (mode == Mode::kPlain) {
      // A plain wave while a probe is due: the probe waited (ProbeReady).
      if (t.probe_left[width] > 0) {
        return;
      }
      // The probe clock runs only on the waves plain was chosen for: not
      // the calibration's exploration or a width still speculating.
      if (t.cost[width] > 0 && t.seen[width] >= kExplore && t.preferred[width] == Mode::kPlain &&
          t.probe_left[width] == 0 && ++t.since_probe[width] >= t.probe_every[width]) {
        t.since_probe[width] = 0;
        t.probe_left[width] = kProbe;
        t.probe_kept[width] = 0;
        t.probe_measured[width] = 0;
        t.probe_timed[width] = 0;
        t.probe_waves[width] = 0;
        t.trial[width] = Trial{.active = true};
      }
      return;
    }
    const bool probing = t.probe_left[width] > 0;
    const bool probed = probing && --t.probe_left[width] == 0;
    const bool counted = complete > 0 && complete <= width && tokens > 0;
    // A probe wave counts toward its pair even when its verifies were cut
    // short (it is then taken to keep only its anchor, which can only
    // lengthen the next interval), so a pair always ends.
    const double mean_kept = counted ? static_cast<double>(tokens) / complete : 1.0;
    double kept = mean_kept;
    if (counted && width > 1 && members.size() == width) {
      if (member_sig != 0 && member_sig != t.member_sig[width]) {
        t.member_n[width] = 0;
        t.member_sig[width] = member_sig;
      }
      const std::uint32_t slot_idx = t.member_n[width] % kMemberWindow;
      for (std::uint32_t m = 0; m < width; ++m) {
        t.member_kept[width][slot_idx][m] = members[m];
      }
      ++t.member_n[width];
      if (t.member_n[width] >= kMemberWindow) {
        std::array<double, kMaxWidth> means{};
        std::array<double, kMaxWidth> noise_vars{};
        const auto w_dbl = static_cast<double>(kMemberWindow);
        for (std::uint32_t m = 0; m < width; ++m) {
          double total = 0.0;
          for (std::uint32_t i = 0; i < kMemberWindow; ++i) {
            total += static_cast<double>(t.member_kept[width][i][m]);
          }
          const double mu = total / w_dbl;
          double sq = 0.0;
          for (std::uint32_t i = 0; i < kMemberWindow; ++i) {
            const double d = static_cast<double>(t.member_kept[width][i][m]) - mu;
            sq += d * d;
          }
          means[m] = mu;
          noise_vars[m] = (sq / static_cast<double>(kMemberWindow - 1U)) / w_dbl;
        }
        kept = mean_kept * SkewRatio(std::span<const double>(means.data(), width),
                                     std::span<const double>(noise_vars.data(), width));
      }
    }
    if (probing) {
      t.probe_kept[width] += kept;
      ++t.probe_waves[width];
    }
    if (counted) {
      const std::uint64_t seen = ++t.seen[width];
      // An average from its first wave (1 / seen while that is the larger
      // weight), each wave 1/32 after (a run of one-token verifies inside
      // a reply is not a fall in acceptance: Qwen3.8's lone reply ran
      // plain to its end after one at 1/8, SpeedPolicy-1's gate); a probe
      // is the only evidence while plain runs, so it weighs half.
      const double weight = std::max(1.0 / static_cast<double>(seen), probing ? 0.5 : kWeight);
      t.kept[width] += (kept - t.kept[width]) * weight;
      t.recent[width][t.recent_n[width] % kRecent] = kept;
      ++t.recent_n[width];
      Decide(t, width);
      Test(t, width, kept);
    }
    // A probe pair costs plain waves' rows (and a drafter's catch-up,
    // ChargeProbe): a pair that leaves plain preferred doubles the next
    // interval (to kProbeMost), longer if its charge says so; speculation
    // preferred again starts over.
    if (t.preferred[width] == Mode::kSpeculative) {
      t.probe_every[width] = kProbeEvery;
      t.since_probe[width] = 0;
      t.probe_left[width] = 0;
    } else if (probed) {
      // A pair whose own tokens would have won (the average, weighing it
      // half, has not yet followed) is no evidence for a longer interval.
      t.trial[width].active = false;
      const double pair = t.probe_kept[width] / kProbe;
      if (pair < SpeedPolicy::kWin * t.cost[width])
        t.probe_every[width] =
            std::min(t.probe_every[width] * 2, Near(t, width, pair) ? kTieMost : kProbeMost);
      Backoff(t, width, pair);
      Stretch(t, width);
    }
  }

  // Whether a forced form takes waves of this width (no exploration).
  bool forced(std::uint32_t width) const { return force_ != Force::kNone && width >= 2; }

  // Whether the next draft-verify wave at a width is a probe while plain is
  // preferred.
  bool probing(std::uint32_t width, bool sampling = false) const {
    return width >= 1 && width <= kMaxWidth && track(sampling).probe_left[width] > 0;
  }

  // A probe wave's measured time in plain waves at its width (its seconds
  // over a steady plain wave's), called after its Observe; only a steady
  // short-context probe is charged, or one that planned or captured a
  // graph at a shape known to have draft-verify graphs (a catch-up shape
  // each probe builds); elsewhere graphs are warm-up (ProbeReady).
  // A width's first kChargePairs pairs
  // with both waves charged set its probe charge, their largest: what a
  // probe costs beyond cost[width] (a drafter's catch-up over a long plain
  // run can cost a probe several waves, and grows with the run, which the
  // intervals lengthen: a median would charge a long run's probe as a
  // short one's), then held for the service. Each pair that ends with
  // plain preferred then lost kProbe * (cost + charge) less the tokens it
  // kept a request, and the next interval is long enough that probes lose
  // at most kProbeShare of plain's time.
  void ChargeProbe(std::uint32_t width, double plain_waves, bool sampling = false) {
    if (width < 1 || width > kMaxWidth || !(plain_waves > 0) || !std::isfinite(plain_waves)) {
      return;
    }
    Track& t = track(sampling);
    if (t.charged[width] >= kChargePairs || t.cost[width] <= 0) {
      return;
    }
    t.probe_measured[width] += plain_waves - t.cost[width];
    ++t.probe_timed[width];
    if (t.probe_left[width] != 0) {
      return;
    }
    // A pair ends charged when every wave it ran was: both, or its first
    // alone when that took speculation up again (the pair ends there, and
    // that wave paid the whole catch-up, which a pair's charge spreads
    // over its kProbe waves); a pair with a wave not charged (unsteady,
    // long context) measures nothing, even when its second wave, charged,
    // takes speculation up again (its first paid the catch-up).
    if (t.probe_timed[width] != t.probe_waves[width] ||
        (t.probe_timed[width] < kProbe && t.preferred[width] != Mode::kSpeculative)) {
      return;
    }
    ++t.charged[width];
    // A recorded charge holds only until this service's own first pair
    // replaces it, larger or smaller (a stale record falls back to the
    // service's own measurement); then the pairs' largest.
    t.charge[width] =
        std::max(t.recorded[width] ? 0.0 : t.charge[width], t.probe_measured[width] / kProbe);
    t.recorded[width] = false;
    if (t.preferred[width] == Mode::kPlain) {
      Stretch(t, width);
    }
  }

  // A width's greedy probe charge as recorded by an earlier service on this
  // machine (the calibration's probe_charges, measured beyond its wave
  // cost): in force from the start, so the first interval after leaving
  // speculation already bounds a probe's loss (DeepSeek V4 C4's first
  // probe pair at a new context cost 0.9 s of a calibrated service with
  // none, SpeedPolicy-1), until this service's own first charged pair
  // replaces it (ChargeProbe). Ignored once the service has measured its
  // own.
  void RecordedCharge(std::uint32_t width, double charge) {
    if (width < 1 || width > kMaxWidth || !(charge >= 0) || !std::isfinite(charge)) {
      return;
    }
    Track& t = greedy_;
    if (t.charged[width] != 0) {
      return;
    }
    t.charge[width] = charge;
    t.recorded[width] = true;
  }
  // A width's greedy average (tokens a draft-verify wave commits a request)
  // as recorded by an earlier service on this machine (the calibration's
  // wave_kept): where the width has a cost in force and no wave of this
  // service's own has been counted yet, the average starts from it,
  // decided at once (as after kExplore waves), so a calibrated service
  // starts in the recorded better form rather than speculating first
  // (DeepSeek V4 C4 opened each service with six draft-verify waves at a
  // near tie, SpeedPolicy-1 r8). Its waves then follow acceptance as any
  // average does. Call after RecordedCharge (leaving speculation sets the
  // probe interval from the charge).
  void RecordedKept(std::uint32_t width, double kept) {
    if (width < 1 || width > kMaxWidth || !(kept > 0) || !std::isfinite(kept)) {
      return;
    }
    Track& t = greedy_;
    if (t.seen[width] != 0 || t.cost[width] <= 0) {
      return;
    }
    t.kept[width] = kept;
    t.seen[width] = kExplore;
    t.kept_recorded[width] = true;
    Decide(t, width);
  }
  // Whether a width's greedy average is this service's own (kExplore of
  // its own counted waves or more, a record's seed not among them), to
  // record (wave_kept).
  bool kept_measured(std::uint32_t width) const {
    return width >= 1 && width <= kMaxWidth &&
           greedy_.seen[width] >= kExplore + (greedy_.kept_recorded[width] ? kExplore : 0);
  }
  // Whether a width's probe charge is this service's own measurement (one
  // charged pair or more), to record (greedy waves' only): recorded from
  // the first pair and again as later pairs raise it (a service whose
  // only charged pair was cheap otherwise left the record without one,
  // SpeedPolicy-1 r7).
  bool charge_measured(std::uint32_t width) const {
    return width >= 1 && width <= kMaxWidth && greedy_.charged[width] >= 1 &&
           !greedy_.recorded[width];
  }

  // The plans a wave of `width` in `mode` used (`plans`: an identity of
  // the plan-cache entries it ran; 0, unknown, ends the run), its members
  // `members` (an identity of the requests). Consecutive waves of the same
  // members form a run; a run's plain waves name its shape. A shape is
  // known for probes once draft-verify waves ran twice beside it in a run
  // (planned, then captured, D-090) with no other plain shape between.
  void Shaped(std::uint32_t width, Mode mode, std::uint64_t plans, std::uint64_t members,
              bool sampling = false) {
    if (width < 1 || width > kMaxWidth) {
      return;
    }
    Track& t = track(sampling);
    if (plans == 0 || width != t.run_width || members != t.run_members) {
      t.shape[width] = 0;
      t.spec_since[width] = 0;
    }
    // A reply tail: waves narrowing from a wider run (replies ending) keep
    // the widest run's width until a wave widens, a member joins (same
    // width, other members) or the replies end.
    if (plans == 0 || t.run_width == 0 || width > t.run_width ||
        (width == t.run_width && members != t.run_members)) {
      t.tail_from = 0;
    } else if (width < t.run_width) {
      t.tail_from = std::max(t.tail_from, t.run_width);
    }
    t.run_width = plans == 0 ? 0 : width;
    t.run_members = members;
    if (plans == 0) {
      return;
    }
    if (mode == Mode::kPlain) {
      // Draft-verify waves that led the run, before its first plain one,
      // ran at this composition.
      if (t.shape[width] == 0) {
        for (std::uint32_t i = 0; i < t.spec_since[width]; ++i) Remember(t, width, plans);
      }
      t.shape[width] = plans;
      t.spec_since[width] = 0;
      return;
    }
    if (t.shape[width] != 0) {
      Remember(t, width, t.shape[width]);
    } else {
      ++t.spec_since[width];
    }
  }
  // One plan's or request's part of a `plans` or `members` identity
  // (Shaped): summed, so the order they are met in does not matter.
  static constexpr std::uint64_t Identity(std::uint64_t id) {
    std::uint64_t z = id + 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31U);
  }
  // Whether a due probe at this width may run now: its run's plain shape
  // has draft-verify graphs already (Shaped), so the pair pays no planning
  // or capture (warm-up, not speculation: DeepSeek V4 C4's first probe at
  // a new turn's shape took 0.63 s + 0.28 s for 26 tokens, SpeedPolicy-1
  // r7). A probe that waits keeps no count and simply waits: a probe at a
  // shape without graphs (r8's 0.65 s after waiting an interval) is never
  // run while the width knows any shape; acceptance following resumes when
  // a known shape occurs. A width that knows none (before its first
  // shape with two runs, or once newer single-run shapes displaced them
  // all from its ring of kShapes; a calibrated service
  // that started plain from its record, RecordedKept, runs no draft-verify
  // wave there before its first probe) probes at the first eligible wave:
  // otherwise it would never probe, never measure an average of its own,
  // and its record would never be rewritten.
  // `members`: the wave about to run's (Shaped); a wave starting a new run
  // has no known shape yet.
  bool ProbeReady(std::uint32_t width, std::uint64_t members, bool sampling = false) const {
    if (width < 1 || width > kMaxWidth) {
      return true;
    }
    const Track& t = track(sampling);
    return t.probe_left[width] == 0 || ShapeKnown(width, members, sampling) ||
           std::ranges::none_of(t.known[width],
                                [](const KnownShape& k) { return k.runs >= kWarmRuns; });
  }
  // Whether the run's plain shape has draft-verify graphs (Shaped). A
  // probe at a known shape that still plans or captures (a drafter's
  // catch-up shape new to each plain run) pays that every probe: its
  // charge, not warm-up.
  bool ShapeKnown(std::uint32_t width, std::uint64_t members, bool sampling = false) const {
    if (width < 1 || width > kMaxWidth) {
      return false;
    }
    const Track& t = track(sampling);
    if (width != t.run_width || members != t.run_members) {
      return false;  // a new run: its shape is not known before its plain waves
    }
    const std::uint64_t shape = t.shape[width];
    return shape != 0 && std::ranges::any_of(t.known[width], [shape](const KnownShape& k) {
             return k.plans == shape && k.runs >= kWarmRuns;
           });
  }

  // A width's cost measured since the service started (the calibration's
  // first measurement of it, greedy or sampled waves'): taken where none is
  // in force. A `bound` (CalibrationSamples::SettleWave's: at least the true
  // cost, from a narrower width's plain waves) holds only until the width's
  // own measurement replaces it: kept drifting down after it settled would
  // otherwise choose plain against an inflated cost for the whole service.
  // A `measured` cost (the service's own timed waves, kSamples of each form,
  // CalibrationSamples::measured) replaces any in force, a record's
  // included, and keeps following those waves: a record or an early settle
  // that under-states the service's verify would otherwise speculate where
  // it loses (DeepSeek V4 C4 at 3.02 against 3.2-3.4 run, SpeedPolicy-1).
  void Calibrate(std::uint32_t width, double cost, bool sampling = false, bool bound = false,
                 bool measured = false) {
    Track& t = track(sampling);
    if (width < 1 || width > kMaxWidth || !(cost > 0) || !std::isfinite(cost)) {
      return;
    }
    if (t.cost[width] > 0 && !t.bound[width] && measured && !bound) {
      // The probe charge stays (measured beyond whichever cost was in
      // force, a few percent apart); the choice follows the new cost.
      t.cost[width] = cost;
      Decide(t, width);
      return;
    }
    if (t.cost[width] > 0 && (!t.bound[width] || bound)) {
      return;
    }
    const bool replaced = t.cost[width] > 0;
    t.cost[width] = cost;
    t.bound[width] = bound;
    t.since_probe[width] = 0;
    if (replaced) {
      // The probe charge was measured against the bound: measured again.
      t.charge[width] = 0;
      t.charged[width] = 0;
      t.recorded[width] = false;
      t.probe_measured[width] = 0;
      t.probe_timed[width] = 0;
      t.probe_waves[width] = 0;
      t.probe_every[width] = kProbeEvery;
      t.probe_left[width] = 0;
      t.tie_backoff[width] = 0;
      t.trial[width] = {};
    }
    Decide(t, width);
  }

  // A width's moving average of tokens its draft-verify waves commit a
  // request, and its cost in force (0: unmeasured).
  double kept(std::uint32_t width, bool sampling = false) const {
    return width <= kMaxWidth ? track(sampling).kept[width] : 0;
  }
  // The draft-verify waves that fed the average.
  std::uint64_t seen(std::uint32_t width, bool sampling = false) const {
    return width <= kMaxWidth ? track(sampling).seen[width] : 0;
  }
  double cost(std::uint32_t width, bool sampling = false) const {
    return width <= kMaxWidth ? track(sampling).cost[width] : 0;
  }
  // Plain waves between probe pairs at a width, and its probe charge in
  // force (0 until measured).
  std::uint32_t probe_every(std::uint32_t width, bool sampling = false) const {
    return width <= kMaxWidth ? track(sampling).probe_every[width] : 0;
  }
  // Probe pairs at a width whose every wave was charged (ChargeProbe), up to
  // kChargePairs (tests and the report).
  std::uint32_t charged_pairs(std::uint32_t width, bool sampling = false) const {
    return width <= kMaxWidth ? static_cast<std::uint32_t>(track(sampling).charged[width]) : 0;
  }
  double probe_charge(std::uint32_t width, bool sampling = false) const {
    return width <= kMaxWidth ? track(sampling).charge[width] : 0;
  }

  bool operator==(const AdaptiveWaveMode&) const = default;

 private:
  static constexpr std::uint64_t kExplore = 3;
  static constexpr std::uint32_t kProbe = 2;
  static constexpr std::uint32_t kProbeEvery = 64;
  static constexpr std::uint32_t kProbeMost = 1024;
  // A near-tie width's longest interval (Near), and its doublings' most.
  static constexpr std::uint32_t kTieMost = 16384;
  static constexpr std::uint32_t kTieDoublings = 8;
  // A trial's bound: standard errors of its samples' mean (Test).
  static constexpr double kZ = 1.0;
  // Counted waves in a width's recent mean (Recent).
  static constexpr std::uint32_t kRecent = 8;
  static constexpr double kProbeShare = 0.01;
  static constexpr std::uint32_t kChargePairs = 3;
  static constexpr double kWeight = 1.0 / 32;
  // Draft-verify waves at a shape before its graphs exist (planned, then
  // captured on the second run, D-090).
  static constexpr std::uint32_t kWarmRuns = 2;
  // The latest shapes remembered a width: a hint for probes, not a cache
  // (an older shape's graphs are the reclaim order's first to go; a shape
  // forgotten only defers a probe).
  static constexpr std::size_t kShapes = 16;
  // A speculative run a probe started: its counted waves' tokens a request.
  struct Trial {
    bool active = false;
    std::uint32_t n = 0;
    double sum = 0;
    double squares = 0;
    bool operator==(const Trial&) const = default;
  };
  struct KnownShape {
    std::uint64_t plans = 0;
    std::uint32_t runs = 0;
    bool operator==(const KnownShape&) const = default;
  };
  // Each width's own: acceptance differs by width (a wave's shared depth
  // cap, history waves' anchor-only members), so one average would let one
  // width's waves choose another's form.
  template <typename T>
  using ByWidth = std::array<T, kMaxWidth + 1>;
  struct Track {
    Costs cost{};
    ByWidth<std::uint64_t> seen{};
    ByWidth<double> kept{};
    ByWidth<Mode> preferred = [] {
      ByWidth<Mode> all{};
      all.fill(Mode::kSpeculative);
      return all;
    }();
    ByWidth<std::uint32_t> since_probe{};
    ByWidth<std::uint32_t> probe_every = [] {
      ByWidth<std::uint32_t> all{};
      all.fill(kProbeEvery);
      return all;
    }();
    ByWidth<std::uint32_t> probe_left{};
    ByWidth<double> probe_kept{};                   // tokens the current pair kept a request
    ByWidth<double> probe_measured{};               // the current pair's measured charge
    ByWidth<std::uint32_t> probe_timed{};           // the current pair's waves charged
    ByWidth<std::uint32_t> probe_waves{};           // the current pair's waves run
    ByWidth<double> charge{};                       // a probe's cost beyond cost[w], once measured
    ByWidth<std::uint32_t> charged{};               // pairs that set the charge
    ByWidth<bool> recorded{};                       // charge[w] is a record's (RecordedCharge)
    ByWidth<bool> bound{};                          // cost[w] is a bound (Calibrate)
    ByWidth<bool> kept_recorded{};                  // kept[w] started from a record (RecordedKept)
    ByWidth<std::uint32_t> tie_backoff{};           // near-tie pairs and runs in a row (Near)
    ByWidth<Trial> trial{};                         // the run a probe started (Test)
    ByWidth<std::array<double, kRecent>> recent{};  // the latest counted waves' kept
    ByWidth<std::uint64_t> recent_n{};              // counted waves into `recent`
    ByWidth<std::array<std::array<std::uint32_t, kMaxWidth>, kMemberWindow>> member_kept{};
    ByWidth<std::uint32_t> member_n{};
    ByWidth<std::uint64_t> member_sig{};
    ByWidth<std::uint64_t> shape{};                    // the run's plain shape (0: none yet)
    ByWidth<std::uint32_t> spec_since{};               // draft-verify waves leading the run
    ByWidth<std::array<KnownShape, kShapes>> known{};  // shapes with draft-verify graphs
    ByWidth<std::uint32_t> known_next{};               // the oldest's index
    std::uint32_t run_width = 0;                       // the run's width (0: none) and members
    std::uint64_t run_members = 0;
    std::uint32_t tail_from = 0;  // a reply tail's widest run (0: not a tail)
    bool operator==(const Track&) const = default;
  };
  const Track& track(bool sampling) const { return sampling ? sampled_ : greedy_; }
  Track& track(bool sampling) { return sampling ? sampled_ : greedy_; }

  // After a pair that left plain preferred: probes lose at most
  // kProbeShare of plain's time once the width's charge is known.
  // `pair_kept`: the tokens a pair keeps a request (the pair's own, or
  // kProbe x the average's when speculation was just left).
  // A near-tie width (Near) bounds the pair's whole time instead, charge
  // measured or not, and doubles per near-tie outcome in a row (Backoff).
  static void Stretch(Track& t, std::uint32_t w) { Stretch(t, w, t.probe_kept[w]); }
  static void Stretch(Track& t, std::uint32_t w, double pair_kept) {
    const bool near = Near(t, w, pair_kept / kProbe);
    if (near) {
      const std::uint32_t doubled = kProbeEvery << std::min(t.tie_backoff[w], kTieDoublings);
      t.probe_every[w] = std::max(t.probe_every[w], std::min(doubled, kTieMost));
    } else if (t.charged[w] == 0 && !t.recorded[w]) {
      return;
    }
    const double pair = kProbe * (t.cost[w] + t.charge[w]);
    const double lost = near ? pair : std::max(0.0, pair - pair_kept);
    // Rounded up (past a rounding error's last digit).
    const double share = std::ceil((lost / kProbeShare) - 1e-6);
    const auto need =
        static_cast<std::uint32_t>(std::min<double>(share, near ? kTieMost : kProbeMost));
    t.probe_every[w] = std::max(t.probe_every[w], need);
  }
  // Whether a width's `kept` (an estimate of its tokens a request: a
  // pair's own, a trial's mean, the recent waves') sits near the line:
  // neither form wins by kWin (kept over cost within 1 / kWin to kWin).
  static bool Near(const Track& t, std::uint32_t w, double kept) {
    if (t.cost[w] <= 0) return false;
    const double ratio = kept / t.cost[w];
    return ratio > 1.0 / SpeedPolicy::kWin && ratio < SpeedPolicy::kWin;
  }
  // A pair or run that ended in plain: near the line, one more doubling;
  // elsewhere the doublings start over.
  static void Backoff(Track& t, std::uint32_t w, double kept) {
    t.tie_backoff[w] = Near(t, w, kept) ? std::min(t.tie_backoff[w] + 1, kTieDoublings) : 0;
  }
  // The mean of a width's latest kRecent counted waves (the average where
  // there are none: a record's). Leaving speculation on the slow average
  // always happens with that average just under kWin, so whether the
  // width now sits near the line is judged on its latest waves.
  static double Recent(const Track& t, std::uint32_t w) {
    const auto n = static_cast<std::uint32_t>(std::min<std::uint64_t>(t.recent_n[w], kRecent));
    if (n == 0) return t.kept[w];
    double sum = 0;
    for (std::uint32_t i = 0; i < n; ++i) sum += t.recent[w][i];
    return sum / n;
  }
  // A trial's next sample (a counted draft-verify wave's tokens a request),
  // while speculation runs on a probe's evidence: once its mean's upper
  // bound (kZ standard errors, two samples or more) is below kWin x cost,
  // plain is taken again, the average set to that mean; once its lower
  // bound is at least that, speculation has won and the trial ends.
  static void Test(Track& t, std::uint32_t w, double kept) {
    Trial& r = t.trial[w];
    if (!r.active) return;
    ++r.n;
    r.sum += kept;
    r.squares += kept * kept;
    if (t.preferred[w] != Mode::kSpeculative || r.n < 2) return;
    const double n = r.n;
    const double mean = r.sum / n;
    const double variance = std::max(0.0, (r.squares - (n * mean * mean)) / (n - 1));
    const double error = kZ * std::sqrt(variance / n);
    const double bar = SpeedPolicy::kWin * t.cost[w];
    if (mean + error < bar) {
      t.kept[w] = mean;
      t.preferred[w] = Mode::kPlain;
      Leave(t, w, kProbe * mean);
    } else if (mean - error >= bar) {
      r.active = false;
      t.tie_backoff[w] = 0;
    }
  }

  // A reply tail's form at an unmeasured width: the nearest wider width
  // with a measured cost and a decided average, so tails of a wave that
  // runs plain run plain rather than speculating blind (DeepSeek V4 C4's
  // width-2 tails took 0.13 s draft-verify waves for one token a request,
  // SpeedPolicy-1 r7); speculation where no wider width is decided. Only
  // for tails: a lone request or a new wave at an uncosted width speculates
  // (a long-context one is never timed, so a borrowed plain would hold).
  static Mode Unproven(const Track& t, std::uint32_t w) {
    for (std::uint32_t n = w + 1; n <= kMaxWidth; ++n) {
      if (t.cost[n] > 0 && t.seen[n] >= kExplore) {
        return t.preferred[n];
      }
    }
    return Mode::kSpeculative;
  }
  static void Remember(Track& t, std::uint32_t w, std::uint64_t plans) {
    for (KnownShape& k : t.known[w]) {
      if (k.plans == plans) {
        ++k.runs;
        return;
      }
    }
    t.known[w][t.known_next[w]] = {.plans = plans, .runs = 1};
    t.known_next[w] = (t.known_next[w] + 1) % kShapes;
  }

  static void Decide(Track& t, std::uint32_t w) {
    if (t.seen[w] < kExplore || t.cost[w] <= 0) {
      return;
    }
    const bool now = t.preferred[w] == Mode::kSpeculative;
    t.preferred[w] =
        SpeedPolicy::Prefers(t.kept[w] / t.cost[w], now) ? Mode::kSpeculative : Mode::kPlain;
    if (now && t.preferred[w] == Mode::kPlain) {
      Leave(t, w, kProbe * Recent(t, w));
    }
  }
  // Leaving speculation commits to a switch back: the next probe pays
  // the drafter's catch-up again (the measured charge). The first
  // interval is long enough that it loses at most kProbeShare of
  // plain's time, as after a pair that confirms plain, so an average
  // near the line costs one charge a long plain run, not one every
  // kProbeEvery waves (near the line, longer: Stretch).
  static void Leave(Track& t, std::uint32_t w, double pair_kept) {
    t.probe_every[w] = kProbeEvery;
    t.since_probe[w] = 0;
    t.trial[w].active = false;
    Backoff(t, w, pair_kept / kProbe);
    Stretch(t, w, pair_kept);
  }

  Force force_;
  Track greedy_{};
  Track sampled_{};
};

}  // namespace llmp::execution

#endif  // LLMP_EXECUTION_ADAPTIVE_WAVE_MODE_H_
