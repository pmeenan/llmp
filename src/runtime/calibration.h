// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Calibration on this machine (D-103's second layer;
// docs/runtime-serving.md#calibration): a model's measured speed trades,
// recorded under the state role and used by registration whenever the
// record was measured for the same artifacts, device, driver and build.
//
// The record: `<state>/calibration/<artifact ID>-<configuration>.json`
// (CalibrationName: the configuration is 16 hex digits of the SHA-256 of
// the drafter and the settings measured with), one JSON object,
//
//   {"format":"llmp-model-calibration-v1",
//    "artifact":"<64 hex>", "drafter":"<64 hex>" or null,
//    "device":"NVIDIA GB10 sm_121, driver 580.95.05, CUDA 13.0",
//    "build":"0.3.0-dev.12+g1234567",
//    "values":{"prefill_floor_tok_s":333, "wave_costs":[2.1, ...], ...}}
//
// whose values are settings' keys (config::ModelKeys) of the measured kind
// (CalibrationKeys), each within its key's range. A record measured for
// another device, driver, build or drafter is stale: not used, and
// replaced when the model is measured again. One that is not this format,
// names another artifact, or holds an unknown key or a value out of range
// is refused (logged, not used), and replaced the same way. Records are
// written atomically (a new file renamed over the old, both synced),
// created 0600 in a 0700 directory, and read back as any regular file is;
// a directory or record found with other owners or modes is used
// (CalibrationDirectoryNote says so).
//
// What is measured, passively, from a model's first uses
// (CalibrationSamples): its prefill and decode speeds at short context
// (the floors are a third of them, the margin for depth), prefill's cost a
// token (the reclaim order's recompute cost),
// DeepSeek's draft-verify against plain wave times at each width, and
// Qwen3.8's three-draft against two-draft step times. A value is recorded
// once enough samples agree; it is in force from the next registration,
// never mid-service, so a running schedule never changes with wall time.
// Wave costs are the exception: the speed policy's cost at a width follows
// the service's own timed waves (SettleWave, AdaptiveWaveMode::Calibrate),
// and a record they differ from is rewritten. So are probe charges (a
// greedy probe pair's cost beyond its wave cost, AdaptiveWaveMode::
// ChargeProbe): a service's own full measurement is recorded where it
// differs, and the next service starts with it (RecordedCharge).
// Prefill chunk rows and the request-slot knee need controlled runs and
// keep their fallbacks; kernel schedules are later work.

#ifndef LLMP_RUNTIME_CALIBRATION_H_
#define LLMP_RUNTIME_CALIBRATION_H_

#include <sys/types.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "config/node_config.h"
#include "engine/run_stats.h"
#include "execution/adaptive_wave_mode.h"
#include "runtime/model_settings.h"

namespace llmp::runtime {

inline constexpr std::string_view kCalibrationFormat = "llmp-model-calibration-v1";
inline constexpr std::size_t kMaxCalibrationBytes = std::size_t{64} << 10U;
// The settings a calibration may hold.
inline constexpr std::array<std::string_view, 10> kCalibrationKeys = {
    "prefill_chunk",          "max_slots",       "prefill_floor_tok_s", "decode_floor_tok_s",
    "recompute_ms_per_token", "wave_costs",      "probe_charges",       "wave_kept",
    "plain_wave_ms",          "depth_cost_ratio"};

// What a record is for.
struct CalibrationKey {
  std::string artifact;
  std::string drafter;   // empty: none
  std::string device;    // providers::DeviceIdentity
  std::string build;     // base::BuildInfo's version (BuildIdentity)
  std::string settings;  // MeasuredWith: the settings its measurements depend on
};

// The settings a measurement depends on, as resolved without calibration
// (override, derived or fallback): context, speculation, draft rows, prefill chunk
// rows, request slots, the output-A/HCA prefill and the wave form; Qwen's
// wave lanes, effective draft vocabulary, shared draft cap, joined-draft
// limit, wave read alignment and depth cost ratio. Another configuration
// of them makes a record stale. The depth ratio here is resolved without
// calibration, so the recorded ratio does not invalidate its own key.
// Shared serving appends the actual bound spec digest. Old records without
// that identity are stale; legacy keys and artifact-named storage stay intact.
// Override presence for the chunk, slot cap and depth ratio also matters:
// setting the fallback value explicitly bypasses a calibrated value.
// DeepSeek also keys its uncalibrated wave costs and the number of leading
// widths overridden: equal fallback-valued prefixes of different lengths
// can bypass different calibrated widths. Its own calibrated costs do not
// invalidate the key, which registration resolves without calibration.
std::string MeasuredWith(const ModelSettings& s);

// This build's identity: its version, and for a tree without Git metadata
// or with uncommitted changes (whose version does not change between
// builds: "0.1.0-dev+unknown") also the executable's size and modification
// time, so a rebuilt binary is measured again.
std::string BuildIdentity();

// The key of a configured model's record on this host: its artifact and
// drafter, this host's device and driver (providers::DeviceIdentity, probed
// once a process), this build (BuildIdentity) and its settings resolved
// without calibration (MeasuredWith).
CalibrationKey CalibrationKeyOf(const config::ModelEntry& entry, const ModelSettings& uncalibrated);

// The record's file name for `key`: its artifact, and a digest of its
// drafter and settings, so aliases of one artifact keep a record each; a
// record for another device or build replaces the stale one in place.
std::string CalibrationName(const CalibrationKey& key);
// The record's path for `key` under the state role.
std::filesystem::path CalibrationPath(const std::filesystem::path& state,
                                      const CalibrationKey& key);

// A record as found: the calibration in force, if any, and otherwise why
// none ("none recorded", "stale: ...", or "refused: ..." for a corrupt or
// foreign one, which `refused` marks).
struct CalibrationRead {
  std::optional<Calibration> calibration;
  std::string note;
  bool refused = false;
};

// A record's text, checked against `key` (stale) and its format (refused).
CalibrationRead ParseCalibration(std::string_view text, const CalibrationKey& key);
// The record of `key` under `state` (a regular file; its owner and mode
// are the filesystem's business).
CalibrationRead ReadCalibration(const std::filesystem::path& state, const CalibrationKey& key);
// How `<state>/calibration`, if it exists, departs from owner-only (empty
// if not): a note for the log, once per start (platform::PrivacyNote).
std::string CalibrationDirectoryNote(const std::filesystem::path& state);
// The record's text for `calibration`, measured for `key`.
std::string FormatCalibration(const Calibration& calibration, const CalibrationKey& key);
// Writes it atomically, creating `<state>/calibration` (0700) if absent; an
// existing directory is used as it is.
std::expected<void, std::string> WriteCalibration(const std::filesystem::path& state,
                                                  const CalibrationKey& key,
                                                  const Calibration& calibration);

// A model's first uses, measured: each kind of sample kept until its value
// is known. Not thread-safe: the driver's thread alone records.
class CalibrationSamples {
 public:
  // A value is measured from at least this many samples (their median).
  static constexpr std::size_t kSamples = 8;
  // Speeds count at short context only: chunks and steps from before it.
  static constexpr std::uint32_t kShortContext = 32768;
  // The floors are the measured speeds over this margin (for depth).
  static constexpr double kFloorMargin = 3.0;

  // Held: timed samples are dropped, while their host times hold other
  // work than theirs (another model's units run beside a step, M6 P4c).
  void Hold(bool held) { held_ = held; }
  // A prefill chunk of `rows` from position `at` in `seconds`.
  void PrefillChunk(std::uint32_t at, std::uint32_t rows, double seconds);
  // A whole prefill from position 0 to `end` in `seconds`: what dropping
  // its conversation would cost again, a token.
  void Prefill(std::uint32_t end, double seconds);
  // A decode step or wave from position `at` (its members' least) that
  // committed `tokens` a request, on average, in `seconds`: each request's
  // decode speed, peers sharing the wave included.
  void DecodeStep(std::uint32_t at, double tokens, double seconds);
  // A wave of `width` requests in either form, in `seconds`, from position
  // `at` (its members' least; short context only, as DecodeStep), whose
  // members' positions sum to `context` (by default width x at).
  void Wave(std::uint32_t width, bool speculative, double seconds, std::uint32_t at = 0,
            std::optional<std::uint64_t> context = std::nullopt);
  // A width's greedy probe charge, once the service's own pairs set it
  // (AdaptiveWaveMode::charge_measured): recorded where the record has
  // none or one more than kRecordedDrift away.
  void ProbeCharge(std::uint32_t width, double charge);
  // A width's greedy average of tokens a draft-verify wave commits a
  // request, once the service's own waves set it (AdaptiveWaveMode::
  // kept_measured), and a steady greedy plain wave's seconds: the next
  // service starts from them (RecordedKept; what a probe is charged
  // against), recorded where the record has none or one more than
  // kSeedDrift away.
  void WaveKept(std::uint32_t width, double kept);
  void PlainWave(std::uint32_t width, double seconds);
  static constexpr double kSeedDrift = 0.05;
  // A lone speculative step of `depth` drafts in `seconds`.
  void DraftStep(std::uint32_t depth, double seconds);
  // The fewest samples of each form that may settle a wave cost early.
  static constexpr std::size_t kFewSamples = 3;
  // A width's verify/plain wave-cost ratio once its samples settle it (so
  // its exploration stops, WaveCostExploration::Settle, and the cost takes
  // effect at once; Take records it): the medians' ratio after kSamples of
  // each form, or after kFewSamples where even the samples' extremes agree
  // on the speed policy's choice at `kept`, the tokens this width's
  // speculative waves commit a request: kept x the least plain time over
  // the most verify time at least SpeedPolicy::kEnter (speculation wins) or
  // kept x the most over the least below SpeedPolicy::kWin (it does not).
  // With too few plain samples at this width, a narrower width's plain
  // waves that read no more context than any verify here (Wave's
  // `context`) bound its plain wave from below (the same weights, fewer
  // rows and cells), so
  // speculation that wins against those (and this width's own plain waves)
  // settles it with no plain wave here; its cost is then the ratio to
  // those samples' median, at least the true one. Such a bound holds in
  // this service only, and only until kSamples of this width's own plain
  // waves measure the cost, which then replaces it (bounded() turns false):
  // Take never records a bound. nullopt while unsettled.
  std::optional<double> SettleWave(std::uint32_t width, double kept);
  // Whether a width's settled cost is still a bound.
  bool bounded(std::uint32_t width) const {
    return width >= 1 && width - 1 < bounded_.size() && bounded_[width - 1];
  }
  // Whether a width's settled cost is this service's own measurement: the
  // medians' ratio over kSamples of each form (of the latest 64 each),
  // which replaces any cost in force (AdaptiveWaveMode::Calibrate's
  // `measured`) and a recorded one it differs from (Take).
  bool measured(std::uint32_t width) const {
    return width >= 1 && width - 1 < measured_.size() && measured_[width - 1];
  }
  // A recorded wave cost is rewritten when the service's measurement
  // differs from it by more than this share.
  static constexpr double kRecordedDrift = 0.01;
  // A width recorded from fewer than kSamples of a form (reply tails):
  // only when that form's samples agree within this ratio.
  static constexpr double kFewSpread = 1.10;
  // A recorded probe charge's most (probe_charges' range).
  static constexpr double kMostProbeCharge = 1000;

  // The values measured so far over `known` (the record's, or none):
  // nullopt when nothing is new since the last Take.
  std::optional<Calibration> Take(const Calibration& known);
  // Every sample not yet taken dropped: a hang's cancelled unit (D-102) may
  // have been timed among them, and a hang's wait is no measure of the
  // machine. Measuring starts over.
  void Forget() { *this = CalibrationSamples{}; }

 private:
  static std::optional<double> Median(std::vector<double> samples);
  static std::optional<double> FewMedian(std::vector<double> samples);  // any count
  std::vector<double> prefill_rates_;
  std::vector<double> decode_rates_;
  std::vector<double> recompute_;
  std::array<std::vector<double>, config::kMaxWaveCostWidths> verify_waves_{};
  std::array<std::vector<double>, config::kMaxWaveCostWidths> plain_waves_{};
  std::array<double, config::kMaxWaveCostWidths> settled_{};  // SettleWave's, by width - 1
  std::array<bool, config::kMaxWaveCostWidths> bounded_{};    // settled_ is a bound
  std::array<bool, config::kMaxWaveCostWidths> measured_{};   // settled_ is kSamples' medians
  // The context a wave's members read (their positions summed): the least
  // of a width's timed verifies, and each plain sample's.
  std::array<std::uint64_t, config::kMaxWaveCostWidths> verify_least_context_{};
  std::array<std::vector<std::uint64_t>, config::kMaxWaveCostWidths> plain_context_{};
  std::array<std::optional<double>, config::kMaxWaveCostWidths> charges_{};   // by width - 1
  std::array<std::optional<double>, config::kMaxWaveCostWidths> kept_{};      // by width - 1
  std::array<std::optional<double>, config::kMaxWaveCostWidths> plain_ms_{};  // by width - 1
  std::vector<double> depth2_;
  std::vector<double> depth3_;
  bool fresh_ = false;  // a sample since the last Take
  bool held_ = false;   // Hold
};

// Compare before and after a wave. Only steady execution belongs in cost
// samples, including probes at shapes whose graphs may have been reclaimed.
using WaveCostMark = std::array<std::uint64_t, 6>;
inline WaveCostMark MarkWaveCost(const engine::GraphStats& stats, bool graphs,
                                 std::uint64_t installations, std::uint64_t overlap) {
  return {stats.captured, stats.refused, stats.recordings, graphs ? stats.eager : 0U,
          installations,  overlap};
}

// Any speculative model's bounded first-use wave-cost measurement (widths 1
// to 8; the speed policy's costs, execution/adaptive_wave_mode.h). Keep the
// adaptive choice for explicit cost prefixes, calibrated widths and forced
// forms. Other widths run both forms in turns of kRun waves (so a turn's
// first speculative wave, which catches its drafter up on the plain rows, is
// the only one paying for it, and is not timed: Timed) until each form has
// kSamples timed waves, at most kMostWaves waves; a width's first
// measurement then takes effect in the service (Llm::TakeWaveCosts), and
// kSamples of each form's own timed waves then replace any cost in force but
// a configured one, and keep following them (SettleWave). Greedy waves explore against the record's
// costs; sampled waves' costs are measured in each service (a second instance).
class WaveCostExploration {
 public:
  using Mode = execution::AdaptiveWaveMode::Mode;
  static constexpr std::size_t kRun = 4;
  static constexpr std::size_t kMostWaves = 8 * CalibrationSamples::kSamples;
  // Greedy waves (a sampling member's keep `selected`): explore where the
  // width has no calibrated or configured cost and the form is auto.
  Mode Choose(Mode selected, std::uint32_t width, bool sampled, const ModelSettings& settings,
              const Calibration& known);
  // Any waves: explore where `unmeasured`. Speculation leads until it has
  // CalibrationSamples::kFewSamples timed waves (plain where `selected`
  // is plain at the width's first exploration), then runs of kRun of the
  // other form first alternate, until each form has kSamples timed or
  // kMostWaves ran.
  Mode Choose(Mode selected, std::uint32_t width, bool unmeasured);
  // A wave chosen here ran in `mode`; `timed`: its time was a sample.
  void Ran(std::uint32_t width, Mode mode, bool timed);
  // The width's cost is settled (CalibrationSamples::SettleWave): no more
  // exploration there.
  void Settle(std::uint32_t width) {
    if (width <= execution::AdaptiveWaveMode::kMaxWidth) settled_[width] = true;
  }
  // Whether a wave of `width` in `mode` now may be timed: not a turn's first
  // speculative wave after plain ones (its drafter's catch-up).
  bool Timeable(std::uint32_t width, Mode mode) const {
    return width <= execution::AdaptiveWaveMode::kMaxWidth &&
           (mode == Mode::kPlain || !after_plain_[width]);
  }

 private:
  using ByWidth = std::array<std::size_t, execution::AdaptiveWaveMode::kMaxWidth + 1>;
  ByWidth explored_{};    // waves explored, against kMostWaves
  ByWidth alternated_{};  // waves explored after speculation's lead, by run
  ByWidth timed_spec_{};
  ByWidth timed_plain_{};
  std::array<bool, execution::AdaptiveWaveMode::kMaxWidth + 1> after_plain_{};
  std::array<bool, execution::AdaptiveWaveMode::kMaxWidth + 1> settled_{};
  std::array<bool, execution::AdaptiveWaveMode::kMaxWidth + 1> lead_plain_{};  // plain led
};

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_CALIBRATION_H_
