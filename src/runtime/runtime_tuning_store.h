// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Unified lightweight numeric runtime tuning store and live EMA tracker
// persisted per (model_id, device_fingerprint) under `<state_dir>/tuning/`.
//
// Stores ONLY non-sensitive numeric measurements (prefill recompute ms/tok,
// pager SSD transfer rates, verify/plain wave cost curves, and winning
// prefill_chunk) — zero prompt, KV, or token content (D-014 privacy-safe).
// Persisted exclusively off the hot path (turn/conversation end or Close()).

#ifndef LLMP_RUNTIME_RUNTIME_TUNING_STORE_H_
#define LLMP_RUNTIME_RUNTIME_TUNING_STORE_H_

#include <array>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "config/node_config.h"
#include "execution/draft_schedule.h"
#include "runtime/model_settings.h"

namespace llmp::runtime {

struct RuntimeTuningKey {
  std::string model_id;
  std::string device_fingerprint;
};

struct RuntimeTuningRecord {
  // Live-observed prefill recompute cost (ms / token) for pager reclaim order.
  double recompute_ms_per_token = 0.0;
  std::uint64_t recompute_samples = 0;

  // Live-observed storage transfer rates (bytes / sec) for pager cost model.
  double restore_bytes_per_sec = 0.0;
  std::uint64_t restore_samples = 0;
  double spill_bytes_per_sec = 0.0;
  std::uint64_t spill_samples = 0;
  double weight_read_bytes_per_sec = 0.0;
  std::uint64_t weight_read_samples = 0;

  // Live-observed verify cost curve by wave width (index = width - 1).
  std::array<double, config::kMaxWaveCostWidths> plain_wave_ms{};
  std::array<std::uint64_t, config::kMaxWaveCostWidths> plain_wave_samples{};
  std::array<double, config::kMaxWaveCostWidths> verify_wave_ms{};
  std::array<std::uint64_t, config::kMaxWaveCostWidths> verify_wave_samples{};
  std::array<double, config::kMaxWaveCostWidths> wave_costs{};
  double depth_cost_ratio = 0.0;
  std::uint64_t depth_cost_samples = 0;

  // Adaptive prefill_chunk winner observed on long prefills (>= 2048 tokens).
  std::uint32_t prefill_chunk = 0;
  double prefill_chunk_tok_s = 0.0;
  std::uint64_t prefill_chunk_samples = 0;
  std::uint32_t prefill_chunk_probed_max = 0;

  // Calibrated VerifyWidthSelector (plain_ms, c0, c1) per (wave_width, context_band).
  std::vector<execution::VerifyWidthSelector::PersistedCostCell> verify_width_costs;

  // Measured VerifyBucketCosts per (wave_width, context_band, canonical row bucket).
  std::vector<execution::VerifyBucketCosts::PersistedCell> verify_bucket_costs;

  bool empty() const;
};

// In-memory EMA tracker updated during normal serving and flushed off the hot
// path via SaveRuntimeTuning().
class RuntimeTuningTracker {
 public:
  static constexpr double kEmaAlpha = 0.25;
  static constexpr std::uint64_t kMinRecomputeSamples = 2;
  static constexpr std::uint64_t kMinWaveSamples = 2;
  static constexpr std::uint32_t kLongPrefillTokens = 2048;
  static constexpr double kPrefillChunkMinGain = 1.03;
  static constexpr std::uint64_t kMinTransferBytes = std::uint64_t{64} << 10U;

  void Seed(const RuntimeTuningRecord& record);

  // Records a real prefill (tokens, elapsed_seconds). Returns true once
  // recompute_samples >= kMinRecomputeSamples and recompute_ms_per_token is
  // ready to replace static estimates.
  bool ObservePrefill(std::uint32_t tokens, double elapsed_seconds);

  // Records real pager storage transfers (bytes, elapsed_seconds).
  void ObserveRestoreTransfer(std::uint64_t bytes, double elapsed_seconds);
  void ObserveSpillTransfer(std::uint64_t bytes, double elapsed_seconds);
  void ObserveWeightReadTransfer(std::uint64_t bytes, double elapsed_seconds);

  // Records steady plain/verify wave durations at `width` (1..kMaxWaveCostWidths).
  // Returns the updated verify/plain wave cost ratio when both forms have
  // reached kMinWaveSamples.
  std::optional<double> ObservePlainWave(std::uint32_t width, double elapsed_seconds);
  std::optional<double> ObserveVerifyWave(std::uint32_t width, double elapsed_seconds);

  // Records an observed depth cost ratio (e.g. 3-draft vs 2-draft or verify/plain).
  // Returns the smoothed ratio once depth_cost_samples >= kMinWaveSamples.
  std::optional<double> ObserveDepthCostRatio(double ratio);

  // Records a long prefill (>= kLongPrefillTokens) at `active_chunk`.
  // Returns a suggested next `prefill_chunk` when probing up within
  // `max_allowed_chunk` (if `free_vram_ok`) or reverting after a probe.
  std::optional<std::uint32_t> ObservePrefillChunk(std::uint32_t active_chunk,
                                                   std::uint32_t prompt_tokens,
                                                   double elapsed_seconds,
                                                   std::uint32_t max_allowed_chunk,
                                                   bool free_vram_ok);

  // Updates persisted VerifyWidthSelector calibrated cost cells when changed.
  void SetVerifyWidthCosts(std::vector<execution::VerifyWidthSelector::PersistedCostCell> cells);

  // Updates persisted VerifyBucketCosts cells when changed.
  void SetVerifyBucketCosts(std::vector<execution::VerifyBucketCosts::PersistedCell> cells);

  const RuntimeTuningRecord& record() const { return record_; }
  bool dirty() const { return dirty_; }
  void ClearDirty() { dirty_ = false; }

 private:
  RuntimeTuningRecord record_{};
  bool dirty_ = false;
};

// Cached device+driver fingerprint for this host (probed once per process).
std::string CurrentDeviceFingerprint();

// Path under `<state_dir>/tuning/<sha256_24>.json`.
std::filesystem::path RuntimeTuningPath(const std::filesystem::path& state_dir,
                                        const RuntimeTuningKey& key);

// Loads a persisted tuning record, or returns std::nullopt when absent,
// unreadable, truncated, or invalid (never refuses serving).
std::optional<RuntimeTuningRecord> LoadRuntimeTuning(const std::filesystem::path& state_dir,
                                                     const RuntimeTuningKey& key);

// Atomically persists a tuning record into `<state_dir>/tuning/` using private
// directory/file permissions (0700 / atomic replace).
std::expected<void, std::string> SaveRuntimeTuning(const std::filesystem::path& state_dir,
                                                   const RuntimeTuningKey& key,
                                                   const RuntimeTuningRecord& record);

// Applies persisted tuning values to `settings` for any field that was NOT
// explicitly overridden by the user (SettingSource::kOverride always wins).
void ApplyRuntimeTuning(ModelSettings& settings, const RuntimeTuningRecord& record);

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_RUNTIME_TUNING_STORE_H_
