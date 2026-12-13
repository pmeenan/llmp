// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/runtime_tuning_store.h"

#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>

#include "runtime/model_settings.h"

namespace llmp::runtime {
namespace {

namespace fs = std::filesystem;

fs::path MakeTempStateDir(const char* tag) {
  const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
  const fs::path dir = fs::temp_directory_path() /
                       ("llmp-w37f-" + std::string(tag) + "-" + std::to_string(now));
  fs::create_directories(dir);
  return dir;
}

TEST(RuntimeTuningStoreTest, AtomicRoundTripAndPrivacySafeFilename) {
  const fs::path state = MakeTempStateDir("roundtrip");
  const RuntimeTuningKey key{
      .model_id = "../../secret/model-name-with-slashes",
      .device_fingerprint = "TestGPU sm_89 driver 580.00",
  };

  // D-014 filename safety: hashed filename inside <state>/tuning/, no raw model_id.
  const fs::path path = RuntimeTuningPath(state, key);
  EXPECT_EQ(path.parent_path(), state / "tuning");
  EXPECT_EQ(path.filename().string().size(), 24U + 5U);  // 24 hex + ".json"
  EXPECT_EQ(path.filename().string().find("secret"), std::string::npos);
  EXPECT_EQ(path.filename().string().find(".."), std::string::npos);

  RuntimeTuningTracker tracker;
  EXPECT_FALSE(tracker.ObservePrefill(512, 0.256));  // 1st sample: 0.5 ms/tok
  EXPECT_TRUE(tracker.ObservePrefill(512, 0.512));   // 2nd sample: 1.0 ms/tok -> EMA 0.625
  tracker.ObserveRestoreTransfer(std::uint64_t{128} << 20U, 0.02);
  tracker.ObserveSpillTransfer(std::uint64_t{64} << 20U, 0.01);
  tracker.ObserveWeightReadTransfer(std::uint64_t{256} << 20U, 0.05);

  EXPECT_FALSE(tracker.ObservePlainWave(1, 0.010).has_value());
  EXPECT_FALSE(tracker.ObservePlainWave(1, 0.010).has_value());
  EXPECT_FALSE(tracker.ObserveVerifyWave(1, 0.016).has_value());
  const auto ratio = tracker.ObserveVerifyWave(1, 0.016);
  ASSERT_TRUE(ratio.has_value());
  EXPECT_NEAR(*ratio, 1.6, 1e-3);

  EXPECT_FALSE(tracker.ObserveDepthCostRatio(0.45).has_value());
  const auto dcr = tracker.ObserveDepthCostRatio(0.45);
  ASSERT_TRUE(dcr.has_value());
  EXPECT_NEAR(*dcr, 0.45, 1e-3);

  ASSERT_TRUE(SaveRuntimeTuning(state, key, tracker.record()).has_value());
  ASSERT_TRUE(fs::exists(path));

  const auto loaded = LoadRuntimeTuning(state, key);
  ASSERT_TRUE(loaded.has_value());
  EXPECT_EQ(loaded->recompute_samples, 2U);
  EXPECT_NEAR(loaded->recompute_ms_per_token, 0.625, 1e-4);
  EXPECT_EQ(loaded->restore_samples, 1U);
  EXPECT_GT(loaded->restore_bytes_per_sec, 1.0e9);
  EXPECT_EQ(loaded->spill_samples, 1U);
  EXPECT_EQ(loaded->weight_read_samples, 1U);
  EXPECT_NEAR(loaded->plain_wave_ms[0], 10.0, 1e-3);
  EXPECT_NEAR(loaded->verify_wave_ms[0], 16.0, 1e-3);
  EXPECT_NEAR(loaded->wave_costs[0], 1.6, 1e-3);
  EXPECT_NEAR(loaded->depth_cost_ratio, 0.45, 1e-3);

  fs::remove_all(state);
}

TEST(RuntimeTuningStoreTest, CorruptionAndTruncationFallback) {
  const fs::path state = MakeTempStateDir("corrupt");
  const RuntimeTuningKey key{.model_id = "m1", .device_fingerprint = "dev1"};

  // Missing file -> nullopt.
  EXPECT_FALSE(LoadRuntimeTuning(state, key).has_value());

  const fs::path path = RuntimeTuningPath(state, key);
  fs::create_directories(path.parent_path());

  // Truncated JSON -> nullopt.
  {
    std::ofstream out(path);
    out << "{\"format\":\"llmp-runtime-tuning-v1\",\"recompute_ms_per_token\":0.5";
  }
  EXPECT_FALSE(LoadRuntimeTuning(state, key).has_value());

  // Wrong format version -> nullopt.
  {
    std::ofstream out(path);
    out << "{\"format\":\"llmp-runtime-tuning-v999\",\"recompute_ms_per_token\":0.5,"
           "\"recompute_samples\":3}\n";
  }
  EXPECT_FALSE(LoadRuntimeTuning(state, key).has_value());

  // Out-of-range value -> nullopt.
  {
    std::ofstream out(path);
    out << "{\"format\":\"llmp-runtime-tuning-v1\",\"recompute_ms_per_token\":-5.0,"
           "\"recompute_samples\":3}\n";
  }
  EXPECT_FALSE(LoadRuntimeTuning(state, key).has_value());

  fs::remove_all(state);
}

TEST(RuntimeTuningStoreTest, AdaptivePrefillChunkProbeAndOverridePrecedence) {
  RuntimeTuningTracker tracker;
  // Short prefills (< 2048 tokens) do not trigger prefill_chunk tuning.
  EXPECT_FALSE(tracker.ObservePrefillChunk(1024, 512, 0.1, 4096, true).has_value());
  EXPECT_EQ(tracker.record().prefill_chunk, 0U);

  // Two baseline long prefills at 1024 (~10,000 tok/s) -> proposes stepping up to 2048.
  EXPECT_FALSE(tracker.ObservePrefillChunk(1024, 2048, 0.2048, 4096, true).has_value());
  const auto probe1 = tracker.ObservePrefillChunk(1024, 2048, 0.2048, 4096, true);
  ASSERT_TRUE(probe1.has_value());
  EXPECT_EQ(*probe1, 2048U);

  // Probe at 2048 is 15% faster (~11,500 tok/s) -> promoted to winner!
  const auto eval1 = tracker.ObservePrefillChunk(2048, 4096, 4096.0 / 11500.0, 4096, true);
  ASSERT_TRUE(eval1.has_value());
  EXPECT_EQ(*eval1, 2048U);
  EXPECT_EQ(tracker.record().prefill_chunk, 2048U);

  // Next long prefill at 2048 proposes stepping up to 4096.
  const auto probe2 = tracker.ObservePrefillChunk(2048, 4096, 4096.0 / 11500.0, 4096, true);
  ASSERT_TRUE(probe2.has_value());
  EXPECT_EQ(*probe2, 4096U);

  // Probe at 4096 is slower (~11,000 tok/s) -> reverts to 2048 and records probed_max = 4096.
  const auto eval2 = tracker.ObservePrefillChunk(4096, 4096, 4096.0 / 11000.0, 4096, true);
  ASSERT_TRUE(eval2.has_value());
  EXPECT_EQ(*eval2, 2048U);
  EXPECT_EQ(tracker.record().prefill_chunk, 2048U);
  EXPECT_EQ(tracker.record().prefill_chunk_probed_max, 4096U);

  // Does not re-probe 4096 again.
  EXPECT_FALSE(tracker.ObservePrefillChunk(2048, 4096, 4096.0 / 11500.0, 4096, true).has_value());

  // ApplyRuntimeTuning: kDerived/kFallback gets persisted winner; kOverride ALWAYS wins!
  ModelSettings derived{};
  derived.context = {32768, SettingSource::kDerived, "ctx"};
  derived.prefill_chunk = {1024, SettingSource::kDerived, "recipe"};
  derived.recompute_ms_per_token = {1.4, SettingSource::kFallback, "fallback"};
  RuntimeTuningRecord rec = tracker.record();
  rec.recompute_ms_per_token = 0.25;
  rec.recompute_samples = 4;
  ApplyRuntimeTuning(derived, rec);
  EXPECT_EQ(derived.prefill_chunk.value, 2048U);
  EXPECT_EQ(derived.prefill_chunk.source, SettingSource::kCalibrated);
  EXPECT_NEAR(derived.recompute_ms_per_token.value, 0.25, 1e-6);

  ModelSettings overridden{};
  overridden.context = {32768, SettingSource::kDerived, "ctx"};
  overridden.prefill_chunk = {512, SettingSource::kOverride, "user"};
  overridden.recompute_ms_per_token = {2.5, SettingSource::kOverride, "user"};
  overridden.wave_costs = {{3.0}, SettingSource::kOverride, "user"};
  overridden.wave_costs_override_count = 0;
  rec.wave_costs[0] = 1.5;
  rec.plain_wave_samples[0] = 4;
  rec.verify_wave_samples[0] = 4;
  ApplyRuntimeTuning(overridden, rec);
  EXPECT_EQ(overridden.prefill_chunk.value, 512U);
  EXPECT_EQ(overridden.prefill_chunk.source, SettingSource::kOverride);
  EXPECT_NEAR(overridden.recompute_ms_per_token.value, 2.5, 1e-6);
  EXPECT_EQ(overridden.recompute_ms_per_token.source, SettingSource::kOverride);
  ASSERT_EQ(overridden.wave_costs.value.size(), 1U);
  EXPECT_NEAR(overridden.wave_costs.value[0], 3.0, 1e-6);

  // If a seeded prefill_chunk exceeds a smaller max_allowed_chunk, ObservePrefillChunk
  // clamps it and never returns a chunk > max_allowed_chunk.
  RuntimeTuningTracker clamped;
  clamped.Seed(rec);  // seeded prefill_chunk == 2048
  const auto clamped_out = clamped.ObservePrefillChunk(512, 2048, 0.2, 1024, false);
  EXPECT_FALSE(clamped_out.has_value());
  EXPECT_LE(clamped.record().prefill_chunk, 1024U);
}

TEST(RuntimeTuningStoreTest, VerifyWidthSelectorCostsRoundTrip) {
  const fs::path state = MakeTempStateDir("verify-width-costs");
  const RuntimeTuningKey key{.model_id = "model-vw", .device_fingerprint = "TestGPU"};

  execution::VerifyWidthSelector sel(7U);
  sel.ObserveCost(1U, 0U, 0U, 10.5);
  sel.ObserveCost(1U, 0U, 1U, 16.0);
  sel.ObserveCost(1U, 0U, 3U, 19.0);
  sel.ObserveCost(1U, 0U, 7U, 25.0);

  RuntimeTuningTracker tracker;
  tracker.SetVerifyWidthCosts(sel.ExportCosts());
  EXPECT_TRUE(tracker.dirty());
  ASSERT_FALSE(tracker.record().empty());
  ASSERT_TRUE(SaveRuntimeTuning(state, key, tracker.record()).has_value());

  const auto loaded = LoadRuntimeTuning(state, key);
  ASSERT_TRUE(loaded.has_value());
  ASSERT_EQ(loaded->verify_width_costs.size(), 1U);
  const auto& cell = loaded->verify_width_costs[0];
  EXPECT_EQ(cell.wave_width, 1U);
  EXPECT_EQ(cell.context_band, 0U);
  EXPECT_TRUE(cell.calibrated);
  EXPECT_TRUE(cell.plain_calibrated);
  EXPECT_NEAR(cell.plain_ms, 10.5, 1e-4);
  EXPECT_NEAR(cell.c0, 14.5, 1e-4);
  EXPECT_NEAR(cell.c1, 1.5, 1e-4);

  // Round-trip into a fresh VerifyWidthSelector.
  execution::VerifyWidthSelector restored(7U);
  restored.SeedCosts(loaded->verify_width_costs);
  const auto fit = restored.CostModel(1U, 0U);
  EXPECT_TRUE(fit.calibrated);
  EXPECT_TRUE(fit.plain_calibrated);
  EXPECT_NEAR(fit.plain_ms, 10.5, 1e-4);
  EXPECT_NEAR(fit.c0, 14.5, 1e-4);
  EXPECT_NEAR(fit.c1, 1.5, 1e-4);

  // Corrupt / out-of-range verify_width_costs payloads are rejected cleanly.
  fs::path tuning_file;
  for (const auto& entry : fs::directory_iterator(state / "tuning")) {
    if (entry.path().extension() == ".json") {
      tuning_file = entry.path();
      break;
    }
  }
  ASSERT_FALSE(tuning_file.empty());
  const std::array<std::string_view, 5> bad_payloads{{
      R"({"format":"llmp-runtime-tuning-v1","verify_width_costs":[{"w":0,"b":0,"plain_ms":10.0,"c0":12.0,"c1":1.0,"cal":true,"plain_cal":true}]})",
      R"({"format":"llmp-runtime-tuning-v1","verify_width_costs":[{"w":1,"b":99,"plain_ms":10.0,"c0":12.0,"c1":1.0,"cal":true,"plain_cal":true}]})",
      R"({"format":"llmp-runtime-tuning-v1","verify_width_costs":[{"w":1,"b":0,"plain_ms":-1.0,"c0":12.0,"c1":1.0,"cal":true,"plain_cal":true}]})",
      R"({"format":"llmp-runtime-tuning-v1","verify_width_costs":[{"w":1,"b":0,"plain_ms":10.0,"c0":0.0,"c1":1.0,"cal":true,"plain_cal":true}]})",
      R"({"format":"llmp-runtime-tuning-v1","verify_width_costs":[{"w":1,"b":0,"plain_ms":10.0,"c0":12.0,"c1":-0.5,"cal":true,"plain_cal":true}]})",
  }};
  for (const std::string_view payload : bad_payloads) {
    std::ofstream out(tuning_file, std::ios::trunc);
    out << payload;
    out.close();
    EXPECT_FALSE(LoadRuntimeTuning(state, key).has_value()) << payload;
  }

  fs::remove_all(state);
}

TEST(RuntimeTuningStoreTest, VerifyBucketCostsRoundTrip) {
  const fs::path state = MakeTempStateDir("verify-bucket-costs");
  const RuntimeTuningKey key{.model_id = "model-vb", .device_fingerprint = "TestGPU"};

  execution::VerifyBucketCosts costs;
  costs.Observe(1U, 0U, 0U, 30.0);
  costs.Observe(1U, 0U, 3U, 126.0);
  costs.Observe(1U, 0U, 7U, 252.0);
  costs.Observe(1U, 0U, 15U, 483.0);

  RuntimeTuningTracker tracker;
  tracker.SetVerifyBucketCosts(costs.ExportCosts());
  EXPECT_TRUE(tracker.dirty());
  ASSERT_FALSE(tracker.record().empty());
  ASSERT_TRUE(SaveRuntimeTuning(state, key, tracker.record()).has_value());

  const auto loaded = LoadRuntimeTuning(state, key);
  ASSERT_TRUE(loaded.has_value());
  ASSERT_EQ(loaded->verify_bucket_costs.size(), 1U);
  const auto& cell = loaded->verify_bucket_costs[0];
  EXPECT_EQ(cell.wave_width, 1U);
  EXPECT_EQ(cell.context_band, 0U);
  EXPECT_NEAR(cell.bucket_ms[0], 30.0, 1e-4);
  EXPECT_NEAR(cell.bucket_ms[2], 126.0, 1e-4);
  EXPECT_NEAR(cell.bucket_ms[3], 252.0, 1e-4);
  EXPECT_NEAR(cell.bucket_ms[4], 483.0, 1e-4);

  execution::VerifyBucketCosts restored;
  restored.SeedCosts(loaded->verify_bucket_costs);
  EXPECT_TRUE(restored.IsObserved(1U, 0U, 2U));
  EXPECT_FALSE(restored.IsObserved(1U, 0U, 1U));
  EXPECT_NEAR(restored.EstimateMs(1U, 0U, 2U), 126.0, 1e-4);
  EXPECT_NEAR(restored.EstimateMs(1U, 0U, 3U), 252.0, 1e-4);
  EXPECT_NEAR(restored.EstimateMs(1U, 0U, 4U), 483.0, 1e-4);

  // Corrupt / out-of-range verify_bucket_costs payloads are rejected cleanly.
  fs::path tuning_file;
  for (const auto& entry : fs::directory_iterator(state / "tuning")) {
    if (entry.path().extension() == ".json") {
      tuning_file = entry.path();
      break;
    }
  }
  ASSERT_FALSE(tuning_file.empty());
  const std::array<std::string_view, 4> bad_payloads{{
      R"({"format":"llmp-runtime-tuning-v1","verify_bucket_costs":[{"w":0,"b":0,"mask":1,"ms":[10.0,0,0,0,0]}]})",
      R"({"format":"llmp-runtime-tuning-v1","verify_bucket_costs":[{"w":1,"b":9,"mask":1,"ms":[10.0,0,0,0,0]}]})",
      R"({"format":"llmp-runtime-tuning-v1","verify_bucket_costs":[{"w":1,"b":0,"mask":1,"ms":[0.0,0,0,0,0]}]})",
      R"({"format":"llmp-runtime-tuning-v1","verify_bucket_costs":[{"w":1,"b":0,"mask":1,"ms":[10.0,0,0]}]})",
  }};
  for (const std::string_view payload : bad_payloads) {
    std::ofstream out(tuning_file, std::ios::trunc);
    out << payload;
    out.close();
    EXPECT_FALSE(LoadRuntimeTuning(state, key).has_value()) << payload;
  }

  fs::remove_all(state);
}

TEST(RuntimeTuningStoreTest, FirstLongPromptImmediateStepUpRequiresThresholdAndDoubledHeadroom) {
  // First prompt >= 5,120 tokens with >= 2x max_allowed_chunk and free_vram_ok steps up on
  // sample 1.
  RuntimeTuningTracker immediate;
  const auto first_long = immediate.ObservePrefillChunk(4096, 8225, 0.50, 8192, true);
  ASSERT_TRUE(first_long.has_value());
  EXPECT_EQ(*first_long, 8192U);
  EXPECT_EQ(immediate.record().prefill_chunk, 4096U);
  EXPECT_EQ(immediate.record().prefill_chunk_samples, 1U);

  // A 4,096-token prompt fits in one active chunk and does not step up on sample 1.
  RuntimeTuningTracker single_chunk;
  EXPECT_FALSE(single_chunk.ObservePrefillChunk(4096, 4096, 0.25, 8192, true).has_value());
  EXPECT_TRUE(single_chunk.ObservePrefillChunk(4096, 4096, 0.25, 8192, true).has_value());

  // When max_allowed < 2 * active_chunk, wait for baseline confirmation (2 samples).
  RuntimeTuningTracker partial_headroom;
  EXPECT_FALSE(partial_headroom.ObservePrefillChunk(4096, 8225, 0.50, 6144, true).has_value());
  const auto second = partial_headroom.ObservePrefillChunk(4096, 8225, 0.50, 6144, true);
  ASSERT_TRUE(second.has_value());
  EXPECT_EQ(*second, 6144U);
}

}  // namespace
}  // namespace llmp::runtime
