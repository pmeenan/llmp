// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// A model's calibration on this machine (D-103, runtime/calibration.h): the
// record's format, its key (stale records not used, foreign and corrupt
// ones refused), its atomic write and its read, and the measurements
// a model's first uses take.

#include "runtime/calibration.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <span>
#include <string>
#include <system_error>
#include <vector>

#include "runtime/prefill.h"
#include "spec/mapping.h"

namespace {

namespace fs = std::filesystem;
using ::llmp::runtime::Calibration;
using ::llmp::runtime::CalibrationKey;
using ::llmp::runtime::CalibrationSamples;
using ::llmp::runtime::FormatCalibration;
using ::llmp::runtime::ParseCalibration;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::StartsWith;

CalibrationKey Key() {
  return {.artifact = std::string(64, 'a'),
          .drafter = std::string(64, 'b'),
          .device = "NVIDIA GB10 sm_121, driver 580.95.05, CUDA 13.0",
          .build = "0.3.0-dev.1+g1234567",
          .settings =
              "speculation=true draft_rows=3 prefill_chunk=4096 max_slots=4 "
              "prefill_outa_hca=true/true wave_form=auto prefill_chunk_override=false "
              "max_slots_override=false context=0"};
}

Calibration Measured() {
  Calibration c;
  c.prefill_floor_tok_s = 333;
  c.decode_floor_tok_s = 7;
  c.recompute_ms_per_token = 1.25;
  c.wave_costs[0] = 2.18;
  c.wave_costs[2] = 2.99;
  c.depth_cost_ratio = 1.1;
  return c;
}

TEST(Calibration, BoundSpecInvalidatesOnlySharedRecords) {
  llmp::runtime::ModelSettings legacy;
  auto legacy_key = Key();
  legacy_key.settings = llmp::runtime::MeasuredWith(legacy);
  const auto old_record = FormatCalibration(Measured(), legacy_key);
  auto shared = legacy;
  shared.bound_spec = llmp::base::Sha256Digest{};
  (*shared.bound_spec)[0] = 17;
  auto key = legacy_key;
  key.settings = llmp::runtime::MeasuredWith(shared);
  EXPECT_THAT(key.settings, HasSubstr(" bound_spec=11"));
  EXPECT_FALSE(ParseCalibration(old_record, key).calibration);
  const auto record = FormatCalibration(Measured(), key);
  EXPECT_TRUE(ParseCalibration(record, key).calibration);
  EXPECT_FALSE(ParseCalibration(record, legacy_key).calibration);
  (*shared.bound_spec)[31] = 1;
  key.settings = llmp::runtime::MeasuredWith(shared);
  EXPECT_FALSE(ParseCalibration(record, key).calibration);
  // Each configuration of one artifact has a record of its own.
  EXPECT_NE(llmp::runtime::CalibrationPath("state", key),
            llmp::runtime::CalibrationPath("state", legacy_key));
  EXPECT_EQ(FormatCalibration(Measured(), legacy_key), old_record);
  EXPECT_TRUE(ParseCalibration(old_record, legacy_key).calibration);
}

TEST(Calibration, RoundTripsItsRecord) {
  const std::string text = FormatCalibration(Measured(), Key());
  EXPECT_THAT(text, StartsWith(R"({"format":"llmp-model-calibration-v1","artifact":")"));
  EXPECT_THAT(text, HasSubstr(R"("wave_costs":[2.18,null,2.99])"));
  const auto read = ParseCalibration(text, Key());
  ASSERT_TRUE(read.calibration.has_value()) << read.note;
  EXPECT_FALSE(read.refused);
  const Calibration c = read.calibration.value_or(Calibration{});
  EXPECT_EQ(c.prefill_floor_tok_s, 333U);
  EXPECT_EQ(c.decode_floor_tok_s, 7U);
  EXPECT_EQ(c.recompute_ms_per_token, 1.25);
  EXPECT_EQ(c.wave_costs[0], 2.18);
  EXPECT_FALSE(c.wave_costs[1].has_value());
  EXPECT_EQ(c.wave_costs[2], 2.99);
  EXPECT_EQ(c.depth_cost_ratio, 1.1);
  EXPECT_FALSE(c.prefill_chunk.has_value());
  EXPECT_THAT(c.basis, HasSubstr("measured on this machine"));

  CalibrationKey lone = Key();
  lone.drafter.clear();
  EXPECT_THAT(FormatCalibration(Calibration{}, lone), HasSubstr(R"("drafter":null)"));
  EXPECT_TRUE(ParseCalibration(FormatCalibration(Calibration{}, lone), lone).calibration);
}

// The settings a measurement depends on are part of the key: another
// configuration of them is another key.
TEST(Calibration, KeysTheSettingsMeasuredWith) {
  llmp::runtime::ModelSettings s;
  s.speculation.value = true;
  s.draft_rows.value = 3;
  s.prefill_chunk.value = 4096;
  s.max_slots.value = 4;
  EXPECT_EQ(llmp::runtime::MeasuredWith(s), Key().settings);
  s.speculation.value = false;  // --plain
  EXPECT_THAT(llmp::runtime::MeasuredWith(s), StartsWith("speculation=false"));
  s.speculation.value = true;
  s.wave_form.value = llmp::config::WaveForm::kPlain;
  EXPECT_THAT(llmp::runtime::MeasuredWith(s), HasSubstr("wave_form=plain"));
  EXPECT_THAT(llmp::runtime::BuildIdentity(), Not(IsEmpty()));
}

TEST(Calibration, ChangingQwenWaveLanesInvalidatesItsMeasurements) {
  llmp::runtime::ModelSettings s;
  s.architecture = "qwen4exp";
  s.drafter_mtp = true;  // Admitted execution semantics, not an architecture inference.
  s.wave_lanes.value = true;
  CalibrationKey on = Key();
  on.settings = llmp::runtime::MeasuredWith(s);
  s.wave_lanes.value = false;
  CalibrationKey off = on;
  off.settings = llmp::runtime::MeasuredWith(s);
  EXPECT_NE(on.settings, off.settings);
  const auto read = ParseCalibration(FormatCalibration(Measured(), on), off);
  EXPECT_FALSE(read.calibration.has_value());
  EXPECT_FALSE(read.refused);
  EXPECT_THAT(read.note, StartsWith("stale"));
}

TEST(Calibration, ChangingQwenDraftOrWavePolicyInvalidatesItsMeasurements) {
  llmp::runtime::ModelSettings measured;
  measured.architecture = "qwen4exp";
  measured.drafter_mtp = true;
  measured.draft_vocab.value = 47172;
  measured.shared_wave_depth.value = 2;
  measured.draft_wave_max.value = 2;
  measured.wave_read_align.value = 2048;
  measured.depth_cost_ratio.value = 1.16;
  CalibrationKey original = Key();
  original.settings = llmp::runtime::MeasuredWith(measured);
  const std::string text = FormatCalibration(Measured(), original);
  ASSERT_TRUE(ParseCalibration(text, original).calibration.has_value());
  for (int which = 0; which < 5; ++which) {
    SCOPED_TRACE(which);
    auto changed = measured;
    switch (which) {
      case 0:
        changed.draft_vocab.value = 16384;
        break;
      case 1:
        changed.shared_wave_depth.value = 1;
        break;
      case 2:
        changed.draft_wave_max.value = 4;
        break;
      case 3:
        changed.wave_read_align.value = 4096;
        break;
      default:
        changed.depth_cost_ratio.value = 1.2;
        break;
    }
    CalibrationKey current = original;
    current.settings = llmp::runtime::MeasuredWith(changed);
    const auto read = ParseCalibration(text, current);
    EXPECT_FALSE(read.calibration.has_value());
    EXPECT_FALSE(read.refused);
    EXPECT_THAT(read.note, StartsWith("stale"));
  }
}

TEST(Calibration, QwenKeysEffectiveHeadRowsWithoutItsCalibratedRatio) {
  llmp::config::ModelEntry entry;
  entry.name = "qwen";
  entry.artifact = Key().artifact;
  entry.drafter = Key().drafter;
  llmp::runtime::ArtifactFacts facts;
  facts.architecture = "qwen4exp";
  // The runner ceiling its spec states (DeepSeek V4 Flash 1M, Qwen3.8 256K).
  facts.context_ceiling = facts.architecture == "deepseek4" ? 1048576U : 262144U;
  facts.drafter_architecture = "qwen4exp-mtp";
  facts.drafter_mtp = true;
  facts.drafter_selected_rows = 47172;
  const auto initial = llmp::runtime::ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(initial.has_value());
  CalibrationKey key = Key();
  key.settings = llmp::runtime::MeasuredWith(*initial);
  const std::string text = FormatCalibration(Measured(), key);
  for (const std::int64_t requested : {0, 65536}) {
    entry.overrides["draft_vocab"] = requested;
    const auto uncalibrated = llmp::runtime::ResolveSettings(entry, facts, nullptr, false);
    ASSERT_TRUE(uncalibrated.has_value());
    EXPECT_EQ(uncalibrated->draft_vocab.value, 47172U);
    CalibrationKey current = key;
    current.settings = llmp::runtime::MeasuredWith(*uncalibrated);
    const auto read = ParseCalibration(text, current);
    ASSERT_TRUE(read.calibration.has_value()) << read.note;
    const Calibration recorded = read.calibration.value_or(Calibration{});
    const auto resolved = llmp::runtime::ResolveSettings(entry, facts, &recorded, false);
    ASSERT_TRUE(resolved.has_value());
    EXPECT_EQ(resolved->depth_cost_ratio.value, 1.1);
    EXPECT_EQ(resolved->depth_cost_ratio.source, llmp::runtime::SettingSource::kCalibrated);
    // Registration's next lookup resolves without calibration again.
    const auto next = llmp::runtime::ResolveSettings(entry, facts, nullptr, false);
    ASSERT_TRUE(next.has_value());
    EXPECT_EQ(llmp::runtime::MeasuredWith(*next), key.settings);
  }
  entry.overrides["draft_vocab"] = std::int64_t{16384};
  const auto smaller = llmp::runtime::ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(smaller.has_value());
  CalibrationKey changed = key;
  changed.settings = llmp::runtime::MeasuredWith(*smaller);
  EXPECT_FALSE(ParseCalibration(text, changed).calibration.has_value());
  // An earlier v1 Qwen record omitting these policy dependencies is stale,
  // rather than corrupt, even when every other key component still agrees.
  CalibrationKey old = key;
  const auto policy = old.settings.find(" draft_vocab=");
  ASSERT_NE(policy, std::string::npos);
  old.settings.erase(policy);
  const auto legacy = ParseCalibration(FormatCalibration(Measured(), old), key);
  EXPECT_FALSE(legacy.calibration.has_value());
  EXPECT_FALSE(legacy.refused);
  EXPECT_THAT(legacy.note, StartsWith("stale"));
}

TEST(Calibration, ExplicitFallbackOverridesInvalidateCalibratedExecutionPolicy) {
  llmp::config::ModelEntry entry;
  entry.name = "qwen";
  entry.artifact = Key().artifact;
  entry.drafter = Key().drafter;
  llmp::runtime::ArtifactFacts facts;
  facts.architecture = "qwen4exp";
  // The runner ceiling its spec states (DeepSeek V4 Flash 1M, Qwen3.8 256K).
  facts.context_ceiling = facts.architecture == "deepseek4" ? 1048576U : 262144U;
  facts.drafter_architecture = "qwen4exp-mtp";
  facts.drafter_mtp = true;
  const auto fallback = llmp::runtime::ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(fallback.has_value());
  Calibration calibrated = Measured();
  calibrated.prefill_chunk = 8192;
  calibrated.max_slots = 8;
  const auto active = llmp::runtime::ResolveSettings(entry, facts, &calibrated, false);
  ASSERT_TRUE(active.has_value());
  EXPECT_EQ(active->prefill_chunk.value, 8192U);
  EXPECT_EQ(active->max_slots.value, 8U);
  EXPECT_EQ(active->depth_cost_ratio.value, 1.1);
  CalibrationKey original = Key();
  original.settings = llmp::runtime::MeasuredWith(*fallback);
  const std::string text = FormatCalibration(calibrated, original);
  for (const std::string name : {"prefill_chunk", "max_slots", "depth_cost_ratio"}) {
    SCOPED_TRACE(name);
    auto owner = entry;
    if (name == "prefill_chunk") {
      owner.overrides[name] = static_cast<std::int64_t>(fallback->prefill_chunk.value);
    } else if (name == "max_slots") {
      owner.overrides[name] = static_cast<std::int64_t>(fallback->max_slots.value);
    } else {
      owner.overrides[name] = fallback->depth_cost_ratio.value;
    }
    const auto uncalibrated = llmp::runtime::ResolveSettings(owner, facts, nullptr, false);
    ASSERT_TRUE(uncalibrated.has_value());
    CalibrationKey overridden = original;
    overridden.settings = llmp::runtime::MeasuredWith(*uncalibrated);
    const auto changed = ParseCalibration(text, overridden);
    EXPECT_FALSE(changed.calibration.has_value());
    EXPECT_FALSE(changed.refused);
    EXPECT_THAT(changed.note, StartsWith("stale"));
    // Removing an override can also enable a different calibrated policy.
    const auto removed = ParseCalibration(FormatCalibration(calibrated, overridden), original);
    EXPECT_FALSE(removed.calibration.has_value());
    EXPECT_FALSE(removed.refused);
    EXPECT_THAT(removed.note, StartsWith("stale"));
  }
}

TEST(Calibration, EffectiveContextInvalidatesContextCappedPrefillMeasurements) {
  for (const std::string architecture : {"deepseek4", "qwen4exp"}) {
    SCOPED_TRACE(architecture);
    llmp::config::ModelEntry entry;
    entry.name = "model";
    entry.artifact = Key().artifact;
    entry.overrides["context"] = std::int64_t{1024};
    entry.overrides["prefill_chunk"] = std::int64_t{4096};
    llmp::runtime::ArtifactFacts facts;
    facts.architecture = architecture;
    // The runner ceiling its spec states (DeepSeek V4 Flash 1M, Qwen3.8 256K).
    facts.context_ceiling = facts.architecture == "deepseek4" ? 1048576U : 262144U;
    const auto before = llmp::runtime::ResolveSettings(entry, facts, nullptr, false);
    ASSERT_TRUE(before.has_value());
    entry.overrides["context"] = std::int64_t{2048};
    const auto after = llmp::runtime::ResolveSettings(entry, facts, nullptr, false);
    ASSERT_TRUE(after.has_value());
    EXPECT_EQ(before->prefill_chunk.value, after->prefill_chunk.value);
    EXPECT_EQ(llmp::runtime::PrefillChunkRows(before->context.value, std::nullopt,
                                              before->prefill_chunk.value, 4096),
              1016U);
    EXPECT_EQ(llmp::runtime::PrefillChunkRows(after->context.value, std::nullopt,
                                              after->prefill_chunk.value, 4096),
              2040U);
    CalibrationKey original = Key();
    original.settings = llmp::runtime::MeasuredWith(*before);
    CalibrationKey current = original;
    current.settings = llmp::runtime::MeasuredWith(*after);
    const auto read = ParseCalibration(FormatCalibration(Measured(), original), current);
    EXPECT_FALSE(read.calibration.has_value());
    EXPECT_FALSE(read.refused);
    EXPECT_THAT(read.note, StartsWith("stale"));
  }
}

TEST(Calibration, DeepSeekKeysUncalibratedWaveCostsWithoutInvalidatingItsOwnRecord) {
  llmp::config::ModelEntry entry;
  entry.name = "ds";
  entry.artifact = Key().artifact;
  entry.drafter = Key().drafter;
  llmp::runtime::ArtifactFacts facts;
  facts.architecture = "deepseek4";
  // The runner ceiling its spec states (DeepSeek V4 Flash 1M, Qwen3.8 256K).
  facts.context_ceiling = facts.architecture == "deepseek4" ? 1048576U : 262144U;
  facts.drafter_architecture = "dflash";
  const auto initial = llmp::runtime::ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(initial.has_value());
  CalibrationKey key = Key();
  key.settings = llmp::runtime::MeasuredWith(*initial);
  const auto read = ParseCalibration(FormatCalibration(Measured(), key), key);
  ASSERT_TRUE(read.calibration.has_value()) << read.note;
  const Calibration recorded = read.calibration.value_or(Calibration{});
  const auto active = llmp::runtime::ResolveSettings(entry, facts, &recorded, false);
  ASSERT_TRUE(active.has_value());
  EXPECT_EQ(active->wave_costs.source, llmp::runtime::SettingSource::kCalibrated);
  EXPECT_EQ(active->wave_costs.value[0], 2.18);
  EXPECT_EQ(active->wave_costs.value[2], 2.99);
  // Both registration and the settings command resolve without calibration
  // for their next lookup, so recording these costs preserves eligibility.
  const auto next = llmp::runtime::ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(next.has_value());
  EXPECT_EQ(llmp::runtime::MeasuredWith(*next), key.settings);
  EXPECT_TRUE(ParseCalibration(FormatCalibration(recorded, key), key).calibration.has_value());
  entry.overrides["wave_costs"] = std::vector<double>{3.0};
  const auto changed = llmp::runtime::ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(changed.has_value());
  CalibrationKey current = key;
  current.settings = llmp::runtime::MeasuredWith(*changed);
  const auto stale = ParseCalibration(FormatCalibration(recorded, key), current);
  EXPECT_FALSE(stale.calibration.has_value());
  EXPECT_FALSE(stale.refused);
  EXPECT_THAT(stale.note, StartsWith("stale"));
  // Hold override presence and prefix length fixed: changing only the cost
  // must also invalidate the record, independently of the override flags.
  entry.overrides["wave_costs"] = std::vector<double>{4.0};
  const auto recosted = llmp::runtime::ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(recosted.has_value());
  EXPECT_EQ(recosted->wave_costs.source, changed->wave_costs.source);
  EXPECT_EQ(recosted->wave_costs_override_count, changed->wave_costs_override_count);
  CalibrationKey cost_key = current;
  cost_key.settings = llmp::runtime::MeasuredWith(*recosted);
  const auto changed_cost = ParseCalibration(FormatCalibration(recorded, current), cost_key);
  EXPECT_FALSE(changed_cost.calibration.has_value());
  EXPECT_FALSE(changed_cost.refused);
  EXPECT_THAT(changed_cost.note, StartsWith("stale"));
  // Earlier dependency strings remain valid v1 syntax but are not in force.
  CalibrationKey old = key;
  const auto context = old.settings.find(" context=");
  ASSERT_NE(context, std::string::npos);
  old.settings.erase(context);
  const auto legacy = ParseCalibration(FormatCalibration(recorded, old), key);
  EXPECT_FALSE(legacy.calibration.has_value());
  EXPECT_FALSE(legacy.refused);
  EXPECT_THAT(legacy.note, StartsWith("stale"));
}

// A greedy probe charge round-trips through the record, resolves into the
// settings a calibrated service starts with (and an override's widths
// replace it), and is recorded once a service measured its own: absent or
// more than 1% away is written, closer is not.
TEST(Calibration, ProbeChargesRoundTripAndAreRecordedWhenTheyMove) {
  Calibration measured = Measured();
  measured.probe_charges[3] = 4.25;
  const std::string text = FormatCalibration(measured, Key());
  EXPECT_THAT(text, HasSubstr(R"("probe_charges":[null,null,null,4.25])"));
  const auto read = ParseCalibration(text, Key());
  ASSERT_TRUE(read.calibration.has_value()) << read.note;
  EXPECT_EQ(read.calibration->probe_charges[3], 4.25);
  EXPECT_FALSE(read.calibration->probe_charges[0].has_value());

  llmp::config::ModelEntry entry;
  entry.name = "ds";
  entry.artifact = Key().artifact;
  entry.drafter = Key().drafter;
  llmp::runtime::ArtifactFacts facts;
  facts.architecture = "deepseek4";
  facts.context_ceiling = 1048576U;
  facts.drafter_architecture = "dflash";
  const auto bare = llmp::runtime::ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(bare.has_value());
  EXPECT_EQ(bare->probe_charges.source, llmp::runtime::SettingSource::kFallback);
  EXPECT_EQ(bare->probe_charges.value, std::vector<double>(8, 0.0));
  const auto active = llmp::runtime::ResolveSettings(entry, facts, &*read.calibration, false);
  ASSERT_TRUE(active.has_value());
  EXPECT_EQ(active->probe_charges.source, llmp::runtime::SettingSource::kCalibrated);
  EXPECT_EQ(active->probe_charges.value[3], 4.25);
  entry.overrides["probe_charges"] = std::vector<double>{0, 1.5};
  const auto owned = llmp::runtime::ResolveSettings(entry, facts, &*read.calibration, false);
  ASSERT_TRUE(owned.has_value());
  EXPECT_EQ(owned->probe_charges.source, llmp::runtime::SettingSource::kOverride);
  EXPECT_EQ(owned->probe_charges.value[1], 1.5);
  EXPECT_EQ(owned->probe_charges.value[3], 4.25);

  CalibrationSamples samples;
  EXPECT_FALSE(samples.Take(measured).has_value());
  samples.ProbeCharge(4, 4.27);  // within 1% of the record: not rewritten
  EXPECT_FALSE(samples.Take(measured).has_value());
  samples.ProbeCharge(4, 3.0);
  const auto moved = samples.Take(measured);
  ASSERT_TRUE(moved.has_value());
  EXPECT_EQ(moved->probe_charges[3], 3.0);
  samples.ProbeCharge(2, 2.5);  // a width the record has none for
  const auto added = samples.Take(*moved);
  ASSERT_TRUE(added.has_value());
  EXPECT_EQ(added->probe_charges[1], 2.5);
  EXPECT_EQ(added->probe_charges[3], 3.0);
}

// Held (another model's units ran beside the step, M6 P4c), a probe's charge
// and the timed samples are dropped: nothing is recorded from them.
TEST(Calibration, HeldSamplesRecordNoProbeChargeOrTimedSample) {
  const Calibration measured = Measured();
  CalibrationSamples samples;
  samples.Hold(true);
  samples.ProbeCharge(4, 3.0);
  samples.PlainWave(2, 0.5);
  for (int i = 0; i < 16; ++i) {
    samples.DecodeStep(100, 1.0, 0.5);
    samples.PrefillChunk(0, 4096, 9.0);
    samples.Prefill(4096, 9.0);
  }
  EXPECT_FALSE(samples.Take(measured).has_value());
  samples.Hold(false);
  samples.ProbeCharge(4, 3.0);
  const auto moved = samples.Take(measured);
  ASSERT_TRUE(moved.has_value());
  EXPECT_EQ(moved->probe_charges[3], 3.0);
}

// A service's starting average and plain wave time round-trip through the
// record, resolve into the settings the next service starts with, and are
// recorded when they move more than 5% (they follow the workload and the
// context: a finer drift would rewrite the record at every idle).
TEST(Calibration, StartingAveragesAndPlainWavesRoundTripAndAreRecordedWhenTheyMove) {
  Calibration measured = Measured();
  measured.wave_kept[3] = 3.1;
  measured.plain_wave_ms[3] = 77.5;
  const std::string text = FormatCalibration(measured, Key());
  EXPECT_THAT(text, HasSubstr(R"("wave_kept":[null,null,null,3.1])"));
  EXPECT_THAT(text, HasSubstr(R"("plain_wave_ms":[null,null,null,77.5])"));
  const auto read = ParseCalibration(text, Key());
  ASSERT_TRUE(read.calibration.has_value()) << read.note;
  EXPECT_EQ(read.calibration->wave_kept[3], 3.1);
  EXPECT_EQ(read.calibration->plain_wave_ms[3], 77.5);

  llmp::config::ModelEntry entry;
  entry.name = "ds";
  entry.artifact = Key().artifact;
  entry.drafter = Key().drafter;
  llmp::runtime::ArtifactFacts facts;
  facts.architecture = "deepseek4";
  facts.context_ceiling = 1048576U;
  facts.drafter_architecture = "dflash";
  const auto active = llmp::runtime::ResolveSettings(entry, facts, &*read.calibration, false);
  ASSERT_TRUE(active.has_value());
  EXPECT_EQ(active->wave_kept.source, llmp::runtime::SettingSource::kCalibrated);
  EXPECT_EQ(active->wave_kept.value[3], 3.1);
  EXPECT_EQ(active->plain_wave_ms.value[3], 77.5);
  entry.overrides["wave_kept"] = std::vector<double>{0, 2.0};
  const auto owned = llmp::runtime::ResolveSettings(entry, facts, &*read.calibration, false);
  ASSERT_TRUE(owned.has_value());
  EXPECT_EQ(owned->wave_kept.source, llmp::runtime::SettingSource::kOverride);
  EXPECT_EQ(owned->wave_kept.value[1], 2.0);
  EXPECT_EQ(owned->wave_kept.value[3], 3.1);

  CalibrationSamples samples;
  samples.WaveKept(4, 3.2);      // within 5%: not rewritten
  samples.PlainWave(4, 0.0790);  // 79 ms, within 5%
  EXPECT_FALSE(samples.Take(measured).has_value());
  samples.WaveKept(4, 2.8);
  samples.PlainWave(4, 0.0850);
  const auto moved = samples.Take(measured);
  ASSERT_TRUE(moved.has_value());
  EXPECT_EQ(moved->wave_kept[3], 2.8);
  EXPECT_NEAR(*moved->plain_wave_ms[3], 85.0, 1e-9);
  samples.WaveKept(2, 1.5);  // a width the record has none for
  const auto added = samples.Take(*moved);
  ASSERT_TRUE(added.has_value());
  EXPECT_EQ(added->wave_kept[1], 1.5);
  samples.WaveKept(4, -1.0);  // ignored
  samples.PlainWave(4, std::nan(""));
  EXPECT_FALSE(samples.Take(*added).has_value());
}

TEST(Calibration, ExplicitFallbackWaveCostsInvalidateInBothDirections) {
  llmp::config::ModelEntry entry;
  entry.name = "ds";
  entry.artifact = Key().artifact;
  entry.drafter = Key().drafter;
  llmp::runtime::ArtifactFacts facts;
  facts.architecture = "deepseek4";
  // The runner ceiling its spec states (DeepSeek V4 Flash 1M, Qwen3.8 256K).
  facts.context_ceiling = facts.architecture == "deepseek4" ? 1048576U : 262144U;
  facts.drafter_architecture = "dflash";
  const auto fallback = llmp::runtime::ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(fallback.has_value());
  CalibrationKey original = Key();
  original.settings = llmp::runtime::MeasuredWith(*fallback);
  entry.overrides["wave_costs"] = std::vector<double>{fallback->wave_costs.value[0]};
  const auto owner = llmp::runtime::ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(owner.has_value());
  EXPECT_EQ(owner->wave_costs.value, fallback->wave_costs.value);
  CalibrationKey overridden = original;
  overridden.settings = llmp::runtime::MeasuredWith(*owner);
  EXPECT_NE(overridden.settings, original.settings);
  for (const bool removed : {false, true}) {
    SCOPED_TRACE(removed);
    const auto read =
        ParseCalibration(FormatCalibration(Measured(), removed ? overridden : original),
                         removed ? original : overridden);
    EXPECT_FALSE(read.calibration.has_value());
    EXPECT_FALSE(read.refused);
    EXPECT_THAT(read.note, StartsWith("stale"));
  }
}

TEST(Calibration, EqualWaveCostVectorsWithDifferentOverridePrefixesHaveDifferentKeys) {
  llmp::config::ModelEntry entry;
  entry.name = "ds";
  entry.artifact = Key().artifact;
  entry.drafter = Key().drafter;
  llmp::runtime::ArtifactFacts facts;
  facts.architecture = "deepseek4";
  // The runner ceiling its spec states (DeepSeek V4 Flash 1M, Qwen3.8 256K).
  facts.context_ceiling = facts.architecture == "deepseek4" ? 1048576U : 262144U;
  facts.drafter_architecture = "dflash";
  // Equal to the fallback (unmeasured: 0) at widths 1 and 2.
  constexpr std::array<double, 2> costs{0.0, 0.0};
  entry.overrides["wave_costs"] = std::vector<double>{costs[0]};
  const auto one = llmp::runtime::ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(one.has_value());
  const auto first_entry = entry;
  entry.overrides["wave_costs"] = std::vector<double>{costs[0], costs[1]};
  const auto two = llmp::runtime::ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(two.has_value());
  EXPECT_EQ(one->wave_costs.value, two->wave_costs.value);
  EXPECT_EQ(one->wave_costs.source, llmp::runtime::SettingSource::kOverride);
  EXPECT_EQ(two->wave_costs.source, llmp::runtime::SettingSource::kOverride);
  EXPECT_EQ(one->wave_costs_override_count, 1U);
  EXPECT_EQ(two->wave_costs_override_count, 2U);
  Calibration measured;
  measured.wave_costs[1] = 4.5;
  const auto first_active = llmp::runtime::ResolveSettings(first_entry, facts, &measured, false);
  const auto second_active = llmp::runtime::ResolveSettings(entry, facts, &measured, false);
  ASSERT_TRUE(first_active.has_value());
  ASSERT_TRUE(second_active.has_value());
  EXPECT_EQ(first_active->wave_costs.value[1], 4.5);
  EXPECT_EQ(second_active->wave_costs.value[1], costs[1]);
  CalibrationKey first = Key();
  first.settings = llmp::runtime::MeasuredWith(*one);
  CalibrationKey second = first;
  second.settings = llmp::runtime::MeasuredWith(*two);
  EXPECT_NE(first.settings, second.settings);
  for (const bool shortened : {false, true}) {
    SCOPED_TRACE(shortened);
    const auto read = ParseCalibration(FormatCalibration(measured, shortened ? second : first),
                                       shortened ? first : second);
    EXPECT_FALSE(read.calibration.has_value());
    EXPECT_FALSE(read.refused);
    EXPECT_THAT(read.note, StartsWith("stale"));
  }
}

TEST(Calibration, IgnoredWaveCostOverridesAreNotKeyedWhileSharedWaveCostsAre) {
  llmp::config::ModelEntry gemma_entry;
  gemma_entry.name = "gemma";
  gemma_entry.artifact = Key().artifact;
  llmp::runtime::ArtifactFacts embed_facts;
  // Embedding model: no drafter and no multi-row verify for history drafts, so
  // no speculative form and no wave keys.
  embed_facts.architecture = "embedding_gemma2";
  embed_facts.pipeline = llmp::spec::PipelineKind::kEmbedding;
  embed_facts.context_ceiling = 2048U;
  const auto embed_before =
      llmp::runtime::ResolveSettings(gemma_entry, embed_facts, nullptr, false);
  ASSERT_TRUE(embed_before.has_value());
  gemma_entry.overrides["wave_costs"] = std::vector<double>{3.0};
  const auto embed_after = llmp::runtime::ResolveSettings(gemma_entry, embed_facts, nullptr, false);
  ASSERT_TRUE(embed_after.has_value());
  EXPECT_FALSE(embed_after->ignored.empty());
  EXPECT_EQ(llmp::runtime::MeasuredWith(*embed_before), llmp::runtime::MeasuredWith(*embed_after));

  llmp::config::ModelEntry qwen_entry;
  qwen_entry.name = "qwen";
  qwen_entry.artifact = Key().artifact;
  llmp::runtime::ArtifactFacts qwen_facts;
  qwen_facts.architecture = "qwen4exp";
  // The runner ceiling its spec states (DeepSeek V4 Flash 1M, Qwen3.8 256K).
  qwen_facts.context_ceiling = qwen_facts.architecture == "deepseek4" ? 1048576U : 262144U;
  const auto qwen_before = llmp::runtime::ResolveSettings(qwen_entry, qwen_facts, nullptr, false);
  ASSERT_TRUE(qwen_before.has_value());
  qwen_entry.overrides["wave_costs"] = std::vector<double>{3.0};
  const auto qwen_after = llmp::runtime::ResolveSettings(qwen_entry, qwen_facts, nullptr, false);
  ASSERT_TRUE(qwen_after.has_value());
  EXPECT_TRUE(qwen_after->ignored.empty());
  EXPECT_NE(llmp::runtime::MeasuredWith(*qwen_before), llmp::runtime::MeasuredWith(*qwen_after));
}

// Measured for another device, driver, build, drafter or measured-with
// settings: not used, not an error (it is measured again).
TEST(Calibration, AStaleRecordIsNotUsed) {
  const std::string text = FormatCalibration(Measured(), Key());
  for (int which = 0; which < 4; ++which) {
    CalibrationKey now = Key();
    if (which == 0) {
      now.device = "another device";
    } else if (which == 1) {
      now.build = "another build";
    } else if (which == 2) {
      now.drafter = std::string(64, 'c');
    } else {
      now.settings =
          "speculation=false draft_rows=3 prefill_chunk=4096 max_slots=4 "
          "prefill_outa_hca=true/true wave_form=auto";
    }
    const auto read = ParseCalibration(text, now);
    EXPECT_FALSE(read.calibration.has_value());
    EXPECT_FALSE(read.refused);
    EXPECT_THAT(read.note, StartsWith("stale"));
  }
}

// Not this format, another artifact's, or a value it may not hold: refused.
TEST(Calibration, ACorruptOrForeignRecordIsRefused) {
  const std::string good = FormatCalibration(Measured(), Key());
  CalibrationKey other = Key();
  other.artifact = std::string(64, 'f');
  const auto foreign = ParseCalibration(good, other);
  EXPECT_FALSE(foreign.calibration.has_value());
  EXPECT_TRUE(foreign.refused);
  EXPECT_THAT(foreign.note, HasSubstr("artifact"));

  const std::string head = std::format(
      R"({{"format":"llmp-model-calibration-v1","artifact":"{}","drafter":"{}","device":"{}","build":"{}","settings":"{}",)",
      Key().artifact, Key().drafter, Key().device, Key().build, Key().settings);
  // The head itself is valid.
  EXPECT_TRUE(ParseCalibration(head + R"("values":{}})", Key()).calibration.has_value());
  for (const std::string& bad : {
           std::string("not json"),
           std::string("[]"),
           good.substr(0, good.size() - 1),
           std::string(R"({"format":"llmp-model-calibration-v2"})"),
           head + R"("values":{}, "extra":1})",
           head + R"("values":{"context":4096}})",
           head + R"("values":{"prefill_floor_tok_s":0}})",
           head + R"("values":{"prefill_floor_tok_s":1.5}})",
           head + R"("values":{"decode_floor_tok_s":"5"}})",
           head + R"("values":{"recompute_ms_per_token":0}})",
           head + R"("values":{"recompute_seconds_per_gib":64}})",
           head + R"("values":{"depth_cost_ratio":-1}})",
           head + R"("values":{"wave_costs":[]}})",
           head + R"("values":{"wave_costs":[1,1,1,1,1,1,1,1,1]}})",
           head + R"("values":{"wave_costs":[-1]}})",
           head + R"("values":{"wave_costs":["2"]}})",
           head + R"("values":{"probe_charges":[-1]}})",
           head + R"("values":{"probe_charges":[1,1,1,1,1,1,1,1,1]}})",
           head + R"("values":{"max_slots":17}})",
           head + R"("values":[]})",
       }) {
    const auto read = ParseCalibration(bad, Key());
    EXPECT_FALSE(read.calibration.has_value()) << bad;
    EXPECT_TRUE(read.refused) << bad;
    EXPECT_THAT(read.note, StartsWith("refused")) << bad;
  }
}

fs::path Scratch() {
  const char* scratch = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
  return scratch != nullptr ? fs::path(scratch) : fs::path(::testing::TempDir());
}

// Written atomically under the state role, 0600 in a 0700 directory, and
// read back; a record others could change is still read (D-073 as amended
// on 2026-10-09), but one that is not a regular file is refused.
TEST(Calibration, WritesAndReadsItsRecord) {
  std::error_code error;
  fs::create_directories(Scratch(), error);
  std::string pattern = (Scratch() / "calibration-XXXXXX").string();
  ASSERT_NE(::mkdtemp(pattern.data()), nullptr);
  const fs::path state = pattern;
  auto none = llmp::runtime::ReadCalibration(state, Key());
  EXPECT_FALSE(none.calibration.has_value());
  EXPECT_FALSE(none.refused);
  EXPECT_EQ(none.note, "none recorded");

  ASSERT_TRUE(llmp::runtime::WriteCalibration(state, Key(), Measured()).has_value());
  const fs::path file = llmp::runtime::CalibrationPath(state, Key());
  struct stat status{};
  ASSERT_EQ(::stat(file.c_str(), &status), 0);
  EXPECT_EQ(status.st_mode & 0777U, 0600U);
  ASSERT_EQ(::stat(file.parent_path().c_str(), &status), 0);
  EXPECT_EQ(status.st_mode & 0077U, 0U);
  auto read = llmp::runtime::ReadCalibration(state, Key());
  ASSERT_TRUE(read.calibration.has_value()) << read.note;
  EXPECT_EQ(read.calibration.value_or(Calibration{}).decode_floor_tok_s, 7U);

  // Replaced whole; no temporary file stays.
  Calibration more = Measured();
  more.max_slots = 6;
  ASSERT_TRUE(llmp::runtime::WriteCalibration(state, Key(), more).has_value());
  read = llmp::runtime::ReadCalibration(state, Key());
  ASSERT_TRUE(read.calibration.has_value()) << read.note;
  EXPECT_EQ(read.calibration.value_or(Calibration{}).max_slots, 6U);
  std::size_t entries = 0;
  for (const auto& entry : fs::directory_iterator(file.parent_path())) {
    (void)entry;
    ++entries;
  }
  EXPECT_EQ(entries, 1U);

  ASSERT_EQ(::chmod(file.c_str(), 0666), 0);
  read = llmp::runtime::ReadCalibration(state, Key());
  EXPECT_TRUE(read.calibration.has_value()) << read.note;
  fs::remove(file);
  fs::create_directory(file);
  read = llmp::runtime::ReadCalibration(state, Key());
  EXPECT_FALSE(read.calibration.has_value());
  EXPECT_TRUE(read.refused);
  EXPECT_THAT(read.note, HasSubstr("not a regular file"));
  fs::remove_all(state, error);
}

// A calibration directory or record found with open modes, a second link
// or as a link is written and read as it is, noted for the log (D-103 and
// D-105 as amended on 2026-10-09); what the runtime makes stays private.
TEST(Calibration, UsesADirectoryAndRecordFoundOpen) {
  std::error_code error;
  fs::create_directories(Scratch(), error);
  std::string pattern = (Scratch() / "calibration-open-XXXXXX").string();
  ASSERT_NE(::mkdtemp(pattern.data()), nullptr);
  const fs::path state = pattern;
  EXPECT_EQ(llmp::runtime::CalibrationDirectoryNote(state), "");  // none yet
  const fs::path directory = state / "calibration";
  fs::create_directories(directory);
  ASSERT_EQ(::chmod(directory.c_str(), 0755), 0);
  EXPECT_THAT(llmp::runtime::CalibrationDirectoryNote(state), HasSubstr("mode 0755, not 0700"));
  ASSERT_TRUE(llmp::runtime::WriteCalibration(state, Key(), Measured()).has_value());
  struct stat status{};
  ASSERT_EQ(::stat(directory.c_str(), &status), 0);
  EXPECT_EQ(status.st_mode & 07777U, 0755U);  // left as it was
  const fs::path file = llmp::runtime::CalibrationPath(state, Key());
  ASSERT_EQ(::stat(file.c_str(), &status), 0);
  EXPECT_EQ(status.st_mode & 07777U, 0600U);  // what it makes is private
  auto read = llmp::runtime::ReadCalibration(state, Key());
  EXPECT_TRUE(read.calibration.has_value()) << read.note;

  // A record with a second link is replaced, not written through: the
  // other name keeps the old record.
  const fs::path other = state / "other.json";
  fs::create_hard_link(file, other);
  fs::rename(other, directory / "other.json");
  EXPECT_THAT(llmp::runtime::CalibrationDirectoryNote(state), HasSubstr("2 files with another"));
  Calibration more = Measured();
  more.max_slots = 6;
  ASSERT_TRUE(llmp::runtime::WriteCalibration(state, Key(), more).has_value());
  read = llmp::runtime::ReadCalibration(state, Key());
  ASSERT_TRUE(read.calibration.has_value()) << read.note;
  EXPECT_EQ(read.calibration.value_or(Calibration{}).max_slots, 6U);
  std::ifstream old_record(directory / "other.json");
  const std::string old_text((std::istreambuf_iterator<char>(old_record)),
                             std::istreambuf_iterator<char>());
  EXPECT_EQ(old_text, FormatCalibration(Measured(), Key()) + "\n");

  // The directory as a link to another directory is followed.
  const fs::path moved = state / "moved";
  fs::rename(directory, moved);
  fs::create_directory_symlink(moved, directory);
  ASSERT_TRUE(llmp::runtime::WriteCalibration(state, Key(), Measured()).has_value());
  read = llmp::runtime::ReadCalibration(state, Key());
  ASSERT_TRUE(read.calibration.has_value()) << read.note;
  EXPECT_EQ(read.calibration.value_or(Calibration{}).max_slots, Measured().max_slots);
  EXPECT_TRUE(fs::exists(moved / llmp::runtime::CalibrationName(Key())));

  // A link to nothing is refused by name, and nothing is created through it.
  fs::remove(directory);
  fs::create_directory_symlink(state / "nowhere", directory);
  const auto refused = llmp::runtime::WriteCalibration(state, Key(), Measured());
  ASSERT_FALSE(refused.has_value());
  EXPECT_THAT(refused.error(), HasSubstr("Link has been severed"));
  EXPECT_FALSE(fs::exists(state / "nowhere"));
  fs::remove_all(state, error);
}

// Two aliases of one artifact (another drafter, other settings) keep a
// record each rather than replacing each other's on every measurement; a
// record for another build replaces its stale one in place, and the record
// an earlier build named by the artifact alone goes.
TEST(Calibration, AliasesOfOneArtifactKeepTheirOwnRecords) {
  std::error_code error;
  fs::create_directories(Scratch(), error);
  std::string pattern = (Scratch() / "calibration-aliases-XXXXXX").string();
  ASSERT_NE(::mkdtemp(pattern.data()), nullptr);
  const fs::path state = pattern;
  fs::create_directories(state / "calibration");
  std::ofstream(state / "calibration" / (Key().artifact + ".json")) << "{}\n";
  CalibrationKey plain = Key();
  plain.drafter.clear();
  CalibrationKey other = Key();
  other.settings += " max_slots_override=true";
  Calibration first = Measured();
  first.max_slots = 3;
  Calibration second = Measured();
  second.max_slots = 5;
  Calibration third = Measured();
  third.max_slots = 7;
  ASSERT_TRUE(llmp::runtime::WriteCalibration(state, Key(), first).has_value());
  ASSERT_TRUE(llmp::runtime::WriteCalibration(state, plain, second).has_value());
  ASSERT_TRUE(llmp::runtime::WriteCalibration(state, other, third).has_value());
  EXPECT_EQ(
      llmp::runtime::ReadCalibration(state, Key()).calibration.value_or(Calibration{}).max_slots,
      3U);
  EXPECT_EQ(
      llmp::runtime::ReadCalibration(state, plain).calibration.value_or(Calibration{}).max_slots,
      5U);
  EXPECT_EQ(
      llmp::runtime::ReadCalibration(state, other).calibration.value_or(Calibration{}).max_slots,
      7U);
  EXPECT_FALSE(fs::exists(state / "calibration" / (Key().artifact + ".json")));
  CalibrationKey rebuilt = Key();
  rebuilt.build += ".1";
  EXPECT_EQ(llmp::runtime::CalibrationPath(state, rebuilt),
            llmp::runtime::CalibrationPath(state, Key()));
  EXPECT_FALSE(llmp::runtime::ReadCalibration(state, rebuilt).calibration.has_value());  // stale
  std::size_t entries = 0;
  for (const auto& entry : fs::directory_iterator(state / "calibration")) {
    (void)entry;
    ++entries;
  }
  EXPECT_EQ(entries, 3U);
  fs::remove_all(state, error);
}

// A model's first uses, measured: each value once enough samples agree,
// short context only; a value known already is not measured again.
TEST(Calibration, MeasuresFirstUses) {
  CalibrationSamples samples;
  EXPECT_FALSE(samples.Take(Calibration{}).has_value());
  for (std::size_t i = 0; i + 1 < CalibrationSamples::kSamples; ++i) {
    samples.PrefillChunk(0, 4096, 4.0);             // 1,024 tokens a second
    samples.DecodeStep(100, 2.5, 0.1);              // 25
    if (i + 1 < CalibrationSamples::kFewSamples) {  // a wave cost records from a few
      samples.Wave(2, true, 0.15);
      samples.Wave(2, false, 0.075);
    }
    samples.DraftStep(3, 0.058);
    samples.DraftStep(2, 0.05);
  }
  // Long context, too few rows, nothing committed, widths out of range,
  // short whole prefills: not counted.
  samples.PrefillChunk(CalibrationSamples::kShortContext, 4096, 100.0);
  samples.PrefillChunk(0, 8, 100.0);
  samples.DecodeStep(CalibrationSamples::kShortContext, 1.0, 100.0);
  samples.DecodeStep(0, 0.0, 100.0);
  samples.Wave(0, true, 9.0);
  samples.Wave(9, true, 9.0);
  samples.Wave(2, true, 9.0, CalibrationSamples::kShortContext);  // long context
  samples.Wave(2, false, 0.001, CalibrationSamples::kShortContext);
  samples.DraftStep(4, 9.0);
  for (int i = 0; i < 3; ++i) {
    samples.Prefill(4096, 1.0);
  }
  EXPECT_FALSE(samples.Take(Calibration{}).has_value());

  samples.PrefillChunk(4096, 4096, 4.0);
  samples.DecodeStep(100, 2.5, 0.1);
  samples.Wave(2, true, 0.15);
  samples.Wave(2, false, 0.075);
  samples.DraftStep(3, 0.058);
  samples.DraftStep(2, 0.05);
  // The recompute cost a token: the slowest of the whole prefills (the
  // longest here), not their median.
  samples.Prefill(8192, 8.0);    // 0.98 ms a token
  samples.Prefill(16384, 22.9);  // 1.40
  samples.Prefill(9000, 9.0);    // 1.00
  const auto taken = samples.Take(Calibration{});
  ASSERT_TRUE(taken.has_value());
  const Calibration c = taken.value_or(Calibration{});
  EXPECT_EQ(c.prefill_floor_tok_s, 341U);
  EXPECT_EQ(c.decode_floor_tok_s, 8U);
  EXPECT_NEAR(c.recompute_ms_per_token.value_or(0), 22.9 * 1000 / 16384, 1e-9);
  EXPECT_FALSE(c.wave_costs[0].has_value());            // width 1 was not sampled
  EXPECT_NEAR(c.wave_costs[1].value_or(0), 2.0, 1e-9);  // width 2
  EXPECT_FALSE(c.wave_costs[2].has_value());
  EXPECT_NEAR(c.depth_cost_ratio.value_or(0), 1.16, 1e-9);
  EXPECT_FALSE(c.prefill_chunk.has_value());
  EXPECT_FALSE(c.max_slots.has_value());
  // Nothing new since, or nothing it does not know: no record to write.
  EXPECT_FALSE(samples.Take(c).has_value());
  samples.DecodeStep(100, 1.0, 1.0);
  EXPECT_FALSE(samples.Take(c).has_value());
  // A record known before measures only what it lacks.
  Calibration known;
  known.decode_floor_tok_s = 3;
  samples.DecodeStep(100, 1.0, 1.0);
  const auto merged = samples.Take(known);
  ASSERT_TRUE(merged.has_value());
  EXPECT_EQ(merged.value_or(Calibration{}).decode_floor_tok_s, 3U);
  EXPECT_EQ(merged.value_or(Calibration{}).prefill_floor_tok_s, 341U);
}

using WaveMode = llmp::execution::AdaptiveWaveMode;
using WaveChoice = WaveMode::Mode;
TEST(Calibration, WaveCostExcludesColdPlansAndGraphCapturesEvenAtKnownShapes) {
  llmp::engine::GraphStats stats;
  const auto mark = [&] { return llmp::runtime::MarkWaveCost(stats, true, 3, 0); };
  const auto before = mark();
  ++stats.replayed;
  EXPECT_EQ(mark(), before);
  EXPECT_NE(llmp::runtime::MarkWaveCost(stats, true, 4, 0), before);
  ++stats.recordings;
  EXPECT_NE(mark(), before);
  const auto recorded = mark();
  ++stats.captured;
  EXPECT_NE(mark(), recorded);
  const auto captured = mark();
  ++stats.refused;
  EXPECT_NE(mark(), captured);
}

using WaveExploration = llmp::runtime::WaveCostExploration;

// The form exploration runs at its `wave`th wave when every wave is timed:
// speculation's lead of kFewSamples, then runs of four, plain first.
WaveChoice AlternatingForm(std::size_t wave) {
  const std::size_t lead = CalibrationSamples::kFewSamples;
  if (wave < lead) return WaveChoice::kSpeculative;
  return ((wave - lead) / WaveExploration::kRun) % 2 == 0 ? WaveChoice::kPlain
                                                          : WaveChoice::kSpeculative;
}

// The real counted policy, fed the resolver's costs; exploration receives
// its selected mode exactly as the DeepSeek runner does.
WaveMode CountedWaveMode(const llmp::runtime::ModelSettings& settings) {
  WaveMode::Costs costs{};
  for (std::size_t i = 0; i < settings.wave_costs.value.size(); ++i) {
    costs[i + 1] = settings.wave_costs.value[i];
  }
  WaveMode::Force force = WaveMode::Force::kNone;
  if (settings.wave_form.value == llmp::config::WaveForm::kPlain) {
    force = WaveMode::Force::kPlain;
  } else if (settings.wave_form.value == llmp::config::WaveForm::kSpeculative) {
    force = WaveMode::Force::kSpeculative;
  }
  return WaveMode(costs, force);
}

TEST(Calibration, ExplicitWaveCostsKeepZeroAndCountedChoicesThroughExploration) {
  llmp::config::ModelEntry entry;
  entry.name = "ds";
  entry.overrides["wave_costs"] = std::vector<double>{0, 2.08};
  llmp::runtime::ArtifactFacts facts;
  facts.architecture = "deepseek4";
  // The runner ceiling its spec states (DeepSeek V4 Flash 1M, Qwen3.8 256K).
  facts.context_ceiling = facts.architecture == "deepseek4" ? 1048576U : 262144U;
  facts.drafter_architecture = "dflash";
  const auto resolved = llmp::runtime::ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(resolved.has_value());
  EXPECT_EQ(resolved->wave_costs_override_count, 2U);
  WaveMode zero_counted = CountedWaveMode(*resolved);
  WaveMode finite_counted = CountedWaveMode(*resolved);
  WaveExploration explore;
  for (std::size_t i = 0; i < WaveExploration::kMostWaves + 8; ++i) {
    SCOPED_TRACE(i);
    // Zero (width 1, a lone request) always speculates even when one kept
    // token would never pay a finite cost. The second supplied cost (width
    // 2) pays three kept tokens and also stays speculative, including odd
    // exploratory wave numbers.
    const auto zero = explore.Choose(zero_counted.Choose(1), 1, false, *resolved, Calibration{});
    EXPECT_EQ(zero, WaveChoice::kSpeculative);
    zero_counted.Observe(1, zero, 1, 1);
    const auto finite =
        explore.Choose(finite_counted.Choose(2), 2, false, *resolved, Calibration{});
    EXPECT_EQ(finite, WaveChoice::kSpeculative);
    finite_counted.Observe(2, finite, 6, 2);
  }
  // A finite override remains adaptive rather than forcing speculation:
  // three full verifies keeping only their anchor switch to plain.
  WaveMode low_acceptance = CountedWaveMode(*resolved);
  WaveExploration low_explore;
  for (int i = 0; i < 3; ++i) {
    const auto selected =
        low_explore.Choose(low_acceptance.Choose(2), 2, false, *resolved, Calibration{});
    EXPECT_EQ(selected, WaveChoice::kSpeculative);
    low_acceptance.Observe(2, selected, 2, 2);
  }
  EXPECT_EQ(low_explore.Choose(low_acceptance.Choose(2), 2, false, *resolved, Calibration{}),
            WaveChoice::kPlain);
}

TEST(Calibration, ExplicitPrefixLeavesOnlyUnknownSuffixWidthsExploring) {
  llmp::config::ModelEntry entry;
  entry.name = "ds";
  entry.overrides["wave_costs"] = std::vector<double>{0};
  llmp::runtime::ArtifactFacts facts;
  facts.architecture = "deepseek4";
  // The runner ceiling its spec states (DeepSeek V4 Flash 1M, Qwen3.8 256K).
  facts.context_ceiling = facts.architecture == "deepseek4" ? 1048576U : 262144U;
  facts.drafter_architecture = "dflash";
  const auto resolved = llmp::runtime::ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(resolved.has_value());
  WaveMode counted = CountedWaveMode(*resolved);
  WaveExploration explore;
  // Width one's override does not consume width two's exploration.
  for (std::size_t i = 0; i < WaveExploration::kMostWaves; ++i) {
    EXPECT_EQ(explore.Choose(counted.Choose(1), 1, false, *resolved, Calibration{}),
              WaveChoice::kSpeculative);
    const auto selected = explore.Choose(counted.Choose(2), 2, false, *resolved, Calibration{});
    // Every wave timed: both forms have their samples after sixteen.
    EXPECT_EQ(selected,
              i < 2 * CalibrationSamples::kSamples ? AlternatingForm(i) : counted.Choose(2));
    counted.Observe(2, selected, 2, 2);
    explore.Ran(2, selected, true);
  }
  // Exploration ends; with no cost measured (0) width 2 speculates.
  EXPECT_EQ(explore.Choose(counted.Choose(2), 2, false, *resolved, Calibration{}),
            WaveChoice::kSpeculative);

  Calibration known;
  known.wave_costs[0] = 1000;  // an explicit prefix still replaces a calibrated value
  known.wave_costs[1] = 1.5;
  const auto calibrated = llmp::runtime::ResolveSettings(entry, facts, &known, false);
  ASSERT_TRUE(calibrated.has_value());
  EXPECT_EQ(calibrated->wave_costs.value[0], 0);
  EXPECT_EQ(calibrated->wave_costs.value[1], 1.5);
  WaveMode paid = CountedWaveMode(*calibrated);
  WaveExploration measured;
  for (std::size_t i = 0; i < WaveExploration::kMostWaves; ++i) {
    const auto selected = measured.Choose(paid.Choose(2), 2, false, *calibrated, known);
    EXPECT_EQ(selected, WaveChoice::kSpeculative);
    paid.Observe(2, selected, 6, 2);
  }
}

TEST(Calibration, ForcedAndSampledWavesDoNotConsumeCalibrationExploration) {
  llmp::config::ModelEntry entry;
  entry.name = "ds";
  llmp::runtime::ArtifactFacts facts;
  facts.architecture = "deepseek4";
  // The runner ceiling its spec states (DeepSeek V4 Flash 1M, Qwen3.8 256K).
  facts.context_ceiling = facts.architecture == "deepseek4" ? 1048576U : 262144U;
  facts.drafter_architecture = "dflash";
  const auto automatic = llmp::runtime::ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(automatic.has_value());
  WaveMode counted = CountedWaveMode(*automatic);
  WaveExploration explore;
  for (std::size_t i = 0; i < WaveExploration::kMostWaves; ++i) {
    EXPECT_EQ(explore.Choose(counted.Choose(2, true), 2, true, *automatic, Calibration{}),
              WaveChoice::kSpeculative);
  }
  for (const std::string form : {"plain", "speculative"}) {
    entry.overrides["wave_form"] = form;
    const auto forced = llmp::runtime::ResolveSettings(entry, facts, nullptr, false);
    ASSERT_TRUE(forced.has_value());
    WaveMode policy = CountedWaveMode(*forced);
    const auto expected = form == "plain" ? WaveChoice::kPlain : WaveChoice::kSpeculative;
    for (std::size_t i = 0; i < WaveExploration::kMostWaves; ++i) {
      for (const bool sampled : {false, true}) {
        EXPECT_EQ(explore.Choose(policy.Choose(2, sampled), 2, sampled, *forced, Calibration{}),
                  expected);
      }
    }
  }
  // Those bypassed waves leave this width's first unknown-cost samples
  // untouched, and a count-zero profile explores: speculation's lead, then
  // the alternation (every wave timed).
  for (std::size_t i = 0; i < 2 * CalibrationSamples::kSamples; ++i) {
    const auto m = explore.Choose(counted.Choose(2), 2, false, *automatic, Calibration{});
    EXPECT_EQ(m, AlternatingForm(i));
    explore.Ran(2, m, true);
  }
  EXPECT_EQ(explore.Choose(counted.Choose(2), 2, false, *automatic, Calibration{}),
            counted.Choose(2));
}

TEST(Calibration, ExplorationAlternatesRunsOfFourAndStopsOnceBothFormsAreTimed) {
  WaveExploration e;
  // S S S, then P P P P S S S S P P P P (plain has its eight), then S:
  // every wave timed, so both forms have eight after sixteen waves.
  std::size_t spec = 0, plain = 0, wave = 0;
  for (; spec < CalibrationSamples::kSamples || plain < CalibrationSamples::kSamples; ++wave) {
    SCOPED_TRACE(wave);
    const auto m = e.Choose(WaveChoice::kSpeculative, 3, true);
    const WaveChoice want =
        plain == CalibrationSamples::kSamples ? WaveChoice::kSpeculative : AlternatingForm(wave);
    EXPECT_EQ(m, want);
    ++(m == WaveChoice::kPlain ? plain : spec);
    e.Ran(3, m, true);
  }
  EXPECT_EQ(wave, 2 * CalibrationSamples::kSamples);
  // Both forms have their samples: the selected mode stands.
  EXPECT_EQ(e.Choose(WaveChoice::kPlain, 3, true), WaveChoice::kPlain);
  EXPECT_EQ(e.Choose(WaveChoice::kSpeculative, 3, true), WaveChoice::kSpeculative);
  // Another width explores on its own; a measured width does not explore.
  EXPECT_EQ(e.Choose(WaveChoice::kSpeculative, 4, true), WaveChoice::kSpeculative);
  EXPECT_EQ(e.Choose(WaveChoice::kPlain, 5, false), WaveChoice::kPlain);
}

TEST(Calibration, ExplorationRunsTheOtherFormOnceOneIsDone) {
  WaveExploration e;
  // Speculative waves are timed, plain ones are not: speculation has its
  // eight after sixteen waves (S S S P P P P S S S S P P P P S), then only
  // plain waves run until the cap.
  for (std::size_t wave = 0; wave < WaveExploration::kMostWaves; ++wave) {
    SCOPED_TRACE(wave);
    const auto m = e.Choose(WaveChoice::kSpeculative, 2, true);
    EXPECT_EQ(m, wave < 16 ? AlternatingForm(wave) : WaveChoice::kPlain);
    e.Ran(2, m, m == WaveChoice::kSpeculative);
  }
  EXPECT_EQ(e.Choose(WaveChoice::kSpeculative, 2, true), WaveChoice::kSpeculative);
}

// Where the policy chose plain at a width's first exploration (a reply
// tail of a plain-preferred wave, AdaptiveWaveMode's Unproven), plain leads
// until it has a few timed waves; then runs of four alternate, speculation
// first, until both forms are timed. The lead is the first wave's choice.
TEST(Calibration, ExplorationLeadsWithThePolicysPlainChoice) {
  WaveExploration e;
  std::size_t spec = 0, plain = 0, wave = 0;
  for (; spec < CalibrationSamples::kSamples || plain < CalibrationSamples::kSamples; ++wave) {
    SCOPED_TRACE(wave);
    const auto m = e.Choose(wave == 0 ? WaveChoice::kPlain : WaveChoice::kSpeculative, 3, true);
    const WaveChoice flipped =
        AlternatingForm(wave) == WaveChoice::kPlain ? WaveChoice::kSpeculative : WaveChoice::kPlain;
    EXPECT_EQ(m, spec == CalibrationSamples::kSamples ? WaveChoice::kPlain : flipped);
    ++(m == WaveChoice::kPlain ? plain : spec);
    e.Ran(3, m, true);
  }
  EXPECT_EQ(wave, 2 * CalibrationSamples::kSamples);
  // Untimed plain waves (a tail's new shapes) keep plain's lead.
  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(e.Choose(WaveChoice::kPlain, 2, true), WaveChoice::kPlain);
    e.Ran(2, WaveChoice::kPlain, false);
  }
}

// A width a service sees only in its replies' tails is recorded from a few
// samples of each form (DeepSeek V4 C4's widths 2 and 3, SpeedPolicy-1 r7);
// fewer than kFewSamples of either form record nothing.
TEST(Calibration, AFewTailWavesRecordTheirWidthsCost) {
  CalibrationSamples m;
  for (std::size_t i = 0; i + 1 < CalibrationSamples::kFewSamples; ++i) {
    m.Wave(3, true, 0.18);
    m.Wave(3, false, 0.06);
  }
  m.Wave(3, true, 0.18);
  const auto few = m.Take(Calibration{});
  EXPECT_FALSE(few.has_value() && few->wave_costs[2].has_value());
  m.Wave(3, false, 0.06);
  const auto recorded = m.Take(Calibration{});
  ASSERT_TRUE(recorded.has_value());
  EXPECT_NEAR(recorded->wave_costs[2].value_or(0), 3.0, 1e-9);
  // Few samples that disagree (beyond kFewSpread) record nothing.
  CalibrationSamples spread;
  for (const double v : {0.18, 0.24, 0.18}) spread.Wave(2, true, v);
  for (std::size_t i = 0; i < CalibrationSamples::kFewSamples; ++i) spread.Wave(2, false, 0.06);
  const auto none = spread.Take(Calibration{});
  EXPECT_FALSE(none.has_value() && none->wave_costs[1].has_value());
}

TEST(Calibration, ExplorationStopsAtItsCapWhenNothingIsTimed) {
  WaveExploration e;
  // Untimed waves (a shape's planning and capture) never end speculation's
  // lead: no plain wave runs before speculation has a few samples.
  for (std::size_t i = 0; i < WaveExploration::kMostWaves; ++i) {
    SCOPED_TRACE(i);
    const auto m = e.Choose(WaveChoice::kSpeculative, 1, true);  // a lone request explores too
    EXPECT_EQ(m, WaveChoice::kSpeculative);
    e.Ran(1, m, false);
  }
  EXPECT_EQ(WaveExploration::kMostWaves, 8 * CalibrationSamples::kSamples);
  EXPECT_EQ(e.Choose(WaveChoice::kPlain, 1, true), WaveChoice::kPlain);
  EXPECT_EQ(e.Choose(WaveChoice::kSpeculative, 1, true), WaveChoice::kSpeculative);
  // Widths out of range never explore.
  EXPECT_EQ(e.Choose(WaveChoice::kPlain, 0, true), WaveChoice::kPlain);
  EXPECT_EQ(e.Choose(WaveChoice::kPlain, 9, true), WaveChoice::kPlain);
}

TEST(Calibration, UntimedSpeculativeWavesDoNotStartAPlainRun) {
  WaveExploration e;
  // Graph-capturing waves first (untimed), then timed ones: plain waves
  // start only after the third timed speculative wave.
  for (std::size_t i = 0; i < 10; ++i) {
    ASSERT_EQ(e.Choose(WaveChoice::kSpeculative, 4, true), WaveChoice::kSpeculative);
    e.Ran(4, WaveChoice::kSpeculative, false);
  }
  for (std::size_t i = 0; i < CalibrationSamples::kFewSamples; ++i) {
    ASSERT_EQ(e.Choose(WaveChoice::kSpeculative, 4, true), WaveChoice::kSpeculative);
    e.Ran(4, WaveChoice::kSpeculative, true);
  }
  EXPECT_EQ(e.Choose(WaveChoice::kSpeculative, 4, true), WaveChoice::kPlain);
}

TEST(Calibration, AClearWinOrLossSettlesAWaveCostFromAFewSamples) {
  // Speculation committing 3 tokens a request at a 1.5 cost: a 2x gain even
  // at the samples' extremes, settled after three of each form.
  CalibrationSamples win;
  for (const double v : {0.15, 0.16}) win.Wave(1, true, v);
  for (const double p : {0.10, 0.11, 0.10}) win.Wave(1, false, p);
  EXPECT_FALSE(win.SettleWave(1, 3.0).has_value());  // two verify samples
  win.Wave(1, true, 0.15);
  EXPECT_FALSE(win.SettleWave(1, 0.0).has_value());  // no acceptance known
  const auto cost = win.SettleWave(1, 3.0);
  ASSERT_TRUE(cost.has_value());
  EXPECT_DOUBLE_EQ(*cost, 1.5);             // the medians'
  EXPECT_EQ(win.SettleWave(1, 1.0), cost);  // settled once
  const auto taken = win.Take(Calibration{});
  ASSERT_TRUE(taken.has_value());
  ASSERT_TRUE(taken->wave_costs[0].has_value());
  EXPECT_DOUBLE_EQ(*taken->wave_costs[0], 1.5);

  // A clear loss (1.2 tokens at a 1.5 cost) settles too; a gain near the
  // win (1.6 tokens: 1.07 at the medians, both sides of it at the
  // extremes) waits for the full samples.
  CalibrationSamples loss, near;
  for (int i = 0; i < 3; ++i) {
    loss.Wave(2, true, 0.15);
    loss.Wave(2, false, 0.10);
    near.Wave(2, true, i == 0 ? 0.14 : 0.15);
    near.Wave(2, false, i == 0 ? 0.11 : 0.10);
  }
  EXPECT_DOUBLE_EQ(loss.SettleWave(2, 1.2).value_or(0), 1.5);
  EXPECT_FALSE(near.SettleWave(2, 1.6).has_value());
  for (std::size_t i = 3; i < CalibrationSamples::kSamples; ++i) {
    near.Wave(2, true, 0.15);
    near.Wave(2, false, 0.10);
  }
  EXPECT_DOUBLE_EQ(near.SettleWave(2, 1.6).value_or(0), 1.5);
  EXPECT_FALSE(near.SettleWave(0, 3.0).has_value());
  EXPECT_FALSE(near.SettleWave(9, 3.0).has_value());
}

TEST(Calibration, ANarrowerWidthsPlainWavesBoundAWideWin) {
  // No plain wave at width 4: width 2's plain waves bound its plain time
  // from below, so 6 tokens a request against a 0.20 s verify wave win
  // with no plain wave at width 4 (cost at most 0.20 / 0.10).
  CalibrationSamples s;
  for (int i = 0; i < 3; ++i) {
    s.Wave(1, false, 0.05);
    s.Wave(2, false, 0.10);
    s.Wave(4, true, 0.20);
  }
  EXPECT_DOUBLE_EQ(s.SettleWave(4, 6.0).value_or(0), 2.0);  // to the widest narrower
  // A bound that does not prove a win settles nothing: plain waves at the
  // width itself are needed (a loss is never inferred from the bound).
  CalibrationSamples t;
  for (int i = 0; i < 3; ++i) {
    t.Wave(1, false, 0.10);
    t.Wave(3, true, 0.20);
  }
  EXPECT_FALSE(t.SettleWave(3, 2.0).has_value());
  EXPECT_FALSE(t.SettleWave(3, 0.5).has_value());
}

TEST(Calibration, ABoundCountsOnlyNarrowerWavesReadingNoMoreContext) {
  // Width 1's plain waves at 31K read more context than width 2's verifies
  // near 1K (their positions summed: 31K against 2K): no bound, however
  // much faster speculation looks against them.
  CalibrationSamples far;
  for (int i = 0; i < 3; ++i) {
    far.Wave(1, false, 0.138, 31000);
    far.Wave(2, true, 0.185, 1000);
  }
  EXPECT_FALSE(far.SettleWave(2, 2.0).has_value());
  // At matched context they bound it: one member at 1.5K reads less than
  // two at 1K or more.
  CalibrationSamples near;
  for (int i = 0; i < 3; ++i) {
    near.Wave(1, false, 0.138, 1500);
    near.Wave(2, true, 0.185, 1000);
  }
  EXPECT_TRUE(near.SettleWave(2, 2.0).has_value());
  // A summed context given explicitly (members at 1K and 30K) is what counts.
  CalibrationSamples summed;
  for (int i = 0; i < 3; ++i) {
    summed.Wave(1, false, 0.138, 20000);
    summed.Wave(2, true, 0.185, 1000, 31000);
  }
  EXPECT_TRUE(summed.SettleWave(2, 2.0).has_value());
  // The width's own plain waves count among the bound's: a faster one
  // there than the narrower width's least time keeps the bound honest.
  CalibrationSamples own;
  for (int i = 0; i < 3; ++i) {
    own.Wave(1, false, 0.138);
    own.Wave(2, true, 0.185);
  }
  own.Wave(2, false, 0.09);
  EXPECT_FALSE(own.SettleWave(2, 2.0).has_value());  // 2 x 0.09 / 0.185 < kEnter
  // A deeper own plain sample (slower) does not lower the bound's cost: it
  // is the verify median over the least plain time.
  CalibrationSamples deep;
  for (int i = 0; i < 3; ++i) {
    deep.Wave(1, false, 0.10);
    deep.Wave(2, true, 0.12);
  }
  deep.Wave(2, false, 0.30, 30000);
  EXPECT_DOUBLE_EQ(deep.SettleWave(2, 3.0).value_or(0), 0.12 / 0.10);
}

TEST(Calibration, AWidthsOwnPlainWavesReplaceABound) {
  // Width 4 settles on a bound (0.20 / 0.05 = 4.0, no plain wave of its
  // own); eight of its own plain waves then measure 0.20 / 0.10 = 2.0.
  CalibrationSamples s;
  for (int i = 0; i < 3; ++i) {
    s.Wave(1, false, 0.05);
    s.Wave(4, true, 0.20);
  }
  ASSERT_DOUBLE_EQ(s.SettleWave(4, 12.0).value_or(0), 4.0);
  EXPECT_TRUE(s.bounded(4));
  for (int i = 0; i < 7; ++i) s.Wave(4, false, 0.10);
  EXPECT_DOUBLE_EQ(s.SettleWave(4, 1.0).value_or(0), 4.0);  // seven: still the bound
  s.Wave(4, false, 0.10);
  EXPECT_DOUBLE_EQ(s.SettleWave(4, 1.0).value_or(0), 2.0);
  EXPECT_FALSE(s.bounded(4));
  s.Wave(4, false, 0.50);
  EXPECT_DOUBLE_EQ(s.SettleWave(4, 1.0).value_or(0), 2.0);  // measured: held
}

TEST(Calibration, ASettledCostFollowsTheServicesOwnWaves) {
  // A clear win settles from three of each at 1.5; it is not yet measured.
  CalibrationSamples s;
  for (int i = 0; i < 3; ++i) {
    s.Wave(4, true, 0.15);
    s.Wave(4, false, 0.10);
  }
  ASSERT_DOUBLE_EQ(s.SettleWave(4, 3.0).value_or(0), 1.5);
  EXPECT_FALSE(s.measured(4));
  // Later verifies run slower: once there are kSamples of each, the cost
  // in force is their medians' ratio, and keeps following them.
  for (std::size_t i = 3; i < CalibrationSamples::kSamples; ++i) {
    s.Wave(4, true, 0.33);
    s.Wave(4, false, 0.10);
  }
  EXPECT_NEAR(s.SettleWave(4, 3.0).value_or(0), 3.3, 1e-9);
  EXPECT_TRUE(s.measured(4));
  // The latest 64 of each form: the first turns' fall out of the window.
  for (int i = 0; i < 64; ++i) s.Wave(4, true, 0.25);
  EXPECT_NEAR(s.SettleWave(4, 3.0).value_or(0), 2.5, 1e-9);
  // A record it differs from by more than kRecordedDrift is rewritten; one
  // within it is kept.
  Calibration recorded;
  recorded.wave_costs[3] = 2.0;
  const auto taken = s.Take(recorded);
  ASSERT_TRUE(taken.has_value());
  EXPECT_NEAR(taken->wave_costs[3].value_or(0), 2.5, 1e-9);
  recorded.wave_costs[3] = 2.51;
  s.Wave(4, false, 0.10);
  const auto close = s.Take(recorded);
  if (close) EXPECT_DOUBLE_EQ(close->wave_costs[3].value_or(0), 2.51);
  // A record's width is measured in the service from kSamples of each, as
  // a first settle (not explored, the record in force).
  CalibrationSamples r;
  for (std::size_t i = 0; i < CalibrationSamples::kSamples; ++i) {
    r.Wave(2, true, 0.32);
    r.Wave(2, false, 0.10);
  }
  EXPECT_NEAR(r.SettleWave(2, 0.0).value_or(0), 3.2, 1e-9);
  EXPECT_TRUE(r.measured(2));
}

TEST(Calibration, ABoundSettlesInTheServiceButIsNeverRecorded) {
  CalibrationSamples s;
  for (int i = 0; i < 3; ++i) {
    s.Wave(1, false, 0.05);
    s.Wave(4, true, 0.20);
  }
  ASSERT_TRUE(s.SettleWave(4, 6.0).has_value());
  EXPECT_TRUE(s.SettleWave(4, 6.0).has_value());  // settled stays settled
  const auto taken = s.Take(Calibration{});
  if (taken) EXPECT_FALSE(taken->wave_costs[3].has_value());
  // A cost settled from the width's own samples is recorded.
  CalibrationSamples m;
  for (int i = 0; i < 3; ++i) {
    m.Wave(2, false, 0.10);
    m.Wave(2, true, 0.12);
  }
  ASSERT_TRUE(m.SettleWave(2, 3.0).has_value());
  const auto recorded = m.Take(Calibration{});
  ASSERT_TRUE(recorded.has_value());
  EXPECT_DOUBLE_EQ(recorded->wave_costs[1].value_or(0), 1.2);
}

TEST(Calibration, ASettledWidthStopsExploring) {
  WaveExploration e;
  EXPECT_EQ(e.Choose(WaveChoice::kSpeculative, 3, true), WaveChoice::kSpeculative);
  e.Settle(3);
  EXPECT_EQ(e.Choose(WaveChoice::kPlain, 3, true), WaveChoice::kPlain);
  EXPECT_EQ(e.Choose(WaveChoice::kSpeculative, 3, true), WaveChoice::kSpeculative);
  EXPECT_EQ(e.Choose(WaveChoice::kSpeculative, 2, true), WaveChoice::kSpeculative);  // per width
  e.Settle(9);  // out of range: ignored
}

TEST(Calibration, ASpeculativeWaveRightAfterAPlainOneIsNotTimeable) {
  WaveExploration e;
  EXPECT_TRUE(e.Timeable(2, WaveChoice::kSpeculative));
  EXPECT_TRUE(e.Timeable(2, WaveChoice::kPlain));
  e.Ran(2, WaveChoice::kPlain, true);
  EXPECT_FALSE(e.Timeable(2, WaveChoice::kSpeculative));  // its drafter's catch-up
  EXPECT_TRUE(e.Timeable(2, WaveChoice::kPlain));
  EXPECT_TRUE(e.Timeable(3, WaveChoice::kSpeculative));  // per width
  e.Ran(2, WaveChoice::kSpeculative, false);
  EXPECT_TRUE(e.Timeable(2, WaveChoice::kSpeculative));
  EXPECT_FALSE(e.Timeable(9, WaveChoice::kPlain));
}

TEST(Calibration, FullWaveCostPrefixIncludesWidthEightAndInvalidWidthsStayUnchanged) {
  llmp::config::ModelEntry entry;
  entry.name = "ds";
  entry.overrides["wave_costs"] = std::vector<double>(8, 0);
  llmp::runtime::ArtifactFacts facts;
  facts.architecture = "deepseek4";
  // The runner ceiling its spec states (DeepSeek V4 Flash 1M, Qwen3.8 256K).
  facts.context_ceiling = facts.architecture == "deepseek4" ? 1048576U : 262144U;
  facts.drafter_architecture = "dflash";
  const auto all = llmp::runtime::ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(all.has_value());
  EXPECT_EQ(all->wave_costs_override_count, 8U);
  WaveMode counted = CountedWaveMode(*all);
  WaveExploration explore;
  for (std::size_t i = 0; i < WaveExploration::kMostWaves + 1; ++i) {
    for (std::uint32_t width = 1; width <= WaveMode::kMaxWidth; ++width) {
      EXPECT_EQ(explore.Choose(counted.Choose(width), width, false, *all, Calibration{}),
                WaveChoice::kSpeculative);
    }
  }
  for (const std::uint32_t width : {0U, 9U, 1000U}) {
    EXPECT_EQ(explore.Choose(WaveChoice::kPlain, width, false, *all, Calibration{}),
              WaveChoice::kPlain);
  }
}

TEST(Calibration, ExactVerifyQualifiedGreedySkipsPlainWaveInjection) {
  llmp::config::ModelEntry entry;
  entry.name = "gemma4-26b-mtp";
  llmp::runtime::ArtifactFacts facts;
  facts.architecture = "gemma4";
  facts.container = "gguf";
  facts.context_ceiling = 262144U;
  facts.attention_head_dims = {256U, 512U};
  facts.drafter_architecture = "mtp";
  const auto resolved = llmp::runtime::ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(resolved.has_value());
  EXPECT_TRUE(resolved->exact_verify_qualified);

  WaveMode counted = CountedWaveMode(*resolved);
  WaveExploration explore;
  // C1 greedy speculative cohorts stay uniform on an uncalibrated
  // exact-verify-qualified GGUF model, while width >= 2 allows initial kPlain
  // calibration so multi-slot waves can calibrate cost ratios.
  for (std::size_t i = 0; i < 2 * CalibrationSamples::kSamples; ++i) {
    const auto chosen =
        explore.Choose(counted.Choose(1U), 1U, /*sampled=*/false, *resolved, Calibration{});
    EXPECT_EQ(chosen, WaveChoice::kSpeculative) << "width=1 wave=" << i;
    explore.Ran(1U, chosen, true);
  }
  for (const std::uint32_t width : {2U, 4U}) {
    bool saw_plain = false;
    for (std::size_t i = 0; i < 2 * CalibrationSamples::kSamples; ++i) {
      const auto chosen =
          explore.Choose(counted.Choose(width), width, /*sampled=*/false, *resolved, Calibration{});
      if (chosen == WaveChoice::kPlain) saw_plain = true;
      explore.Ran(width, chosen, true);
    }
    EXPECT_TRUE(saw_plain) << "width=" << width;
  }
}

TEST(CalibrationTest, WaveCostExplorationSampledUsesMeasuredFlag) {
  CalibrationSamples sampled_samples;
  WaveExploration explore;
  constexpr std::uint32_t kWidth = 4U;
  ASSERT_FALSE(sampled_samples.measured(kWidth));

  bool saw_plain = false;
  for (std::size_t i = 0; i < WaveExploration::kMostWaves && !sampled_samples.measured(kWidth);
       ++i) {
    const auto chosen =
        explore.Choose(WaveChoice::kSpeculative, kWidth, !sampled_samples.measured(kWidth));
    if (chosen == WaveChoice::kPlain) saw_plain = true;
    explore.Ran(kWidth, chosen, /*timed=*/true);
    sampled_samples.Wave(kWidth, chosen == WaveChoice::kSpeculative,
                         chosen == WaveChoice::kPlain ? 0.010 : 0.025);
    (void)sampled_samples.SettleWave(kWidth, 1.5);
  }
  EXPECT_TRUE(saw_plain);
  EXPECT_TRUE(sampled_samples.measured(kWidth));
  EXPECT_EQ(explore.Choose(WaveChoice::kSpeculative, kWidth, !sampled_samples.measured(kWidth)),
            WaveChoice::kSpeculative);
}

}  // namespace
