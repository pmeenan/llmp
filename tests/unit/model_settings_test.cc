// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// A model's settings in three layers (D-103, runtime/model_settings.h):
// each from the artifact's facts, a calibration or an override, else its
// fallback, with its source; refused overrides; the reasoning markers; and
// the listing against the configuration's table-driven schema.

#include "runtime/model_settings.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <vector>

#include "artifact/artifact.h"
#include "artifact_writer.h"
#include "config/node_config.h"
#include "runtime/approvals.h"
#include "runtime/component_admission.h"
#include "spec/mapping.h"
#include "spec/spec.h"

namespace {

using ::llmp::config::ModelEntry;
using ::llmp::runtime::ArtifactFacts;
using ::llmp::runtime::Calibration;
using ::llmp::runtime::DeclaredFp8Inputs;
using ::llmp::runtime::Fp4Activations;
using ::llmp::runtime::ModelSettings;
using ::llmp::runtime::ResolveReasoning;
using ::llmp::runtime::ResolveSettings;
using ::llmp::runtime::SettingSource;
using ::testing::Contains;
using ::testing::HasSubstr;
using ::testing::Not;

ModelEntry Model(std::string name, bool drafter = false) {
  ModelEntry entry;
  entry.name = std::move(name);
  entry.artifact = std::string(64, 'a');
  if (drafter) {
    entry.drafter = std::string(64, 'b');
  }
  return entry;
}

ArtifactFacts Facts(std::string architecture, std::string drafter = {}) {
  ArtifactFacts facts;
  facts.architecture = std::move(architecture);
  facts.drafter_mtp = drafter == "qwen4exp-mtp" || drafter == "qwen4exp_mtp";
  facts.drafter_architecture = std::move(drafter);
  if (facts.architecture == "deepseek4") {
    facts.context_ceiling = 1048576;
  } else if (facts.architecture == "qwen4exp") {
    facts.context_ceiling = 262144;
    facts.vocabulary = 248320;
  } else if (facts.architecture == "gemma4") {
    facts.context_ceiling = 262144;
  } else if (facts.architecture == "gemma3") {
    facts.context_ceiling = 8448;
  } else if (facts.architecture == "gemma2") {
    facts.context_ceiling = 8192;
  }
  return facts;
}

ModelSettings Resolved(const ModelEntry& entry, const ArtifactFacts& facts,
                       const Calibration* calibration = nullptr, bool plain = false) {
  auto s = ResolveSettings(entry, facts, calibration, plain);
  EXPECT_TRUE(s.has_value()) << (s ? "" : s.error());
  return s ? *s : ModelSettings{};
}

// With nothing kept and nothing set, every setting is its fallback (the
// constants M3 measured), except what the configuration itself decides.
TEST(ModelSettings, BoundSpecSelectionDoesNotDependOnCalibration) {
  auto entry = Model("shared", true);
  auto facts = Facts("gemma4", "gemma4-assistant");
  facts.target_spec = llmp::base::Sha256Digest{};
  facts.composed_spec = llmp::base::Sha256Digest{};
  (*facts.target_spec)[0] = 1;
  (*facts.composed_spec)[0] = 2;
  const auto uncalibrated = ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(uncalibrated) << (uncalibrated ? "" : uncalibrated.error());
  EXPECT_EQ(uncalibrated->bound_spec, facts.composed_spec);
  Calibration calibration;
  calibration.prefill_chunk = 64;
  const auto calibrated = ResolveSettings(entry, facts, &calibration, false);
  ASSERT_TRUE(calibrated) << (calibrated ? "" : calibrated.error());
  EXPECT_EQ(calibrated->bound_spec, uncalibrated->bound_spec);
  const auto plain = ResolveSettings(entry, facts, &calibration, true);
  ASSERT_TRUE(plain) << (plain ? "" : plain.error());
  EXPECT_EQ(plain->bound_spec, facts.target_spec);
  entry.overrides["speculation"] = false;
  const auto disabled = ResolveSettings(entry, facts, &calibration, false);
  ASSERT_TRUE(disabled) << (disabled ? "" : disabled.error());
  EXPECT_EQ(disabled->bound_spec, facts.target_spec);
  entry.overrides.erase("speculation");
  facts.composed_spec.reset();
  facts.composed_spec_error = "unqualified companion";
  EXPECT_FALSE(ResolveSettings(entry, facts, nullptr, false));
  EXPECT_TRUE(ResolveSettings(entry, facts, nullptr, true));
  facts.target_spec.reset();
  const auto legacy = ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(legacy) << (legacy ? "" : legacy.error());
  EXPECT_FALSE(legacy->bound_spec);
}

TEST(ModelSettings, LossyCacheChoiceRequiresMatchingFactsAndIsNotCalibrated) {
  auto entry = Model("shared");
  auto facts = Facts("gemma2");
  facts.target_spec = llmp::base::Sha256Digest{};
  const auto baseline = ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(baseline);
  EXPECT_EQ(baseline->indexer_precision.value, "f16");
  entry.overrides["indexer_precision"] = std::string("fp4");
  const auto dense = ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(dense);
  EXPECT_THAT(dense->indexer_precision.basis, testing::StartsWith("no effect"));
  facts.has_sparse_indexer = true;
  const auto sparse = ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(sparse);
  EXPECT_EQ(sparse->indexer_precision.basis, "explicit index scoring precision");
  EXPECT_EQ(sparse->indexer_precision.value, "fp4");
  EXPECT_EQ(sparse->indexer_precision.source, SettingSource::kOverride);
  EXPECT_TRUE(std::ranges::any_of(sparse->Lines(), [](const auto& l) {
    return l.key == "indexer_precision" && l.value == "\"fp4\"";
  }));
  entry.overrides.erase("indexer_precision");
  EXPECT_EQ(baseline->kv_cache_encoding.value, "f16");
  entry.overrides["kv_cache_encoding"] = std::string("q8_0");
  EXPECT_FALSE(ResolveSettings(entry, facts, nullptr, false));
  facts.kv_cache_encoding = "q8_0";
  (*facts.target_spec)[0] = 1;
  Calibration calibration;
  calibration.prefill_chunk = 64;
  const auto configured = ResolveSettings(entry, facts, &calibration, false);
  ASSERT_TRUE(configured) << configured.error();
  EXPECT_EQ(configured->kv_cache_encoding.value, "q8_0");
  EXPECT_EQ(configured->kv_cache_encoding.source, SettingSource::kOverride);
  EXPECT_EQ(configured->bound_spec, facts.target_spec);
  EXPECT_NE(configured->bound_spec, baseline->bound_spec);
  entry.drafter = std::string(64, 'b');
  EXPECT_FALSE(ResolveSettings(entry, facts, nullptr, true));
  entry.drafter.reset();
  entry.overrides.erase("kv_cache_encoding");
  EXPECT_FALSE(ResolveSettings(entry, facts, &calibration, false));
  // Q4_0 parses and must match the authenticated facts (KVQ4-2: the head
  // sizes it serves are the attention component's to refuse).
  entry.overrides["kv_cache_encoding"] = std::string("q4_0");
  EXPECT_FALSE(ResolveSettings(entry, facts, &calibration, false));
  facts.kv_cache_encoding = "q4_0";
  const auto q4 = ResolveSettings(entry, facts, &calibration, false);
  ASSERT_TRUE(q4) << q4.error();
  EXPECT_EQ(q4->kv_cache_encoding.value, "q4_0");
  entry.overrides["kv_cache_encoding"] = std::string("q4_1");
  facts.kv_cache_encoding = "q4_1";
  const auto q4_1 = ResolveSettings(entry, facts, &calibration, false);
  ASSERT_TRUE(q4_1) << q4_1.error();
  EXPECT_EQ(q4_1->kv_cache_encoding.value, "q4_1");
  entry.overrides["kv_cache_encoding"] = std::string("nvfp4");
  EXPECT_FALSE(ResolveSettings(entry, facts, &calibration, false));
  facts.kv_cache_encoding = "nvfp4";
  const auto nvfp4_kv = ResolveSettings(entry, facts, &calibration, false);
  ASSERT_TRUE(nvfp4_kv) << nvfp4_kv.error();
  EXPECT_EQ(nvfp4_kv->kv_cache_encoding.value, "nvfp4");
  auto image_entry = Model("image");
  image_entry.artifact.reset();
  image_entry.composition = std::string(64, 'c');
  ArtifactFacts image_facts;
  image_facts.composition = true;
  const auto image = ResolveSettings(image_entry, image_facts, nullptr, false);
  ASSERT_TRUE(image);
  for (const auto& line : image->Lines()) EXPECT_NE(line.key, "kv_cache_encoding");
  image_entry.overrides["kv_cache_encoding"] = std::string("f16");
  EXPECT_FALSE(ResolveSettings(image_entry, image_facts, nullptr, false));
}

// FP4 weights' product activations default to "mxfp8" (MXFP4's at MXFP8,
// NVFP4's at Q8_1; D-130 as amended by G6a); FP4 (W4A4) is the alias's
// explicit lossy opt-in, never calibrated, and not an image pipeline's
// setting (D-130).
TEST(ModelSettings, LossyFp4ActivationsAreAnExplicitOverride) {
  auto entry = Model("shared");
  auto facts = Facts("gemma2");
  facts.target_spec = llmp::base::Sha256Digest{};
  const auto baseline = ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(baseline) << baseline.error();
  EXPECT_EQ(baseline->fp4_activation_encoding.value, "mxfp8");
  EXPECT_EQ(baseline->fp4_activation_encoding.source, SettingSource::kDerived);
  entry.overrides["fp4_activation_encoding"] = std::string("fp4");
  const auto lossy = ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(lossy) << lossy.error();
  EXPECT_EQ(lossy->fp4_activation_encoding.value, "fp4");
  EXPECT_EQ(lossy->fp4_activation_encoding.source, SettingSource::kOverride);
  EXPECT_TRUE(std::ranges::any_of(lossy->Lines(), [](const auto& line) {
    return line.key == "fp4_activation_encoding" && line.value == "\"fp4\"";  // JSON-quoted
  }));
  entry.overrides["fp4_activation_encoding"] = std::string("q4_0");
  EXPECT_FALSE(ResolveSettings(entry, facts, nullptr, false));
  auto image_entry = Model("image");
  image_entry.artifact.reset();
  image_entry.composition = std::string(64, 'c');
  ArtifactFacts image_facts;
  image_facts.composition = true;
  image_entry.overrides["fp4_activation_encoding"] = std::string("fp4");
  EXPECT_FALSE(ResolveSettings(image_entry, image_facts, nullptr, false));
}

// What each stage packs (D-130 as amended by G6a), from the alias's resolved
// setting: unset, a drafter stage keeps FP4 (W4A4) and every other stage
// takes MXFP8 for MXFP4 weights; an explicit "fp4" sets FP4 on every stage,
// an explicit "mxfp8" MXFP8 on every stage, and an explicit "q8_1" neither,
// the drafter included. Never set without FP4
// weights or FP4 tensor cores, so the plan identity stays the default's.
// SealComponentSources takes exactly this per stage, so a target stage on
// W4A4 by default, or the opt-in inverted, fails here.
TEST(ModelSettings, Fp4ActivationsFollowTheAliasAndOnlyTheDrafterKeepsFp4ByDefault) {
  auto entry = Model("ds", true);
  auto facts = Facts("deepseek4", "dflash");
  facts.target_spec = llmp::base::Sha256Digest{};
  facts.composed_spec = llmp::base::Sha256Digest{};
  facts.target_fp4_weights = true;
  facts.drafter_fp4_weights = true;
  facts.target_mxfp4_weights = true;
  facts.drafter_mxfp4_weights = true;
  const auto unset = ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(unset) << unset.error();
  const auto& d = unset->fp4_activation_encoding;
  EXPECT_EQ(d.value, "mxfp8");
  EXPECT_EQ(d.source, SettingSource::kDerived);
  EXPECT_THAT(d.basis, testing::HasSubstr("target's MXFP4 weights' activations at MXFP8"));
  EXPECT_THAT(d.basis, testing::HasSubstr("drafter's at FP4 (W4A4)"));
  EXPECT_FALSE(Fp4Activations(d, /*drafter_stage=*/false, true, true));
  EXPECT_TRUE(Fp4Activations(d, /*drafter_stage=*/true, true, true));
  EXPECT_TRUE(Mxfp8Activations(d, /*drafter_stage=*/false, true, true));
  EXPECT_FALSE(Mxfp8Activations(d, /*drafter_stage=*/true, true, true));
  EXPECT_FALSE(Mxfp8Activations(d, false, /*fp4_weights=*/false, true));
  EXPECT_FALSE(Mxfp8Activations(d, false, true, /*fp4_device=*/false));
  // Without FP4 weights or FP4 tensor cores: never set (a no-op).
  EXPECT_FALSE(Fp4Activations(d, true, /*fp4_weights=*/false, true));
  EXPECT_FALSE(Fp4Activations(d, true, true, /*fp4_device=*/false));

  entry.overrides["fp4_activation_encoding"] = std::string("fp4");
  const auto lossy = ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(lossy) << lossy.error();
  const auto& f = lossy->fp4_activation_encoding;
  EXPECT_EQ(f.source, SettingSource::kOverride);
  EXPECT_TRUE(Fp4Activations(f, false, true, true));
  EXPECT_TRUE(Fp4Activations(f, true, true, true));
  EXPECT_FALSE(Fp4Activations(f, false, false, true));
  EXPECT_FALSE(Fp4Activations(f, false, true, false));
  EXPECT_FALSE(Mxfp8Activations(f, false, true, true));
  EXPECT_FALSE(Mxfp8Activations(f, true, true, true));

  entry.overrides["fp4_activation_encoding"] = std::string("q8_1");
  const auto exact = ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(exact) << exact.error();
  const auto& q = exact->fp4_activation_encoding;
  EXPECT_EQ(q.value, "q8_1");
  EXPECT_EQ(q.source, SettingSource::kOverride);
  EXPECT_THAT(q.basis, testing::HasSubstr("the drafter's included"));
  EXPECT_FALSE(Fp4Activations(q, false, true, true));
  EXPECT_FALSE(Fp4Activations(q, true, true, true));
  EXPECT_FALSE(Mxfp8Activations(q, false, true, true));
  EXPECT_FALSE(Mxfp8Activations(q, true, true, true));

  // An explicit "mxfp8" (G6a): every stage, the drafter's included, never
  // FP4; never set without FP4 weights or FP4 tensor cores.
  entry.overrides["fp4_activation_encoding"] = std::string("mxfp8");
  const auto mxfp8 = ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(mxfp8) << mxfp8.error();
  const auto& m = mxfp8->fp4_activation_encoding;
  EXPECT_EQ(m.value, "mxfp8");
  EXPECT_EQ(m.source, SettingSource::kOverride);
  EXPECT_THAT(m.basis, testing::HasSubstr("the drafter's included"));
  EXPECT_FALSE(Fp4Activations(m, false, true, true));
  EXPECT_FALSE(Fp4Activations(m, true, true, true));
  EXPECT_TRUE(Mxfp8Activations(m, false, true, true));
  EXPECT_TRUE(Mxfp8Activations(m, true, true, true));
  EXPECT_FALSE(Mxfp8Activations(m, false, /*fp4_weights=*/false, true));
  EXPECT_FALSE(Mxfp8Activations(m, false, true, /*fp4_device=*/false));

  // Plain serving runs no drafter: the report names the target alone.
  entry.overrides.erase("fp4_activation_encoding");
  const auto plain = ResolveSettings(entry, facts, nullptr, /*plain=*/true);
  ASSERT_TRUE(plain) << plain.error();
  EXPECT_THAT(plain->fp4_activation_encoding.basis, testing::Not(testing::HasSubstr("drafter")));

  // NVFP4 weights only: MXFP8 does not reach them (Mxfp8Activations is
  // never set there), and the report says so, unset and explicit.
  facts.target_mxfp4_weights = false;
  facts.drafter_mxfp4_weights = false;
  entry.overrides.erase("fp4_activation_encoding");
  const auto nvfp4 = ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(nvfp4) << nvfp4.error();
  EXPECT_THAT(nvfp4->fp4_activation_encoding.basis,
              testing::HasSubstr("the target's NVFP4 weights' activations at Q8_1"));
  EXPECT_THAT(nvfp4->fp4_activation_encoding.basis, testing::Not(testing::HasSubstr("at MXFP8")));
  entry.overrides["fp4_activation_encoding"] = std::string("mxfp8");
  const auto nvfp4_mxfp8 = ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(nvfp4_mxfp8) << nvfp4_mxfp8.error();
  EXPECT_THAT(nvfp4_mxfp8->fp4_activation_encoding.basis,
              testing::StartsWith("explicit, no effect: no served stage holds MXFP4 weights"));

  // No FP4 weights anywhere: the opt-in is accepted and reported as no effect.
  facts.target_fp4_weights = false;
  facts.drafter_fp4_weights = false;
  entry.overrides["fp4_activation_encoding"] = std::string("fp4");
  const auto none = ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(none) << none.error();
  EXPECT_EQ(none->fp4_activation_encoding.value, "fp4");
  EXPECT_THAT(none->fp4_activation_encoding.basis, testing::StartsWith("no effect"));
}

// A block-FP8 checkpoint's declared FP8 activations (FP8P): on by default
// where the target holds such weights; the alias's "bf16" keeps W8A16 and
// "fp8" spells the default; bad values and compositions are refused; the
// key has no effect (and the plan identity stays) without declared weights
// or on a device without the GB10's FP8 MMA. SealComponentSources takes
// exactly DeclaredFp8Inputs per stage.
TEST(ModelSettings, DeclaredFp8ActivationsAreTheDefaultAndTheAliasMayKeepW8A16) {
  auto entry = Model("shared");
  auto facts = Facts("gemma2");
  facts.target_spec = llmp::base::Sha256Digest{};
  facts.target_declared_fp8 = true;
  const auto unset = ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(unset) << unset.error();
  const auto& d = unset->fp8_activation_encoding;
  EXPECT_EQ(d.value, "fp8");
  EXPECT_EQ(d.source, SettingSource::kDerived);
  EXPECT_THAT(d.basis, testing::HasSubstr("declared FP8 activations (W8A8"));
  EXPECT_TRUE(DeclaredFp8Inputs(d, /*declared_fp8=*/true, /*fp8_device=*/true));
  EXPECT_FALSE(DeclaredFp8Inputs(d, false, true));  // no declared weights: no change
  EXPECT_FALSE(DeclaredFp8Inputs(d, true, false));  // no GB10 FP8 MMA: no change
  EXPECT_TRUE(std::ranges::any_of(unset->Lines(), [](const auto& line) {
    return line.key == "fp8_activation_encoding" && line.value == "\"fp8\"";
  }));

  entry.overrides["fp8_activation_encoding"] = std::string("fp8");
  const auto spelled = ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(spelled) << spelled.error();
  EXPECT_EQ(spelled->fp8_activation_encoding.source, SettingSource::kOverride);
  EXPECT_TRUE(DeclaredFp8Inputs(spelled->fp8_activation_encoding, true, true));

  entry.overrides["fp8_activation_encoding"] = std::string("bf16");
  const auto off = ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(off) << off.error();
  const auto& o = off->fp8_activation_encoding;
  EXPECT_EQ(o.value, "bf16");
  EXPECT_EQ(o.source, SettingSource::kOverride);
  EXPECT_THAT(o.basis, testing::HasSubstr("W8A16"));
  EXPECT_FALSE(DeclaredFp8Inputs(o, true, true));  // the product choice: tiles

  // No declared weights: accepted, reported as no effect.
  facts.target_declared_fp8 = false;
  const auto none = ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(none) << none.error();
  EXPECT_EQ(none->fp8_activation_encoding.value, "bf16");
  EXPECT_THAT(none->fp8_activation_encoding.basis, testing::StartsWith("no effect"));
  entry.overrides.erase("fp8_activation_encoding");
  const auto quiet = ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(quiet) << quiet.error();
  EXPECT_THAT(quiet->fp8_activation_encoding.basis, testing::Not(testing::StartsWith("no effect")));

  // Bad values and compositions are refused.
  for (const char* bad : {"q8_1", "fp4", "mxfp8", "FP8", ""}) {
    entry.overrides["fp8_activation_encoding"] = std::string(bad);
    EXPECT_FALSE(ResolveSettings(entry, facts, nullptr, false)) << bad;
  }
  auto image_entry = Model("image");
  image_entry.artifact.reset();
  image_entry.composition = std::string(64, 'c');
  ArtifactFacts image_facts;
  image_facts.composition = true;
  image_entry.overrides["fp8_activation_encoding"] = std::string("bf16");
  EXPECT_FALSE(ResolveSettings(image_entry, image_facts, nullptr, false));
}

TEST(ModelSettings, DrafterCompositionAdmitsQ80WithComposedSpec) {
  auto entry = Model("ds", true);
  entry.overrides["kv_cache_encoding"] = std::string("q8_0");
  auto facts = Facts("deepseek4", "dflash");
  facts.kv_cache_encoding = "q8_0";
  facts.target_spec = llmp::base::Sha256Digest{};
  (*facts.target_spec)[0] = 1;
  // Without composed_spec, drafter with Q8_0 fails.
  EXPECT_FALSE(ResolveSettings(entry, facts, nullptr, false));
  // With composed_spec, it succeeds.
  facts.composed_spec = llmp::base::Sha256Digest{};
  (*facts.composed_spec)[0] = 2;
  const auto composed = ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(composed) << composed.error();
  EXPECT_EQ(composed->kv_cache_encoding.value, "q8_0");
  EXPECT_EQ(composed->bound_spec, facts.composed_spec);
}

TEST(ModelSettings, Gemma4AssistantDrafterCompositionResolvesSettingsAndPlainMode) {
  auto entry = Model("gemma4_asst", true);
  auto facts = Facts("gemma4", "gemma4-assistant");
  facts.target_spec = llmp::base::Sha256Digest{};
  (*facts.target_spec)[0] = 42;
  facts.composed_spec = llmp::base::Sha256Digest{};
  (*facts.composed_spec)[0] = 84;

  const auto composed = ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(composed) << (composed ? "" : composed.error());
  EXPECT_TRUE(composed->speculation.value);
  EXPECT_EQ(composed->bound_spec, facts.composed_spec);
  EXPECT_EQ(composed->architecture, "gemma4");
  EXPECT_EQ(composed->drafter, true);

  // Plain mode disables speculation and uses target_spec.
  const auto plain = ResolveSettings(entry, facts, nullptr, true);
  ASSERT_TRUE(plain) << (plain ? "" : plain.error());
  EXPECT_FALSE(plain->speculation.value);
  EXPECT_EQ(plain->bound_spec, facts.target_spec);

  // Override speculation=false also selects target_spec.
  entry.overrides["speculation"] = false;
  const auto no_spec = ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(no_spec) << (no_spec ? "" : no_spec.error());
  EXPECT_FALSE(no_spec->speculation.value);
  EXPECT_EQ(no_spec->bound_spec, facts.target_spec);

  // When composed_spec is absent and error is set, resolution fails unless plain is requested.
  entry.overrides.erase("speculation");
  facts.composed_spec.reset();
  facts.composed_spec_error = "unqualified drafter";
  EXPECT_FALSE(ResolveSettings(entry, facts, nullptr, false));
  EXPECT_TRUE(ResolveSettings(entry, facts, nullptr, true));
}

TEST(ModelSettings, DflashCompositionResolvesSettingsAndCapabilities) {
  auto entry = Model("ds_dflash", true);
  auto facts = Facts("deepseek4", "dflash");
  facts.target_spec = llmp::base::Sha256Digest{};
  (*facts.target_spec)[0] = 11;
  facts.composed_spec = llmp::base::Sha256Digest{};
  (*facts.composed_spec)[0] = 22;

  const auto composed = ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(composed) << (composed ? "" : composed.error());
  EXPECT_TRUE(composed->speculation.value);
  EXPECT_EQ(composed->bound_spec, facts.composed_spec);
  EXPECT_EQ(composed->draft_rows.value, 3U);
  EXPECT_EQ(composed->wave_form.value, llmp::config::WaveForm::kAuto);

  // Plain mode selects target_spec and disables speculation.
  const auto plain = ResolveSettings(entry, facts, nullptr, true);
  ASSERT_TRUE(plain) << (plain ? "" : plain.error());
  EXPECT_FALSE(plain->speculation.value);
  EXPECT_EQ(plain->bound_spec, facts.target_spec);
}

TEST(ModelSettings, ApproximateYocoIsAnAliasOverride) {
  auto entry = Model("compact");
  EXPECT_EQ(Resolved(entry, Facts("deepseek4")).yoco_keep_rows.value, 0U);
  entry.overrides["yoco_keep_rows"] = std::int64_t{140};
  const auto resolved = Resolved(entry, Facts("deepseek4"));
  EXPECT_EQ(resolved.yoco_keep_rows.value, 140U);
  EXPECT_EQ(resolved.yoco_keep_rows.source, SettingSource::kOverride);
}

TEST(ModelSettings, FallbacksWhenTheArtifactSaysNothing) {
  const ModelSettings s = Resolved(Model("ds"), Facts("deepseek4"));
  EXPECT_EQ(s.context.value, 262144U);
  EXPECT_EQ(s.context.source, SettingSource::kFallback);
  EXPECT_FALSE(s.speculation.value);
  EXPECT_EQ(s.speculation.source, SettingSource::kDerived);  // no drafter
  EXPECT_EQ(s.prefill_chunk.value, llmp::runtime::RecipeOf("deepseek4")->prefill_rows);
  EXPECT_EQ(s.prefill_chunk.source, SettingSource::kFallback);
  EXPECT_EQ(s.max_slots.value, 4U);
  EXPECT_EQ(s.prefill_floor_tok_s.value, 100U);
  EXPECT_EQ(s.decode_floor_tok_s.value, 5U);
  EXPECT_EQ(s.recompute_ms_per_token.value, 1.4);
  EXPECT_EQ(s.temperature.value, 1.0);
  EXPECT_EQ(s.temperature.source, SettingSource::kFallback);
  EXPECT_EQ(s.top_k.value, 0U);
  EXPECT_EQ(s.draft_rows.value, 3U);
  EXPECT_EQ(s.wave_form.value, llmp::config::WaveForm::kAuto);
  // No family table: every width, from 1 to 8, is unmeasured (0) until
  // measured in service; the state its joined waves read is rounded as
  // Qwen3.8's.
  EXPECT_EQ(s.wave_costs.value, std::vector<double>(8, 0.0));
  EXPECT_THAT(s.wave_costs.basis, HasSubstr("measured in service, widths 1 to 8"));
  EXPECT_EQ(s.wave_read_align.value, 2048U);
  EXPECT_TRUE(s.wave_lanes.value);
  EXPECT_EQ(s.wave_costs_override_count, 0U);
  EXPECT_TRUE(s.ignored.empty());

  const ModelSettings q = Resolved(Model("q"), Facts("qwen4exp"));
  EXPECT_EQ(q.context.value, 262144U);
  EXPECT_EQ(q.prefill_chunk.value, llmp::runtime::RecipeOf("qwen4exp")->prefill_rows);
  EXPECT_EQ(q.draft_vocab.value, 65536U);
  EXPECT_EQ(q.depth_cost_ratio.value, 1.16);
  EXPECT_EQ(q.shared_wave_depth.value, 0U);
  EXPECT_EQ(q.draft_wave_max.value, 4U);
  EXPECT_EQ(q.wave_read_align.value, 2048U);
  EXPECT_FALSE(q.wave_lanes.value);
  // Qwen3.8 buckets decode attention reads to curb PlanKey proliferation.
  EXPECT_EQ(q.wave_read_buckets.value, 4U);
  EXPECT_EQ(q.wave_read_buckets.source, SettingSource::kFallback);
  auto bucketed = Model("q");
  bucketed.overrides["wave_read_buckets"] = std::int64_t{8};
  const ModelSettings b = Resolved(bucketed, Facts("qwen4exp"));
  EXPECT_EQ(b.wave_read_buckets.value, 8U);
  EXPECT_EQ(b.wave_read_buckets.source, SettingSource::kOverride);
}

TEST(ModelSettings, MuseUsesMappedPromptChunkBeforeQualification) {
  auto facts = Facts("muse-glimmer");
  facts.context_ceiling = 16384;
  facts.container = "safetensors";
  facts.source_architecture = "muse_glimmer";
  facts.target_spec = llmp::base::Sha256Digest{};
  auto entry = Model("muse");
  entry.overrides["max_slots"] = std::int64_t{4};
  EXPECT_EQ(Resolved(entry, facts).prefill_chunk.value, 2048U);
  EXPECT_TRUE(Resolved(entry, facts).prefill_chunk.basis.starts_with("mapped "));
  entry.overrides["prefill_chunk"] = std::int64_t{512};
  EXPECT_EQ(Resolved(entry, facts).prefill_chunk.value, 512U);
}

TEST(ModelSettings, GemmaCohortPreferencesDoNotManufactureOrRestrictPhysicalCapabilities) {
  for (const auto* architecture : {"gemma2", "gemma3", "gemma4"}) {
    SCOPED_TRACE(architecture);
    auto facts = Facts(architecture);
    facts.trained_context = 262144;
    facts.trained_context_from = "stored context";
    auto entry = Model("gemma");
    auto defaults = ResolveSettings(entry, facts, nullptr, false);
    ASSERT_TRUE(defaults);
    EXPECT_EQ(defaults->max_slots.value, 4U);
    EXPECT_FALSE(defaults->speculation.value);
    for (const auto owners : {1, 3, 4, 8, 16}) {
      entry.overrides["max_slots"] = std::int64_t{owners};
      entry.overrides["prefill_chunk"] = std::int64_t{256};
      auto settings = ResolveSettings(entry, facts, nullptr, false);
      ASSERT_TRUE(settings);
      EXPECT_EQ(settings->max_slots.value, static_cast<std::uint32_t>(owners));
      EXPECT_EQ(settings->prefill_chunk.value, 256U);
      // The real source, state and paid backend admission still decide
      // whether this requested geometry is executable.
    }
    entry.overrides["max_slots"] = std::int64_t{17};
    EXPECT_FALSE(ResolveSettings(entry, facts, nullptr, false));
    entry = Model("gemma");
    Calibration calibration;
    calibration.max_slots = 4;
    EXPECT_TRUE(ResolveSettings(entry, facts, &calibration, false));
    entry.overrides["context"] = std::int64_t{262145};
    EXPECT_FALSE(ResolveSettings(entry, facts, nullptr, false));
  }
}

TEST(ModelSettings, PinnedGemma23ServingEnvelopesKeepTheFourOwnerDefault) {
  for (const auto& [architecture, name, context] :
       {std::tuple{"gemma2", "gemma-2-2b-it-q8_0", 8192U},
        std::tuple{"gemma3", "gemma-3-4b-it-qat-q4_0", 4096U}}) {
    auto facts = Facts(architecture);
    facts.approval = llmp::runtime::FindApprovalNamed(name);
    ASSERT_NE(facts.approval, nullptr);
    auto entry = Model("gemma");
    entry.overrides["context"] = std::int64_t{context};
    auto settings = ResolveSettings(entry, facts, nullptr, false);
    ASSERT_TRUE(settings);
    EXPECT_EQ(settings->max_slots.value, 4U);
    // This is a serving geometry/default. Numerical transformation authority
    // remains a separate immutable per-source/component/shape qualification.
    EXPECT_FALSE(settings->speculation.value);
  }
}

TEST(ModelSettings, OptionalRecipesCannotVetoAStoredDrafter) {
  for (const auto* architecture : {"gemma2", "gemma3", "unregistered-target"}) {
    auto facts = Facts(architecture, "unregistered-drafter");
    facts.context_ceiling = 4096;
    facts.target_spec = llmp::base::Sha256Digest{};
    facts.composed_spec = llmp::base::Sha256Digest{};
    const auto drafted = ResolveSettings(Model("generic", true), facts, nullptr, false);
    ASSERT_TRUE(drafted) << drafted.error();
    EXPECT_TRUE(drafted->speculation.value);
    facts.composed_spec.reset();
    facts.composed_spec_error = "invalid stored drafter";
    EXPECT_FALSE(ResolveSettings(Model("generic", true), facts, nullptr, false));
    auto entry = Model("generic");
    entry.overrides["speculation"] = true;
    const auto plain = ResolveSettings(entry, facts, nullptr, false);
    ASSERT_TRUE(plain) << plain.error();
    EXPECT_FALSE(plain->speculation.value);
  }
}

TEST(ModelSettings, ReportsTheSelectedDraftHeadsPhysicalLimit) {
  ArtifactFacts facts = Facts("qwen4exp", "qwen4exp-mtp");
  facts.drafter_selected_rows = 47172;
  const ModelSettings fallback = Resolved(Model("q", true), facts);
  EXPECT_EQ(fallback.draft_vocab.value, 47172U);
  EXPECT_EQ(fallback.draft_vocab.source, SettingSource::kDerived);
  EXPECT_THAT(fallback.draft_vocab.basis, HasSubstr("65536 requested"));
  EXPECT_THAT(fallback.draft_vocab.basis, HasSubstr("47172 rows"));
  for (const std::uint32_t asked : {0U, 32768U, 65536U}) {
    ModelEntry owner = Model("q", true);
    owner.overrides["draft_vocab"] = static_cast<std::int64_t>(asked);
    const ModelSettings result = Resolved(owner, facts);
    EXPECT_EQ(result.draft_vocab.value, asked == 32768U ? asked : 47172U);
    EXPECT_EQ(result.draft_vocab.source, SettingSource::kOverride);
  }
  ModelEntry oversized = Model("q", true);
  oversized.overrides["draft_vocab"] = std::int64_t{4194304};
  EXPECT_EQ(Resolved(oversized, facts).draft_vocab.value, 47172U);
  const ModelSettings prefix = Resolved(Model("q", true), Facts("qwen4exp", "qwen4exp-mtp"));
  EXPECT_EQ(prefix.draft_vocab.value, 65536U);
  EXPECT_EQ(prefix.draft_vocab.source, SettingSource::kFallback);
  const ModelSettings plain = Resolved(Model("q", true), facts, nullptr, true);
  EXPECT_FALSE(plain.speculation.value);
  EXPECT_EQ(plain.draft_vocab.value, 65536U);
}

TEST(ModelSettings, ZeroDraftVocabularyWithoutSelectedHeadBindsTheFullVocabulary) {
  auto facts = Facts("qwen4exp", "qwen4exp_mtp");
  facts.composed_draft_vocab = facts.vocabulary;
  facts.target_spec = llmp::base::Sha256Digest{};
  facts.composed_spec = llmp::base::Sha256Digest{};
  auto entry = Model("full", true);
  entry.overrides["draft_vocab"] = std::int64_t{0};
  const auto settings = ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(settings) << (settings ? "" : settings.error());
  EXPECT_EQ(settings->draft_vocab.value, 0U);
  EXPECT_EQ(settings->bound_spec, facts.composed_spec);
}

TEST(ModelSettings, ActualPrefixHeadBoundsDefaultAndExplicitVocabulary) {
  for (const auto requested : {0U, 32U, 64U, 128U}) {
    auto facts = Facts("unknown-target", "unknown-drafter");
    facts.drafter_mtp = true;
    facts.context_ceiling = 4096;
    facts.vocabulary = 128;
    facts.drafter_head_rows = 64;
    facts.composed_draft_vocab = requested == 0 ? 64U : std::min(requested, 64U);
    facts.target_spec = llmp::base::Sha256Digest{};
    facts.composed_spec = llmp::base::Sha256Digest{};
    auto entry = Model("prefix", true);
    entry.overrides["draft_vocab"] = std::int64_t{requested};
    const auto settings = ResolveSettings(entry, facts, nullptr, false);
    ASSERT_TRUE(settings) << settings.error();
    EXPECT_EQ(settings->draft_vocab.value, *facts.composed_draft_vocab);
    facts.composed_draft_vocab = 17;
    EXPECT_FALSE(ResolveSettings(entry, facts, nullptr, false));
  }
}

TEST(ModelSettings, DraftDepthUsesStoredSourceAndRepresentableExecutionBounds) {
  auto facts = Facts("unknown-target", "unknown-drafter");
  facts.context_ceiling = 4096;
  facts.target_spec = llmp::base::Sha256Digest{};
  facts.composed_spec = llmp::base::Sha256Digest{};
  auto entry = Model("generic", true);
  for (const auto depth : {17U, UINT32_MAX - 1}) {
    entry.overrides["draft_rows"] = std::int64_t{depth};
    const auto settings = ResolveSettings(entry, facts, nullptr, false);
    ASSERT_TRUE(settings) << settings.error();
    EXPECT_EQ(settings->draft_rows.value, depth);
  }
  entry.overrides["draft_rows"] = std::int64_t{UINT32_MAX};
  EXPECT_FALSE(ResolveSettings(entry, facts, nullptr, false));
  entry.overrides["draft_rows"] = std::int64_t{17};
  facts.drafter_block = 16;
  EXPECT_FALSE(ResolveSettings(entry, facts, nullptr, false));
}

TEST(ModelSettings, HistoryRowsNeedAQualifiedVerifyAndAreIgnoredWithADrafter) {
  // Qualified LLM recipes default to 15 history rows across all 4 qualified
  // containers (gguf, safetensors, exl3, mlx) and all head sizes; an explicit
  // 0 turns it off; unqualified pipelines/components refuse it.
  auto entry = Model("generic");
  const auto dense = [](const char* arch) {
    auto facts = Facts(arch);
    facts.context_ceiling = 8192;
    facts.container = "gguf";
    facts.attention_head_dims = {64};
    return facts;
  };
  for (bool plain : {false, true}) {
    auto disabled = entry;
    if (!plain) disabled.overrides["speculation"] = false;
    const auto off = ResolveSettings(disabled, dense("llama"), nullptr, plain);
    ASSERT_TRUE(off) << off.error();
    EXPECT_EQ(off->history_rows.value, 0U);
    EXPECT_EQ(off->speculation.source, SettingSource::kOverride);
    disabled.overrides["history_rows"] = std::int64_t{7};
    const auto conflict = ResolveSettings(disabled, dense("llama"), nullptr, plain);
    ASSERT_TRUE(conflict) << conflict.error();
    EXPECT_EQ(conflict->history_rows.value, 0U);
    EXPECT_THAT(conflict->ignored, ::testing::Contains("history_rows (speculation disabled)"));
  }
  // Any head size on a qualified mapping gets default history_rows = 15.
  for (const std::vector<std::uint32_t>& heads :
       std::array<std::vector<std::uint32_t>, 3>{{{64}, {128}, {64, 128}}}) {
    auto wide = dense("llama");
    wide.attention_head_dims = heads;
    const auto unasked = ResolveSettings(entry, wide, nullptr, false);
    ASSERT_TRUE(unasked) << unasked.error();
    EXPECT_EQ(unasked->history_rows.value, 15U);
  }
  // All 4 qualified containers default to 15; an unknown/empty container stays off.
  for (const char* container : {"gguf", "safetensors", "exl3", "mlx"}) {
    auto facts = dense("qwen2");
    facts.container = container;
    const auto qualified = ResolveSettings(entry, facts, nullptr, false);
    ASSERT_TRUE(qualified) << container << ": " << qualified.error();
    EXPECT_EQ(qualified->history_rows.value, 15U) << container;
    EXPECT_NE(qualified->history_rows.source, SettingSource::kOverride) << container;
  }
  {
    auto unknown_container = dense("qwen2");
    unknown_container.container = "unknown";
    const auto off_container = ResolveSettings(entry, unknown_container, nullptr, false);
    ASSERT_TRUE(off_container) << off_container.error();
    EXPECT_EQ(off_container->history_rows.value, 0U);
  }
  for (const char* arch : {"llama", "qwen2", "gemma2", "deepseek4", "qwen4exp", "qwen35",
                           "inkling2_loop", "nemotron_h", "mistral"}) {
    auto facts = dense(arch);
    if (std::string_view(arch) == "inkling2_loop") facts.container = "safetensors";
    const auto by_default = ResolveSettings(entry, facts, nullptr, false);
    ASSERT_TRUE(by_default) << arch << ": " << by_default.error();
    EXPECT_EQ(by_default->history_rows.value, 15U) << arch;
    EXPECT_NE(by_default->history_rows.source, SettingSource::kOverride) << arch;
  }
  // Empty container (synthetic facts without a container) stays off by default.
  const auto off = ResolveSettings(Model("ds"), Facts("deepseek4"), nullptr, false);
  ASSERT_TRUE(off) << off.error();
  EXPECT_EQ(off->history_rows.value, 0U);
  entry.overrides["history_rows"] = std::int64_t{0};
  const auto zero = ResolveSettings(entry, dense("llama"), nullptr, false);
  ASSERT_TRUE(zero) << zero.error();
  EXPECT_EQ(zero->history_rows.value, 0U);
  // An ask is taken on a qualified recipe.
  entry.overrides["history_rows"] = std::int64_t{3};
  for (const char* arch : {"llama", "qwen2", "gemma2", "deepseek4", "qwen4exp"}) {
    const auto on = ResolveSettings(entry, dense(arch), nullptr, false);
    ASSERT_TRUE(on) << arch << ": " << on.error();
    EXPECT_EQ(on->history_rows.value, 3U) << arch;
    EXPECT_EQ(on->history_rows.source, SettingSource::kOverride) << arch;
  }
  // Non-LLM pipelines (e.g. embedding) refuse history_rows by name.
  {
    auto embed = Facts("embedding_gemma2");
    embed.pipeline = llmp::spec::PipelineKind::kEmbedding;
    embed.container = "safetensors";
    embed.context_ceiling = 2048;
    const auto embed_default = ResolveSettings(Model("embed"), embed, nullptr, false);
    ASSERT_TRUE(embed_default) << embed_default.error();
    EXPECT_EQ(embed_default->history_rows.value, 0U);
    entry.overrides["history_rows"] = std::int64_t{7};
    const auto refused = ResolveSettings(entry, embed, nullptr, false);
    ASSERT_FALSE(refused);
    EXPECT_THAT(refused.error(), HasSubstr("history_rows needs a qualified multi-row verify"));
    EXPECT_THAT(refused.error(), HasSubstr("embedding_gemma2"));
  }
  // With a drafter, multi-row verify is already proven on the model: history_rows
  // defaults to 15 on dense (7 on MoE) in hybrid mode and honors explicit overrides.
  auto with_drafter = Model("generic", true);
  const auto hybrid_default =
      ResolveSettings(with_drafter, Facts("deepseek4", "dflash"), nullptr, false);
  ASSERT_TRUE(hybrid_default) << hybrid_default.error();
  EXPECT_EQ(hybrid_default->history_rows.value, 15U);
  EXPECT_NE(hybrid_default->history_rows.source, SettingSource::kOverride);
  EXPECT_THAT(hybrid_default->ignored,
              ::testing::Not(::testing::Contains("history_rows (has a drafter)")));
  with_drafter.overrides["history_rows"] = std::int64_t{5};
  const auto hybrid_custom =
      ResolveSettings(with_drafter, Facts("deepseek4", "dflash"), nullptr, false);
  ASSERT_TRUE(hybrid_custom) << hybrid_custom.error();
  EXPECT_EQ(hybrid_custom->history_rows.value, 5U);
  EXPECT_EQ(hybrid_custom->history_rows.source, SettingSource::kOverride);
  EXPECT_TRUE(hybrid_custom->ignored.empty());
  with_drafter.overrides["history_rows"] = std::int64_t{0};
  const auto hybrid_off =
      ResolveSettings(with_drafter, Facts("deepseek4", "dflash"), nullptr, false);
  ASSERT_TRUE(hybrid_off) << hybrid_off.error();
  EXPECT_EQ(hybrid_off->history_rows.value, 0U);
}

// Gemma 3 and Gemma 4 multi-row verify is qualified across all 4 containers
// (GGUF, safetensors, EXL3, MLX), all head sizes, and Gemma 4 E2B/E4B
// (kv_layer + side.per_layer, verified post-X3 on Gemma-4-E4B-it).
TEST(ModelSettings, GemmaHistoryRowsAreQualifiedAndOnByDefaultAcrossFormats) {
  struct Case {
    const char* arch;
    std::vector<std::uint32_t> heads;
    std::vector<std::uint32_t> other_heads;
  };
  const std::array<Case, 2> cases{{{"gemma3", {256}, {128}}, {"gemma4", {256, 512}, {256, 1024}}}};
  for (const auto& c : cases) {
    SCOPED_TRACE(c.arch);
    auto entry = Model("gemma");
    auto facts = Facts(c.arch);
    facts.container = "gguf";
    facts.attention_head_dims = c.heads;
    const auto by_default = ResolveSettings(entry, facts, nullptr, false);
    ASSERT_TRUE(by_default) << by_default.error();
    EXPECT_EQ(by_default->history_rows.value, 15U);
    EXPECT_TRUE(by_default->exact_verify_qualified);
    auto off = entry;
    off.overrides["history_rows"] = std::int64_t{0};
    const auto zero = ResolveSettings(off, facts, nullptr, false);
    ASSERT_TRUE(zero) << zero.error();
    EXPECT_EQ(zero->history_rows.value, 0U);
    for (const char* container : {"safetensors", "exl3", "mlx"}) {
      auto other = facts;
      other.container = container;
      const auto resolved = ResolveSettings(entry, other, nullptr, false);
      ASSERT_TRUE(resolved) << container << ": " << resolved.error();
      EXPECT_EQ(resolved->history_rows.value, 15U) << container;
      EXPECT_FALSE(resolved->exact_verify_qualified) << container;
    }
    auto wide = facts;
    wide.attention_head_dims = c.other_heads;
    const auto unasked = ResolveSettings(entry, wide, nullptr, false);
    ASSERT_TRUE(unasked) << unasked.error();
    EXPECT_EQ(unasked->history_rows.value, 15U);
    EXPECT_FALSE(unasked->exact_verify_qualified);
  }
  // Gemma 4 E2B/E4B (per-layer side inputs + kv_layer): multi-row verify is
  // qualified (default 15), while D-092 exact_verify remains unproved (false).
  {
    auto e4b = Facts("gemma4");
    e4b.container = "safetensors";
    e4b.attention_head_dims = {256, 512};
    e4b.unproved_exact_verify_components = true;
    const auto resolved = ResolveSettings(Model("gemma-e4b"), e4b, nullptr, false);
    ASSERT_TRUE(resolved) << resolved.error();
    EXPECT_EQ(resolved->history_rows.value, 15U);
    EXPECT_FALSE(resolved->exact_verify_qualified);
  }
  // Unqualified verify components still stay off by default and are refused when asked.
  auto facts = Facts("gemma4");
  facts.container = "gguf";
  facts.attention_head_dims = {256, 512};
  facts.unqualified_verify_components = true;
  const auto small = ResolveSettings(Model("gemma"), facts, nullptr, false);
  ASSERT_TRUE(small) << small.error();
  EXPECT_EQ(small->history_rows.value, 0U);
  auto asked = Model("gemma");
  asked.overrides["history_rows"] = std::int64_t{7};
  const auto refused = ResolveSettings(asked, facts, nullptr, false);
  ASSERT_FALSE(refused);
  EXPECT_THAT(refused.error(), HasSubstr("history_rows needs a qualified multi-row verify"));
}

// An unqualified verify refuses an explicit history_rows unless the server's
// measurement diagnostic is set; the diagnostic never turns it on by default.
TEST(ModelSettings, AnUnqualifiedVerifyTakesHistoryRowsOnlyUnderTheMeasurementDiagnostic) {
  auto entry = Model("gemma");
  auto facts = Facts("gemma4");
  facts.container = "gguf";
  facts.attention_head_dims = {256, 512};
  facts.unqualified_verify_components = true;
  auto asked = entry;
  asked.overrides["history_rows"] = std::int64_t{7};
  const auto refused = ResolveSettings(asked, facts, nullptr, false);
  ASSERT_FALSE(refused);
  EXPECT_THAT(refused.error(), HasSubstr("history_rows needs a qualified multi-row verify"));
  facts.diagnostic_unqualified_verify = true;
  const auto unasked = ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(unasked) << unasked.error();
  EXPECT_EQ(unasked->history_rows.value, 0U);
  const auto measured = ResolveSettings(asked, facts, nullptr, false);
  ASSERT_TRUE(measured) << measured.error();
  EXPECT_EQ(measured->history_rows.value, 7U);
  EXPECT_THAT(measured->history_rows.basis, HasSubstr("diagnostic"));
}

TEST(ModelSettings, DraftVocabularyIdentityRequiresFactsForTheSameOverride) {
  auto facts = Facts("qwen4exp", "qwen4exp_mtp");
  facts.drafter_selected_rows = 47172;
  facts.composed_draft_vocab = 32768;
  facts.target_spec = llmp::base::Sha256Digest{};
  facts.composed_spec = llmp::base::Sha256Digest{};
  auto entry = Model("narrow", true);
  entry.overrides["draft_vocab"] = std::int64_t{32768};
  const auto resolved = ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(resolved) << (resolved ? "" : resolved.error());
  EXPECT_EQ(resolved->draft_vocab.value, 32768U);
  entry.overrides["draft_vocab"] = std::int64_t{16384};
  EXPECT_FALSE(ResolveSettings(entry, facts, nullptr, false));
  EXPECT_TRUE(ResolveSettings(entry, facts, nullptr, true));
}

TEST(ModelSettings, OwnerCanDisableConcurrentWaveLanes) {
  ModelEntry entry = Model("q");
  entry.overrides["wave_lanes"] = false;
  const ModelSettings q = Resolved(entry, Facts("qwen4exp"));
  EXPECT_FALSE(q.wave_lanes.value);
  EXPECT_EQ(q.wave_lanes.source, SettingSource::kOverride);
  EXPECT_THAT(q.Summary(), HasSubstr("wave_lanes=false (override)"));
}

TEST(ModelSettings, ExactVerifyIsOffByDefaultAndRefusedWhereUnproved) {
  const auto gemma = [](const char* arch) {
    auto facts = Facts(arch);
    facts.container = "gguf";
    facts.attention_head_dims = {256};
    return facts;
  };
  ModelEntry entry = Model("g");
  const ModelSettings off = Resolved(entry, gemma("gemma3"));
  EXPECT_FALSE(off.exact_verify.value);
  entry.overrides["exact_verify"] = true;
  // Proved on Gemma 3/4 GGUF stores, with history copies at their default 7.
  for (const char* arch : {"gemma3", "gemma4"}) {
    const ModelSettings on = Resolved(entry, gemma(arch));
    EXPECT_TRUE(on.exact_verify.value) << arch;
    EXPECT_EQ(on.exact_verify.source, SettingSource::kOverride) << arch;
  }
  // Another container or family is refused by name.
  for (const char* container : {"exl3", "safetensors", "mlx"}) {
    auto other_c = gemma("gemma3");
    other_c.container = container;
    const auto other = ResolveSettings(entry, other_c, nullptr, false);
    ASSERT_FALSE(other) << container;
    EXPECT_THAT(other.error(), HasSubstr("exact_verify is qualified only")) << container;
  }
  for (const char* arch : {"gemma2", "deepseek4", "qwen4exp"}) {
    const auto refused = ResolveSettings(entry, Facts(arch), nullptr, false);
    ASSERT_FALSE(refused) << arch;
    EXPECT_THAT(refused.error(), HasSubstr("exact_verify is qualified only")) << arch;
  }
  // So is a Gemma 4 with per-layer side inputs (E2B/E4B) or another head size.
  auto side = gemma("gemma4");
  side.unproved_exact_verify_components = true;
  EXPECT_FALSE(ResolveSettings(entry, side, nullptr, false));
  auto wide = gemma("gemma3");
  wide.attention_head_dims = {128};
  EXPECT_FALSE(ResolveSettings(entry, wide, nullptr, false));
  // Without speculation it would do nothing; past 8 verify rows its products cannot.
  entry.overrides["history_rows"] = std::int64_t{0};
  const auto idle = ResolveSettings(entry, gemma("gemma3"), nullptr, false);
  ASSERT_FALSE(idle);
  EXPECT_THAT(idle.error(), HasSubstr("needs speculation"));
  entry.overrides["history_rows"] = std::int64_t{8};
  const auto nine = ResolveSettings(entry, gemma("gemma3"), nullptr, false);
  ASSERT_FALSE(nine);
  EXPECT_THAT(nine.error(), HasSubstr("at most 8 verify rows"));
}

TEST(ModelSettings, DenseVsMoeAndExactVerifyHistoryRowsDefaults) {
  auto dense_facts = Facts("gemma4");
  dense_facts.container = "gguf";
  dense_facts.attention_head_dims = {256, 512};
  dense_facts.has_moe = false;

  // Dense drafterless qualified GGUF defaults to kDefaultDenseHistoryRows (15).
  {
    const auto res = ResolveSettings(Model("g4-dense"), dense_facts, nullptr, false);
    ASSERT_TRUE(res) << res.error();
    EXPECT_EQ(res->history_rows.value, llmp::runtime::kDefaultDenseHistoryRows);
    EXPECT_EQ(res->history_rows.value, 15U);
  }
  // MoE (has_moe = true) drafterless qualified GGUF also defaults to 15 (guarded in decoding).
  {
    auto moe_facts = dense_facts;
    moe_facts.has_moe = true;
    const auto res = ResolveSettings(Model("g4-moe"), moe_facts, nullptr, false);
    ASSERT_TRUE(res) << res.error();
    EXPECT_EQ(res->history_rows.value, llmp::runtime::kDefaultDenseHistoryRows);
    EXPECT_EQ(res->history_rows.value, 15U);
  }
  // MoE via prefill_geometry.experts > 1 also defaults to 15.
  {
    auto moe_geom = dense_facts;
    moe_geom.prefill_geometry.valid = true;
    moe_geom.prefill_geometry.experts = 16;
    const auto res = ResolveSettings(Model("g4-moe-geom"), moe_geom, nullptr, false);
    ASSERT_TRUE(res) << res.error();
    EXPECT_EQ(res->history_rows.value, llmp::runtime::kDefaultDenseHistoryRows);
  }
  // Dense with exact_verify = true stays at 7 (within kExactVerifyRows = 8).
  {
    auto exact_entry = Model("g4-exact");
    exact_entry.overrides["exact_verify"] = true;
    const auto res = ResolveSettings(exact_entry, dense_facts, nullptr, false);
    ASSERT_TRUE(res) << res.error();
    EXPECT_TRUE(res->exact_verify.value);
    EXPECT_EQ(res->history_rows.value, llmp::runtime::kDefaultHistoryRows);
  }
  // Hybrid with drafter: both dense and MoE default to 15 when !exact_verify.
  {
    auto hybrid_entry = Model("hybrid", true);
    auto dense_hybrid = Facts("deepseek4", "dflash");
    dense_hybrid.has_moe = false;
    const auto res_dense = ResolveSettings(hybrid_entry, dense_hybrid, nullptr, false);
    ASSERT_TRUE(res_dense) << res_dense.error();
    EXPECT_EQ(res_dense->history_rows.value, llmp::runtime::kDefaultDenseHistoryRows);

    auto moe_hybrid = dense_hybrid;
    moe_hybrid.has_moe = true;
    const auto res_moe = ResolveSettings(hybrid_entry, moe_hybrid, nullptr, false);
    ASSERT_TRUE(res_moe) << res_moe.error();
    EXPECT_EQ(res_moe->history_rows.value, llmp::runtime::kDefaultDenseHistoryRows);
  }
}

// An approved checkpoint's envelope is its default (D-119), not a bound: a
// configuration that names no slots resolves within it, the basis saying
// so; one that names more owners or a wider context than it qualified is
// served, with a warning, never refused at setup for it. A pinned
// checkpoint is no more restricted than an unpinned re-quant.
TEST(ModelSettings, AnApprovedEnvelopeIsADefaultAnOverridePassesWithAWarning) {
  const llmp::runtime::Approval approval{
      .name = "test", .label = "Test", .max_context = 131072, .max_slots = 2};
  const llmp::runtime::Approval wide{.name = "wide",
                                     .label = "Wide",
                                     .max_context = 262144,
                                     .max_slots = 8,
                                     .wide_context = 65536};
  auto facts = Facts("qwen4exp");
  facts.approval = &approval;
  const ModelSettings defaults = Resolved(Model("q"), facts);
  EXPECT_EQ(defaults.max_slots.value, 2U);
  EXPECT_EQ(defaults.max_slots.source, SettingSource::kDerived);
  EXPECT_THAT(defaults.max_slots.basis, HasSubstr("approved Test envelope"));
  EXPECT_LE(defaults.context.value, 131072U);
  EXPECT_TRUE(defaults.warnings.empty());
  auto entry = Model("q");
  entry.overrides["max_slots"] = std::int64_t{6};
  entry.overrides["context"] = std::int64_t{200000};
  const ModelSettings past = Resolved(entry, facts);
  EXPECT_EQ(past.max_slots.value, 6U);
  EXPECT_EQ(past.context.value, 200000U);
  ASSERT_EQ(past.warnings.size(), 2U);
  EXPECT_THAT(past.warnings[0], HasSubstr("context 200000 is past the approved Test envelope"));
  EXPECT_THAT(past.warnings[1], HasSubstr("max_slots 6 is past the approved Test envelope"));
  // The same without an approval: no warning, the same values.
  facts.approval = nullptr;
  const ModelSettings unpinned = Resolved(entry, facts);
  EXPECT_EQ(unpinned.max_slots.value, 6U);
  EXPECT_TRUE(unpinned.warnings.empty());
  // Above a wide context, one owner by default.
  facts.approval = &wide;
  entry.overrides.erase("max_slots");
  entry.overrides["context"] = std::int64_t{100000};
  const ModelSettings alone = Resolved(entry, facts);
  EXPECT_EQ(alone.max_slots.value, 1U);
  EXPECT_THAT(alone.max_slots.basis, HasSubstr("one owner above 65536"));
  EXPECT_TRUE(alone.warnings.empty());
}

TEST(ModelSettings, UnpinnedGemma3ClampsMaxSlotsToOneAboveWideContext) {
  auto facts = Facts("gemma3");
  facts.approval = nullptr;
  auto entry = Model("gemma3-unpinned");
  entry.overrides["context"] = std::int64_t{8192};
  const ModelSettings settings = Resolved(entry, facts);
  EXPECT_EQ(settings.context.value, 8192U);
  EXPECT_EQ(settings.max_slots.value, 1U);
  EXPECT_EQ(settings.max_slots.source, SettingSource::kDerived);
  EXPECT_THAT(settings.max_slots.basis, HasSubstr("Gemma3 recipe's one owner above 4096 tokens"));
}

// Gemma 2 and 3 use the engine's default prefill chunk (4,096 rows), not the
// retired runner's 128; Gemma 3 drops to 2,048 above 32,768 tokens.
TEST(ModelSettings, Gemma2And3UseEngineDefaultPrefillRows) {
  for (const auto* architecture : {"gemma2", "gemma3"}) {
    SCOPED_TRACE(architecture);
    auto facts = Facts(architecture);
    facts.trained_context = 8192;
    facts.trained_context_from = "stored context";
    const auto s = Resolved(Model("gemma"), facts);
    EXPECT_EQ(s.prefill_chunk.value, 4096U);
    EXPECT_EQ(s.prefill_chunk.source, SettingSource::kFallback);
    EXPECT_THAT(s.prefill_chunk.basis, HasSubstr("the engine's default"));
  }
  auto deep_facts = Facts("gemma3");
  deep_facts.context_ceiling = 131072;
  deep_facts.trained_context = 131072;
  deep_facts.trained_context_from = "stored context";
  auto entry = Model("gemma3-deep");
  entry.overrides["context"] = std::int64_t{65536};
  const auto deep = Resolved(entry, deep_facts);
  EXPECT_EQ(deep.prefill_chunk.value, 2048U);
}

TEST(ModelSettings, GemmaDefaultsKeepAnUncalibratedFourOwnerPreference) {
  auto entry = Model("gemma");
  auto facts = Facts("gemma4");
  facts.trained_context = 262144;
  facts.trained_context_from = "gemma4.context_length";
  const auto s = Resolved(entry, facts);
  EXPECT_EQ(s.context.value, 262144U);
  EXPECT_EQ(s.max_slots.value, 4U);
  // Outside a qualified envelope: the engine's measured default (D2f-2d).
  EXPECT_EQ(s.prefill_chunk.value, 4096U);
  EXPECT_EQ(s.prefill_chunk.source, SettingSource::kFallback);
  EXPECT_THAT(s.max_slots.basis, HasSubstr("uncalibrated"));
  EXPECT_THAT(s.prefill_chunk.basis, HasSubstr("the engine's default"));
  EXPECT_THAT(s.recompute_ms_per_token.basis, HasSubstr("uncalibrated"));
  EXPECT_FALSE(s.speculation.value);
  for (const auto owners : {1, 2, 4, 8, 16}) {
    entry.overrides["max_slots"] = std::int64_t{owners};
    const auto chosen = Resolved(entry, facts);
    EXPECT_EQ(chosen.max_slots.value, static_cast<std::uint32_t>(owners));
  }
  entry.overrides["max_slots"] = std::int64_t{17};
  EXPECT_FALSE(ResolveSettings(entry, facts, nullptr, false));
  entry.overrides["max_slots"] = std::int64_t{12};
  entry.overrides["prefill_chunk"] = std::int64_t{4};
  EXPECT_TRUE(ResolveSettings(entry, facts, nullptr, false));
  entry.overrides["prefill_chunk"] = std::int64_t{4096};
  EXPECT_EQ(Resolved(entry, facts).prefill_chunk.value, 4096U);
  entry.overrides["context"] = std::int64_t{262145};
  EXPECT_FALSE(ResolveSettings(entry, facts, nullptr, false));
  // Gemma 4 drafts with its assistant; without one, speculation is ignored.
  const auto drafted = Resolved(Model("gemma", true), Facts("gemma4", "gemma4-assistant"));
  EXPECT_TRUE(drafted.speculation.value);
  EXPECT_THAT(drafted.speculation.basis, HasSubstr("gemma4-assistant"));
  entry = Model("gemma");
  entry.overrides["speculation"] = true;
  EXPECT_FALSE(Resolved(entry, facts).speculation.value);
  // With no configured companion, speculation stays disabled for every target.
  for (const char* arch : {"gemma2", "gemma3"})
    EXPECT_FALSE(Resolved(entry, Facts(arch)).speculation.value) << arch;
}

TEST(ModelSettings, Gemma31ProductionDefaultIsBoundedAndProfileSpecific) {
  auto entry = Model("gemma");
  entry.overrides["context"] = std::int64_t{8192};
  entry.overrides["prefill_chunk"] = std::int64_t{1024};
  entry.overrides["max_slots"] = std::int64_t{4};
  auto facts = Facts("gemma4");
  facts.approval = llmp::runtime::FindApprovalNamed("gemma-4-31b-it-ud-q4_k_xl");
  auto candidate = ResolveSettings(entry, facts, nullptr, true);
  ASSERT_TRUE(candidate);
  EXPECT_EQ(candidate->prefill_chunk.value, 1024U);
  EXPECT_EQ(candidate->max_slots.value, 4U);
  EXPECT_FALSE(candidate->speculation.value);
  entry.overrides["context"] = std::int64_t{8193};
  auto larger_context = ResolveSettings(entry, facts, nullptr, true);
  ASSERT_TRUE(larger_context);
  EXPECT_EQ(larger_context->prefill_chunk.value, 1024U);
  entry.overrides["context"] = std::int64_t{8192};
  entry.overrides["max_slots"] = std::int64_t{5};
  auto larger_cohort = ResolveSettings(entry, facts, nullptr, true);
  ASSERT_TRUE(larger_cohort);
  EXPECT_EQ(larger_cohort->prefill_chunk.value, 1024U);
  entry.overrides["max_slots"] = std::int64_t{4};
  facts.approval = llmp::runtime::FindApprovalNamed("gemma-4-26b-a4b-it-ud-q4_k_m");
  auto profile26 = ResolveSettings(entry, facts, nullptr, true);
  ASSERT_TRUE(profile26);
  EXPECT_EQ(profile26->prefill_chunk.value, 1024U);
  facts.approval = nullptr;
  auto unknown = ResolveSettings(entry, facts, nullptr, true);
  ASSERT_TRUE(unknown);
  EXPECT_EQ(unknown->prefill_chunk.value, 1024U);
}

// A default configuration resolves within its approval: Gemma 4's joined
// recipes stop at 8,192 tokens and four owners (its owners-alone route,
// to 262,144 tokens and twelve owners, is an explicit opt-in), so its
// default context is theirs (and with its assistant within the assistant's
// too), and its recipe's qualified chunk follows.
TEST(ModelSettings, Gemma4DefaultsResolveWithinTheirApprovals) {
  for (const auto& [target, assistant, chunk] :
       {std::tuple{"gemma-4-26b-a4b-it-ud-q4_k_m", "mtp-gemma-4-26b-a4b-it", 4096U},
        std::tuple{"gemma-4-31b-it-ud-q4_k_xl", "mtp-gemma-4-31b-it", 4096U}}) {
    SCOPED_TRACE(target);
    for (const bool drafted : {false, true}) {
      auto facts = drafted ? Facts("gemma4", "gemma4-assistant") : Facts("gemma4");
      facts.approval = llmp::runtime::FindApprovalNamed(target);
      ASSERT_NE(facts.approval, nullptr);
      if (drafted) facts.drafter_approval = llmp::runtime::FindApprovalNamed(assistant);
      const auto settings = ResolveSettings(Model("gemma", drafted), facts, nullptr, false);
      ASSERT_TRUE(settings) << settings.error();
      EXPECT_EQ(settings->context.value, 8192U);
      EXPECT_EQ(settings->context.value, llmp::runtime::ApprovedDefaultContext(*facts.approval));
      EXPECT_EQ(settings->context.source, SettingSource::kDerived);
      EXPECT_THAT(settings->context.basis, HasSubstr("approved"));
      EXPECT_LE(settings->max_slots.value, facts.approval->max_slots);
      EXPECT_EQ(settings->prefill_chunk.value, chunk);
      if (drafted) {
        EXPECT_TRUE(settings->speculation.value);
        EXPECT_LE(settings->context.value, facts.drafter_approval->max_context);
        EXPECT_LE(settings->max_slots.value, facts.drafter_approval->max_slots);
      }
    }
  }
  // An override still names its own context (the owners-alone route admits
  // it; the approval refuses one past its envelope).
  auto facts = Facts("gemma4");
  facts.approval = llmp::runtime::FindApprovalNamed("gemma-4-31b-it-ud-q4_k_xl");
  auto entry = Model("gemma");
  entry.overrides["context"] = std::int64_t{16384};
  const auto wide = ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(wide);
  EXPECT_EQ(wide->context.value, 16384U);
}

TEST(ModelSettings, Gemma26ProductionUses4096WithinBoundsAndPreservesSmallerOverride) {
  auto entry = Model("gemma");
  auto facts = Facts("gemma4");
  facts.approval = llmp::runtime::FindApprovalNamed("gemma-4-26b-a4b-it-ud-q4_k_m");
  // The default context is the approved envelope's; prompt chunk inherits the
  // engine's 4,096-row default (M3.7 lifted the stale M3.5 1,024 cap).
  auto defaults = ResolveSettings(entry, facts, nullptr, true);
  ASSERT_TRUE(defaults);
  EXPECT_EQ(defaults->context.value, 8192U);
  EXPECT_EQ(defaults->prefill_chunk.value, 4096U);
  // A wider context than the envelope: the engine's measured default.
  entry.overrides["context"] = std::int64_t{16384};
  auto unbounded = ResolveSettings(entry, facts, nullptr, true);
  ASSERT_TRUE(unbounded);
  EXPECT_EQ(unbounded->prefill_chunk.value, 4096U);
  entry.overrides["context"] = std::int64_t{8192};
  auto candidate = ResolveSettings(entry, facts, nullptr, true);
  ASSERT_TRUE(candidate);
  EXPECT_EQ(candidate->prefill_chunk.value, 4096U);
  entry.overrides["max_slots"] = std::int64_t{4};
  candidate = ResolveSettings(entry, facts, nullptr, true);
  ASSERT_TRUE(candidate);
  entry.overrides["max_slots"] = std::int64_t{5};
  auto larger_cohort = ResolveSettings(entry, facts, nullptr, true);
  ASSERT_TRUE(larger_cohort);
  EXPECT_EQ(larger_cohort->prefill_chunk.value, 4096U);
  entry.overrides["max_slots"] = std::int64_t{4};
  entry.overrides["context"] = std::int64_t{8193};
  auto larger_context = ResolveSettings(entry, facts, nullptr, true);
  ASSERT_TRUE(larger_context);
  entry.overrides["context"] = std::int64_t{8192};
  entry.overrides["prefill_chunk"] = std::int64_t{2048};
  candidate = ResolveSettings(entry, facts, nullptr, true);
  ASSERT_TRUE(candidate);
  EXPECT_EQ(candidate->prefill_chunk.value, 2048U);
  entry.overrides["prefill_chunk"] = std::int64_t{64};
  candidate = ResolveSettings(entry, facts, nullptr, true);
  ASSERT_TRUE(candidate);
  EXPECT_EQ(candidate->prefill_chunk.value, 64U);
}

TEST(ModelSettings, Gemma31ProductionUses4096WithinBoundsAndPreservesSmallerOverride) {
  auto entry = Model("gemma");
  auto facts = Facts("gemma4");
  facts.approval = llmp::runtime::FindApprovalNamed("gemma-4-31b-it-ud-q4_k_xl");
  auto candidate = ResolveSettings(entry, facts, nullptr, true);
  ASSERT_TRUE(candidate);
  EXPECT_EQ(candidate->context.value, 8192U);  // the approved envelope's
  EXPECT_EQ(candidate->prefill_chunk.value, 4096U);
  EXPECT_EQ(candidate->max_slots.value, 4U);
  entry.overrides["context"] = std::int64_t{16384};
  candidate = ResolveSettings(entry, facts, nullptr, true);
  ASSERT_TRUE(candidate);
  EXPECT_EQ(candidate->prefill_chunk.value, 4096U);
  entry.overrides["context"] = std::int64_t{8192};
  candidate = ResolveSettings(entry, facts, nullptr, true);
  ASSERT_TRUE(candidate);
  EXPECT_EQ(candidate->prefill_chunk.value, 4096U);
  entry.overrides["prefill_chunk"] = std::int64_t{16};
  candidate = ResolveSettings(entry, facts, nullptr, true);
  ASSERT_TRUE(candidate);
  EXPECT_EQ(candidate->prefill_chunk.value, 16U);
}

// Derived from the artifact: the trained context, the checkpoint's
// sampling defaults, the drafter's block.
TEST(ModelSettings, DerivesFromTheArtifact) {
  ArtifactFacts facts = Facts("deepseek4", "dflash");
  facts.trained_context = 32768;
  facts.trained_context_from = "deepseek4.context_length";
  facts.temperature = 0.6;
  facts.top_p = 0.95;
  facts.top_k = 20;
  facts.sampling_from = "generation_config.json";
  facts.drafter_block = 2;
  const ModelSettings s = Resolved(Model("ds", true), facts);
  EXPECT_EQ(s.context.value, 32768U);
  EXPECT_EQ(s.context.source, SettingSource::kDerived);
  EXPECT_THAT(s.context.basis, HasSubstr("deepseek4.context_length"));
  EXPECT_TRUE(s.speculation.value);
  EXPECT_EQ(s.speculation.source, SettingSource::kDerived);
  EXPECT_EQ(s.temperature.value, 0.6);
  EXPECT_EQ(s.temperature.source, SettingSource::kDerived);
  EXPECT_EQ(s.top_p.value, 0.95);
  EXPECT_EQ(s.top_k.value, 20U);
  EXPECT_EQ(s.min_p.source, SettingSource::kFallback);
  EXPECT_EQ(s.draft_rows.value, 2U);
  EXPECT_EQ(s.draft_rows.source, SettingSource::kDerived);

  // A trained context past the runner's: the runner's ceiling, and the
  // default within it (DeepSeek V4 Flash's GGUF says 1,048,576).
  facts.trained_context = 1048576;
  const ModelSettings wide = Resolved(Model("ds", true), facts);
  EXPECT_EQ(wide.context.value, 262144U);
  EXPECT_EQ(wide.context.source, SettingSource::kFallback);
  facts.trained_context = 4194304;
  const auto wider = ResolveSettings(Model("ds"), facts, nullptr, false);
  ASSERT_TRUE(wider.has_value());
  EXPECT_EQ(wider.value_or(ModelSettings{}).context.value, 262144U);
}

// A v0 artifact is refused at open time by the v1-only reader (D-118, U2),
// and a v1 artifact without a stored spec is refused by ArtifactFactsOf.
TEST(ModelSettings, ArtifactFactsRefuseV0Artifacts) {
  const std::filesystem::path scratch =
      std::filesystem::path(testing::TempDir()) / "model-settings-v0";
  std::error_code error;
  std::filesystem::remove_all(scratch, error);
  std::filesystem::create_directories(scratch, error);

  llmp::test::V1Plan plan;
  plan.architecture = "toy";
  plan.groups = {
      llmp::test::V1Group{.kind = llmp::artifact::GroupKind::kTable,
                          .resources = {{.name = "token_embd.weight",
                                         .format = {.encoding = llmp::format::Encoding::kF32,
                                                    .layout = llmp::format::Layout::kDense,
                                                    .shape = {.ne = {64, 64, 1, 1}, .rank = 2}}}}}};
  auto v0_rendered = llmp::test::Render(plan);
  v0_rendered.manifest["format"] = llmp::test::Json("jitllm-artifact");
  v0_rendered.manifest["format_version"] = llmp::test::Json(std::int64_t{0});
  const auto v0 = llmp::artifact::Artifact::Open(llmp::test::Publish(scratch / "v0", v0_rendered));
  ASSERT_FALSE(v0.has_value());
  EXPECT_EQ(v0.error().rule, llmp::artifact::Rule::kFormat);

  const auto v1 =
      llmp::artifact::Artifact::Open(llmp::test::Publish(scratch / "v1", llmp::test::Render(plan)));
  ASSERT_TRUE(v1.has_value()) << (v1 ? "" : v1.error().ToString());
  const auto alone = llmp::runtime::ArtifactFactsOf(*v1, nullptr);
  ASSERT_FALSE(alone.has_value());
}

// The facts a stored v1 spec gives: stage.context, stage.sampling
// (temperature, top_p, top_k, min_p, including greedy temperature 0.0),
// and a standalone two-stage drafter spec.json composed with its target
// without reading checkpoint metadata sidecars.
TEST(ModelSettings, ReadsFactsFromMetadata) {
  const std::filesystem::path scratch =
      std::filesystem::path(testing::TempDir()) / "model-settings-stored-spec";
  std::error_code error;
  std::filesystem::remove_all(scratch, error);
  std::filesystem::create_directories(scratch, error);

  const auto make_stage = [](std::string name, llmp::spec::StageRole role, std::uint32_t artifact,
                             std::uint32_t context, llmp::spec::SamplingDefaults sampling) {
    llmp::spec::Stage s{
        .name = std::move(name),
        .role = role,
        .artifact = artifact,
        .context = context,
        .sampling = sampling,
    };
    s.embedding =
        llmp::spec::ComponentRef{.kind = "embedding.token",
                                 .version = 1,
                                 .params = {{"scale", 1.0}},
                                 .weights = {{.role = "table", .tensor = "token_embd.weight"}}};
    s.stream.width = 32;
    s.layers.push_back(llmp::spec::Layer{
        .components = {llmp::spec::ComponentRef{
            .kind = "norm.rms",
            .version = 1,
            .params = {{"eps", 0.00001}},
            .weights = {{.role = "weight", .tensor = "blk.0.attn_norm.weight"}}}}});
    s.heads.output =
        llmp::spec::ComponentRef{.kind = "head.linear",
                                 .version = 1,
                                 .params = {{"rows", std::int64_t{64}}},
                                 .weights = {{.role = "weight", .tensor = "output.weight"}}};
    return s;
  };
  const auto publish_v1 = [&](const std::filesystem::path& root, std::string arch,
                              const llmp::spec::ModelSpec& spec, std::string container = "gguf",
                              std::uint32_t head_rows = 64) {
    llmp::test::V1Plan plan;
    plan.container = std::move(container);
    plan.architecture = std::move(arch);
    plan.spec = llmp::spec::ToJson(spec);
    plan.groups = {llmp::test::V1Group{
        .kind = llmp::artifact::GroupKind::kTable,
        .resources = {{.name = "token_embd.weight",
                       .aliases = {"output.weight"},
                       .format = {.encoding = llmp::format::Encoding::kF32,
                                  .layout = llmp::format::Layout::kDense,
                                  .shape = {.ne = {32, 64, 1, 1}, .rank = 2}},
                       .rows = true},
                      {.name = "blk.0.attn_norm.weight",
                       .format = {.encoding = llmp::format::Encoding::kF32,
                                  .layout = llmp::format::Layout::kDense,
                                  .shape = {.ne = {32, 1, 1, 1}, .rank = 1}}}}}};
    if (spec.stages.size() == 2)
      plan.groups.front().resources.push_back(
          {.name = "projection.weight",
           .format = {.encoding = llmp::format::Encoding::kF32,
                      .layout = llmp::format::Layout::kDense,
                      .shape = {.ne = {64, 32, 1, 1}, .rank = 2}}});
    if (head_rows != 64) {
      plan.groups.front().resources.front().aliases.clear();
      plan.groups.front().resources.push_back(
          {.name = "output.weight",
           .format = {.encoding = llmp::format::Encoding::kF32,
                      .layout = llmp::format::Layout::kDense,
                      .shape = {.ne = {32, head_rows, 1, 1}, .rank = 2}}});
    }
    return llmp::test::Publish(root, llmp::test::Render(plan));
  };

  llmp::spec::ModelSpec ds_spec{
      .pipeline = llmp::spec::PipelineKind::kLlm,
      .stages = {make_stage("target", llmp::spec::StageRole::kTarget, 0, 1048576,
                            {.temperature = 0.6, .top_p = 0.95, .top_k = 20, .min_p = 0.05})}};
  llmp::spec::Canonicalize(ds_spec);
  const auto ds_path = publish_v1(scratch / "ds", "deepseek4", ds_spec);
  const auto ds_art = llmp::artifact::Artifact::Open(ds_path);
  ASSERT_TRUE(ds_art.has_value()) << (ds_art ? "" : ds_art.error().ToString());
  const auto ds = llmp::runtime::ArtifactFactsOf(*ds_art, nullptr);
  ASSERT_TRUE(ds.has_value()) << (ds ? "" : ds.error());
  EXPECT_EQ(ds->trained_context, 1048576U);
  EXPECT_EQ(ds->trained_context_from, "the admitted stored spec");
  EXPECT_EQ(ds->temperature, 0.6);
  EXPECT_EQ(ds->top_p, 0.95);
  EXPECT_EQ(ds->top_k, 20U);
  EXPECT_EQ(ds->min_p, 0.05);
  EXPECT_EQ(ds->sampling_from, "the admitted stored spec");

  // The same executable stored components do not need an import registry entry.
  const auto generic_path = publish_v1(scratch / "generic", "unregistered_decoder", ds_spec);
  const auto generic_art = llmp::artifact::Artifact::Open(generic_path);
  ASSERT_TRUE(generic_art);
  const auto generic = llmp::runtime::ArtifactFactsOf(*generic_art, nullptr);
  ASSERT_TRUE(generic) << generic.error();
  EXPECT_EQ(generic->approval, nullptr);
  EXPECT_EQ(generic->trained_context, ds->trained_context);
  EXPECT_EQ(generic->temperature, ds->temperature);
  const auto generic_settings = Resolved(Model("generic"), *generic);
  EXPECT_EQ(generic_settings.prefill_chunk.value, llmp::spec::kDefaultServingRecipe.prefill_rows);

  const ModelSettings sampled = Resolved(Model("ds"), *ds);
  EXPECT_EQ(sampled.temperature.value, 0.6);
  EXPECT_EQ(sampled.temperature.source, SettingSource::kDerived);
  EXPECT_EQ(sampled.top_p.value, 0.95);
  EXPECT_EQ(sampled.top_p.source, SettingSource::kDerived);
  EXPECT_EQ(sampled.top_k.value, 20U);
  EXPECT_EQ(sampled.min_p.value, 0.05);
  EXPECT_THAT(sampled.Summary(), HasSubstr("top_p=0.95 (derived) top_k=20 (derived)"));

  // Greedy sampling (temperature 0.0) and a derived context below the
  // architecture's default.
  llmp::spec::ModelSpec greedy_spec{
      .pipeline = llmp::spec::PipelineKind::kLlm,
      .stages = {make_stage("target", llmp::spec::StageRole::kTarget, 0, 40960,
                            {.temperature = 0.0, .top_p = 0.9})}};
  llmp::spec::Canonicalize(greedy_spec);
  const auto greedy_art =
      llmp::artifact::Artifact::Open(publish_v1(scratch / "greedy", "deepseek4", greedy_spec));
  ASSERT_TRUE(greedy_art.has_value()) << (greedy_art ? "" : greedy_art.error().ToString());
  const auto greedy = llmp::runtime::ArtifactFactsOf(*greedy_art, nullptr);
  ASSERT_TRUE(greedy.has_value()) << (greedy ? "" : greedy.error());
  EXPECT_EQ(greedy->temperature, 0.0);
  EXPECT_EQ(greedy->top_p, 0.9);
  EXPECT_FALSE(greedy->top_k.has_value());
  const ModelSettings small = Resolved(Model("ds"), *greedy);
  EXPECT_EQ(small.context.value, 40960U);
  EXPECT_EQ(small.context.source, SettingSource::kDerived);
  EXPECT_EQ(small.temperature.value, 0.0);
  EXPECT_EQ(small.temperature.source, SettingSource::kDerived);

  // A standalone two-stage drafter spec.json composed with the target via
  // ReadArtifactFacts, returning the opened artifacts and admitted specs.
  llmp::spec::Stage drafter_stage =
      make_stage("drafter", llmp::spec::StageRole::kDrafter, 1, 1048576, {});
  drafter_stage.drafting = llmp::spec::MtpDraft{};
  drafter_stage.embedding->kind = "embedding.projected";
  drafter_stage.embedding->params = {
      {"scale", 1.0}, {"feature", std::int64_t{32}}, {"tap", std::string("features")}};
  drafter_stage.embedding->weights.push_back({.role = "projection", .tensor = "projection.weight"});
  drafter_stage.reads = {
      {.stage = "target", .kind = llmp::spec::ReadKind::kTap, .name = "features"}};
  llmp::spec::ModelSpec drafter_spec{.pipeline = llmp::spec::PipelineKind::kLlm,
                                     .stages = {ds_spec.stages.front(), std::move(drafter_stage)}};
  drafter_spec.stages.front().taps = {
      {.name = "features", .layer = 0, .point = llmp::spec::TapPoint::kLayerOut}};
  llmp::spec::Canonicalize(drafter_spec);
  const auto store_dir = scratch / "store";
  const auto pub_target = publish_v1(store_dir, "deepseek4", ds_spec);
  const auto pub_drafter = publish_v1(store_dir, "dflash", drafter_spec);

  ModelEntry composed_entry;
  composed_entry.name = "ds";
  composed_entry.artifact = pub_target.filename().string();
  composed_entry.drafter = pub_drafter.filename().string();
  llmp::runtime::OpenedModelArtifacts opened;
  const auto composed_facts = llmp::runtime::ReadArtifactFacts(composed_entry, store_dir, &opened);
  ASSERT_TRUE(composed_facts.has_value()) << (composed_facts ? "" : composed_facts.error());
  EXPECT_TRUE(composed_facts->target_spec.has_value());
  EXPECT_TRUE(composed_facts->composed_spec.has_value());
  EXPECT_TRUE(opened.target.has_value());
  EXPECT_TRUE(opened.drafter.has_value());
  EXPECT_TRUE(opened.target_admission.has_value());
  ASSERT_TRUE(opened.drafter_admission.has_value());
  EXPECT_TRUE(opened.drafter_admission->model.has_value());
  ASSERT_TRUE(opened.composition);
  const auto shared_composition = opened.composition;
  EXPECT_EQ(shared_composition->model().stages.size(), 2U);
  const auto original_semantic = shared_composition->numerical_semantic();
  auto changed_copy = shared_composition->model();
  changed_copy.stages.front().context = 64;
  EXPECT_NE(changed_copy, shared_composition->model());
  EXPECT_EQ(shared_composition->numerical_semantic(), original_semantic);
  EXPECT_FALSE(
      shared_composition->CheckBinding(*opened.target, *opened.drafter, changed_copy, 64, 0));
  EXPECT_FALSE(shared_composition->CheckBinding(*greedy_art, *opened.drafter,
                                                opened.target_admission->model, 64, 0));
  EXPECT_TRUE(shared_composition->CheckBinding(*opened.target, *opened.drafter,
                                               opened.target_admission->model, 64, 0));

  // Source architecture spellings survive publication, while both native and
  // MLX MTP recipes name the canonical target. Stored drafter composition and
  // calibration must use that resolved identity, with structural checks intact.
  for (const std::string draft_container : {"safetensors", "mlx"}) {
    const auto mtp_path = publish_v1(store_dir, "qwen4exp-mtp", drafter_spec, draft_container);
    const auto mtp = llmp::artifact::Artifact::Open(mtp_path);
    ASSERT_TRUE(mtp) << mtp.error().ToString();
    for (const std::string target_container : {"safetensors", "mlx"}) {
      for (const std::string architecture : {"qwen4exp", "qwen3_8_flash_next", "qwen4_exp"}) {
        SCOPED_TRACE(draft_container + ":" + target_container + ":" + architecture);
        ModelEntry entry = Model("mtp", true);
        entry.overrides["draft_vocab"] = std::int64_t{64};
        entry.artifact =
            publish_v1(store_dir, architecture, ds_spec, target_container).filename().string();
        entry.drafter = mtp_path.filename().string();
        llmp::runtime::OpenedModelArtifacts retained;
        const auto facts = llmp::runtime::ReadArtifactFacts(entry, store_dir, &retained);
        ASSERT_TRUE(facts) << facts.error();
        EXPECT_EQ(facts->architecture, architecture);
        ASSERT_TRUE(facts->composed_spec) << facts->composed_spec_error;
        EXPECT_TRUE(facts->composed_spec_error.empty());
        ASSERT_TRUE(retained.drafter_admission);
        ASSERT_TRUE(retained.drafter_admission->model);
        Calibration calibration;
        calibration.prefill_chunk = 64;
        const auto settings = ResolveSettings(entry, *facts, &calibration, false);
        ASSERT_TRUE(settings) << settings.error();
        EXPECT_EQ(settings->bound_spec, facts->composed_spec);
        ASSERT_TRUE(retained.composition);
        EXPECT_EQ(retained.composition->vocabulary(), 64U);
        EXPECT_TRUE(retained.composition->CheckBinding(*retained.target, *retained.drafter,
                                                       retained.target_admission->model, 64, 0));
        EXPECT_FALSE(retained.composition->CheckBinding(*retained.target, *retained.drafter,
                                                        retained.target_admission->model, 64, 32));
        EXPECT_TRUE(settings->speculation.value);
      }
    }
    const auto another_name = llmp::runtime::ArtifactFactsOf(*ds_art, &*mtp);
    ASSERT_TRUE(another_name) << another_name.error();
    EXPECT_TRUE(another_name->composed_spec) << another_name->composed_spec_error;
  }
  // Physical prefix width, including the default request, comes from the
  // opened output tensor rather than the larger target vocabulary.
  auto prefix_spec = drafter_spec;
  prefix_spec.stages.back().heads.output->params.front().value = std::int64_t{32};
  llmp::spec::Canonicalize(prefix_spec);
  const auto prefix_path =
      publish_v1(store_dir, "unregistered-drafter", prefix_spec, "safetensors", 32);
  for (const auto requested : {std::optional<std::int64_t>{}, std::optional<std::int64_t>{0},
                               std::optional<std::int64_t>{16}, std::optional<std::int64_t>{64}}) {
    auto entry = composed_entry;
    entry.drafter = prefix_path.filename().string();
    if (requested) entry.overrides["draft_vocab"] = *requested;
    llmp::runtime::OpenedModelArtifacts retained;
    const auto facts = llmp::runtime::ReadArtifactFacts(entry, store_dir, &retained);
    ASSERT_TRUE(facts) << facts.error();
    ASSERT_TRUE(facts->composed_spec) << facts->composed_spec_error;
    ASSERT_TRUE(retained.composition);
    const auto expected = requested && *requested == 16 ? 16U : 32U;
    EXPECT_EQ(facts->drafter_head_rows, 32U);
    EXPECT_EQ(retained.composition->vocabulary(), expected);
    const auto settings = ResolveSettings(entry, *facts, nullptr, false);
    ASSERT_TRUE(settings) << settings.error();
    EXPECT_EQ(settings->draft_vocab.value, expected);
  }
  const auto alias_target = llmp::artifact::Artifact::Open(
      publish_v1(store_dir, "qwen3_8_flash_next", ds_spec, "safetensors"));
  ASSERT_TRUE(alias_target) << alias_target.error().ToString();
  for (const bool wrong_width : {false, true}) {
    auto invalid = drafter_spec;
    if (wrong_width)
      invalid.stages.back().stream.width = 31;
    else
      invalid.stages.back().heads.output->params.front().value = std::int64_t{65};
    llmp::spec::Canonicalize(invalid);
    const auto drafter = llmp::artifact::Artifact::Open(
        publish_v1(store_dir, "qwen4exp-mtp", invalid, "safetensors"));
    ASSERT_TRUE(drafter) << drafter.error().ToString();
    const auto facts = llmp::runtime::ArtifactFactsOf(*alias_target, &*drafter);
    ASSERT_TRUE(facts) << facts.error();
    EXPECT_FALSE(facts->composed_spec);
    EXPECT_FALSE(facts->composed_spec_error.empty());
    EXPECT_THAT(facts->composed_spec_error,
                ::testing::Not(HasSubstr("does not target architecture")));
    ModelEntry bad_shape = Model("bad-shape", true);
    bad_shape.overrides["draft_vocab"] = std::int64_t{64};
    EXPECT_FALSE(ResolveSettings(bad_shape, *facts, nullptr, false));
  }

  // Multiple aliases retain independent parsed artifacts/specs while the
  // startup parser workspace is reused. Their loans must exist before
  // admission, survive factory handoff, and unwind on every failed alias.
  namespace rt = llmp::runtime;
  llmp::catalog::Catalog catalog;
  const auto domain = catalog.AddDomain("pending aliases");
  std::uint64_t cap = UINT64_MAX;
  const auto occupancy = [&] { return catalog.OccupancyOf(domain).Total().value(); };
  std::uint64_t funding_calls = 0;
  const rt::StartupArtifactFunder funder = [&](const llmp::artifact::Artifact& target,
                                               const llmp::artifact::Artifact* draft)
      -> std::expected<std::unique_ptr<rt::StartupArtifactPayment>, std::string> {
    ++funding_calls;
    auto bytes = rt::StartupModelBytes(target, draft);
    if (!bytes) return std::unexpected(bytes.error());
    return rt::StartupArtifactPayment::Admit(catalog, domain, *bytes, cap, 128ULL << 30U);
  };
  std::vector<std::shared_ptr<rt::OpenedModelArtifacts>> pending;
  for (unsigned alias = 0; alias < 2; ++alias) {
    auto owner = std::make_shared<rt::OpenedModelArtifacts>();
    const auto facts = rt::ReadArtifactFacts(composed_entry, store_dir, owner.get(), funder);
    ASSERT_TRUE(facts) << (facts ? "" : facts.error());
    ASSERT_TRUE(owner->payment);
    EXPECT_TRUE(owner->target_admission);
    EXPECT_TRUE(owner->drafter_admission);
    if (alias == 0) cap = 2 * owner->payment->bytes();
    pending.push_back(std::move(owner));
  }
  EXPECT_EQ(occupancy(), cap);
  rt::OpenedModelArtifacts blocked;
  const auto refused = rt::ReadArtifactFacts(composed_entry, store_dir, &blocked, funder);
  ASSERT_FALSE(refused);
  EXPECT_THAT(refused.error(), HasSubstr("retained startup artifacts"));
  EXPECT_FALSE(blocked.target_admission);  // funding refused before spec/source admission
  EXPECT_FALSE(blocked.payment);
  EXPECT_EQ(occupancy(), cap);

  auto factory = std::move(pending.front());
  pending.clear();
  EXPECT_EQ(occupancy(), factory->payment->bytes());
  auto malformed = ds_spec;
  malformed.stages.front().context = 0;
  auto bad_entry = composed_entry;
  bad_entry.artifact = publish_v1(store_dir, "deepseek4", malformed).filename().string();
  const auto before_failure = occupancy();
  {
    rt::OpenedModelArtifacts failed;
    const auto bad = rt::ReadArtifactFacts(bad_entry, store_dir, &failed, funder);
    ASSERT_FALSE(bad);
    ASSERT_TRUE(failed.payment);  // failure happened after funding, during admission
    EXPECT_GT(occupancy(), before_failure);
  }
  EXPECT_EQ(occupancy(), before_failure);
  EXPECT_EQ(funding_calls, 4U);
  // An aliasing read-only artifact view carries the whole paid preparation.
  // It remains usable after factory/alias scopes disappear, then releases the
  // last payment after its artifacts, admissions and composition are destroyed.
  auto view = std::shared_ptr<const llmp::artifact::Artifact>(factory, &*factory->target);
  std::weak_ptr<const rt::OpenedModelArtifacts> owner_lifetime = factory;
  const auto* composition_address = factory->composition.get();
  auto second_factory = factory;
  factory.reset();
  EXPECT_EQ(second_factory->composition.get(), composition_address);
  second_factory.reset();
  EXPECT_FALSE(owner_lifetime.expired());
  EXPECT_EQ(view->id(), *composed_entry.artifact);
  EXPECT_EQ(occupancy(), before_failure);
  view.reset();
  EXPECT_TRUE(owner_lifetime.expired());
  EXPECT_EQ(occupancy(), 0U);
}

// Later layers win: an override over a calibration over a derived default
// over the fallback.
TEST(ModelSettings, LayersResolveInOrder) {
  Calibration calibration;
  calibration.prefill_chunk = 2048;
  calibration.max_slots = 6;
  calibration.decode_floor_tok_s = 12;
  calibration.wave_costs.fill(1.5);
  calibration.basis = "measured";
  ModelEntry entry = Model("ds", true);
  entry.overrides["max_slots"] = std::int64_t{2};
  entry.overrides["temperature"] = 0.0;
  ArtifactFacts facts = Facts("deepseek4", "dflash");
  facts.temperature = 0.7;
  const ModelSettings s = Resolved(entry, facts, &calibration);
  EXPECT_EQ(s.prefill_chunk.value, 2048U);
  EXPECT_EQ(s.prefill_chunk.source, SettingSource::kCalibrated);
  EXPECT_EQ(s.prefill_chunk.basis, "measured");
  EXPECT_EQ(s.max_slots.value, 2U);
  EXPECT_EQ(s.max_slots.source, SettingSource::kOverride);
  EXPECT_EQ(s.max_slots.basis, "models.ds.max_slots");
  EXPECT_EQ(s.decode_floor_tok_s.value, 12U);
  EXPECT_EQ(s.decode_floor_tok_s.source, SettingSource::kCalibrated);
  EXPECT_EQ(s.prefill_floor_tok_s.source, SettingSource::kFallback);
  EXPECT_EQ(s.temperature.value, 0.0);
  EXPECT_EQ(s.temperature.source, SettingSource::kOverride);
  EXPECT_EQ(s.wave_costs.value, std::vector<double>(8, 1.5));
  EXPECT_EQ(s.wave_costs.source, SettingSource::kCalibrated);

  // The widths measured; the rest keep their fallback.
  calibration.wave_costs = {};
  calibration.wave_costs[1] = 1.25;
  const ModelSettings some = Resolved(entry, facts, &calibration);
  EXPECT_EQ(some.wave_costs.source, SettingSource::kCalibrated);
  EXPECT_THAT(some.wave_costs.basis, HasSubstr("widths 2 measured"));
  EXPECT_EQ(some.wave_costs.value[1], 1.25);
  EXPECT_EQ(some.wave_costs.value[0], 0.0);  // unmeasured: no family table
  calibration.wave_costs = {};
  EXPECT_EQ(Resolved(entry, facts, &calibration).wave_costs.source, SettingSource::kFallback);

  // A partial override over a calibration: the widths it names, then the
  // widths calibrated, then the fallback.
  {
    Calibration measured;
    measured.wave_costs[0] = 1.5;
    measured.wave_costs[2] = 2.5;
    measured.basis = "measured";
    ModelEntry partial = Model("ds", true);
    partial.overrides["wave_costs"] = std::vector<double>{3.0};
    const ModelSettings p = Resolved(partial, facts, &measured);
    EXPECT_EQ(p.wave_costs.source, SettingSource::kOverride);
    EXPECT_EQ(p.wave_costs_override_count, 1U);
    ASSERT_EQ(p.wave_costs.value.size(), 8U);
    EXPECT_EQ(p.wave_costs.value[0], 3.0);
    EXPECT_EQ(p.wave_costs.value[1], 0.0);
    EXPECT_EQ(p.wave_costs.value[2], 2.5);
    EXPECT_THAT(p.wave_costs.basis, HasSubstr("widths 1, 3 measured"));
  }

  // Widths an override names replace their fallbacks; the rest stay.
  entry.overrides["wave_costs"] = std::vector<double>{0.0, 3.0};
  const ModelSettings w = Resolved(entry, facts);
  EXPECT_EQ(w.wave_costs.source, SettingSource::kOverride);
  EXPECT_EQ(w.wave_costs_override_count, 2U);
  ASSERT_EQ(w.wave_costs.value.size(), 8U);
  EXPECT_EQ(w.wave_costs.value[0], 0.0);
  EXPECT_EQ(w.wave_costs.value[1], 3.0);
  EXPECT_EQ(w.wave_costs.value[2], 0.0);
}

// The context within the checkpoint's ceiling; DeepSeek's chunk past
// 262,144 tokens; its slots with DSpark at most eight; --plain.
TEST(ModelSettings, BoundsFromTheArchitecture) {
  ModelEntry entry = Model("q");
  entry.overrides["context"] = std::int64_t{262145};
  auto refused = ResolveSettings(entry, Facts("qwen4exp"), nullptr, false);
  ASSERT_FALSE(refused.has_value());
  EXPECT_THAT(refused.error(), HasSubstr("qwen4exp's supported range 512 to 262144"));
  ArtifactFacts small = Facts("deepseek4");
  small.trained_context = 65536;
  small.trained_context_from = "deepseek4.context_length";
  entry.overrides["context"] = std::int64_t{65537};
  refused = ResolveSettings(entry, small, nullptr, false);
  ASSERT_FALSE(refused.has_value());
  EXPECT_THAT(refused.error(), HasSubstr("512 to 65536 (deepseek4.context_length 65536)"));
  EXPECT_FALSE(ResolveSettings(Model("x"), Facts("llama"), nullptr, false).has_value());

  entry.overrides["context"] = std::int64_t{1048576};
  EXPECT_EQ(Resolved(entry, Facts("deepseek4")).prefill_chunk.value,
            llmp::runtime::RecipeOf("deepseek4")->deep_prefill_rows);
  entry.overrides["context"] = std::int64_t{262144};
  EXPECT_EQ(Resolved(entry, Facts("deepseek4")).prefill_chunk.value,
            llmp::runtime::RecipeOf("deepseek4")->prefill_rows);

  ModelEntry wide = Model("ds", true);
  wide.overrides["max_slots"] = std::int64_t{16};
  const ModelSettings capped = Resolved(wide, Facts("deepseek4", "dflash"));
  EXPECT_EQ(capped.max_slots.value, 16U);
  EXPECT_EQ(capped.max_slots.source, SettingSource::kOverride);
  EXPECT_THAT(capped.max_slots.basis, HasSubstr("max_slots"));
  const ModelSettings plain = Resolved(wide, Facts("deepseek4", "dflash"), nullptr, true);
  EXPECT_FALSE(plain.speculation.value);
  EXPECT_EQ(plain.speculation.basis, "--plain");
  EXPECT_EQ(plain.max_slots.value, 16U);
  ModelEntry off = Model("ds", true);
  off.overrides["speculation"] = false;
  EXPECT_EQ(Resolved(off, Facts("deepseek4", "dflash")).max_slots.value, 4U);
  EXPECT_EQ(Resolved(off, Facts("deepseek4", "dflash")).speculation.source,
            SettingSource::kOverride);
}

// An override the artifact cannot honour is refused; one the architecture
// does not use is ignored, and said.
TEST(ModelSettings, RefusesAndIgnoresOverrides) {
  ArtifactFacts facts = Facts("deepseek4", "dflash");
  facts.drafter_block = 5;
  ModelEntry entry = Model("ds", true);
  entry.overrides["draft_rows"] = std::int64_t{6};
  auto refused = ResolveSettings(entry, facts, nullptr, false);
  ASSERT_FALSE(refused.has_value());
  EXPECT_THAT(refused.error(), HasSubstr("stored block proposal bound"));
  entry.overrides["draft_rows"] = std::int64_t{5};
  EXPECT_EQ(Resolved(entry, facts).draft_rows.value, 5U);
  // A top_p the sampler's float would make 0 (the schema's range is open
  // at 0 as a double's).
  entry.overrides["top_p"] = 1e-50;
  EXPECT_FALSE(ResolveSettings(entry, facts, nullptr, false).has_value());
  entry.overrides.erase("top_p");

  ModelEntry q = Model("q", true);
  q.overrides["draft_rows"] = std::int64_t{1};
  EXPECT_TRUE(ResolveSettings(q, Facts("qwen4exp", "qwen4exp-mtp"), nullptr, false).has_value());
  q.overrides["draft_rows"] = std::int64_t{2};
  q.overrides["wave_form"] = std::string("plain");
  q.overrides["wave_costs"] = std::vector<double>{1.0};
  const ModelSettings s = Resolved(q, Facts("qwen4exp", "qwen4exp-mtp"));
  EXPECT_EQ(s.draft_rows.value, 2U);
  // Adaptive wave selection is shared by actual speculative compositions;
  // Qwen no longer loses its explicit controls to a family-only allowlist.
  EXPECT_TRUE(s.ignored.empty());
  EXPECT_EQ(s.wave_form.value, llmp::config::WaveForm::kPlain);
  EXPECT_EQ(s.wave_form.source, SettingSource::kOverride);
  EXPECT_EQ(s.wave_costs.source, SettingSource::kOverride);
  EXPECT_EQ(s.wave_costs_override_count, 1U);
  ASSERT_FALSE(s.wave_costs.value.empty());
  EXPECT_EQ(s.wave_costs.value.front(), 1.0);

  ModelEntry lone = Model("lone");
  lone.overrides["speculation"] = true;
  const ModelSettings no_drafter = Resolved(lone, Facts("qwen4exp"));
  EXPECT_FALSE(no_drafter.speculation.value);
  EXPECT_THAT(no_drafter.ignored, Contains(HasSubstr("speculation")));
}

// The listing shows what is in effect: a wave's drafts at most a step's.
TEST(ModelSettings, ListsEffectiveValues) {
  ModelEntry q = Model("q", true);
  q.overrides["draft_rows"] = std::int64_t{2};
  q.overrides["shared_wave_depth"] = std::int64_t{3};
  const ModelSettings s = Resolved(q, Facts("qwen4exp", "qwen4exp-mtp"));
  EXPECT_EQ(s.shared_wave_depth.value, 2U);
  EXPECT_EQ(s.shared_wave_depth.source, SettingSource::kOverride);
  EXPECT_THAT(s.shared_wave_depth.basis, HasSubstr("at most draft_rows"));
}

// The default chat_template_kwargs (slice CTK): a JSON object the template
// reads from, typed as a request's are; invalid text refuses the model.
TEST(ModelSettings, ChatTemplateKwargsDefaultIsCheckedWhenResolved) {
  ModelEntry entry = Model("q");
  EXPECT_EQ(Resolved(entry, Facts("qwen4exp")).chat_template_kwargs.value, "");
  entry.overrides["chat_template_kwargs"] = std::string(R"({"reasoning_strength":"low"})");
  const ModelSettings s = Resolved(entry, Facts("qwen4exp"));
  EXPECT_EQ(s.chat_template_kwargs.value, R"({"reasoning_strength":"low"})");
  EXPECT_EQ(s.chat_template_kwargs.source, SettingSource::kOverride);
  for (const char* bad : {R"({"enable_thinking":"x"})", "[1]", "{", R"({"tools":[]})"}) {
    entry.overrides["chat_template_kwargs"] = std::string(bad);
    const auto refused = ResolveSettings(entry, Facts("qwen4exp"), nullptr, false);
    ASSERT_FALSE(refused.has_value()) << bad;
    EXPECT_THAT(refused.error(), HasSubstr("chat_template_kwargs"));
  }
}

// The reasoning markers: an override that is a token, else the
// vocabulary's <think> pair, else none.
TEST(ModelSettings, ResolvesTheReasoningMarkers) {
  const std::map<std::string, std::int32_t, std::less<>> vocabulary = {
      {"<think>", 10}, {"</think>", 11}, {"<|thought|>", 12}, {"<|/thought|>", 13}};
  const auto find = [&](std::string_view text) -> std::optional<std::int32_t> {
    const auto it = vocabulary.find(text);
    return it == vocabulary.end() ? std::nullopt : std::optional(it->second);
  };
  ModelEntry entry = Model("q");
  ModelSettings s = Resolved(entry, Facts("qwen4exp"));
  EXPECT_EQ(s.reasoning_start.source, SettingSource::kFallback);
  ASSERT_TRUE(ResolveReasoning(s, entry, find).has_value());
  EXPECT_EQ(s.reasoning_start.value, "<think>");
  EXPECT_EQ(s.reasoning_end.value, "</think>");
  EXPECT_EQ(s.reasoning_start.source, SettingSource::kDerived);

  const auto none = [](std::string_view) -> std::optional<std::int32_t> { return std::nullopt; };
  ASSERT_TRUE(ResolveReasoning(s, entry, none).has_value());
  EXPECT_EQ(s.reasoning_start.value, "");
  EXPECT_EQ(s.reasoning_start.source, SettingSource::kFallback);

  // Mistral Tekken v15 `[THINK]` / `[/THINK]` fallback when `<think>` pair is absent.
  const auto mistral_find = [](std::string_view t) -> std::optional<std::int32_t> {
    if (t == "[THINK]") return 34;
    if (t == "[/THINK]") return 35;
    return std::nullopt;
  };
  ASSERT_TRUE(ResolveReasoning(s, entry, mistral_find).has_value());
  EXPECT_EQ(s.reasoning_start.value, "[THINK]");
  EXPECT_EQ(s.reasoning_end.value, "[/THINK]");
  EXPECT_EQ(s.reasoning_start.source, SettingSource::kDerived);

  entry.overrides["reasoning_start"] = std::string("<|thought|>");
  entry.overrides["reasoning_end"] = std::string("<|/thought|>");
  ASSERT_TRUE(ResolveReasoning(s, entry, find).has_value());
  EXPECT_EQ(s.reasoning_start.value, "<|thought|>");
  EXPECT_EQ(s.reasoning_end.source, SettingSource::kOverride);

  entry.overrides["reasoning_start"] = std::string("");  // none
  ASSERT_TRUE(ResolveReasoning(s, entry, find).has_value());
  EXPECT_EQ(s.reasoning_start.value, "");
  EXPECT_EQ(s.reasoning_start.source, SettingSource::kOverride);

  const auto original_start = s.reasoning_start;
  const auto original_end = s.reasoning_end;
  entry.overrides["reasoning_start"] = std::string("<think>");
  entry.overrides["reasoning_end"] = std::string("<nope>");
  auto refused = ResolveReasoning(s, entry, find);
  ASSERT_FALSE(refused.has_value());
  EXPECT_THAT(refused.error(), HasSubstr("not a token"));
  EXPECT_EQ(s.reasoning_start.value, original_start.value);
  EXPECT_EQ(s.reasoning_start.source, original_start.source);
  EXPECT_EQ(s.reasoning_start.basis, original_start.basis);
  EXPECT_EQ(s.reasoning_end.value, original_end.value);
  EXPECT_EQ(s.reasoning_end.source, original_end.source);
  EXPECT_EQ(s.reasoning_end.basis, original_end.basis);
}

// The listing is the schema's: every setting a model uses, once, in
// ModelKeys' order; every setting key is used by some kind of model.
TEST(ModelSettings, ListsEverySettingOfTheSchema) {
  std::set<std::string_view> listed;
  const auto keys_of = [&](const ModelSettings& s, std::string_view architecture,
                           bool composition) {
    std::vector<std::string_view> expected;
    for (const auto& spec : llmp::config::ModelKeys()) {
      const auto kind =
          composition ? llmp::config::kCompositionModels : llmp::config::kArtifactModels;
      if (spec.setting && (spec.kinds & kind) != 0 && llmp::runtime::KeyAppliesTo(spec, s)) {
        expected.push_back(spec.key);
      }
    }
    std::vector<std::string_view> got;
    for (const auto& line : s.Lines()) {
      got.push_back(line.key);
      listed.insert(line.key);
      EXPECT_FALSE(line.value.empty()) << line.key;
      EXPECT_FALSE(line.basis.empty()) << line.key;
    }
    EXPECT_EQ(got, expected) << architecture;
  };
  keys_of(Resolved(Model("ds", true), Facts("deepseek4", "dflash")), "deepseek4", false);
  keys_of(Resolved(Model("plain"), Facts("deepseek4")), "deepseek4 without a drafter", false);
  keys_of(Resolved(Model("q", true), Facts("qwen4exp", "qwen4exp-mtp")), "qwen4exp", false);
  ModelEntry image;
  image.name = "image";
  image.composition = std::string(64, 'c');
  image.overrides["image_steps"] = std::int64_t{20};
  ArtifactFacts pipeline;
  pipeline.composition = true;
  const ModelSettings img = Resolved(image, pipeline);
  EXPECT_EQ(img.image_steps.value, 20U);
  EXPECT_EQ(img.image_steps.source, SettingSource::kOverride);
  EXPECT_EQ(img.image_size.value, 1024U);
  keys_of(img, "", true);
  for (const auto& spec : llmp::config::ModelKeys()) {
    if (spec.setting) {
      EXPECT_TRUE(listed.contains(spec.key)) << spec.key << " is in no model's listing";
    }
  }
  const ModelSettings s = Resolved(Model("ds"), Facts("deepseek4"));
  EXPECT_THAT(s.Summary(), HasSubstr("context=262144 (fallback)"));
  EXPECT_THAT(s.Summary(), HasSubstr("wave_form=\"auto\" (fallback)"));
  EXPECT_THAT(s.Summary(), HasSubstr("speculation=false (derived)"));
}

// Model switching (D-069): listed as the configuration resolved it, the
// model's own override named as such, the rest [client]'s.
TEST(ModelSettings, ListsSwitchingFromTheOverrideOrTheClient) {
  ModelEntry entry = Model("ds");
  entry.overrides["switching_policy"] = std::string("time_slicing");
  entry.switching = {.policy = llmp::config::SwitchingPolicy::kTimeSlicing,
                     .model_turn_seconds = 45,
                     .minimum_run_seconds = 5,
                     .max_switch_pauses = 0};
  const ModelSettings s = Resolved(entry, Facts("deepseek4"));
  EXPECT_EQ(s.switching_policy.value, "time_slicing");
  EXPECT_EQ(s.switching_policy.source, SettingSource::kOverride);
  EXPECT_EQ(s.switching_policy.basis, "models.ds.switching_policy");
  EXPECT_EQ(s.model_turn_seconds.value, 45U);
  EXPECT_EQ(s.model_turn_seconds.source, SettingSource::kDerived);
  EXPECT_EQ(s.model_turn_seconds.basis, "client.model_turn_seconds");
  EXPECT_THAT(s.Summary(), HasSubstr("switching_policy=\"time_slicing\" (override)"));
  EXPECT_THAT(s.Summary(), HasSubstr("max_switch_pauses=0 (derived)"));
  EXPECT_EQ(s.max_request_class.value, "interactive");  // D-069's cap: none by default
  EXPECT_EQ(s.max_request_class.source, SettingSource::kFallback);
  entry.overrides["max_request_class"] = std::string("background");
  const ModelSettings capped = Resolved(entry, Facts("deepseek4"));
  EXPECT_EQ(capped.max_request_class.value, "background");
  EXPECT_EQ(capped.max_request_class.source, SettingSource::kOverride);
  EXPECT_EQ(capped.max_request_class.basis, "models.ds.max_request_class");
}

TEST(ModelSettings, CapabilityPredicatesAndKeyApplicability) {
  using llmp::runtime::KeyAppliesTo;
  using llmp::runtime::SupportsMtpDrafting;
  using llmp::runtime::SupportsSpeculativeDrafting;
  using llmp::runtime::SupportsWaveCosts;
  using llmp::runtime::SupportsWaveForm;

  ArtifactFacts ds_facts = Facts("deepseek4");
  EXPECT_TRUE(SupportsSpeculativeDrafting(ds_facts));
  EXPECT_TRUE(SupportsWaveForm(ds_facts));
  EXPECT_TRUE(SupportsWaveCosts(ds_facts));
  EXPECT_FALSE(SupportsMtpDrafting(ds_facts));
  EXPECT_TRUE(KeyAppliesTo("draft_rows", ds_facts));
  EXPECT_TRUE(KeyAppliesTo("wave_form", ds_facts));
  EXPECT_TRUE(KeyAppliesTo("wave_costs", ds_facts));
  EXPECT_FALSE(KeyAppliesTo("draft_vocab", ds_facts));
  EXPECT_FALSE(KeyAppliesTo("image_size", ds_facts));

  ArtifactFacts qwen_facts = Facts("qwen4exp", "qwen4exp-mtp");
  EXPECT_TRUE(SupportsSpeculativeDrafting(qwen_facts));
  EXPECT_TRUE(SupportsWaveForm(qwen_facts));
  EXPECT_TRUE(SupportsWaveCosts(qwen_facts));
  EXPECT_TRUE(SupportsMtpDrafting(qwen_facts));
  EXPECT_TRUE(KeyAppliesTo("draft_rows", qwen_facts));
  EXPECT_TRUE(KeyAppliesTo("wave_form", qwen_facts));
  EXPECT_TRUE(KeyAppliesTo("draft_vocab", qwen_facts));
  EXPECT_TRUE(KeyAppliesTo("depth_cost_ratio", qwen_facts));

  ArtifactFacts gemma_facts = Facts("gemma4");
  EXPECT_FALSE(SupportsSpeculativeDrafting(gemma_facts));
  // History drafts (a qualified verify) speculate by the speed policy, so
  // the wave keys apply without a drafter; not on an unqualified recipe.
  EXPECT_TRUE(SupportsWaveForm(gemma_facts));
  EXPECT_TRUE(SupportsWaveCosts(gemma_facts));
  EXPECT_FALSE(SupportsMtpDrafting(gemma_facts));
  EXPECT_FALSE(KeyAppliesTo("draft_rows", gemma_facts));
  EXPECT_FALSE(KeyAppliesTo("min_draft_confidence", gemma_facts));
  EXPECT_TRUE(KeyAppliesTo("wave_form", gemma_facts));
  const ArtifactFacts gemma2_facts = Facts("gemma2");
  EXPECT_TRUE(SupportsWaveForm(gemma2_facts));
  EXPECT_TRUE(SupportsWaveCosts(gemma2_facts));
  EXPECT_TRUE(KeyAppliesTo("wave_form", gemma2_facts));
  ArtifactFacts embed_facts = Facts("embedding_gemma2");
  embed_facts.pipeline = llmp::spec::PipelineKind::kEmbedding;
  EXPECT_FALSE(SupportsWaveForm(embed_facts));
  EXPECT_FALSE(SupportsWaveCosts(embed_facts));
  EXPECT_FALSE(KeyAppliesTo("wave_form", embed_facts));
  EXPECT_FALSE(KeyAppliesTo("draft_vocab", gemma_facts));
  EXPECT_TRUE(KeyAppliesTo("context", gemma_facts));

  ArtifactFacts gemma_drafted = Facts("gemma4", "gemma4-assistant");
  EXPECT_TRUE(SupportsSpeculativeDrafting(gemma_drafted));
  EXPECT_TRUE(KeyAppliesTo("draft_rows", gemma_drafted));
  EXPECT_TRUE(KeyAppliesTo("history_rows", gemma_drafted));
  EXPECT_TRUE(KeyAppliesTo("min_draft_confidence", gemma_drafted));
  ModelEntry drafted_entry = Model("g-draft", true);
  drafted_entry.overrides["min_draft_confidence"] = 0.65;
  const ModelSettings drafted_settings = Resolved(drafted_entry, gemma_drafted);
  EXPECT_TRUE(KeyAppliesTo("min_draft_confidence", drafted_settings));
  EXPECT_TRUE(KeyAppliesTo("history_rows", drafted_settings));
  EXPECT_THAT(drafted_settings.Summary(), HasSubstr("min_draft_confidence=0.65 (override)"));
  const ModelSettings plain_gemma_settings = Resolved(Model("g"), gemma_facts);
  EXPECT_FALSE(KeyAppliesTo("min_draft_confidence", plain_gemma_settings));
  EXPECT_THAT(plain_gemma_settings.Summary(), Not(HasSubstr("min_draft_confidence=")));

  ArtifactFacts image_facts;
  image_facts.composition = true;
  EXPECT_TRUE(KeyAppliesTo("image_size", image_facts));
  EXPECT_TRUE(KeyAppliesTo("image_steps", image_facts));
  EXPECT_FALSE(KeyAppliesTo("context", image_facts));
  EXPECT_FALSE(KeyAppliesTo("draft_rows", image_facts));
  EXPECT_FALSE(KeyAppliesTo("history_rows", image_facts));
}

TEST(ModelSettings, DraftVocabularyUsesTheActualHeadRows) {
  auto facts = Facts("qwen4exp", "qwen4exp-mtp");
  facts.vocabulary = 100000;
  facts.drafter_head_rows = 100000;
  auto entry = Model("other-size", true);
  entry.overrides["draft_vocab"] = std::int64_t{100001};
  const auto capped = ResolveSettings(entry, facts, nullptr, false);
  ASSERT_TRUE(capped) << capped.error();
  EXPECT_EQ(capped->draft_vocab.value, 100000U);
  entry.overrides["draft_vocab"] = std::int64_t{100000};
  EXPECT_TRUE(ResolveSettings(entry, facts, nullptr, false));
}

// unqualified_verify_components vs unproved_exact_verify_components as
// ArtifactFactsOf derives them from a stored v1 spec: post-X3 kv_layer and
// side.per_layer are qualified for multi-row verify (unqualified_verify_components
// is false), while D-092 bit-for-bit exact_verify stays gated
// (unproved_exact_verify_components is true).
TEST(ModelSettings, ArtifactFactsGateKvSharedAndPerLayerOnlyForExactVerify) {
  namespace sp = llmp::spec;
  namespace fm = llmp::format;
  const std::filesystem::path scratch =
      std::filesystem::path(testing::TempDir()) / "model-settings-verify-components";
  std::error_code error;
  std::filesystem::remove_all(scratch, error);
  std::filesystem::create_directories(scratch, error);
  constexpr std::uint64_t kWidth = 32, kVocab = 64, kRow = 8;
  const auto dense = [](std::uint64_t k, std::uint64_t n) {
    return fm::TensorFormat{.encoding = fm::Encoding::kF32,
                            .layout = fm::Layout::kDense,
                            .shape = {.ne = {k, n, 1, 1}, .rank = 2}};
  };
  const auto vector = [](std::uint64_t n) {
    return fm::TensorFormat{.encoding = fm::Encoding::kF32,
                            .layout = fm::Layout::kDense,
                            .shape = {.ne = {n, 1, 1, 1}, .rank = 1}};
  };
  // A component's parameters by name and weights by role, as a stored spec
  // holds them.
  const auto sorted = [](sp::ComponentRef& c) {
    std::ranges::sort(c.params, {}, &sp::Param::name);
    std::ranges::sort(c.weights, {}, &sp::WeightBinding::role);
  };
  enum class Shape { kPlain, kKvShared, kPerLayer };
  const auto facts_of = [&](Shape shape) {
    sp::Stage s{.name = "target", .role = sp::StageRole::kTarget, .artifact = 0, .context = 4096};
    s.stream.width = kWidth;
    s.embedding = sp::ComponentRef{.kind = "embedding.token",
                                   .version = 1,
                                   .params = {{"scale", 1.0}},
                                   .weights = {{.role = "table", .tensor = "token_embd.weight"}}};
    std::vector<llmp::test::V1Resource> resources{{.name = "token_embd.weight",
                                                   .aliases = {"output.weight"},
                                                   .format = dense(kWidth, kVocab),
                                                   .rows = true}};
    const auto weight = [&](sp::ComponentRef& c, std::string role, std::string tensor,
                            fm::TensorFormat f, bool rows = false) {
      c.weights.push_back({.role = std::move(role), .tensor = tensor});
      resources.push_back({.name = std::move(tensor), .format = f, .rows = rows});
    };
    const std::uint32_t layers = shape == Shape::kPlain ? 1 : 2;
    for (std::uint32_t l = 0; l < layers; ++l) {
      sp::Layer layer;
      const std::string blk = std::format("blk.{}.", l);
      if (shape == Shape::kKvShared) {
        sp::ComponentRef a{.kind = "attention.dense",
                           .version = 1,
                           .params = {{"eps", 1e-6},
                                      {"heads", std::int64_t{4}},
                                      {"key_dim", std::int64_t{32}},
                                      {"kv_heads", std::int64_t{2}},
                                      {"placement", std::string("sandwich")},
                                      {"qk_norm", true},
                                      {"rope_base", 1e6},
                                      {"rope_dims", std::int64_t{32}},
                                      {"rope_freqs", false},
                                      {"rope_scale", 1.0},
                                      {"rotation", std::string("neox")},
                                      {"scale", 1.0},
                                      {"value_dim", std::int64_t{32}},
                                      {"window", std::int64_t{0}}}};
        if (l == 0) {
          a.params.push_back({"kv_tie", false});
          a.params.push_back({"v_norm", true});
        } else {
          a.params.push_back({"kv_layer", std::int64_t{0}});
        }
        weight(a, "norm", blk + "attn_norm.weight", vector(kWidth));
        weight(a, "output", blk + "attn_output.weight", dense(128, kWidth));
        weight(a, "post_norm", blk + "post_attention_norm.weight", vector(kWidth));
        weight(a, "q", blk + "attn_q.weight", dense(kWidth, 128));
        weight(a, "q_norm", blk + "attn_q_norm.weight", vector(32));
        if (l == 0) {
          weight(a, "k", blk + "attn_k.weight", dense(kWidth, 64));
          weight(a, "k_norm", blk + "attn_k_norm.weight", vector(32));
          weight(a, "v", blk + "attn_v.weight", dense(kWidth, 64));
        }
        sorted(a);
        layer.components.push_back(std::move(a));
      } else {
        sp::ComponentRef n{.kind = "norm.rms", .version = 1, .params = {{"eps", 0.00001}}};
        weight(n, "weight", blk + "attn_norm.weight", vector(kWidth));
        layer.components.push_back(std::move(n));
      }
      if (shape == Shape::kPerLayer) {
        sp::ComponentRef r{.kind = "residual.per_layer",
                           .version = 1,
                           .params = {{"activation", std::string("gelu_tanh")},
                                      {"eps", 1e-6},
                                      {"input", std::string("ple_input")},
                                      {"layers", static_cast<std::int64_t>(layers)},
                                      {"row", std::int64_t{kRow}}}};
        weight(r, "gate", blk + "inp_gate.weight", dense(kWidth, kRow));
        weight(r, "post_norm", blk + "post_norm.weight", vector(kWidth));
        weight(r, "projection", blk + "proj.weight", dense(kRow, kWidth));
        sorted(r);
        layer.components.push_back(std::move(r));
      }
      s.layers.push_back(std::move(layer));
    }
    if (shape == Shape::kPerLayer) {
      sp::SideInput side{.name = "ple_input",
                         .source = {.kind = "side.per_layer",
                                    .version = 1,
                                    .params = {{"eps", 1e-6},
                                               {"input_scale", 0.5},
                                               {"layers", static_cast<std::int64_t>(layers)},
                                               {"projection_scale", 0.125},
                                               {"row", std::int64_t{kRow}},
                                               {"table_scale", 2.0}}},
                         .layers = {0, 1}};
      weight(side.source, "projection", "per_layer_model_proj.weight",
             dense(kWidth, kRow * layers));
      weight(side.source, "projection_norm", "per_layer_proj_norm.weight", vector(kRow));
      weight(side.source, "table", "per_layer_token_embd.weight", dense(kRow * layers, kVocab),
             true);
      sorted(side.source);
      s.side.push_back(std::move(side));
    }
    s.heads.output = sp::ComponentRef{.kind = "head.linear",
                                      .version = 1,
                                      .params = {{"rows", std::int64_t{kVocab}}},
                                      .weights = {{.role = "weight", .tensor = "output.weight"}}};
    sp::ModelSpec model{.pipeline = sp::PipelineKind::kLlm, .stages = {std::move(s)}};
    sp::Canonicalize(model);
    llmp::test::V1Plan plan;
    plan.architecture = "unregistered_decoder";
    plan.spec = sp::ToJson(model);
    std::ranges::sort(resources, {}, &llmp::test::V1Resource::name);
    plan.groups = {llmp::test::V1Group{.kind = llmp::artifact::GroupKind::kTable,
                                       .resources = std::move(resources)}};
    const auto path = llmp::test::Publish(
        scratch / std::format("shape-{}", static_cast<int>(shape)), llmp::test::Render(plan));
    const auto opened = llmp::artifact::Artifact::Open(path);
    EXPECT_TRUE(opened.has_value()) << (opened ? "" : opened.error().ToString());
    if (!opened) return std::optional<std::pair<bool, bool>>();
    const auto facts = llmp::runtime::ArtifactFactsOf(*opened, nullptr);
    EXPECT_TRUE(facts.has_value()) << (facts ? "" : facts.error());
    return facts ? std::optional(std::pair{facts->unqualified_verify_components,
                                           facts->unproved_exact_verify_components})
                 : std::nullopt;
  };
  EXPECT_EQ(facts_of(Shape::kPlain), std::optional(std::pair{false, false}));
  EXPECT_EQ(facts_of(Shape::kKvShared), std::optional(std::pair{false, true}));
  EXPECT_EQ(facts_of(Shape::kPerLayer), std::optional(std::pair{false, true}));
}

TEST(ModelSettings, DerivePrefillChunkCombinesMoeSaturationPlaneAndBudget) {
  namespace sp = llmp::spec;
  const auto make_spec = [](std::uint64_t experts, std::uint64_t used, std::uint64_t hidden,
                            std::uint64_t expert_hidden, std::uint32_t max_ctx) {
    sp::Stage stage{};
    stage.name = "target";
    stage.context = max_ctx;
    stage.stream.width = hidden;
    stage.stream.streams = 1;
    sp::Layer layer{};
    if (experts > 1) {
      sp::ComponentRef moe{.kind = "ffn.moe", .version = 1};
      moe.params.push_back({"experts", static_cast<std::int64_t>(experts)});
      moe.params.push_back({"used", static_cast<std::int64_t>(used)});
      moe.params.push_back({"expert_hidden", static_cast<std::int64_t>(expert_hidden)});
      layer.components.push_back(std::move(moe));
    } else {
      sp::ComponentRef ffn{.kind = "ffn.glu", .version = 1};
      ffn.params.push_back({"hidden", static_cast<std::int64_t>(expert_hidden)});
      layer.components.push_back(std::move(ffn));
    }
    stage.layers.push_back(std::move(layer));
    return sp::ModelSpec{.pipeline = sp::PipelineKind::kLlm, .stages = {std::move(stage)}};
  };

  // (a) MoE saturation target:
  // Qwen3.8-like (E=512, U=8 -> E/U=64 -> 128*64 = 8192).
  const auto qwen_moe = make_spec(512, 8, 4096, 1024, 262144);
  EXPECT_EQ(llmp::runtime::DerivePrefillChunk(qwen_moe, 40960, 0), 8192U);
  // DeepSeek-like (E=256, U=8 -> E/U=32 -> 128*32 = 4096).
  const auto ds_moe = make_spec(256, 8, 7168, 2048, 1048576);
  EXPECT_EQ(llmp::runtime::DerivePrefillChunk(ds_moe, 65536, 0), 4096U);
  // Gemma4-like MoE (E=128, U=8 -> E/U=16 <= 16 -> 4096).
  const auto small_moe = make_spec(128, 8, 2048, 1024, 131072);
  EXPECT_EQ(llmp::runtime::DerivePrefillChunk(small_moe, 32768, 0), 4096U);
  // Dense model -> 4096.
  const auto dense = make_spec(0, 0, 4096, 14336, 131072);
  EXPECT_EQ(llmp::runtime::DerivePrefillChunk(dense, 32768, 0), 4096U);

  // (b) 32-bit mask plane cap (RE-037) via StagePrefillRows: at ctx=1,048,576
  // with an attention.dense f16 mask plane, 1024 * 1048576 * 2 = 2^31 > INT32_MAX,
  // so StagePrefillRows caps the chunk to 512; at ctx=524,288 it allows 1024.
  sp::Stage attn_stage{};
  attn_stage.name = "target";
  attn_stage.context = 1048576;
  attn_stage.stream.width = 4096;
  attn_stage.stream.streams = 1;
  attn_stage.embedding = sp::ComponentRef{.kind = "embedding.token",
                                          .version = 1,
                                          .params = {{"scale", 1.0}},
                                          .weights = {{.role = "table", .tensor = "emb.weight"}}};
  attn_stage.heads.output =
      sp::ComponentRef{.kind = "head.linear",
                       .version = 1,
                       .params = {{"rows", std::int64_t{64}}},
                       .weights = {{.role = "weight", .tensor = "out.weight"}}};
  {
    sp::ComponentRef attn{.kind = "attention.dense", .version = 1};
    attn.params.push_back({"placement", std::string("pre")});
    attn.params.push_back({"eps", 1e-6});
    attn.params.push_back({"heads", std::int64_t{32}});
    attn.params.push_back({"kv_heads", std::int64_t{8}});
    attn.params.push_back({"key_dim", std::int64_t{128}});
    attn.params.push_back({"value_dim", std::int64_t{128}});
    attn.params.push_back({"scale", 0.08838834764831845});
    attn.params.push_back({"window", std::int64_t{0}});
    attn.params.push_back({"rotation", std::string("neox")});
    attn.params.push_back({"rope_dims", std::int64_t{128}});
    attn.params.push_back({"rope_base", 1000000.0});
    attn.params.push_back({"rope_scale", 1.0});
    attn.params.push_back({"rope_freqs", false});
    attn.params.push_back({"qk_norm", false});
    attn.params.push_back({"kv_tie", false});
    attn.params.push_back({"v_norm", false});
    attn.weights.push_back({.role = "norm", .tensor = "blk.0.attn_norm.weight"});
    attn.weights.push_back({.role = "q", .tensor = "blk.0.attn_q.weight"});
    attn.weights.push_back({.role = "k", .tensor = "blk.0.attn_k.weight"});
    attn.weights.push_back({.role = "v", .tensor = "blk.0.attn_v.weight"});
    attn.weights.push_back({.role = "output", .tensor = "blk.0.attn_output.weight"});
    sp::Layer layer{};
    layer.components.push_back(std::move(attn));
    attn_stage.layers.push_back(std::move(layer));
  }
  sp::ModelSpec ds_attn{.pipeline = sp::PipelineKind::kLlm, .stages = {std::move(attn_stage)}};
  sp::Canonicalize(ds_attn);
  EXPECT_EQ(llmp::runtime::DerivePrefillChunk(ds_attn, 1048576, 0), 512U);
  EXPECT_EQ(llmp::runtime::DerivePrefillChunk(ds_attn, 524288, 0), 1024U);

  // Rounded selection saves the F32 score plane only through the block budget.
  sp::Stage indexed{.name = "target", .context = 262144};
  indexed.stream.width = 8;
  sp::ComponentRef mqa{.kind = "attention.mqa",
                       .params = {{"placement", std::string("none")},
                                  {"eps", 1e-6},
                                  {"heads", std::int64_t{2}},
                                  {"head_dim", std::int64_t{4}},
                                  {"rope_dims", std::int64_t{2}},
                                  {"rope_base", 10000.0},
                                  {"q_rank", std::int64_t{4}},
                                  {"o_rank", std::int64_t{4}},
                                  {"o_groups", std::int64_t{1}},
                                  {"window", std::int64_t{4}},
                                  {"ratio", std::int64_t{1}},
                                  {"indexer", true},
                                  {"no_ape", true},
                                  {"indexer_heads", std::int64_t{2}},
                                  {"index_dim", std::int64_t{4}},
                                  {"top_k", std::int64_t{2}},
                                  {"candidate_source_layer", std::int64_t{0}},
                                  {"candidate_topk_blocks", std::int64_t{2048}},
                                  {"candidate_block_size", std::int64_t{8}}}};
  indexed.layers.push_back({.components = {mqa}});
  sp::ModelSpec hierarchical{.stages = {indexed}};
  sp::Canonicalize(hierarchical);
  const auto scratch = [&](std::uint32_t context, bool rounded) {
    return llmp::runtime::PrefillScratchBound(hierarchical, context, 1024, rounded);
  };
  // The estimate includes 25% headroom on the additional plane.
  EXPECT_EQ(scratch(16384, false) - scratch(16384, true), 5ULL * 16384 * 1024);
  EXPECT_EQ(scratch(262144, true), scratch(262144, false));
  EXPECT_GT(scratch(262144, true), 6ULL * 262144 * 1024);

  // Context smaller than chunk_sat -> floored to power-of-2 <= context.
  EXPECT_EQ(llmp::runtime::DerivePrefillChunk(qwen_moe, 3000, 0), 2048U);

  // (c) Memory budget cap: tight free_workspace_budget halves chunk down to fit.
  const std::uint64_t scratch_4096 = llmp::runtime::PrefillScratchBound(qwen_moe, 40960, 4096);
  const std::uint64_t scratch_8192 = llmp::runtime::PrefillScratchBound(qwen_moe, 40960, 8192);
  ASSERT_GT(scratch_8192, scratch_4096);
  EXPECT_EQ(llmp::runtime::DerivePrefillChunk(qwen_moe, 40960, scratch_4096), 4096U);
  EXPECT_EQ(llmp::runtime::DerivePrefillChunk(qwen_moe, 40960, scratch_8192), 8192U);

  // Explicit user/config prefill_chunk override is preserved even with PrefillGeometry.
  ArtifactFacts geo_facts = Facts("qwen4exp");
  geo_facts.prefill_geometry = {.valid = true,
                                .experts = 512,
                                .experts_used = 8,
                                .hidden = 2560,
                                .streams = 1,
                                .moe_hidden_x_used = 8192};
  EXPECT_EQ(Resolved(Model("q"), geo_facts).prefill_chunk.value, 8192U);
  // (d) MoE L2 combine-buffer sizing: keeps [chunk, hidden] BF16 combine buffer
  // within <= 2 * l2_cache_bytes (<= 2 L2 passes), floored to a power-of-2 >= 1024.
  // Dense models (experts <= 1) have no MoE atomic combine buffer and are NOT clamped.
  constexpr std::uint64_t kL2_6MiB = 6ULL << 20U;
  constexpr std::uint64_t kL2_24MiB = 24ULL << 20U;
  constexpr std::uint64_t kL2_72MiB = 72ULL << 20U;
  // Qwen3.8-like MoE (E=512, U=8, hidden=2560): 24 MiB -> 8192 (<= 2 passes),
  // 6 MiB -> 2048 (<= 2 passes), 72 MiB -> 8192.
  const auto qwen_2560 = make_spec(512, 8, 2560, 1024, 262144);
  EXPECT_EQ(llmp::runtime::DerivePrefillChunk(qwen_2560, 40960, 0, kL2_24MiB), 8192U);
  EXPECT_EQ(llmp::runtime::DerivePrefillChunk(qwen_2560, 40960, 0, kL2_6MiB), 2048U);
  EXPECT_EQ(llmp::runtime::DerivePrefillChunk(qwen_2560, 40960, 0, kL2_72MiB), 8192U);
  // Wide-hidden MoE (DeepSeek-like, hidden=7168) on 6 MiB L2 clamps to 1024 floor.
  EXPECT_EQ(llmp::runtime::DerivePrefillChunk(ds_moe, 65536, 0, kL2_6MiB), 1024U);
  EXPECT_EQ(llmp::runtime::DerivePrefillChunk(ds_moe, 65536, 0, kL2_24MiB), 2048U);
  EXPECT_EQ(llmp::runtime::DerivePrefillChunk(ds_moe, 65536, 0, kL2_72MiB), 4096U);
  // Dense models (experts == 0 or 1, including wide hidden=8192) are NOT clamped by L2.
  const auto dense_8192 = make_spec(0, 0, 8192, 28672, 131072);
  const auto dense_one = make_spec(1, 1, 8192, 28672, 131072);
  EXPECT_EQ(llmp::runtime::DerivePrefillChunk(dense, 32768, 0, kL2_6MiB), 4096U);
  EXPECT_EQ(llmp::runtime::DerivePrefillChunk(dense, 32768, 0, kL2_24MiB), 4096U);
  EXPECT_EQ(llmp::runtime::DerivePrefillChunk(dense_8192, 32768, 0, kL2_6MiB), 4096U);
  EXPECT_EQ(llmp::runtime::DerivePrefillChunk(dense_8192, 32768, 0, kL2_24MiB), 4096U);
  EXPECT_EQ(llmp::runtime::DerivePrefillChunk(dense_one, 32768, 0, kL2_6MiB), 4096U);
  // Context smaller than floor still caps the chunk.
  EXPECT_EQ(llmp::runtime::DerivePrefillChunk(qwen_2560, 512, 0, kL2_6MiB), 512U);
  // ResolveSettings forwards device L2 cache size, while explicit overrides and
  // calibration always take precedence.
  const auto l2_24 = ResolveSettings(Model("q"), geo_facts, nullptr, false, false, kL2_24MiB);
  ASSERT_TRUE(l2_24.has_value());
  EXPECT_EQ(l2_24->prefill_chunk.value, 8192U);
  const auto l2_6 = ResolveSettings(Model("q"), geo_facts, nullptr, false, false, kL2_6MiB);
  ASSERT_TRUE(l2_6.has_value());
  EXPECT_EQ(l2_6->prefill_chunk.value, 2048U);
  ModelEntry custom = Model("q");
  custom.overrides["prefill_chunk"] = std::int64_t{8192};
  const auto overridden_l2 = ResolveSettings(custom, geo_facts, nullptr, false, false, kL2_6MiB);
  ASSERT_TRUE(overridden_l2.has_value());
  EXPECT_EQ(overridden_l2->prefill_chunk.value, 8192U);
  EXPECT_EQ(overridden_l2->prefill_chunk.source, SettingSource::kOverride);
  Calibration cal{};
  cal.prefill_chunk = 4096U;
  cal.basis = "calibrated";
  const auto calibrated_l2 = ResolveSettings(Model("q"), geo_facts, &cal, false, false, kL2_6MiB);
  ASSERT_TRUE(calibrated_l2.has_value());
  EXPECT_EQ(calibrated_l2->prefill_chunk.value, 4096U);
  EXPECT_EQ(calibrated_l2->prefill_chunk.source, SettingSource::kCalibrated);
}

TEST(ModelSettings, AllQualifiedContainersDefaultToHistoryRowsWhileExactVerifyStaysGgufOnly) {
  for (const char* container : {"gguf", "safetensors", "exl3", "mlx"}) {
    SCOPED_TRACE(container);
    // Gemma 4 (exact-verify-capable recipe on GGUF only) across all 4 containers.
    auto g4 = Facts("gemma4");
    g4.container = container;
    g4.attention_head_dims = {256, 512};
    const auto g4_res = ResolveSettings(Model("g4"), g4, nullptr, false);
    ASSERT_TRUE(g4_res) << g4_res.error();
    EXPECT_EQ(g4_res->history_rows.value, 15U);
    EXPECT_EQ(g4_res->exact_verify_qualified, std::string_view(container) == "gguf");

    // exact_verify = true succeeds only on GGUF (dropping default history_rows to 7)
    // and is refused on safetensors / exl3 / mlx.
    ModelEntry exact_entry = Model("g4-exact");
    exact_entry.overrides["exact_verify"] = true;
    const auto g4_exact = ResolveSettings(exact_entry, g4, nullptr, false);
    if (std::string_view(container) == "gguf") {
      ASSERT_TRUE(g4_exact) << g4_exact.error();
      EXPECT_TRUE(g4_exact->exact_verify.value);
      EXPECT_TRUE(g4_exact->exact_verify_qualified);
      EXPECT_EQ(g4_exact->history_rows.value, 7U);
    } else {
      ASSERT_FALSE(g4_exact);
      EXPECT_THAT(g4_exact.error(), HasSubstr("exact_verify is qualified only"));
    }

    // Qwen3.5 (default recipe) across all 4 containers defaults to 15 and never exact_verify.
    auto q35 = Facts("qwen35");
    q35.container = container;
    q35.context_ceiling = 32768;
    q35.attention_head_dims = {256};
    const auto q35_res = ResolveSettings(Model("q35"), q35, nullptr, false);
    ASSERT_TRUE(q35_res) << q35_res.error();
    EXPECT_EQ(q35_res->history_rows.value, 15U);
    EXPECT_FALSE(q35_res->exact_verify_qualified);
  }
}

TEST(ModelSettings, DerivePrefillChunkReaches8192ForHighSparsityMoeWithinThreeL2Passes) {
  auto ultra_sparse = Facts("glm5_next");
  ultra_sparse.context_ceiling = 32768;
  ultra_sparse.prefill_geometry = {
      .valid = true, .experts = 288, .experts_used = 8, .hidden = 4096};

  constexpr std::uint64_t kL2_24MiB = std::uint64_t{24} << 20U;
  constexpr std::uint64_t kL2_6MiB = std::uint64_t{6} << 20U;

  // 288/8 -> ChunkSaturationTarget = 8192; 3 * 24 MiB / (4096 * 2) = 9216 -> 8192.
  const auto res_24 =
      ResolveSettings(Model("glm5"), ultra_sparse, nullptr, false, false, kL2_24MiB);
  ASSERT_TRUE(res_24.has_value()) << res_24.error();
  EXPECT_EQ(res_24->prefill_chunk.value, 8192U);
  EXPECT_EQ(res_24->prefill_chunk.source, SettingSource::kFallback);

  // Small 6 MiB L2 stays bounded (3 * 6 MiB / 8192 = 2304 -> 2048).
  const auto res_6 = ResolveSettings(Model("glm5"), ultra_sparse, nullptr, false, false, kL2_6MiB);
  ASSERT_TRUE(res_6.has_value()) << res_6.error();
  EXPECT_EQ(res_6->prefill_chunk.value, 2048U);
}

}  // namespace
