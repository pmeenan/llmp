// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The approved checkpoints as data (runtime/approvals.h, D-109) against the
// published v1 store (LLMP_TEST_V1_STORE; by default the models directory's
// `artifacts`; its absence fails: a models run needs it):
//
//   - every pinned spec digest is the stored one, and every drafter pin the
//     composition the drafter's kept metadata gives;
//   - every artifact and drafter inventory is admitted; other targets
//     pair only when the declared architecture and actual tensor geometry agree;
//   - every image pipeline's composition is admitted with its components
//     (their sources, inventories and specs, its family spec the pinned one);
//   - every served family's default configuration (with and without its
//     drafter) resolves to settings its approval admits.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "artifact/composition.h"
#include "base/json.h"
#include "base/sha256.h"
#include "components/step.h"
#include "config/node_config.h"
#include "format/layout.h"
#include "runtime/approvals.h"
#include "runtime/component_admission.h"
#include "runtime/component_admission_internal.h"
#include "runtime/model_settings.h"
#include "spec/mapping.h"
#include "spec/stored.h"
#include "v1_frozen.h"

namespace {
namespace rt = llmp::runtime;
namespace sp = llmp::spec;

// A model entry with its defaults: the artifact and drafter alone.
llmp::config::ModelEntry DefaultEntry(std::string id, std::string drafter = {}) {
  llmp::config::ModelEntry entry;
  entry.name = "model";
  entry.artifact = std::move(id);
  if (!drafter.empty()) entry.drafter = std::move(drafter);
  return entry;
}

TEST(ApprovalsModels, PublishedArtifactsAndPairsMatchTheirPinnedSpecs) {
  const auto store = llmp::test_support::V1Store();
  // The IDs and pairs are the pinned in-tree map's; only the artifacts come
  // from the store.
  const auto pinned = llmp::test_support::V1IdsPath();
  const auto names = llmp::test_support::ReadStringMap(pinned, "artifacts");
  ASSERT_FALSE(names.empty()) << "no pinned v1 IDs at " << pinned;
  // Absent artifacts are listed and skipped; the present ones are checked.
  std::string absent;
  std::size_t targets = 0, drafters = 0, served = 0, pipelines = 0, image_components = 0,
              speech_pipelines = 0, speech_components = 0, encoders = 0;
  for (const auto& [v0, v1] : names) {
    SCOPED_TRACE(v1);
    // An image or speech pipeline's composition: it and its components
    // admitted together, its stored spec the pinned one.
    {
      std::string missing = llmp::test_support::AbsentPublishedOf(v1);
      if (missing.empty())
        if (auto parts = llmp::artifact::OpenComposition(std::filesystem::path(store) / v1, v1))
          for (const auto& c : parts->components())
            missing += llmp::test_support::AbsentPublishedOf(c.artifact);
      if (!missing.empty()) {
        absent += missing;
        continue;
      }
    }
    if (auto composition = llmp::artifact::OpenComposition(std::filesystem::path(store) / v1, v1)) {
      std::vector<llmp::artifact::Artifact> opened;
      for (const auto& c : composition->components()) {
        auto a = rt::OpenInstalled(store, c.artifact);
        ASSERT_TRUE(a) << a.error();
        opened.push_back(std::move(*a));
      }
      std::vector<const llmp::artifact::Artifact*> components;
      for (const auto& a : opened) components.push_back(&a);
      if (sp::FindImageMapping(composition->architecture()) != nullptr) {
        auto admitted = rt::ReadImageAdmission(*composition, components);
        ASSERT_TRUE(admitted) << admitted.error();
        if (admitted->approval == nullptr) {
          // Its components' checks below name the pin that differs.
          ADD_FAILURE() << "the composition matches no image approval's pins";
          ++pipelines;
          continue;
        }
        EXPECT_EQ(admitted->approval, &rt::ImageApprovals().front());
        EXPECT_EQ(llmp::base::ToHex(admitted->family.Digest()), admitted->approval->spec);
        ++pipelines;
        continue;
      }
      auto admitted = rt::ReadPipelineAdmission(*composition, components);
      ASSERT_TRUE(admitted) << admitted.error();
      if (admitted->stages.kind == sp::PipelineKind::kSpeech) {
        if (admitted->speech_approval == nullptr) {
          ADD_FAILURE() << "the speech composition matches no speech approval's pins";
        } else {
          EXPECT_EQ(admitted->speech_approval,
                    rt::FindSpeechApprovalNamed(admitted->speech_approval->name));
          EXPECT_EQ(llmp::base::ToHex(admitted->spec.Digest()), admitted->speech_approval->spec);
        }
        ++speech_pipelines;
        continue;
      }
      ADD_FAILURE() << "unexpected composition pipeline kind for " << composition->architecture();
      continue;
    }
    auto artifact = rt::OpenInstalled(store, v1);
    if (!artifact) {
      ADD_FAILURE() << artifact.error();  // and on to the next artifact
      continue;
    }
    const auto stored_spec = sp::StoredSpec(*artifact);
    const bool is_encoder_stage = stored_spec && stored_spec->stages.size() == 1 &&
                                  stored_spec->stages.front().role == sp::StageRole::kEncoder;
    if (is_encoder_stage &&
        rt::FindEncoderApproval(artifact->model().architecture, artifact->sources()) != nullptr) {
      // A vision or audio encoder (D-129): admitted alone, its pins the approval's.
      auto encoder = rt::ReadEncoderAdmission(*artifact);
      EXPECT_TRUE(encoder) << (encoder ? "" : encoder.error());
      ++encoders;
      continue;
    }
    const rt::Approval* approval =
        rt::FindApproval(artifact->model().architecture, artifact->sources());
    if (approval == nullptr) {
      // An image or speech pipeline's component, admitted with its composition above.
      const rt::Approval* want = nullptr;
      bool is_speech_component = false;
      for (const auto& p : rt::ImageApprovals())
        for (const rt::Approval& c : p.components)
          if (c.architecture == artifact->model().architecture &&
              rt::SourcesMatch(c.sources, artifact->sources()))
            want = &c;
      if (want == nullptr) {
        auto stored_comp = sp::StoredSpec(*artifact);
        const std::string comp_spec = stored_comp ? llmp::base::ToHex(stored_comp->Digest()) : "";
        for (const auto& p : rt::SpeechApprovals())
          for (const rt::SpeechComponentApproval& c : p.components)
            if (c.artifact.architecture == artifact->model().architecture &&
                c.artifact.spec == comp_spec &&
                rt::SourcesMatch(c.artifact.sources, artifact->sources())) {
              want = &c.artifact;
              is_speech_component = true;
            }
      }
      const bool component = want != nullptr;
      EXPECT_TRUE(component) << "no approval names it";
      if (want != nullptr) {
        // Its pinned native inventory is the artifact's (the digest a
        // re-import changes; the composition's admission does not say which).
        auto source = sp::SourceOf(*artifact);
        ASSERT_TRUE(source) << source.error();
        auto inventory = rt::internal::CheckInventory(*source, *want);
        EXPECT_TRUE(inventory) << want->name << ": " << (inventory ? "" : inventory.error());
      }
      if (is_speech_component) {
        ++speech_components;
      } else {
        image_components += component ? 1 : 0;
      }
      continue;
    }
    if (approval->drafter) {
      EXPECT_TRUE(rt::CheckComponentArtifactAdmission(*artifact));
      auto stored = sp::StoredSpec(*artifact);
      ASSERT_TRUE(stored) << stored.error();
      auto source = sp::SourceOf(*artifact);
      ASSERT_TRUE(source) << source.error();
      auto inventory = rt::CheckComponentDrafterAdmission(*stored, *source, artifact->sources());
      EXPECT_TRUE(inventory) << (inventory ? "" : inventory.error());
      ++drafters;
      continue;
    }
    auto admitted = rt::ReadComponentAdmission(*artifact);
    if (!admitted) {
      ADD_FAILURE() << admitted.error();  // and on to the next artifact
      continue;
    }
    EXPECT_EQ(admitted->approval, approval);
    EXPECT_EQ(llmp::base::ToHex(admitted->model.Digest()), approval->spec);
    // Its pinned inventory and transform records are the artifact's.
    auto inventory = rt::internal::CheckInventory(admitted->source, *approval);
    EXPECT_TRUE(inventory) << (inventory ? "" : inventory.error());
    const auto relayouts = artifact->relayouts();
    EXPECT_EQ(relayouts.size(), approval->relayouts.size());
    for (std::size_t i = 0; i < std::min(relayouts.size(), approval->relayouts.size()); ++i) {
      std::vector<std::string_view> sorted(relayouts[i].tensors.begin(),
                                           relayouts[i].tensors.end());
      std::ranges::sort(sorted);
      llmp::base::Sha256 hash;
      for (const std::string_view t : sorted) hash.Update(t).Update("\n");
      EXPECT_EQ(llmp::format::Info(relayouts[i].from).name, approval->relayouts[i].name);
      EXPECT_EQ(sorted.size(), approval->relayouts[i].tensors);
      EXPECT_EQ(llmp::base::ToHex(hash.Finish()), approval->relayouts[i].digest);
    }
    ++targets;
    // Its default configuration starts within its approval.
    if (rt::RecipeOf(approval->architecture) != nullptr) {
      auto facts = rt::ArtifactFactsOf(*artifact, nullptr, "f16");
      ASSERT_TRUE(facts) << facts.error();
      auto settings = rt::ResolveSettings(DefaultEntry(v1), *facts, nullptr, false);
      ASSERT_TRUE(settings) << settings.error();
      auto policy = rt::ComponentAdmissionPolicy(
          admitted->model, admitted->source, artifact->sources(),
          {.context = settings->context.value, .slots = settings->max_slots.value});
      EXPECT_TRUE(policy) << (policy ? "" : policy.error()) << " at context "
                          << settings->context.value << " and " << settings->max_slots.value
                          << " owners";
      ++served;
    }
  }
  // The counts and pairs below are the whole pinned store's.
  if (!absent.empty()) GTEST_SKIP() << absent;
  EXPECT_GE(targets, 1U);
  EXPECT_GE(drafters, 1U);
  EXPECT_GE(served, 1U);
  EXPECT_GE(pipelines, 1U);
  EXPECT_EQ(image_components, 3 * pipelines);
  EXPECT_EQ(speech_pipelines, rt::SpeechApprovals().size());
  std::vector<std::tuple<std::string_view, std::string_view, std::string_view, std::string>>
      unique_speech_components;
  for (const auto& p : rt::SpeechApprovals()) {
    for (const auto& c : p.components) {
      llmp::base::Sha256 src_hash;
      for (const auto& s : c.artifact.sources) {
        src_hash.Update(s.name).Update(":").Update(s.sha256).Update("\n");
      }
      unique_speech_components.emplace_back(c.artifact.architecture, c.artifact.spec,
                                            c.artifact.inventory,
                                            llmp::base::ToHex(src_hash.Finish()));
    }
  }
  std::ranges::sort(unique_speech_components);
  const auto dupes = std::ranges::unique(unique_speech_components);
  unique_speech_components.erase(dupes.begin(), dupes.end());
  EXPECT_EQ(speech_components, unique_speech_components.size());
  EXPECT_EQ(encoders, rt::EncoderApprovals().size());

  // The pairs: "compositions" holds {name: {target, drafter}}.
  const auto ids = llmp::test_support::ReadWhole(pinned);
  ASSERT_TRUE(ids);
  auto parsed = llmp::base::json::Parse(*ids);
  ASSERT_TRUE(parsed);
  const auto pairs = parsed->root().find("compositions");
  ASSERT_TRUE(pairs && pairs->is_object());
  ASSERT_GE(pairs->size(), 1U);
  for (std::size_t i = 0; i < pairs->size(); ++i) {
    SCOPED_TRACE(pairs->key(i));
    const auto pair = pairs->member(i);
    const auto target_id = pair.find("target");
    const auto drafter_id = pair.find("drafter");
    ASSERT_TRUE(target_id && drafter_id);
    auto target = rt::OpenInstalled(store, std::string(target_id->string()));
    auto drafter = rt::OpenInstalled(store, std::string(drafter_id->string()));
    ASSERT_TRUE(target && drafter);
    auto facts = rt::ArtifactFactsOf(*target, &*drafter, "f16");
    ASSERT_TRUE(facts) << facts.error();
    EXPECT_TRUE(facts->composed_spec.has_value()) << facts->composed_spec_error;
    EXPECT_TRUE(facts->composed_spec_error.empty()) << facts->composed_spec_error;
    // Its default configuration, speculating, starts within both approvals.
    auto settings = rt::ResolveSettings(
        DefaultEntry(std::string(target_id->string()), std::string(drafter_id->string())), *facts,
        nullptr, false);
    ASSERT_TRUE(settings) << settings.error();
    EXPECT_TRUE(settings->speculation.value);
    auto admitted = rt::ReadComponentAdmission(*target);
    ASSERT_TRUE(admitted) << admitted.error();
    const llmp::spec::Envelope envelope{.context = settings->context.value,
                                        .slots = settings->max_slots.value};
    auto policy = rt::ComponentAdmissionPolicy(admitted->model, admitted->source, target->sources(),
                                               envelope);
    EXPECT_TRUE(policy) << (policy ? "" : policy.error());
    auto drafter_envelope = rt::ComponentDrafterEnvelope(envelope);
    EXPECT_TRUE(drafter_envelope) << (drafter_envelope ? "" : drafter_envelope.error());
    auto stored = sp::StoredSpec(*drafter);
    ASSERT_TRUE(stored) << stored.error();
    auto source = sp::SourceOf(*drafter);
    ASSERT_TRUE(source) << source.error();
    const rt::Approval* approval =
        rt::FindApproval(drafter->model().architecture, drafter->sources());
    ASSERT_NE(approval, nullptr);
    auto from_stored = sp::ComposeStoredDrafter(admitted->model, *stored);
    ASSERT_TRUE(from_stored) << from_stored.error();
    EXPECT_EQ(llmp::base::ToHex(from_stored->Digest()), approval->spec) << sp::ToJson(*from_stored);
    // Pair names qualify a measured composition; architecture and tensor
    // geometry decide whether another target can compose the same drafter.
    for (const auto& [v0, v1] : names) {
      SCOPED_TRACE(v1);
      if (v1 == target_id->string() || v1 == drafter_id->string()) continue;
      // An image pipeline's composition is no target.
      if (llmp::artifact::OpenComposition(std::filesystem::path(store) / v1, v1)) continue;
      auto other = rt::OpenInstalled(store, v1);
      ASSERT_TRUE(other);
      const rt::Approval* a = rt::FindApproval(other->model().architecture, other->sources());
      if (a == nullptr || a->drafter) continue;
      auto other_model = sp::StoredSpec(*other);
      auto other_source = sp::SourceOf(*other);
      ASSERT_TRUE(other_model && other_source);
      auto composed = sp::ComposeStoredDrafter(*other_model, *stored);
      if (other_model->stages.front().stream.width != admitted->model.stages.front().stream.width) {
        if (composed) {
          const std::array<std::span<const sp::SourceTensor>, 2> tables{other_source->tensors,
                                                                        source->tensors};
          EXPECT_FALSE(llmp::components::ValidateSpec(*composed, tables))
              << "different target widths must not silently compose: " << v1;
        }
        continue;
      }
      // Qwen's converted and native targets have the same semantic geometry.
      // They exercise the actual stored target + existing native MTP artifact.
      if (a->architecture == "qwen4exp") {
        ASSERT_TRUE(composed) << composed.error();
        const std::array<std::span<const sp::SourceTensor>, 2> tables{other_source->tensors,
                                                                      source->tensors};
        const auto validated = llmp::components::ValidateSpec(*composed, tables);
        EXPECT_TRUE(validated) << (validated ? "" : validated.error());
        const auto admission = rt::CheckComposedAdmission(*composed, *other, *drafter);
        EXPECT_TRUE(admission) << (admission ? "" : admission.error());
      }
    }
  }
}

TEST(ApprovalsModels, ApprovedSpeechPipelinesMatchPublishedStore) {
  const auto store = llmp::test_support::V1Store();
  std::string absent;
  ASSERT_FALSE(rt::SpeechApprovals().empty());
  for (const rt::SpeechApproval& approval : rt::SpeechApprovals()) {
    SCOPED_TRACE(approval.name);
    const auto id = llmp::test_support::V1IdNamed(approval.name);
    ASSERT_TRUE(id.has_value()) << "no pinned v1 ID named " << approval.name;
    {
      std::string missing = llmp::test_support::AbsentPublishedOf(approval.name);
      if (missing.empty())
        if (auto parts = llmp::artifact::OpenComposition(std::filesystem::path(store) / *id, *id))
          for (const auto& c : parts->components())
            missing += llmp::test_support::AbsentPublishedOf(c.artifact);
      if (!missing.empty()) {
        absent += missing;
        continue;
      }
    }
    auto composition = llmp::artifact::OpenComposition(std::filesystem::path(store) / *id, *id);
    ASSERT_TRUE(composition) << composition.error().ToString();
    std::vector<llmp::artifact::Artifact> opened;
    for (const auto& c : composition->components()) {
      auto a = rt::OpenInstalled(store, c.artifact);
      ASSERT_TRUE(a) << a.error();
      opened.push_back(std::move(*a));
    }
    std::vector<const llmp::artifact::Artifact*> components;
    for (const auto& a : opened) components.push_back(&a);
    auto admitted = rt::ReadPipelineAdmission(*composition, components);
    ASSERT_TRUE(admitted) << admitted.error();
    EXPECT_EQ(admitted->stages.kind, sp::PipelineKind::kSpeech);
    ASSERT_NE(admitted->speech_approval, nullptr)
        << "speech composition " << *id << " failed speech approval verification";
    EXPECT_EQ(admitted->speech_approval, &approval);
    EXPECT_EQ(llmp::base::ToHex(admitted->spec.Digest()), approval.spec);
  }
  if (!absent.empty()) GTEST_SKIP() << absent;
}

}  // namespace
