// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The approved checkpoints as data (runtime/approvals.h, D-109): the table's
// own rules and its lookups, and the recipes that say what is served.

#include "runtime/approvals.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "artifact/artifact.h"
#include "base/bytes.h"
#include "format/layout.h"
#include "runtime/component_admission.h"
#include "spec/mapping.h"

namespace {
namespace rt = llmp::runtime;

bool Hex64(std::string_view text) {
  return text.size() == 64 && std::ranges::all_of(text, [](char c) {
           return std::isdigit(static_cast<unsigned char>(c)) || (c >= 'a' && c <= 'f');
         });
}

TEST(Approvals, EveryEntryIsCompleteUniqueAndPairedWithAnApprovedTarget) {
  std::set<std::string_view> names;
  for (const rt::Approval& a : rt::Approvals()) {
    SCOPED_TRACE(a.name);
    EXPECT_TRUE(names.insert(a.name).second) << "a name twice";
    EXPECT_FALSE(a.label.empty());
    const llmp::spec::Mapping* mapping = llmp::spec::FindMapping(a.architecture);
    ASSERT_NE(mapping, nullptr);
    EXPECT_EQ(mapping->role == llmp::spec::StageRole::kDrafter, a.drafter);
    EXPECT_FALSE(a.sources.empty());
    for (const rt::SourceReceipt& r : a.sources) {
      EXPECT_FALSE(r.name.empty());
      EXPECT_TRUE(Hex64(r.sha256)) << r.name;
      EXPECT_NE(r.bytes, 0U) << r.name;
    }
    EXPECT_TRUE(Hex64(a.inventory));
    EXPECT_GT(a.tensors, a.arrays);
    EXPECT_NE(a.max_context, 0U);
    EXPECT_NE(a.max_slots, 0U);
    // Every entry pins the spec it executes.
    EXPECT_TRUE(Hex64(a.spec));
    // Its transforms' records: a fold's in the folds' order, digests whole.
    if (!a.fold_tensors.empty()) {
      ASSERT_EQ(a.fold_tensors.size(), a.folds.size());
      for (std::size_t i = 0; i < a.folds.size(); ++i) {
        EXPECT_EQ(a.fold_tensors[i].name, a.folds[i]);
        EXPECT_NE(a.fold_tensors[i].tensors, 0U);
        EXPECT_TRUE(Hex64(a.fold_tensors[i].digest));
      }
    }
    for (const rt::ApprovedTransform& r : a.relayouts) {
      EXPECT_TRUE(llmp::format::LayoutByName(r.name).has_value()) << r.name;
      EXPECT_NE(r.tensors, 0U);
      EXPECT_TRUE(Hex64(r.digest));
    }
    // A named mapping is one of the architecture's (its role's).
    if (a.mapping != nullptr) {
      EXPECT_EQ(a.mapping().architecture, a.architecture);
      EXPECT_EQ(a.mapping().role == llmp::spec::StageRole::kDrafter, a.drafter);
    }
    if (a.drafter) {
      const rt::Approval* target = rt::FindApprovalNamed(a.target);
      ASSERT_NE(target, nullptr) << a.target;
      EXPECT_FALSE(target->drafter);
      EXPECT_FALSE(a.spec.empty()) << "a stored drafter's composition is always pinned";
    } else {
      EXPECT_TRUE(a.target.empty());
    }
  }
}

TEST(Approvals, LookupNeedsTheWholeSourceIdentity) {
  const rt::Approval* gemma2 = rt::FindApprovalNamed("gemma-2-2b-it-q8_0");
  ASSERT_NE(gemma2, nullptr);
  llmp::artifact::Source source{.name = std::string(gemma2->sources[0].name),
                                .bytes = llmp::base::Bytes(gemma2->sources[0].bytes)};
  for (std::size_t i = 0; i < source.sha256.size(); ++i)
    source.sha256[i] = static_cast<std::uint8_t>(
        std::stoul(std::string(gemma2->sources[0].sha256.substr(2 * i, 2)), nullptr, 16));
  std::array<llmp::artifact::Source, 1> sources{source};
  EXPECT_EQ(rt::FindApproval("gemma2", sources), gemma2);
  EXPECT_EQ(rt::FindApproval("gemma3", sources), nullptr);
  sources[0].sha256[0] ^= 1;
  EXPECT_EQ(rt::FindApproval("gemma2", sources), nullptr);
  sources[0] = source;
  sources[0].bytes = llmp::base::Bytes(source.bytes.value() + 1);
  EXPECT_EQ(rt::FindApproval("gemma2", sources), nullptr);
  EXPECT_EQ(rt::FindApproval("gemma2", std::span<const llmp::artifact::Source>{}), nullptr);
}

// A native import records its checkpoint's own model type; a source dialect
// of the approval's mapping names its canonical architecture, after the
// receipts match exactly.
TEST(Approvals, LookupAcceptsTheMappingsSourceDialects) {
  const rt::Approval* mlx = rt::FindApprovalNamed("qwen3.8-flash-next-mlx");
  ASSERT_NE(mlx, nullptr);
  std::vector<llmp::artifact::Source> sources;
  for (const rt::SourceReceipt& r : mlx->sources) {
    llmp::artifact::Source source{.name = std::string(r.name), .bytes = llmp::base::Bytes(r.bytes)};
    for (std::size_t i = 0; i < source.sha256.size(); ++i)
      source.sha256[i] = static_cast<std::uint8_t>(
          std::stoul(std::string(r.sha256.substr(2 * i, 2)), nullptr, 16));
    sources.push_back(std::move(source));
  }
  EXPECT_EQ(rt::FindApproval("qwen4exp", sources), mlx);
  EXPECT_EQ(rt::FindApproval("qwen4_exp", sources), mlx);
  EXPECT_EQ(rt::FindApproval("qwen3_8_flash_next", sources), mlx);
  EXPECT_EQ(rt::FindApproval("qwen35", sources), nullptr);
  EXPECT_EQ(rt::FindApproval("qwen4exp-mtp", sources), nullptr);
  sources.pop_back();
  EXPECT_EQ(rt::FindApproval("qwen4_exp", sources), nullptr);
}

TEST(Approvals, EveryServedArchitectureHasARecipeAndEveryDrafterADraftingOne) {
  for (const llmp::spec::Mapping* m : llmp::spec::Mappings()) {
    SCOPED_TRACE(m->architecture);
    if (m->pipeline == llmp::spec::PipelineKind::kImage) {
      EXPECT_NE(m->stage_recipe, nullptr);
      EXPECT_EQ(m->serving, nullptr);
      EXPECT_EQ(llmp::spec::ServingRecipeOf(*m), nullptr);
      EXPECT_EQ(m->draft, nullptr);
      EXPECT_FALSE(rt::OnComponentEngine(m->architecture));
      continue;
    }
    if (m->role == llmp::spec::StageRole::kDrafter) {
      EXPECT_EQ(m->serving, nullptr);
      EXPECT_EQ(llmp::spec::ServingRecipeOf(*m), nullptr);
      ASSERT_NE(m->draft, nullptr);
      if (m->draft->shape == llmp::spec::DraftRecipe::Shape::kBlock) {
        EXPECT_FALSE(m->draft->depth_key.empty());
        // DSpark fills its block via f_rnn / markov_rnn rather than a mask token.
        if (m->architecture != "inkling2_dspark") EXPECT_FALSE(m->draft->fill_key.empty());
      }
      if (m->draft->shape == llmp::spec::DraftRecipe::Shape::kAnchored)
        EXPECT_NE(m->draft->depth, 0U);
    } else {
      const llmp::spec::ServingRecipe* recipe = llmp::spec::ServingRecipeOf(*m);
      ASSERT_NE(recipe, nullptr);
      // 0 rows: the engine's measured default chunk (D2f-2d); the chunk a
      // model resolves to is never zero.
      EXPECT_NE(recipe->prefill_rows != 0 ? recipe->prefill_rows
                                          : llmp::spec::kDefaultServingRecipe.prefill_rows,
                0U);
      EXPECT_FALSE(recipe->name.empty());
      if (m->serving == nullptr) {
        EXPECT_EQ(recipe, &llmp::spec::kDefaultServingRecipe);
      }
    }
    EXPECT_TRUE(rt::OnComponentEngine(m->architecture));
  }
}

// The chat route's slices are each recipe's, whatever template renders:
// Gemma 4's thought channel and tools off with their openers ending a reply,
// DeepSeek V4 thinking by default, everyone else's whole template.
TEST(Approvals, ChatSlicesAreTheRecipes) {
  const auto* gemma4 = llmp::spec::FindMapping("gemma4")->serving;
  EXPECT_FALSE(gemma4->chat_thinking);
  EXPECT_FALSE(gemma4->chat_tools);
  EXPECT_EQ(gemma4->chat_stops.size(), 2U);
  EXPECT_FALSE(gemma4->default_thinking.has_value());
  const auto* dsv4 = llmp::spec::FindMapping("deepseek4")->serving;
  EXPECT_TRUE(dsv4->chat_thinking && dsv4->chat_tools && dsv4->chat_stops.empty());
  EXPECT_EQ(dsv4->default_thinking, std::optional<bool>(true));
  for (const std::string_view arch : {"gemma2", "gemma3", "qwen4exp"}) {
    const auto* r = llmp::spec::FindMapping(arch)->serving;
    EXPECT_TRUE(r->chat_thinking && r->chat_tools && r->chat_stops.empty()) << arch;
    EXPECT_FALSE(r->default_thinking.has_value()) << arch;
  }
}

TEST(Approvals, EverySpeechApprovalIsCompleteAndUnique) {
  std::set<std::string_view> names;
  std::set<std::string_view> component_names;
  for (const rt::SpeechApproval& a : rt::SpeechApprovals()) {
    SCOPED_TRACE(a.name);
    EXPECT_TRUE(names.insert(a.name).second) << "a speech approval name twice";
    EXPECT_EQ(rt::FindSpeechApprovalNamed(a.name), &a);
    EXPECT_FALSE(a.label.empty());
    EXPECT_FALSE(a.architecture.empty());
    EXPECT_TRUE(Hex64(a.spec));
    for (const rt::SourceReceipt& r : a.sources) {
      EXPECT_FALSE(r.name.empty());
      EXPECT_TRUE(Hex64(r.sha256)) << r.name;
      EXPECT_NE(r.bytes, 0U) << r.name;
    }
    ASSERT_FALSE(a.components.empty());
    std::set<std::string_view> roles;
    for (const rt::SpeechComponentApproval& c : a.components) {
      SCOPED_TRACE(c.role);
      EXPECT_FALSE(c.role.empty());
      EXPECT_TRUE(roles.insert(c.role).second) << "duplicate component role";
      EXPECT_TRUE(component_names.insert(c.artifact.name).second) << "duplicate component name";
      EXPECT_FALSE(c.artifact.label.empty());
      EXPECT_FALSE(c.artifact.architecture.empty());
      EXPECT_FALSE(c.artifact.container.empty());
      EXPECT_FALSE(c.artifact.drafter);
      EXPECT_EQ(c.artifact.policy, rt::ApprovedPolicy::kNone);
      EXPECT_FALSE(c.artifact.sources.empty());
      for (const rt::SourceReceipt& r : c.artifact.sources) {
        EXPECT_FALSE(r.name.empty());
        EXPECT_TRUE(Hex64(r.sha256)) << r.name;
        EXPECT_NE(r.bytes, 0U) << r.name;
      }
      EXPECT_GT(c.artifact.tensors, c.artifact.arrays);
      EXPECT_TRUE(Hex64(c.artifact.inventory));
      EXPECT_TRUE(Hex64(c.artifact.spec));
      if (!c.artifact.fold_tensors.empty()) {
        ASSERT_EQ(c.artifact.fold_tensors.size(), c.artifact.folds.size());
        for (std::size_t i = 0; i < c.artifact.folds.size(); ++i) {
          EXPECT_EQ(c.artifact.fold_tensors[i].name, c.artifact.folds[i]);
          EXPECT_NE(c.artifact.fold_tensors[i].tensors, 0U);
          EXPECT_TRUE(Hex64(c.artifact.fold_tensors[i].digest));
        }
      }
      for (const rt::ApprovedTransform& r : c.artifact.relayouts) {
        EXPECT_TRUE(llmp::format::LayoutByName(r.name).has_value()) << r.name;
        EXPECT_NE(r.tensors, 0U);
        EXPECT_TRUE(Hex64(r.digest));
      }
    }
  }
  EXPECT_EQ(rt::FindSpeechApprovalNamed("no-such-speech-model"), nullptr);
  EXPECT_EQ(rt::FindSpeechApproval("KokoroModel", {}, {}, {}), nullptr);
}

TEST(Approvals, PerformanceStatusIsTrackedSeparatelyFromServingApproval) {
  std::size_t qualified = 0;
  std::size_t unresolved = 0;
  std::size_t unmeasured = 0;
  std::size_t slower = 0;
  auto count_status = [&](rt::PerformanceStatus status) {
    switch (status) {
      case rt::PerformanceStatus::kQualified:
        ++qualified;
        break;
      case rt::PerformanceStatus::kUnresolved:
        ++unresolved;
        break;
      case rt::PerformanceStatus::kUnmeasured:
        ++unmeasured;
        break;
      case rt::PerformanceStatus::kSlower:
        ++slower;
        break;
    }
  };

  for (const rt::Approval& a : rt::Approvals()) count_status(a.performance);
  for (const rt::Approval& a : rt::EncoderApprovals()) count_status(a.performance);
  for (const rt::ImageApproval& a : rt::ImageApprovals()) count_status(a.performance);
  for (const rt::SpeechApproval& a : rt::SpeechApprovals()) count_status(a.performance);

  const std::size_t total = rt::Approvals().size() + rt::EncoderApprovals().size() +
                            rt::ImageApprovals().size() + rt::SpeechApprovals().size();
  EXPECT_EQ(qualified + unresolved + unmeasured + slower, total);
  EXPECT_GE(qualified, 1U);

  // Spot-check serving approval remains intact regardless of D-142 performance status.
  const rt::Approval* mistral = rt::FindApprovalNamed("mistral-small-4-119b-ud-q4_k_xl");
  ASSERT_NE(mistral, nullptr);
  EXPECT_EQ(mistral->performance, rt::PerformanceStatus::kQualified);

  const rt::Approval* qwen_mlx = rt::FindApprovalNamed("qwen3.8-flash-next-mlx");
  ASSERT_NE(qwen_mlx, nullptr);
  EXPECT_EQ(qwen_mlx->performance, rt::PerformanceStatus::kQualified);

  const rt::Approval* mtp_gemma4_31b = rt::FindApprovalNamed("mtp-gemma-4-31b-it");
  ASSERT_NE(mtp_gemma4_31b, nullptr);
  EXPECT_EQ(mtp_gemma4_31b->performance, rt::PerformanceStatus::kQualified);

  const rt::Approval* mtp_gemma4_26b = rt::FindApprovalNamed("mtp-gemma-4-26b-a4b-it");
  ASSERT_NE(mtp_gemma4_26b, nullptr);
  EXPECT_EQ(mtp_gemma4_26b->performance, rt::PerformanceStatus::kQualified);

  // A5 qualifies the two remaining Nano formats. DSpark Lightning
  // remains slower and the two unmeasured entries retain their status.
  // H2b measured both rerankers slower than vLLM. Guard lacks phase timings.
  const auto* rank = rt::FindApprovalNamed("qwen3-reranker-0.6b");
  const auto* guard = rt::FindApprovalNamed("qwen3guard-gen-0.6b");
  ASSERT_NE(rank, nullptr);
  ASSERT_NE(guard, nullptr);
  EXPECT_EQ(rank->performance, rt::PerformanceStatus::kSlower);
  EXPECT_EQ(guard->performance, rt::PerformanceStatus::kUnresolved);
  const auto encoders = rt::EncoderApprovals();
  const auto pair = std::ranges::find(encoders, "bge-reranker-v2-m3", &rt::Approval::name);
  ASSERT_NE(pair, encoders.end());
  EXPECT_EQ(pair->performance, rt::PerformanceStatus::kSlower);
  // H3b adds the paired SigLIP and both ColQwen components.
  for (const auto* name : {"siglip-base-patch16-224", "colqwen2.5-v0.2"}) {
    const auto* retrieval = rt::FindApprovalNamed(name);
    ASSERT_NE(retrieval, nullptr);
    EXPECT_EQ(retrieval->performance, rt::PerformanceStatus::kSlower);
  }
  EXPECT_EQ(qualified, total - 9U);
  EXPECT_EQ(unresolved, 1U);
  EXPECT_EQ(slower, 6U);
  EXPECT_EQ(unmeasured, 2U);

  const rt::Approval* cascade_bf16 = rt::FindApprovalNamed("nemotron-labs-cascade-3-30b-a3b");
  ASSERT_NE(cascade_bf16, nullptr);
  EXPECT_EQ(cascade_bf16->performance, rt::PerformanceStatus::kQualified);

  const rt::Approval* nano_bf16 = rt::FindApprovalNamed("nvidia-nemotron-3-nano-30b-a3b-bf16");
  ASSERT_NE(nano_bf16, nullptr);
  EXPECT_EQ(nano_bf16->performance, rt::PerformanceStatus::kQualified);

  const rt::Approval* nano_fp8 = rt::FindApprovalNamed("nvidia-nemotron-3-nano-30b-a3b-fp8");
  ASSERT_NE(nano_fp8, nullptr);
  EXPECT_EQ(nano_fp8->performance, rt::PerformanceStatus::kQualified);

  const rt::Approval* nano_nvfp4 = rt::FindApprovalNamed("nvidia-nemotron-3-nano-30b-a3b-nvfp4");
  ASSERT_NE(nano_nvfp4, nullptr);
  EXPECT_EQ(nano_nvfp4->performance, rt::PerformanceStatus::kQualified);

  const rt::Approval* glm53 = rt::FindApprovalNamed("glm-5.3-flash-exl3-2.5bpw");
  ASSERT_NE(glm53, nullptr);
  EXPECT_EQ(glm53->performance, rt::PerformanceStatus::kUnmeasured);

  const rt::Approval* glm53_dflash2 = rt::FindApprovalNamed("dflash2-glm-5.3-flash");
  ASSERT_NE(glm53_dflash2, nullptr);
  EXPECT_EQ(glm53_dflash2->performance, rt::PerformanceStatus::kUnmeasured);

  const rt::Approval* lightning_plain =
      rt::FindApprovalNamed("nemotron-3.5-lightning-30b-a3b-nvfp4");
  ASSERT_NE(lightning_plain, nullptr);
  EXPECT_EQ(lightning_plain->performance, rt::PerformanceStatus::kQualified);

  const rt::Approval* lightning_dspark =
      rt::FindApprovalNamed("dspark-nemotron-3.5-lightning-30b-a3b-nvfp4");
  ASSERT_NE(lightning_dspark, nullptr);
  EXPECT_EQ(lightning_dspark->performance, rt::PerformanceStatus::kSlower);

  for (const std::string_view name : {
           "qwen4-35b-a3b-gsq-rco-iq3_xxs",
           "mistral-small-4-119b-nvfp4",
           "eagle-mistral-small-4-119b",
           "lilicorr-nemotron-3.5-bolt-74b-a9b-24gb",
           "inkling-2-mini-gguf-ea0c79b2",
           "dspark-inkling-2-mini-gguf-ea0c79b2",
           "inkling-2-mini-gguf-8078d149",
           "dspark-inkling-2-mini-gguf-8078d149",
           "nemotron-3.5-bolt-74b-a9b-24gb-gguf",
           "lilicorr-nemotron-3.5-bolt-74b-a9b-24gb-gguf",
           "clef-2",
           "nemotron-3.5-decision-8b-bf16",
           "nemotron-3.5-decision-8b-nvfp4",
           "muse-glimmer-1.5-30b-q4_k",
           "dflash2-muse-glimmer-1.5-30b-q4_k",
       }) {
    const rt::Approval* entry = rt::FindApprovalNamed(name);
    ASSERT_NE(entry, nullptr) << name;
    EXPECT_EQ(entry->performance, rt::PerformanceStatus::kQualified) << name;
  }

  const rt::Approval* llama70_awq = rt::FindApprovalNamed("llama-3.3-70b-instruct-awq");
  ASSERT_NE(llama70_awq, nullptr);
  EXPECT_EQ(llama70_awq->performance, rt::PerformanceStatus::kQualified);

  const rt::Approval* llama70_gptq = rt::FindApprovalNamed("llama-3.3-70b-instruct-gptq");
  ASSERT_NE(llama70_gptq, nullptr);
  EXPECT_EQ(llama70_gptq->performance, rt::PerformanceStatus::kQualified);

  const rt::SpeechApproval* kokoro = rt::FindSpeechApprovalNamed("kokoro-82m");
  ASSERT_NE(kokoro, nullptr);
  EXPECT_EQ(kokoro->performance, rt::PerformanceStatus::kQualified);

  ASSERT_EQ(rt::ImageApprovals().size(), 2U);
  EXPECT_EQ(rt::ImageApprovals()[0].name, "qwen-image-2.1");
  EXPECT_EQ(rt::ImageApprovals()[0].performance, rt::PerformanceStatus::kQualified);
  EXPECT_EQ(rt::ImageApprovals()[1].name, "ming-image-0.1-design");
  EXPECT_EQ(rt::ImageApprovals()[1].performance, rt::PerformanceStatus::kQualified);
}

}  // namespace
