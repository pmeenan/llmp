// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// ggml-org's gpt-oss-120b MXFP4 GGUF (F4, docs/experiments/m35-gpt-oss-120b)
// through the importer's normalization on the archived checkpoint (label
// `models`): the spec the gpt-oss mapping synthesizes (sinks, the sliding
// window of 128 on alternate layers, clamped SwiGLU at 7, YaRN from the
// GGUF's rope.scaling keys with gpt-oss's unrounded correction range), its
// approval (runtime/approvals.cc), and its chat template (harmony, served
// through the interpreter with harmony's pinned stops).

#include <gtest/gtest.h>

#include <cstddef>
#include <filesystem>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "base/sha256.h"
#include "chat/chat.h"
#include "components/step.h"
#include "import/normalize.h"
#include "import/reader.h"
#include "runtime/approvals.h"
#include "runtime/component_admission_internal.h"
#include "spec/spec.h"

namespace llmp::import {
namespace {

const spec::Param& Must(const spec::ComponentRef& c, std::string_view name) {
  const spec::Param* p = c.Find(name);
  EXPECT_NE(p, nullptr) << c.kind << " " << name;
  static const spec::Param kNone{};
  return p != nullptr ? *p : kNone;
}

TEST(GptOssGgufModelsTest, ArchivedMxfp4NormalizesToItsApprovedSpec) {
  const std::filesystem::path path =
      "/mnt/llm/checkpoints/hf/ggml-org/"
      "gpt-oss-120b-GGUF@238abdd290bb874b90a5da1b4549881b7d05c091/gpt-oss-120b-MXFP4.gguf";
  std::error_code ec;
  ASSERT_TRUE(std::filesystem::exists(path, ec)) << "missing archived checkpoint " << path;
  auto checkpoint = ReadCheckpoint(path);
  ASSERT_TRUE(checkpoint) << checkpoint.error().ToString();
  EXPECT_EQ(checkpoint->architecture, "gpt-oss");
  const Checkpoint original = *checkpoint;

  auto bound = NormalizationBound(*checkpoint);
  ASSERT_TRUE(bound) << bound.error().ToString();
  const NormalizationLimits limits{bound->metadata_bytes, bound->work_units};
  auto plan = Normalize(std::move(*checkpoint), limits);
  ASSERT_TRUE(plan) << plan.error().ToString();
  const std::array<std::span<const spec::SourceTensor>, 1> tables{plan->canonical().tensors};
  auto valid = components::ValidateSpec(plan->spec(), tables);
  ASSERT_TRUE(valid) << valid.error();
  ASSERT_EQ(plan->spec().stages.size(), 1U);
  const auto& layers = plan->spec().stages[0].layers;
  ASSERT_EQ(layers.size(), 36U);
  for (std::size_t i = 0; i < layers.size(); ++i) {
    SCOPED_TRACE("layer " + std::to_string(i));
    ASSERT_EQ(layers[i].components.size(), 2U);
    const auto& attn = layers[i].components[0];
    const auto& moe = layers[i].components[1];
    EXPECT_EQ(attn.kind, "attention.dense");
    EXPECT_EQ(moe.kind, "ffn.moe");
    // llama.cpp's swa pattern 2: even layers slide over 128 positions.
    EXPECT_EQ(std::get<std::int64_t>(Must(attn, "window").value), i % 2 == 0 ? 128 : 0);
    EXPECT_TRUE(std::get<bool>(Must(attn, "sinks").value));
    EXPECT_TRUE(std::get<bool>(Must(attn, "yarn").value));
    EXPECT_FALSE(std::get<bool>(Must(attn, "yarn_truncate").value));
    EXPECT_EQ(std::get<std::int64_t>(Must(attn, "yarn_context").value), 4096);
    EXPECT_EQ(std::get<std::string>(Must(moe, "activation").value), "swiglu_oai");
    EXPECT_EQ(std::get<std::int64_t>(Must(moe, "experts").value), 128);
    EXPECT_EQ(std::get<std::int64_t>(Must(moe, "used").value), 4);
  }

  // Its approval pins this source: no folds, its complete native inventory
  // and the spec the importer synthesizes.
  const auto* approval = runtime::FindApprovalNamed("gpt-oss-120b-mxfp4");
  ASSERT_NE(approval, nullptr);
  EXPECT_EQ(approval->architecture, plan->canonical().architecture);
  EXPECT_EQ(approval->container, plan->canonical().container);
  EXPECT_TRUE(plan->canonical().folds.empty());
  EXPECT_TRUE(approval->folds.empty());
  EXPECT_EQ(approval->tensors, plan->canonical().tensors.size());
  const auto inventory = runtime::internal::CheckInventory(plan->canonical(), *approval);
  EXPECT_TRUE(inventory) << (inventory ? "" : inventory.error());
  EXPECT_EQ(base::ToHex(plan->spec().Digest()), approval->spec);

  // Harmony: no native renderer; the interpreter renders it, with
  // harmony's pinned stops (gpt_oss_chat_test holds it to transformers).
  const auto* tmpl = original.FindValue("tokenizer.chat_template");
  ASSERT_NE(tmpl, nullptr);
  const auto* text = std::get_if<std::string>(tmpl);
  ASSERT_NE(text, nullptr);
  EXPECT_EQ(base::ToHex(base::Sha256().Update(*text).Finish()),
            "a4c9919cbbd4acdd51ccffe22da049264b1b73e59055fa58811a99efbd7c8146");
  EXPECT_FALSE(chat::FindTemplateForText(*text).has_value());
}

}  // namespace
}  // namespace llmp::import
