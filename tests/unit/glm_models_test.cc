// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// unsloth's GLM-4.7-Flash Q8_0 GGUF (F5, docs/experiments/m35-glm-4-7-flash)
// through the importer's normalization on the archived checkpoint (label
// `models`): the spec the deepseek2 mapping synthesizes for it (47 layers of
// MLA with split k_b/v_b over a dense SwiGLU layer and 46 sigmoid-routed MoE
// layers; the file carries no NextN block, so the trunk is every block), its
// approval (runtime/approvals.cc) and its chat template (the GLM template,
// served through the interpreter with GLM's pinned stops). Mistral Small 4's
// GGUFs and EXL3 export (the same deepseek2-style MLA) are normalized here too.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

#include "base/sha256.h"
#include "chat/chat.h"
#include "components/step.h"
#include "import/checkpoint.h"
#include "import/normalize.h"
#include "import/reader.h"
#include "runtime/approvals.h"
#include "runtime/component_admission_internal.h"
#include "spec/mapping.h"
#include "spec/spec.h"

namespace llmp::import {
namespace {

const spec::Param& Must(const spec::ComponentRef& c, std::string_view name) {
  const spec::Param* p = c.Find(name);
  EXPECT_NE(p, nullptr) << c.kind << " " << name;
  static const spec::Param kNone{};
  return p != nullptr ? *p : kNone;
}

TEST(GlmGgufModelsTest, ArchivedQ8NormalizesToItsApprovedSpec) {
  const std::filesystem::path path =
      "/mnt/llm/checkpoints/hf/unsloth/"
      "GLM-4.7-Flash-GGUF@0d32489ecb9db6d2a4fc93bd27ef01519f95474d/GLM-4.7-Flash-Q8_0.gguf";
  std::error_code ec;
  ASSERT_TRUE(std::filesystem::exists(path, ec)) << "missing archived checkpoint " << path;
  auto checkpoint = ReadCheckpoint(path);
  ASSERT_TRUE(checkpoint) << checkpoint.error().ToString();
  EXPECT_EQ(checkpoint->architecture, "deepseek2");
  const Checkpoint original = *checkpoint;
  // The file has no NextN block (no `nextn_predict_layers`, no blk.47): the
  // multi-token-prediction head of zai-org/GLM-4.7-Flash is not in it, so
  // the trunk is all 47 blocks and the drafter (P2d) has no source here.
  EXPECT_EQ(original.FindValue("deepseek2.nextn_predict_layers"), nullptr);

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
  ASSERT_EQ(layers.size(), 47U);
  for (std::size_t i = 0; i < layers.size(); ++i) {
    SCOPED_TRACE("layer " + std::to_string(i));
    ASSERT_EQ(layers[i].components.size(), 2U);
    const auto& attn = layers[i].components[0];
    const auto& ffn = layers[i].components[1];
    EXPECT_EQ(attn.kind, "attention.mla");
    EXPECT_EQ(std::get<std::int64_t>(Must(attn, "heads").value), 20);
    EXPECT_EQ(std::get<std::int64_t>(Must(attn, "q_lora_rank").value), 768);
    EXPECT_EQ(std::get<std::int64_t>(Must(attn, "kv_lora_rank").value), 512);
    EXPECT_EQ(std::get<std::int64_t>(Must(attn, "qk_nope_dim").value), 192);
    EXPECT_EQ(std::get<std::int64_t>(Must(attn, "qk_rope_dim").value), 64);
    EXPECT_EQ(std::get<std::int64_t>(Must(attn, "v_dim").value), 256);
    EXPECT_TRUE(std::get<bool>(Must(attn, "split_kv_b").value));
    if (i == 0) {
      EXPECT_EQ(ffn.kind, "ffn.glu");
      continue;
    }
    EXPECT_EQ(ffn.kind, "ffn.moe");
    EXPECT_EQ(std::get<std::int64_t>(Must(ffn, "experts").value), 64);
    EXPECT_EQ(std::get<std::int64_t>(Must(ffn, "used").value), 4);
    EXPECT_EQ(std::get<std::string>(Must(ffn, "router").value), "sigmoid_topk");
    EXPECT_TRUE(std::get<bool>(Must(ffn, "router_bias").value));
    EXPECT_TRUE(std::get<bool>(Must(ffn, "normalize").value));
    EXPECT_FLOAT_EQ(static_cast<float>(std::get<double>(Must(ffn, "route_scale").value)), 1.8F);
  }

  // Its approval pins this source: no folds, its complete native inventory
  // and the spec the importer synthesizes.
  const auto* approval = runtime::FindApprovalNamed("glm-4.7-flash-q8_0");
  ASSERT_NE(approval, nullptr);
  EXPECT_EQ(approval->architecture, plan->canonical().architecture);
  EXPECT_EQ(approval->container, plan->canonical().container);
  EXPECT_TRUE(plan->canonical().folds.empty());
  EXPECT_TRUE(approval->folds.empty());
  EXPECT_EQ(approval->tensors, plan->canonical().tensors.size());
  const auto inventory = runtime::internal::CheckInventory(plan->canonical(), *approval);
  EXPECT_TRUE(inventory) << (inventory ? "" : inventory.error());
  EXPECT_EQ(base::ToHex(plan->spec().Digest()), approval->spec);

  // The GLM template: no native renderer pins it; the interpreter renders it.
  const auto* tmpl = original.FindValue("tokenizer.chat_template");
  ASSERT_NE(tmpl, nullptr);
  const auto* text = std::get_if<std::string>(tmpl);
  ASSERT_NE(text, nullptr);
  EXPECT_EQ(base::ToHex(base::Sha256().Update(*text).Finish()),
            "d63ad536c3c81880043e22ec7fd08db42b4d8fb7c89c7138bc562bfa25281375");
  EXPECT_FALSE(chat::FindTemplateForText(*text).has_value());
}

// `deepseek2.nextn_predict_layers` (DeepSeek2Mapping's trailing_layers_key):
// a GGUF that keeps the NextN block counts it in `block_count` and stores it
// last. The archived file has none, so its last block stands in for one,
// marked as llama.cpp marks it by a renamed `blk.46.nextn.eh_proj.weight`
// (the block's own attention output, so no extent is invented): with the key
// 1 the stage is the 46 blocks before it and every `blk.46.` tensor is left
// out as the source's own. Unmarked, the block is refused rather than
// dropped; a count leaving no layer and a block past the stated ones are
// refused, each for its reason.
TEST(GlmGgufModelsTest, TrailingNextnBlockIsLeftOutOfTheTrunk) {
  const std::filesystem::path path =
      "/mnt/llm/checkpoints/hf/unsloth/"
      "GLM-4.7-Flash-GGUF@0d32489ecb9db6d2a4fc93bd27ef01519f95474d/GLM-4.7-Flash-Q8_0.gguf";
  std::error_code ec;
  ASSERT_TRUE(std::filesystem::exists(path, ec)) << "missing archived checkpoint " << path;
  auto read = ReadCheckpoint(path);
  ASSERT_TRUE(read) << read.error().ToString();
  const auto rename = [](Checkpoint& c, std::string_view from, std::string_view to) {
    const auto at = std::ranges::find(c.tensors, std::string(from), &Tensor::name);
    EXPECT_NE(at, c.tensors.end()) << from;
    if (at != c.tensors.end()) at->name = std::string(to);
  };
  const auto with_trailing = [&](std::int64_t count, bool marked) {
    Checkpoint c = *read;
    c.metadata.push_back({"deepseek2.nextn_predict_layers", count});
    std::ranges::sort(c.metadata, {}, &MetaEntry::key);
    if (marked) rename(c, "blk.46.attn_output.weight", "blk.46.nextn.eh_proj.weight");
    return c;
  };
  const auto normalized = [](Checkpoint c) -> std::expected<NormalizedPlan, Error> {
    auto bound = NormalizationBound(c);
    if (!bound) return std::unexpected(bound.error());
    return Normalize(std::move(c), {bound->metadata_bytes, bound->work_units});
  };
  auto plan = normalized(with_trailing(1, true));
  ASSERT_TRUE(plan) << plan.error().ToString();
  const std::array<std::span<const spec::SourceTensor>, 1> tables{plan->canonical().tensors};
  auto valid = components::ValidateSpec(plan->spec(), tables);
  ASSERT_TRUE(valid) << valid.error();
  ASSERT_EQ(plan->spec().stages.size(), 1U);
  EXPECT_EQ(plan->spec().stages[0].layers.size(), 46U);
  std::size_t kept = 0;
  for (const auto& tensor : plan->canonical().tensors)
    if (tensor.name.starts_with("blk.46.")) ++kept;
  EXPECT_EQ(kept, 0U);

  // Unmarked: a trunk layer is not dropped on the count's word.
  auto unmarked = normalized(with_trailing(1, false));
  ASSERT_FALSE(unmarked);
  EXPECT_EQ(unmarked.error().reason, "a source trailing layer holds no NextN block tensor")
      << unmarked.error().ToString();
  EXPECT_EQ(unmarked.error().kind, ItemKind::kNone);

  auto all = normalized(with_trailing(47, true));
  ASSERT_FALSE(all);
  EXPECT_NE(all.error().reason.find("leave the stage no layer"), std::string::npos)
      << all.error().ToString();
  EXPECT_EQ(all.error().kind, ItemKind::kNone);

  // A hostile count far past the layer bound is refused before any tensor is
  // visited (the NextN scan is one pass over the tensors, bounded counts).
  auto huge = normalized(with_trailing(std::int64_t{1} << 20, true));
  ASSERT_FALSE(huge);
  EXPECT_EQ(huge.error().rule, Rule::kBounds) << huge.error().ToString();
  EXPECT_EQ(huge.error().kind, ItemKind::kNone);

  // A block past the stated ones (a trailing block's own norm moved to blk.47,
  // keeping its own extent) is no one's.
  Checkpoint stray = with_trailing(1, true);
  rename(stray, "blk.46.attn_norm.weight", "blk.47.attn_norm.weight");
  const auto stray_at =
      std::ranges::find(stray.tensors, std::string("blk.47.attn_norm.weight"), &Tensor::name);
  ASSERT_NE(stray_at, stray.tensors.end());
  const auto stray_item = static_cast<std::uint64_t>(stray_at - stray.tensors.begin());
  auto refused = normalized(std::move(stray));
  ASSERT_FALSE(refused);
  EXPECT_EQ(refused.error().reason, "tensor has no mapping role or declared ignorable pattern")
      << refused.error().ToString();
  EXPECT_EQ(refused.error().kind, ItemKind::kTensor);
  EXPECT_EQ(refused.error().item, stray_item);
}

// unsloth's Mistral Small 4 GGUFs (F8, docs/experiments/m35-f8-mistral-small-4):
// both quants state the same metadata (only general.file_type differs), so the
// mistral4 mapping synthesizes one spec for both, and each approval pins it with
// its own native inventory. The MoE's scale flags (expert_scales, gate_scale,
// up_scale, down_scale) are stated explicitly false: the GGUFs carry no
// per-expert or per-projection scales, and an absent flag is false too, so the
// statement changes the spec's digest, not its arithmetic.
TEST(MistralGgufSpecModelsTest, BothQuantsNormalizeToTheirApprovedSpec) {
  const std::filesystem::path root =
      "/mnt/llm/checkpoints/hf/unsloth/"
      "Mistral-Small-4-119B-2603-GGUF@bd93c721735aa32c035c0f19e738cb3371fd56ff";
  for (const auto& [approval_name, shard] :
       {std::pair{"mistral-small-4-119b-mxfp4_moe",
                  "MXFP4_MOE/Mistral-Small-4-119B-2603-MXFP4_MOE-00001-of-00003.gguf"},
        std::pair{"mistral-small-4-119b-ud-q4_k_xl",
                  "UD-Q4_K_XL/Mistral-Small-4-119B-2603-UD-Q4_K_XL-00001-of-00003.gguf"}}) {
    SCOPED_TRACE(approval_name);
    const std::filesystem::path path = root / shard;
    std::error_code ec;
    ASSERT_TRUE(std::filesystem::exists(path, ec)) << "missing archived checkpoint " << path;
    auto checkpoint = ReadCheckpoint(path);
    ASSERT_TRUE(checkpoint) << checkpoint.error().ToString();
    EXPECT_EQ(checkpoint->architecture, "mistral4");
    auto bound = NormalizationBound(*checkpoint);
    ASSERT_TRUE(bound) << bound.error().ToString();
    auto plan = Normalize(std::move(*checkpoint), {bound->metadata_bytes, bound->work_units});
    ASSERT_TRUE(plan) << plan.error().ToString();
    const std::array<std::span<const spec::SourceTensor>, 1> tables{plan->canonical().tensors};
    auto valid = components::ValidateSpec(plan->spec(), tables);
    ASSERT_TRUE(valid) << valid.error();
    ASSERT_EQ(plan->spec().stages.size(), 1U);
    const auto& layers = plan->spec().stages[0].layers;
    ASSERT_EQ(layers.size(), 36U);
    for (const auto& layer : layers) {
      ASSERT_EQ(layer.components.size(), 2U);
      const auto& moe = layer.components[1];
      ASSERT_EQ(moe.kind, "ffn.moe");
      for (const char* flag : {"expert_scales", "gate_scale", "up_scale", "down_scale"})
        EXPECT_FALSE(std::get<bool>(Must(moe, flag).value)) << flag;
    }

    const auto* approval = runtime::FindApprovalNamed(approval_name);
    ASSERT_NE(approval, nullptr);
    EXPECT_EQ(approval->architecture, plan->canonical().architecture);
    EXPECT_EQ(approval->container, plan->canonical().container);
    EXPECT_EQ(approval->tensors, plan->canonical().tensors.size());
    const auto inventory = runtime::internal::CheckInventory(plan->canonical(), *approval);
    EXPECT_TRUE(inventory) << (inventory ? "" : inventory.error());
    EXPECT_EQ(base::ToHex(plan->spec().Digest()), approval->spec);
  }
}

// The merged MLA kv_b of turboderp's Mistral Small 4 EXL3 exports (dense F16) is
// split at import (import/kv_b_split.h): the synthesized spec binds k_b/v_b with
// `split_kv_b` true, the stored fold lists `mla.kv_b_split`, and the spec
// validates against the canonical tensors (no merged kv_b remains).
TEST(MistralExl3KvbSplitModelsTest, NormalizedSpecBindsTheSplitPairAndRecordsItsFold) {
  const std::filesystem::path path =
      "/mnt/llm/checkpoints/hf/turboderp/"
      "Mistral-Small-4-119B-2603-exl3@2a11afcd95023bbe7e840cfe9978e85d6526c6d1";
  std::error_code ec;
  ASSERT_TRUE(std::filesystem::exists(path, ec)) << "missing archived checkpoint " << path;
  auto checkpoint = ReadCheckpoint(path);
  ASSERT_TRUE(checkpoint) << checkpoint.error().ToString();
  auto bound = NormalizationBound(*checkpoint);
  ASSERT_TRUE(bound) << bound.error().ToString();
  auto plan = Normalize(std::move(*checkpoint), {bound->metadata_bytes, bound->work_units});
  ASSERT_TRUE(plan) << plan.error().ToString();
  const std::array<std::span<const spec::SourceTensor>, 1> tables{plan->canonical().tensors};
  auto valid = components::ValidateSpec(plan->spec(), tables);
  ASSERT_TRUE(valid) << valid.error();
  const auto& stage = plan->spec().stages.at(0);
  EXPECT_TRUE(std::ranges::find(stage.folds, "mla.kv_b_split") != stage.folds.end());
  EXPECT_TRUE(std::ranges::find(plan->canonical().folds, "mla.kv_b_split") !=
              plan->canonical().folds.end());
  std::size_t mla = 0;
  for (const auto& layer : stage.layers)
    for (const auto& c : layer.components) {
      if (c.kind != "attention.mla") continue;
      ++mla;
      EXPECT_TRUE(std::get<bool>(Must(c, "split_kv_b").value));
      for (const auto& w : c.weights) EXPECT_NE(w.role, "kv_b");
    }
  EXPECT_GT(mla, 0U);
  for (const auto& t : plan->canonical().tensors)
    EXPECT_EQ(t.name.find("kv_b"), std::string::npos) << t.name;
}

TEST(Glm53Exl3ModelsTest, StagedExl3AndDflash2NormalizeAndMatchApproval) {
  auto find_dir = [](std::string_view rel_staged,
                     std::string_view archive) -> std::filesystem::path {
    std::error_code ec;
    if (const char* home = std::getenv("HOME");  // NOLINT(concurrency-mt-unsafe)
        home != nullptr && home[0] != '\0') {
      const std::filesystem::path staged = std::filesystem::path(home) / rel_staged;
      if (std::filesystem::is_directory(staged, ec)) return staged;
    }
    const std::filesystem::path archived(archive);
    if (std::filesystem::is_directory(archived, ec)) return archived;
    return {};
  };
  const std::filesystem::path target_path =
      find_dir(".local/share/llmp/models/Mia-AiLab/GLM-5.3-Flash-EXL3-2.5bpw@f286c77a",
               "/mnt/llm/checkpoints/hf/Mia-AiLab/"
               "GLM-5.3-Flash-EXL3-2.5bpw@f286c77acef9b5bfe7db601b137a4c496afd6bd8");
  const std::filesystem::path drafter_path =
      find_dir(".local/share/llmp/models/incoai/GLM-5.3-Flash-DFlash2@bf582e4e",
               "/mnt/llm/checkpoints/hf/incoai/"
               "GLM-5.3-Flash-DFlash2@bf582e4eacc1810f76656d1811693ff6c6737d2a");
  if (target_path.empty() || drafter_path.empty()) {
    GTEST_SKIP() << "staged/archived GLM-5.3-Flash EXL3 or DFlash2 checkpoint absent";
  }

  auto t_ckpt = ReadCheckpoint(target_path);
  ASSERT_TRUE(t_ckpt) << t_ckpt.error().ToString();
  auto t_bound = NormalizationBound(*t_ckpt);
  ASSERT_TRUE(t_bound) << t_bound.error().ToString();
  auto t_plan = Normalize(std::move(*t_ckpt), {t_bound->metadata_bytes, t_bound->work_units});
  ASSERT_TRUE(t_plan) << t_plan.error().ToString();
  const std::array<std::span<const spec::SourceTensor>, 1> t_tables{t_plan->canonical().tensors};
  auto t_valid = components::ValidateSpec(t_plan->spec(), t_tables);
  ASSERT_TRUE(t_valid) << t_valid.error();

  const auto* t_approval = runtime::FindApprovalNamed("glm-5.3-flash-exl3-2.5bpw");
  ASSERT_NE(t_approval, nullptr);
  EXPECT_EQ(t_approval->architecture, t_plan->canonical().architecture);
  EXPECT_EQ(t_approval->container, t_plan->canonical().container);
  EXPECT_EQ(t_approval->tensors, t_plan->canonical().tensors.size());
  EXPECT_TRUE(std::ranges::equal(t_approval->folds, t_plan->canonical().folds));
  const auto t_inv = runtime::internal::CheckInventory(t_plan->canonical(), *t_approval);
  EXPECT_TRUE(t_inv) << (t_inv ? "" : t_inv.error());
  EXPECT_EQ(base::ToHex(t_plan->spec().Digest()), t_approval->spec);

  const NormalizationTarget norm_target{
      spec::FindMapping(t_plan->canonical().architecture, t_plan->canonical().container),
      t_plan->spec(), t_plan->canonical()};
  auto d_ckpt = ReadCheckpoint(drafter_path);
  ASSERT_TRUE(d_ckpt) << d_ckpt.error().ToString();
  auto d_bound = NormalizationBound(*d_ckpt, {.component = "dflash2"});
  ASSERT_TRUE(d_bound) << d_bound.error().ToString();
  auto d_plan = Normalize(std::move(*d_ckpt), {d_bound->metadata_bytes, d_bound->work_units},
                          &norm_target, {.component = "dflash2"});
  ASSERT_TRUE(d_plan) << d_plan.error().ToString();
  const std::array<std::span<const spec::SourceTensor>, 2> d_tables{t_plan->canonical().tensors,
                                                                    d_plan->canonical().tensors};
  auto d_valid = components::ValidateSpec(d_plan->spec(), d_tables);
  ASSERT_TRUE(d_valid) << d_valid.error();

  const auto* d_approval = runtime::FindApprovalNamed("dflash2-glm-5.3-flash");
  ASSERT_NE(d_approval, nullptr);
  EXPECT_EQ(d_approval->architecture, d_plan->canonical().architecture);
  EXPECT_EQ(d_approval->container, d_plan->canonical().container);
  EXPECT_EQ(d_approval->tensors, d_plan->canonical().tensors.size());
  const auto d_inv = runtime::internal::CheckInventory(d_plan->canonical(), *d_approval);
  EXPECT_TRUE(d_inv) << (d_inv ? "" : d_inv.error());
  EXPECT_EQ(base::ToHex(d_plan->spec().Digest()), d_approval->spec);
}

}  // namespace
}  // namespace llmp::import
