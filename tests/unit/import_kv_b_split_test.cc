// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "components/component.h"
#include "import/kv_b_split.h"
#include "spec/spec.h"

namespace llmp::import {
namespace {

using format::Encoding;
using format::PartRole;

constexpr std::uint64_t kHeads = 2, kNope = 3, kV = 4, kLora = 5;

format::TensorFormat Merged(Encoding encoding) {
  return {.encoding = encoding,
          .layout = format::Layout::kDense,
          .shape = {.ne = {kLora, kHeads * (kNope + kV), 1, 1}, .rank = 2}};
}
spec::ComponentRef Mla(std::string tensor) {
  spec::ComponentRef c{.kind = "attention.mla", .version = 1};
  c.params = {{"heads", std::int64_t{kHeads}},
              {"kv_lora_rank", std::int64_t{kLora}},
              {"qk_nope_dim", std::int64_t{kNope}},
              {"v_dim", std::int64_t{kV}}};
  c.weights.push_back({.role = "kv_b", .tensor = std::move(tensor)});
  return c;
}
struct Case {
  spec::Stage stage;
  std::vector<Tensor> sources;
  std::vector<TensorAssembly> outputs;
};
Case Make(Encoding encoding, std::uint32_t layers = 2) {
  Case c;
  for (std::uint32_t l = 0; l < layers; ++l) {
    const auto name = "blk." + std::to_string(l) + ".attn_kv_b.weight";
    c.stage.layers.push_back({.components = {Mla(name)}});
    c.sources.push_back({.name = "src" + std::to_string(l), .format = Merged(encoding)});
    c.outputs.push_back(
        {.name = name,
         .format = Merged(encoding),
         .parts = {{.part = PartRole::kData, .kind = PartAssemblyKind::kCopy, .sources = {l}}}});
  }
  return c;
}
std::optional<std::string> NameOf(std::string_view merged, std::string_view role) {
  const auto at = merged.find("attn_kv_b");
  if (at == std::string_view::npos) return std::nullopt;
  std::string name(merged);
  name.replace(at, 9, role == "k_b" ? "attn_k_b" : "attn_v_b");
  return name;
}

TEST(ImportKvbSplitTest, TheRoleDeclaresItsSplitAndFold) {
  const auto* def = components::Find("attention.mla", 1);
  ASSERT_NE(def, nullptr);
  const auto role = components::RoleIndex(*def, "kv_b");
  ASSERT_TRUE(role);
  EXPECT_EQ(def->roles[*role].import_transform.split_k, "k_b");
  EXPECT_EQ(def->roles[*role].import_transform.split_v, "v_b");
  for (const auto name : {"k_b", "v_b"}) {
    const auto split = components::RoleIndex(*def, name);
    ASSERT_TRUE(split);
    EXPECT_EQ(def->roles[*split].ordering_fold, "mla.kv_b_split");
  }
  EXPECT_NE(spec::FindFold("mla.kv_b_split"), nullptr);
}

TEST(ImportKvbSplitTest, SplitsEveryDenseKvBIntoItsPair) {
  for (const auto encoding : {Encoding::kF16, Encoding::kBF16, Encoding::kF32}) {
    auto c = Make(encoding);
    auto changed = SplitMergedKvB(c.stage, c.sources, NameOf, c.outputs);
    ASSERT_TRUE(changed) << changed.error().ToString();
    EXPECT_EQ(*changed, (std::vector<std::uint32_t>{0, 1, 2, 3}));
    ASSERT_EQ(c.outputs.size(), 4U);
    // K at the merged tensor's place, V appended: k_b[h][lora][nope], v_b[h][v][lora].
    EXPECT_EQ(c.outputs[0].name, "blk.0.attn_k_b.weight");
    EXPECT_EQ(c.outputs[2].name, "blk.0.attn_v_b.weight");
    EXPECT_EQ(c.outputs[1].name, "blk.1.attn_k_b.weight");
    EXPECT_EQ(c.outputs[3].name, "blk.1.attn_v_b.weight");
    EXPECT_EQ(c.outputs[0].format.shape.ne,
              (std::array<std::uint64_t, 4>{kNope, kLora, kHeads, 1}));
    EXPECT_EQ(c.outputs[2].format.shape.ne, (std::array<std::uint64_t, 4>{kLora, kV, kHeads, 1}));
    for (const auto& out : c.outputs) {
      EXPECT_EQ(out.format.encoding, encoding);
      EXPECT_EQ(out.format.shape.rank, 3U);
      ASSERT_EQ(out.parts.size(), 1U);
      EXPECT_EQ(out.parts[0].kind, PartAssemblyKind::kKvbSplit);
      EXPECT_TRUE(out.non_expert_3d);
      ASSERT_TRUE(out.kv_split);
      EXPECT_EQ(out.kv_split->element_bytes, encoding == Encoding::kF32 ? 4U : 2U);
    }
    EXPECT_FALSE(c.outputs[0].kv_split->values);
    EXPECT_TRUE(c.outputs[2].kv_split->values);
    EXPECT_EQ(c.outputs[2].parts[0].sources, c.outputs[0].parts[0].sources);
  }
}

TEST(ImportKvbSplitTest, AllOrNoneAndNeverAQuantizedMatrix) {
  {  // a quantized kv_b cannot be transposed on block boundaries: stays merged
    auto c = Make(Encoding::kQ8_0);
    auto changed = SplitMergedKvB(c.stage, c.sources, NameOf, c.outputs);
    ASSERT_TRUE(changed);
    EXPECT_TRUE(changed->empty());
    EXPECT_EQ(c.outputs.size(), 2U);
    EXPECT_EQ(c.outputs[0].parts[0].kind, PartAssemblyKind::kCopy);
  }
  {  // one layer not whole (a folded, permuted or reshaped output): the stage keeps them all
    auto c = Make(Encoding::kF16);
    c.outputs[1].fold = ScalarFold::kIdentity;
    auto changed = SplitMergedKvB(c.stage, c.sources, NameOf, c.outputs);
    ASSERT_TRUE(changed);
    EXPECT_TRUE(changed->empty());
    EXPECT_EQ(c.outputs[0].name, "blk.0.attn_kv_b.weight");
  }
  {  // geometry the instance does not state, or that disagrees with the matrix
    auto c = Make(Encoding::kF16);
    c.stage.layers[0].components[0].params.pop_back();
    auto changed = SplitMergedKvB(c.stage, c.sources, NameOf, c.outputs);
    ASSERT_TRUE(changed);
    EXPECT_TRUE(changed->empty());
    auto d = Make(Encoding::kF16);
    for (auto& p : d.stage.layers[1].components[0].params)
      if (p.name == "v_dim") p.value = std::int64_t{kV + 1};
    changed = SplitMergedKvB(d.stage, d.sources, NameOf, d.outputs);
    ASSERT_TRUE(changed);
    EXPECT_TRUE(changed->empty());
  }
  {  // no name for the split roles
    auto c = Make(Encoding::kF16);
    auto changed = SplitMergedKvB(
        c.stage, c.sources, [](std::string_view, std::string_view) { return std::nullopt; },
        c.outputs);
    ASSERT_TRUE(changed);
    EXPECT_TRUE(changed->empty());
  }
}

TEST(ImportKvbSplitTest, AMixedStageAHeadAndAnAlreadyNativePairStayMerged) {
  {  // a Q8_0 layer beside an F16 one: all or none
    auto c = Make(Encoding::kF16);
    c.outputs[1].format = Merged(Encoding::kQ8_0);
    c.sources[1].format = Merged(Encoding::kQ8_0);
    auto changed = SplitMergedKvB(c.stage, c.sources, NameOf, c.outputs);
    ASSERT_TRUE(changed);
    EXPECT_TRUE(changed->empty());
    EXPECT_EQ(c.outputs.size(), 2U);
    EXPECT_EQ(c.outputs[0].parts[0].kind, PartAssemblyKind::kCopy);
  }
  {  // an MTP head's MLA block is walked: a head that cannot split keeps the trunk merged
    auto c = Make(Encoding::kF16, 1);
    c.stage.heads.mtp.push_back(Mla("mtp.attn_kv_b.weight"));
    c.sources.push_back({.name = "mtp_src", .format = Merged(Encoding::kQ8_0)});
    c.outputs.push_back(
        {.name = "mtp.attn_kv_b.weight",
         .format = Merged(Encoding::kQ8_0),
         .parts = {{.part = PartRole::kData, .kind = PartAssemblyKind::kCopy, .sources = {1}}}});
    auto changed = SplitMergedKvB(c.stage, c.sources, NameOf, c.outputs);
    ASSERT_TRUE(changed);
    EXPECT_TRUE(changed->empty());
    // The same head dense: both the trunk's and the head's tensor split.
    c.sources[1].format = Merged(Encoding::kF16);
    c.outputs[1].format = Merged(Encoding::kF16);
    changed = SplitMergedKvB(c.stage, c.sources, NameOf, c.outputs);
    ASSERT_TRUE(changed);
    EXPECT_EQ(changed->size(), 4U);
  }
  {  // a checkpoint holding the merged and the native forms keeps the merged one
    auto c = Make(Encoding::kF16, 1);
    c.outputs.push_back({.name = "blk.0.attn_k_b.weight", .format = Merged(Encoding::kF16)});
    auto changed = SplitMergedKvB(c.stage, c.sources, NameOf, c.outputs);
    ASSERT_TRUE(changed);
    EXPECT_TRUE(changed->empty());
    EXPECT_EQ(c.outputs.size(), 2U);
  }
}

}  // namespace
}  // namespace llmp::import
