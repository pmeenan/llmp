// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Gemma 4 E2B's and E4B's archived checkpoints (F16, docs/experiments/
// m35-f16-gemma4-e4b) through the importer's normalization (label `models`;
// headers only): every archived text-decoder format, its spec valid for the
// components, its last shared_kv_layers layers reading their type's last
// owning layer's K and V (transformers' store_full_length_kv, llama.cpp's
// n_layer_kv_from_start), every layer reading its slice of the per-layer
// inputs, and (where gated: E4B's GGUFs and E2B Q8_0) the gated import's native inventory and spec
// digest, which the format's approval pins (runtime/approvals.cc; gates re-run
// after X3's GGML patch 0017, README).

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <variant>
#include <vector>

#include "base/sha256.h"
#include "components/step.h"
#include "import/checkpoint.h"
#include "import/normalize.h"
#include "import/reader.h"
#include "runtime/approvals.h"
#include "runtime/component_admission_internal.h"
#include "spec/spec.h"

namespace llmp::import {
namespace {

constexpr std::string_view kArchive = "/mnt/llm/checkpoints/hf/";

// The spec every gated E4B format executes.
constexpr std::string_view kE4bSpecDigest =
    "e739c170c33afb31773ec3ea1012d26a834bb523c1c029fdf7ec1314712ac60f";

// The spec E2B Q8_0 executes (F16f-a).
constexpr std::string_view kE2bSpecDigest =
    "1082872883a9c704fe972ba3067041ebdb911dce56c3b190b662ad5e591d128b";

struct Case {
  std::string_view path;  // under the archive: a file, or a revision directory
  std::uint32_t layers, shared, width;
  // The gated import's tensors, native inventory and spec digest (empty
  // inventory: none pinned).
  std::size_t tensors = 0;
  std::string_view inventory{};
  std::string_view spec = kE4bSpecDigest;
};

class Gemma4SmallModelsTest : public ::testing::TestWithParam<Case> {};

std::optional<std::int64_t> IntParam(const spec::ComponentRef& c, std::string_view name) {
  const spec::Param* p = c.Find(name);
  if (p == nullptr) return std::nullopt;
  const auto* v = std::get_if<std::int64_t>(&p->value);
  return v != nullptr ? std::optional(*v) : std::nullopt;
}

TEST_P(Gemma4SmallModelsTest, NormalizesWithKvSharedLayersAndPerLayerInputs) {
  const Case& c = GetParam();
  const std::filesystem::path path = std::filesystem::path(std::string(kArchive)) / c.path;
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
  const spec::Stage& st = plan->spec().stages.at(0);
  ASSERT_EQ(st.layers.size(), c.layers);
  ASSERT_EQ(st.side.size(), 1U);
  EXPECT_EQ(st.side[0].source.kind, "side.per_layer");
  EXPECT_EQ(st.side[0].layers.size(), c.layers);
  EXPECT_EQ(IntParam(st.side[0].source, "layers"), std::int64_t{c.layers});
  // Each layer type's last owning layer.
  const std::uint32_t owners = c.layers - c.shared;
  std::optional<std::int64_t> last_local, last_global;
  for (std::uint32_t l = 0; l < c.layers; ++l) {
    SCOPED_TRACE("layer " + std::to_string(l));
    const auto& comps = st.layers[l].components;
    ASSERT_EQ(comps.size(), 4U);
    const auto& attention = comps[0];
    EXPECT_EQ(attention.kind, "attention.dense");
    EXPECT_EQ(comps[2].kind, "residual.per_layer");
    const bool global = IntParam(attention, "window") == std::int64_t{0};
    const auto kv = IntParam(attention, "kv_layer");
    const bool has_k = std::ranges::contains(attention.weights, "k", &spec::WeightBinding::role);
    if (l < owners) {
      EXPECT_FALSE(kv.has_value());
      EXPECT_TRUE(has_k);
      (global ? last_global : last_local) = l;
    } else {
      ASSERT_TRUE(kv.has_value());
      EXPECT_EQ(*kv, global ? last_global : last_local);
      EXPECT_FALSE(has_k);
    }
  }
  if (c.inventory.empty()) return;
  EXPECT_EQ(plan->canonical().architecture, "gemma4");
  EXPECT_EQ(plan->canonical().container, "gguf");
  EXPECT_EQ(plan->canonical().tensors.size(), c.tensors);
  const runtime::Approval gated{.tensors = c.tensors, .inventory = c.inventory};
  const auto inventory = runtime::internal::CheckInventory(plan->canonical(), gated);
  EXPECT_TRUE(inventory) << (inventory ? "" : inventory.error());
  EXPECT_EQ(base::ToHex(plan->spec().Digest()), c.spec);
}

INSTANTIATE_TEST_SUITE_P(
    Archived, Gemma4SmallModelsTest,
    ::testing::Values(
        Case{"unsloth/gemma-4-E4B-it-GGUF@bfc15c382204943c3a8fff0c750b94ae2364d7a3/"
             "gemma-4-E4B-it-Q8_0.gguf",
             42, 18, 2560, 666, "20e6fa4ddf0c34b4487dc66746f93d437102b39f0877835dc7bd2278dcfe709c"},
        Case{"unsloth/gemma-4-E4B-it-GGUF@bfc15c382204943c3a8fff0c750b94ae2364d7a3/"
             "gemma-4-E4B-it-Q4_K_M.gguf",
             42, 18, 2560, 666, "1d971cc86253e16f6eb1fe6a70c087a0e818508e6d47dc3305d5fe67ae48f6e9"},
        Case{"unsloth/gemma-4-E4B-it-GGUF@bfc15c382204943c3a8fff0c750b94ae2364d7a3/"
             "gemma-4-E4B-it-BF16.gguf",
             42, 18, 2560, 666, "6cee29d8e4c751584244598ecfe99509006da0ad34ddbc166dc0c79fa703a35d"},
        Case{"unsloth/gemma-4-E4B-it-qat-GGUF@8c5a9e4fd5482e2be20fe0bf013b4c262a8f4265/"
             "gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf",
             42, 18, 2560, 666, "dd589c105cbb7cb5f6459209b8829d0a8421cc75e6bedff1cfee67f05b479ae4"},
        Case{"unsloth/gemma-4-E4B-it-qat-GGUF@8c5a9e4fd5482e2be20fe0bf013b4c262a8f4265/"
             "gemma-4-E4B-it-qat-UD-Q2_K_XL.gguf",
             42, 18, 2560, 666, "17db63fea6961f88143497dde531688eb6048ecfdbc9ee1977b9c099e7cd0272"},
        Case{"google/gemma-4-E4B-it-qat-q4_0-gguf@4b4a2c1d584be7264f87aac328a1bc739ce81b6c/"
             "gemma-4-E4B_q4_0-it.gguf",
             42, 18, 2560, 666, "682fcb2c77d22d940ea9fa0df4bb220d924107d2ab3b2a9923e09a48c5dd31c5"},
        Case{"google/gemma-4-E4B-it@ee0ef6023621cff504d758262d4e04895a5af4a2", 42, 18, 2560},
        Case{"google/gemma-4-E4B-it-qat-q4_0-unquantized@476025a01dbf99361c062bbeca3d6a76bb4c4566",
             42, 18, 2560},
        Case{"google/gemma-4-E4B-it-qat-w4a16-ct@6cd26aaa2357fb2bad8c51699a7558a4d1a965bb", 42, 18,
             2560},
        Case{"unsloth/gemma-4-E2B-it-GGUF@0314792d7f1f7e229411f620751375812bb9faf2/"
             "gemma-4-E2B-it-Q8_0.gguf",
             35, 20, 1536, 541, "f105ffcdec1c32f1f5c80751677e0899947e7fbeb374ee0cd6fd1eebb383e834",
             kE2bSpecDigest},
        Case{"unsloth/gemma-4-E2B-it-GGUF@0314792d7f1f7e229411f620751375812bb9faf2/"
             "gemma-4-E2B-it-Q4_K_M.gguf",
             35, 20, 1536},
        Case{"unsloth/gemma-4-E2B-it-GGUF@0314792d7f1f7e229411f620751375812bb9faf2/"
             "gemma-4-E2B-it-BF16.gguf",
             35, 20, 1536},
        Case{"unsloth/gemma-4-E2B-it-qat-GGUF@66a399f68ddd113b06dff02fca9523e55465d11d/"
             "gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf",
             35, 20, 1536},
        Case{"unsloth/gemma-4-E2B-it-qat-GGUF@66a399f68ddd113b06dff02fca9523e55465d11d/"
             "gemma-4-E2B-it-qat-UD-Q2_K_XL.gguf",
             35, 20, 1536},
        Case{"google/gemma-4-E2B-it-qat-q4_0-gguf@675cff42a74c774d6cb76f76d8eacb49b48c9b93/"
             "gemma-4-E2B_q4_0-it.gguf",
             35, 20, 1536},
        Case{"google/gemma-4-E2B-it@3e22461f65e89153144f8adb70e3b8c2cc9845a7", 35, 20, 1536},
        Case{"google/gemma-4-E2B-it-qat-q4_0-unquantized@6befbaca7398925921802abd1f277b495b78b738",
             35, 20, 1536},
        Case{"google/gemma-4-E2B-it-qat-w4a16-ct@971342c08f607aa7779983f6b5289778b5d271a7", 35, 20,
             1536}),
    [](const ::testing::TestParamInfo<Case>& info) {
      std::string name(info.param.path.substr(info.param.path.find('/') + 1));
      std::erase_if(name, [](char ch) { return !std::isalnum(static_cast<unsigned char>(ch)); });
      return name.substr(0, 40) + std::to_string(info.index);
    });

}  // namespace
}  // namespace llmp::import
