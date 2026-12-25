// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/component_admission.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <functional>
#include <memory>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "artifact/composition.h"
#include "artifact_writer.h"
#include "base/bytes.h"
#include "base/sha256.h"
#include "components/component.h"
#include "components/numerics.h"
#include "components/state_encoding.h"
#include "components/step.h"
#include "dsv4_gguf_normalization_fixture.h"
#include "expected_error.h"
#include "families/gemma.h"
#include "image_family.h"
#include "import/normalize.h"
#include "import_target_fixture.h"
#include "ir/builder.h"
#include "kernels/common/lower.h"
#include "planner/pattern.h"
#include "planner/policy.h"
#include "qwen2_exl3_normalization_fixture.h"
#include "qwen2_gguf_normalization_fixture.h"
#include "qwen38_fixture.h"
#include "qwen38_gguf_normalization_fixture.h"
#include "runtime/calibration.h"
#include "runtime/component_admission_internal.h"
#include "runtime/numerical_evidence.h"
#include "spec/mappings/drafters.h"
#include "spec/mappings/gemma2.h"
#include "spec/mappings/gemma3.h"
#include "spec/mappings/gemma4.h"
#include "spec/mappings/qwen35.h"
#include "spec/mappings/qwen38.h"
#include "spec/stored.h"
#include "spec_fixtures.h"
#include "tokenizer_fixtures.h"

namespace {
namespace rt = llmp::runtime;
namespace sp = llmp::spec;
namespace fm = llmp::format;
namespace fam = llmp::test_support::families;
namespace pl = llmp::planner;

std::array<llmp::artifact::Source, 1> Origins(
    std::string_view name = "gemma-2-2b-it-Q8_0.gguf", std::uint64_t bytes = 2784495456ULL,
    std::string_view hex = "2d448a9aab894b8e8e18168cf3f490cb9f65632222f29f93514ac9ecc754debe") {
  llmp::base::Sha256Digest digest{};
  for (std::size_t i = 0; i < digest.size(); ++i) {
    unsigned byte = 0;
    const auto read = std::from_chars(hex.data() + 2 * i, hex.data() + 2 * i + 2, byte, 16);
    EXPECT_EQ(read.ec, std::errc{});
    digest[i] = static_cast<std::uint8_t>(byte);
  }
  return {{{std::string(name), llmp::base::Bytes(bytes), digest}}};
}

// Descriptor fixtures explicitly enroll their captured converted/native conventions.
// The production path obtains these records from the authenticated manifest.
void FixturePreprocessing(const sp::ModelSpec& model, sp::Source& source) {
  source.preprocessing.clear();
  for (const auto& fold : model.stages.front().folds) {
    auto names = llmp::components::FoldTensors(model, 0, fold);
    ASSERT_TRUE(names) << names.error();
    source.preprocessing.push_back({.name = fold,
                                    .tensors = std::move(*names),
                                    .source = !std::ranges::contains(source.folds, fold)});
  }
}

class ComponentAdmissionTest : public testing::Test {
 protected:
  sp::Source source = llmp::test_support::Gemma2Source();
  sp::ModelSpec model;
  std::array<llmp::artifact::Source, 1> origins = Origins();
  void SetUp() override {
    const auto values = fam::Gemma2Values(fam::Gemma2_2B());
    ASSERT_TRUE(values);
    auto made = sp::Synthesize(sp::mappings::Gemma2Mapping(), source, *values);
    ASSERT_TRUE(made) << (made ? "" : made.error());
    model = std::move(*made);
    FixturePreprocessing(model, source);
  }
};

// These descriptor-only approvals pin small independent inventories, not
// production checkpoints. The literal digests cover the dense F16 tensor
// and every part of the expert table and affine matrix; they are never
// derived by admission.
struct InventoryCase {
  std::string name;
  std::string_view container;
  fm::TensorFormat format;
  std::string_view digest;
};

InventoryCase ModelOptInventory(std::string name, fm::Encoding encoding, fm::Layout layout,
                                std::uint8_t stacked, std::uint64_t experts,
                                std::string_view digest) {
  return {.name = std::move(name),
          .container = "safetensors",
          .format = {.encoding = encoding,
                     .params = {.tensor_scale = encoding == fm::Encoding::kNvfp4 &&
                                                layout == fm::Layout::kSplit},
                     .layout = layout,
                     .stacked = stacked,
                     .shape = {.ne = {128, 256, experts, 1}, .rank = 3}},
          .digest = digest};
}

InventoryCase MlxInventory(std::uint8_t bits, std::uint32_t group, fm::AffineScale scale,
                           std::string_view digest) {
  const auto scale_name = fm::Info(fm::AffineScaleEncoding(scale)).name;
  return {.name = "Affine" + std::to_string(bits) + "Group" + std::to_string(group) +
                  std::string(scale_name),
          .container = "mlx",
          .format = {.encoding = fm::Encoding::kAffine,
                     .params = {.bits = bits, .group = group, .scale = scale},
                     .layout = fm::Layout::kSplit,
                     .shape = {.ne = {128, 64, 8, 1}, .rank = 3}},
          .digest = digest};
}

class ComponentInventoryTest : public testing::TestWithParam<InventoryCase> {
 protected:
  sp::Source source;
  rt::Approval approval;
  void SetUp() override {
    const auto& c = GetParam();
    source.architecture = "inventory-test";
    source.container = c.container == "mlx" ? "mlx" : "safetensors";
    source.tensors = {
        {.name = "dense.weight",
         .format = {.encoding = fm::Encoding::kF16,
                    .layout = fm::Layout::kDense,
                    .shape = {.ne = {128, 64, 1, 1}, .rank = 2}}},
        {.name = "weight", .format = c.format, .part = fm::PartRole::kCodes, .experts = true},
        {.name = "weight",
         .format = c.format,
         .part = fm::PartRole::kBlockScales,
         .experts = true}};
    if (c.container == "mlx" || c.format.params.tensor_scale)
      source.tensors.push_back(
          {.name = "weight",
           .format = c.format,
           .part = c.container == "mlx" ? fm::PartRole::kBiases : fm::PartRole::kTensorScale,
           .experts = true});
    if (c.container == "mlx") {
      auto matrix = c.format;
      matrix.shape.rank = 2;
      matrix.shape.ne[2] = 1;
      for (const auto part :
           {fm::PartRole::kCodes, fm::PartRole::kBlockScales, fm::PartRole::kBiases})
        source.tensors.push_back({.name = "linear.weight", .format = matrix, .part = part});
    }
    approval = {.name = c.name,
                .architecture = source.architecture,
                .container = source.container,
                .tensors = source.tensors.size(),
                .arrays = 1,
                .inventory = c.digest};
  }
};

TEST_P(ComponentInventoryTest, ExplicitApprovalAcceptsAlternateExpertCountsAndAffineParameters) {
  const auto checked = rt::internal::CheckInventory(source, approval);
  ASSERT_TRUE(checked) << (checked ? "" : checked.error());
  // The complete digest is independent of descriptor ordering.
  std::ranges::reverse(source.tensors);
  EXPECT_TRUE(rt::internal::CheckInventory(source, approval));
}

TEST_P(ComponentInventoryTest, PinnedInventoryRejectsDigestShapeEncodingAndParameterMutations) {
  const auto original = source;
  const auto differs = [](const std::string& error) {
    return error.contains("native tensor inventory differs from the approved checkpoint");
  };
  auto wrong_pin = approval;
  wrong_pin.inventory = "0000000000000000000000000000000000000000000000000000000000000000";
  EXPECT_EQ(llmp::test_support::Failed(rt::internal::CheckInventory(source, wrong_pin), differs),
            true);
  // These mutations remain structurally admissible, so rejection must be
  // by the immutable digest rather than a checkpoint-specific shape rule.
  for (auto& t : source.tensors)
    if (t.experts) ++t.format.shape.ne[2];
  EXPECT_EQ(llmp::test_support::Failed(rt::internal::CheckInventory(source, approval), differs),
            true);
  source = original;
  source.tensors.front().format.encoding = fm::Encoding::kBF16;
  EXPECT_EQ(llmp::test_support::Failed(rt::internal::CheckInventory(source, approval), differs),
            true);
  if (approval.container == "mlx") {
    for (int mutation = 0; mutation != 3; ++mutation) {
      SCOPED_TRACE(mutation);
      source = original;
      for (auto& t : source.tensors) {
        if (!t.experts) continue;
        auto& params = t.format.params;
        if (mutation == 0) params.bits = params.bits == 4 ? 8 : 4;
        if (mutation == 1) params.group = params.group == 32 ? 64 : 32;
        if (mutation == 2)
          params.scale = params.scale == fm::AffineScale::kF16 ? fm::AffineScale::kBF16
                                                               : fm::AffineScale::kF16;
      }
      EXPECT_EQ(llmp::test_support::Failed(rt::internal::CheckInventory(source, approval), differs),
                true);
    }
  }
}

TEST_P(ComponentInventoryTest, GenericStructureRejectsInvalidExpertGeometryAndParts) {
  const auto original = source;
  constexpr std::string_view kStructureError =
      "component artifact admission: native tensor layout, part, parameters or expert geometry "
      "differs";
  for (int mutation = 0; mutation != 5; ++mutation) {
    SCOPED_TRACE(mutation);
    source = original;
    auto& t = source.tensors[1];
    if (mutation == 0) t.format.shape.ne[2] = 0;
    if (mutation == 1) {
      // A valid matrix format cannot describe an expert array.
      t.format.shape.rank = 2;
      t.format.shape.ne[2] = 1;
    }
    if (mutation == 2) t.part = fm::PartRole::kData;
    if (mutation == 3) t.format.stacked = 0;
    if (mutation == 4) {
      if (approval.container == "mlx")
        t.format.params.group = 0;
      else
        t.format.shape.ne[0] = 127;  // not whole NVFP4/MXFP8 blocks
    }
    EXPECT_EQ(llmp::test_support::Failed(rt::internal::CheckInventory(source, approval)),
              kStructureError);
  }
}

INSTANTIATE_TEST_SUITE_P(
    ExplicitApprovals, ComponentInventoryTest,
    testing::Values(
        ModelOptInventory("Nvfp4Split8Experts", fm::Encoding::kNvfp4, fm::Layout::kSplit, 1, 8,
                          "9be42456b6011e75207978d20cb7065d2b4414499819f8b8eeee227275577fd4"),
        ModelOptInventory("Mxfp8Split64Experts", fm::Encoding::kMxfp8, fm::Layout::kSplit, 1, 64,
                          "066262bcff9e44b7db430a54c32a00be1a29e2453d10dab53c3d4380aa191af3"),
        ModelOptInventory("Nvfp4ScaleAtoms7Experts", fm::Encoding::kNvfp4, fm::Layout::kScaleAtoms,
                          1, 7, "b6a40f817de8c0059b2d3418bed55cd2b999c33192c439b0a99183252b17f0dc"),
        ModelOptInventory("Nvfp4StackedScaleAtoms16Experts", fm::Encoding::kNvfp4,
                          fm::Layout::kScaleAtoms, 2, 16,
                          "9d0c0a20b6ccf45a429bc0d30f0702bfd7c4aea9fefc540767b59164cc92802a"),
        MlxInventory(4, 32, fm::AffineScale::kF16,
                     "840ea77db0852ee13534ba17e47f7ac76d95d9b82d84cc9669f72b02b1f0a88b"),
        MlxInventory(4, 32, fm::AffineScale::kBF16,
                     "ae3c027084b41c84ef963cba255a0915dd0fc4102263252a4b15e473938f6d2e"),
        MlxInventory(4, 64, fm::AffineScale::kF16,
                     "7993d555be8ff0fcef2439251441c8f0b9174d956ba9d981152b1d6e967e5c10"),
        MlxInventory(4, 64, fm::AffineScale::kBF16,
                     "cbe6a966652357de6e92f285bb476a18cb529f9668db3b73f09a055818c68da6"),
        MlxInventory(4, 128, fm::AffineScale::kF16,
                     "2e72cc64ca3a96eb63e1667b9d578a70e893454628175ab5bf3bcd5476b29579"),
        MlxInventory(4, 128, fm::AffineScale::kBF16,
                     "c690b1b50094d34adb4de744bbe545f4774958e1ca319003c6b75a9b184187fa"),
        MlxInventory(8, 32, fm::AffineScale::kF16,
                     "424ce8883b291925e7353039ac0460aea7ed1fd10de66a52d3a029660ffef16b"),
        MlxInventory(8, 32, fm::AffineScale::kBF16,
                     "b4cb467d4db0d032090a6d94f18124532ce8df39fd35dc19a963e6a5e2baf1f9"),
        MlxInventory(8, 64, fm::AffineScale::kF16,
                     "ca8e9f80bc32001eddabe8c52bd35461035a8120cfadae1f4d04bb797a9646bb"),
        MlxInventory(8, 64, fm::AffineScale::kBF16,
                     "bdd85d682602bef01d73c7d546327ee32beb3d1ce63660a33e11b274bb12055f"),
        MlxInventory(8, 128, fm::AffineScale::kF16,
                     "48b663ba8aec4b7735c748380365a062d86f9975d1f0f6b26b4f3f61380840b6"),
        MlxInventory(8, 128, fm::AffineScale::kBF16,
                     "1bd4fb54172b709a871634b6f3dfab4f9a31e39645aa32c61b11704a99462ac4"),
        // A format-valid configuration beyond the shared GPU decoder's
        // current capability list: inventory qualification is separate.
        MlxInventory(3, 16, fm::AffineScale::kF32,
                     "fc4ddbe599ecf50d4a373f37455318cf5dd99fd30d30639d71a2d3817f5ea000")),
    [](const testing::TestParamInfo<InventoryCase>& info) { return info.param.name; });

// Positive admission/payment fixtures use a still-qualified dense encoding.
// This changes only descriptor test data, not grants or production artifacts.
void UseQualifiedDenseEncoding(sp::Source& source) {
  for (auto& tensor : source.tensors)
    if (tensor.format.encoding == fm::Encoding::kQ8_0) tensor.format.encoding = fm::Encoding::kQ6_K;
}

class NumericalOwner final {
 public:
  bool Charge(std::uint64_t bytes) const {
    ++charges;
    if (bytes > available) return false;
    available -= bytes;
    used += bytes;
    return true;
  }
  void Release(std::uint64_t bytes) const {
    used -= bytes;
    available += bytes;
    ++releases;
  }
  mutable std::uint64_t available = UINT64_MAX, used = 0, charges = 0, releases = 0;
};

std::shared_ptr<const llmp::kernels::ConstructionFunder> NumericalFunder(
    const std::shared_ptr<NumericalOwner>& owner) {
  return std::make_shared<const llmp::kernels::ConstructionFunder>(
      [owner](std::uint64_t bytes) { return owner->Charge(bytes); },
      [owner](std::uint64_t bytes) { owner->Release(bytes); });
}

llmp::planner::DeviceFacts NumericalDevice() {
  return {
      .device_class = "sm_121", .arch = 121, .device_model = "NVIDIA GB10", .multiprocessors = 48};
}

// Grants come from component contracts and evidence alone: no approval
// argument exists, and the source's container changes nothing.
TEST_F(ComponentAdmissionTest, NumericalContractsIgnoreContainerOrigin) {
  UseQualifiedDenseEncoding(source);
  auto owner = std::make_shared<NumericalOwner>();
  const auto funder = NumericalFunder(owner);
  const auto semantic = model.Digest();
  const auto bind = [&] {
    return rt::AdmittedNumerics(model, source, origins, semantic, {.context = 8192, .slots = 4}, 0,
                                NumericalDevice(), funder);
  };
  auto pinned_facts = bind();
  ASSERT_TRUE(pinned_facts && *pinned_facts);
  source.container = "safetensors";
  auto other_container = bind();
  ASSERT_TRUE(other_container && *other_container);
  EXPECT_EQ((*pinned_facts)->digest(), (*other_container)->digest());
  for (const auto& entry : (*pinned_facts)->entries()) {
    EXPECT_EQ(entry.change, llmp::planner::NumericalChange::kQ8VectorReduction);
    EXPECT_TRUE(entry.exact_dimensions);
    EXPECT_NE(entry.weight_role, UINT16_MAX);
    EXPECT_EQ(entry.semantic, semantic);
  }
}

// Two evidence records grant one product at one encoding and row only where
// the review found (F8, S-F5): the Qwen GGUF vector record and the final
// DeepSeek record share Q6_K block products at rows 1-4. Both
// grants are kept, in a total order that puts the incumbent recipe's first
// (ProjectNumerics), so a plan attributes the same evidence and status in
// every build (ExpectDefinedAttribution). Any other overlap is new and
// refused here.
// Grants for one site that differ only in their evidence keep a defined
// order: an incumbent recipe's first, then by evidence.
void ExpectDefinedAttribution(std::span<const llmp::planner::NumericalQualification> entries) {
  const auto site = [](const llmp::planner::NumericalQualification& e) {
    return std::tuple(e.change, e.stage, e.component, e.anchor, e.min_rows, e.max_rows, e.max_k,
                      e.max_n, e.weight_role);
  };
  for (std::size_t i = 1; i < entries.size(); ++i) {
    const auto& a = entries[i - 1];
    const auto& b = entries[i];
    if (site(a) != site(b)) continue;
    EXPECT_TRUE(a.incumbent_recipe >= b.incumbent_recipe &&
                (a.incumbent_recipe != b.incumbent_recipe || a.evidence <= b.evidence))
        << "grants for one site in an undefined order at " << i;
  }
}

TEST(NumericalEvidenceTableTest, RecordsOverlapOnlyAtTheKnownBlockProductRows) {
  const auto table = rt::ComponentNumericalEvidenceTable();
  struct Overlap {
    std::size_t first, second;
    fm::Encoding encoding;
    std::uint64_t row;
    bool operator==(const Overlap&) const = default;
  };
  std::vector<Overlap> overlaps;
  for (std::size_t a = 0; a < table.size(); ++a)
    for (std::size_t b = a + 1; b < table.size(); ++b) {
      const auto& x = table[a];
      const auto& y = table[b];
      if (x.pipeline != y.pipeline || x.change != y.change || x.semantic != y.semantic ||
          x.device_class != y.device_class || x.device_model != y.device_model ||
          x.arch != y.arch || x.multiprocessors != y.multiprocessors ||
          x.attention_head_dim != y.attention_head_dim)
        continue;
      // Records of different attention head sizes never qualify one site
      // (a record names its head size; VEncFA's tower records were not accepted).
      // Records grant only within their scopes (D3a-h): disjoint scopes
      // cannot both qualify one site.
      const bool shared_scope = std::ranges::any_of(x.scope, [&](const auto& entry) {
        return entry.roles.empty() ? rt::EvidenceScopeCovers(y, entry.component, {})
                                   : std::ranges::any_of(entry.roles, [&](std::string_view role) {
                                       return rt::EvidenceScopeCovers(y, entry.component, role);
                                     });
      });
      if (!shared_scope) continue;
      for (const auto encoding : x.encodings) {
        if (!std::ranges::contains(y.encodings, encoding)) continue;
        // A record without listed rows covers every row of its owner bound.
        if (x.rows.empty() || y.rows.empty()) {
          overlaps.push_back({a, b, encoding, 0});
          continue;
        }
        for (const auto row : x.rows)
          if (std::ranges::contains(y.rows, row)) overlaps.push_back({a, b, encoding, row});
      }
    }
  ASSERT_EQ(overlaps.size(), 4U);
  const auto& first = table[overlaps.front().first];
  const auto& second = table[overlaps.front().second];
  EXPECT_EQ(first.semantic, "product.block32_q8");
  EXPECT_EQ(first.report, "docs/experiments/qwen38-gguf/README.md");
  EXPECT_FALSE(first.incumbent_recipe);
  EXPECT_EQ(second.report, "docs/experiments/m36-final/README.md");
  EXPECT_TRUE(second.incumbent_recipe);
  for (const auto& overlap : overlaps) {
    EXPECT_EQ(overlap.first, overlaps.front().first);
    EXPECT_EQ(overlap.second, overlaps.front().second);
    EXPECT_EQ(overlap.encoding, fm::Encoding::kQ6_K);
    EXPECT_GE(overlap.row, 1U);
    EXPECT_LE(overlap.row, 4U);
  }
}

// D3a-h: a record joins a declared site only where its scope names the
// site's component kind and role; an empty scope grants nothing.
TEST(NumericalEvidenceScopeTest, AJoinNeedsTheComponentAndRoleInTheRecordsScope) {
  namespace co = llmp::components;
  static constexpr std::array kEncodings{fm::Encoding::kQ8_0};
  static constexpr std::string_view kDigest =
      "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
  static constexpr std::array<std::string_view, 2> kRoles{"q", "k"};
  static constexpr std::array kAnchors{llmp::ir::Primitive(llmp::ir::Op::kMatMul)};
  static constexpr std::array<std::string_view, 3> kSiteRoles{"q", "k", "v"};
  const co::NumericalSite site{.semantic = "product.block32_i16",
                               .change = pl::NumericalChange::kBlock32I16ProductInput,
                               .anchors = kAnchors,
                               .roles = kSiteRoles,
                               .encodings = kEncodings};
  const std::array scope{rt::NumericalEvidenceScope{"attention.dense", kRoles},
                         rt::NumericalEvidenceScope{"norm.adaptive"}};
  rt::ComponentNumericalEvidence record{.change = site.change,
                                        .semantic = site.semantic,
                                        .report = "synthetic",
                                        .digest = kDigest,
                                        .device_class = "sm_121",
                                        .device_model = "NVIDIA GB10",
                                        .arch = 121,
                                        .multiprocessors = 48,
                                        .encodings = kEncodings,
                                        .scope = scope};
  const auto device = NumericalDevice();
  const auto joins = [&](std::string_view component, std::string_view role) {
    return rt::EvidenceJoinsSite(record, rt::NumericalPipeline::kLlm, site, component, role,
                                 fm::Encoding::kQ8_0, device);
  };
  EXPECT_TRUE(joins("attention.dense", "q"));
  EXPECT_TRUE(joins("attention.dense", "k"));
  // The site declares v, the record does not name it.
  EXPECT_FALSE(joins("attention.dense", "v"));
  // The same semantic on another component does not borrow the record.
  EXPECT_FALSE(joins("attention.mqa", "q"));
  EXPECT_FALSE(joins("attention.qsa", "q"));
  // An activation-only entry covers that component's role-less sites only.
  EXPECT_TRUE(rt::EvidenceScopeCovers(record, "norm.adaptive", {}));
  EXPECT_FALSE(rt::EvidenceScopeCovers(record, "norm.adaptive", "q"));
  EXPECT_FALSE(rt::EvidenceScopeCovers(record, "attention.dense", {}));
  // Every other join condition still holds alongside the scope.
  EXPECT_FALSE(rt::EvidenceJoinsSite(record, rt::NumericalPipeline::kImage, site, "attention.dense",
                                     "q", fm::Encoding::kQ8_0, device));
  EXPECT_FALSE(rt::EvidenceJoinsSite(record, rt::NumericalPipeline::kLlm, site, "attention.dense",
                                     "q", fm::Encoding::kQ4_0, device));
  // Precision-equivalent CUDA architectures (sm_80+ for I16) generalize;
  // pre-Ampere (sm_75) and non-CUDA devices still do not join.
  for (const auto& [cls, arch, sms] :
       std::array<std::tuple<const char*, std::uint32_t, std::uint32_t>, 3>{
           {{"sm_86", 86, 80}, {"sm_90", 90, 132}, {"sm_120", 120, 170}}}) {
    auto eq = device;
    eq.device_class = cls;
    eq.device_model = "unseen GPU";
    eq.arch = arch;
    eq.multiprocessors = sms;
    EXPECT_TRUE(rt::EvidenceJoinsSite(record, rt::NumericalPipeline::kLlm, site, "attention.dense",
                                      "q", fm::Encoding::kQ8_0, eq));
  }
  auto turing = device;
  turing.device_class = "sm_75";
  turing.arch = 75;
  EXPECT_FALSE(rt::EvidenceJoinsSite(record, rt::NumericalPipeline::kLlm, site, "attention.dense",
                                     "q", fm::Encoding::kQ8_0, turing));
  // Explicit exclusion hook blocks a specific (component, role) even under
  // generalize_scope = true.
  static constexpr std::array<std::string_view, 1> kExcludedRole{"k"};
  static constexpr std::array kExcludedScope{
      rt::NumericalEvidenceScope{"attention.dense", kExcludedRole}};
  record.generalize_scope = true;
  record.excluded_scope = kExcludedScope;
  EXPECT_TRUE(joins("attention.dense", "q"));
  EXPECT_FALSE(joins("attention.dense", "k"));
  EXPECT_TRUE(joins("attention.mqa", "q"));
  // No scope (no provenance), no grant.
  record.scope = {};
  EXPECT_FALSE(joins("attention.dense", "q"));
}

TEST(NumericalEvidenceScopeTest, SinkhornCarryCoversOnlyFloatingProjectionStorage) {
  const auto records = rt::ComponentNumericalEvidenceTable();
  const auto record = std::ranges::find(records, "hc.sinkhorn_bf16_residual_carry",
                                        &rt::ComponentNumericalEvidence::semantic);
  ASSERT_NE(record, records.end());
  const llmp::components::NumericalSite site{.semantic = record->semantic,
                                             .change = pl::NumericalChange::kBf16ResidualCarry,
                                             .anchors = {},
                                             .roles = {},
                                             .encodings = {}};
  const auto joins = [&](std::string_view role, fm::Encoding encoding) {
    // F32 and narrow floating storage have independent reports.
    return std::ranges::any_of(records, [&](const auto& evidence) {
      return rt::EvidenceJoinsSite(evidence, rt::NumericalPipeline::kLlm, site, "hc.mix", role,
                                   encoding, NumericalDevice());
    });
  };
  for (const auto encoding : {fm::Encoding::kF32, fm::Encoding::kF16, fm::Encoding::kBF16})
    EXPECT_TRUE(joins("fn", encoding));
  EXPECT_FALSE(joins("fn", fm::Encoding::kNvfp4));
  EXPECT_FALSE(joins("base", fm::Encoding::kBF16));
}

// Every record has a scope, and each scope entry names a catalogued component
// that declares a site of the record's semantic and change with exactly those
// roles available: no dangling entry and no role the component does not declare.
TEST(NumericalEvidenceScopeTest, EveryScopeNamesDeclaredSitesOfItsSemantic) {
  namespace co = llmp::components;
  for (const auto& record : rt::ComponentNumericalEvidenceTable()) {
    SCOPED_TRACE(std::string(record.report) + " " + std::string(record.semantic));
    EXPECT_FALSE(record.scope.empty());
    for (const auto& entry : record.scope) {
      SCOPED_TRACE(std::string(entry.component));
      std::vector<const co::NumericalSite*> sites;
      for (const co::ComponentDef* def : co::Catalog())
        if (def->kind == entry.component)
          for (const auto& site : def->numerical)
            if (site.semantic == record.semantic && site.change == record.change)
              sites.push_back(&site);
      ASSERT_FALSE(sites.empty());
      if (entry.roles.empty()) {
        EXPECT_TRUE(
            std::ranges::any_of(sites, [](const auto* site) { return site->roles.empty(); }));
        continue;
      }
      for (const auto role : entry.roles)
        EXPECT_TRUE(std::ranges::any_of(sites, [&](const auto* site) {
          return std::ranges::contains(site->roles, role);
        })) << role;
    }
  }
}

// Prepared qwen4_exp BF16 vector input scopes name declared sites on every
// listed component and join a synthetic test record, while no active record in
// ComponentNumericalEvidenceTable() attaches them until GB10 evidence lands.
TEST(NumericalEvidenceScopeTest, Qwen4ExpBf16VectorInputScopesMatchDeclaredSitesAndJoinTestRecord) {
  namespace co = llmp::components;
  constexpr std::array kAffineEnc{fm::Encoding::kAffine};
  const auto check_scope = [&](std::span<const rt::NumericalEvidenceScope> scope,
                               std::string_view semantic) {
    ASSERT_FALSE(scope.empty());
    const rt::ComponentNumericalEvidence synthetic{
        .change = llmp::ir::NumericalChange::kBf16VectorProductInput,
        .semantic = semantic,
        .report = "test-synthetic",
        .digest = "0000000000000000000000000000000000000000000000000000000000000000",
        .device_class = "sm_121",
        .device_model = "NVIDIA GB10",
        .arch = 121,
        .multiprocessors = 48,
        .encodings = kAffineEnc,
        .scope = scope,
        .rows_per_owner = 16,
        .owners = 4};
    for (const auto& entry : scope) {
      std::vector<const co::NumericalSite*> sites;
      for (const co::ComponentDef* def : co::Catalog())
        if (def->kind == entry.component)
          for (const auto& site : def->numerical)
            if (site.semantic == semantic &&
                site.change == llmp::ir::NumericalChange::kBf16VectorProductInput)
              sites.push_back(&site);
      ASSERT_FALSE(sites.empty()) << entry.component;
      for (const auto role : entry.roles) {
        const auto it = std::ranges::find_if(
            sites, [&](const auto* site) { return std::ranges::contains(site->roles, role); });
        ASSERT_NE(it, sites.end()) << entry.component << "." << role;
        EXPECT_TRUE(rt::EvidenceJoinsSite(synthetic, rt::NumericalPipeline::kLlm, **it,
                                          entry.component, role, fm::Encoding::kAffine,
                                          NumericalDevice()))
            << entry.component << "." << role;
      }
    }
  };
  check_scope(rt::Qwen4ExpBf16VectorInputScope(), "product.bf16_vector_input");
  check_scope(rt::Qwen4ExpGdnSigmoidBf16VectorInputScope(), "gdn.sigmoid_bf16_vector_input");
  check_scope(rt::Qwen4ExpSelectedBf16VectorInputScope(), "product.selected_bf16_vector_input");
  // Rank-1 shared_gate is not a matrix product and must be excluded from ffn.moe scope.
  for (const auto& entry : rt::Qwen4ExpBf16VectorInputScope()) {
    if (entry.component == "ffn.moe") {
      EXPECT_FALSE(std::ranges::contains(entry.roles, "shared_gate"));
    }
  }
}

// The three accepted I16 reports are scoped to exactly the roles their
// `roles` objects name (no attention.mqa, attention.qsa or embedding.inject).
TEST(NumericalEvidenceScopeTest, AcceptedI16ReportsKeepTheirNamedRoles) {
  using Named = std::vector<std::pair<std::string, std::vector<std::string>>>;
  const Named expected{{"attention.dense", {"q", "k", "v", "output"}},
                       {"attention.borrowed", {"q", "k", "v", "output"}},
                       {"ffn.glu", {"gate", "up", "down"}},
                       {"ffn.moe", {"gate", "up", "down"}},
                       {"head.linear", {"weight"}},
                       {"attention.gdn", {"qkv", "gate"}},
                       {"hc.mix", {"down", "up"}},
                       {"residual.ple", {"key", "value"}}};
  unsigned accepted = 0;
  for (const auto& record : rt::ComponentNumericalEvidenceTable()) {
    if (!record.report.starts_with("docs/experiments/m35-d3a-ggml-v090/q8-i16-") ||
        record.report.contains("mqa-qsa"))
      continue;
    ++accepted;
    Named actual;
    for (const auto& entry : record.scope)
      actual.emplace_back(std::string(entry.component),
                          std::vector<std::string>(entry.roles.begin(), entry.roles.end()));
    EXPECT_EQ(actual, expected) << record.report;
    for (const auto component : {"attention.mqa", "attention.qsa", "embedding.inject"})
      EXPECT_FALSE(std::ranges::any_of(record.scope, [&](const auto& entry) {
        return entry.component == component;
      })) << record.report;
  }
  EXPECT_EQ(accepted, 3U);
}

TEST_F(ComponentAdmissionTest, MissingDeviceOrEncodingEvidenceKeepsExactPathWithoutPayment) {
  UseQualifiedDenseEncoding(source);
  auto owner = std::make_shared<NumericalOwner>();
  const auto funder = NumericalFunder(owner);
  const auto semantic = model.Digest();
  for (const auto mutation : {0, 1, 2, 3}) {
    auto device = NumericalDevice();
    if (mutation == 0) {
      device.device_class = "sm_75";
      device.arch = 75;
    }
    if (mutation == 1) device.device_class = "cpu";
    if (mutation == 2) device.multiprocessors = 0;
    if (mutation == 3) device = {};
    auto facts = rt::AdmittedNumerics(model, source, origins, semantic,
                                      {.context = 8192, .slots = 4}, 0, device, funder);
    ASSERT_TRUE(facts);
    EXPECT_FALSE(*facts);
  }
  EXPECT_EQ(owner->charges, 0U);
  for (auto& tensor : source.tensors)
    if (tensor.format.encoding == fm::Encoding::kQ6_K) tensor.format.encoding = fm::Encoding::kQ2_0;
  auto uncovered =
      rt::AdmittedNumerics(model, source, origins, semantic, {.context = 8192, .slots = 4}, 0,
                           NumericalDevice(), funder);
  ASSERT_TRUE(uncovered);
  EXPECT_FALSE(*uncovered);
  EXPECT_EQ(owner->charges, 0U);
}

TEST_F(ComponentAdmissionTest, NumericalProjectionAuthenticatesAndRetainsPaidStorage) {
  UseQualifiedDenseEncoding(source);
  auto owner = std::make_shared<NumericalOwner>();
  auto funder = NumericalFunder(owner);
  const auto semantic = model.Digest();
  const auto bind = [&](std::shared_ptr<const llmp::kernels::ConstructionFunder> payment) {
    return rt::AdmittedNumerics(model, source, origins, semantic, {.context = 8192, .slots = 4}, 0,
                                NumericalDevice(), payment);
  };
  auto wrong = semantic;
  wrong[0] ^= 1;
  EXPECT_FALSE(rt::AdmittedNumerics(model, source, origins, wrong, {.context = 8192, .slots = 4}, 0,
                                    NumericalDevice(), funder));
  const auto original = source.tensors.front();
  source.tensors.front().format.encoding = static_cast<fm::Encoding>(UINT16_MAX);
  EXPECT_FALSE(bind(funder));
  source.tensors.front() = original;
  EXPECT_EQ(owner->charges, 0U);
  EXPECT_FALSE(bind({}));
  owner->available = 0;
  EXPECT_FALSE(bind(funder));
  EXPECT_EQ(owner->used, 0U);
  owner->available = UINT64_MAX;
  auto facts = bind(funder);
  ASSERT_TRUE(facts && *facts);
  EXPECT_GT(owner->used, (*facts)->host_bytes());
  std::weak_ptr<const llmp::kernels::ConstructionFunder> payer = funder;
  funder.reset();
  EXPECT_FALSE(payer.expired());
  facts->reset();
  EXPECT_TRUE(payer.expired());
  EXPECT_EQ(owner->used, 0U);
  EXPECT_EQ(owner->releases, 1U);
}

// The alias-wide Q8_0 KV encoding is applied after admission (component
// build) and touches no numerical site: the encoded spec projects the same
// grants under the admitted identity, which a Q8_0 alias was once refused
// ("numerical semantic identity differs"). Any other change is still refused.
TEST_F(ComponentAdmissionTest, AliasQ8KvEncodingKeepsTheAdmittedNumericalIdentity) {
  UseQualifiedDenseEncoding(source);
  auto owner = std::make_shared<NumericalOwner>();
  const auto funder = NumericalFunder(owner);
  const auto semantic = model.Digest();
  const auto bind = [&](const sp::ModelSpec& projected) {
    return rt::AdmittedNumerics(projected, source, origins, semantic, {.context = 8192, .slots = 4},
                                0, NumericalDevice(), funder);
  };
  auto encoded = model;
  const auto bytes = llmp::components::KvCacheEncodingBytes(encoded, fm::Encoding::kQ8_0);
  ASSERT_TRUE(bytes) << bytes.error();
  ASSERT_TRUE(llmp::components::ApplyKvCacheEncoding(encoded, fm::Encoding::kQ8_0, *bytes));
  ASSERT_NE(encoded.Digest(), semantic);
  EXPECT_EQ(llmp::components::WithoutKvCacheEncoding(encoded), model);
  auto plain = bind(model);
  auto q8 = bind(encoded);
  ASSERT_TRUE(plain && *plain) << (plain ? "" : plain.error());
  ASSERT_TRUE(q8 && *q8) << (q8 ? "" : q8.error());
  EXPECT_EQ((*plain)->digest(), (*q8)->digest());
  for (const auto& entry : (*q8)->entries()) EXPECT_EQ(entry.semantic, semantic);
  // Another change to the encoded spec is not the admitted spec.
  auto other = encoded;
  other.stages.front().context /= 2;
  auto refused = bind(other);
  ASSERT_FALSE(refused);
  EXPECT_NE(refused.error().find("numerical semantic identity differs"), std::string::npos);
  // An explicit F16 setting is not the admitted spec either.
  for (auto& layer : encoded.stages.front().layers)
    for (auto& component : layer.components)
      for (auto& p : component.params)
        if (p.name == "kv_encoding") p.value = std::string("f16");
  EXPECT_FALSE(bind(encoded));
}

class NumericalBackendOwner final : public llmp::kernels::BackendOwner {
 public:
  NumericalBackendOwner(llmp::kernels::StepBackend table, std::shared_ptr<NumericalOwner> payer)
      : table_(std::move(table)), payer_(std::move(payer)) {}
  const llmp::kernels::StepBackend& backend() const override { return table_; }
  bool Charge(std::uint64_t bytes) const override { return payer_->Charge(bytes); }
  void Release(std::uint64_t bytes) const override { payer_->Release(bytes); }
  std::expected<llmp::execution::BackendDeclaration, std::string> Ready() const override {
    return std::unexpected("admission-only owner has no executable declaration");
  }

 private:
  const llmp::kernels::StepBackend table_;
  const std::shared_ptr<NumericalOwner> payer_;
};

TEST(ComponentAdmissionModelOptTest, ServingNumericsUseOwnedFactsAndPayerInsteadOfTokenFields) {
  const auto fixture = llmp::test_support::qwen38::NativeModelOpt();
  const auto origins = llmp::test_support::qwen38::ModelOptOrigins();
  auto payer = std::make_shared<NumericalOwner>();
  llmp::kernels::StepBackend table{.device = NumericalDevice(),
                                   .construction_funder = NumericalFunder(payer)};
  const auto bind = [&](const llmp::kernels::StepBackend& backend) {
    return rt::AdmittedNumerics(fixture.model, fixture.source, origins, fixture.model.Digest(),
                                {.context = 8192, .slots = 4}, 0, backend);
  };
  const auto absent = bind({});
  ASSERT_TRUE(absent);
  EXPECT_FALSE(*absent);
  auto direct = bind(table);
  ASSERT_TRUE(direct && *direct);
  ASSERT_FALSE((*direct)->entries().empty());
  for (const auto change : {llmp::planner::NumericalChange::kBf16HyperConnectionIntermediates,
                            llmp::planner::NumericalChange::kMxfp8ProductInput,
                            llmp::planner::NumericalChange::kBf16ProductInputAndResult,
                            llmp::planner::NumericalChange::kNvfp4ExpertIntermediates})
    EXPECT_GT(std::ranges::count((*direct)->entries(), change,
                                 &llmp::planner::NumericalQualification::change),
              0);
  llmp::kernels::StepBackend token{.owner = std::make_shared<NumericalBackendOwner>(table, payer)};
  EXPECT_EQ(token.device.arch, 0U);
  EXPECT_TRUE(token.device.device_class.empty());
  EXPECT_FALSE(token.construction_funder);
  auto declared = bind(token);
  ASSERT_TRUE(declared && *declared);
  EXPECT_EQ((*declared)->entries().size(), (*direct)->entries().size());
  EXPECT_EQ((*declared)->digest(), (*direct)->digest());
  auto impostor = std::make_shared<NumericalOwner>();
  impostor->available = 0;
  token.device = {.device_class = "forged", .arch = 86};
  token.construction_funder = NumericalFunder(impostor);
  auto unchanged = bind(token);
  ASSERT_TRUE(unchanged && *unchanged);
  EXPECT_EQ((*unchanged)->digest(), (*direct)->digest());
  EXPECT_EQ(impostor->charges, 0U);
  // Plausible wrapper facts cannot authorize an unqualified owned device.
  auto unknown = table;
  unknown.device = {};
  token.owner = std::make_shared<NumericalBackendOwner>(std::move(unknown), payer);
  token.device = NumericalDevice();
  auto denied = bind(token);
  ASSERT_TRUE(denied);
  EXPECT_FALSE(*denied);
  // Nor can a wrapper's payer replace a missing authoritative payer.
  auto unpaid = table;
  unpaid.construction_funder.reset();
  token.owner = std::make_shared<NumericalBackendOwner>(std::move(unpaid), payer);
  token.construction_funder = table.construction_funder;
  EXPECT_FALSE(bind(token));
}

// Generalized D-126: an owner-scoped record's row-local arithmetic generalizes
// across any owners >= 1 and any rows_per_owner >= 1 (no artificial C4 / 4096
// ceiling), so 2, 4, 8, and 12-slot servers all receive unbounded row grants.
TEST(ComponentAdmissionModelOptTest, OwnerScopedNumericsGrantTheirMeasuredRowsAtAnySlotCount) {
  const auto fixture = llmp::test_support::qwen38::NativeModelOpt();
  const auto origins = llmp::test_support::qwen38::ModelOptOrigins();
  auto payer = std::make_shared<NumericalOwner>();
  const llmp::kernels::StepBackend table{.device = NumericalDevice(),
                                         .construction_funder = NumericalFunder(payer)};
  const auto bind = [&](std::uint32_t slots) {
    return rt::AdmittedNumerics(fixture.model, fixture.source, origins, fixture.model.Digest(),
                                {.context = 8192, .slots = slots}, 0, table);
  };
  const auto two = bind(2), four = bind(4), eight = bind(8), twelve = bind(12);
  ASSERT_TRUE(two && *two && four && *four && eight && *eight && twelve && *twelve);
  EXPECT_EQ((*eight)->entries().size(), (*four)->entries().size());
  EXPECT_EQ((*eight)->digest(), (*four)->digest());
  EXPECT_EQ((*twelve)->entries().size(), (*four)->entries().size());
  EXPECT_EQ((*twelve)->digest(), (*four)->digest());
  EXPECT_EQ((*two)->entries().size(), (*four)->entries().size());
  EXPECT_EQ((*two)->digest(), (*four)->digest());
  EXPECT_GT(std::ranges::count((*twelve)->entries(),
                               llmp::planner::NumericalChange::kNvfp4ExpertIntermediates,
                               &llmp::planner::NumericalQualification::change),
            0);
  for (const auto& entry : (*twelve)->entries()) {
    EXPECT_EQ(entry.min_rows, 1U);
    EXPECT_EQ(entry.max_rows, std::numeric_limits<std::uint64_t>::max());
  }
}

TEST_F(ComponentAdmissionTest, NativeNumericalContractsUseActualEncodingAcrossContainers) {
  auto fixture = llmp::test_support::qwen38::NativeModelOpt();
  FixturePreprocessing(fixture.model, fixture.source);
  auto opt_origins = llmp::test_support::qwen38::ModelOptOrigins();
  auto owner = std::make_shared<NumericalOwner>();
  const auto funder = NumericalFunder(owner);
  const auto semantic = fixture.model.Digest();
  const auto bind = [&] {
    return rt::AdmittedNumerics(fixture.model, fixture.source, opt_origins, semantic,
                                {.context = 8192, .slots = 4}, 0, NumericalDevice(), funder);
  };
  auto native = bind();
  ASSERT_TRUE(native && *native);
  fixture.source.container = "gguf";
  auto gguf_origin = bind();
  ASSERT_TRUE(gguf_origin && *gguf_origin);
  EXPECT_EQ((*native)->digest(), (*gguf_origin)->digest());
  bool hc = false, prepared = false, experts = false;
  for (const auto& entry : (*native)->entries()) {
    hc |= entry.change == llmp::planner::NumericalChange::kBf16HyperConnectionIntermediates;
    prepared |= entry.change == llmp::planner::NumericalChange::kMxfp8ProductInput;
    experts |= entry.change == llmp::planner::NumericalChange::kNvfp4ExpertIntermediates;
  }
  EXPECT_TRUE(hc);
  EXPECT_TRUE(prepared);
  EXPECT_TRUE(experts);
}

TEST(ComponentAdmissionModelOptTest, GdnMxfp8ResultRoundingReachesTheRegisteredRewrite) {
  namespace ir = llmp::ir;
  namespace pl = llmp::planner;
  namespace co = llmp::components;
  const auto fixture = llmp::test_support::qwen38::NativeModelOpt();
  const auto origins = llmp::test_support::qwen38::ModelOptOrigins();
  const auto instances = co::InstancesOf(fixture.model, 0);
  ASSERT_TRUE(instances);
  const co::Instance* gdn = nullptr;
  for (const auto& layer : instances->layers)
    for (const auto& instance : layer)
      if (!gdn && instance.ref->kind == "attention.gdn") gdn = &instance;
  ASSERT_NE(gdn, nullptr);
  const auto site = std::ranges::find(gdn->def->numerical, "gdn.product_bf16_intermediates",
                                      &co::NumericalSite::semantic);
  ASSERT_NE(site, gdn->def->numerical.end());
  for (const auto role : {"qkv", "gate", "alpha", "beta", "output", "norm"}) {
    for (const auto encoding : {fm::Encoding::kMxfp8, fm::Encoding::kBF16, fm::Encoding::kF16,
                                fm::Encoding::kF32, fm::Encoding::kNvfp4}) {
      EXPECT_EQ(
          co::NumericalSiteApplies(*site, *gdn, ir::Primitive(ir::Op::kMatMul), role, encoding),
          encoding == fm::Encoding::kMxfp8 &&
              (std::string_view(role) == "qkv" || std::string_view(role) == "gate"));
    }
  }
  auto payer = std::make_shared<NumericalOwner>();
  llmp::kernels::StepBackend table{.device = NumericalDevice(),
                                   .construction_funder = NumericalFunder(payer)};
  const llmp::kernels::StepBackend declared{
      .owner = std::make_shared<NumericalBackendOwner>(table, payer)};
  const auto numerical =
      rt::AdmittedNumerics(fixture.model, fixture.source, origins, fixture.model.Digest(),
                           {.context = 8192, .slots = 4}, 0, declared);
  ASSERT_TRUE(numerical && *numerical);
  // This fake implementation only answers availability: authority comes from
  // the real serving projection, never a fixture-created numerical grant.
  auto registry = llmp::execution::Registry::Create({llmp::execution::Implementation{
      .name = "test.gdn.product",
      .operation = ir::Primitive(ir::Op::kMatMul),
      .source = "fake",
      .revision = "r1",
      .build = "cpu",
      .variant = "test",
      .capability = llmp::execution::Capability{.op = ir::Primitive(ir::Op::kMatMul)}}});
  ASSERT_TRUE(registry);
  const auto* pattern = pl::FindPattern("bf16_rows");
  ASSERT_NE(pattern, nullptr);
  // The two observed prefill/scoring row counts, plus domain/ownership refusals.
  for (const std::uint64_t rows : {61U, 997U}) {
    for (const std::string_view role : {"qkv", "gate", "output"}) {
      for (const unsigned refusal : {0U, 1U, 2U, 3U}) {
        SCOPED_TRACE(std::string(role) + ":" + std::to_string(rows) + ":" +
                     std::to_string(refusal));
        const auto binding = std::ranges::find(gdn->ref->weights, role, &sp::WeightBinding::role);
        ASSERT_NE(binding, gdn->ref->weights.end());
        const auto source =
            std::ranges::find(fixture.source.tensors, binding->tensor, &sp::SourceTensor::name);
        ASSERT_NE(source, fixture.source.tensors.end());
        const auto ordinal = co::RoleIndex(*gdn->def, role);
        ASSERT_TRUE(ordinal);
        const auto k = source->format.shape.ne[0], n = source->format.shape.ne[1];
        const auto count = refusal == 3 ? 16385U : rows;  // beyond four owners' 4096 rows
        ir::Builder b;
        b.SetComponent(gdn->index);
        const auto input =
            b.Prepare(b.Input(ir::Dense(fm::Encoding::kF32, ir::ShapeOf({k, count}))),
                      fm::Encoding::kMxfp8, fm::Layout::kScaleAtoms);
        const auto weight = b.Weight(
            source->format, ir::WeightRef{.stage = static_cast<std::uint16_t>(refusal == 1 ? 1 : 0),
                                          .component = gdn->index,
                                          .role = *ordinal,
                                          .layer = gdn->layer});
        const auto product = b.MatMul(weight, input);
        const auto shaped = b.Reshape(product, ir::ShapeOf({n, count}));
        if (role == "gate") {
          const auto heads = b.Reshape(shaped, ir::ShapeOf({128, n / 128, count}));
          const auto values =
              b.Input(ir::Dense(fm::Encoding::kF32, ir::ShapeOf({128, n / 128, count})));
          const auto norm = b.Input(ir::Dense(fm::Encoding::kF32, ir::ShapeOf({128})));
          b.Output(b.Fused(ir::FusedKind::kNormGate, std::array{values, norm, heads},
                           ir::NormGateParams{.eps = 1e-6F, .gate = ir::NormGateFn::kSigmoid})[0]);
        } else {
          // Even the denied output role has a structurally eligible consumer:
          // graph matching alone must not substitute for the component's role.
          b.Output(b.Fused(ir::FusedKind::kGdnHistory, std::array{shaped},
                           ir::GdnHistoryParams{.taps = 3})[0]);
        }
        const auto graph = std::move(b).Finish();
        ASSERT_TRUE(graph) << (graph ? "" : graph.error().detail);
        pl::Policy policy{.enabled = {"bf16_rows"}, .numerical = *numerical, .active_stage = 0};
        auto device = NumericalDevice();
        if (refusal == 2) device.arch = 86;
        const pl::SelectionView selection(*registry, device, policy, false, false);
        auto result = pl::ApplyPatternTable(std::span(pattern, 1), *graph, selection, nullptr);
        ASSERT_TRUE(result) << (result ? "" : result.error().detail);
        ASSERT_TRUE(result->dropped.empty());
        // Generalized D-126: 16,385 rows (beyond 4 * 4096) now receives the
        // owner-scoped BF16 rounding grant, while wrong stage (1) and wrong
        // device arch (2) still refuse.
        const bool rounded = role != "output" && (refusal == 0 || refusal == 3);
        EXPECT_EQ(result->applied.size(), rounded ? 1U : 0U);
        for (const auto id : {product, shaped}) {
          const auto mapped = result->tensors.at(id.v);
          ASSERT_TRUE(mapped.valid());
          const auto& output = result->graph.tensor(mapped);
          EXPECT_EQ(output.format.encoding, rounded ? fm::Encoding::kBF16 : fm::Encoding::kF32);
          EXPECT_EQ(output.nb[0], rounded ? 2U : 4U);
          EXPECT_EQ(output.nb[1], n * (rounded ? 2U : 4U));
        }
      }
    }
  }
}

TEST(ComponentAdmissionGgufTest, MixedExpertsStayQualifiedWhileDenseQ8PleHasNoGrant) {
  namespace co = llmp::components;
  namespace pl = llmp::planner;
  auto checkpoint = llmp::test_support::Qwen38GgufCheckpoint();
  const auto bound = llmp::import::NormalizationBound(checkpoint);
  ASSERT_TRUE(bound);
  auto normalized =
      llmp::import::Normalize(std::move(checkpoint), {bound->metadata_bytes, bound->work_units});
  ASSERT_TRUE(normalized) << (normalized ? "" : normalized.error().ToString());
  auto source = normalized->canonical();
  const auto& model = normalized->spec();
  const auto instances = co::InstancesOf(model, 0);
  ASSERT_TRUE(instances);
  auto owner = std::make_shared<NumericalOwner>();
  const auto bind = [&] {
    return rt::AdmittedNumerics(model, source, Origins(), model.Digest(),
                                {.context = 8192, .slots = 4}, 0, NumericalDevice(),
                                NumericalFunder(owner));
  };
  const auto facts = bind();
  ASSERT_TRUE(facts && *facts);
  ExpectDefinedAttribution((*facts)->entries());
  unsigned ple_products = 0, mixed_experts = 0;
  for (const auto& layer : instances->layers) {
    for (const auto& instance : layer) {
      for (const auto& binding : instance.ref->weights) {
        const auto tensor =
            std::ranges::find(source.tensors, binding.tensor, &sp::SourceTensor::name);
        ASSERT_NE(tensor, source.tensors.end());
        const bool ple = instance.ref->kind == "residual.ple" &&
                         (binding.role == "key" || binding.role == "value");
        const bool mixed = instance.ref->kind == "ffn.moe" &&
                           (binding.role == "gate_experts" || binding.role == "up_experts") &&
                           tensor->format.encoding == fm::Encoding::kIQ3_S;
        if (!ple && !mixed) continue;
        if (ple) {
          ++ple_products;
          EXPECT_EQ(tensor->format.encoding, fm::Encoding::kQ8_0);
          const auto& site = instance.def->numerical.front();
          EXPECT_FALSE(co::NumericalSiteApplies(site, instance,
                                                llmp::ir::Primitive(llmp::ir::Op::kMatMul), "conv",
                                                fm::Encoding::kQ8_0));
          EXPECT_FALSE(co::NumericalSiteApplies(site, instance,
                                                llmp::ir::Primitive(llmp::ir::Op::kMatMul),
                                                binding.role, fm::Encoding::kQ6_K));
        } else {
          ++mixed_experts;
        }
        const auto ordinal = co::RoleIndex(*instance.def, binding.role);
        ASSERT_TRUE(ordinal);
        unsigned vector_rows = 0;
        for (const auto& grant : (*facts)->entries()) {
          if (grant.component != instance.index || grant.weight_role != *ordinal ||
              llmp::base::ToHex(grant.evidence) !=
                  "8b9e1298f0e1759cfae0c3f1c792fe79052a1af02c9b9d4e93e9aca137512041")
            continue;
          ++vector_rows;
          EXPECT_EQ(grant.change, pl::NumericalChange::kQ8VectorReduction);
          EXPECT_EQ(grant.anchor,
                    llmp::ir::Primitive(mixed ? llmp::ir::Op::kMatMulId : llmp::ir::Op::kMatMul));
          EXPECT_GE(grant.min_rows, 1U);
          EXPECT_LE(grant.max_rows, 4U);
          EXPECT_EQ(grant.min_rows, grant.max_rows);
          EXPECT_EQ(grant.max_k, tensor->format.shape.ne[0]);
          EXPECT_EQ(grant.max_n, tensor->format.shape.ne[1]);
          EXPECT_TRUE(grant.exact_dimensions);
        }
        // Dense Q8_0 PLE grants were withdrawn; routed IQ3_S remains qualified.
        EXPECT_EQ(vector_rows, mixed ? 4U : 0U);
      }
    }
  }
  EXPECT_EQ(ple_products, 2U);
  EXPECT_EQ(mixed_experts, 2U);
  // The mixed expert observation cannot authorize a dense IQ3_S product.
  ASSERT_TRUE(instances->output);
  const auto& output = *instances->output;
  ASSERT_FALSE(output.ref->weights.empty());
  const auto head = std::ranges::find(source.tensors, output.ref->weights.front().tensor,
                                      &sp::SourceTensor::name);
  ASSERT_NE(head, source.tensors.end());
  head->format.encoding = fm::Encoding::kIQ3_S;
  const auto dense = bind();
  ASSERT_TRUE(dense && *dense);
  EXPECT_EQ(
      std::ranges::count((*dense)->entries(), output.index, &pl::NumericalQualification::component),
      0U);
}

TEST(ComponentAdmissionImageTest, NumericalContractsRequireDeclaredSiteStageDeviceAndEncoding) {
  auto owner = std::make_shared<NumericalOwner>();
  const auto funder = NumericalFunder(owner);
  const auto& family = llmp::test_support::QwenImage();
  const auto temp_dir =
      std::filesystem::temp_directory_path() / std::format("llmp-test-img-contract-{}", ::getpid());
  llmp::test::CompositionPlan publication;
  publication.components = {{"transformer", std::string(64, 'c'), "QwenImage21Transformer2DModel"}};
  publication.meta = {{"model_index.json", R"({"_class_name":"QwenImage21Pipeline"})"}};
  auto opened = llmp::artifact::OpenComposition(
      llmp::test::Publish(temp_dir, llmp::test::Render(publication)));
  ASSERT_TRUE(opened) << (opened ? "" : opened.error().ToString());
  auto other_publication = publication;
  other_publication.components[0] = {"transformer", std::string(64, 'd'),
                                     "QwenImage21Transformer2DModel"};
  const auto other_temp_dir = temp_dir.string() + "-other";
  auto other_opened = llmp::artifact::OpenComposition(
      llmp::test::Publish(other_temp_dir, llmp::test::Render(other_publication)));
  ASSERT_TRUE(other_opened) << (other_opened ? "" : other_opened.error().ToString());
  ASSERT_EQ(opened->sources().size(), other_opened->sources().size());
  for (std::size_t i = 0; i < opened->sources().size(); ++i) {
    EXPECT_EQ(opened->sources()[i].name, other_opened->sources()[i].name);
    EXPECT_EQ(opened->sources()[i].bytes, other_opened->sources()[i].bytes);
    EXPECT_EQ(opened->sources()[i].sha256, other_opened->sources()[i].sha256);
  }
  EXPECT_NE(opened->id(), other_opened->id());
  sp::Stage stage{.name = "projection", .role = sp::StageRole::kDenoiser, .artifact = 0};
  stage.stream.width = 4096;
  stage.layers.push_back({.components = {{.kind = "projection.spatial",
                                          .version = 1,
                                          .params = {{"in_channels", std::int64_t{4096}},
                                                     {"out_channels", std::int64_t{4096}}},
                                          .weights = {{.role = "weight", .tensor = "w"}}}}});
  sp::ModelSpec generated{.pipeline = sp::PipelineKind::kImage, .stages = {stage}};
  const auto make_graph = [](std::uint16_t weight_stage, std::uint64_t rows = 25,
                             std::uint64_t width = 4096,
                             fm::Encoding encoding = fm::Encoding::kBF16) {
    llmp::ir::Builder b;
    b.SetComponent(1);
    const auto x = b.Input(llmp::ir::Dense(fm::Encoding::kF32, llmp::ir::ShapeOf({width, rows})));
    auto format = llmp::ir::Dense(encoding, llmp::ir::ShapeOf({width, width}));
    if (fm::Info(encoding).quantized) format.layout = fm::Layout::kGgmlBlocks;
    const auto w = b.Weight(format, {.stage = weight_stage, .component = 1, .role = 0});
    b.Output(b.MatMul(w, x));
    return std::move(b).Finish();
  };
  auto graph = make_graph(1);
  ASSERT_TRUE(graph);
  const auto bind = [&](const llmp::planner::DeviceFacts& device) {
    return rt::AdmittedImageNumerics(family.spec, *opened, *graph, generated, 1, device, funder);
  };
  auto unpinned = bind(NumericalDevice());
  ASSERT_TRUE(unpinned && *unpinned);
  auto other_identity = rt::AdmittedImageNumerics(family.spec, *other_opened, *graph, generated, 1,
                                                  NumericalDevice(), funder);
  ASSERT_TRUE(other_identity && *other_identity);
  EXPECT_NE((*other_identity)->digest(), (*unpinned)->digest());
  for (const auto& entry : (*unpinned)->entries()) {
    EXPECT_EQ(entry.stage, 1U);
    EXPECT_EQ(entry.component, 1U);
    EXPECT_EQ(entry.weight_role, 0U);
    EXPECT_TRUE(entry.exact_shape);
  }
  auto sm86 = NumericalDevice();
  sm86.device_class = "sm_86";
  sm86.arch = 86;
  auto sm86_ok = bind(sm86);
  ASSERT_TRUE(sm86_ok && *sm86_ok);
  auto sm75 = sm86;
  sm75.device_class = "sm_75";
  sm75.arch = 75;
  for (const auto& device : {sm75, llmp::planner::DeviceFacts{}}) {
    auto absent = bind(device);
    ASSERT_TRUE(absent);
    EXPECT_FALSE(*absent);
  }
  // Structural eligibility does not depend on the retained benchmark geometry.
  for (const auto [rows, width] : {std::pair{10U, 256U}, std::pair{77U, 4096U}}) {
    generated.stages[0].stream.width = width;
    generated.stages[0].layers[0].components[0].params = {{"in_channels", std::int64_t{width}},
                                                          {"out_channels", std::int64_t{width}}};
    graph = make_graph(1, rows, width);
    ASSERT_TRUE(graph);
    auto other_shape = bind(NumericalDevice());
    ASSERT_TRUE(other_shape && *other_shape);
    for (const auto& entry : (*other_shape)->entries()) {
      EXPECT_EQ(entry.min_rows, rows);
      EXPECT_EQ(entry.max_k, width);
      EXPECT_EQ(entry.max_n, width);
    }
  }
  const auto covered_charges = owner->charges;
  graph = make_graph(1, 25, 4096, fm::Encoding::kF32);
  ASSERT_TRUE(graph);
  auto wrong_encoding = bind(NumericalDevice());
  ASSERT_TRUE(wrong_encoding);
  EXPECT_FALSE(*wrong_encoding);
  for (const auto encoding : {fm::Encoding::kQ4_K, fm::Encoding::kQ6_K}) {
    graph = make_graph(1, 25, 4096, encoding);
    ASSERT_TRUE(graph);
    auto unqualified_quant = bind(NumericalDevice());
    ASSERT_TRUE(unqualified_quant);
    EXPECT_FALSE(*unqualified_quant);
  }
  graph = make_graph(0);
  ASSERT_TRUE(graph);
  auto wrong_stage = bind(NumericalDevice());
  ASSERT_TRUE(wrong_stage);
  EXPECT_FALSE(*wrong_stage);
  graph = make_graph(1);
  // An unrelated component with the same operation and ordinal has no grant.
  generated.stages[0].layers[0].components[0] = {.kind = "norm.rms",
                                                 .version = 1,
                                                 .params = {{"eps", 1e-6}},
                                                 .weights = {{.role = "weight", .tensor = "w"}}};
  auto unrelated = bind(NumericalDevice());
  ASSERT_TRUE(unrelated);
  EXPECT_FALSE(*unrelated);
  EXPECT_EQ(owner->charges, covered_charges);
  std::error_code ec;
  std::filesystem::remove_all(temp_dir, ec);
  std::filesystem::remove_all(other_temp_dir, ec);
}

// VEncFA / Track 2: the F16-operand attention grant failed its quality gates on
// the GB10 (docs/experiments/m35-vencfa), so no record ever grants F16
// attention operands; encoder towers only admit D-126 TF32 attention on GB10.
TEST(ComponentAdmissionTypedTest, NoF16OperandTowerRecordIsAccepted) {
  bool found_tf32 = false;
  for (const auto& record : rt::ComponentNumericalEvidenceTable()) {
    if (record.pipeline == rt::NumericalPipeline::kImage ||
        record.pipeline == rt::NumericalPipeline::kEncoder) {
      EXPECT_NE(record.change, pl::NumericalChange::kF16AttentionOperands);
    }
    if (record.pipeline == rt::NumericalPipeline::kEncoder) {
      EXPECT_EQ(record.change, pl::NumericalChange::kTf32Attention);
      found_tf32 = true;
    }
  }
  EXPECT_TRUE(found_tf32);
}

// Track 2: a typed encoder tower compiled alone joins its D-126 TF32 attention
// record on GB10 (never F16 operands), and takes no grant on unverified devices
// or without source identity.
TEST(ComponentAdmissionTypedTest, TowerAttentionGrantsTf32OnGb10Only) {
  namespace co = llmp::components;
  auto owner = std::make_shared<NumericalOwner>();
  const auto funder = NumericalFunder(owner);
  const auto tower = [](std::int64_t heads) {
    sp::Stage stage{.name = "vision", .role = sp::StageRole::kEncoder, .artifact = 0};
    stage.stream.width = 3 * 72 * 16;
    stage.layers.push_back(
        {.components = {
             {.kind = "attention.spatial", .version = 1, .params = {{"heads", heads}}}}});
    return sp::ModelSpec{.pipeline = sp::PipelineKind::kImage, .stages = {stage}};
  };
  constexpr std::uint64_t kPixels = 100, kHeads = 16;
  const auto make_graph = [](std::uint16_t component, std::uint64_t dim) {
    llmp::ir::Builder b;
    b.SetComponent(component);
    const auto f32 = [&](std::uint64_t a, std::uint64_t c) {
      return llmp::ir::Dense(fm::Encoding::kF32, llmp::ir::ShapeOf({a, c, kHeads}));
    };
    const auto q = b.Cont(b.Transpose(b.Input(f32(kPixels, dim))));
    const auto k = b.Cont(b.Transpose(b.Input(f32(kPixels, dim))));
    const auto v = b.Transpose(b.Input(f32(kPixels, dim)));
    b.Output(b.Attention(q, k, v, {}, {}, {.scale = 0.125F}));
    return std::move(b).Finish();
  };
  const auto source = llmp::base::Sha256{}.Update("llmp-vision-encoder").Update("tower").Finish();
  for (const std::uint64_t dim : {72U, 64U, 384U}) {
    SCOPED_TRACE(dim);
    const auto spec = tower(static_cast<std::int64_t>(kHeads));
    const auto instances = co::InstancesOf(spec, 0);
    ASSERT_TRUE(instances) << instances.error();
    ASSERT_EQ(instances->layers.size(), 1U);
    ASSERT_EQ(instances->layers[0].size(), 1U);
    const auto component = static_cast<std::uint16_t>(instances->layers[0][0].index);
    const auto graph = make_graph(component, dim);
    ASSERT_TRUE(graph) << graph.error().detail;
    const auto facts =
        rt::AdmittedTypedNumerics(source, *graph, spec, 0, NumericalDevice(), funder);
    ASSERT_TRUE(facts) << facts.error();
    ASSERT_TRUE(*facts);
    ASSERT_EQ((*facts)->entries().size(), 1U);
    EXPECT_EQ((*facts)->entries()[0].change, pl::NumericalChange::kTf32Attention);
    auto sm86 = NumericalDevice();
    sm86.device_class = "sm_86";
    sm86.device_model = "NVIDIA GeForce RTX 3080 Ti";
    sm86.arch = 86;
    sm86.multiprocessors = 80;
    const auto discrete = rt::AdmittedTypedNumerics(source, *graph, spec, 0, sm86, funder);
    ASSERT_TRUE(discrete && *discrete);
    ASSERT_EQ((*discrete)->entries().size(), 1U);
    EXPECT_EQ((*discrete)->entries()[0].change, pl::NumericalChange::kTf32Attention);
    EXPECT_EQ((*discrete)->entries()[0].arch, 86U);
    auto sm75 = sm86;
    sm75.device_class = "sm_75";
    sm75.arch = 75;
    const auto turing = rt::AdmittedTypedNumerics(source, *graph, spec, 0, sm75, funder);
    ASSERT_TRUE(turing);
    EXPECT_FALSE(*turing);
  }
  // No source identity, no grants.
  const auto spec = tower(static_cast<std::int64_t>(kHeads));
  const auto graph = make_graph(1, 72);
  ASSERT_TRUE(graph);
  EXPECT_FALSE(rt::AdmittedTypedNumerics({}, *graph, spec, 0, NumericalDevice(), funder));
}

// WH-FP16-SPEED: a speech pipeline's D64 bidirectional encoder attention
// (attention.spatial) joins its D-126 kF16AttentionIntermediates evidence on
// GB10, while other head sizes, other devices, and kEncoder towers get none.
TEST(ComponentAdmissionTypedTest, SpeechAttentionGrantsD64OnGb10Only) {
  namespace co = llmp::components;
  auto owner = std::make_shared<NumericalOwner>();
  const auto funder = NumericalFunder(owner);
  const auto make_spec = [](std::int64_t heads, std::int64_t dim) {
    sp::Stage stage{.name = "encoder", .role = sp::StageRole::kEncoder, .artifact = 0};
    stage.stream.width = static_cast<std::uint64_t>(3 * dim * heads);
    stage.layers.push_back(
        {.components = {
             {.kind = "attention.spatial", .version = 1, .params = {{"heads", heads}}}}});
    return sp::ModelSpec{.pipeline = sp::PipelineKind::kImage, .stages = {stage}};
  };
  constexpr std::uint64_t kFrames = 1500, kHeads = 20;
  const auto make_graph = [](std::uint16_t component, std::uint64_t dim) {
    llmp::ir::Builder b;
    b.SetComponent(component);
    const auto f32 = [&](std::uint64_t a, std::uint64_t c) {
      return llmp::ir::Dense(fm::Encoding::kF32, llmp::ir::ShapeOf({a, c, kHeads}));
    };
    const auto q = b.Cont(b.Transpose(b.Input(f32(kFrames, dim))));
    const auto k = b.Cont(b.Transpose(b.Input(f32(kFrames, dim))));
    const auto v = b.Transpose(b.Input(f32(kFrames, dim)));
    b.Output(b.Attention(q, k, v, {}, {}, {.scale = 0.125F}));
    return std::move(b).Finish();
  };
  const auto source = llmp::base::Sha256{}.Update("llmp-pipeline").Update("whisper").Finish();
  const auto spec64 = make_spec(static_cast<std::int64_t>(kHeads), 64);
  const auto instances = co::InstancesOf(spec64, 0);
  ASSERT_TRUE(instances) << instances.error();
  const auto component = static_cast<std::uint16_t>(instances->layers[0][0].index);
  const auto graph64 = make_graph(component, 64);
  ASSERT_TRUE(graph64) << graph64.error().detail;

  // Speech pipeline on GB10 at D=64: granted kF16AttentionIntermediates.
  const auto speech = rt::AdmittedTypedNumerics(source, *graph64, spec64, 0, NumericalDevice(),
                                                funder, rt::NumericalPipeline::kSpeech);
  ASSERT_TRUE(speech) << speech.error();
  ASSERT_TRUE(*speech);
  ASSERT_EQ((*speech)->entries().size(), 1U);
  EXPECT_EQ((*speech)->entries()[0].change, pl::NumericalChange::kF16AttentionIntermediates);

  // Vision/encoder tower pipeline on the exact same graph: gets kTf32Attention,
  // never kF16AttentionIntermediates.
  const auto enc = rt::AdmittedTypedNumerics(source, *graph64, spec64, 0, NumericalDevice(), funder,
                                             rt::NumericalPipeline::kEncoder);
  ASSERT_TRUE(enc) << enc.error();
  ASSERT_TRUE(*enc);
  ASSERT_EQ((*enc)->entries().size(), 1U);
  EXPECT_EQ((*enc)->entries()[0].change, pl::NumericalChange::kTf32Attention);

  // Other head dim (D=72) or other device (sm_86): no grant.
  const auto spec72 = make_spec(static_cast<std::int64_t>(kHeads), 72);
  const auto graph72 = make_graph(component, 72);
  ASSERT_TRUE(graph72);
  const auto speech72 = rt::AdmittedTypedNumerics(source, *graph72, spec72, 0, NumericalDevice(),
                                                  funder, rt::NumericalPipeline::kSpeech);
  ASSERT_TRUE(speech72);
  EXPECT_FALSE(*speech72);

  auto sm86 = NumericalDevice();
  sm86.device_class = "sm_86";
  sm86.device_model = "NVIDIA GeForce RTX 3080 Ti";
  sm86.arch = 86;
  sm86.multiprocessors = 80;
  const auto speech_sm86 = rt::AdmittedTypedNumerics(source, *graph64, spec64, 0, sm86, funder,
                                                     rt::NumericalPipeline::kSpeech);
  ASSERT_TRUE(speech_sm86 && *speech_sm86);
  EXPECT_EQ((*speech_sm86)->entries()[0].arch, 86U);
  auto sm75 = sm86;
  sm75.device_class = "sm_75";
  sm75.arch = 75;
  const auto speech_sm75 = rt::AdmittedTypedNumerics(source, *graph64, spec64, 0, sm75, funder,
                                                     rt::NumericalPipeline::kSpeech);
  ASSERT_TRUE(speech_sm75);
  EXPECT_FALSE(*speech_sm75);

  // D-126 kGeluTanhApprox on activation.elementwise: granted for kSpeech on GB10 only.
  sp::ModelSpec gelu_spec{.pipeline = sp::PipelineKind::kSpeech};
  sp::Stage gelu_stage{.name = "enc", .role = sp::StageRole::kEncoder, .artifact = 0};
  gelu_stage.stream.width = 64;
  gelu_stage.layers.push_back(
      {.components = {{.kind = "activation.elementwise",
                       .version = 1,
                       .params = {{"activation", std::string("gelu_erf")}}}}});
  gelu_spec.stages.push_back(std::move(gelu_stage));
  const auto gelu_instances = co::InstancesOf(gelu_spec, 0);
  ASSERT_TRUE(gelu_instances) << gelu_instances.error();
  llmp::ir::Builder gb;
  gb.SetComponent(static_cast<std::uint16_t>(gelu_instances->layers[0][0].index));
  const auto gx = gb.Input(llmp::ir::Dense(fm::Encoding::kF32, llmp::ir::ShapeOf({16, 1, 64, 1})));
  gb.Output(gb.Unary(gx, llmp::ir::UnaryFn::kGeluErf));
  auto gelu_graph = std::move(gb).Finish();
  ASSERT_TRUE(gelu_graph);

  const auto speech_gelu = rt::AdmittedTypedNumerics(
      source, *gelu_graph, gelu_spec, 0, NumericalDevice(), funder, rt::NumericalPipeline::kSpeech);
  ASSERT_TRUE(speech_gelu) << speech_gelu.error();
  ASSERT_TRUE(*speech_gelu);
  ASSERT_EQ((*speech_gelu)->entries().size(), 1U);
  EXPECT_EQ((*speech_gelu)->entries()[0].change, pl::NumericalChange::kGeluTanhApprox);

  const auto enc_gelu =
      rt::AdmittedTypedNumerics(source, *gelu_graph, gelu_spec, 0, NumericalDevice(), funder,
                                rt::NumericalPipeline::kEncoder);
  ASSERT_TRUE(enc_gelu) << enc_gelu.error();
  EXPECT_FALSE(*enc_gelu);

  const auto sm86_gelu = rt::AdmittedTypedNumerics(source, *gelu_graph, gelu_spec, 0, sm86, funder,
                                                   rt::NumericalPipeline::kSpeech);
  ASSERT_TRUE(sm86_gelu && *sm86_gelu);
  EXPECT_EQ((*sm86_gelu)->entries()[0].arch, 86U);
  const auto sm75_gelu = rt::AdmittedTypedNumerics(source, *gelu_graph, gelu_spec, 0, sm75, funder,
                                                   rt::NumericalPipeline::kSpeech);
  ASSERT_TRUE(sm75_gelu) << sm75_gelu.error();
  EXPECT_FALSE(*sm75_gelu);
}

TEST(ComponentAdmissionImageTest, SpatialProjectionAcceptsValidBlockLinearSource) {
  sp::Stage stage{.name = "flow", .role = sp::StageRole::kDenoiser, .artifact = 0};
  stage.stream.width = 256;
  stage.layers.push_back(
      {.components = {
           {.kind = "projection.spatial",
            .version = 1,
            .params = {{"in_channels", std::int64_t{256}}, {"out_channels", std::int64_t{256}}},
            .weights = {{.role = "weight", .tensor = "flow.weight"}}}}});
  sp::ModelSpec model{.pipeline = sp::PipelineKind::kImage, .stages = {std::move(stage)}};
  fm::TensorFormat q4;
  q4.encoding = fm::Encoding::kQ4_K;
  q4.layout = fm::Layout::kGgmlBlocks;
  q4.shape = *fm::ShapeOf(std::array<std::uint64_t, 2>{256, 256});
  const std::array<sp::SourceTensor, 1> source{
      sp::SourceTensor{.name = "flow.weight", .format = q4, .part = fm::PartRole::kData}};
  const auto checked = llmp::components::ValidateSpec(model, source);
  EXPECT_TRUE(checked.has_value()) << (checked ? "" : checked.error());
}

TEST(ComponentAdmissionImageTest, AttentionTuningNeedsDeviceEvidenceAndActualAlgorithmHeadWidth) {
  auto gb10 = NumericalDevice();
  EXPECT_TRUE(rt::HasImageAttentionEvidence(gb10, 128));
  EXPECT_FALSE(rt::HasImageAttentionEvidence(gb10, 64));
  EXPECT_FALSE(rt::HasImageAttentionEvidence(gb10, 256));
  auto sm86 = gb10;
  sm86.device_class = "sm_86";
  sm86.arch = 86;
  EXPECT_TRUE(rt::HasImageAttentionEvidence(sm86, 128));
  auto sm75 = gb10;
  sm75.device_class = "sm_75";
  sm75.arch = 75;
  EXPECT_FALSE(rt::HasImageAttentionEvidence(sm75, 128));
  EXPECT_FALSE(rt::HasImageAttentionEvidence({}, 128));
}

TEST_F(ComponentAdmissionTest, ActualSpecChangesInvalidateCalibrationForTheSameArtifact) {
  rt::CalibrationKey key{.artifact = std::string(64, 'a'),
                         .drafter = {},
                         .device = "test device",
                         .build = "test build",
                         .settings = {}};
  const std::array<std::string_view, 1> artifacts{key.artifact};
  auto digest = sp::BoundDigest(model, artifacts);
  ASSERT_TRUE(digest) << (digest ? "" : digest.error());
  rt::ModelSettings settings;
  settings.bound_spec = *digest;
  key.settings = rt::MeasuredWith(settings);
  const auto record = rt::FormatCalibration(rt::Calibration{}, key);
  EXPECT_TRUE(rt::ParseCalibration(record, key).calibration);
  // Same artifact/build/settings, different real spec semantics and unchanged
  // layout sizes: calibration must still become stale.
  ASSERT_TRUE(model.stages.front().heads.softcap);
  model.stages.front().heads.softcap = *model.stages.front().heads.softcap + 1.0;
  digest = sp::BoundDigest(model, artifacts);
  ASSERT_TRUE(digest) << (digest ? "" : digest.error());
  settings.bound_spec = *digest;
  key.settings = rt::MeasuredWith(settings);
  EXPECT_FALSE(rt::ParseCalibration(record, key).calibration);
}

TEST_F(ComponentAdmissionTest, ApprovesCompleteNativeFormatsAndPreservesTheStoredSpec) {
  const auto before = model.Digest();
  const auto admitted = rt::CheckComponentAdmission(model, source, origins);
  ASSERT_TRUE(admitted) << (admitted ? "" : admitted.error());
  EXPECT_EQ(model.Digest(), before);
  EXPECT_EQ(model.stages.front().context, 8192U);
  EXPECT_EQ(model.stages.front().folds, std::vector<std::string>{"norm.plus_one"});
  EXPECT_EQ(model.stages.front().embedding->weights.front().tensor,
            model.stages.front().heads.output->weights.front().tensor);
}

TEST_F(ComponentAdmissionTest, FoldReceiptsCoverEveryBoundRoleAndKeepTheirOrigin) {
  ASSERT_EQ(source.preprocessing.size(), 1U);
  ASSERT_GT(source.preprocessing[0].tensors.size(), 1U);
  const auto original = source;
  source.preprocessing[0].tensors.pop_back();
  EXPECT_FALSE(rt::CheckComponentAdmission(model, source, origins));
  source = original;
  source.preprocessing[0].tensors.push_back("token_embd.weight");
  std::ranges::sort(source.preprocessing[0].tensors);
  EXPECT_FALSE(rt::CheckComponentAdmission(model, source, origins));
  source = original;
  source.preprocessing[0].source = false;
  // A converter claim cannot stand in for the importer's separate fold inventory.
  EXPECT_FALSE(rt::CheckComponentAdmission(model, source, origins));
  source.folds = {"norm.plus_one"};
  EXPECT_TRUE(rt::CheckComponentAdmission(model, source, origins));
  source.preprocessing.push_back(original.preprocessing[0]);
  EXPECT_FALSE(rt::CheckComponentAdmission(model, source, origins));
}

TEST_F(ComponentAdmissionTest, SelectiveNormFoldRespectsPerComponentFlagsAndRejectsTampering) {
  namespace co = llmp::components;
  // Opt final_norm out of norm.plus_one explicitly (as Muse Glimmer does).
  ASSERT_TRUE(model.stages[0].heads.final_norm.has_value());
  model.stages[0].heads.final_norm->params.push_back(
      sp::Param{.name = "norm_zero_centered", .value = false});
  std::ranges::sort(model.stages[0].heads.final_norm->params, {}, &sp::Param::name);

  auto selective = co::FoldTensors(model, 0, "norm.plus_one");
  ASSERT_TRUE(selective) << selective.error();
  EXPECT_FALSE(selective->empty());
  EXPECT_FALSE(std::ranges::contains(*selective, "output_norm.weight"));
  EXPECT_TRUE(std::ranges::contains(*selective, "blk.0.attn_norm.weight"));

  // Receipt covering only the non-opted-out block norms passes admission.
  source.folds = {"norm.plus_one"};
  source.preprocessing = {
      sp::FoldReceipt{.name = "norm.plus_one", .tensors = *selective, .source = false}};
  EXPECT_TRUE(co::ValidateFoldReceipts(model, 0, source));
  EXPECT_TRUE(rt::CheckComponentAdmission(model, source, origins));

  // Tampering: adding the opted-out final norm to the receipt is refused.
  {
    auto tampered = source;
    tampered.preprocessing[0].tensors.push_back("output_norm.weight");
    std::ranges::sort(tampered.preprocessing[0].tensors);
    EXPECT_FALSE(co::ValidateFoldReceipts(model, 0, tampered));
    EXPECT_FALSE(rt::CheckComponentAdmission(model, tampered, origins));
  }

  // Tampering: dropping a folded block norm from the receipt is refused.
  {
    auto tampered = source;
    tampered.preprocessing[0].tensors.pop_back();
    EXPECT_FALSE(co::ValidateFoldReceipts(model, 0, tampered));
    EXPECT_FALSE(rt::CheckComponentAdmission(model, tampered, origins));
  }

  // Tampering: setting norm_zero_centered = true on a component in a stage that
  // already carries norm.plus_one contradicts the fold and is refused.
  {
    auto bad_model = model;
    auto& attn = bad_model.stages[0].layers[0].components[0];
    attn.params.push_back(sp::Param{.name = "norm_zero_centered", .value = true});
    std::ranges::sort(attn.params, {}, &sp::Param::name);
    EXPECT_FALSE(co::FoldTensors(bad_model, 0, "norm.plus_one"));
    EXPECT_FALSE(co::ValidateFoldReceipts(bad_model, 0, source));
  }

  // Tampering: all norm components opted out while the stage still claims norm.plus_one.
  {
    auto all_off = model;
    for (auto& layer : all_off.stages[0].layers) {
      for (auto& c : layer.components) {
        c.params.push_back(sp::Param{.name = "norm_zero_centered", .value = false});
        std::ranges::sort(c.params, {}, &sp::Param::name);
      }
    }
    auto empty_closure = co::FoldTensors(all_off, 0, "norm.plus_one");
    ASSERT_TRUE(empty_closure) << empty_closure.error();
    EXPECT_TRUE(empty_closure->empty());
    EXPECT_FALSE(co::ValidateFoldReceipts(all_off, 0, source));
  }

  // Tampering: tied alias where an opted-out role shares canonical storage with a folded role.
  {
    auto aliased = source;
    auto it = std::ranges::find(aliased.tensors, "output_norm.weight", &sp::SourceTensor::name);
    ASSERT_NE(it, aliased.tensors.end());
    it->storage = "blk.0.attn_norm.weight";
    EXPECT_FALSE(co::ValidateFoldReceipts(model, 0, aliased));
  }

  // Unfolded stage: FoldTensors includes only roles whose derived flag is explicitly true.
  {
    auto unfolded = model;
    unfolded.stages[0].folds.clear();
    unfolded.stages[0].layers[0].components[0].params.push_back(
        sp::Param{.name = "norm_zero_centered", .value = true});
    std::ranges::sort(unfolded.stages[0].layers[0].components[0].params, {}, &sp::Param::name);
    auto pre_fold = co::FoldTensors(unfolded, 0, "norm.plus_one");
    ASSERT_TRUE(pre_fold) << pre_fold.error();
    EXPECT_TRUE(std::ranges::contains(*pre_fold, "blk.0.attn_norm.weight"));
    EXPECT_FALSE(std::ranges::contains(*pre_fold, "blk.0.ffn_norm.weight"));
    EXPECT_FALSE(std::ranges::contains(*pre_fold, "output_norm.weight"));
  }
}

TEST_F(ComponentAdmissionTest, NativeDialectRequiresItsImporterFoldReceipt) {
  source.container = "safetensors";
  source.preprocessing.clear();
  // Native source vectors have no converter-asserted fold. A folded stored
  // stage needs the importer's receipt, independent of the canonical registry pointer.
  EXPECT_FALSE(rt::CheckComponentAdmission(model, source, origins));
  source.folds = {"norm.plus_one"};
  FixturePreprocessing(model, source);
  EXPECT_TRUE(rt::CheckComponentAdmission(model, source, origins));
  source.folds = {"norm.times_two"};
  EXPECT_FALSE(rt::CheckComponentAdmission(model, source, origins));
  source.folds = {"norm.plus_one"};
  source.container = "mlx";
  EXPECT_TRUE(rt::CheckComponentAdmission(model, source, origins));
  source.preprocessing.clear();
  EXPECT_FALSE(rt::CheckComponentAdmission(model, source, origins));
}

TEST_F(ComponentAdmissionTest,
       StoredSpecAdmitsUnregisteredArchitectureWhileMalformedOriginsStillFail) {
  origins[0].sha256[0] ^= 1;
  EXPECT_TRUE(rt::CheckComponentAdmission(model, source, origins));
  origins = Origins();
  origins[0].bytes = llmp::base::Bytes(origins[0].bytes.value() - 1);
  EXPECT_TRUE(rt::CheckComponentAdmission(model, source, origins));
  origins[0].bytes = llmp::base::Bytes(0);
  EXPECT_FALSE(rt::CheckComponentAdmission(model, source, origins));
  origins = Origins();
  source.architecture = "unknown_architecture";
  EXPECT_TRUE(rt::CheckComponentAdmission(model, source, origins));
  EXPECT_EQ(rt::FindApproval(source.architecture, origins), nullptr);
  auto policy = rt::ComponentAdmissionPolicy(model, source, origins, {.context = 128, .slots = 2});
  ASSERT_TRUE(policy) << policy.error();
  EXPECT_TRUE(policy->text.empty());
}

TEST_F(ComponentAdmissionTest, StoredContextAndArithmeticDoNotRequireHistoricalApproval) {
  const auto original = model;
  ++model.stages.front().context;
  EXPECT_TRUE(rt::CheckComponentAdmission(model, source, origins));
  model = original;
  model.stages.front().heads.softcap = 29.0;
  EXPECT_TRUE(rt::CheckComponentAdmission(model, source, origins));
  model.stages.front().sampling.temperature = 0.75;
  EXPECT_TRUE(rt::CheckComponentAdmission(model, source, origins));
  model = original;
  model.stages.front().folds.clear();
  EXPECT_FALSE(rt::CheckComponentAdmission(model, source, origins));
  model = original;
  model.stages.front().heads.output->weights.front().tensor = "output.weight";
  EXPECT_FALSE(rt::CheckComponentAdmission(model, source, origins));
  model = original;
  source.folds = {"norm.plus_one"};
  FixturePreprocessing(model, source);
  EXPECT_TRUE(rt::CheckComponentAdmission(model, source, origins));
}

TEST_F(ComponentAdmissionTest, RejectsNativeFormatGeometryAndRoleChanges) {
  const auto original = source;
  auto& format = source.tensors.front().format;
  format.encoding = static_cast<fm::Encoding>(UINT16_MAX);
  EXPECT_FALSE(rt::CheckComponentAdmission(model, source, origins));
  source = original;
  source.tensors.front().format.shape.ne[0] += 32;
  EXPECT_FALSE(rt::CheckComponentAdmission(model, source, origins));
  source = original;
  source.tensors.front().part = fm::PartRole::kCodes;
  EXPECT_FALSE(rt::CheckComponentAdmission(model, source, origins));
  source = original;
  source.tensors.front().name = "unbound.weight";
  EXPECT_FALSE(rt::CheckComponentAdmission(model, source, origins));
}

TEST_F(ComponentAdmissionTest, PolicyRechecksTheApprovedSpecBeforeSelectingItsRecipe) {
  auto mapping = sp::mappings::Gemma2Mapping();
  auto rule = rt::ComponentAdmissionPolicy(model, source, origins, {.context = 8192, .slots = 2});
  ASSERT_TRUE(rule) << (rule ? "" : rule.error());
  EXPECT_EQ(rule->text, mapping.policies.front().text);
  // The stored stage context is a bound; the approved envelope (two owners)
  // a default an override passes (D-119).
  EXPECT_FALSE(rt::ComponentAdmissionPolicy(model, source, origins, {.context = 8193, .slots = 2}));
  EXPECT_TRUE(rt::ComponentAdmissionPolicy(model, source, origins, {.context = 8192, .slots = 3}));
  model.stages.front().context = 8193;
  EXPECT_TRUE(rt::ComponentAdmissionPolicy(model, source, origins, {.context = 8192, .slots = 2}));
}

// An approved row's envelope is its settings' default, not a refusal: an
// envelope past it is admitted, its mapping's rule where one holds, else
// the engine's default; within it, an approval whose policy is its
// mapping's still refuses an envelope no rule covers.
TEST_F(ComponentAdmissionTest, AnApprovedEnvelopeIsADefaultNotABound) {
  const rt::Approval* approval = rt::FindApproval(source.architecture, origins);
  ASSERT_NE(approval, nullptr);
  EXPECT_EQ(approval->max_slots, 4U);
  EXPECT_TRUE(rt::WithinApprovedEnvelope(*approval, {.context = 8192, .slots = 4}));
  EXPECT_FALSE(rt::WithinApprovedEnvelope(*approval, {.context = 8192, .slots = 5}));
  const auto past = rt::AdmittedPolicy(model, source, approval, {.context = 4096, .slots = 16});
  ASSERT_TRUE(past) << (past ? "" : past.error());
  EXPECT_FALSE(rt::AdmittedPolicy(model, source, approval, {.context = 8193, .slots = 1}));
  EXPECT_FALSE(rt::AdmittedPolicy(model, source, approval, {.context = 8192, .slots = 0}));
}

TEST(ComponentAdmissionQwenTest, FullNormalizedTargetKeepsItsUntiedHeadAndSourceHash) {
  auto checkpoint = llmp::test_support::Qwen38GgufCheckpoint();
  auto bound = llmp::import::NormalizationBound(checkpoint);
  ASSERT_TRUE(bound);
  auto normalized =
      llmp::import::Normalize(std::move(checkpoint), {bound->metadata_bytes, bound->work_units});
  ASSERT_TRUE(normalized) << (normalized ? "" : normalized.error().ToString());
  std::array<llmp::artifact::Source, 3> origins{
      Origins("Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00003.gguf", 10946624,
              "268f81fdedf3149a538f252308927a4d5d1f6e062c178568a51e3b519744f8a8")[0],
      Origins("Qwen3.8-Flash-Next-UD-IQ3_XXS-00002-of-00003.gguf", 49567921344ULL,
              "cfe600b236b88c7fad1613a5ca5e83b9f2beb63cbd44c32b2be50a44747c695f")[0],
      Origins("Qwen3.8-Flash-Next-UD-IQ3_XXS-00003-of-00003.gguf", 32382955968ULL,
              "f1912ba34c79427d2295a58dcb2b732b5931af5bef7a373c60557a57d9ee7250")[0]};
  auto model = normalized->spec();
  auto source = normalized->canonical();
  FixturePreprocessing(model, source);
  const auto admitted = rt::CheckComponentAdmission(model, source, origins);
  ASSERT_TRUE(admitted) << (admitted ? "" : admitted.error());
  EXPECT_TRUE(rt::OnComponentEngine("qwen4exp"));
  EXPECT_NE(model.stages[0].embedding->weights[0].tensor,
            model.stages[0].heads.output->weights[0].tensor);
  auto policy = rt::ComponentAdmissionPolicy(model, source, origins, {.context = 8192, .slots = 4});
  ASSERT_TRUE(policy) << (policy ? "" : policy.error());
  EXPECT_TRUE(
      rt::ComponentAdmissionPolicy(model, source, origins, {.context = 262144, .slots = 8}));
  EXPECT_FALSE(
      rt::ComponentAdmissionPolicy(model, source, origins, {.context = 262145, .slots = 1}));
  for (int mutation = 0; mutation != 7; ++mutation) {
    auto changed_model = model;
    auto changed_source = source;
    auto changed_origins = origins;
    switch (mutation) {
      case 0:
        changed_origins[2].bytes = llmp::base::Bytes(0);
        break;
      case 1:
        changed_origins[2] = changed_origins[1];
        break;
      case 2:
        changed_model.stages[0].context = 0;
        break;
      case 3:
        changed_model.stages[0].folds.clear();
        break;
      case 4:
        changed_model.stages[0].heads.output->weights[0].tensor = "missing.output.weight";
        break;
      case 5:
        changed_source.tensors[0].format.encoding = static_cast<fm::Encoding>(UINT16_MAX);
        break;
      case 6:
        ASSERT_FALSE(changed_model.stages[0].side.empty());
        for (auto& param : changed_model.stages[0].side[0].source.params)
          if (param.name == "multipliers") std::get<std::vector<std::int64_t>>(param.value)[0] += 2;
        break;
    }
    const auto changed =
        rt::CheckComponentAdmission(changed_model, changed_source, changed_origins);
    if (mutation == 6) {
      // A valid stored arithmetic change is not rejected by a historical
      // checkpoint digest; numerical qualification remains a separate step.
      EXPECT_TRUE(changed);
    } else {
      EXPECT_FALSE(changed) << mutation;
    }
  }
}

class NativeGemmaAdmissionTest : public testing::TestWithParam<std::uint32_t> {
 protected:
  sp::Source source;
  sp::ModelSpec model;
  std::array<llmp::artifact::Source, 1> origins;
  void SetUp() override {
    std::vector<sp::SourceValue> values;
    if (GetParam() == 3) {
      source = llmp::test_support::Gemma3Source();
      const auto approved = fam::Gemma3Values(fam::Gemma3_4BQat());
      ASSERT_TRUE(approved);
      values = *approved;
      origins = Origins("gemma-3-4b-it-qat-Q4_0.gguf", 2526080992ULL,
                        "ee91c3e7a4ab95d8c95672f9fcb58bf236b257e9f217966bcf53a5a6df4ab49a");
    } else {
      source = llmp::test_support::Gemma4Source(GetParam());
      // Independent captured GGUF metadata, not the compiled profile values
      // that admission uses as its comparison oracle.
      values = llmp::test_support::Gemma4FixtureValues(GetParam());
      const auto doc = llmp::test_support::gemma4::Fixture(GetParam());
      const auto origin = llmp::test_support::gemma4::Get(doc.root(), "source");
      const auto get = [&](std::string_view key) {
        return llmp::test_support::gemma4::Get(origin, key);
      };
      origins =
          Origins(get("file").string(), static_cast<std::uint64_t>(*get("full_bytes").int64()),
                  get("full_sha256").string());
    }
    auto made = sp::Synthesize(*sp::FindMapping(source.architecture), source, values);
    ASSERT_TRUE(made) << (made ? "" : made.error());
    model = std::move(*made);
    FixturePreprocessing(model, source);
  }
};
TEST_P(NativeGemmaAdmissionTest, CapturedDirectoryAndSpecAreAcceptedWithoutMutation) {
  const auto before = model.Digest();
  const auto admitted = rt::CheckComponentAdmission(model, source, origins);
  ASSERT_TRUE(admitted) << (admitted ? "" : admitted.error());
  EXPECT_EQ(before, model.Digest());
  std::ranges::reverse(source.tensors);
  EXPECT_TRUE(rt::CheckComponentAdmission(model, source, origins));
  EXPECT_EQ(model.stages.front().folds.empty(), GetParam() != 3);
}
TEST_P(NativeGemmaAdmissionTest, RefusesChangedFormatPlacementExpertIdentityAndArithmetic) {
  const auto saved_source = source;
  auto matrix =
      std::ranges::find_if(source.tensors, [](const auto& t) { return t.format.shape.rank == 2; });
  ASSERT_NE(matrix, source.tensors.end());
  matrix->format.encoding = static_cast<fm::Encoding>(UINT16_MAX);
  EXPECT_FALSE(rt::CheckComponentAdmission(model, source, origins));
  source = saved_source;
  source.tensors.front().format.params.tensor_scale = true;
  EXPECT_FALSE(rt::CheckComponentAdmission(model, source, origins));
  source = saved_source;
  source.tensors.front().experts = !source.tensors.front().experts;
  EXPECT_FALSE(rt::CheckComponentAdmission(model, source, origins));
  source = saved_source;
  const auto saved_model = model;
  model.stages.front().heads.output->weights.front().tensor = "output.weight";
  EXPECT_FALSE(rt::CheckComponentAdmission(model, source, origins));
  model = saved_model;
  model.stages.front().context = 0;
  EXPECT_FALSE(rt::CheckComponentAdmission(model, source, origins));
  model = saved_model;
  model.stages.front().role = sp::StageRole::kDrafter;
  EXPECT_FALSE(rt::CheckComponentAdmission(model, source, origins));
  model = saved_model;
  origins.front().sha256.front() ^= 1;
  EXPECT_TRUE(rt::CheckComponentAdmission(model, source, origins));
  origins.front().bytes = llmp::base::Bytes(0);
  EXPECT_FALSE(rt::CheckComponentAdmission(model, source, origins));
}
TEST_P(NativeGemmaAdmissionTest, ChoosesExactProfileAndEnvelopeRecipeWithoutCheckpointKeys) {
  const bool gemma3 = GetParam() == 3;
  const std::uint32_t context = gemma3 ? 131072 : 8192, slots = gemma3 ? 1 : 4;
  const auto rule =
      rt::ComponentAdmissionPolicy(model, source, origins, {.context = context, .slots = slots});
  ASSERT_TRUE(rule) << (rule ? "" : rule.error());
  EXPECT_EQ(rule->prefill_chunk, 0U);
  // Gemma 4's envelope rules join prompt chunks, with no joined-step cap
  // (slice J2).
  EXPECT_FALSE(rule->prompts_alone);
  EXPECT_EQ(rule->joined_prompt_rows, 0U);
  const std::string_view expected_text = gemma3             ? "max_decode_rows 16\n"
                                         : GetParam() == 26 ? "max_decode_rows 16\n"
                                                              "compact_expert_min_rows 64\n"
                                                              "enable owner_solo_prompts\n"
                                                              "disable owner_padded_reads\n"
                                                            : "max_decode_rows 16\n"
                                                              "enable owner_solo_prompts\n"
                                                              "disable owner_padded_reads\n";
  EXPECT_EQ(rule->text, expected_text);
  if (gemma3) {
    EXPECT_TRUE(
        rt::ComponentAdmissionPolicy(model, source, origins, {.context = 4096, .slots = 2}));
    // Past the approval's wide context with two owners: an override past
    // its envelope (the recipe's own owner bound is the settings').
    EXPECT_TRUE(
        rt::ComponentAdmissionPolicy(model, source, origins, {.context = 4097, .slots = 2}));
  }
  if (!gemma3) {
    EXPECT_EQ(rule->text, expected_text);
    const auto small =
        rt::ComponentAdmissionPolicy(model, source, origins, {.context = 4096, .slots = 2});
    ASSERT_TRUE(small);
    EXPECT_EQ(small->text, rule->text);
  }
  if (gemma3) {
    EXPECT_EQ(rt::ComponentAdmissionPolicy(model, source, origins,
                                           {.context = context + 1, .slots = slots})
                  .has_value(),
              model.stages.front().context > context);
    EXPECT_TRUE(rt::ComponentAdmissionPolicy(model, source, origins,
                                             {.context = context, .slots = slots + 1}));
  } else {
    // Past the bounded recipes' domains, owners still join (slice J3,
    // docs/experiments/m35-j3-gemma4-wide) at M3's bounded admission: twelve
    // owners; context to the trained 262,144. Beyond it, none.
    for (const auto& envelope : {sp::Envelope{.context = context + 1, .slots = slots},
                                 sp::Envelope{.context = context, .slots = slots + 1},
                                 sp::Envelope{.context = 262144, .slots = 12}}) {
      const auto wide = rt::ComponentAdmissionPolicy(model, source, origins, envelope);
      ASSERT_TRUE(wide) << (wide ? "" : wide.error());
      EXPECT_FALSE(wide->owners_alone);
      EXPECT_EQ(wide->text, rule->text);
    }
    EXPECT_FALSE(
        rt::ComponentAdmissionPolicy(model, source, origins, {.context = 262145, .slots = 1}));
    // Past the approved twelve owners: admitted, owners joined.
    const auto more =
        rt::ComponentAdmissionPolicy(model, source, origins, {.context = 4096, .slots = 13});
    ASSERT_TRUE(more) << (more ? "" : more.error());
    EXPECT_FALSE(more->owners_alone);
  }
  EXPECT_FALSE(
      rt::ComponentAdmissionPolicy(model, source, origins, {.context = 0, .slots = slots}));
  // A shorter, component-valid stage is a new valid geometry. Refusal is
  // structural, rather than a comparison with a historical layer count.
  model.stages.front().layers.pop_back();
  if (!source.preprocessing.empty())
    EXPECT_FALSE(rt::CheckComponentAdmission(model, source, origins));
  FixturePreprocessing(model, source);
  EXPECT_TRUE(rt::CheckComponentAdmission(model, source, origins));
  EXPECT_TRUE(rt::ComponentAdmissionPolicy(model, source, origins, {.context = 4096, .slots = 2}));
  ASSERT_FALSE(model.stages.front().layers.front().components.front().weights.empty());
  model.stages.front().layers.front().components.front().weights.front().tensor = "missing";
  EXPECT_FALSE(llmp::components::ValidateSpec(model, source.tensors));
  EXPECT_FALSE(rt::ComponentAdmissionPolicy(model, source, origins, {.context = 4096, .slots = 2}));
}
INSTANTIATE_TEST_SUITE_P(ApprovedTargets, NativeGemmaAdmissionTest, testing::Values(3U, 26U, 31U));

TEST(ComponentAdmissionDsv4Test, FullStoredTargetPreservesProfilePolicyAndClosedSourceAuthority) {
  auto checkpoint = llmp::test_support::Dsv4GgufCheckpoint();
  auto bound = llmp::import::NormalizationBound(checkpoint);
  ASSERT_TRUE(bound) << (bound ? "" : bound.error().ToString());
  auto normalized =
      llmp::import::Normalize(std::move(checkpoint), {bound->metadata_bytes, bound->work_units});
  ASSERT_TRUE(normalized) << (normalized ? "" : normalized.error().ToString());
  std::array<llmp::artifact::Source, 3> origins{
      Origins("DeepSeek-V4-Flash-0731-UD-Q2_K_XL-00001-of-00003.gguf", 5257664,
              "de65c5bb660817b95cc281bf54935f9d1bcc3b22535f2eae63b35a14c7c5724b")[0],
      Origins("DeepSeek-V4-Flash-0731-UD-Q2_K_XL-00002-of-00003.gguf", 49437013568ULL,
              "c8728a298862cd8736782e2e4056e5e3e03c415ba552a38173264494e41ef327")[0],
      Origins("DeepSeek-V4-Flash-0731-UD-Q2_K_XL-00003-of-00003.gguf", 47390237120ULL,
              "a4bae0788c025c1b2388754592c98fefa1372981748ac9875039bf6a30e6eeb4")[0]};
  const auto& model = normalized->spec();
  const auto& source = normalized->canonical();
  const auto admitted = rt::CheckComponentAdmission(model, source, origins);
  ASSERT_TRUE(admitted) << (admitted ? "" : admitted.error());
  // Served on the component engine since c96deafd (K1).
  EXPECT_TRUE(rt::OnComponentEngine("deepseek4"));
  auto policy =
      rt::ComponentAdmissionPolicy(model, source, origins, {.context = 1048576, .slots = 8});
  ASSERT_TRUE(policy) << (policy ? "" : policy.error());
  EXPECT_TRUE(policy->text.empty());
  EXPECT_FALSE(
      rt::ComponentAdmissionPolicy(model, source, origins, {.context = 1048577, .slots = 1}));
  for (unsigned mutation = 0; mutation != 6; ++mutation) {
    auto changed_model = model;
    auto changed_source = source;
    auto changed_origins = origins;
    if (mutation == 0) changed_origins[2].bytes = llmp::base::Bytes(0);
    if (mutation == 1) changed_origins[2] = changed_origins[1];
    if (mutation == 2)
      changed_source.tensors[0].format.encoding = static_cast<fm::Encoding>(UINT16_MAX);
    if (mutation == 3) changed_model.stages[0].side.pop_back();
    if (mutation == 4)
      changed_model.stages[0].heads.output->weights[0].tensor = "missing.output.weight";
    if (mutation == 5) changed_model.stages[0].folds.push_back("norm.plus_one");
    EXPECT_FALSE(rt::CheckComponentAdmission(changed_model, changed_source, changed_origins))
        << mutation;
  }
}

TEST(ComponentAdmissionQwen2Test, FullStoredTargetPreservesProfilePolicyAndClosedSourceAuthority) {
  auto checkpoint = llmp::test_support::Qwen2GgufCheckpoint();
  auto bound = llmp::import::NormalizationBound(checkpoint);
  ASSERT_TRUE(bound) << (bound ? "" : bound.error().ToString());
  auto normalized =
      llmp::import::Normalize(std::move(checkpoint), {bound->metadata_bytes, bound->work_units});
  ASSERT_TRUE(normalized) << (normalized ? "" : normalized.error().ToString());
  const auto origins = Origins("qwen2.5-0.5b-instruct-fp16.gguf", 1266425696ULL,
                               "8e0ae26000627ed62de0e78e41860af70094558b9d2913385c842a6aa06cf3fc");
  const auto& model = normalized->spec();
  const auto& source = normalized->canonical();
  const auto admitted = rt::CheckComponentAdmission(model, source, origins);
  ASSERT_TRUE(admitted) << (admitted ? "" : admitted.error());
  EXPECT_TRUE(rt::OnComponentEngine("qwen2"));
  auto policy = rt::ComponentAdmissionPolicy(model, source, origins, {.context = 8192, .slots = 4});
  ASSERT_TRUE(policy) << (policy ? "" : policy.error());
  EXPECT_TRUE(policy->text.contains("max_decode_rows 16\n"));
  EXPECT_FALSE(policy->owners_alone);
  EXPECT_TRUE(policy->capture_ahead);
  const auto* approval = rt::FindApproval(source.architecture, origins);
  ASSERT_NE(approval, nullptr);
  EXPECT_TRUE(rt::WithinApprovedEnvelope(*approval, {.context = 8192, .slots = 4}));
  EXPECT_FALSE(rt::WithinApprovedEnvelope(*approval, {.context = 8192, .slots = 5}));
  // The stored stage context bounds it; owner defaults remain overridable.
  EXPECT_EQ(rt::ComponentAdmissionPolicy(model, source, origins, {.context = 8193, .slots = 1})
                .has_value(),
            model.stages.front().context >= 8193);
  EXPECT_TRUE(rt::ComponentAdmissionPolicy(model, source, origins, {.context = 8192, .slots = 2}));
  for (unsigned mutation = 0; mutation != 5; ++mutation) {
    auto changed_model = model;
    auto changed_source = source;
    auto changed_origins = origins;
    if (mutation == 0) changed_origins[0].name.clear();
    if (mutation == 1) changed_origins[0].bytes = llmp::base::Bytes(0);
    if (mutation == 2)
      changed_source.tensors[0].format.encoding = static_cast<fm::Encoding>(UINT16_MAX);
    if (mutation == 3)
      changed_model.stages[0].heads.output->weights[0].tensor = "missing.output.weight";
    if (mutation == 4) changed_model.stages[0].folds.push_back("norm.plus_one");
    EXPECT_FALSE(rt::CheckComponentAdmission(changed_model, changed_source, changed_origins))
        << mutation;
  }
}

TEST(ComponentAdmissionQwen2Exl3Test,
     Approved40And45TargetsPreserveMultipartInventoryAndClosedSourceAuthority) {
  for (const bool rate_4_5 : {false, true}) {
    auto checkpoint = llmp::test_support::Qwen2Exl3Checkpoint(rate_4_5);
    auto bound = llmp::import::NormalizationBound(checkpoint);
    ASSERT_TRUE(bound) << (bound ? "" : bound.error().ToString());
    auto normalized =
        llmp::import::Normalize(std::move(checkpoint), {bound->metadata_bytes, bound->work_units});
    ASSERT_TRUE(normalized) << (normalized ? "" : normalized.error().ToString());
    std::array<llmp::artifact::Source, 5> origins{
        Origins("config.json", rate_4_5 ? 923ULL : 996ULL,
                rate_4_5 ? "dcd945f38ba6e7835c8c281a45c03d9a20759d03afe5761d09def8c62aa11f3c"
                         : "966657b7e8c331ea16127a868eb6d6ff16ad0b16a5ee39d26279e12de0a3205c")[0],
        Origins("generation_config.json", 242ULL,
                "e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6")[0],
        Origins("model.safetensors", rate_4_5 ? 611257914ULL : 588951098ULL,
                rate_4_5 ? "94c45f9838a56fbf23f43d0a04c47e187d840dd97f17b4a027a69a20339762bc"
                         : "66b61bd1ca3ebb0fc1cea29148eda8bdaca45d232c6a7e319c6d2835b65c066b")[0],
        Origins("tokenizer.json", 7031645ULL,
                "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539")[0],
        Origins("tokenizer_config.json", 7305ULL,
                "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583")[0]};
    const auto& model = normalized->spec();
    const auto& source = normalized->canonical();
    const auto admitted = rt::CheckComponentAdmission(model, source, origins);
    ASSERT_TRUE(admitted) << (admitted ? "" : admitted.error());
    auto policy =
        rt::ComponentAdmissionPolicy(model, source, origins, {.context = 8192, .slots = 4});
    ASSERT_TRUE(policy) << (policy ? "" : policy.error());
    EXPECT_TRUE(policy->text.contains("max_decode_rows 16\n"));
    EXPECT_FALSE(policy->owners_alone);
    EXPECT_TRUE(policy->capture_ahead);
    const auto* approval = rt::FindApproval(source.architecture, origins);
    ASSERT_NE(approval, nullptr);
    EXPECT_TRUE(rt::WithinApprovedEnvelope(*approval, {.context = 8192, .slots = 4}));
    EXPECT_FALSE(rt::WithinApprovedEnvelope(*approval, {.context = 8192, .slots = 5}));
    for (unsigned mutation = 0; mutation != 6; ++mutation) {
      auto changed_model = model;
      auto changed_source = source;
      auto changed_origins = origins;
      if (mutation == 0) changed_origins[0].bytes = llmp::base::Bytes(0);
      if (mutation == 1) changed_origins[1] = changed_origins[0];
      if (mutation == 2) changed_source.container = "unknown";
      if (mutation == 3) changed_source.tensors[2].format.params.k_bits = 6;
      if (mutation == 4) changed_source.tensors[2].part = fm::PartRole::kData;
      if (mutation == 5) changed_model.stages[0].folds.push_back("norm.plus_one");
      EXPECT_FALSE(rt::CheckComponentAdmission(changed_model, changed_source, changed_origins))
          << mutation;
    }
  }
}

TEST(ComponentAdmissionDenseCanaryTest,
     LlamaAndMistralNormalizeAndAdmitAcrossGgufSafetensorsAndExl3) {
  for (std::string_view arch : {"llama", "mistral"}) {
    SCOPED_TRACE(arch);
    EXPECT_TRUE(rt::OnComponentEngine(arch));
    auto checkpoint = llmp::test_support::Qwen2GgufCheckpoint(/*untied=*/false);
    checkpoint.architecture = std::string(arch);
    checkpoint.metadata.clear();
    checkpoint.metadata.push_back({"general.architecture", std::string(arch)});
    checkpoint.metadata.push_back({std::string(arch) + ".attention.head_count", std::int64_t{14}});
    checkpoint.metadata.push_back(
        {std::string(arch) + ".attention.head_count_kv", std::int64_t{2}});
    checkpoint.metadata.push_back(
        {std::string(arch) + ".attention.layer_norm_rms_epsilon", static_cast<double>(1e-5F)});
    checkpoint.metadata.push_back({std::string(arch) + ".block_count", std::int64_t{24}});
    checkpoint.metadata.push_back({std::string(arch) + ".context_length", std::int64_t{8192}});
    checkpoint.metadata.push_back({std::string(arch) + ".embedding_length", std::int64_t{896}});
    checkpoint.metadata.push_back({std::string(arch) + ".feed_forward_length", std::int64_t{4864}});
    checkpoint.metadata.push_back({std::string(arch) + ".rope.freq_base", 500000.0});
    if (arch == "llama") {
      checkpoint.metadata.push_back({"llama.rope.dimension_count", std::int64_t{64}});
    }
    std::ranges::sort(checkpoint.metadata, {}, &llmp::import::MetaEntry::key);
    auto bound = llmp::import::NormalizationBound(checkpoint);
    ASSERT_TRUE(bound) << (bound ? "" : bound.error().ToString());
    auto normalized =
        llmp::import::Normalize(std::move(checkpoint), {bound->metadata_bytes, bound->work_units});
    ASSERT_TRUE(normalized) << (normalized ? "" : normalized.error().ToString());
    const auto origins =
        Origins("unpinned-dense-canary.gguf", 512000000ULL,
                "1111111111111111111111111111111111111111111111111111111111111111");
    const auto& model = normalized->spec();
    const auto& source = normalized->canonical();
    const auto admitted = rt::CheckComponentAdmission(model, source, origins);
    ASSERT_TRUE(admitted) << (admitted ? "" : admitted.error());
    auto policy =
        rt::ComponentAdmissionPolicy(model, source, origins, {.context = 4096, .slots = 2});
    ASSERT_TRUE(policy) << (policy ? "" : policy.error());
    EXPECT_EQ(policy->prompts_alone, arch != "llama");
    EXPECT_EQ(policy->joined_prompt_rows, arch == "llama" ? 4096U : 0U);
    EXPECT_FALSE(policy->owners_alone);
    EXPECT_TRUE(policy->text.contains("max_decode_rows 16"));
    EXPECT_TRUE(policy->text.contains("vector_rows 16"));
    const auto parsed = pl::ParsePolicy(policy->text);
    ASSERT_TRUE(parsed);
    EXPECT_TRUE(parsed->products.dense_pair);
  }
}

// Serving reads v1 artifacts only (D-118, U2): a v0 artifact is refused at
// open time with unsupported-version, while a v1 artifact passes the
// version gate.
TEST(ComponentAdmissionVersionTest, V0ArtifactsAreRefusedWithTheReimport) {
  const std::filesystem::path scratch =
      std::filesystem::path(testing::TempDir()) / "component-admission-version";
  std::error_code ec;
  std::filesystem::remove_all(scratch, ec);
  std::filesystem::create_directories(scratch, ec);

  llmp::test::V1Plan plan;
  plan.architecture = "gemma2";
  plan.groups = {
      llmp::test::V1Group{.kind = llmp::artifact::GroupKind::kTable,
                          .resources = {{.name = "token_embd.weight",
                                         .format = {.encoding = fm::Encoding::kBF16,
                                                    .layout = fm::Layout::kDense,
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
  EXPECT_EQ(v1->format_version(), 1U);
  EXPECT_TRUE(rt::RequireServedVersion(*v1).has_value());
}

TEST(ComponentAdmissionDrafterTest, StoredExecutionAdmitsUnknownProvenanceAndChecksProtocol) {
  for (std::uint32_t size : {26U, 31U}) {
    auto target = llmp::test_support::GemmaImportTarget(size);
    auto source = llmp::test_support::Gemma4AssistantSource(size);
    auto values =
        fam::Gemma4AssistantValues(size == 26 ? fam::Gemma4Assistant26() : fam::Gemma4Assistant31(),
                                   size == 26 ? fam::Gemma4_26BA4B() : fam::Gemma4_31B());
    ASSERT_TRUE(values);
    auto composed = sp::ComposeDrafter(target.model, *target.mapping,
                                       sp::mappings::Gemma4AssistantMapping(), source, *values);
    ASSERT_TRUE(composed) << composed.error();
    FixturePreprocessing(target.model, target.source);
    for (const auto& fold : composed->stages.back().folds) {
      auto names = llmp::components::FoldTensors(*composed, 1, fold);
      ASSERT_TRUE(names) << names.error();
      source.preprocessing.push_back({.name = fold,
                                      .tensors = std::move(*names),
                                      .source = !std::ranges::contains(source.folds, fold)});
    }
    auto origins = Origins("unknown-drafter.bin", 1, std::string(64, '1'));
    source.architecture = "unregistered-drafter";
    source.container = "safetensors";
    EXPECT_EQ(sp::FindMapping(source.architecture, source.container), nullptr);
    auto check = rt::CheckComponentDrafterAdmission(*composed, source, origins);
    ASSERT_TRUE(check) << check.error();
    auto valid = rt::CheckComposedAdmission(*composed, target.source, source);
    ASSERT_TRUE(valid) << valid.error();

    auto missing = *composed;
    missing.stages.back().drafting.reset();
    EXPECT_FALSE(rt::CheckComponentDrafterAdmission(missing, source, origins));
    auto wrong = *composed;
    wrong.stages.back().drafting = sp::MtpDraft{};
    EXPECT_FALSE(rt::CheckComposedAdmission(wrong, target.source, source));
    wrong.stages.back().drafting = sp::BlockDraft{5, 0};
    EXPECT_FALSE(rt::CheckComposedAdmission(wrong, target.source, source));
    wrong = *composed;
    wrong.stages.back().reads.clear();
    EXPECT_FALSE(rt::CheckComposedAdmission(wrong, target.source, source));

    auto bad_source = source;
    bad_source.container = "invalid-container";
    EXPECT_FALSE(rt::CheckComponentDrafterAdmission(*composed, bad_source, origins));
    origins[0].bytes = llmp::base::Bytes(0);
    EXPECT_FALSE(rt::CheckComponentDrafterAdmission(*composed, source, origins));
  }
}

TEST(ComponentAdmissionDrafterTest, SelectedHeadsAreIndependentOfAnchoredAndBlockProtocols) {
  const auto check_selected = [](sp::ModelSpec model, sp::Source target, sp::Source drafter) {
    auto& stage = model.stages.back();
    auto& output = *stage.heads.output;
    const auto weight = std::ranges::find(output.weights, "weight", &sp::WeightBinding::role);
    ASSERT_NE(weight, output.weights.end());
    const auto* holder = sp::HoldingStage(model, stage, *weight);
    ASSERT_NE(holder, nullptr);
    const auto& table = holder->artifact == 0 ? target.tensors : drafter.tensors;
    const auto tensor = std::ranges::find(table, weight->tensor, &sp::SourceTensor::name);
    ASSERT_NE(tensor, table.end());
    const auto rows = tensor->format.shape.ne[1];
    std::erase_if(output.params, [](const auto& p) { return p.name == "selected"; });
    output.params.push_back({"selected", true});
    output.weights.push_back({.role = "ids", .tensor = "selected.ids"});
    drafter.tensors.push_back({.name = "selected.ids",
                               .format = {.encoding = fm::Encoding::kI32,
                                          .layout = fm::Layout::kDense,
                                          .shape = {.ne = {1, rows, 1, 1}, .rank = 2}}});
    sp::Canonicalize(model);
    ASSERT_TRUE(sp::DrafterOutput(stage));
    const auto valid = rt::CheckComposedAdmission(model, target, drafter);
    ASSERT_TRUE(valid) << valid.error();
    // These protocols retain their full stored head; vocabulary narrowing is
    // an MTP capability, not an incidental rewrite of every selected component.
    EXPECT_FALSE(sp::ConfigureComposedDraftVocabulary(model, 17));
    for (unsigned mutation = 0; mutation < 4; ++mutation) {
      auto bad = model;
      auto bad_source = drafter;
      auto& head = *bad.stages.back().heads.output;
      auto ids = std::ranges::find(head.weights, "ids", &sp::WeightBinding::role);
      ASSERT_NE(ids, head.weights.end());
      if (mutation == 0) ids->stage = bad.stages.front().name;
      if (mutation == 1) ids->experts = true;
      if (mutation == 2) ids->part = fm::PartRole::kCodes;
      if (mutation == 3) head.weights.push_back(*ids);
      sp::Canonicalize(bad);
      EXPECT_TRUE(!sp::DrafterOutput(bad.stages.back()) ||
                  !rt::CheckComposedAdmission(bad, target, bad_source))
          << mutation;
    }
  };
  auto target = llmp::test_support::GemmaImportTarget(26);
  auto drafter = llmp::test_support::Gemma4AssistantSource(26);
  auto values = fam::Gemma4AssistantValues(fam::Gemma4Assistant26(), fam::Gemma4_26BA4B());
  ASSERT_TRUE(values);
  auto anchored = sp::ComposeDrafter(target.model, *target.mapping,
                                     sp::mappings::Gemma4AssistantMapping(), drafter, *values);
  ASSERT_TRUE(anchored) << anchored.error();
  FixturePreprocessing(target.model, target.source);
  check_selected(*anchored, target.source, drafter);

  target = llmp::test_support::Dsv4ImportTarget();
  const auto& profile = fam::DsparkDeepSeekV4Flash();
  drafter = llmp::test_support::dsv4::SourceOf(
      "dflash", llmp::test_support::dsv4::DrafterResources(profile), sp::mappings::DsparkMapping());
  values = fam::DsparkValues(profile);
  ASSERT_TRUE(values);
  auto block = sp::ComposeDrafter(target.model, *target.mapping, sp::mappings::DsparkMapping(),
                                  drafter, *values);
  ASSERT_TRUE(block) << block.error();
  FixturePreprocessing(target.model, target.source);
  const auto baseline = rt::CheckComposedAdmission(*block, target.source, drafter);
  ASSERT_TRUE(baseline) << baseline.error();
  auto& output = *block->stages.back().heads.output;
  // DSpark's Markov head itself cannot select rows. The protocol can use a
  // different valid head, so test that distinction rather than widening Markov.
  auto markov_selected = *block;
  markov_selected.stages.back().heads.output->params.push_back({"selected", true});
  sp::Canonicalize(markov_selected);
  EXPECT_FALSE(rt::CheckComposedAdmission(markov_selected, target.source, drafter));
  std::erase_if(output.params, [](const auto& p) { return p.name == "markov"; });
  std::erase_if(output.weights, [](const auto& w) { return w.role != "weight"; });
  sp::Canonicalize(*block);
  check_selected(*block, target.source, drafter);
}

// D3a-h remainder: DSpark's Q8_0 injection projection (embedding.inject `fc`)
// takes the block32 signed-16 grant from its own scoped record only, in the
// drafter stage's facts (the target's steps consult them for it, never the
// target's own); its table and norm get none.
TEST(ComponentAdmissionDrafterTest, InjectFcI16GrantComesFromItsOwnScopedRecord) {
  namespace co = llmp::components;
  auto target = llmp::test_support::Dsv4ImportTarget();
  const auto& profile = fam::DsparkDeepSeekV4Flash();
  auto drafter = llmp::test_support::dsv4::SourceOf(
      "dflash", llmp::test_support::dsv4::DrafterResources(profile), sp::mappings::DsparkMapping());
  auto values = fam::DsparkValues(profile);
  ASSERT_TRUE(values);
  auto block = sp::ComposeDrafter(target.model, *target.mapping, sp::mappings::DsparkMapping(),
                                  drafter, *values);
  ASSERT_TRUE(block) << block.error();
  const auto instances = co::InstancesOf(*block, 1).value();
  ASSERT_TRUE(instances.embedding);
  const auto& inject = *instances.embedding;
  ASSERT_EQ(inject.def->kind, "embedding.inject");
  const auto binding = std::ranges::find(inject.ref->weights, "fc", &sp::WeightBinding::role);
  ASSERT_NE(binding, inject.ref->weights.end());
  const auto tensor = std::ranges::find(drafter.tensors, binding->tensor, &sp::SourceTensor::name);
  ASSERT_NE(tensor, drafter.tensors.end());
  tensor->format.encoding = fm::Encoding::kQ8_0;
  const auto table = rt::ComponentNumericalEvidenceTable();
  const auto own = std::ranges::find(
      table, "docs/experiments/m35-d3a-ggml-v090/d3ai-inject-i16-quality-evidence.json",
      &rt::ComponentNumericalEvidence::report);
  ASSERT_NE(own, table.end());
  auto owner = std::make_shared<NumericalOwner>();
  const auto facts = rt::AdmittedNumerics(*block, drafter, Origins(), block->Digest(),
                                          {.context = 8192, .slots = 4}, 1, NumericalDevice(),
                                          NumericalFunder(owner));
  ASSERT_TRUE(facts && *facts) << (facts ? "" : facts.error());
  std::set<std::string> roles;
  for (const auto& grant : (*facts)->entries()) {
    if (grant.change != pl::NumericalChange::kBlock32I16ProductInput ||
        grant.component != inject.index)
      continue;
    EXPECT_EQ(grant.stage, 1);
    EXPECT_EQ(llmp::base::ToHex(grant.evidence), own->digest);
    EXPECT_LE(grant.max_rows, 16U);
    roles.insert(std::string(inject.def->roles[grant.weight_role].name));
  }
  EXPECT_EQ(roles, (std::set<std::string>{"fc"}));
}

// Review B1 (D3a-h remainder): the injection record covers only the fc it
// measured (DSpark's 12,288 x 4,096). DFlash2's embedding.inject fc shares the
// component and role but was never measured: its Q8_0 fc gets no grant, and
// no other record grants it I16 either.
TEST(ComponentAdmissionDrafterTest, Dflash2Q8FcTakesNoInjectI16Grant) {
  namespace co = llmp::components;
  constexpr std::uint64_t kW = 64, kFf = 96, kVocab = 40, kHeads = 2, kKd = 128, kRank = 8;
  const auto add = [](sp::Source& source, std::string name, std::vector<std::uint64_t> ne) {
    fm::TensorFormat f = llmp::ir::Dense(
        fm::Encoding::kF32, ne.size() == 1   ? llmp::ir::ShapeOf({ne[0]})
                            : ne.size() == 2 ? llmp::ir::ShapeOf({ne[0], ne[1]})
                                             : llmp::ir::ShapeOf({ne[0], ne[1], ne[2]}));
    source.tensors.push_back(
        {.name = std::move(name), .format = f, .part = fm::PartRole::kData, .experts = false});
  };
  sp::Source target_source{.architecture = "qwen35", .container = "gguf"};
  add(target_source, "token_embd.weight", {kW, kVocab});
  add(target_source, "output_norm.weight", {kW});
  add(target_source, "output.weight", {kW, kVocab});
  for (std::uint32_t l = 0; l < 6; ++l) {
    const auto n = [&](std::string_view what) { return std::format("blk.{}.{}", l, what); };
    add(target_source, n("attn_norm.weight"), {kW});
    add(target_source, n("attn_q.weight"), {kW, 2 * 2 * 32});
    add(target_source, n("attn_k.weight"), {kW, 32});
    add(target_source, n("attn_v.weight"), {kW, 32});
    add(target_source, n("attn_q_norm.weight"), {32});
    add(target_source, n("attn_k_norm.weight"), {32});
    add(target_source, n("attn_output.weight"), {2 * 32, kW});
    add(target_source, n("ffn_norm.weight"), {kW});
    add(target_source, n("ffn_gate.weight"), {kW, kFf});
    add(target_source, n("ffn_up.weight"), {kW, kFf});
    add(target_source, n("ffn_down.weight"), {kFf, kW});
  }
  const std::vector<sp::SourceValue> target_values{
      {"qwen35.context_length", std::int64_t{4096}},
      {"qwen35.embedding_length", std::int64_t{kW}},
      {"qwen35.feed_forward_length", std::int64_t{kFf}},
      {"qwen35.full_attention_interval", std::int64_t{1}},
      {"qwen35.attention.layer_norm_rms_epsilon", 1e-6},
      {"qwen35.attention.head_count", std::int64_t{2}},
      {"qwen35.attention.head_count_kv", std::int64_t{1}},
      {"qwen35.attention.key_length", std::int64_t{32}},
      {"qwen35.attention.value_length", std::int64_t{32}},
      {"qwen35.rope.dimension_count", std::int64_t{16}},
      {"qwen35.rope.freq_base", 10000000.0},
      {"qwen35.block_count", std::int64_t{6}},
  };
  auto target = sp::Synthesize(sp::mappings::Qwen35Mapping(), target_source, target_values);
  ASSERT_TRUE(target) << target.error();
  sp::Source drafter{.architecture = "dflash", .container = "gguf"};
  add(drafter, "fc.weight", {5 * kW, kW});
  add(drafter, "enc.output_norm.weight", {kW});
  add(drafter, "output_norm.weight", {kW});
  add(drafter, "selector_hidden.weight", {kW, kRank});
  add(drafter, "selector_predecessor.weight", {kRank, kVocab});
  add(drafter, "selector_successor.weight", {kRank, kVocab});
  const std::uint64_t conv = (kW / 16) * 2 * 2;
  add(drafter, "blk.0.attn_norm.weight", {kW});
  add(drafter, "blk.0.attn_q.weight", {kW, kHeads * kKd});
  add(drafter, "blk.0.attn_k.weight", {kW, kKd});
  add(drafter, "blk.0.attn_v.weight", {kW, kKd});
  add(drafter, "blk.0.attn_q_norm.weight", {kKd});
  add(drafter, "blk.0.attn_k_norm.weight", {kKd});
  add(drafter, "blk.0.attn_output.weight", {kHeads * kKd, kW});
  add(drafter, "blk.0.attn_conv_base", {kW, 2, 2});
  add(drafter, "blk.0.attn_conv_proj.weight", {kW, conv});
  add(drafter, "blk.0.ffn_norm.weight", {kW});
  add(drafter, "blk.0.ffn_gate.weight", {kW, kFf});
  add(drafter, "blk.0.ffn_up.weight", {kW, kFf});
  add(drafter, "blk.0.ffn_down.weight", {kFf, kW});
  add(drafter, "blk.0.ffn_conv_base", {kW, 2, 2});
  add(drafter, "blk.0.ffn_conv_proj.weight", {kW, conv});
  const std::vector<sp::SourceValue> drafter_values{
      {"dflash.block_count", std::int64_t{1}},
      {"dflash.context_length", std::int64_t{4096}},
      {"dflash.embedding_length", std::int64_t{kW}},
      {"dflash.feed_forward_length", std::int64_t{kFf}},
      {"dflash.attention.head_count", std::int64_t{kHeads}},
      {"dflash.attention.head_count_kv", std::int64_t{1}},
      {"dflash.attention.causal", false},
      {"dflash.rope.freq_base", 10000000.0},
      {"dflash.attention.layer_norm_rms_epsilon", 1e-6},
      {"dflash.attention.key_length", std::int64_t{kKd}},
      {"dflash.attention.value_length", std::int64_t{kKd}},
      {"dflash.block_size", std::int64_t{8}},
      {"dflash.conv_kernel_size", std::int64_t{2}},
      {"dflash.conv_group_size", std::int64_t{16}},
      {"dflash.selector_rank", std::int64_t{kRank}},
      {"dflash.selector_top_k", std::int64_t{4}},
      {"dflash.target_layers", std::vector<std::int64_t>{1, 2, 3, 4, 5}},
      {"dflash.attention.sliding_window", std::int64_t{16}},
      {"dflash.attention.sliding_window_pattern", std::vector<std::int64_t>{1}},
      {"dflash.rope.dimension_sections",
       std::vector<std::int64_t>{static_cast<std::int64_t>(kKd / 2), 0, 0, 0}},
      {"tokenizer.ggml.mask_token_id", std::int64_t{kVocab - 1}},
  };
  auto composed = sp::ComposeDrafter(*target, sp::mappings::Qwen35Mapping(),
                                     sp::mappings::Dflash2GgufMapping(), drafter, drafter_values);
  ASSERT_TRUE(composed) << composed.error();
  const auto instances = co::InstancesOf(*composed, 1).value();
  ASSERT_TRUE(instances.embedding);
  const auto& inject = *instances.embedding;
  ASSERT_EQ(inject.def->kind, "embedding.inject");
  const auto fc = std::ranges::find(drafter.tensors, "fc.weight", &sp::SourceTensor::name);
  ASSERT_NE(fc, drafter.tensors.end());
  fc->format.encoding = fm::Encoding::kQ8_0;
  fc->format.layout = fm::Layout::kGgmlBlocks;
  auto owner = std::make_shared<NumericalOwner>();
  const auto facts = rt::AdmittedNumerics(*composed, drafter, Origins(), composed->Digest(),
                                          {.context = 4096, .slots = 1}, 1, NumericalDevice(),
                                          NumericalFunder(owner));
  ASSERT_TRUE(facts) << facts.error();
  if (*facts)
    for (const auto& grant : (*facts)->entries())
      EXPECT_FALSE(grant.change == pl::NumericalChange::kBlock32I16ProductInput &&
                   grant.component == inject.index)
          << "DFlash2's unmeasured fc took an I16 grant";
  // The record names its measured shape.
  const auto table = rt::ComponentNumericalEvidenceTable();
  const auto own = std::ranges::find(
      table, "docs/experiments/m35-d3a-ggml-v090/d3ai-inject-i16-quality-evidence.json",
      &rt::ComponentNumericalEvidence::report);
  ASSERT_NE(own, table.end());
  ASSERT_EQ(own->weight_shapes.size(), 1U);
  EXPECT_EQ(own->weight_shapes[0].k, 12288U);
  EXPECT_EQ(own->weight_shapes[0].n, 4096U);
}

TEST(ComponentAdmissionDrafterTest, SelectedMapFundingRequiresTheCompleteDenseDescriptor) {
  llmp::artifact::Resource resource;
  resource.name = "map";
  resource.roles = {"map"};
  resource.part = fm::PartRole::kData;
  resource.format = fm::TensorFormat{.encoding = fm::Encoding::kI32,
                                     .layout = fm::Layout::kDense,
                                     .shape = {.ne = {1, 17, 1, 1}, .rank = 2}};
  resource.bytes = llmp::base::Bytes(68);
  EXPECT_EQ(rt::SelectedHeadStorageBytes(resource), 68U);
  for (unsigned mutation = 0; mutation < 7; ++mutation) {
    auto bad = resource;
    switch (mutation) {
      case 0:
        bad.roles.clear();
        break;
      case 1:
        bad.part = fm::PartRole::kCodes;
        break;
      case 2:
        bad.format->encoding = fm::Encoding::kF32;
        break;
      case 3:
        bad.format->shape.ne[0] = 2;
        break;
      case 4:
        bad.format->shape.ne[1] = UINT64_MAX;
        break;
      case 5:
        bad.format->shape.ne[1] = 0;
        break;
      case 6:
        bad.bytes = llmp::base::Bytes(67);
        break;
    }
    EXPECT_FALSE(rt::SelectedHeadStorageBytes(bad)) << mutation;
  }
}

TEST(ComponentAdmissionModelOptTest, EquivalentScaleDeclarationsHaveTheSameStructuralEligibility) {
  auto fixture = llmp::test_support::qwen38::NativeModelOpt();
  FixturePreprocessing(fixture.model, fixture.source);
  auto legacy = fixture.model;
  auto independent = fixture.model;
  for (auto& layer : legacy.stages[0].layers)
    for (auto& component : layer.components)
      if (component.kind == "ffn.moe") {
        std::erase_if(component.params, [](const auto& param) {
          return param.name == "gate_scale" || param.name == "up_scale" ||
                 param.name == "down_scale";
        });
        auto scales = std::ranges::find(component.params, "projection_scales", &sp::Param::name);
        ASSERT_NE(scales, component.params.end());
        scales->value = true;
      }
  for (auto& layer : independent.stages[0].layers)
    for (auto& component : layer.components)
      if (component.kind == "ffn.moe") {
        std::erase_if(component.params, [](const auto& param) {
          return param.name == "projection_scales" || param.name == "gate_scale" ||
                 param.name == "up_scale" || param.name == "down_scale";
        });
        component.params.push_back({"gate_scale", true});
        component.params.push_back({"up_scale", true});
        component.params.push_back({"down_scale", true});
      }
  sp::Canonicalize(legacy);
  sp::Canonicalize(independent);
  ASSERT_NE(legacy.Digest(), independent.Digest());
  const auto origins = llmp::test_support::qwen38::ModelOptOrigins();
  auto owner = std::make_shared<NumericalOwner>();
  auto funder = NumericalFunder(owner);
  const auto bind = [&](const sp::ModelSpec& model, unsigned slots) {
    return rt::AdmittedNumerics(model, fixture.source, origins, model.Digest(),
                                {.context = 262144, .slots = slots}, 0, NumericalDevice(), funder);
  };
  for (const auto slots : {1U, 4U}) {
    auto old = bind(legacy, slots);
    auto current = bind(independent, slots);
    ASSERT_TRUE(old && *old);
    ASSERT_TRUE(current && *current);
    auto old_entries = std::vector((*old)->entries().begin(), (*old)->entries().end());
    auto new_entries = std::vector((*current)->entries().begin(), (*current)->entries().end());
    for (auto& entry : old_entries) entry.semantic = {};
    for (auto& entry : new_entries) entry.semantic = {};
    EXPECT_EQ(old_entries, new_entries);
    bool hc = false, experts = false;
    for (const auto& grant : (*current)->entries()) {
      if (grant.change == llmp::planner::NumericalChange::kBf16HyperConnectionIntermediates) {
        hc = true;
        EXPECT_EQ(grant.max_k, independent.stages[0].stream.width);
        EXPECT_EQ(grant.max_rows, std::numeric_limits<std::uint64_t>::max());
        EXPECT_TRUE(grant.exact_dimensions);
      }
      experts |= grant.change == llmp::planner::NumericalChange::kNvfp4ExpertIntermediates;
    }
    EXPECT_TRUE(hc);
    EXPECT_TRUE(experts);
  }
  // Equal source receipts cannot grant NVFP4 arithmetic to an F32 expert table.
  for (auto& layer : independent.stages[0].layers)
    for (auto& component : layer.components) {
      // Replace the multipart table with one dense data binding, so this
      // control reaches numerical eligibility with a coherent source/spec.
      std::erase_if(component.weights, [&](const auto& binding) {
        if (binding.role != "down_experts" || binding.part != fm::PartRole::kBlockScales)
          return false;
        std::erase_if(fixture.source.tensors,
                      [&](const auto& tensor) { return tensor.name == binding.tensor; });
        return true;
      });
      for (auto& binding : component.weights)
        if (binding.role == "down_experts") {
          auto tensor =
              std::ranges::find(fixture.source.tensors, binding.tensor, &sp::SourceTensor::name);
          ASSERT_NE(tensor, fixture.source.tensors.end());
          tensor->format = llmp::ir::Dense(fm::Encoding::kF32, tensor->format.shape);
          tensor->part = fm::PartRole::kData;
          binding.part = fm::PartRole::kData;
        }
    }
  sp::Canonicalize(independent);
  const auto admitted = rt::CheckComponentAdmission(independent, fixture.source, origins);
  ASSERT_TRUE(admitted) << (admitted ? "" : admitted.error());
  auto changed_encoding = bind(independent, 1);
  ASSERT_TRUE(changed_encoding) << (changed_encoding ? "" : changed_encoding.error());
  if (*changed_encoding)
    for (const auto& grant : (*changed_encoding)->entries())
      EXPECT_NE(grant.change, llmp::planner::NumericalChange::kNvfp4ExpertIntermediates);

  // A non-positive row_parameter ("used") on a routed FFN does not underflow
  // when computing numerical evidence rows.
  auto zero_used = fixture.model;
  for (auto& stage : zero_used.stages)
    for (auto& layer : stage.layers)
      for (auto& component : layer.components)
        if (component.kind == "ffn.routed")
          for (auto& param : component.params)
            if (param.name == "used") param.value = std::int64_t{0};
  auto zero_used_numerics = bind(zero_used, 1);
  EXPECT_FALSE(zero_used_numerics);
}

TEST(ComponentAdmissionModelOptTest, GdnFoldClosureIncludesEveryPartButNotItsIndependentNorm) {
  auto fixture = llmp::test_support::qwen38::NativeModelOpt();
  FixturePreprocessing(fixture.model, fixture.source);
  const auto origin = llmp::test_support::qwen38::ModelOptOrigins();
  const auto receipt = std::ranges::find(fixture.source.preprocessing, "gdn.value_heads_tiled",
                                         &sp::FoldReceipt::name);
  ASSERT_NE(receipt, fixture.source.preprocessing.end());
  ASSERT_TRUE(rt::CheckComponentAdmission(fixture.model, fixture.source, origin));
  const auto original = receipt->tensors;
  const auto scale = std::ranges::find_if(receipt->tensors, [&](const auto& name) {
    const auto tensor = std::ranges::find(fixture.source.tensors, name, &sp::SourceTensor::name);
    return tensor != fixture.source.tensors.end() && tensor->part == fm::PartRole::kBlockScales;
  });
  ASSERT_NE(scale, receipt->tensors.end());
  receipt->tensors.erase(scale);
  EXPECT_FALSE(rt::CheckComponentAdmission(fixture.model, fixture.source, origin));
  receipt->tensors = original;
  const auto& components = fixture.model.stages.front().layers.front().components;
  const auto gdn = std::ranges::find(components, "attention.gdn", &sp::ComponentRef::kind);
  ASSERT_NE(gdn, components.end());
  const auto norm = std::ranges::find(gdn->weights, "norm", &sp::WeightBinding::role);
  ASSERT_NE(norm, gdn->weights.end());
  EXPECT_FALSE(std::ranges::contains(receipt->tensors, norm->tensor));
  receipt->tensors.push_back(norm->tensor);
  std::ranges::sort(receipt->tensors);
  EXPECT_FALSE(rt::CheckComponentAdmission(fixture.model, fixture.source, origin));
}

TEST(ComponentAdmissionModelOptTest,
     FullNormalizedTargetPreservesNativeProfilePolicyAndClosedSourceAuthority) {
  auto fixture = llmp::test_support::qwen38::NativeModelOpt();
  FixturePreprocessing(fixture.model, fixture.source);
  auto origins = llmp::test_support::qwen38::ModelOptOrigins();
  const auto& model = fixture.model;
  const auto& source = fixture.source;
  const auto admitted = rt::CheckComponentAdmission(model, source, origins);
  ASSERT_TRUE(admitted) << (admitted ? "" : admitted.error());

  auto policy =
      rt::ComponentAdmissionPolicy(model, source, origins, {.context = 262144, .slots = 8});
  ASSERT_TRUE(policy) << (policy ? "" : policy.error());
  // The native mapping's fast form.
  const auto selected_policies = llmp::spec::PolicyRules(llmp::spec::mappings::Qwen38Mapping(),
                                                         {source.architecture, source.container});
  ASSERT_TRUE(selected_policies) << selected_policies.error();
  ASSERT_FALSE(selected_policies->empty());
  EXPECT_EQ(policy->text, selected_policies->front().text);
  EXPECT_FALSE(
      rt::ComponentAdmissionPolicy(model, source, origins, {.context = 262145, .slots = 1}));
  EXPECT_FALSE(rt::ComponentAdmissionPolicy(model, source, origins, {.context = 0, .slots = 1}));
  EXPECT_FALSE(
      rt::ComponentAdmissionPolicy(model, source, origins, {.context = 262144, .slots = 0}));

  for (unsigned mutation = 0; mutation != 9; ++mutation) {
    auto changed_model = model;
    auto changed_source = source;
    auto changed_origins = origins;
    if (mutation == 0) changed_origins[0].name.clear();
    if (mutation == 1) changed_origins[0].bytes = llmp::base::Bytes(0);
    if (mutation == 2) changed_source.container = "unknown";
    if (mutation == 3) changed_source.folds.clear();
    if (mutation == 4) changed_model.stages[0].folds.clear();
    if (mutation == 5)
      changed_source.tensors[0].format.encoding = static_cast<fm::Encoding>(UINT16_MAX);
    if (mutation == 6) {
      auto it = std::ranges::find_if(changed_source.tensors, [](const auto& t) {
        return t.format.encoding == fm::Encoding::kNvfp4 && t.format.params.tensor_scale;
      });
      ASSERT_NE(it, changed_source.tensors.end());
      it->format.params.tensor_scale = false;
    }
    if (mutation == 7) {
      changed_model.stages[0].heads.output->weights[0].tensor = "missing.output.weight";
    }
    if (mutation == 8) {
      for (auto& t : changed_source.tensors)
        if (t.experts) t.format.shape.ne[2] = 16;
    }
    EXPECT_FALSE(rt::CheckComponentAdmission(changed_model, changed_source, changed_origins))
        << mutation;
  }

  const std::filesystem::path scratch =
      std::filesystem::path(testing::TempDir()) / "component-admission-modelopt";
  std::error_code ec;
  std::filesystem::remove_all(scratch, ec);
  std::filesystem::create_directories(scratch, ec);

  llmp::test::V1Plan plan;
  plan.architecture = "qwen4exp";
  plan.groups = {
      llmp::test::V1Group{.kind = llmp::artifact::GroupKind::kTable,
                          .resources = {{.name = "token_embd.weight",
                                         .format = {.encoding = fm::Encoding::kBF16,
                                                    .layout = fm::Layout::kDense,
                                                    .shape = {.ne = {64, 64, 1, 1}, .rank = 2}}}}}};
  auto rendered = llmp::test::Render(plan);
  llmp::test::Json::Array source_list;
  for (const auto& o : origins) {
    source_list.emplace_back(
        llmp::test::Json::Object{{"bytes", static_cast<std::int64_t>(o.bytes.value())},
                                 {"name", o.name},
                                 {"sha256", llmp::base::ToHex(o.sha256)}});
  }
  rendered.manifest["source"] = llmp::test::Json(std::move(source_list));
  auto art = llmp::artifact::Artifact::Open(llmp::test::Publish(scratch / "artifact", rendered));
  ASSERT_TRUE(art.has_value()) << (art ? "" : art.error().ToString());
  EXPECT_FALSE(rt::CheckComponentArtifactAdmission(*art));
  EXPECT_FALSE(rt::ReadComponentAdmission(*art));
}

TEST(ComponentAdmissionMlxTest,
     FullNormalizedTargetPreservesNativeProfilePolicyAndClosedSourceAuthority) {
  auto fixture = llmp::test_support::qwen38::NativeMlx();
  FixturePreprocessing(fixture.model, fixture.source);
  auto origins = llmp::test_support::qwen38::MlxOrigins();
  const auto& model = fixture.model;
  const auto& source = fixture.source;
  const auto admitted = rt::CheckComponentAdmission(model, source, origins);
  ASSERT_TRUE(admitted) << (admitted ? "" : admitted.error());

  auto policy =
      rt::ComponentAdmissionPolicy(model, source, origins, {.context = 262144, .slots = 8});
  ASSERT_TRUE(policy) << (policy ? "" : policy.error());
  EXPECT_EQ(policy->text, "max_decode_rows 16\n");
  EXPECT_TRUE(policy->common_read);
  EXPECT_FALSE(
      rt::ComponentAdmissionPolicy(model, source, origins, {.context = 262145, .slots = 1}));
  EXPECT_FALSE(rt::ComponentAdmissionPolicy(model, source, origins, {.context = 0, .slots = 1}));
  EXPECT_FALSE(
      rt::ComponentAdmissionPolicy(model, source, origins, {.context = 262144, .slots = 0}));

  for (unsigned mutation = 0; mutation != 12; ++mutation) {
    auto changed_model = model;
    auto changed_source = source;
    auto changed_origins = origins;
    if (mutation == 0) changed_origins[0].name.clear();
    if (mutation == 1) changed_origins[0].bytes = llmp::base::Bytes(0);
    if (mutation == 2) changed_source.container = "unknown";
    if (mutation == 3) changed_source.folds.clear();
    if (mutation == 4) changed_model.stages[0].folds.clear();
    if (mutation == 5)
      changed_source.tensors[0].format.encoding = static_cast<fm::Encoding>(UINT16_MAX);
    if (mutation == 6) {
      auto it = std::ranges::find_if(changed_source.tensors, [](const auto& t) {
        return t.format.encoding == fm::Encoding::kAffine;
      });
      ASSERT_NE(it, changed_source.tensors.end());
      it->format.params.bits = 0;
    }
    if (mutation == 7) {
      changed_model.stages[0].heads.output->weights[0].tensor = "missing.output.weight";
    }
    if (mutation == 8) {
      auto it = std::ranges::find_if(changed_source.tensors, [](const auto& t) {
        return t.format.encoding == fm::Encoding::kAffine;
      });
      ASSERT_NE(it, changed_source.tensors.end());
      it->format.params.zero_point = true;
    }
    if (mutation == 9) {
      for (auto& t : changed_source.tensors)
        if (t.experts) t.format.shape.ne[2] = 16;
    }
    if (mutation == 10 || mutation == 11) {
      for (auto& t : changed_source.tensors) {
        if (t.format.encoding != fm::Encoding::kAffine) continue;
        if (mutation == 10) t.format.params.group = 0;
        if (mutation == 11) t.format.params.scale = static_cast<fm::AffineScale>(UINT8_MAX);
      }
    }
    EXPECT_FALSE(rt::CheckComponentAdmission(changed_model, changed_source, changed_origins))
        << mutation;
  }

  const std::filesystem::path scratch =
      std::filesystem::path(testing::TempDir()) / "component-admission-mlx";
  std::error_code ec;
  std::filesystem::remove_all(scratch, ec);
  std::filesystem::create_directories(scratch, ec);

  llmp::test::V1Plan plan;
  plan.architecture = "qwen4exp";
  plan.groups = {
      llmp::test::V1Group{.kind = llmp::artifact::GroupKind::kTable,
                          .resources = {{.name = "token_embd.weight",
                                         .format = {.encoding = fm::Encoding::kBF16,
                                                    .layout = fm::Layout::kDense,
                                                    .shape = {.ne = {64, 64, 1, 1}, .rank = 2}}}}}};
  auto rendered = llmp::test::Render(plan);
  llmp::test::Json::Array source_list;
  for (const auto& o : origins) {
    source_list.emplace_back(
        llmp::test::Json::Object{{"bytes", static_cast<std::int64_t>(o.bytes.value())},
                                 {"name", o.name},
                                 {"sha256", llmp::base::ToHex(o.sha256)}});
  }
  rendered.manifest["source"] = llmp::test::Json(std::move(source_list));
  auto art = llmp::artifact::Artifact::Open(llmp::test::Publish(scratch / "artifact", rendered));
  ASSERT_TRUE(art.has_value()) << (art ? "" : art.error().ToString());
  EXPECT_FALSE(rt::CheckComponentArtifactAdmission(*art));
  EXPECT_FALSE(rt::ReadComponentAdmission(*art));
}

// A composite pipeline's composition naming one artifact under two roles is
// refused before its spec is read: that artifact's weights would register
// twice (the token stage's runner and the typed executor).
TEST(PipelineAdmissionTest, OneArtifactUnderTwoRolesIsRefused) {
  const auto root = std::filesystem::path(::testing::TempDir()) / "pipeline-admission";
  std::error_code ignored;
  std::filesystem::remove_all(root, ignored);
  std::filesystem::create_directories(root);
  const auto artifact_of = [&](std::string name) {
    llmp::test::V1Plan plan;
    plan.groups = {
        {.layer = 0,
         .resources = {{.name = std::move(name),
                        .format = llmp::ir::Dense(fm::Encoding::kF32, llmp::ir::ShapeOf({4}))}}}};
    auto opened =
        llmp::artifact::Artifact::Open(llmp::test::Publish(root, llmp::test::Render(plan)));
    EXPECT_TRUE(opened) << (opened ? "" : opened.error().ToString());
    return std::move(*opened);
  };
  const auto a = artifact_of("a.weight");
  const auto b = artifact_of("b.weight");
  const auto composition_of = [&](const llmp::artifact::Artifact& first,
                                  const llmp::artifact::Artifact& second) {
    llmp::test::CompositionPlan plan;
    plan.components = {{"codec", first.id(), first.model().architecture},
                       {"talker", second.id(), second.model().architecture}};
    auto opened =
        llmp::artifact::OpenComposition(llmp::test::Publish(root, llmp::test::Render(plan)));
    EXPECT_TRUE(opened) << (opened ? "" : opened.error().ToString());
    return std::move(*opened);
  };
  const auto twice = composition_of(a, a);
  const std::array<const llmp::artifact::Artifact*, 2> same{&a, &a};
  const auto refused = rt::ReadPipelineAdmission(twice, same);
  ASSERT_FALSE(refused);
  EXPECT_NE(refused.error().find("roles codec and talker name one artifact"), std::string::npos)
      << refused.error();
  // Two artifacts pass that check (and are refused later, for the spec this
  // composition does not store).
  const auto distinct = composition_of(a, b);
  const std::array<const llmp::artifact::Artifact*, 2> both{&a, &b};
  const auto later = rt::ReadPipelineAdmission(distinct, both);
  ASSERT_FALSE(later);
  EXPECT_EQ(later.error().find("name one artifact"), std::string::npos) << later.error();
}

TEST(NumericalEvidenceTableTest, DenseQ8WithdrawalPreservesRoutedEvidence) {
  bool routed_q8 = false;
  for (const auto& record : rt::ComponentNumericalEvidenceTable()) {
    if (record.change != pl::NumericalChange::kQ8VectorReduction) continue;
    if (record.semantic == "product.block32_q8")
      EXPECT_FALSE(std::ranges::contains(record.encodings, fm::Encoding::kQ8_0));
    if (record.semantic == "product.selected_block32_q8" &&
        std::ranges::contains(record.encodings, fm::Encoding::kQ8_0))
      routed_q8 = true;
  }
  EXPECT_TRUE(routed_q8);
}

TEST_F(ComponentAdmissionTest, I16ProjectionUsesIndependentEvidenceAndSeparateRows) {
  const auto owner = std::make_shared<NumericalOwner>();
  const auto facts =
      rt::AdmittedNumerics(model, source, origins, model.Digest(), {.context = 8192, .slots = 4}, 0,
                           NumericalDevice(), NumericalFunder(owner));
  ASSERT_TRUE(facts && *facts);
  const auto instances = llmp::components::InstancesOf(model, 0).value();
  ASSERT_TRUE(instances.output);
  bool head = false;
  for (const auto& grant : (*facts)->entries()) {
    if (grant.change != pl::NumericalChange::kBlock32I16ProductInput) continue;
    EXPECT_EQ(grant.min_rows, grant.max_rows);
    EXPECT_TRUE(
        std::ranges::contains(std::array{1ULL, 2ULL, 3ULL, 4ULL, 5ULL, 6ULL, 7ULL, 8ULL, 9ULL,
                                         10ULL, 11ULL, 12ULL, 13ULL, 14ULL, 15ULL, 16ULL},
                              grant.min_rows));
    EXPECT_TRUE(grant.exact_dimensions);
    EXPECT_EQ(grant.anchor, llmp::ir::Primitive(llmp::ir::Op::kMatMul));
    EXPECT_EQ(grant.stage, 0);
    if (grant.component == instances.output->index) {
      EXPECT_EQ(grant.weight_role,
                llmp::components::RoleIndex(*instances.output->def, "weight").value());
      head = true;
    }
  }
  EXPECT_TRUE(head);
  const auto table = rt::ComponentNumericalEvidenceTable();
  const auto record = std::ranges::find(table, pl::NumericalChange::kBlock32I16ProductInput,
                                        &rt::ComponentNumericalEvidence::change);
  ASSERT_NE(record, table.end());
  EXPECT_EQ(record->semantic, "product.block32_i16");
  EXPECT_EQ(record->digest, "6d9ff3ef29641b07330c970c6a7ec432150a7696fe45ed885734b814a9552be5");
  EXPECT_EQ(std::vector(record->rows.begin(), record->rows.end()),
            (std::vector<std::uint64_t>{1, 2, 3, 4, 8}));
  EXPECT_EQ(std::vector(record->encodings.begin(), record->encodings.end()),
            (std::vector{fm::Encoding::kQ8_0}));
  // Additional exact rows have distinct evidence; the accepted original row
  // record and its digest remain unchanged.
  const auto additional = std::ranges::find(
      table, "docs/experiments/m35-d3a-ggml-v090/q8-i16-additional-rows-quality-evidence.json",
      &rt::ComponentNumericalEvidence::report);
  ASSERT_NE(additional, table.end());
  EXPECT_EQ(additional->change, record->change);
  EXPECT_EQ(additional->semantic, record->semantic);
  EXPECT_EQ(additional->device_class, record->device_class);
  EXPECT_EQ(additional->device_model, record->device_model);
  EXPECT_EQ(additional->arch, record->arch);
  EXPECT_EQ(additional->multiprocessors, record->multiprocessors);
  EXPECT_EQ(std::vector(additional->encodings.begin(), additional->encodings.end()),
            std::vector(record->encodings.begin(), record->encodings.end()));
  EXPECT_EQ(std::vector(additional->rows.begin(), additional->rows.end()),
            (std::vector<std::uint64_t>{5, 6, 7}));
  EXPECT_EQ(additional->digest, "db8bd69a3ef2ab93615aa65d8e94c663195168a7baefcadadfd3778af3cdb961");
  const auto further = std::ranges::find(
      table, "docs/experiments/m35-d3a-ggml-v090/q8-i16-additional-rows9-15-quality-evidence.json",
      &rt::ComponentNumericalEvidence::report);
  ASSERT_NE(further, table.end());
  EXPECT_EQ(further->change, record->change);
  EXPECT_EQ(further->semantic, record->semantic);
  EXPECT_EQ(further->device_class, record->device_class);
  EXPECT_EQ(further->device_model, record->device_model);
  EXPECT_EQ(further->arch, record->arch);
  EXPECT_EQ(further->multiprocessors, record->multiprocessors);
  EXPECT_EQ(std::vector(further->encodings.begin(), further->encodings.end()),
            std::vector(record->encodings.begin(), record->encodings.end()));
  EXPECT_EQ(std::vector(further->rows.begin(), further->rows.end()),
            (std::vector<std::uint64_t>{9, 10, 11, 12, 13, 14, 15, 16}));
  EXPECT_EQ(further->digest, "dfb7f434c8f6ab8d0a367702df3020b809fade640783ee28f8762f14acb2fc90");
  for (const auto& grant : (*facts)->entries()) {
    if (grant.change != pl::NumericalChange::kBlock32I16ProductInput) continue;
    EXPECT_EQ(llmp::base::ToHex(grant.evidence),
              grant.min_rows >= 9 ? further->digest
                                  : (grant.min_rows >= 5 && grant.min_rows <= 7 ? additional->digest
                                                                                : record->digest));
    EXPECT_LE(grant.max_rows, 16U);
  }
  // Precision-equivalent CUDA architectures (sm_80+ for I16) generalize across
  // device_model, multiprocessors, and arch >= 80; pre-Ampere and non-CUDA do not.
  for (const auto& [cls, arch, sms] :
       std::array<std::tuple<const char*, std::uint32_t, std::uint32_t>, 3>{
           {{"sm_86", 86, 80}, {"sm_90", 90, 132}, {"sm_120", 120, 170}}}) {
    auto device = NumericalDevice();
    device.device_class = cls;
    device.device_model = "another model";
    device.arch = arch;
    device.multiprocessors = sms;
    EXPECT_TRUE(rt::EvidenceDeviceMatches(*record, device));
  }
  for (unsigned wrong = 0; wrong < 4; ++wrong) {
    auto device = NumericalDevice();
    if (wrong == 0) device.arch = 75;
    if (wrong == 1) device.device_class = "cpu";
    if (wrong == 2) device.arch = 0;
    if (wrong == 3) device.multiprocessors = 0;
    EXPECT_FALSE(rt::EvidenceDeviceMatches(*record, device));
  }
  // Blackwell-only changes (FP4 / MXFP8) require arch >= 120.
  const auto nvfp4_rec = std::ranges::find(table, pl::NumericalChange::kNvfp4ExpertIntermediates,
                                           &rt::ComponentNumericalEvidence::change);
  ASSERT_NE(nvfp4_rec, table.end());
  auto sm90 = NumericalDevice();
  sm90.device_class = "sm_90";
  sm90.arch = 90;
  sm90.multiprocessors = 132;
  EXPECT_FALSE(rt::EvidenceDeviceMatches(*nvfp4_rec, sm90));
  auto sm120 = NumericalDevice();
  sm120.device_class = "sm_120";
  sm120.arch = 120;
  sm120.multiprocessors = 170;
  EXPECT_TRUE(rt::EvidenceDeviceMatches(*nvfp4_rec, sm120));
}

// D3a-h: DeepSeek V4's Q8_0 attention.mqa products take the block32 signed-16
// grant from their own scoped record only; the three earlier I16 reports, whose
// scopes exclude attention.mqa, attribute none of them.
TEST(ComponentAdmissionDsv4Test, MqaI16GrantsComeFromTheirOwnScopedRecord) {
  namespace co = llmp::components;
  auto checkpoint = llmp::test_support::Dsv4GgufCheckpoint();
  const auto bound = llmp::import::NormalizationBound(checkpoint).value();
  auto normalized =
      llmp::import::Normalize(std::move(checkpoint), {bound.metadata_bytes, bound.work_units});
  ASSERT_TRUE(normalized) << normalized.error().ToString();
  const auto& model = normalized->spec();
  const auto& source = normalized->canonical();
  const auto table = rt::ComponentNumericalEvidenceTable();
  const auto own = std::ranges::find(
      table, "docs/experiments/m35-d3a-ggml-v090/d3ah-i16-attention-quality-evidence.json",
      &rt::ComponentNumericalEvidence::report);
  ASSERT_NE(own, table.end());
  auto owner = std::make_shared<NumericalOwner>();
  const auto facts =
      rt::AdmittedNumerics(model, source, Origins(), model.Digest(), {.context = 8192, .slots = 4},
                           0, NumericalDevice(), NumericalFunder(owner));
  ASSERT_TRUE(facts && *facts) << (facts ? "" : facts.error());
  const auto instances = co::InstancesOf(model, 0).value();
  std::vector<const co::Instance*> by_index;
  const auto keep = [&](const co::Instance& instance) {
    if (by_index.size() <= instance.index) by_index.resize(instance.index + 1);
    by_index[instance.index] = &instance;
  };
  for (const auto& layer : instances.layers)
    for (const auto& instance : layer) keep(instance);
  std::set<std::string> roles;
  for (const auto& grant : (*facts)->entries()) {
    if (grant.change != pl::NumericalChange::kBlock32I16ProductInput) continue;
    if (grant.component >= by_index.size() || by_index[grant.component] == nullptr) continue;
    const auto& instance = *by_index[grant.component];
    if (instance.def->kind != "attention.mqa") continue;
    const auto role = std::string(instance.def->roles[grant.weight_role].name);
    EXPECT_EQ(llmp::base::ToHex(grant.evidence), own->digest) << role;
    EXPECT_EQ(grant.min_rows, grant.max_rows);
    EXPECT_LE(grant.max_rows, 16U);
    roles.insert(role);
  }
  // The checkpoint's Q8_0 attention roles (attn_q_a is Q5_K/Q6_K here,
  // indexer.proj F32) but the compressor's, which keep the exact product.
  EXPECT_EQ(roles,
            (std::set<std::string>{"q_b", "kv", "out_a", "out_b", "idx_q", "idx_kv", "idx_gate"}));
}

// D3a-h: attention.qsa's Q8_0 q/k/v/output (UD-Q3_K_XL's encodings) take the
// grant from the scoped attention record, and nothing else of the component
// does (its indexer projections stay BF16, outside the site and the scope).
TEST(ComponentAdmissionGgufTest, QsaI16GrantsFollowTheScopedSiteRoles) {
  namespace co = llmp::components;
  auto checkpoint = llmp::test_support::Qwen38GgufCheckpoint();
  const auto bound = llmp::import::NormalizationBound(checkpoint).value();
  auto normalized =
      llmp::import::Normalize(std::move(checkpoint), {bound.metadata_bytes, bound.work_units});
  ASSERT_TRUE(normalized) << normalized.error().ToString();
  auto source = normalized->canonical();
  const auto& model = normalized->spec();
  const auto table = rt::ComponentNumericalEvidenceTable();
  const auto own = std::ranges::find(
      table, "docs/experiments/m35-d3a-ggml-v090/d3ah-i16-attention-quality-evidence.json",
      &rt::ComponentNumericalEvidence::report);
  ASSERT_NE(own, table.end());
  const auto instances = co::InstancesOf(model, 0).value();
  const co::Instance* qsa = nullptr;
  for (const auto& layer : instances.layers)
    for (const auto& instance : layer)
      if (instance.ref->kind == "attention.qsa" && qsa == nullptr) qsa = &instance;
  ASSERT_NE(qsa, nullptr);
  for (const auto role : {"q", "k", "v", "output"}) {
    const auto binding = std::ranges::find(qsa->ref->weights, role, &sp::WeightBinding::role);
    ASSERT_NE(binding, qsa->ref->weights.end()) << role;
    const auto tensor = std::ranges::find(source.tensors, binding->tensor, &sp::SourceTensor::name);
    ASSERT_NE(tensor, source.tensors.end());
    tensor->format.encoding = fm::Encoding::kQ8_0;
  }
  auto owner = std::make_shared<NumericalOwner>();
  const auto facts =
      rt::AdmittedNumerics(model, source, Origins(), model.Digest(), {.context = 8192, .slots = 4},
                           0, NumericalDevice(), NumericalFunder(owner));
  ASSERT_TRUE(facts && *facts) << (facts ? "" : facts.error());
  std::set<std::string> roles;
  for (const auto& grant : (*facts)->entries()) {
    if (grant.change != pl::NumericalChange::kBlock32I16ProductInput ||
        grant.component != qsa->index)
      continue;
    EXPECT_EQ(llmp::base::ToHex(grant.evidence), own->digest);
    roles.insert(std::string(qsa->def->roles[grant.weight_role].name));
  }
  EXPECT_EQ(roles, (std::set<std::string>{"q", "k", "v", "output"}));
}

// G5: the TF32 grants (kind, role) a checkpoint's F32 products take; every
// one from the G5 record, over four owners' 4,096-row chunks.
template <typename Checkpoint>
std::set<std::pair<std::string, std::string>> Tf32Roles(
    Checkpoint checkpoint,
    const std::function<void(const llmp::components::StageInstances&, sp::Source&)>& mutate = {}) {
  namespace co = llmp::components;
  std::set<std::pair<std::string, std::string>> roles;
  const auto bound = llmp::import::NormalizationBound(checkpoint).value();
  auto normalized =
      llmp::import::Normalize(std::move(checkpoint), {bound.metadata_bytes, bound.work_units});
  EXPECT_TRUE(normalized) << (normalized ? "" : normalized.error().ToString());
  if (!normalized) return roles;
  auto source = normalized->canonical();
  const auto& model = normalized->spec();
  const auto table = rt::ComponentNumericalEvidenceTable();
  const auto own =
      std::ranges::find(table, "docs/experiments/m35-g5-tf32/tf32-quality-evidence.json",
                        &rt::ComponentNumericalEvidence::report);
  EXPECT_NE(own, table.end());
  if (own == table.end()) return roles;
  const auto instances = co::InstancesOf(model, 0).value();
  if (mutate) mutate(instances, source);
  auto owner = std::make_shared<NumericalOwner>();
  const auto facts =
      rt::AdmittedNumerics(model, source, Origins(), model.Digest(), {.context = 8192, .slots = 4},
                           0, NumericalDevice(), NumericalFunder(owner));
  EXPECT_TRUE(facts && *facts) << (facts ? "" : facts.error());
  if (!facts || !*facts) return roles;
  for (const auto& grant : (*facts)->entries()) {
    if (grant.change != pl::NumericalChange::kTf32ProductInput) continue;
    EXPECT_EQ(llmp::base::ToHex(grant.evidence), own->digest);
    EXPECT_EQ(grant.min_rows, 1U);
    EXPECT_EQ(grant.max_rows, std::numeric_limits<std::uint64_t>::max());
    const co::Instance* instance = nullptr;
    for (const auto& layer : instances.layers)
      for (const auto& candidate : layer)
        if (candidate.index == grant.component) instance = &candidate;
    EXPECT_NE(instance, nullptr);
    if (instance == nullptr) continue;
    roles.emplace(std::string(instance->def->kind),
                  std::string(instance->def->roles[grant.weight_role].name));
  }
  return roles;
}

// The Qwen3.8 GGUF's measured F32 products: GDN alpha and beta, the HC inject
// products and the router.
TEST(ComponentAdmissionGgufTest, Tf32GrantsCoverTheMeasuredF32Roles) {
  EXPECT_EQ(Tf32Roles(llmp::test_support::Qwen38GgufCheckpoint()),
            (std::set<std::pair<std::string, std::string>>{{"attention.gdn", "alpha"},
                                                           {"attention.gdn", "beta"},
                                                           {"hc.combine", "inject"},
                                                           {"ffn.moe", "router"}}));
}

// The grant names the measured weight shapes: the same roles at another
// shape (gpt-oss's 2,880 x 128 F32 router, a 5,120 x 48 GDN alpha) get none.
TEST(ComponentAdmissionGgufTest, Tf32GrantsRefuseUnmeasuredShapesOfTheGrantedRoles) {
  namespace co = llmp::components;
  const auto reshape = [](const co::StageInstances& instances, sp::Source& source) {
    for (const auto& layer : instances.layers)
      for (const auto& instance : layer)
        for (const auto& [kind, role, k, n] :
             {std::tuple{"ffn.moe", "router", 2880ULL, 128ULL},
              std::tuple{"attention.gdn", "alpha", 5120ULL, 48ULL}}) {
          if (instance.def->kind != kind) continue;
          const auto binding = std::ranges::find(instance.ref->weights, std::string_view(role),
                                                 &sp::WeightBinding::role);
          if (binding == instance.ref->weights.end()) continue;
          const auto tensor =
              std::ranges::find(source.tensors, binding->tensor, &sp::SourceTensor::name);
          if (tensor == source.tensors.end()) continue;
          tensor->format.shape.ne[0] = k;
          tensor->format.shape.ne[1] = n;
        }
  };
  EXPECT_EQ(Tf32Roles(llmp::test_support::Qwen38GgufCheckpoint(), reshape),
            (std::set<std::pair<std::string, std::string>>{{"attention.gdn", "beta"},
                                                           {"hc.combine", "inject"}}));
}

// DeepSeek V4's F32 products (its router, BF16 under F32 sums, the Sinkhorn
// HC fn and the indexer weights projection) failed the measure: none takes
// TF32, although its router shares the Qwen3.8 router's component and role.
TEST(ComponentAdmissionDsv4Test, NoTf32GrantsForItsUnqualifiedF32Products) {
  EXPECT_TRUE(Tf32Roles(llmp::test_support::Dsv4GgufCheckpoint()).empty());
}

TEST(ComponentAdmissionGgufTest, RoutedQ8StillProjectsItsQualifiedRows) {
  namespace co = llmp::components;
  auto checkpoint = llmp::test_support::Qwen38GgufCheckpoint();
  const auto bound = llmp::import::NormalizationBound(checkpoint).value();
  auto normalized =
      llmp::import::Normalize(std::move(checkpoint), {bound.metadata_bytes, bound.work_units});
  ASSERT_TRUE(normalized) << normalized.error().ToString();
  auto source = normalized->canonical();
  const auto& model = normalized->spec();
  const auto instances = co::InstancesOf(model, 0).value();
  bool checked = false;
  for (const auto& layer : instances.layers) {
    for (const auto& instance : layer) {
      if (instance.ref->kind != "ffn.moe" || checked) continue;
      const auto binding =
          std::ranges::find(instance.ref->weights, "gate_experts", &sp::WeightBinding::role);
      if (binding == instance.ref->weights.end()) continue;
      const auto tensor =
          std::ranges::find(source.tensors, binding->tensor, &sp::SourceTensor::name);
      ASSERT_NE(tensor, source.tensors.end());
      tensor->format.encoding = fm::Encoding::kQ8_0;
      const auto role = co::RoleIndex(*instance.def, binding->role).value();
      auto owner = std::make_shared<NumericalOwner>();
      const auto facts = rt::AdmittedNumerics(model, source, Origins(), model.Digest(),
                                              {.context = 8192, .slots = 4}, 0, NumericalDevice(),
                                              NumericalFunder(owner));
      ASSERT_TRUE(facts && *facts);
      unsigned rows = 0;
      for (const auto& grant : (*facts)->entries()) {
        if (grant.component != instance.index || grant.weight_role != role) continue;
        EXPECT_EQ(grant.anchor, llmp::ir::Primitive(llmp::ir::Op::kMatMulId));
        EXPECT_EQ(grant.change, pl::NumericalChange::kQ8VectorReduction);
        EXPECT_EQ(grant.min_rows, grant.max_rows);
        EXPECT_GE(grant.min_rows, 1U);
        EXPECT_LE(grant.max_rows, 4U);
        ++rows;
      }
      EXPECT_EQ(rows, 4U);
      checked = true;
    }
  }
  EXPECT_TRUE(checked);
}

// Generalized D-126: proven kBf16VectorProductInput evidence from F12-MLX
// generalizes across unseen models/components (including qwen3.8-flash-next-mlx's
// attention.gdn sigmoid, attention.qsa, ffn.moe, hc.mix, hc.combine, residual.ple),
// precision-equivalent GPUs (sm_86, sm_90, sm_120, sm_121), and any owners >= 1.
TEST(ComponentAdmissionGgufTest,
     Qwen4ExpAffineGeneralizedBf16VectorInputGrantsCoverAllDeclaredSites) {
  namespace co = llmp::components;
  auto checkpoint = llmp::test_support::Qwen38GgufCheckpoint();
  const auto bound = llmp::import::NormalizationBound(checkpoint).value();
  auto normalized =
      llmp::import::Normalize(std::move(checkpoint), {bound.metadata_bytes, bound.work_units});
  ASSERT_TRUE(normalized) << normalized.error().ToString();
  auto source = normalized->canonical();
  const auto& model = normalized->spec();
  const auto instances = co::InstancesOf(model, 0).value();
  constexpr std::array<std::string_view, 6> kQwen4ExpKinds{
      "attention.gdn", "attention.qsa", "ffn.moe", "hc.mix", "hc.combine", "residual.ple"};
  std::set<std::uint16_t> qwen4_components;
  std::set<std::string_view> mutated_kinds;
  for (const auto& layer : instances.layers) {
    for (const auto& instance : layer) {
      if (!std::ranges::contains(kQwen4ExpKinds, instance.def->kind)) continue;
      qwen4_components.insert(instance.index);
      for (const auto& binding : instance.ref->weights) {
        const bool has_bf16_site =
            std::ranges::any_of(instance.def->numerical, [&](const co::NumericalSite& site) {
              return site.change == llmp::ir::NumericalChange::kBf16VectorProductInput &&
                     std::ranges::contains(site.roles, binding.role);
            });
        if (!has_bf16_site) continue;
        const auto tensor =
            std::ranges::find(source.tensors, binding.tensor, &sp::SourceTensor::name);
        if (tensor == source.tensors.end()) continue;
        if (tensor->format.shape.rank >= 2 && (tensor->format.shape.ne[0] % 64U) == 0U) {
          fm::TensorFormat affine = tensor->format;
          affine.encoding = fm::Encoding::kAffine;
          affine.layout = fm::Layout::kSplit;
          affine.params.bits = 4;
          affine.params.group = 64;
          affine.params.scale = fm::AffineScale::kBF16;
          affine.params.f16_activations = false;
          affine.params.zero_point = false;
          if (const auto parts = fm::PartsOf(affine);
              fm::Validate(affine).has_value() && parts && !parts->parts().empty()) {
            tensor->format = affine;
            tensor->part = parts->parts()[0].role;
            mutated_kinds.insert(instance.def->kind);
          }
        }
      }
    }
  }
  ASSERT_EQ(mutated_kinds.size(), kQwen4ExpKinds.size());
  for (const auto& [cls, arch, sms, slots] :
       std::array<std::tuple<const char*, std::uint32_t, std::uint32_t, std::uint32_t>, 3>{
           {{"sm_121", 121, 48, 4}, {"sm_90", 90, 132, 8}, {"sm_86", 86, 80, 12}}}) {
    auto dev = NumericalDevice();
    dev.device_class = cls;
    dev.device_model = "test-gpu";
    dev.arch = arch;
    dev.multiprocessors = sms;
    auto owner = std::make_shared<NumericalOwner>();
    const auto facts =
        rt::AdmittedNumerics(model, source, Origins(), model.Digest(),
                             {.context = 8192, .slots = slots}, 0, dev, NumericalFunder(owner));
    ASSERT_TRUE(facts && *facts) << (facts ? "" : facts.error());
    std::set<std::string_view> granted_kinds;
    for (const auto& grant : (*facts)->entries()) {
      if (grant.change != pl::NumericalChange::kBf16VectorProductInput) continue;
      EXPECT_EQ(grant.arch, arch);
      EXPECT_EQ(grant.min_rows, 1U);
      EXPECT_EQ(grant.max_rows, std::numeric_limits<std::uint64_t>::max());
      for (const auto& layer : instances.layers)
        for (const auto& inst : layer)
          if (inst.index == grant.component) granted_kinds.insert(inst.def->kind);
    }
    for (const auto kind : kQwen4ExpKinds) {
      EXPECT_TRUE(granted_kinds.contains(kind)) << "missing grant for " << kind << " on " << cls;
    }
  }
}

TEST(ComponentAdmissionGgufTest, FinalProductQ6KHeadLinearAdmitsSpeculativeRows) {
  namespace co = llmp::components;
  auto checkpoint = llmp::test_support::Qwen38GgufCheckpoint();
  const auto bound = llmp::import::NormalizationBound(checkpoint).value();
  auto normalized =
      llmp::import::Normalize(std::move(checkpoint), {bound.metadata_bytes, bound.work_units});
  ASSERT_TRUE(normalized) << normalized.error().ToString();
  auto source = normalized->canonical();
  const auto& model = normalized->spec();
  const auto instances = co::InstancesOf(model, 0).value();
  ASSERT_TRUE(instances.output);
  const auto& head = *instances.output;
  ASSERT_EQ(head.def->kind, "head.linear");
  const auto binding = std::ranges::find(head.ref->weights, "weight", &sp::WeightBinding::role);
  ASSERT_NE(binding, head.ref->weights.end());
  const auto tensor = std::ranges::find(source.tensors, binding->tensor, &sp::SourceTensor::name);
  ASSERT_NE(tensor, source.tensors.end());
  tensor->format.encoding = fm::Encoding::kQ6_K;
  const auto role = co::RoleIndex(*head.def, "weight").value();

  auto owner = std::make_shared<NumericalOwner>();
  const auto facts =
      rt::AdmittedNumerics(model, source, Origins(), model.Digest(), {.context = 8192, .slots = 4},
                           0, NumericalDevice(), NumericalFunder(owner));
  ASSERT_TRUE(facts && *facts) << (facts ? "" : facts.error());
  std::set<std::uint64_t> admitted_rows;
  for (const auto& grant : (*facts)->entries()) {
    if (grant.component != head.index || grant.weight_role != role ||
        grant.change != pl::NumericalChange::kQ8VectorReduction ||
        grant.anchor != llmp::ir::Primitive(llmp::ir::Op::kMatMul))
      continue;
    for (std::uint64_t r = grant.min_rows; r <= grant.max_rows; ++r) admitted_rows.insert(r);
  }
  for (const std::uint64_t row : {std::uint64_t{1}, std::uint64_t{4}, std::uint64_t{7},
                                  std::uint64_t{8}, std::uint64_t{16}}) {
    EXPECT_TRUE(admitted_rows.contains(row)) << "head.linear Q6_K missing row " << row;
  }
  EXPECT_FALSE(admitted_rows.contains(17));
}

}  // namespace
