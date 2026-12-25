// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "components/step.h"
#include "ir/builder.h"
#include "kernels/common/step_program.h"
#include "kernels/decode/implementations.h"
#include "kernels/decode/launch.h"
#include "kernels/decode/operand.h"
#include "kernels/decode/products.h"
#include "kernels/decode/selected_grouped.h"
#include "kernels/decode/selected_rows.h"
#include "kernels/decode/sm86_kernels.h"
#include "kernels/ggml/implementations.h"
#include "kernels/ggml/step_program.h"
#include "kernels/ggml/tensors.h"
#include "planner/plan.h"

namespace {
namespace co = llmp::components;
namespace de = llmp::kernels::decode;
namespace ex = llmp::execution;
namespace fmt = llmp::format;
namespace ir = llmp::ir;
namespace kg = llmp::kernels::ggml;
namespace kn = llmp::kernels;
namespace pl = llmp::planner;
using Role = fmt::PartRole;
constexpr ir::WeightRef kWeight{.stage = 0, .component = 2, .role = 8, .expert_array = true};
struct Inputs {
  kg::TensorArena arena;
  std::array<kg::SelectedOperand, 3> input{};
  std::array<kg::SelectedOperand, 1> output{};
  ir::Node node;
  explicit Inputs(bool routed = false, std::int64_t tokens = 3)
      : arena(std::move(*kg::TensorArena::Create(8))) {
    auto* c = arena.context();
    auto& w = input[0];
    w.desc.format = {.encoding = fmt::Encoding::kNvfp4,
                     .params = {.tensor_scale = true},
                     .layout = fmt::Layout::kSplit,
                     .stacked = 2,
                     .shape = ir::ShapeOf({32, 64, 4})};
    w.expert_weight = kWeight;
    w.parts = {{Role::kCodes, kg::Ref(ggml_new_tensor_2d(c, GGML_TYPE_I8, 1024, 4))},
               {Role::kBlockScales, kg::Ref(ggml_new_tensor_2d(c, GGML_TYPE_I8, 128, 4))},
               {Role::kTensorScale, kg::Ref(ggml_new_tensor_2d(c, GGML_TYPE_I8, 8, 4))}};
    const std::array<std::uint64_t, 3> at{0, 1024, 1280};
    for (std::size_t i = 0; i != w.parts.size(); ++i) {
      auto* t = kg::TensorOf(w.parts[i].tensor);
      t->nb[1] = 4096;
      t->nb[2] = t->nb[3] = 3 * 4096 + static_cast<std::uint64_t>(t->ne[0]);
      kg::TensorArena::Bind(t, 0x100000ULL + at[i]);
    }
    w.tensor = w.parts[0].tensor;
    const auto t = static_cast<std::uint64_t>(tokens);
    input[1].desc.format = ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({32, routed ? 2U : 1U, t}));
    input[1].desc.nb = ir::NaturalStrides(input[1].desc.format);
    input[1].tensor = kg::Ref(ggml_new_tensor_3d(c, GGML_TYPE_F32, 32, routed ? 2 : 1, tokens));
    kg::TensorArena::Bind(kg::TensorOf(input[1].tensor), 0x200000);
    input[2].desc.format = ir::Dense(fmt::Encoding::kI32, ir::ShapeOf({2, t}));
    input[2].desc.nb = ir::NaturalStrides(input[2].desc.format);
    input[2].tensor = kg::Ref(ggml_new_tensor_2d(c, GGML_TYPE_I32, 2, tokens));
    kg::TensorArena::Bind(kg::TensorOf(input[2].tensor), 0x210000);
    output[0].desc.format = ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({64, 2, t}));
    output[0].desc.nb = ir::NaturalStrides(output[0].desc.format);
    output[0].tensor = kg::Ref(ggml_new_tensor_3d(c, GGML_TYPE_F32, 64, 2, tokens));
    kg::TensorArena::Bind(kg::TensorOf(output[0].tensor), 0x220000);
    node.key = ir::Primitive(ir::Op::kMatMulId);
    node.nsrc = 3;
    node.nout = 1;
  }
};
TEST(DecodeSelectedGrouped, StackedPaddedExpertsRetainEveryPhysicalPart) {
  auto source = de::GroupedSelectedSource();
  ASSERT_TRUE(source);
  const auto implementations = (*source)->Implementations();
  // One tiles declaration per routed-grouped-capable decoder (kExl3Ring and kFitqRows are
  // rows-only; kFitqTiles is resident-only), a `.rows` one (Q35-C9b) for each decoder launch.h
  // GroupedVectorRows admits at its screened K, plus the declared W8A8 FP8 grouped form.
  std::size_t expected = 1U;
  for (std::size_t id = 0; id != static_cast<std::size_t>(de::DecoderId::kCount); ++id) {
    const auto decoder = static_cast<de::DecoderId>(id);
    if (decoder == de::DecoderId::kExl3Ring || decoder == de::DecoderId::kFitqRows ||
        decoder == de::DecoderId::kFitqTiles)
      continue;
    expected += 1U;
    expected += de::GroupedVectorRows(decoder, 2048U) != 0;
  }
  ASSERT_EQ(implementations.size(), expected);
  const auto at = std::ranges::find(implementations, "llmp.decode.grouped.nvfp4.split",
                                    &llmp::execution::Implementation::name);
  ASSERT_NE(at, implementations.end());
  const auto& impl = *at;
  for (const bool routed : {false, true}) {
    Inputs d(routed);
    auto call = (*source)->Lower(impl, d.node, d.input, d.output);
    ASSERT_TRUE(call) << call.error().detail;
    ASSERT_TRUE((*call)->route());
    EXPECT_EQ((*call)->route()->weight, kWeight);
    EXPECT_EQ((*call)->route()->format.stacked, 2U);
    EXPECT_EQ((*call)->route()->format.shape.ne[2], 4U);
    alignas(256) std::array<de::Operand, 4> descriptors{};
    ASSERT_TRUE((*call)->StageDescriptors(std::as_writable_bytes(std::span(descriptors))));
    // Entire independent descriptor construction: actual padded pitch per part,
    // not packed expert size and not one expert's shape changing stacked.
    for (std::size_t e = 0; e != descriptors.size(); ++e) {
      const auto& x = descriptors[e];
      EXPECT_EQ(reinterpret_cast<std::uintptr_t>(x.data), 0x100000U + e * 4096);
      EXPECT_EQ(reinterpret_cast<std::uintptr_t>(x.scales), 0x100400U + e * 4096);
      EXPECT_EQ(reinterpret_cast<std::uintptr_t>(x.tensor_scale), 0x100500U + e * 4096);
      EXPECT_EQ(x.k, 32U);
      EXPECT_EQ(x.rows, 64U);
      EXPECT_EQ(x.rows_per_scale, 32U);
      EXPECT_EQ(x.row_bytes, 16U);
    }
  }
}
TEST(DecodeSelectedGrouped, PitchedRouterIdsRetainExactSourceGeometry) {
  auto source = de::GroupedSelectedSource();
  ASSERT_TRUE(source);
  const auto impls = (*source)->Implementations();
  const auto at = std::ranges::find(impls, "llmp.decode.grouped.nvfp4.split",
                                    &llmp::execution::Implementation::name);
  ASSERT_NE(at, impls.end());
  const auto& impl = *at;
  for (int bad = 0; bad != 6; ++bad) {
    SCOPED_TRACE(bad);
    Inputs d;
    auto& ids = d.input[2];
    // The actual E4/U2 Route view: each token retains the argsort row pitch.
    ids.desc.nb = {4, 16, 48, 48};
    if (bad == 1) ids.desc.nb[0] = 8;
    if (bad == 2) ids.desc.nb[1] = 4;
    if (bad == 3) ids.desc.nb[1] = 17;
    if (bad == 4) ids.desc.nb[1] = (std::uint64_t{INT32_MAX} + 1) * 4;
    for (std::size_t i = 0; i != 4; ++i) kg::TensorOf(ids.tensor)->nb[i] = ids.desc.nb[i];
    if (bad == 5) kg::TensorOf(ids.tensor)->nb[1] = 24;
    auto call = (*source)->Lower(impl, d.node, d.input, d.output);
    if (bad != 0) {
      EXPECT_FALSE(call);
      continue;
    }
    ASSERT_TRUE(call);
    ASSERT_TRUE((*call)->route());
    EXPECT_EQ((*call)->route()->ids, ids.tensor);
    alignas(256) std::array<de::Operand, 4> descriptors{};
    ASSERT_TRUE((*call)->StageDescriptors(std::as_writable_bytes(std::span(descriptors))));
    const auto before = std::as_bytes(std::span(descriptors));
    std::array<std::byte, sizeof(descriptors)> saved{};
    std::ranges::copy(before, saved.begin());
    kg::TensorOf(ids.tensor)->nb[1] = 24;
    EXPECT_FALSE((*call)->StageDescriptors(std::as_writable_bytes(std::span(descriptors))));
    EXPECT_TRUE(std::ranges::equal(std::as_bytes(std::span(descriptors)), saved));
  }
}

// One token (F66): the IDs' token axis is a singleton, so its pitch is free;
// the descriptor may keep the argsort row pitch while the backend is packed
// (or the reverse), and a pitch shorter than the slots no longer matters.
TEST(DecodeSelectedGrouped, OneTokenRouterIdsIgnoreTheirSingletonPitch) {
  auto source = de::GroupedSelectedSource();
  ASSERT_TRUE(source);
  const auto impls = (*source)->Implementations();
  const auto at = std::ranges::find(impls, "llmp.decode.grouped.nvfp4.split",
                                    &llmp::execution::Implementation::name);
  ASSERT_NE(at, impls.end());
  for (const std::array<std::uint64_t, 4> desc :
       {std::array<std::uint64_t, 4>{4, 16, 16, 16}, std::array<std::uint64_t, 4>{4, 4, 4, 4}}) {
    Inputs d(false, 1);
    auto& ids = d.input[2];
    ids.desc.nb = desc;
    auto call = (*source)->Lower(*at, d.node, d.input, d.output);
    ASSERT_TRUE(call) << call.error().detail;
    alignas(256) std::array<de::Operand, 4> descriptors{};
    EXPECT_TRUE((*call)->StageDescriptors(std::as_writable_bytes(std::span(descriptors))));
    // The backend is what staging re-checks: a changed binding still refuses.
    kg::TensorOf(ids.tensor)->nb[1] = 64;
    EXPECT_FALSE((*call)->StageDescriptors(std::as_writable_bytes(std::span(descriptors))));
  }
}

TEST(DecodeSelectedGrouped, ForeignSourceAndLogicalGeometryRefuse) {
  auto source = de::GroupedSelectedSource();
  ASSERT_TRUE(source);
  const auto implementations = (*source)->Implementations();
  const auto impl = *std::ranges::find(implementations, "llmp.decode.grouped.nvfp4.split",
                                       &ex::Implementation::name);
  for (int bad = 0; bad != 6; ++bad) {
    SCOPED_TRACE(bad);
    Inputs d;
    if (bad == 0) d.input[0].expert_weight.reset();
    if (bad == 1) d.input[0].expert_weight->expert_array = false;
    if (bad == 2) d.input[0].parts.pop_back();
    if (bad == 3) d.output[0].desc.format.encoding = fmt::Encoding::kBF16;
    if (bad == 4) d.input[1].desc.format.shape.ne[1] = 3;
    if (bad == 5) d.input[0].desc.format.stacked = 3;
    EXPECT_FALSE((*source)->Lower(impl, d.node, d.input, d.output));
  }
  Inputs d;
  auto foreign = impl;
  foreign.revision = "foreign-source";
  EXPECT_FALSE((*source)->Lower(foreign, d.node, d.input, d.output));
}
TEST(DecodeSelectedGrouped, ChangedBindingsRefuseBeforeAnyDescriptorWrite) {
  auto source = de::GroupedSelectedSource();
  ASSERT_TRUE(source);
  const auto implementations = (*source)->Implementations();
  const auto impl = *std::ranges::find(implementations, "llmp.decode.grouped.nvfp4.split",
                                       &ex::Implementation::name);
  for (int bad = 0; bad != 10; ++bad) {
    SCOPED_TRACE(bad);
    Inputs d;
    auto call = (*source)->Lower(impl, d.node, d.input, d.output);
    ASSERT_TRUE(call);
    auto* codes = kg::TensorOf(d.input[0].parts[0].tensor);
    auto* scales = kg::TensorOf(d.input[0].parts[1].tensor);
    auto* tensor = kg::TensorOf(d.input[0].parts[2].tensor);
    if (bad == 0) kg::TensorArena::Bind(codes, 0x100001);
    if (bad == 1) kg::TensorArena::Bind(tensor, 0x100501);
    if (bad == 2) scales->nb[1] = 8192;
    if (bad == 3) kg::TensorArena::Bind(scales, 0x100200);
    if (bad == 4) codes->ne[1] = 3;
    if (bad == 5) kg::TensorArena::Bind(kg::TensorOf(d.output[0].tensor), 0x200000);
    if (bad == 6) kg::TensorArena::Bind(kg::TensorOf(d.input[2].tensor), 0x210001);
    if (bad == 7) {
      kg::TensorOf(d.input[1].tensor)->ne[0] = 16;
      kg::TensorOf(d.input[1].tensor)->ne[1] = 2;
    }
    if (bad == 8) tensor->nb[1] = UINT64_MAX;
    if (bad == 9) kg::TensorArena::Bind(kg::TensorOf(d.output[0].tensor), 0x102000);
    alignas(256) std::array<std::byte, 4 * sizeof(de::Operand)> out;
    out.fill(std::byte{0x5a});
    const auto saved = out;
    EXPECT_FALSE((*call)->StageDescriptors(out));
    EXPECT_EQ(out, saved);
  }
}
TEST(DecodeSelectedGrouped, WorklistPlacementIsAlignedSingleAssignment) {
  auto source = de::GroupedSelectedSource();
  ASSERT_TRUE(source);
  Inputs d;
  const auto impls = (*source)->Implementations();
  const auto at = std::ranges::find(impls, "llmp.decode.grouped.nvfp4.split",
                                    &llmp::execution::Implementation::name);
  ASSERT_NE(at, impls.end());
  auto call = (*source)->Lower(*at, d.node, d.input, d.output);
  ASSERT_TRUE(call);
  EXPECT_FALSE((*call)->RouteBuffers({0x300001, 0x301000, 0x302000, 0x303000}));
  EXPECT_TRUE((*call)->RouteBuffers({0x300000, 0x301000, 0x302000, 0x303000}));
  EXPECT_FALSE((*call)->RouteBuffers({0x400000, 0x401000, 0x402000, 0x403000}));
}
TEST(DecodeSelectedGrouped, AffineGroupedExpertsLowerAndStageDescriptors) {
  auto source = de::GroupedSelectedSource();
  ASSERT_TRUE(source);
  const auto impls = (*source)->Implementations();
  const auto affine_at = std::ranges::find(impls, "llmp.decode.grouped.affine.split",
                                           &llmp::execution::Implementation::name);
  ASSERT_NE(affine_at, impls.end());
  const auto nvfp4_at = std::ranges::find(impls, "llmp.decode.grouped.nvfp4.split",
                                          &llmp::execution::Implementation::name);
  ASSERT_NE(nvfp4_at, impls.end());

  kg::TensorArena arena(std::move(*kg::TensorArena::Create(8)));
  auto* c = arena.context();
  std::array<kg::SelectedOperand, 3> input{};
  std::array<kg::SelectedOperand, 1> output{};
  ir::Node node;

  auto& w = input[0];
  w.desc.format = {.encoding = fmt::Encoding::kAffine,
                   .params = {.bits = 4, .group = 32, .scale = fmt::AffineScale::kBF16},
                   .layout = fmt::Layout::kSplit,
                   .stacked = 1,
                   .shape = ir::ShapeOf({32, 64, 4})};
  w.expert_weight = kWeight;
  // K=32, bits=4: codes = 16 bytes/row, N=64 -> 1024 bytes per expert
  // group=32, BF16: scales = 2 bytes/row, N=64 -> 128 bytes per expert
  // biases: 128 bytes per expert
  w.parts = {{Role::kCodes, kg::Ref(ggml_new_tensor_2d(c, GGML_TYPE_I8, 1024, 4))},
             {Role::kBlockScales, kg::Ref(ggml_new_tensor_2d(c, GGML_TYPE_I8, 128, 4))},
             {Role::kBiases, kg::Ref(ggml_new_tensor_2d(c, GGML_TYPE_I8, 128, 4))}};
  const std::array<std::uint64_t, 3> at{0, 1024, 1152};
  for (std::size_t i = 0; i != w.parts.size(); ++i) {
    auto* t = kg::TensorOf(w.parts[i].tensor);
    t->nb[1] = 4096;
    t->nb[2] = t->nb[3] = 3 * 4096 + static_cast<std::uint64_t>(t->ne[0]);
    kg::TensorArena::Bind(t, 0x100000ULL + at[i]);
  }
  w.tensor = w.parts[0].tensor;
  input[1].desc.format = ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({32, 1, 3}));
  input[1].desc.nb = ir::NaturalStrides(input[1].desc.format);
  input[1].tensor = kg::Ref(ggml_new_tensor_3d(c, GGML_TYPE_F32, 32, 1, 3));
  kg::TensorArena::Bind(kg::TensorOf(input[1].tensor), 0x200000);
  input[2].desc.format = ir::Dense(fmt::Encoding::kI32, ir::ShapeOf({2, 3}));
  input[2].desc.nb = ir::NaturalStrides(input[2].desc.format);
  input[2].tensor = kg::Ref(ggml_new_tensor_2d(c, GGML_TYPE_I32, 2, 3));
  kg::TensorArena::Bind(kg::TensorOf(input[2].tensor), 0x210000);
  output[0].desc.format = ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({64, 2, 3}));
  output[0].desc.nb = ir::NaturalStrides(output[0].desc.format);
  output[0].tensor = kg::Ref(ggml_new_tensor_3d(c, GGML_TYPE_F32, 64, 2, 3));
  kg::TensorArena::Bind(kg::TensorOf(output[0].tensor), 0x220000);
  node.key = ir::Primitive(ir::Op::kMatMulId);
  node.nsrc = 3;
  node.nout = 1;

  // NVFP4 implementation rejects affine weight
  EXPECT_FALSE((*source)->Lower(*nvfp4_at, node, input, output));

  // Affine implementation accepts affine weight
  auto call = (*source)->Lower(*affine_at, node, input, output);
  ASSERT_TRUE(call) << call.error().detail;
  alignas(256) std::array<de::Operand, 4> descriptors{};
  ASSERT_TRUE((*call)->StageDescriptors(std::as_writable_bytes(std::span(descriptors))));
  for (std::size_t e = 0; e != descriptors.size(); ++e) {
    const auto& x = descriptors[e];
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(x.data), 0x100000U + e * 4096);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(x.scales), 0x100400U + e * 4096);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(x.biases), 0x100480U + e * 4096);
    EXPECT_EQ(x.k, 32U);
    EXPECT_EQ(x.rows, 64U);
    EXPECT_EQ(x.row_bytes, 16U);
  }
}
TEST(DecodeSelectedGrouped, ExplicitIdentityIncludesRecipeAndDefaultSourcesRemainUnqualified) {
  const auto first = de::GroupedSelectedSource(), second = de::GroupedSelectedSource();
  const auto rows = de::RowsSelectedSource();
  ASSERT_TRUE(first && second && rows);
  ASSERT_TRUE((*first)->ExecutionIdentity());
  EXPECT_EQ((*first)->ExecutionIdentity(), (*second)->ExecutionIdentity());
  EXPECT_NE(*(*first)->ExecutionIdentity(), llmp::base::Sha256Digest{});
  EXPECT_TRUE((*rows)->ExecutionIdentity());
  const auto impl = (*first)->Implementations();
  EXPECT_NE(*(*first)->ExecutionIdentity(), llmp::execution::IdentityOf(impl[0]));
}

TEST(DecodeSelectedGrouped, AffineSplitExpertPartBindsLeavesInLowerStep) {
  auto source = de::GroupedSelectedSource();
  ASSERT_TRUE(source);
  auto implementations = kg::Implementations();
  const auto native = (*source)->Implementations();
  implementations.insert(implementations.end(), native.begin(), native.end());
  auto registry = ex::Registry::Create(implementations);
  ASSERT_TRUE(registry) << registry.error().detail;

  for (const auto encoding : {fmt::Encoding::kAffine, fmt::Encoding::kFp8Scaled}) {
    for (const bool alias : {false, true}) {
      SCOPED_TRACE(alias);
      ir::Builder builder;
      const fmt::TensorFormat format =
          encoding == fmt::Encoding::kAffine
              ? fmt::TensorFormat{.encoding = fmt::Encoding::kAffine,
                                  .params = {.bits = 4,
                                             .group = 32,
                                             .scale = fmt::AffineScale::kBF16},
                                  .layout = fmt::Layout::kSplit,
                                  .stacked = 1,
                                  .shape = ir::ShapeOf({32, 64, 4})}
              : fmt::TensorFormat{.encoding = fmt::Encoding::kFp8Scaled,
                                  .params = {.block_rows = 32, .block_cols = 32},
                                  .layout = fmt::Layout::kSplit,
                                  .stacked = 1,
                                  .shape = ir::ShapeOf({32, 64, 4})};
      const auto weight = builder.Weight(format, kWeight);
      const auto x = builder.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({32, 1, 3})));
      const auto logits = builder.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({4, 3})));
      const auto route = builder.Route(logits, {}, {}, {},
                                       ir::RouteParams{.normalize = true, .experts = 4, .used = 2});
      const auto product_ids = alias ? builder.View(route[0], builder.tensor(route[0]).shape(),
                                                    builder.tensor(route[0]).nb, 0)
                                     : route[0];
      const auto out = builder.MatMulId(weight, x, product_ids);
      builder.Output(out);
      // Mixed consumers: direct product keeps the pitched source; byte readers
      // and the exposed IDs share a separately placed compact materialization.
      builder.Output(builder.View(route[0], ir::ShapeOf({2, 1}), builder.tensor(route[0]).nb, 8));
      builder.Output(builder.Reshape(route[0], ir::ShapeOf({6})));
      builder.Output(route[0]);
      auto graph = std::move(builder).Finish();
      ASSERT_TRUE(graph) << graph.error().detail;

      co::StepGraph step{.graph = std::move(*graph),
                         .inputs = {{.tensor = x,
                                     .kind = co::InputKind::kFeatures,
                                     .component = kWeight.component},
                                    {.tensor = logits,
                                     .kind = co::InputKind::kFeatures,
                                     .component = kWeight.component}},
                         .weights = {{.tensor = weight,
                                      .ref = kWeight,
                                      .parts = {{"codes", Role::kCodes},
                                                {"scales", Role::kBlockScales},
                                                {"biases", Role::kBiases}}}},
                         .state = {},
                         .logits = {}};
      if (encoding == fmt::Encoding::kFp8Scaled) step.weights[0].parts.pop_back();

      const pl::DeviceFacts device{.device_class = "sm_121", .arch = 121, .features = ex::kBf16Mma};
      auto plan = pl::Plan(step.graph.Clone(), *registry, device, {},
                           {.written = kg::WrittenBytes, .within = kg::WithinRoot});
      ASSERT_TRUE(plan) << plan.error().detail;
      EXPECT_TRUE(std::ranges::any_of(plan->steps, [&](const auto& s) {
        // The affine form's `.rows` declaration (not row-invariant, ahead of the tiles) when
        // launch.h GroupedVectorRows admits one; it falls back to the tiles at an unscreened K.
        const std::string_view name = registry->at(s.implementation).name;
        return encoding == fmt::Encoding::kAffine
                   ? name.starts_with("llmp.decode.grouped.affine.split")
                   : name.starts_with("llmp.decode.grouped.fp8_scaled.split");
      }));

      auto one = format;
      one.shape.rank = 2;
      one.shape.ne[2] = one.shape.ne[3] = 1;
      const auto extents = fmt::PartsOf(one);
      ASSERT_TRUE(extents);
      constexpr std::uint64_t kPitch = 4096;
      constexpr std::uint64_t kMatrices = 4;

      const pl::StepShape shape{
          .stage = 0,
          .phase = pl::Phase::kDecode,
          .segments = {{.slot = 0,
                        .rows = 3,
                        .past = 0,
                        .read_cells = 2048,
                        .outputs = 3,
                        .want_head = false}},
          .read_align = 256,
      };

      class TestOwner final : public kn::BackendOwner {
       public:
        const kn::StepBackend& backend() const override {
          static const kn::StepBackend b{};
          return b;
        }
        bool Charge(std::uint64_t) const override { return true; }
        void Release(std::uint64_t) const override {}
        std::expected<ex::BackendDeclaration, std::string> Ready() const override {
          return ex::BackendDeclaration{};
        }
      };
      const auto funder = std::make_shared<TestOwner>();

      for (int mode = 0; mode != 3; ++mode) {
        SCOPED_TRACE(mode);
        kn::Addresses addresses{};
        addresses.activations = 0x800000;
        addresses.activation_bytes = 1048576;
        if (mode == 2) {
          addresses.weight = [](const ir::WeightRef&, Role) -> std::uint64_t { return 0x999999; };
        }
        addresses.expert_part = [mode, extents = *extents, one](
                                    std::uint16_t stage,
                                    std::string_view name) -> std::optional<kn::ExpertPartBinding> {
          if (mode == 1 || stage != kWeight.stage) return std::nullopt;
          for (const auto& e : extents.parts()) {
            if ((e.role == Role::kCodes && name == "codes") ||
                (e.role == Role::kBlockScales && name == "scales") ||
                (e.role == Role::kBiases && name == "biases")) {
              const std::uint64_t total_bytes = (kMatrices - 1) * kPitch + e.readable;
              std::uint64_t base_addr = 0x100000;
              if (e.role == Role::kBlockScales) base_addr = 0x200000;
              if (e.role == Role::kBiases) base_addr = 0x300000;
              return kn::ExpertPartBinding{
                  .address = base_addr,
                  .bytes = total_bytes,
                  .pitch = kPitch,
                  .format = one,
                  .role = e.role,
              };
            }
          }
          return std::nullopt;
        };

        auto lowered = kg::LowerStep({*plan, step, shape, addresses, 2048}, *registry, {},
                                     {.routed_funder = funder, .selected_source = source->get()});
        if (mode == 0 && alias) {
          ASSERT_FALSE(lowered);
          EXPECT_EQ(lowered.error().detail,
                    "lowering onto GGML: dynamic experts lack their original router IDs output");
        } else if (mode == 0) {
          ASSERT_TRUE(lowered) << lowered.error().detail;
          ASSERT_EQ(lowered->selected.size(), 1U);
          const auto* ids = kg::TensorOf(lowered->selected.front().call->route()->ids);
          EXPECT_EQ(ids->nb[1], 4U * sizeof(std::int32_t));
          ASSERT_NE(ids->view_src, nullptr);
          EXPECT_EQ(ggml_nbytes(ids->view_src), 4U * 3U * sizeof(std::int32_t));
          const auto rt = std::ranges::find_if(plan->graph.nodes(), [](const auto& node) {
            return node.key == ir::Primitive(ir::Op::kRoute);
          });
          ASSERT_NE(rt, plan->graph.nodes().end());
          EXPECT_EQ(kg::WrittenBytes(plan->graph, rt->out[0]), 4U * 3U * sizeof(std::int32_t));
          const auto mapped = plan->tensors.at(route[0].v);
          EXPECT_EQ(plan->graph.node(plan->graph.producer(mapped)).key,
                    ir::Primitive(ir::Op::kCont));
          EXPECT_EQ(ggml_nbytes(lowered->keep.back()), 2U * 3U * sizeof(std::int32_t));
          EXPECT_EQ(lowered->keep.back()->nb[1], 2U * sizeof(std::int32_t));
          EXPECT_NE(lowered->keep.back()->data, ids->data);
        } else {
          ASSERT_FALSE(lowered);
        }
      }
    }
  }
}

TEST(DecodeSelectedGrouped, EveryDecoderRetainsPitchedCompletePhysicalParts) {
  auto routed = de::GroupedSelectedSource();
  ASSERT_TRUE(routed);
  auto resident = de::ResidentGroupedSelectedSource();
  ASSERT_TRUE(resident);
  const auto implementations = (*routed)->Implementations();
  constexpr auto count = static_cast<std::size_t>(de::DecoderId::kCount);
  for (std::size_t index = 0; index < 2 * count; ++index) {
    const auto decoder = static_cast<de::DecoderId>(index % count);
    if (decoder == de::DecoderId::kExl3Ring || decoder == de::DecoderId::kFitqRows ||
        decoder == de::DecoderId::kFitqTiles)
      continue;
    const bool native = index >= count;
    SCOPED_TRACE(native ? "native packed experts" : "pitched raw parts");
    SCOPED_TRACE(de::DecoderName(decoder));
    auto arena = kg::TensorArena::Create(12);
    ASSERT_TRUE(arena);
    auto* c = arena->context();
    std::array<kg::SelectedOperand, 3> inputs{};
    std::array<kg::SelectedOperand, 1> outputs{};
    auto& weight = inputs[0];
    weight.desc.format = {.encoding = de::DecoderEncoding(decoder),
                          .layout = de::DecoderLayout(decoder),
                          .shape = ir::ShapeOf({256, 130, 4})};
    if (weight.desc.format.encoding == fmt::Encoding::kAffine) {
      weight.desc.format.params.bits = 4;
      weight.desc.format.params.group = 32;
      weight.desc.format.params.scale = fmt::AffineScale::kBF16;
    }
    if (weight.desc.format.encoding == fmt::Encoding::kNvfp4) {
      weight.desc.format.params.tensor_scale = true;
      weight.desc.format.stacked = 2;
    }
    if (weight.desc.format.encoding == fmt::Encoding::kFp8Scaled) {
      weight.desc.format.params.block_rows = 128;
      weight.desc.format.params.block_cols = 128;
    }
    weight.expert_weight = kWeight;
    auto matrix = weight.desc.format;
    matrix.shape.rank = 2;
    matrix.shape.ne[2] = 1;
    const auto extents = fmt::PartsOf(matrix);
    ASSERT_TRUE(extents);
    if (native) {
      if (extents->size() != 1 || (*extents)[0].role != Role::kData ||
          !fmt::Info(weight.desc.format.encoding).ggml.has_value())
        continue;
      const auto type = kg::GgmlTypeOf(fmt::Info(weight.desc.format.encoding).name).value();
      auto* t = ggml_new_tensor_3d(c, type, 256, 130, 4);
      kg::TensorArena::Bind(t, 0x100000);
      weight.tensor = kg::Ref(t);
      weight.desc.nb = ir::NaturalStrides(weight.desc.format);
      // Ordinary native experts contain exact packed bytes, with no MMQ tail.
      EXPECT_EQ(ggml_nbytes(t), 4 * (*extents)[0].bytes);
      EXPECT_EQ(t->nb[2], (*extents)[0].bytes);
    } else {
      std::uint64_t base = 0x100000;
      for (const auto& e : extents->parts()) {
        auto* t = ggml_new_tensor_2d(c, GGML_TYPE_I8, static_cast<std::int64_t>(e.readable), 4);
        t->nb[1] = (e.readable + 255) / 256 * 256;
        t->nb[2] = t->nb[3] = t->nb[1] * 3 + e.readable;
        kg::TensorArena::Bind(t, base);
        base += 0x100000;
        weight.parts.push_back({e.role, kg::Ref(t)});
      }
      weight.tensor = weight.parts[0].tensor;
    }
    inputs[1].desc.format = ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({256, 1, 3}));
    inputs[1].desc.nb = ir::NaturalStrides(inputs[1].desc.format);
    inputs[1].tensor = kg::Ref(ggml_new_tensor_3d(c, GGML_TYPE_F32, 256, 1, 3));
    kg::TensorArena::Bind(kg::TensorOf(inputs[1].tensor), 0x1000000);
    inputs[2].desc.format = ir::Dense(fmt::Encoding::kI32, ir::ShapeOf({2, 3}));
    inputs[2].desc.nb = {4, 16, 48, 48};
    inputs[2].tensor = kg::Ref(ggml_new_tensor_2d(c, GGML_TYPE_I32, 2, 3));
    std::ranges::copy(inputs[2].desc.nb, kg::TensorOf(inputs[2].tensor)->nb);
    kg::TensorArena::Bind(kg::TensorOf(inputs[2].tensor), 0x1100000);
    outputs[0].desc.format = ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({130, 2, 3}));
    outputs[0].desc.nb = ir::NaturalStrides(outputs[0].desc.format);
    outputs[0].tensor = kg::Ref(ggml_new_tensor_3d(c, GGML_TYPE_F32, 130, 2, 3));
    kg::TensorArena::Bind(kg::TensorOf(outputs[0].tensor), 0x1200000);
    ir::Node node;
    node.key = ir::Primitive(ir::Op::kMatMulId);
    node.nsrc = 3;
    node.nout = 1;
    const auto at = std::ranges::find(
        implementations,
        de::ImplementationName({.tmpl = de::Template::kGrouped, .gate = decoder, .up = decoder}),
        &ex::Implementation::name);
    ASSERT_NE(at, implementations.end());
    auto call = (*routed)->Lower(*at, node, inputs, outputs);
    ASSERT_TRUE(call) << call.error().detail;
    alignas(256) std::array<de::Operand, 4> descriptors{};
    auto staged = (*call)->StageDescriptors(std::as_writable_bytes(std::span(descriptors)));
    ASSERT_TRUE(staged) << staged.error().detail;
    EXPECT_EQ(descriptors[3].k, 256U);
    EXPECT_EQ(descriptors[3].rows, 130U);
    if (native) {
      for (std::size_t e = 0; e != descriptors.size(); ++e)
        EXPECT_EQ(reinterpret_cast<std::uintptr_t>(descriptors[e].data),
                  0x100000 + e * (*extents)[0].bytes);
    }
    auto ordinary = (*resident)->Lower(*at, node, inputs, outputs);
    ASSERT_TRUE(ordinary) << ordinary.error().detail;
    // IR accepts an explicit degenerate fourth dimension as the same experts.
    weight.desc.format.shape.rank = 4;
    auto rank4 = (*routed)->Lower(*at, node, inputs, outputs);
    ASSERT_TRUE(rank4) << rank4.error().detail;
    auto rank4_resident = (*resident)->Lower(*at, node, inputs, outputs);
    ASSERT_TRUE(rank4_resident) << rank4_resident.error().detail;
    weight.desc.format.shape.ne[3] = 2;
    EXPECT_FALSE((*routed)->Lower(*at, node, inputs, outputs));
    EXPECT_FALSE((*resident)->Lower(*at, node, inputs, outputs));
    weight.desc.format.shape.ne[3] = 1;
    // Complete-read coverage is authoritative even when the pitch is larger.
    if (native)
      kg::TensorOf(weight.tensor)->ne[1] -= 1;
    else
      kg::TensorOf(weight.parts[0].tensor)->ne[0] -= 1;
    EXPECT_FALSE((*call)->StageDescriptors(std::as_writable_bytes(std::span(descriptors))));
  }
}

TEST(DecodeSelectedGrouped, Fp8ScaledGroupedLowering) {
  auto routed = de::GroupedSelectedSource();
  ASSERT_TRUE(routed);
  auto resident = de::ResidentGroupedSelectedSource();
  ASSERT_TRUE(resident);
  const auto implementations = (*routed)->Implementations();
  const auto at = std::ranges::find(implementations,
                                    de::ImplementationName({.tmpl = de::Template::kGrouped,
                                                            .gate = de::DecoderId::kFp8ScaledSplit,
                                                            .up = de::DecoderId::kFp8ScaledSplit}),
                                    &ex::Implementation::name);
  ASSERT_NE(at, implementations.end());

  for (const auto& [br, bc] :
       std::vector<std::pair<std::uint32_t, std::uint32_t>>{{128, 128}, {1, 32}}) {
    SCOPED_TRACE(std::format("block_rows {} block_cols {}", br, bc));
    auto arena = kg::TensorArena::Create(12);
    ASSERT_TRUE(arena);
    auto* c = arena->context();
    std::array<kg::SelectedOperand, 3> inputs{};
    std::array<kg::SelectedOperand, 1> outputs{};
    auto& weight = inputs[0];
    weight.desc.format = {.encoding = fmt::Encoding::kFp8Scaled,
                          .params = {.block_rows = br, .block_cols = bc},
                          .layout = fmt::Layout::kSplit,
                          .shape = ir::ShapeOf({256, 130, 4})};
    weight.expert_weight = kWeight;
    auto matrix = weight.desc.format;
    matrix.shape.rank = 2;
    matrix.shape.ne[2] = 1;
    const auto extents = fmt::PartsOf(matrix);
    ASSERT_TRUE(extents);
    std::uint64_t base = 0x100000;
    for (const auto& e : extents->parts()) {
      auto* t = ggml_new_tensor_2d(c, GGML_TYPE_I8, static_cast<std::int64_t>(e.readable), 4);
      t->nb[1] = (e.readable + 255) / 256 * 256;
      t->nb[2] = t->nb[3] = t->nb[1] * 3 + e.readable;
      kg::TensorArena::Bind(t, base);
      base += 0x100000;
      weight.parts.push_back({e.role, kg::Ref(t)});
    }
    weight.tensor = weight.parts[0].tensor;

    inputs[1].desc.format = ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({256, 1, 3}));
    inputs[1].desc.nb = ir::NaturalStrides(inputs[1].desc.format);
    inputs[1].tensor = kg::Ref(ggml_new_tensor_3d(c, GGML_TYPE_F32, 256, 1, 3));
    kg::TensorArena::Bind(kg::TensorOf(inputs[1].tensor), 0x1000000);

    inputs[2].desc.format = ir::Dense(fmt::Encoding::kI32, ir::ShapeOf({2, 3}));
    inputs[2].desc.nb = {4, 16, 48, 48};
    inputs[2].tensor = kg::Ref(ggml_new_tensor_2d(c, GGML_TYPE_I32, 2, 3));
    std::ranges::copy(inputs[2].desc.nb, kg::TensorOf(inputs[2].tensor)->nb);
    kg::TensorArena::Bind(kg::TensorOf(inputs[2].tensor), 0x1100000);

    outputs[0].desc.format = ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({130, 2, 3}));
    outputs[0].desc.nb = ir::NaturalStrides(outputs[0].desc.format);
    outputs[0].tensor = kg::Ref(ggml_new_tensor_3d(c, GGML_TYPE_F32, 130, 2, 3));
    kg::TensorArena::Bind(kg::TensorOf(outputs[0].tensor), 0x1200000);

    ir::Node node;
    node.key = ir::Primitive(ir::Op::kMatMulId);
    node.nsrc = 3;
    node.nout = 1;

    auto call = (*routed)->Lower(*at, node, inputs, outputs);
    ASSERT_TRUE(call) << call.error().detail;
    alignas(256) std::array<de::Operand, 4> descriptors{};
    auto staged = (*call)->StageDescriptors(std::as_writable_bytes(std::span(descriptors)));
    ASSERT_TRUE(staged) << staged.error().detail;
    EXPECT_EQ(descriptors[3].k, 256U);
    EXPECT_EQ(descriptors[3].rows, 130U);
    EXPECT_EQ(descriptors[3].pad, bc);
    EXPECT_EQ(descriptors[3].scale_row_bytes, br);

    auto ordinary = (*resident)->Lower(*at, node, inputs, outputs);
    ASSERT_TRUE(ordinary) << ordinary.error().detail;
  }
}

}  // namespace

namespace {
// Q35FUSE: a routed gate and up of one input and their SwiGLU plan as one
// fused.mul_mat_id_glu on the resident grouped source at prefill rows on the
// GB10 (affine split, the screened form), and stay separate at decode rows.
TEST(DecodeSelectedGrouped, RoutedGluFusesAtPrefillRowsOnly) {
  auto source = de::ResidentGroupedSelectedSource();
  ASSERT_TRUE(source);
  auto implementations = kg::Implementations();
  const auto native = (*source)->Implementations();
  implementations.insert(implementations.end(), native.begin(), native.end());
  auto registry = ex::Registry::Create(implementations);
  ASSERT_TRUE(registry) << registry.error().detail;
  constexpr ir::WeightRef kUp{.stage = 0, .component = 2, .role = 9, .expert_array = true};
  for (const bool nvfp4 : {false, true}) {
    for (const std::uint64_t tokens :
         {std::uint64_t{4}, std::uint64_t{16}, std::uint64_t{17}, std::uint64_t{64}}) {
      SCOPED_TRACE(tokens);
      ir::Builder builder;
      fmt::TensorFormat format{.encoding = fmt::Encoding::kAffine,
                               .params = {.bits = 4, .group = 64, .scale = fmt::AffineScale::kBF16},
                               .layout = fmt::Layout::kSplit,
                               .stacked = 1,
                               .shape = ir::ShapeOf({128, 64, 8})};
      if (nvfp4) {
        format.encoding = fmt::Encoding::kNvfp4;
        format.params = {};
      }
      const auto gate = builder.Weight(format, kWeight);
      const auto up = builder.Weight(format, kUp);
      const auto x = builder.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({128, tokens})));
      const auto logits = builder.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({8, tokens})));
      const auto route = builder.Route(logits, {}, {}, {},
                                       ir::RouteParams{.normalize = true, .experts = 8, .used = 2});
      const auto in = builder.Reshape(x, ir::ShapeOf({128, 1, tokens}));
      const auto g = builder.MatMulId(gate, in, route[0]);
      const auto u = builder.MatMulId(up, in, route[0]);
      builder.Output(builder.Glu(g, u, {}));
      auto graph = std::move(builder).Finish();
      ASSERT_TRUE(graph) << graph.error().detail;
      const pl::DeviceFacts device{.device_class = "sm_121", .arch = 121, .features = ex::kBf16Mma};
      auto plan = pl::Plan(std::move(*graph), *registry, device, {},
                           {.written = kg::WrittenBytes, .within = kg::WithinRoot});
      ASSERT_TRUE(plan) << plan.error().detail;
      const bool fused = std::ranges::any_of(plan->steps, [&](const auto& s) {
        return registry->at(s.implementation).name ==
               (nvfp4 ? "llmp.decode.grouped_glu.nvfp4.split"
                      : "llmp.decode.grouped_glu.affine.split");
      });
      EXPECT_EQ(fused, tokens >= 17);
    }
  }
}

TEST(DecodeSelectedGrouped, StackedScaledNvfp4FeedsBf16Down) {
  auto source = de::ResidentGroupedSelectedSource();
  ASSERT_TRUE(source);
  auto implementations = kg::Implementations();
  const auto native = (*source)->Implementations();
  implementations.insert(implementations.end(), native.begin(), native.end());
  auto registry = ex::Registry::Create(implementations);
  ASSERT_TRUE(registry) << registry.error().detail;
  constexpr ir::WeightRef kDown{.component = 2, .role = 10, .expert_array = true};
  for (const auto layout : {fmt::Layout::kSplit, fmt::Layout::kScaleAtoms}) {
    ir::Builder b;
    b.SetComponent(2);
    const fmt::TensorFormat pair{.encoding = fmt::Encoding::kNvfp4,
                                 .layout = layout,
                                 .stacked = 2,
                                 .shape = ir::ShapeOf({256, 256, 8})};
    const fmt::TensorFormat down{.encoding = fmt::Encoding::kNvfp4,
                                 .layout = layout,
                                 .stacked = 1,
                                 .shape = ir::ShapeOf({128, 256, 8})};
    const auto x = b.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({256, 64})));
    const auto ids = b.Input(ir::Dense(fmt::Encoding::kI32, ir::ShapeOf({2, 64})));
    const auto product =
        b.MatMulId(b.Weight(pair, kWeight), b.Reshape(x, ir::ShapeOf({256, 1, 64})), ids);
    const auto nb = b.tensor(product).nb;
    const auto scaled = [&](std::uint64_t offset) {
      const auto y = b.View(product, ir::ShapeOf({128, 2, 64}), nb, offset);
      const auto sc = b.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({8})));
      const auto table = b.Repeat(b.Reshape(sc, ir::ShapeOf({1, 8, 1})), ir::ShapeOf({1, 8, 64}));
      return b.Mul(y, b.GetRows(table, ids));
    };
    const auto gate = scaled(0);
    const auto up = scaled(128 * nb[0]);
    const auto act = b.Glu(gate, up, {.kind = ir::GluKind::kSwiGluClamp, .limit = 7.0F});
    b.Output(b.MatMulId(b.Weight(down, kDown), act, ids));
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;
    const pl::DeviceFacts device{.device_class = "sm_121", .arch = 121, .features = ex::kBf16Mma};
    auto plan = pl::Plan(std::move(*graph), *registry, device, {},
                         {.written = kg::WrittenBytes, .within = kg::WithinRoot});
    ASSERT_TRUE(plan) << plan.error().detail;
    bool found = false;
    for (const auto& node : plan->graph.nodes()) {
      if (node.key != ir::Fused(ir::FusedKind::kMatMulIdGlu)) continue;
      found = true;
      EXPECT_EQ(node.nsrc, 6);
      EXPECT_EQ(plan->graph.tensor(node.src[2]).format.encoding, fmt::Encoding::kBF16);
      EXPECT_EQ(plan->graph.tensor(node.out[0]).format.encoding, fmt::Encoding::kBF16);
    }
    EXPECT_TRUE(found);
  }
}

TEST(DecodeSelectedGrouped, RoutedAffinePrefillUsesBf16PipelineIntoCombine) {
  auto source = de::ResidentGroupedSelectedSource();
  ASSERT_TRUE(source);
  auto implementations = kg::Implementations();
  const auto native = (*source)->Implementations();
  implementations.insert(implementations.end(), native.begin(), native.end());
  auto registry = ex::Registry::Create(implementations);
  ASSERT_TRUE(registry) << registry.error().detail;
  constexpr ir::WeightRef kUp{.stage = 0, .component = 2, .role = 9, .expert_array = true};
  constexpr ir::WeightRef kDown{.stage = 0, .component = 2, .role = 10, .expert_array = true};
  for (const std::uint64_t tokens : {std::uint64_t{4}, std::uint64_t{64}}) {
    for (const bool qualified : {false, true}) {
      SCOPED_TRACE(std::format("tokens={} qualified={}", tokens, qualified));
      ir::Builder builder;
      builder.SetComponent(2);
      const fmt::TensorFormat gate_fmt{
          .encoding = fmt::Encoding::kAffine,
          .params = {.bits = 4, .group = 64, .scale = fmt::AffineScale::kBF16},
          .layout = fmt::Layout::kSplit,
          .stacked = 1,
          .shape = ir::ShapeOf({128, 64, 8})};
      const fmt::TensorFormat down_fmt{
          .encoding = fmt::Encoding::kAffine,
          .params = {.bits = 4, .group = 64, .scale = fmt::AffineScale::kBF16},
          .layout = fmt::Layout::kSplit,
          .stacked = 1,
          .shape = ir::ShapeOf({64, 128, 8})};
      const auto gate = builder.Weight(gate_fmt, kWeight);
      const auto up = builder.Weight(gate_fmt, kUp);
      const auto down_w = builder.Weight(down_fmt, kDown);
      const auto x = builder.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({128, tokens})));
      const auto logits = builder.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({8, tokens})));
      const auto shared = builder.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({128, tokens})));
      const auto sgate = builder.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({1, tokens})));
      const auto route = builder.Route(logits, {}, {}, {},
                                       ir::RouteParams{.normalize = true, .experts = 8, .used = 2});
      const auto in = builder.Reshape(x, ir::ShapeOf({128, 1, tokens}));
      const auto g = builder.MatMulId(gate, in, route[0]);
      const auto u = builder.MatMulId(up, in, route[0]);
      const auto glu = builder.Glu(g, u, {});
      const auto down = builder.MatMulId(down_w, glu, route[0]);
      const auto red = builder.ExpertReduce(down, route[1], route[0], {});
      const auto sg = builder.Unary(sgate, ir::UnaryFn::kSigmoid);
      const auto ms = builder.Mul(shared, sg);
      builder.Output(builder.Add(red, ms));
      auto graph = std::move(builder).Finish();
      ASSERT_TRUE(graph) << graph.error().detail;
      const pl::DeviceFacts device{.device_class = "sm_121", .arch = 121, .features = ex::kBf16Mma};
      pl::Policy policy{};
      if (qualified) {
        llmp::base::Sha256Digest evidence{};
        evidence[0] = 1U;
        llmp::base::Sha256Digest src_id{};
        src_id[0] = 2U;
        llmp::base::Sha256Digest sem_id{};
        sem_id[0] = 3U;
        const pl::NumericalQualification grant{
            .change = ir::NumericalChange::kBf16ProductInputAndResult,
            .evidence = evidence,
            .source = src_id,
            .semantic = sem_id,
            .stage = 0,
            .component = 2,
            .anchor = ir::Primitive(ir::Op::kMatMulId),
            .arch = 121,
            .min_rows = 1,
            .max_rows = 4096,
            .max_k = 64,
            .max_n = 128,
            .weight_role = kDown.role};
        auto bound = pl::NumericalQualifications::Bind(std::array{grant}, src_id, sem_id);
        ASSERT_TRUE(bound) << bound.error();
        policy.numerical = *bound;
        policy.active_stage = 0;
      }
      auto plan = pl::Plan(std::move(*graph), *registry, device, policy,
                           {.written = kg::WrittenBytes, .within = kg::WithinRoot});
      ASSERT_TRUE(plan) << plan.error().detail;
      bool glu_bf16_in = false;
      bool glu_bf16_out = false;
      bool down_bf16_in = false;
      bool down_bf16_out = false;
      bool combine_bf16_in = false;
      for (const auto& step : plan->steps) {
        if (step.nodes.empty()) continue;
        const auto& node = plan->graph.node(step.nodes.front());
        const auto& name = registry->at(step.implementation).name;
        if (name == "llmp.decode.grouped_glu.affine.split") {
          glu_bf16_in = plan->graph.tensor(node.src[2]).format.encoding == fmt::Encoding::kBF16;
          glu_bf16_out = plan->graph.tensor(node.out[0]).format.encoding == fmt::Encoding::kBF16;
        } else if (name.starts_with("llmp.decode.grouped.affine.split") &&
                   node.key == ir::Primitive(ir::Op::kMatMulId) &&
                   plan->graph.tensor(node.src[0]).ne(0) == 64) {
          down_bf16_in = plan->graph.tensor(node.src[1]).format.encoding == fmt::Encoding::kBF16;
          down_bf16_out = plan->graph.tensor(node.out[0]).format.encoding == fmt::Encoding::kBF16;
        } else if (name == "llmp.moe.combine") {
          combine_bf16_in = plan->graph.tensor(node.src[0]).format.encoding == fmt::Encoding::kBF16;
        }
      }
      const bool expect_bf16 = tokens >= 17;
      EXPECT_EQ(glu_bf16_in, expect_bf16);
      EXPECT_EQ(glu_bf16_out, expect_bf16);
      EXPECT_EQ(down_bf16_in, expect_bf16);
      EXPECT_EQ(down_bf16_out, expect_bf16 && qualified);
      EXPECT_EQ(combine_bf16_in, expect_bf16 && qualified);
    }
  }
}

TEST(DecodeSelectedGrouped, GroupedCombineAcceptsSingleExpertAndRefusesMultiExpert) {
  // W22B regression: non-deterministic cross-CTA atomic scatter-add across U > 1
  // experts flips discrete top-k MoE router decisions in deep sparse MoE+GDN
  // models (0.5-0.9 logit drift even on solo C=1). Grouped combine must only
  // activate for U == 1 and leave U > 1 on deterministic Bf16MoeDown + MoeCombine.
  auto source = llmp::kernels::decode::ResidentGroupedSelectedSource(fmt::Encoding::kAffine);
  ASSERT_TRUE(source) << source.error();
  auto implementations = kg::Implementations();
  const auto native = (*source)->Implementations();
  implementations.insert(implementations.end(), native.begin(), native.end());
  auto registry = ex::Registry::Create(implementations);
  ASSERT_TRUE(registry) << registry.error().detail;
  constexpr ir::WeightRef kUp{.stage = 0, .component = 2, .role = 9, .expert_array = true};
  constexpr ir::WeightRef kDown{.stage = 0, .component = 2, .role = 10, .expert_array = true};
  const pl::DeviceFacts device{.device_class = "sm_121", .arch = 121, .features = ex::kBf16Mma};
  for (const std::uint32_t used : {1U, 2U, 10U}) {
    SCOPED_TRACE(std::format("used={}", used));
    ir::Builder builder;
    builder.SetComponent(2);
    const fmt::TensorFormat gate_fmt{
        .encoding = fmt::Encoding::kAffine,
        .params = {.bits = 4, .group = 64, .scale = fmt::AffineScale::kBF16},
        .layout = fmt::Layout::kSplit,
        .stacked = 1,
        .shape = ir::ShapeOf({128, 64, 16})};
    const fmt::TensorFormat down_fmt{
        .encoding = fmt::Encoding::kAffine,
        .params = {.bits = 4, .group = 64, .scale = fmt::AffineScale::kBF16},
        .layout = fmt::Layout::kSplit,
        .stacked = 1,
        .shape = ir::ShapeOf({64, 128, 16})};
    const auto gate = builder.Weight(gate_fmt, kWeight);
    const auto up = builder.Weight(gate_fmt, kUp);
    const auto down_w = builder.Weight(down_fmt, kDown);
    const auto x = builder.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({128, 64})));
    const auto logits = builder.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({16, 64})));
    const auto shared = builder.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({128, 64})));
    const auto sgate = builder.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({1, 64})));
    const auto route = builder.Route(
        logits, {}, {}, {}, ir::RouteParams{.normalize = true, .experts = 16, .used = used});
    const auto in = builder.Reshape(x, ir::ShapeOf({128, 1, 64}));
    const auto g = builder.MatMulId(gate, in, route[0]);
    const auto u = builder.MatMulId(up, in, route[0]);
    const auto glu = builder.Glu(g, u, {});
    const auto down = builder.MatMulId(down_w, glu, route[0]);
    const auto red = builder.ExpertReduce(down, route[1], route[0], {});
    const auto sg = builder.Unary(sgate, ir::UnaryFn::kSigmoid);
    const auto ms = builder.Mul(shared, sg);
    builder.Output(builder.Add(red, ms));
    auto graph = std::move(builder).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;
    auto plan = pl::Plan(std::move(*graph), *registry, device, pl::Policy{},
                         {.written = kg::WrittenBytes, .within = kg::WithinRoot});
    ASSERT_TRUE(plan) << plan.error().detail;
    bool used_grouped_combine = false;
    bool used_moe_combine = false;
    for (const auto& step : plan->steps) {
      const auto& name = registry->at(step.implementation).name;
      if (name == "llmp.decode.grouped_combine.affine.split") used_grouped_combine = true;
      if (name == "llmp.moe.combine") used_moe_combine = true;
    }
    EXPECT_EQ(used_grouped_combine, used == 1U);
    EXPECT_EQ(used_moe_combine, used > 1U);
  }
}

TEST(DecodeSelectedGrouped, GroupedFp8W8A8RequiresPerWeightFp8Inputs) {
  auto source = de::ResidentGroupedSelectedSource();
  ASSERT_TRUE(source) << source.error();
  const auto impls = (*source)->Implementations();
  const auto find_impl = [&](std::string_view name) -> const ex::Implementation* {
    const auto it = std::ranges::find(impls, name, &ex::Implementation::name);
    return it == impls.end() ? nullptr : &*it;
  };
  const auto* grouped_w8a8 = find_impl("llmp.decode.grouped.fp8_scaled.split.w8a8");
  const auto* glu_w8a8 = find_impl("llmp.decode.grouped_glu.fp8_scaled.split.w8a8");
  const auto* combine_w8a8 = find_impl("llmp.decode.grouped_combine.fp8_scaled.split.w8a8");
  ASSERT_NE(grouped_w8a8, nullptr);
  ASSERT_NE(glu_w8a8, nullptr);
  ASSERT_NE(combine_w8a8, nullptr);
  ASSERT_TRUE(grouped_w8a8->capability.has_value());
  ASSERT_TRUE(glu_w8a8->capability.has_value());
  ASSERT_TRUE(combine_w8a8->capability.has_value());
  ASSERT_NE(grouped_w8a8->capability->accepts, nullptr);
  ASSERT_NE(glu_w8a8->capability->accepts, nullptr);
  ASSERT_NE(combine_w8a8->capability->accepts, nullptr);

  const bool image_ok = de::Fp8MmaImageSupported();
  const std::array<std::string_view, 1> fp8_opt{ex::kDeclaredFp8Inputs};
  const ex::SelectionPolicy policy{.options = fp8_opt};

  const auto fp8_weight = [](std::uint64_t k, std::uint64_t n, std::uint64_t experts,
                             bool fp8_inputs) {
    ex::OperandFormat q{};
    q.encoding = fmt::Encoding::kFp8Scaled;
    q.layout = fmt::Layout::kSplit;
    q.stacked = 1;
    q.params = fmt::EncodingParams{.fp8_inputs = fp8_inputs, .block_rows = 128, .block_cols = 128};
    q.ne = {k, n, experts, 1};
    return q;
  };
  const auto dense_op = [](fmt::Encoding enc, std::array<std::uint64_t, 4> ne) {
    ex::OperandFormat q{};
    q.encoding = enc;
    q.layout = fmt::Layout::kDense;
    q.ne = ne;
    return q;
  };

  // 1. AcceptsGroupedFp8W8A8 (both F32 and BF16 output paths).
  for (const fmt::Encoding out_enc : {fmt::Encoding::kF32, fmt::Encoding::kBF16}) {
    for (const bool fp8_inputs : {false, true}) {
      SCOPED_TRACE(std::format("grouped out_bf16={} fp8_inputs={}", out_enc == fmt::Encoding::kBF16,
                               fp8_inputs));
      std::array<ex::OperandFormat, 4> ops = {
          fp8_weight(128, 128, 4, fp8_inputs),
          dense_op(fmt::Encoding::kF32, {128, 1, 32, 1}),
          dense_op(fmt::Encoding::kI32, {2, 32, 1, 1}),
          dense_op(out_enc, {128, 2, 32, 1}),
      };
      ops[0].operand = 0;
      ops[1].operand = 1;
      ops[2].operand = 2;
      ops[3].operand = ex::kOutputOperand;
      const ex::CapabilityQuery q{.op = ir::Primitive(ir::Op::kMatMulId),
                                  .operands = ops,
                                  .rows = 32,
                                  .arch = 121,
                                  .features = ex::kHwFp8,
                                  .policy = policy};
      EXPECT_EQ(grouped_w8a8->capability->accepts(q), image_ok && fp8_inputs);
    }
  }

  // 2. AcceptsGroupedGluFp8W8A8: requires both gate and up to declare fp8_inputs.
  ir::MoeExpertsParams glu_params{};
  glu_params.glu.kind = ir::GluKind::kSwiGlu;
  glu_params.hidden = 128;
  const auto glu_param_bytes = std::as_bytes(std::span(&glu_params, 1));
  for (const auto [gate_fp8, up_fp8] : std::array<std::pair<bool, bool>, 4>{
           {{false, false}, {true, false}, {false, true}, {true, true}}}) {
    SCOPED_TRACE(std::format("glu gate_fp8={} up_fp8={}", gate_fp8, up_fp8));
    std::array<ex::OperandFormat, 5> ops = {
        fp8_weight(128, 128, 4, gate_fp8),
        fp8_weight(128, 128, 4, up_fp8),
        dense_op(fmt::Encoding::kF32, {128, 32, 1, 1}),
        dense_op(fmt::Encoding::kI32, {2, 32, 1, 1}),
        dense_op(fmt::Encoding::kF32, {128, 2, 32, 1}),
    };
    ops[0].operand = 0;
    ops[1].operand = 1;
    ops[2].operand = 2;
    ops[3].operand = 3;
    ops[4].operand = ex::kOutputOperand;
    const ex::CapabilityQuery q{.op = ir::Fused(ir::FusedKind::kMatMulIdGlu),
                                .operands = ops,
                                .rows = 32,
                                .arch = 121,
                                .features = ex::kHwFp8,
                                .policy = policy,
                                .params = glu_param_bytes};
    EXPECT_EQ(glu_w8a8->capability->accepts(q), image_ok && gate_fp8 && up_fp8);
  }

  // 3. AcceptsGroupedCombineFp8W8A8: requires w->params.fp8_inputs.
  for (const bool fp8_inputs : {false, true}) {
    SCOPED_TRACE(std::format("combine fp8_inputs={}", fp8_inputs));
    std::array<ex::OperandFormat, 5> ops = {
        fp8_weight(128, 128, 4, fp8_inputs),
        dense_op(fmt::Encoding::kF32, {128, 1, 32, 1}),
        dense_op(fmt::Encoding::kI32, {1, 32, 1, 1}),
        dense_op(fmt::Encoding::kF32, {1, 32, 1, 1}),
        dense_op(fmt::Encoding::kF32, {128, 32, 1, 1}),
    };
    ops[0].operand = 0;
    ops[1].operand = 1;
    ops[2].operand = 2;
    ops[3].operand = 3;
    ops[4].operand = ex::kOutputOperand;
    const ex::CapabilityQuery q{.op = ir::Fused(ir::FusedKind::kMatMulIdCombine),
                                .operands = ops,
                                .rows = 32,
                                .arch = 121,
                                .features = ex::kHwFp8,
                                .policy = policy};
    EXPECT_EQ(combine_w8a8->capability->accepts(q), image_ok && fp8_inputs);
  }
}
}  // namespace
