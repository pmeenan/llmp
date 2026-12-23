// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <memory>
#include <span>
#include <string>
#include <system_error>
#include <vector>

#include "artifact_writer.h"
#include "base/bytes.h"
#include "base/sha256.h"
#include "components/step.h"
#include "engine/execution_contract.h"
#include "engine/model_runner.h"
#include "expected_error.h"
#include "families/gemma.h"
#include "ir/builder.h"
#include "kernels/compose/kernel_set.h"
#include "kernels/decode/operand.h"
#include "kernels/decode/products.h"
#include "kernels/decode/selected_rows.h"
#include "kernels/decode/selected_source.h"
#include "kernels/ggml/implementations.h"
#include "kernels/ggml/measured_ranks.h"
#include "kernels/ggml/step_program.h"
#include "kernels/ggml/tensors.h"
#include "model/state_contract.h"
#include "planner/plan.h"
#include "planner/select.h"
#include "platform/host_probe.h"
#include "providers/device_runtime.h"
#include "runtime/component_admission.h"
#include "spec/mappings/gemma2.h"
#include "spec_fixtures.h"

namespace {
namespace de = llmp::kernels::decode;
namespace kg = llmp::kernels::ggml;
namespace kn = llmp::kernels;
namespace en = llmp::engine;
namespace ir = llmp::ir;
namespace co = llmp::components;
namespace pl = llmp::planner;
namespace fmt = llmp::format;
namespace md = llmp::model;
namespace ts = llmp::test;
using Role = fmt::PartRole;
using llmp::base::Bytes;
constexpr ir::WeightRef kWeight{.stage = 0, .component = 7, .role = 0};
constexpr std::uint32_t kWidth = 32, kTableRows = 9, kRows = 4, kContext = 256;
constexpr std::uint64_t kDomain = 256ULL << 20;
constexpr std::uint64_t kMetadata = 16ULL << 20;

fmt::TensorFormat Format(bool scale = true) {
  return {.encoding = fmt::Encoding::kNvfp4,
          .params = {.tensor_scale = scale},
          .layout = fmt::Layout::kSplit,
          .shape = ir::ShapeOf({kWidth, kTableRows})};
}
pl::StepShape Shape(std::uint32_t past = 0) {
  return {.stage = 0,
          .phase = pl::Phase::kPrefill,
          .segments = {{.slot = 0,
                        .rows = kRows,
                        .past = past,
                        .read_cells = kContext,
                        .outputs = kRows,
                        .want_head = true}},
          .read_align = 256};
}
struct Descriptors {
  kg::TensorArena arena;
  std::array<kg::SelectedOperand, 2> inputs;
  std::array<kg::SelectedOperand, 1> outputs;
  ir::Node node;
  explicit Descriptors(bool scale) : arena(std::move(*kg::TensorArena::Create(8))) {
    auto* ctx = arena.context();
    auto& w = inputs[0];
    w.desc.format = Format(scale);
    w.paged_weight = kWeight;
    w.parts = {
        {Role::kCodes, kg::Ref(ggml_new_tensor_2d(ctx, GGML_TYPE_I8, kWidth / 2, kRows))},
        {Role::kBlockScales, kg::Ref(ggml_new_tensor_2d(ctx, GGML_TYPE_I8, kWidth / 16, kRows))}};
    if (scale)
      w.parts.push_back({Role::kTensorScale, kg::Ref(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1))});
    w.tensor = w.parts.front().tensor;
    auto& ids = inputs[1];
    ids.desc.format = ir::Dense(fmt::Encoding::kI32, ir::ShapeOf({kRows}));
    ids.desc.nb = ir::NaturalStrides(ids.desc.format);
    ids.tensor = kg::Ref(ggml_new_tensor_1d(ctx, GGML_TYPE_I32, kRows));
    ids.side_rows_component = kWeight.component;
    auto& out = outputs[0];
    out.desc.format = ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({kWidth, kRows}));
    out.desc.nb = ir::NaturalStrides(out.desc.format);
    out.tensor = kg::Ref(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kWidth, kRows));
    node.key = ir::Primitive(ir::Op::kGetRows);
    node.nsrc = 2;
    node.nout = 1;
  }
};
TEST(DecodeSelectedRows, CompletePartsKeepOriginalLogicalShapeAndBoundedPhysicalSlots) {
  auto source = de::RowsSelectedSource();
  ASSERT_TRUE(source) << source.error();
  const auto impl = (*source)->Implementations();
  // Every decoder except kFitqTiles (MatMul-only; kFitqRows handles GetRows) has a rows impl.
  ASSERT_EQ(impl.size(), static_cast<std::size_t>(de::DecoderId::kCount) - 1U);
  const auto at = std::ranges::find(impl, "llmp.decode.rows.nvfp4.split",
                                    &llmp::execution::Implementation::name);
  ASSERT_NE(at, impl.end());
  const auto& nvfp4_impl = *at;
  for (bool scale : {false, true}) {
    Descriptors d(scale);
    auto call = (*source)->Lower(nvfp4_impl, d.node, d.inputs, d.outputs);
    ASSERT_TRUE(call) << call.error().detail;
    EXPECT_EQ((*call)->launches(), 1U);
    EXPECT_EQ((*call)->scratch_bytes(), 0U);
    EXPECT_LE((*call)->host_bytes(), 2048U);
    EXPECT_EQ(d.inputs[0].desc.format.shape.ne[1], kTableRows);
    EXPECT_EQ(kg::TensorOf(d.inputs[0].parts[0].tensor)->ne[1], kRows);
  }
}
TEST(DecodeSelectedRows, MissingDuplicateGeometryAndUncheckedIdsRefuse) {
  auto source = de::RowsSelectedSource();
  ASSERT_TRUE(source);
  const auto impl = (*source)->Implementations();
  const auto at = std::ranges::find(impl, "llmp.decode.rows.nvfp4.split",
                                    &llmp::execution::Implementation::name);
  ASSERT_NE(at, impl.end());
  const auto& nvfp4_impl = *at;
  for (int bad = 0; bad != 9; ++bad) {
    SCOPED_TRACE(bad);
    Descriptors d(true);
    switch (bad) {
      case 0:
        d.inputs[0].parts.pop_back();
        break;
      case 1:
        d.inputs[0].parts[1].role = Role::kCodes;
        break;
      case 2:
        kg::TensorOf(d.inputs[0].parts[1].tensor)->ne[1] = kRows + 1;
        break;
      case 3:
        d.inputs[0].paged_weight.reset();
        break;
      case 4:
        d.inputs[1].side_rows_component.reset();
        break;
      case 5:
        d.inputs[1].side_rows_component = kWeight.component + 1;
        break;
      case 6:
        d.inputs[0].paged_weight->expert_array = true;
        break;
      case 7:
        d.outputs[0].desc.format.encoding = fmt::Encoding::kF16;
        break;
      case 8:
        kg::TensorOf(d.inputs[0].parts[0].tensor)->nb[1] += 8;
        break;
    }
    EXPECT_FALSE((*source)->Lower(nvfp4_impl, d.node, d.inputs, d.outputs));
  }
}

TEST(DecodeSelectedRows, Nvfp4ImplementationRefusesAffineEncodingAndViceVersa) {
  auto source = de::RowsSelectedSource();
  ASSERT_TRUE(source);
  const auto impl = (*source)->Implementations();
  const auto nvfp4 = std::ranges::find(impl, "llmp.decode.rows.nvfp4.split",
                                       &llmp::execution::Implementation::name);
  ASSERT_NE(nvfp4, impl.end());
  const auto affine = std::ranges::find(impl, "llmp.decode.rows.affine.split",
                                        &llmp::execution::Implementation::name);
  ASSERT_NE(affine, impl.end());

  Descriptors d(false);
  d.inputs[0].desc.format.encoding = fmt::Encoding::kAffine;
  d.inputs[0].desc.format.params = {.bits = 4, .group = 32, .scale = fmt::AffineScale::kBF16};
  // nvfp4 implementation refuses affine weight
  EXPECT_FALSE((*source)->Lower(*nvfp4, d.node, d.inputs, d.outputs));

  Descriptors nvfp4_d(false);
  // affine implementation refuses nvfp4 weight
  EXPECT_FALSE((*source)->Lower(*affine, nvfp4_d.node, nvfp4_d.inputs, nvfp4_d.outputs));
}

TEST(DecodeSelectedRows, AffineSplitRowsLowerSuccessfully) {
  auto source = de::RowsSelectedSource();
  ASSERT_TRUE(source);
  const auto impl = (*source)->Implementations();
  const auto affine = std::ranges::find(impl, "llmp.decode.rows.affine.split",
                                        &llmp::execution::Implementation::name);
  ASSERT_NE(affine, impl.end());

  kg::TensorArena arena(std::move(*kg::TensorArena::Create(8)));
  auto* ctx = arena.context();
  std::array<kg::SelectedOperand, 2> inputs;
  std::array<kg::SelectedOperand, 1> outputs;
  ir::Node node;

  auto& w = inputs[0];
  w.desc.format = {.encoding = fmt::Encoding::kAffine,
                   .params = {.bits = 4, .group = 32, .scale = fmt::AffineScale::kBF16},
                   .layout = fmt::Layout::kSplit,
                   .shape = ir::ShapeOf({kWidth, kTableRows})};
  w.paged_weight = kWeight;
  w.parts = {{Role::kCodes, kg::Ref(ggml_new_tensor_2d(ctx, GGML_TYPE_I8, kWidth / 2, kRows))},
             {Role::kBlockScales, kg::Ref(ggml_new_tensor_2d(ctx, GGML_TYPE_I8, 2, kRows))},
             {Role::kBiases, kg::Ref(ggml_new_tensor_2d(ctx, GGML_TYPE_I8, 2, kRows))}};
  for (std::size_t i = 0; i < w.parts.size(); ++i) {
    kg::TensorArena::Bind(kg::TensorOf(w.parts[i].tensor), 0x100000ULL + i * 0x1000ULL);
  }
  w.tensor = w.parts.front().tensor;

  auto& ids = inputs[1];
  ids.desc.format = ir::Dense(fmt::Encoding::kI32, ir::ShapeOf({kRows}));
  ids.desc.nb = ir::NaturalStrides(ids.desc.format);
  ids.tensor = kg::Ref(ggml_new_tensor_1d(ctx, GGML_TYPE_I32, kRows));
  ids.side_rows_component = kWeight.component;
  kg::TensorArena::Bind(kg::TensorOf(ids.tensor), 0x200000ULL);

  auto& out = outputs[0];
  out.desc.format = ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({kWidth, kRows}));
  out.desc.nb = ir::NaturalStrides(out.desc.format);
  out.tensor = kg::Ref(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kWidth, kRows));
  kg::TensorArena::Bind(kg::TensorOf(out.tensor), 0x300000ULL);

  node.key = ir::Primitive(ir::Op::kGetRows);
  node.nsrc = 2;
  node.nout = 1;

  auto call = (*source)->Lower(*affine, node, inputs, outputs);
  ASSERT_TRUE(call) << call.error().detail;
  EXPECT_EQ((*call)->launches(), 1U);
  EXPECT_EQ((*call)->scratch_bytes(), 0U);
  EXPECT_LE((*call)->host_bytes(), 2048U);
}

TEST(DecodeSelectedRows, MxfpSplitPagedRowsLowerSuccessfully) {
  auto source = de::RowsSelectedSource();
  ASSERT_TRUE(source);
  const auto impl = (*source)->Implementations();

  for (const auto encoding : {fmt::Encoding::kMxfp4, fmt::Encoding::kMxfp8}) {
    const std::string name = encoding == fmt::Encoding::kMxfp4 ? "llmp.decode.rows.mxfp4.split"
                                                               : "llmp.decode.rows.mxfp8.split";
    SCOPED_TRACE(name);
    const auto at = std::ranges::find(impl, name, &llmp::execution::Implementation::name);
    ASSERT_NE(at, impl.end());

    kg::TensorArena arena(std::move(*kg::TensorArena::Create(8)));
    auto* ctx = arena.context();
    std::array<kg::SelectedOperand, 2> inputs;
    std::array<kg::SelectedOperand, 1> outputs;
    ir::Node node;

    auto& w = inputs[0];
    w.desc.format = {.encoding = encoding,
                     .layout = fmt::Layout::kSplit,
                     .shape = ir::ShapeOf({kWidth, kTableRows})};
    w.paged_weight = kWeight;
    const std::int64_t code_bytes = encoding == fmt::Encoding::kMxfp4 ? kWidth / 2 : kWidth;
    w.parts = {
        {Role::kCodes, kg::Ref(ggml_new_tensor_2d(ctx, GGML_TYPE_I8, code_bytes, kRows))},
        {Role::kBlockScales, kg::Ref(ggml_new_tensor_2d(ctx, GGML_TYPE_I8, kWidth / 32, kRows))}};
    for (std::size_t i = 0; i < w.parts.size(); ++i) {
      kg::TensorArena::Bind(kg::TensorOf(w.parts[i].tensor), 0x100000ULL + i * 0x1000ULL);
    }
    w.tensor = w.parts.front().tensor;

    auto& ids = inputs[1];
    ids.desc.format = ir::Dense(fmt::Encoding::kI32, ir::ShapeOf({kRows}));
    ids.desc.nb = ir::NaturalStrides(ids.desc.format);
    ids.tensor = kg::Ref(ggml_new_tensor_1d(ctx, GGML_TYPE_I32, kRows));
    ids.side_rows_component = kWeight.component;
    kg::TensorArena::Bind(kg::TensorOf(ids.tensor), 0x200000ULL);

    auto& out = outputs[0];
    out.desc.format = ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({kWidth, kRows}));
    out.desc.nb = ir::NaturalStrides(out.desc.format);
    out.tensor = kg::Ref(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kWidth, kRows));
    kg::TensorArena::Bind(kg::TensorOf(out.tensor), 0x300000ULL);

    node.key = ir::Primitive(ir::Op::kGetRows);
    node.nsrc = 2;
    node.nout = 1;

    auto call = (*source)->Lower(*at, node, inputs, outputs);
    ASSERT_TRUE(call) << call.error().detail;
    EXPECT_EQ((*call)->launches(), 1U);
  }
}

TEST(DecodeSelectedRows, SharedLoweringRetainsFourthDimensionPartsForEveryDecoder) {
  auto source = de::DecodeResidentSelectedSource().value();
  auto registry = llmp::execution::Registry::Create(source->Implementations()).value();
  for (std::size_t index = 0; index < static_cast<std::size_t>(de::DecoderId::kCount); ++index) {
    const auto decoder = static_cast<de::DecoderId>(index);
    if (decoder == de::DecoderId::kExl3Ring || decoder == de::DecoderId::kFitqRows)
      continue;  // Rows-only decoder (no MatMul).
    SCOPED_TRACE(de::DecoderName(decoder));
    fmt::TensorFormat f{
        .encoding = de::DecoderEncoding(decoder),
        .layout = de::DecoderLayout(decoder),
        .shape = ir::ShapeOf({256, decoder == de::DecoderId::kFitqTiles ? 128ULL : 136ULL, 1, 2})};
    if (f.encoding == fmt::Encoding::kAffine)
      f.params = {.bits = 4, .group = 32, .scale = fmt::AffineScale::kBF16};
    if (f.encoding == fmt::Encoding::kNvfp4) f.params.tensor_scale = true;
    if (f.encoding == fmt::Encoding::kFp8Scaled) f.params = {.block_rows = 128, .block_cols = 128};
    if (f.encoding == fmt::Encoding::kFitqTrellis) {
      f.params = {.fitq_code = fmt::FitqCode::kT4,
                  .fitq_scale = fmt::AffineScale::kF32,
                  .rot_in = 128,
                  .rot_out = 64,
                  .unit_bits = 0x3D23D70AU};
    }
    ir::Builder builder;
    builder.SetOwner(0);
    const auto weight = builder.Weight(f, kWeight);
    const auto x = builder.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({256, 3, 1, 2})));
    const auto y = builder.MatMul(weight, x);
    builder.Output(y);
    auto graph = std::move(builder).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;
    const auto extents = fmt::PartsOf(f).value();
    std::vector<std::pair<std::string, Role>> parts;
    for (const auto& e : extents.parts())
      parts.emplace_back(std::format("part{}", parts.size()), e.role);
    const std::array weights{co::StepWeight{.tensor = weight, .ref = kWeight, .parts = parts}};
    const pl::DeviceFacts device{.device_class = "sm_121",
                                 .arch = 121,
                                 .features = llmp::execution::kBf16Mma | llmp::execution::kDp4a};
    auto plan = pl::Plan(graph->Clone(), registry, device, {});
    ASSERT_TRUE(plan) << plan.error().detail;
    const kn::Addresses addresses{};
    const co::GraphBuildIO io{*graph, graph->inputs(), graph->outputs(), weights};
    auto lowered =
        kg::LowerStep({*plan, io, addresses}, registry, {}, {.selected_source = source.get()});
    ASSERT_TRUE(lowered) << lowered.error().detail;
    ASSERT_EQ(lowered->selected.size(), 1U);
    for (const auto& e : extents.parts()) {
      const auto leaf = std::ranges::find_if(lowered->leaves, [&](const auto& item) {
        return item.primitive == weight &&
               (item.part == e.role ||
                (!item.part && e.role == Role::kData && extents.size() == 1));
      });
      ASSERT_NE(leaf, lowered->leaves.end());
      // Native descriptors expose logical block bytes; decode does not
      // consume GGML MMQ's additional readable row-padding tail.
      EXPECT_EQ(ggml_nbytes(leaf->tensor), leaf->part ? e.readable : e.bytes);
    }
  }
}

TEST(DecodeSelectedRows, CombinedRegistryKeepsNativeShapesAndDecodesBatchedOperands) {
  auto source = de::DecodeResidentSelectedSource().value();
  auto implementations = kg::Implementations();
  auto decoders = source->Implementations();
  implementations.insert(implementations.end(), decoders.begin(), decoders.end());
  auto registry = llmp::execution::Registry::Create(std::move(implementations)).value();
  const pl::DeviceFacts device{
      .device_class = "sm_121", .arch = 121, .features = llmp::execution::kBf16Mma};
  struct Case {
    bool rows;
    std::uint64_t w2, w3, x2, x3;
  };
  constexpr std::array cases{Case{false, 1, 1, 1, 1}, Case{false, 1, 1, 2, 1},
                             Case{false, 2, 1, 4, 1}, Case{false, 1, 2, 1, 2},
                             Case{true, 1, 1, 1, 1},  Case{true, 2, 1, 2, 1},
                             Case{true, 1, 2, 1, 2}};
  for (const auto& c : cases) {
    SCOPED_TRACE(std::format("rows{} w2{} w3{} x2{} x3{}", c.rows, c.w2, c.w3, c.x2, c.x3));
    const auto k = c.rows ? 160U : 256U;
    const fmt::TensorFormat f{.encoding = c.rows ? fmt::Encoding::kQ8_0 : fmt::Encoding::kMxfp8,
                              .layout = c.rows ? fmt::Layout::kGgmlBlocks : fmt::Layout::kSplit,
                              .shape = ir::ShapeOf({k, 136, c.w2, c.w3})};
    ir::Builder builder;
    builder.SetOwner(0);
    const auto w = builder.Weight(f, kWeight);
    const auto x =
        builder.Input(c.rows ? ir::Dense(fmt::Encoding::kI32, ir::ShapeOf({3, c.x2, c.x3}))
                             : ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({k, 3, c.x2, c.x3})));
    builder.Output(c.rows ? builder.GetRows(w, x) : builder.MatMul(w, x));
    auto graph = std::move(builder).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;
    std::vector<std::pair<std::string, Role>> parts;
    const auto extents = fmt::PartsOf(f).value();
    for (const auto& e : extents.parts())
      parts.emplace_back(std::format("part{}", parts.size()), e.role);
    const std::array weights{co::StepWeight{.tensor = w, .ref = kWeight, .parts = parts}};
    auto plan = pl::Plan(graph->Clone(), registry, device, {});
    ASSERT_TRUE(plan) << plan.error().detail;
    ASSERT_EQ(plan->steps.size(), 1U);
    const bool native = c.w2 == 1 && c.w3 == 1 && c.x2 == 1 && c.x3 == 1;
    const auto& chosen = registry.at(plan->steps[0].implementation).name;
    // Since Wave 21B relaxed AcceptsGetRowsExt to K % block_elements == 0 for
    // Q8_0 (k=160 % 32 == 0), batched Q8_0 GetRows is served natively by
    // ggml.get_rows.ext rather than falling back to llmp.decode.rows.q8_0.
    EXPECT_EQ(chosen, native   ? c.rows ? "llmp.qrows.get_rows" : "llmp.mxfp8.mul_mat_vec"
                      : c.rows ? "ggml.get_rows.ext"
                               : "llmp.decode.vector.mxfp8.split");
    const kn::Addresses addresses{};
    auto lowered = kg::LowerStep(
        {*plan, co::GraphBuildIO{*graph, graph->inputs(), graph->outputs(), weights}, addresses},
        registry, {}, {.selected_source = source.get()});
    ASSERT_TRUE(lowered) << lowered.error().detail;
    EXPECT_EQ(lowered->selected.size(), (native || c.rows) ? 0U : 1U);
  }
}

TEST(DecodeSelectedRows, SharedLoweringCarriesEveryMultipartExpertLayout) {
  auto source = de::DecodeResidentSelectedSource().value();
  auto implementations = kg::Implementations();
  auto decoders = source->Implementations();
  implementations.insert(implementations.end(), decoders.begin(), decoders.end());
  auto registry = llmp::execution::Registry::Create(std::move(implementations)).value();
  const ir::WeightRef ref{.stage = 0, .component = 7, .role = 0, .expert_array = true};
  for (const auto decoder :
       {de::DecoderId::kNvfp4Split, de::DecoderId::kNvfp4Atoms, de::DecoderId::kNvfp4Interleaved,
        de::DecoderId::kNvfp4GgmlBlocks, de::DecoderId::kMxfp8Split, de::DecoderId::kMxfp8Atoms,
        de::DecoderId::kMxfp4Split, de::DecoderId::kMxfp4Atoms, de::DecoderId::kAffineSplit,
        de::DecoderId::kFp8ScaledSplit}) {
    SCOPED_TRACE(de::DecoderName(decoder));
    fmt::TensorFormat f{.encoding = de::DecoderEncoding(decoder),
                        .layout = de::DecoderLayout(decoder),
                        .shape = ir::ShapeOf({256, 136, 4})};
    if (f.encoding == fmt::Encoding::kAffine)
      f.params = {.bits = 4, .group = 32, .scale = fmt::AffineScale::kBF16};
    if (f.encoding == fmt::Encoding::kNvfp4) f.params.tensor_scale = true;
    if (f.encoding == fmt::Encoding::kFp8Scaled) f.params = {.block_rows = 128, .block_cols = 128};
    // Explicit degenerate fourth dimension is a valid MatMulId expert array.
    f.shape.rank = 4;
    ir::Builder builder;
    builder.SetOwner(0);
    const auto weight = builder.Weight(f, ref);
    const auto x = builder.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({256, 1, 3})));
    const auto ids = builder.Input(ir::Dense(fmt::Encoding::kI32, ir::ShapeOf({2, 3})));
    const auto y = builder.MatMulId(weight, x, ids);
    builder.Output(y);
    auto graph = std::move(builder).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;
    auto one = f;
    one.shape = ir::ShapeOf({256, 136});
    const auto extents = fmt::PartsOf(one).value();
    std::vector<std::pair<std::string, Role>> parts;
    for (const auto& e : extents.parts())
      parts.emplace_back(std::format("part{}", parts.size()), e.role);
    co::StepGraph step{
        .graph = std::move(*graph),
        .inputs = {{.tensor = x, .kind = co::InputKind::kFeatures, .component = ref.component},
                   {.tensor = ids, .kind = co::InputKind::kFeatures, .component = ref.component}},
        .weights = {{.tensor = weight, .ref = ref, .parts = parts}},
        .state = {},
        .logits = {},
    };
    const pl::StepShape shape{.stage = 0,
                              .phase = pl::Phase::kDecode,
                              .segments = {{.slot = 0, .rows = 3, .outputs = 3}},
                              .read_align = 256};
    const pl::DeviceFacts device{
        .device_class = "sm_121", .arch = 121, .features = llmp::execution::kBf16Mma};
    auto plan = pl::Plan(step.graph.Clone(), registry, device, {});
    ASSERT_TRUE(plan) << plan.error().detail;
    kn::Addresses addresses{};
    addresses.expert_part = [one, parts, extents](
                                std::uint16_t stage,
                                std::string_view name) -> std::optional<kn::ExpertPartBinding> {
      if (stage != 0) return {};
      for (std::size_t i = 0; i < parts.size(); ++i)
        if (parts[i].first == name) {
          const auto& e = extents[i];
          const auto pitch = (e.readable + 255) / 256 * 256;
          return kn::ExpertPartBinding{.address = 0x10000000ULL + i * 0x100000,
                                       .bytes = 3 * pitch + e.readable,
                                       .pitch = pitch,
                                       .format = one,
                                       .role = e.role};
        }
      return {};
    };
    auto lowered = kg::LowerStep({*plan, step, shape, addresses}, registry, {},
                                 {.selected_source = source.get()});
    ASSERT_TRUE(lowered) << lowered.error().detail;
    const bool selected_owner =
        !plan->steps.empty() && source->Owns(registry.at(plan->steps[0].implementation).name);
    ASSERT_EQ(lowered->selected.size(), selected_owner ? 1U : 0U);
    for (const auto& e : extents.parts())
      EXPECT_TRUE(std::ranges::any_of(lowered->leaves, [&](const auto& leaf) {
        return leaf.primitive == weight && leaf.part == e.role;
      }));
  }
}

TEST(DecodeSelectedRows, NativeDecoderCompetitorsRefuseUnsupportedPhysicalFacts) {
  auto registry = llmp::execution::Registry::Create(kg::Implementations()).value();
  for (const bool nvfp4 : {false, true}) {
    const fmt::TensorFormat f{
        .encoding = nvfp4 ? fmt::Encoding::kNvfp4 : fmt::Encoding::kQ8_0,
        .params = {.tensor_scale = nvfp4},
        .layout = nvfp4 ? fmt::Layout::kRowInterleaved : fmt::Layout::kGgmlBlocks,
        .shape = ir::ShapeOf({160, 136})};
    std::array<llmp::execution::OperandFormat, 3> operands{};
    const std::array formats{f, ir::Dense(fmt::Encoding::kI32, ir::ShapeOf({3})),
                             ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({160, 3}))};
    for (std::size_t i = 0; i < operands.size(); ++i)
      operands[i] = {
          .operand = i == 2 ? llmp::execution::kOutputOperand : static_cast<std::uint8_t>(i),
          .encoding = formats[i].encoding,
          .layout = formats[i].layout,
          .params = formats[i].params,
          .ne = formats[i].shape.ne,
          .memory = llmp::execution::OperandMemory{.nb = ir::NaturalStrides(formats[i]),
                                                   .root_alignment = 256}};
    const auto name = nvfp4 ? "llmp.nvfp4.get_rows" : "llmp.qrows.get_rows";
    const auto native = registry.Find(name).value();
    llmp::execution::CapabilityQuery query{.op = ir::Primitive(ir::Op::kGetRows),
                                           .operands = operands,
                                           .rows = 3,
                                           .k = 160,
                                           .n = 136,
                                           .arch = 121};
    ASSERT_TRUE(std::ranges::contains(llmp::execution::Candidates(registry, query), native));
    const auto original = operands;
    for (int bad = 0; bad != 9; ++bad) {
      SCOPED_TRACE(std::format("{} mutation{}", name, bad));
      switch (bad) {
        case 0:
          operands[0].ne[2] = 2;
          break;
        case 1:
          operands[0].ne[3] = 2;
          break;
        case 2:
          operands[1].ne[1] = 2;
          break;
        case 3:
          operands[2].encoding = fmt::Encoding::kBF16;
          break;
        case 4:
          operands[1].memory->nb[0] = 8;
          break;
        case 5:
          operands[2].memory->nb[1] += 4;
          break;
        case 6:
          operands[1].memory->view_offset = 2;
          break;
        case 7:
          operands[2].memory->view_offset = 2;
          break;
        case 8:
          if (nvfp4)
            operands[0].memory->is_view = true;
          else
            operands[0].memory->nb[1] += 2;
          break;
      }
      EXPECT_FALSE(std::ranges::contains(llmp::execution::Candidates(registry, query), native));
      operands = original;
    }
  }
  std::array<llmp::execution::OperandFormat, 3> operands{};
  const std::array formats{fmt::TensorFormat{.encoding = fmt::Encoding::kMxfp8,
                                             .layout = fmt::Layout::kSplit,
                                             .shape = ir::ShapeOf({256, 136})},
                           ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({256, 3})),
                           ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({136, 3}))};
  for (std::size_t i = 0; i < operands.size(); ++i)
    operands[i] = {
        .operand = i == 2 ? llmp::execution::kOutputOperand : static_cast<std::uint8_t>(i),
        .encoding = formats[i].encoding,
        .layout = formats[i].layout,
        .ne = formats[i].shape.ne,
        .memory = llmp::execution::OperandMemory{.nb = ir::NaturalStrides(formats[i]),
                                                 .root_alignment = 256}};
  const auto native = registry.Find("llmp.mxfp8.mul_mat_vec").value();
  llmp::execution::CapabilityQuery query{.op = ir::Primitive(ir::Op::kMatMul),
                                         .operands = operands,
                                         .rows = 3,
                                         .k = 256,
                                         .n = 136,
                                         .arch = 121};
  ASSERT_TRUE(std::ranges::contains(llmp::execution::Candidates(registry, query), native));
  const auto original = operands;
  for (int bad = 0; bad != 8; ++bad) {
    SCOPED_TRACE(std::format("MXFP8 mutation{}", bad));
    switch (bad) {
      case 0:
        operands[0].ne[2] = 2;
        break;
      case 1:
        operands[1].ne[3] = 2;
        break;
      case 2:
        operands[1].memory->nb[0] = 8;
        break;
      case 3:
        operands[1].memory->nb[1] += 4;
        break;
      case 4:
        operands[1].memory->view_offset = 4;
        break;
      case 5:
        operands[2].encoding = fmt::Encoding::kBF16;
        break;
      case 6:
        operands[2].memory->nb[1] += 4;
        break;
      case 7:
        operands[0].memory->is_view = true;
        break;
    }
    EXPECT_FALSE(std::ranges::contains(llmp::execution::Candidates(registry, query), native));
    operands = original;
  }
  operands[1].memory->nb[1] += 16;  // The native vector accepts pitched input rows.
  EXPECT_TRUE(std::ranges::contains(llmp::execution::Candidates(registry, query), native));
}

TEST(DecodeSelectedRows, Mxfp8ChangedLayoutVersionRetiresItsHistoricalRank) {
  namespace ex = llmp::execution;
  const auto registry = ex::Registry::Create(kg::Implementations(), kg::MeasuredRanks()).value();
  const std::array operands{ex::OperandFormat{.operand = 0,
                                              .encoding = fmt::Encoding::kMxfp8,
                                              .layout = fmt::Layout::kSplit,
                                              .ne = {2560, 10240, 1, 1}},
                            ex::OperandFormat{.operand = 1,
                                              .encoding = fmt::Encoding::kF32,
                                              .layout = fmt::Layout::kDense,
                                              .ne = {2560, 1, 1, 1}},
                            ex::OperandFormat{.operand = ex::kOutputOperand,
                                              .encoding = fmt::Encoding::kF32,
                                              .layout = fmt::Layout::kDense,
                                              .ne = {10240, 1, 1, 1}}};
  const ex::CapabilityQuery q{.op = ir::Primitive(ir::Op::kMatMul),
                              .operands = operands,
                              .rows = 1,
                              .k = 2560,
                              .n = 10240,
                              .arch = 121,
                              .device_class = "sm_121",
                              .device_model = "NVIDIA GB10",
                              .multiprocessors = 48};
  const auto& native = registry.at(*registry.Find("llmp.mxfp8.mul_mat_vec"));
  EXPECT_EQ(native.version, 3U);
  EXPECT_FALSE(ex::DeviceRank(q, native.name, registry.ranks().records, 2));
  EXPECT_FALSE(ex::DeviceRank(q, native.name, registry.ranks().records, native.version));
  EXPECT_EQ(registry.at(ex::Candidates(registry, q).front()).name, native.name);
}

TEST(DecodeSelectedRows, Mxfp8SchedulesSelectByWorkloadAndRemainExplicitInPlanIdentity) {
  namespace ex = llmp::execution;
  const auto registry = ex::Registry::Create(kg::Implementations()).value();
  const std::array operands{
      ex::OperandFormat{
          .operand = 0, .encoding = fmt::Encoding::kMxfp8, .layout = fmt::Layout::kSplit},
      ex::OperandFormat{
          .operand = 1, .encoding = fmt::Encoding::kF32, .layout = fmt::Layout::kDense},
      ex::OperandFormat{.operand = ex::kOutputOperand,
                        .encoding = fmt::Encoding::kF32,
                        .layout = fmt::Layout::kDense}};
  ex::CapabilityQuery query{.op = ir::Primitive(ir::Op::kMatMul),
                            .operands = operands,
                            .rows = 3,
                            .k = 640,
                            .n = 193,
                            .arch = 121,
                            .features = ex::FeaturesForArch(121),
                            .multiprocessors = 48};
  const auto chosen = [&] { return registry.at(ex::Candidates(registry, query).front()).name; };
  for (const auto k : {32U, 640U, 2560U, 6144U}) {
    query.k = k;
    for (const auto n : {193U, 512U, 640U, 768U}) {
      query.n = n;
      EXPECT_EQ(chosen(), "llmp.mxfp8.mul_mat_vec.r2_w4");
    }
    query.n = 192;
    EXPECT_EQ(chosen(), "llmp.mxfp8.mul_mat_vec.r1_w4");
    query.n = 769;
    EXPECT_EQ(chosen(), "llmp.mxfp8.mul_mat_vec");
  }
  query.n = 640;
  for (const auto rows : {1U, 2U, 6U, 8U, 9U, 16U}) {
    query.rows = rows;
    EXPECT_EQ(chosen(), "llmp.mxfp8.mul_mat_vec");
  }
  for (const auto rows : {5U, 7U}) {
    query.rows = rows;
    EXPECT_EQ(chosen(), "llmp.mxfp8.mul_mat_vec.r4_w4");
  }
  query.multiprocessors = 0;
  EXPECT_EQ(chosen(), "llmp.mxfp8.mul_mat_vec");
  query.multiprocessors = 48;
  query.arch = 86;
  query.features = ex::FeaturesForArch(86);
  if (!ex::Candidates(registry, query).empty()) EXPECT_EQ(chosen(), "llmp.mxfp8.mul_mat_vec");
  query.arch = 121;
  query.features = ex::FeaturesForArch(121);
  // Eligibility is independent of priority: an explicit measured row selects
  // a valid schedule outside its automatic preference class.
  query.n = 4097;
  const std::array measured{ex::MeasuredRank{"llmp.mxfp8.mul_mat_vec.r1_w4", 1}};
  query.measured = measured;
  ASSERT_EQ(chosen(), measured[0].implementation);
  std::array choices{ex::Choice{query.op, chosen()}};
  const auto alternate = ex::Plan::Build(registry, choices).value();
  choices[0].implementation = "llmp.mxfp8.mul_mat_vec";
  const auto original = ex::Plan::Build(registry, choices).value();
  EXPECT_NE(original.identity(), alternate.identity());
  EXPECT_EQ(ex::Resolve(registry, alternate)->at(0).name, measured[0].implementation);
  // Every schedule inherits block-size and signed grid rounding bounds.
  query.k = 33;
  EXPECT_TRUE(ex::Candidates(registry, query).empty());
  query.k = 640;
  query.n = static_cast<std::uint64_t>(INT32_MAX) - 2;
  EXPECT_TRUE(ex::Candidates(registry, query).empty());
}

TEST(DecodeSelectedRows, CombinedRegistryPreservesOptionalExpertTensorScales) {
  auto source = de::DecodeResidentSelectedSource().value();
  auto implementations = kg::Implementations();
  auto decoders = source->Implementations();
  implementations.insert(implementations.end(), decoders.begin(), decoders.end());
  auto registry = llmp::execution::Registry::Create(std::move(implementations)).value();
  const ir::WeightRef ref{.stage = 0, .component = 7, .role = 0, .expert_array = true};
  for (const bool scale : {false, true}) {
    for (const std::uint8_t stacked : {std::uint8_t{1}, std::uint8_t{2}}) {
      SCOPED_TRACE(std::format("scale{} stacked{}", scale, stacked));
      const fmt::TensorFormat f{.encoding = fmt::Encoding::kNvfp4,
                                .params = {.tensor_scale = scale},
                                .layout = fmt::Layout::kGgmlNvfp4Blocks,
                                .stacked = stacked,
                                .shape = ir::ShapeOf({256, 136, 4})};
      auto one = f;
      one.shape = ir::ShapeOf({256, 136});
      const auto extents = fmt::PartsOf(one).value();
      std::vector<std::pair<std::string, Role>> parts;
      for (const auto& e : extents.parts())
        parts.emplace_back(std::format("part{}", parts.size()), e.role);
      ir::Builder builder;
      builder.SetOwner(0);
      const auto w = builder.Weight(f, ref);
      const auto x = builder.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({256, 1, 3})));
      const auto ids = builder.Input(ir::Dense(fmt::Encoding::kI32, ir::ShapeOf({2, 3})));
      builder.Output(builder.MatMulId(w, x, ids));
      auto graph = std::move(builder).Finish();
      ASSERT_TRUE(graph) << graph.error().detail;
      co::StepGraph step{
          .graph = std::move(*graph),
          .inputs = {{.tensor = x, .kind = co::InputKind::kFeatures, .component = ref.component},
                     {.tensor = ids, .kind = co::InputKind::kFeatures, .component = ref.component}},
          .weights = {{.tensor = w, .ref = ref, .parts = parts}},
          .state = {},
          .logits = {},
      };
      const pl::StepShape shape{.stage = 0,
                                .phase = pl::Phase::kDecode,
                                .segments = {{.slot = 0, .rows = 3, .outputs = 3}},
                                .read_align = 256};
      auto plan = pl::Plan(
          step.graph.Clone(), registry,
          {.device_class = "sm_121", .arch = 121, .features = llmp::execution::kBf16Mma}, {});
      ASSERT_TRUE(plan) << plan.error().detail;
      ASSERT_EQ(plan->steps.size(), 1U);
      EXPECT_EQ(registry.at(plan->steps[0].implementation).name,
                scale ? "llmp.decode.grouped.nvfp4.ggml_nvfp4_blocks" : "ggml.mul_mat_id.nvfp4");
      kn::Addresses addresses{};
      addresses.expert_part = [one, parts, extents](
                                  std::uint16_t,
                                  std::string_view name) -> std::optional<kn::ExpertPartBinding> {
        for (std::size_t i = 0; i < parts.size(); ++i)
          if (parts[i].first == name) {
            const auto& e = extents[i];
            const auto pitch = (e.readable + 255) / 256 * 256;
            return kn::ExpertPartBinding{.address = 0x10000000ULL + i * 0x100000,
                                         .bytes = 3 * pitch + e.readable,
                                         .pitch = pitch,
                                         .format = one,
                                         .role = e.role};
          }
        return {};
      };
      kg::DeviceChoices choices;
      choices.quant =
          [](const ggml_tensor*) -> std::expected<kg::QuantMulMatPath, kg::KernelFailure> {
        return kg::QuantMulMatPath::kTile;
      };
      // The unscaled GGML path consumes the same padded expert slab as the
      // selected path. Bind its physical stride explicitly.
      const auto data = addresses.expert_part(ref.stage, parts.front().first).value();
      auto lowered = kg::LowerStep(
          {*plan, step, shape, addresses}, registry, choices,
          {.selected_source = source.get(),
           .expert_stride = [pitch = data.pitch](const ir::WeightRef&) { return pitch; }});
      ASSERT_TRUE(lowered) << lowered.error().detail;
      EXPECT_EQ(lowered->selected.size(), scale ? 1U : 0U);
    }
  }
}

TEST(DecodeSelectedRows, RowInterleavedScalesAndStacksSelectAndLowerTheirActualParts) {
  auto source = de::DecodeResidentSelectedSource().value();
  auto implementations = kg::Implementations();
  auto decoders = source->Implementations();
  implementations.insert(implementations.end(), decoders.begin(), decoders.end());
  auto registry = llmp::execution::Registry::Create(std::move(implementations)).value();
  const pl::DeviceFacts device{
      .device_class = "sm_121", .arch = 121, .features = llmp::execution::kBf16Mma};
  for (const bool scale : {false, true}) {
    for (const std::uint8_t stacked : {std::uint8_t{1}, std::uint8_t{2}}) {
      for (const std::uint64_t batches : {1U, 2U}) {
        for (const bool rows : {false, true}) {
          SCOPED_TRACE(
              std::format("scale{} stacks{} batches{} rows{}", scale, stacked, batches, rows));
          const fmt::TensorFormat f{.encoding = fmt::Encoding::kNvfp4,
                                    .params = {.tensor_scale = scale},
                                    .layout = fmt::Layout::kRowInterleaved,
                                    .stacked = stacked,
                                    .shape = ir::ShapeOf({256, 136, batches})};
          const auto extents = fmt::PartsOf(f).value();
          ir::Builder builder;
          builder.SetOwner(0);
          const auto weight = builder.Weight(f, kWeight);
          const auto x =
              builder.Input(rows ? ir::Dense(fmt::Encoding::kI32, ir::ShapeOf({3, batches}))
                                 : ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({256, 3, batches})));
          builder.Output(rows ? builder.GetRows(weight, x) : builder.MatMul(weight, x));
          auto graph = std::move(builder).Finish();
          ASSERT_TRUE(graph) << graph.error().detail;
          std::vector<std::pair<std::string, Role>> parts;
          for (const auto& e : extents.parts())
            parts.emplace_back(std::format("part{}", parts.size()), e.role);
          const std::array weights{
              co::StepWeight{.tensor = weight, .ref = kWeight, .parts = parts}};
          auto plan = pl::Plan(graph->Clone(), registry, device, {});
          ASSERT_TRUE(plan) << plan.error().detail;
          ASSERT_EQ(plan->steps.size(), 1U);
          const auto& chosen = registry.at(plan->steps[0].implementation).name;
          const bool native = rows && scale && stacked == 1 && batches == 1;
          if (native)
            EXPECT_EQ(chosen, "llmp.nvfp4.get_rows");
          else
            EXPECT_TRUE(chosen.starts_with(rows ? "llmp.decode.rows.nvfp4.row_interleaved"
                                                : "llmp.decode.vector.nvfp4.row_interleaved"))
                << chosen;
          const kn::Addresses addresses{};
          auto lowered = kg::LowerStep(
              {*plan, co::GraphBuildIO{*graph, graph->inputs(), graph->outputs(), weights},
               addresses},
              registry, {}, {.selected_source = source.get()});
          ASSERT_TRUE(lowered) << lowered.error().detail;
          EXPECT_EQ(lowered->selected.size(), native ? 0U : 1U);
          std::size_t weight_parts = 0;
          for (const auto& leaf : lowered->leaves) {
            if (leaf.primitive != weight) continue;
            ++weight_parts;
            ASSERT_TRUE(leaf.part);
            const auto extent = extents.Find(*leaf.part);
            ASSERT_TRUE(extent);
            EXPECT_EQ(ggml_nbytes(leaf.tensor), extent->readable);
          }
          EXPECT_EQ(weight_parts, extents.size());
        }
      }
    }
  }
}

TEST(DecodeSelectedRows, LoweringRequiresTheDirectSideInputAndPagedComponent) {
  auto source = de::RowsSelectedSource();
  ASSERT_TRUE(source);
  auto implementations = kg::Implementations();
  const auto native = (*source)->Implementations();
  implementations.insert(implementations.end(), native.begin(), native.end());
  auto registry = llmp::execution::Registry::Create(implementations);
  ASSERT_TRUE(registry) << registry.error().detail;
  const auto& ext = *registry->at(*registry->Find("ggml.get_rows.ext")).capability;
  ASSERT_NE(ext.rung_for, nullptr);
  std::array rung_operands{
      llmp::execution::OperandFormat{.operand = 0, .encoding = fmt::Encoding::kI32}};
  llmp::execution::CapabilityQuery rung_query{.operands = rung_operands};
  for (const auto encoding :
       {fmt::Encoding::kI32, fmt::Encoding::kF32, fmt::Encoding::kF16, fmt::Encoding::kBF16}) {
    rung_operands[0].encoding = encoding;
    EXPECT_EQ(ext.rung_for(rung_query), llmp::execution::Rung::kNative);
  }
  rung_operands[0].encoding = fmt::Encoding::kQ8_0;
  EXPECT_EQ(ext.rung_for(rung_query), llmp::execution::Rung::kOnChipDecode);
  const pl::DeviceFacts mixed_device{.device_class = "sm_121", .arch = 121};
  const pl::Policy policy;
  const pl::SelectionView view(*registry, mixed_device, policy, false, false);
  for (const auto encoding : {fmt::Encoding::kQ8_0, fmt::Encoding::kIQ4_NL, fmt::Encoding::kI32}) {
    for (const auto width : {32U, 256U}) {
      SCOPED_TRACE(width);
      ir::Builder builder;
      auto format = ir::Dense(encoding, ir::ShapeOf({width, kTableRows}));
      if (encoding == fmt::Encoding::kQ8_0 || encoding == fmt::Encoding::kIQ4_NL) {
        format.layout = fmt::Layout::kGgmlBlocks;
      }
      const auto weight = builder.Weight(format, kWeight);
      const auto ids = builder.Input(ir::Dense(fmt::Encoding::kI32, ir::ShapeOf({kRows})));
      const auto rows = builder.GetRows(weight, ids);
      builder.Output(rows);
      auto graph = std::move(builder).Finish();
      ASSERT_TRUE(graph) << graph.error().detail;
      const auto candidates = view.Candidates(*graph, graph->node(graph->producer(rows)));
      EXPECT_EQ(
          std::ranges::any_of(candidates,
                              [&](auto i) { return registry->at(i).name == "ggml.get_rows.ext"; }),
          encoding != fmt::Encoding::kIQ4_NL || width == 256);
    }
  }
  for (const auto encoding :
       {fmt::Encoding::kNvfp4, fmt::Encoding::kMxfp8, fmt::Encoding::kFp8Scaled}) {
    for (int bad = 0; bad != 4; ++bad) {
      SCOPED_TRACE(bad);
      ir::Builder builder;
      auto format = Format(encoding == fmt::Encoding::kNvfp4);
      format.encoding = encoding;
      if (encoding == fmt::Encoding::kFp8Scaled) {
        format.params = {.block_rows = 1, .block_cols = 32};
      }
      const auto weight = builder.Weight(format, kWeight);
      const auto ids = builder.Input(ir::Dense(fmt::Encoding::kI32, ir::ShapeOf({kRows})));
      const auto output = builder.GetRows(weight, ids);
      builder.Output(output);
      auto graph = std::move(builder).Finish();
      ASSERT_TRUE(graph) << graph.error().detail;
      co::StepGraph step{
          .graph = std::move(*graph),
          .inputs = {{.tensor = ids,
                      .kind = bad == 1 ? co::InputKind::kTokens : co::InputKind::kSideRows,
                      .component =
                          static_cast<std::uint16_t>(kWeight.component + (bad == 2 ? 1 : 0))}},
          .weights = {{.tensor = weight,
                       .ref = kWeight,
                       .parts = {{"codes", Role::kCodes},
                                 {"scales", Role::kBlockScales},
                                 {"scale", Role::kTensorScale}}}},
          .state = {},
          .logits = output};
      if (encoding != fmt::Encoding::kNvfp4) step.weights[0].parts.pop_back();
      const pl::DeviceFacts device{.device_class = "sm_121", .arch = 121};
      auto plan = pl::Plan(step.graph.Clone(), *registry, device, {});
      ASSERT_TRUE(plan) << plan.error().detail;
      ASSERT_EQ(plan->steps.size(), 1U);
      EXPECT_EQ(registry->at(plan->steps.front().implementation).name,
                encoding == fmt::Encoding::kNvfp4
                    ? "llmp.decode.rows.nvfp4.split"
                    : (encoding == fmt::Encoding::kMxfp8 ? "llmp.decode.rows.mxfp8.split"
                                                         : "llmp.decode.rows.fp8_scaled.split"));
      const auto shape = Shape();
      const kn::Addresses addresses{
          .weight = {},
          .weight_rows = [bad](const ir::WeightRef& ref) -> std::uint64_t {
            return bad != 3 && ref == kWeight ? kRows : 0;
          },
          .state = {},
          .save = {}};
      auto lowered = kg::LowerStep({*plan, step, shape, addresses, kContext}, *registry, {},
                                   {.selected_source = source->get()});
      if (bad == 0 || bad == 3) {
        ASSERT_TRUE(lowered) << lowered.error().detail;
        ASSERT_EQ(lowered->selected.size(), 1U);
        ASSERT_EQ(lowered->inputs.size(), 1U);
        EXPECT_EQ(lowered->inputs[0].kind, kn::InputKind::kSideRows);
        EXPECT_EQ(lowered->inputs[0].component, kWeight.component);
      } else {
        ASSERT_FALSE(lowered);
        EXPECT_EQ(lowered.error().detail,
                  "selected rows require a complete split table and its checked side-row input");
      }
    }
  }
}

// Bind's address validation queues nothing; these deliberately invalid
// bindings must refuse before touching the launch implementation.
TEST(DecodeSelectedRows, MisalignedOverlappingAndChangedPhysicalBindingsRefuse) {
  class RefusalLaunch final : public kg::SelectedLaunch {
   public:
    explicit RefusalLaunch(const kg::SelectedSource* owner) : kg::SelectedLaunch(owner, {}) {}
    bool faulted() const override { return false; }
  };
  auto source = de::RowsSelectedSource();
  ASSERT_TRUE(source);
  const auto impl = (*source)->Implementations();
  const auto at = std::ranges::find(impl, "llmp.decode.rows.nvfp4.split",
                                    &llmp::execution::Implementation::name);
  ASSERT_NE(at, impl.end());
  const auto& nvfp4_impl = *at;
  RefusalLaunch launch(source->get());
  EXPECT_FALSE(launch.capturable());
  for (int bad = 0; bad != 7; ++bad) {
    SCOPED_TRACE(bad);
    Descriptors d(true);
    auto call = (*source)->Lower(nvfp4_impl, d.node, d.inputs, d.outputs);
    ASSERT_TRUE(call);
    std::array<ggml_tensor*, 5> tensors{
        kg::TensorOf(d.inputs[0].parts[0].tensor), kg::TensorOf(d.inputs[0].parts[1].tensor),
        kg::TensorOf(d.inputs[0].parts[2].tensor), kg::TensorOf(d.inputs[1].tensor),
        kg::TensorOf(d.outputs[0].tensor)};
    for (std::size_t i = 0; i != tensors.size(); ++i)
      tensors[i]->data = reinterpret_cast<void*>(0x100000ULL + i * 0x10000ULL);
    if (bad < 5) {
      tensors[static_cast<std::size_t>(bad)]->data =
          reinterpret_cast<void*>(0x100001ULL + static_cast<unsigned>(bad) * 0x10000ULL);
      // Byte block scales have no alignment requirement; exercise their overlap.
      if (bad == 1) tensors[1]->data = tensors[0]->data;
    } else if (bad == 5) {
      tensors[4]->data = tensors[3]->data;
    } else {
      tensors[1]->ne[1] += 1;
    }
    EXPECT_FALSE((*call)->Bind(nvfp4_impl, launch, {}));
  }
}

// This test source only supplies a three-node generic IR step. The production
// runner supplies every physical row slot, checked ID remap and launch.
class RowsSource final : public en::StepSource {
 public:
  explicit RowsSource(kg::GgmlBackend& backend) : backend_(backend) {}
  pl::PlanKey KeyBase() const override { return {}; }
  std::expected<std::unique_ptr<kn::StepProgram>, std::string> Build(
      const pl::StepShape& shape, const kn::Addresses& addresses) override {
    if (shape != Shape() || shape.rows() != kRows)
      return std::unexpected("synthetic row shape differs");
    ir::Builder b;
    const auto weight = b.Weight(Format(), kWeight);
    const auto ids = b.Input(ir::Dense(fmt::Encoding::kI32, ir::ShapeOf({kRows})));
    const auto output = b.GetRows(weight, ids);
    b.Output(output);
    auto graph = std::move(b).Finish();
    if (!graph) return std::unexpected(graph.error().detail);
    co::StepGraph step{.graph = std::move(*graph),
                       .inputs = {{.tensor = ids,
                                   .kind = co::InputKind::kSideRows,
                                   .component = kWeight.component}},
                       .weights = {{.tensor = weight,
                                    .ref = kWeight,
                                    .parts = {{"codes", Role::kCodes},
                                              {"scales", Role::kBlockScales},
                                              {"scale", Role::kTensorScale}}}},
                       .state = {},
                       .logits = output};
    const auto backend = backend_.Backend();
    auto plan = pl::Plan(step.graph.Clone(), *backend.registry, backend.device, {},
                         {.capturable = true,
                          .staged = std::vector{ids},
                          .on_stream = backend.on_stream,
                          .written = backend.written,
                          .within = backend.within,
                          .shape = &shape});
    if (!plan) return std::unexpected(plan.error().detail);
    if (step.graph.tensor_count() != 3 || plan->graph.tensor_count() != 3 ||
        step.graph.nodes().size() != 3 || plan->graph.nodes().size() != 3 ||
        plan->steps.size() != 1 ||
        backend.registry->at(plan->steps[0].implementation).name != "llmp.decode.rows.nvfp4.split")
      return std::unexpected(std::format(
          "synthetic row plan escaped its paid one-operation domain: tensors {}/{}, nodes {}/{}, "
          "steps {}, first {}",
          step.graph.tensor_count(), plan->graph.tensor_count(), step.graph.nodes().size(),
          plan->graph.nodes().size(), plan->steps.size(),
          plan->steps.empty() ? std::string_view{"none"}
                              : backend.registry->at(plan->steps.front().implementation).name));
    ++builds;
    return backend_.Lower({*plan, step, shape, addresses, kContext});
  }
  std::size_t builds = 0;

 private:
  kg::GgmlBackend& backend_;
};

struct Lifetime {
  en::PagedNode node{{.compute_streams = 1, .slots = 1, .slot_bytes = en::kPagedExtent}};
  std::shared_ptr<en::ExecutionMetadataAllowance> payment;
  std::shared_ptr<const kg::SelectedSource> selected;
  std::unique_ptr<kg::GgmlBackend> backend;
  kg::SelectedWorkspace selected_state{};
  std::unique_ptr<en::ModelRunner> runner;
  std::vector<en::PagedModel*> entered;
  std::filesystem::path root;
  bool opened = false;
};
struct Retire {
  void operator()(Lifetime* life) const {
    if (!life) return;
    if (life->opened) {
      const auto retired = life->node.TearDown(life->entered);
      EXPECT_TRUE(retired) << (retired ? "" : retired.error());
      if (!retired) return;  // retain every borrower and source until process exit
    }
    if (!life->root.empty()) {
      std::error_code error;
      std::filesystem::remove_all(life->root, error);
      EXPECT_FALSE(error) << error.message();
    }
    delete life;
  }
};
using Owner = std::unique_ptr<Lifetime, Retire>;

// A small independent exact decoder oracle: code1=+0.5, code2=+1,
// E4M3 scales encode row+1 and twice that value; global scale=2. Every
// source row and scale block is distinct, and all oracle products are exact.
float Expected(std::int32_t id, std::size_t column) {
  const float code = ((static_cast<std::size_t>(id) + column) % 2 == 0) ? 0.5F : 1.F;
  return code * static_cast<float>(id + 1) * (column < 16 ? 1.F : 2.F) * 2.F;
}
std::filesystem::path MakeArtifact(const std::filesystem::path& root) {
  ts::V1Plan plan;
  plan.spec = R"({"pipeline":"llm","stages":[],"version":1})"
              "\n";
  const std::array roles{Role::kCodes, Role::kBlockScales, Role::kTensorScale};
  const std::array names{"codes", "scales", "scale"};
  for (std::size_t i = 0; i != roles.size(); ++i)
    plan.groups.push_back(
        {.kind = llmp::artifact::GroupKind::kGlobal,
         .resources = {{.name = names[i], .format = Format(), .part = roles[i], .rows = i < 2}},
         .new_shard = i != 0});
  auto files = ts::Render(plan);
  // Each part is the only resource at offset0 of its own shard/group.
  // Update the corresponding chunk identity after filling its actual bytes.
  EXPECT_EQ(files.shards.size(), 3U);
  for (std::size_t p = 0; p != 3; ++p) {
    auto& shard = files.shards[p];
    std::uint64_t header = 0;
    std::memcpy(&header, shard.data(), sizeof(header));
    const auto offset = header + 8;
    if (p == 0) {
      for (std::size_t row = 0; row != kTableRows; ++row)
        for (std::size_t col = 0; col != kWidth; col += 2)
          shard[offset + row * (kWidth / 2) + col / 2] =
              static_cast<char>(row % 2 == 0 ? 0x21 : 0x12);
    } else if (p == 1) {
      constexpr std::array<unsigned, kTableRows> scales{0x38, 0x40, 0x44, 0x48, 0x4a,
                                                        0x4c, 0x4e, 0x50, 0x51};
      for (std::size_t row = 0; row != kTableRows; ++row)
        for (std::size_t block = 0; block != kWidth / 16; ++block)
          shard[offset + row * (kWidth / 16) + block] = static_cast<char>(scales[row] + block * 8);
    } else {
      const float scale = 2.F;
      std::memcpy(shard.data() + offset, &scale, sizeof(scale));
    }
    llmp::base::Sha256 hash;
    hash.Update(std::string_view(shard).substr(offset));
    files.index["chunk_sha256"].at(p) = llmp::base::ToHex(hash.Finish());
  }
  return ts::Publish(root, files);
}

void PagedCase(int malformed) {
  const auto available = llmp::platform::AvailableMemoryBytes();
  ASSERT_TRUE(available);
  ASSERT_GE(*available, kDomain + (6ULL << 30));
  Owner life(new Lifetime);
  ASSERT_TRUE(life->node.Open());
  life->opened = true;
  // Fixed tiny domain paid before artifact/parser/compiler/result allocation.
  // 16MiB covers their simultaneous inventory; native/row slots are separately
  // cataloged. The wrapper pays process+file-cache and driver margins as well.
  life->node.SetHostFloor(0);
  auto payment = en::ExecutionMetadataAllowance::Admit(life->node.catalog(), life->node.domain(),
                                                       kMetadata, *available, 6ULL << 30);
  ASSERT_TRUE(payment) << payment.error();
  life->payment = *payment;
  ASSERT_TRUE(life->payment->Charge(8ULL << 20));
  // One directory per test: CTest runs this file's tests in parallel from
  // one working directory, and each removes its artifact when it ends.
  life->root = std::filesystem::path("scratch") /
               (std::string("native-split-rows-") +
                ::testing::UnitTest::GetInstance()->current_test_info()->name());
  auto path = MakeArtifact(life->root);
  auto selected = de::RowsSelectedSource();
  ASSERT_TRUE(selected) << selected.error();
  life->selected = *selected;
  static_cast<void>(llmp::kernels::RegisterBuildKernels());
  auto backend = kg::GgmlBackend::Create(0, life->node.execution(), life->node.stream(0), nullptr,
                                         {.selected = life->selected});
  ASSERT_TRUE(backend) << backend.error();
  life->backend = std::move(*backend);
  ASSERT_TRUE(life->backend->FundConstruction(
      [paid = life->payment](std::uint64_t n) { return paid->Charge(n); },
      [paid = life->payment](std::uint64_t n) { paid->Release(n); }));
  auto weights = std::make_unique<en::PagedWeights>();
  const auto opened = weights->Open(path);
  ASSERT_TRUE(opened) << llmp::test_support::Failed(opened).value_or("");
  auto* weight_owner = weights.get();
  const std::array<std::pair<std::uint32_t, md::StateContract>, 1> state{
      {{0,
        {.tensors = {{.name = "fixture-state",
                      .kind = md::StateKind::kRecurrent,
                      .encoding = md::Encoding::kF32,
                      .cell_bytes = 4,
                      .cells = md::CellRule::kFixed,
                      .fixed_cells = 1,
                      .rollback = md::Rollback::kSnapshot}}}}}};
  auto layout = md::Layout(state, kContext, kRows);
  ASSERT_TRUE(layout) << layout.error();
  en::RunnerConfig config;
  config.slots = {.model = "split rows",
                  .slots = 1,
                  .stages = {{.name = "target", .layout = *layout}},
                  .read_align = 256,
                  .spill_place = {},
                  .spill_directory = life->root,
                  .invalidate = {},
                  .drop_plans = {}};
  config.weights.push_back(
      {.weights = std::move(weights),
       .places = {en::GroupPlace::kNone, en::GroupPlace::kNone, en::GroupPlace::kDevice},
       .slabs = {}});
  config.setup_shapes = {Shape()};
  for (std::uint32_t p = 0; p != 2; ++p)
    config.row_tables.push_back({.weight = kWeight,
                                 .resource = p,
                                 .format = Format(),
                                 .part = p == 0 ? Role::kCodes : Role::kBlockScales,
                                 .rows_per_token = 1});
  config.weight_address = [weight_owner](const ir::WeightRef& ref, Role part) {
    return ref == kWeight && part == Role::kTensorScale ? weight_owner->resource_address(2) : 0;
  };
  const auto selected_bytes = life->backend->persistent_bytes();
  if (selected_bytes)
    config.kernel_memory.push_back({.name = "selected kernel state", .bytes = selected_bytes});
  config.prepare = [owner = life.get(),
                    selected_bytes](std::span<const std::uint64_t> bases) -> en::Status {
    if (bases.size() != static_cast<std::size_t>(selected_bytes != 0))
      return std::unexpected("selected kernel state is not mapped");
    owner->selected_state = {selected_bytes ? bases[0] : 0, selected_bytes};
    return {};
  };
  config.retire = [owner = life.get()] {
    owner->backend->LaunchReleased();
    owner->selected_state = {};
  };
  config.launch = [owner = life.get()](llmp::providers::AddressRange) {
    return owner->backend->Launch(
        {.base = owner->node.pool().base, .size = Bytes(owner->node.pool().bytes)},
        owner->selected_state);
  };
  switch (malformed) {
    case 1:
      config.row_tables.pop_back();
      break;
    case 2:
      config.row_tables.push_back(config.row_tables.front());
      break;
    case 3:
      config.row_tables[1].rows_per_token = 2;
      break;
    case 4:
      config.row_tables[1].format.shape.ne[1] -= 1;
      break;
    case 5:
      config.row_tables[1].resource = 0;
      break;
    case 6:
      for (auto& part : config.row_tables) part.rows_per_token = UINT64_MAX;
      break;
    default:
      break;
  }
  auto source = std::make_unique<RowsSource>(*life->backend);
  auto* source_owner = source.get();
  auto runner = en::ModelRunner::Create(life->node, std::move(config), std::move(source), 0, 0);
  ASSERT_TRUE(runner) << runner.error();
  life->runner = std::move(*runner);
  life->entered.push_back(life->runner.get());
  const auto setup = life->runner->Setup();
  if (malformed != 0) {
    ASSERT_FALSE(setup);
    constexpr std::array<const char*, 6> reasons{
        "a row table has missing or duplicate row parts",
        "a row table has missing or duplicate row parts",
        "a row table's parts disagree on logical geometry",
        "a row table's parts disagree on logical geometry",
        "a row table's format or part differs from its source resource",
        "a row table's capacity overflows"};
    EXPECT_EQ(setup.error(), reasons[static_cast<std::size_t>(malformed - 1)]);
    EXPECT_EQ(source_owner->builds, 0U);
    EXPECT_EQ(weight_owner->bytes(), 0U);
    return;
  }
  ASSERT_TRUE(setup) << setup.error();
  ASSERT_TRUE(life->node.MapWorkspace(life->runner->activations_needed(),
                                      std::max(en::kPagedExtent, life->runner->pool_needed())));
  ASSERT_TRUE(life->node.Start(Bytes(kDomain)));
  EXPECT_EQ(weight_owner->group_address(0), 0U);
  EXPECT_EQ(weight_owner->group_address(1), 0U);
  EXPECT_NE(weight_owner->group_address(2), 0U);
  ASSERT_TRUE(life->runner->Register());
  ASSERT_TRUE(life->runner->Bind());
  life->node.Run();
  std::vector<en::LoadStats> loaded;
  ASSERT_TRUE(life->node.Load(life->runner->weights(), "tensor scale", loaded));
  const std::array<std::uint32_t, 1> owner{0};
  ASSERT_TRUE(life->runner->slots().SelectSlots(owner));
  const auto done = life->node.WithRequest(
      0, life->runner->slots().execution(), "split rows", [&]() -> en::Status {
        const std::array<std::int32_t, kRows> tokens{1, 2, 3, 4};
        const en::SegmentWork work{.tokens = tokens};
        std::uint32_t past = 0;
        const std::array<std::array<std::int32_t, kRows>, 3> inputs{
            {{8, 1, 8, 0}, {3, 5, 3, 2}, {0, 8, 4, 0}}};
        for (std::size_t turn = 0; turn != inputs.size(); ++turn) {
          const auto shape = Shape(past);
          for (const auto bad : {std::array<std::int32_t, kRows>{0, 1, 2, -1},
                                 std::array<std::int32_t, kRows>{0, 1, 2, kTableRows}}) {
            const auto before = life->runner->slots().positions(0);
            const auto refused = life->runner->RunStep(
                {.shape = shape, .work = std::span(&work, 1), .side_rows = bad, .ahead = {}});
            if (refused || !refused.error().clean || before != life->runner->slots().positions(0))
              return std::unexpected("invalid IDs escaped pre-effect refusal");
          }
          auto ran = life->runner->RunStep({.shape = shape,
                                            .work = std::span(&work, 1),
                                            .side_rows = inputs[turn],
                                            .ahead = {}});
          if (!ran) return std::unexpected(ran.error().what);
          if (ran->outputs.size() != 1 || ran->outputs[0].size() != kRows * kWidth * sizeof(float))
            return std::unexpected("row output coverage differs");
          for (std::size_t row = 0; row != kRows; ++row)
            for (std::size_t col = 0; col != kWidth; ++col) {
              float value = 0;
              std::memcpy(&value, ran->outputs[0].data() + (row * kWidth + col) * sizeof(float),
                          sizeof(float));
              if (std::bit_cast<std::uint32_t>(value) !=
                  std::bit_cast<std::uint32_t>(Expected(inputs[turn][row], col)))
                return std::unexpected("paged row differs from independent code/scale oracle");
            }
          constexpr std::array paths{en::RunPath::kEager, en::RunPath::kCaptured,
                                     en::RunPath::kReplayed};
          if (ran->path != paths[turn])
            return std::unexpected(
                std::format("row wave {} did not use expected eager/capture/replay path: got {}",
                            turn, static_cast<int>(ran->path)));
          past += kRows;
        }
        if (source_owner->builds != 2) return std::unexpected("paged IDs caused extra planning");
        return {};
      });
  ASSERT_TRUE(done) << done.error();
}
TEST(DecodeSelectedRowsGpu, PagedPartsRemapAndReplayChangedIdsWithoutGrowingWeights) {
  PagedCase(0);
}
TEST(DecodeSelectedRowsGpu, IncompleteOrInconsistentTablePartsRefuseBeforePlanningOrReads) {
  for (int malformed = 1; malformed != 7; ++malformed) {
    SCOPED_TRACE(malformed);
    PagedCase(malformed);
    if (::testing::Test::HasFailure()) return;
  }
}

// Two actual model runners retain their EXL3 launches simultaneously. Their
// selected state belongs to pinned per-model kernel memory, while their shared
// scratch is deliberately evicted between every model activation.
constexpr std::uint32_t kExlWidth = 128;
fmt::TensorFormat ExlFormat() {
  return {.encoding = fmt::Encoding::kExl3Trellis,
          .params = {.k_bits = 4, .codebook = fmt::Codebook::kMcg},
          .layout = fmt::Layout::kExl3Tiles,
          .shape = ir::ShapeOf({kExlWidth, kExlWidth})};
}
constexpr std::array kExlParts{Role::kCodes, Role::kInputSigns, Role::kOutputSigns,
                               Role::kCodebookMarker};
constexpr std::array kExlNames{"trellis", "suh", "svh", "mcg"};
pl::StepShape ExlShape(std::uint32_t past = 0) {
  auto shape = Shape(past);
  shape.segments[0].rows = shape.segments[0].outputs = 1;
  return shape;
}
std::filesystem::path MakeExlArtifact(const std::filesystem::path& root) {
  ts::V1Plan plan;
  plan.spec = R"({"pipeline":"llm","stages":[],"version":1})"
              "\n";
  for (std::size_t p = 0; p < kExlParts.size(); ++p)
    plan.groups.push_back(
        {.kind = llmp::artifact::GroupKind::kGlobal,
         .resources = {{.name = kExlNames[p], .format = ExlFormat(), .part = kExlParts[p]}},
         .new_shard = p != 0});
  auto files = ts::Render(plan);
  for (std::size_t p = 0; p < files.shards.size(); ++p) {
    auto& shard = files.shards[p];
    std::uint64_t header = 0;
    std::memcpy(&header, shard.data(), sizeof(header));
    const auto offset = header + 8;
    const auto bytes = fmt::PartsOf(ExlFormat()).value()[p].bytes;
    std::fill_n(shard.data() + offset, bytes, char{0});
    if (p == 0) {
      for (std::size_t i = 0; i < bytes; ++i)
        shard[offset + i] = static_cast<char>((i * 73U + 19U) & 255U);
    } else if (p == 1 || p == 2) {
      constexpr std::uint16_t one = 0x3c00;
      for (std::size_t i = 0; i < bytes; i += sizeof(one))
        std::memcpy(shard.data() + offset + i, &one, sizeof(one));
    }
    llmp::base::Sha256 hash;
    hash.Update(std::string_view(shard).substr(offset));
    files.index["chunk_sha256"].at(p) = llmp::base::ToHex(hash.Finish());
  }
  return ts::Publish(root, files);
}
class ExlWorkspaceSource final : public en::StepSource {
 public:
  explicit ExlWorkspaceSource(kg::GgmlBackend& backend) : backend_(backend) {}
  pl::PlanKey KeyBase() const override { return {}; }
  std::expected<std::unique_ptr<kn::StepProgram>, std::string> Build(
      const pl::StepShape& shape, const kn::Addresses& addresses) override {
    if (shape.rows() != 1 || shape.segments.size() != 1)
      return std::unexpected("EXL3 workspace fixture requires one row and owner");
    ir::Builder b;
    b.SetOwner(0);
    const auto w = b.Weight(ExlFormat(), kWeight);
    const auto x = b.Input(ir::Dense(fmt::Encoding::kF16, ir::ShapeOf({kExlWidth, 1})));
    b.Output(b.MatMul(w, x));
    auto graph = std::move(b).Finish();
    if (!graph) return std::unexpected(graph.error().detail);
    const auto backend = backend_.Backend();
    auto plan = pl::Plan(
        graph->Clone(), *backend.registry, backend.device, {},
        {.on_stream = backend.on_stream, .written = backend.written, .within = backend.within});
    if (!plan) return std::unexpected(plan.error().detail);
    if (plan->steps.size() != 1 ||
        !backend.registry->at(plan->steps[0].implementation).name.starts_with("exl3."))
      return std::unexpected("workspace fixture did not select an actual EXL3 product");
    const std::array weights{co::StepWeight{.tensor = w,
                                            .ref = kWeight,
                                            .parts = {{"trellis", Role::kCodes},
                                                      {"suh", Role::kInputSigns},
                                                      {"svh", Role::kOutputSigns},
                                                      {"mcg", Role::kCodebookMarker}}}};
    ++builds;
    return backend_.Lower(
        {*plan, co::GraphBuildIO{*graph, graph->inputs(), graph->outputs(), weights}, addresses});
  }
  std::size_t builds = 0;

 private:
  kg::GgmlBackend& backend_;
};
struct ExlModels {
  en::PagedNode node{{.compute_streams = 1, .slots = 1, .slot_bytes = en::kPagedExtent}};
  std::shared_ptr<en::ExecutionMetadataAllowance> payment;
  std::array<std::unique_ptr<kg::GgmlBackend>, 2> backends;
  std::array<kg::SelectedWorkspace, 2> state{};
  std::array<std::unique_ptr<en::ModelRunner>, 2> runners;
  std::array<ExlWorkspaceSource*, 2> sources{};
  std::vector<en::PagedModel*> entered;
  std::filesystem::path root;
  bool opened = false;
};
struct ExlRetire {
  void operator()(ExlModels* life) const {
    if (!life) return;
    if (life->opened) {
      const auto retired = life->node.TearDown(life->entered);
      EXPECT_TRUE(retired) << (retired ? "" : retired.error());
      if (!retired) return;  // retain all borrowers if completion is uncertain
      for (const auto& selected : life->state) EXPECT_EQ(selected.base, 0U);
    }
    std::error_code error;
    std::filesystem::remove_all(life->root, error);
    EXPECT_FALSE(error) << error.message();
    delete life;
  }
};
TEST(DecodeSelectedRowsGpu, RetainedExl3ModelsOwnStateAcrossSwitchAndScratchRemap) {
  constexpr std::uint64_t kExlDomain = 384ULL << 20;
  const auto available = llmp::platform::AvailableMemoryBytes();
  ASSERT_TRUE(available);
  ASSERT_GE(*available, kExlDomain + (6ULL << 30));
  std::unique_ptr<ExlModels, ExlRetire> life(new ExlModels);
  ASSERT_TRUE(life->node.Open());
  life->opened = true;
  life->node.SetHostFloor(0);
  auto payment = en::ExecutionMetadataAllowance::Admit(life->node.catalog(), life->node.domain(),
                                                       kMetadata, *available, 6ULL << 30);
  ASSERT_TRUE(payment) << payment.error();
  life->payment = *payment;
  ASSERT_TRUE(life->payment->Charge(8ULL << 20));
  life->root = std::filesystem::path("scratch") / "retained-exl3-workspaces";
  const auto artifact = MakeExlArtifact(life->root);
  const std::array<std::pair<std::uint32_t, md::StateContract>, 1> state{
      {{0,
        {.tensors = {{.name = "fixture-state",
                      .kind = md::StateKind::kRecurrent,
                      .encoding = md::Encoding::kF32,
                      .cell_bytes = 4,
                      .cells = md::CellRule::kFixed,
                      .fixed_cells = 1,
                      .rollback = md::Rollback::kSnapshot}}}}}};
  const auto layout = md::Layout(state, kContext, 1);
  ASSERT_TRUE(layout) << layout.error();
  std::uint64_t activation_bytes = 0, pool_bytes = en::kPagedExtent;
  for (std::size_t model = 0; model < 2; ++model) {
    static_cast<void>(llmp::kernels::RegisterBuildKernels());
    auto backend =
        kg::GgmlBackend::Create(0, life->node.execution(), life->node.stream(0), nullptr, {});
    ASSERT_TRUE(backend) << backend.error();
    life->backends[model] = std::move(*backend);
    ASSERT_TRUE(life->backends[model]->FundConstruction(
        [paid = life->payment](std::uint64_t n) { return paid->Charge(n); },
        [paid = life->payment](std::uint64_t n) { paid->Release(n); }));
    const auto persistent = life->backends[model]->persistent_bytes();
    ASSERT_EQ(persistent, 114'338'304U);
    auto weights = std::make_unique<en::PagedWeights>();
    ASSERT_TRUE(weights->Open(artifact));
    auto* paged = weights.get();
    en::RunnerConfig config;
    config.slots = {.model = std::format("retained EXL3 {}", model),
                    .slots = 1,
                    .stages = {{.name = "target", .layout = *layout}},
                    .read_align = 256,
                    .spill_place = {},
                    .spill_directory = life->root,
                    .invalidate = {},
                    .drop_plans = {}};
    config.weights.push_back({.weights = std::move(weights),
                              .places = std::vector(4, en::GroupPlace::kDevice),
                              .slabs = {}});
    config.setup_shapes = {ExlShape()};
    config.kernel_memory.push_back({.name = "retained selected state", .bytes = persistent});
    config.prepare = [owner = life.get(), model,
                      persistent](std::span<const std::uint64_t> bases) -> en::Status {
      if (bases.size() != 1) return std::unexpected("selected state was not separately funded");
      owner->state[model] = {bases[0], persistent};
      return {};
    };
    config.retire = [owner = life.get(), model] {
      owner->backends[model]->LaunchReleased();
      owner->state[model] = {};
    };
    config.launch = [owner = life.get(), model](llmp::providers::AddressRange) {
      return owner->backends[model]->Launch(
          {.base = owner->node.pool().base, .size = Bytes(owner->node.pool().bytes)},
          owner->state[model]);
    };
    config.weight_address = [paged](const ir::WeightRef& ref, Role role) -> std::uint64_t {
      const auto part = std::ranges::find(kExlParts, role);
      return ref == kWeight && part != kExlParts.end()
                 ? paged->resource_address(static_cast<std::uint32_t>(part - kExlParts.begin()))
                 : 0;
    };
    auto source = std::make_unique<ExlWorkspaceSource>(*life->backends[model]);
    life->sources[model] = source.get();
    auto runner = en::ModelRunner::Create(life->node, std::move(config), std::move(source),
                                          static_cast<int>(model), 0);
    ASSERT_TRUE(runner) << runner.error();
    life->runners[model] = std::move(*runner);
    life->entered.push_back(life->runners[model].get());
    const auto setup = life->runners[model]->Setup();
    ASSERT_TRUE(setup) << setup.error();
    activation_bytes = std::max(activation_bytes, life->runners[model]->activations_needed());
    pool_bytes = std::max(pool_bytes, life->runners[model]->pool_needed());
  }
  ASSERT_NE(life->state[0].base, life->state[1].base);
  // Pinned backing is charged in whole 2MiB extents PER retained model.
  const auto paid =
      2 * en::kPagedExtent * ((life->state[0].bytes + en::kPagedExtent - 1) / en::kPagedExtent);
  EXPECT_EQ(paid, 220ULL << 20);
  ASSERT_TRUE(life->node.MapWorkspace(activation_bytes, pool_bytes, 0, true));
  for (std::size_t model = 0; model < 2; ++model) {
    const auto& own = life->state[model];
    EXPECT_TRUE(own.base + own.bytes <= life->node.pool().base ||
                life->node.pool().base + life->node.pool().bytes <= own.base);
    EXPECT_FALSE(life->backends[model]->Launch(
        {.base = life->node.pool().base, .size = Bytes(life->node.pool().bytes)}, {}));
    EXPECT_FALSE(life->backends[model]->Launch(
        {.base = life->node.pool().base, .size = Bytes(life->node.pool().bytes)},
        {life->node.pool().base, own.bytes}));
    EXPECT_FALSE(life->backends[model]->Launch(
        {.base = life->node.pool().base, .size = Bytes(life->node.pool().bytes)},
        {own.base, own.bytes - 1}));
  }
  ASSERT_TRUE(life->node.Start(Bytes(kExlDomain)));
  for (auto& runner : life->runners) {
    ASSERT_TRUE(runner->Register());
    ASSERT_TRUE(runner->Bind());
  }
  life->node.Run();
  std::array<std::size_t, 2> builds{};
  std::array<std::vector<std::byte>, 2> first;
  for (std::size_t turn = 0; turn < 4; ++turn) {
    const auto model = turn % 2;
    auto& runner = *life->runners[model];
    const std::array<std::uint32_t, 1> slot{0};
    ASSERT_TRUE(runner.slots().SelectSlots(slot));
    const auto done = life->node.WithRequest(
        0, runner.slots().execution(), "retained EXL3 switch", [&]() -> en::Status {
          std::array<std::uint16_t, kExlWidth> input;
          input.fill(model == 0 ? 0x3c00 : 0x3800);
          const en::SegmentWork work{};
          auto ran = runner.RunStep({.shape = ExlShape(static_cast<std::uint32_t>(turn / 2)),
                                     .work = std::span(&work, 1),
                                     .step_bytes = std::as_bytes(std::span(input)),
                                     .ahead = {}});
          if (!ran) return std::unexpected(ran.error().what);
          if (ran->outputs.size() != 1 || ran->outputs[0].size() != kExlWidth * sizeof(float))
            return std::unexpected("EXL3 switch returned an unexpected output extent");
          bool nonzero = false;
          for (std::size_t i = 0; i < kExlWidth; ++i) {
            float value = 0;
            std::memcpy(&value, ran->outputs[0].data() + i * sizeof(value), sizeof(value));
            if (!std::isfinite(value))
              return std::unexpected("EXL3 switch returned nonfinite output");
            nonzero |= value != 0;
          }
          if (!nonzero) return std::unexpected("EXL3 switch did not produce a nonzero product");
          if (turn < 2) {
            first[model].assign(ran->outputs[0].begin(), ran->outputs[0].end());
            builds[model] = life->sources[model]->builds;
          } else if (!std::ranges::equal(first[model], ran->outputs[0]) ||
                     builds[model] != life->sources[model]->builds) {
            return std::unexpected(
                "scratch remap changed retained EXL3 output or rebuilt its plan");
          }
          return {};
        });
    ASSERT_TRUE(done) << done.error();
    const auto workspace = life->node.workspace_extents();
    ASSERT_TRUE(life->node.Evict(workspace));
    const auto checked = life->node.Call(
        [&]() -> en::Status {
          for (const auto extent : workspace)
            if (life->node.catalog().Describe(extent)->state ==
                llmp::catalog::ExtentState::kResident)
              return std::unexpected(
                  "discardable scratch remained resident across the model switch");
          return {};
        },
        "check scratch eviction");
    ASSERT_TRUE(checked) << checked.error();
  }
  ASSERT_TRUE(life->node.TearDown(life->entered));
  life->opened = false;
  for (const auto& selected : life->state) EXPECT_EQ(selected.base, 0U);
}

TEST(DecodeSelectedRows, Fp8ScaledRowsLoweringResidentAndPaged) {
  auto source = de::RowsSelectedSource();
  ASSERT_TRUE(source) << source.error();
  const auto impl = (*source)->Implementations();
  const auto at = std::ranges::find(impl, "llmp.decode.rows.fp8_scaled.split",
                                    &llmp::execution::Implementation::name);
  ASSERT_NE(at, impl.end());
  const auto& fp8_impl = *at;

  // 1. Paged: block_rows == 1, block_cols == 32
  {
    kg::TensorArena arena = std::move(*kg::TensorArena::Create(8));
    auto* ctx = arena.context();
    std::array<kg::SelectedOperand, 2> inputs;
    std::array<kg::SelectedOperand, 1> outputs;
    auto& w = inputs[0];
    w.desc.format = fmt::TensorFormat{.encoding = fmt::Encoding::kFp8Scaled,
                                      .params = {.block_rows = 1, .block_cols = 32},
                                      .layout = fmt::Layout::kSplit,
                                      .shape = ir::ShapeOf({kWidth, kTableRows})};
    w.paged_weight = kWeight;
    w.parts = {{Role::kCodes, kg::Ref(ggml_new_tensor_2d(ctx, GGML_TYPE_I8, kWidth, kRows))},
               {Role::kBlockScales,
                kg::Ref(ggml_new_tensor_2d(ctx, GGML_TYPE_I8, (kWidth / 32) * 4, kRows))}};
    w.tensor = w.parts.front().tensor;
    auto& ids = inputs[1];
    ids.desc.format = ir::Dense(fmt::Encoding::kI32, ir::ShapeOf({kRows}));
    ids.desc.nb = ir::NaturalStrides(ids.desc.format);
    ids.tensor = kg::Ref(ggml_new_tensor_1d(ctx, GGML_TYPE_I32, kRows));
    ids.side_rows_component = kWeight.component;
    auto& out = outputs[0];
    out.desc.format = ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({kWidth, kRows}));
    out.desc.nb = ir::NaturalStrides(out.desc.format);
    out.tensor = kg::Ref(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kWidth, kRows));
    ir::Node node;
    node.key = ir::Primitive(ir::Op::kGetRows);
    node.nsrc = 2;
    node.nout = 1;
    auto call = (*source)->Lower(fp8_impl, node, inputs, outputs);
    ASSERT_TRUE(call) << call.error().detail;
    EXPECT_EQ((*call)->launches(), 1U);
  }

  // 2. Resident general: block_rows == 128, block_cols == 128
  {
    kg::TensorArena arena = std::move(*kg::TensorArena::Create(8));
    auto* ctx = arena.context();
    std::array<kg::SelectedOperand, 2> inputs;
    std::array<kg::SelectedOperand, 1> outputs;
    auto& w = inputs[0];
    w.desc.format = fmt::TensorFormat{.encoding = fmt::Encoding::kFp8Scaled,
                                      .params = {.block_rows = 128, .block_cols = 128},
                                      .layout = fmt::Layout::kSplit,
                                      .shape = ir::ShapeOf({kWidth, kTableRows})};
    const auto extents = fmt::PartsOf(w.desc.format).value();
    w.parts = {
        {Role::kCodes, kg::Ref(ggml_new_tensor_1d(ctx, GGML_TYPE_I8,
                                                  static_cast<std::int64_t>(extents[0].bytes)))},
        {Role::kBlockScales, kg::Ref(ggml_new_tensor_1d(
                                 ctx, GGML_TYPE_I8, static_cast<std::int64_t>(extents[1].bytes)))}};
    w.tensor = w.parts.front().tensor;
    auto& ids = inputs[1];
    ids.desc.format = ir::Dense(fmt::Encoding::kI32, ir::ShapeOf({kRows}));
    ids.desc.nb = ir::NaturalStrides(ids.desc.format);
    ids.tensor = kg::Ref(ggml_new_tensor_1d(ctx, GGML_TYPE_I32, kRows));
    auto& out = outputs[0];
    out.desc.format = ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({kWidth, kRows}));
    out.desc.nb = ir::NaturalStrides(out.desc.format);
    out.tensor = kg::Ref(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kWidth, kRows));
    ir::Node node;
    node.key = ir::Primitive(ir::Op::kGetRows);
    node.nsrc = 2;
    node.nout = 1;
    auto call = (*source)->Lower(fp8_impl, node, inputs, outputs);
    ASSERT_TRUE(call) << call.error().detail;
    EXPECT_EQ((*call)->launches(), 1U);
  }
}

// A row-paged GGML-block table (Gemma 4 E4B qat UD-Q2_K_XL's TQ2_0 per-layer
// table, which GGML's get_rows cannot read) is one native slot tensor.
TEST(DecodeSelectedRows, GgmlBlockPagedRowsLowerOverTheirNativeSlots) {
  auto source = de::RowsSelectedSource();
  ASSERT_TRUE(source) << source.error();
  const auto impl = (*source)->Implementations();
  const auto at = std::ranges::find(impl, "llmp.decode.rows.tq2_0.ggml_blocks",
                                    &llmp::execution::Implementation::name);
  ASSERT_NE(at, impl.end());
  constexpr std::int64_t kBlocksWidth = 512;
  // 0 well formed; 1 a slot count above the table; 2 a foreign native type;
  // 3 split parts beside the native tensor; 4 no checked side-row input;
  // 5 well formed at one row (a decode step: canonical rank 0 IDs); 6 a slot
  // tensor narrower than the table; 7 rank-2 IDs.
  for (int malformed = 0; malformed != 8; ++malformed) {
    SCOPED_TRACE(malformed);
    kg::TensorArena arena = std::move(*kg::TensorArena::Create(8));
    auto* ctx = arena.context();
    std::array<kg::SelectedOperand, 2> inputs;
    std::array<kg::SelectedOperand, 1> outputs;
    auto& w = inputs[0];
    w.desc.format = fmt::TensorFormat{.encoding = fmt::Encoding::kTQ2_0,
                                      .layout = fmt::Layout::kGgmlBlocks,
                                      .shape = ir::ShapeOf({kBlocksWidth, kTableRows})};
    w.paged_weight = kWeight;
    const std::int64_t slots = malformed == 1 ? kTableRows + 1 : kRows;
    const std::int64_t rows = malformed == 5 ? 1 : kRows;
    w.tensor = kg::Ref(ggml_new_tensor_2d(ctx, malformed == 2 ? GGML_TYPE_Q8_0 : GGML_TYPE_TQ2_0,
                                          malformed == 6 ? kBlocksWidth / 2 : kBlocksWidth, slots));
    if (malformed == 3)
      w.parts = {{Role::kData, kg::Ref(ggml_new_tensor_2d(ctx, GGML_TYPE_I8, 132, kRows))}};
    auto& ids = inputs[1];
    ids.desc.format =
        ir::Dense(fmt::Encoding::kI32, ir::ShapeOf({static_cast<std::uint64_t>(rows)}));
    if (malformed == 7)
      ids.desc.format =
          ir::Dense(fmt::Encoding::kI32, ir::ShapeOf({static_cast<std::uint64_t>(rows) / 2, 2}));
    ids.desc.nb = ir::NaturalStrides(ids.desc.format);
    ids.tensor = kg::Ref(ggml_new_tensor_1d(ctx, GGML_TYPE_I32, rows));
    if (malformed != 4) ids.side_rows_component = kWeight.component;
    auto& out = outputs[0];
    out.desc.format = ir::Dense(fmt::Encoding::kF32,
                                ir::ShapeOf({kBlocksWidth, static_cast<std::uint64_t>(rows)}));
    out.desc.nb = ir::NaturalStrides(out.desc.format);
    out.tensor = kg::Ref(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kBlocksWidth, rows));
    ir::Node node;
    node.key = ir::Primitive(ir::Op::kGetRows);
    node.nsrc = 2;
    node.nout = 1;
    auto call = (*source)->Lower(*at, node, inputs, outputs);
    if (malformed != 0 && malformed != 5) {
      EXPECT_FALSE(call);
      continue;
    }
    ASSERT_TRUE(call) << call.error().detail;
    EXPECT_EQ((*call)->launches(), 1U);
    EXPECT_EQ((*call)->scratch_bytes(), 0U);
    EXPECT_EQ(inputs[0].desc.format.shape.ne[1], kTableRows);
  }
}

TEST(DecodeSelectedRows, DenseQ8F32VectorPreferenceUsesRealBackendAndMeasuredRanks) {
  namespace ex = llmp::execution;
  auto source = de::DecodeResidentSelectedSource().value();
  auto declarations = kg::Implementations();
  auto decoded = source->Implementations();
  declarations.insert(declarations.end(), decoded.begin(), decoded.end());
  auto registry = ex::Registry::Create(std::move(declarations), kg::MeasuredRanks()).value();
  const auto vector = registry.Find("llmp.decode.vector.q8_0.ggml_blocks").value();
  const auto& implementation = registry.at(vector);
  ASSERT_TRUE(implementation.capability->priority_for);
  EXPECT_NE(implementation.variant.find("priority 16 for sm_121 true 2D"), std::string::npos);
  for (const auto& decoder : decoded)
    EXPECT_EQ(decoder.capability->priority_for != nullptr, decoder.name == implementation.name);
  std::array operands{ex::OperandFormat{.operand = 0,
                                        .encoding = fmt::Encoding::kQ8_0,
                                        .layout = fmt::Layout::kGgmlBlocks,
                                        .ne = {256, 128, 1, 1}},
                      ex::OperandFormat{.operand = 1,
                                        .encoding = fmt::Encoding::kF32,
                                        .layout = fmt::Layout::kDense,
                                        .ne = {256, 1, 1, 1}},
                      ex::OperandFormat{.operand = ex::kOutputOperand,
                                        .encoding = fmt::Encoding::kF32,
                                        .layout = fmt::Layout::kDense,
                                        .ne = {128, 1, 1, 1}}};
  ex::CapabilityQuery query{.op = ir::Primitive(ir::Op::kMatMul),
                            .operands = operands,
                            .rows = 1,
                            .k = 256,
                            .n = 128,
                            .arch = 121,
                            .features = ex::kBf16Mma | ex::kInt8Mma,
                            .capturable = true,
                            .device_class = "sm_121",
                            .device_model = "NVIDIA GB10",
                            .multiprocessors = 48};
  for (const auto encoding : {fmt::Encoding::kQ8_0, fmt::Encoding::kQ4_K, fmt::Encoding::kQ6_K}) {
    operands[0].encoding = encoding;
    for (const std::uint64_t rows : std::array<std::uint64_t, 5>{1, 2, 4, 8, 17}) {
      SCOPED_TRACE(std::format("encoding{} rows{}", static_cast<int>(encoding), rows));
      query.rows = rows;
      operands[1].ne[1] = operands[2].ne[1] = rows;
      const auto candidates = ex::Candidates(registry, query);
      ASSERT_FALSE(candidates.empty());
      const bool expected = encoding == fmt::Encoding::kQ8_0 && rows <= 4;
      EXPECT_EQ(candidates.front() == vector, expected);
      EXPECT_EQ(std::ranges::contains(candidates, vector), expected);
      if (rows == 8) EXPECT_EQ(registry.at(candidates.front()).name, "ggml.mul_mat.mmvq");
    }
  }
  operands[0].encoding = fmt::Encoding::kQ8_0;
  query.rows = operands[1].ne[1] = operands[2].ne[1] = 2;
  for (const std::size_t dimension : {2U, 3U}) {
    operands[0].ne[dimension] = operands[1].ne[dimension] = operands[2].ne[dimension] = 2;
    EXPECT_EQ(implementation.capability->priority_for(query), 3U);
    const auto batched = ex::Candidates(registry, query);
    ASSERT_FALSE(batched.empty());
    // Batching retains the decoder's old fallback capability, not its new preference.
    EXPECT_TRUE(std::ranges::contains(batched, vector));
    operands[0].ne[dimension] = operands[1].ne[dimension] = operands[2].ne[dimension] = 1;
  }
  query.features = 0U;
  EXPECT_EQ(implementation.capability->priority_for(query), 3U);
  query.features = ex::kBf16Mma | ex::kInt8Mma;
  query.l2_cache_bytes = 6ULL << 20U;  // small-L2 (< 16 MiB): rows >= 2 hands off to VecQ
  EXPECT_EQ(implementation.capability->priority_for(query), 3U);
  query.rows = operands[1].ne[1] = operands[2].ne[1] = 1;
  EXPECT_EQ(implementation.capability->priority_for(query), 16U);
  query.rows = operands[1].ne[1] = operands[2].ne[1] = 2;
  query.l2_cache_bytes = 24ULL << 20U;  // >= 16 MiB L2: keeps F32 vector preference
  EXPECT_EQ(implementation.capability->priority_for(query), 16U);
  query.l2_cache_bytes = 0;
  query.policy.vector_rows = 1;
  EXPECT_FALSE(std::ranges::contains(ex::Candidates(registry, query), vector));
  query.policy.vector_rows = 0;
  operands[1].encoding = fmt::Encoding::kF16;
  EXPECT_FALSE(std::ranges::contains(ex::Candidates(registry, query), vector));
  operands[1].encoding = fmt::Encoding::kF32;
  operands[0].layout = fmt::Layout::kDense;
  EXPECT_FALSE(std::ranges::contains(ex::Candidates(registry, query), vector));
  operands[0].layout = fmt::Layout::kGgmlBlocks;
  query.k = operands[0].ne[0] = operands[1].ne[0] = 255;
  EXPECT_FALSE(std::ranges::contains(ex::Candidates(registry, query), vector));
}

TEST(DecodeSelectedRows, AdmittedDenseQ8UsesI16WithoutRestoringVecQ) {
  namespace rt = llmp::runtime;
  namespace sp = llmp::spec;
  auto weights = llmp::test_support::Gemma2Source();
  const auto values =
      llmp::test_support::families::Gemma2Values(llmp::test_support::families::Gemma2_2B()).value();
  auto model = sp::Synthesize(sp::mappings::Gemma2Mapping(), weights, values).value();
  const pl::DeviceFacts device{.device_class = "sm_121",
                               .arch = 121,
                               .features = llmp::execution::kBf16Mma | llmp::execution::kInt8Mma,
                               .device_model = "NVIDIA GB10",
                               .multiprocessors = 48};
  llmp::base::Sha256Digest digest{};
  digest[0] = 1;
  const std::array origins{
      llmp::artifact::Source{.name = "fixture.gguf", .bytes = Bytes(1), .sha256 = digest}};
  const auto funding = std::make_shared<const kn::ConstructionFunder>(
      [](std::uint64_t) { return true; }, [](std::uint64_t) {});
  const auto admit = [&](const sp::Source& stored) {
    return rt::AdmittedNumerics(model, stored, origins, model.Digest(),
                                {.context = 8192, .slots = 4}, 0, device, funding);
  };
  const auto q8_policy = admit(weights);
  ASSERT_TRUE(q8_policy) << q8_policy.error();
  ASSERT_TRUE(*q8_policy);
  auto qualified = weights;
  for (auto& tensor : qualified.tensors)
    if (tensor.format.encoding == fmt::Encoding::kQ8_0)
      tensor.format.encoding = fmt::Encoding::kQ6_K;
  const auto q6_policy = admit(qualified);
  ASSERT_TRUE(q6_policy && *q6_policy);
  const auto grant = std::ranges::find_if((*q8_policy)->entries(), [](const auto& entry) {
    return entry.change == pl::NumericalChange::kBlock32I16ProductInput &&
           entry.anchor == ir::Primitive(ir::Op::kMatMul) && entry.min_rows == 1;
  });
  ASSERT_NE(grant, (*q8_policy)->entries().end());
  auto source = de::DecodeResidentSelectedSource().value();
  auto declarations = kg::Implementations();
  auto decoded = source->Implementations();
  declarations.insert(declarations.end(), decoded.begin(), decoded.end());
  auto registry =
      llmp::execution::Registry::Create(std::move(declarations), kg::MeasuredRanks()).value();
  for (const auto encoding : {fmt::Encoding::kQ8_0, fmt::Encoding::kQ6_K}) {
    for (const std::uint64_t rows :
         std::array<std::uint64_t, 16>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}) {
      ir::Builder builder;
      builder.SetOwner(0);
      builder.SetComponent(grant->component);
      const auto x =
          builder.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({grant->max_k, rows})));
      const auto w =
          builder.Weight({.encoding = encoding,
                          .layout = fmt::Layout::kGgmlBlocks,
                          .shape = ir::ShapeOf({grant->max_k, grant->max_n})},
                         {.stage = 0, .component = grant->component, .role = grant->weight_role});
      const auto product = builder.MatMul(w, x);
      builder.Output(product);
      auto graph = std::move(builder).Finish();
      ASSERT_TRUE(graph) << graph.error().detail;
      pl::Policy policy{.numerical = encoding == fmt::Encoding::kQ8_0 ? *q8_policy : *q6_policy,
                        .active_stage = 0};
      const pl::SelectionView selection(registry, device, policy, false, false);
      const auto authorized = selection.Qualification(
          pl::NumericalChange::kQ8VectorReduction, *graph, graph->node(graph->producer(product)));
      EXPECT_EQ(authorized.has_value(), encoding == fmt::Encoding::kQ6_K && rows <= 8);
      const auto plan = pl::Plan(graph->Clone(), registry, device, policy);
      ASSERT_TRUE(plan) << plan.error().detail;
      if (encoding == fmt::Encoding::kQ8_0) {
        if (rows <= 4) {
          ASSERT_EQ(plan->steps.size(), 1U);
          EXPECT_EQ(registry.at(plan->steps.front().implementation).name,
                    "llmp.decode.vector_i16.q8_0.ggml_blocks");
        } else {
          EXPECT_FALSE(std::ranges::any_of(plan->steps, [&](const auto& step) {
            return registry.at(step.implementation).name ==
                   "llmp.decode.vector_i16.q8_0.ggml_blocks";
          }));
        }
        pl::StepShape score_shape{
            .stage = 0,
            .phase = pl::Phase::kScore,
            .segments = {{.slot = 0, .rows = static_cast<std::uint32_t>(rows)}}};
        const auto score_plan =
            pl::Plan(graph->Clone(), registry, device, policy, {.shape = &score_shape});
        ASSERT_TRUE(score_plan) << score_plan.error().detail;
        if (rows <= 8) {
          ASSERT_EQ(score_plan->steps.size(), 1U);
          EXPECT_EQ(registry.at(score_plan->steps.front().implementation).name,
                    "llmp.decode.vector_i16.q8_0.ggml_blocks");
        } else {
          EXPECT_FALSE(std::ranges::any_of(score_plan->steps, [&](const auto& step) {
            return registry.at(step.implementation).name ==
                   "llmp.decode.vector_i16.q8_0.ggml_blocks";
          }));
        }
        EXPECT_TRUE(policy.numerical_candidates.empty());
        EXPECT_FALSE(std::ranges::any_of(plan->steps, [&](const auto& step) {
          return registry.at(step.implementation).name.starts_with("llmp.vecq");
        }));
      }
    }
  }
  // Real projected grants, ordinary policy: share only individually qualified
  // sibling products. No synthetic numerical rows or candidate switch.
  const auto sharing_grant = std::ranges::find_if((*q8_policy)->entries(), [&](const auto& entry) {
    return entry.change == pl::NumericalChange::kBlock32I16ProductInput &&
           entry.anchor == ir::Primitive(ir::Op::kMatMul) && entry.min_rows == 1 &&
           std::ranges::any_of((*q8_policy)->entries(), [&](const auto& sibling) {
             return sibling.change == entry.change && sibling.min_rows == 2 &&
                    sibling.component == entry.component && sibling.max_k == entry.max_k &&
                    sibling.weight_role != entry.weight_role;
           });
  });
  ASSERT_NE(sharing_grant, (*q8_policy)->entries().end());
  std::vector<const pl::NumericalQualification*> siblings;
  for (const auto& entry : (*q8_policy)->entries())
    if (entry.change == pl::NumericalChange::kBlock32I16ProductInput && entry.min_rows == 2 &&
        entry.component == sharing_grant->component && entry.max_k == sharing_grant->max_k)
      siblings.push_back(&entry);
  ASSERT_GE(siblings.size(), 2U);
  ir::Builder shared_builder;
  shared_builder.SetOwner(0);
  shared_builder.SetComponent(sharing_grant->component);
  const auto shared_x =
      shared_builder.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({sharing_grant->max_k, 2})));
  for (const auto* entry : siblings) {
    const auto w = shared_builder.Weight(
        {.encoding = fmt::Encoding::kQ8_0,
         .layout = fmt::Layout::kGgmlBlocks,
         .shape = ir::ShapeOf({entry->max_k, entry->max_n})},
        {.stage = 0, .component = entry->component, .role = entry->weight_role});
    shared_builder.Output(shared_builder.MatMul(w, shared_x));
  }
  const auto shared_graph = std::move(shared_builder).Finish().value();
  const pl::Policy ordinary{.numerical = *q8_policy, .active_stage = 0};
  const auto shared_plan = pl::Plan(shared_graph.Clone(), registry, device, ordinary);
  ASSERT_TRUE(shared_plan) << shared_plan.error().detail;
  const auto shared =
      std::ranges::find(shared_plan->applied, "shared_i16_inputs", &pl::Applied::pattern);
  ASSERT_NE(shared, shared_plan->applied.end());
  EXPECT_FALSE(shared->numerical_candidate);
  ASSERT_EQ(shared->numerical_proofs.size(), siblings.size());
  for (const auto& proof : shared->numerical_proofs) {
    EXPECT_FALSE(proof.candidate);
    EXPECT_EQ(proof.qualification.source, grant->source);
    EXPECT_EQ(proof.qualification.semantic, grant->semantic);
  }
  // Wrong role/component/stage/K/N and encoding cannot inherit this grant;
  // the real registry still provides a runnable ordinary fallback.
  for (unsigned wrong = 0; wrong < 6; ++wrong) {
    ir::Builder bad;
    bad.SetOwner(0);
    const auto component = static_cast<std::uint16_t>(grant->component + (wrong == 1 ? 100U : 0U));
    bad.SetComponent(component);
    const auto k = grant->max_k + (wrong == 3 ? 32U : 0U);
    const auto n = grant->max_n + (wrong == 4 ? 1U : 0U);
    const auto w =
        bad.Weight({.encoding = wrong == 5 ? fmt::Encoding::kQ6_K : fmt::Encoding::kQ8_0,
                    .layout = fmt::Layout::kGgmlBlocks,
                    .shape = ir::ShapeOf({k, n})},
                   {.stage = static_cast<std::uint16_t>(wrong == 2 ? 1 : 0),
                    .component = component,
                    .role = static_cast<std::uint16_t>(wrong == 0 ? 99 : grant->weight_role)});
    bad.Output(bad.MatMul(w, bad.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({k, 2})))));
    const auto bad_graph = std::move(bad).Finish().value();
    const auto fallback = pl::Plan(bad_graph.Clone(), registry, device, ordinary);
    ASSERT_TRUE(fallback) << fallback.error().detail;
    EXPECT_FALSE(std::ranges::any_of(fallback->applied, [](const auto& p) {
      return p.pattern == "block32_i16_product" || p.pattern == "shared_i16_inputs";
    }));
  }
  // Attention's backing output is [head_dim, heads, rows], while its
  // projection consumes the logical 2D reshape. Selection must inspect the
  // view, not substitute its backing root's physical dimensions.
  ir::Builder builder;
  builder.SetOwner(0);
  builder.SetComponent(grant->component);
  const auto backing = builder.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({256, 16, 2})));
  const auto x = builder.Reshape(backing, ir::ShapeOf({4096, 2}));
  const auto w =
      builder.Weight({.encoding = fmt::Encoding::kQ8_0,
                      .layout = fmt::Layout::kGgmlBlocks,
                      .shape = ir::ShapeOf({4096, 2816})},
                     {.stage = 0, .component = grant->component, .role = grant->weight_role});
  const auto product = builder.MatMul(w, x);
  builder.Output(product);
  auto graph = std::move(builder).Finish();
  ASSERT_TRUE(graph) << graph.error().detail;
  const pl::Policy policy{.numerical = *q8_policy, .active_stage = 0};
  const pl::SelectionView selection(registry, device, policy, false, false);
  bool inspected = false;
  selection.Inspect(*graph, graph->node(graph->producer(product)),
                    [&](const llmp::execution::CapabilityQuery& query) {
                      const auto operand = std::ranges::find_if(
                          query.operands, [](const auto& o) { return o.operand == 1; });
                      ASSERT_NE(operand, query.operands.end());
                      EXPECT_EQ(operand->ne, (std::array<std::uint64_t, 4>{4096, 2, 1, 1}));
                      inspected = true;
                    });
  ASSERT_TRUE(inspected);
  const auto plan = pl::Plan(graph->Clone(), registry, device, policy);
  ASSERT_TRUE(plan) << plan.error().detail;
  ASSERT_EQ(plan->steps.size(), 1U);
  EXPECT_EQ(registry.at(plan->steps.front().implementation).name,
            "llmp.decode.vector.q8_0.ggml_blocks");
}

TEST(DecodeSelectedRows, I16RealRegistryRequiresSealedArithmeticAndExplicitCandidatePolicy) {
  namespace ex = llmp::execution;
  const auto source = de::DecodeResidentSelectedSource().value();
  auto declarations = kg::Implementations();
  const auto decoded = source->Implementations();
  declarations.insert(declarations.end(), decoded.begin(), decoded.end());
  const auto registry = ex::Registry::Create(std::move(declarations), kg::MeasuredRanks()).value();
  const auto i16 = registry.Find("llmp.decode.vector_i16.q8_0.ggml_blocks").value();
  const auto& capability = *registry.at(i16).capability;
  EXPECT_FALSE(capability.lossy);
  EXPECT_TRUE(capability.launches.empty());  // Owned selected call, not GGML auxiliaries.
  EXPECT_NE(registry.at(i16).variant.find("Prepare and Dot<1>/MultiDot<P, Outs>"),
            std::string::npos);
  const pl::DeviceFacts device{.device_class = "sm_121",
                               .arch = 121,
                               .features = ex::kBf16Mma,
                               .device_model = "NVIDIA GB10",
                               .multiprocessors = 48};
  const auto parsed =
      pl::ParsePolicy("max_decode_rows 16\ncandidate_numerics block32_i16_product_input\n");
  ASSERT_TRUE(parsed) << parsed.error();
  EXPECT_EQ(ir::ProductArithmeticName(ir::ProductArithmetic::kBlock32I16F32), "block32_i16_f32");
  for (const auto rows : {1U, 2U, 4U, 6U, 8U, 16U, 17U}) {
    for (const auto encoding : {fmt::Encoding::kQ8_0, fmt::Encoding::kQ4_K}) {
      for (const auto batches : {1U, 2U}) {
        ir::Builder builder;
        builder.SetOwner(0);
        builder.SetComponent(7);
        const auto w = builder.Weight({.encoding = encoding,
                                       .layout = fmt::Layout::kGgmlBlocks,
                                       .shape = ir::ShapeOf({256, 128})},
                                      kWeight);
        const auto x =
            builder.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({256, rows, batches})));
        const auto y = builder.MatMul(w, x);
        builder.Output(y);
        auto graph = std::move(builder).Finish();
        ASSERT_TRUE(graph) << graph.error().detail;
        for (const bool diagnostic : {false, true}) {
          pl::Policy policy = diagnostic ? *parsed : pl::Policy{};
          policy.active_stage = 0;
          for (const bool score : {false, true}) {
            pl::StepShape score_shape{
                .stage = 0,
                .phase = pl::Phase::kScore,
                .segments = {{.slot = 0, .rows = static_cast<std::uint32_t>(rows)}}};
            pl::PlanOptions opts{};
            if (score) opts.shape = &score_shape;
            const auto plan = pl::Plan(graph->Clone(), registry, device, policy, std::move(opts));
            ASSERT_TRUE(plan) << plan.error().detail;
            const bool expected = diagnostic && rows <= (score ? 8U : 4U) &&
                                  encoding == fmt::Encoding::kQ8_0 && batches == 1;
            const auto found =
                std::ranges::find(plan->applied, "block32_i16_product", &pl::Applied::pattern);
            EXPECT_EQ(found != plan->applied.end(), expected);
            EXPECT_EQ(
                std::ranges::any_of(plan->steps,
                                    [&](const auto& step) { return step.implementation == i16; }),
                expected);
            if (expected && !score) {
              ASSERT_NE(found, plan->applied.end());
              EXPECT_TRUE(found->numerical_candidate);
              ASSERT_EQ(found->numerical_proofs.size(), 1U);
              EXPECT_TRUE(found->numerical_proofs[0].candidate);
              EXPECT_FALSE(plan->missing_numerical.empty());
              const std::array weights{
                  co::StepWeight{.tensor = w, .ref = kWeight, .parts = {{"data", Role::kData}}}};
              const kn::Addresses addresses{};
              const auto lowered = kg::LowerStep(
                  {*plan, co::GraphBuildIO{*graph, graph->inputs(), graph->outputs(), weights},
                   addresses},
                  registry, {}, {.selected_source = source.get()});
              ASSERT_TRUE(lowered) << lowered.error().detail;
              ASSERT_EQ(lowered->selected.size(), 1U);
              EXPECT_EQ(lowered->selected[0].call->launches(), 2U);
              EXPECT_EQ(lowered->selected[0].call->scratch_bytes(), 72U * 8 * rows);
              if (rows == 2) {
                for (const auto limit : {1U, 2U}) {
                  auto limited = policy;
                  limited.vector_rows = limit;
                  const auto limited_plan = pl::Plan(graph->Clone(), registry, device, limited);
                  ASSERT_TRUE(limited_plan) << limited_plan.error().detail;
                  EXPECT_EQ(std::ranges::any_of(
                                limited_plan->steps,
                                [&](const auto& step) { return step.implementation == i16; }),
                            limit == 2);
                }
              }
            }
          }
          // A default arithmetic query must exclude the approximate recipe,
          // even if unrelated global lossy expansion is allowed.
          auto permissive = policy;
          permissive.allow_lossy = true;
          const pl::SelectionView view(registry, device, permissive, false, false);
          const auto candidates = view.Candidates(*graph, graph->node(graph->producer(y)));
          EXPECT_FALSE(std::ranges::contains(candidates, i16));
        }
      }
    }
  }
}

TEST(DecodeSelectedRows, I16NumericalProofRejectsWrongChangeRoleShapeAndStage) {
  namespace ex = llmp::execution;
  const auto source = de::DecodeResidentSelectedSource().value();
  auto implementations = kg::Implementations();
  const auto decoded = source->Implementations();
  implementations.insert(implementations.end(), decoded.begin(), decoded.end());
  const auto registry =
      ex::Registry::Create(std::move(implementations), kg::MeasuredRanks()).value();
  ir::Builder builder;
  builder.SetOwner(0);
  builder.SetComponent(kWeight.component);
  const auto w = builder.Weight({.encoding = fmt::Encoding::kQ8_0,
                                 .layout = fmt::Layout::kGgmlBlocks,
                                 .shape = ir::ShapeOf({256, 128})},
                                kWeight);
  const auto x = builder.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({256, 2})));
  const auto y = builder.MatMul(w, x);
  builder.Output(y);
  const auto graph = std::move(builder).Finish().value();
  const auto source_hash = llmp::base::Sha256{}.Update("synthetic unit source").Finish();
  const auto semantic = llmp::base::Sha256{}.Update("synthetic unit spec").Finish();
  const pl::DeviceFacts device{
      .device_class = "sm_121", .arch = 121, .features = ex::kBf16Mma | ex::kInt8Mma};
  for (unsigned wrong = 0; wrong < 7; ++wrong) {
    pl::NumericalQualification grant{
        .change = pl::NumericalChange::kBlock32I16ProductInput,
        .evidence = llmp::base::Sha256{}.Update("synthetic unit control").Finish(),
        .source = source_hash,
        .semantic = semantic,
        .stage = 0,
        .component = kWeight.component,
        .anchor = ir::Primitive(ir::Op::kMatMul),
        .arch = 121,
        .min_rows = 2,
        .max_rows = 2,
        .max_k = 256,
        .max_n = 128,
        .exact_shape = true,
        .weight_role = kWeight.role};
    if (wrong == 0) grant.change = pl::NumericalChange::kQ8VectorReduction;
    if (wrong == 1) ++grant.weight_role;
    if (wrong == 2) grant.max_k *= 2;
    if (wrong == 3) ++grant.stage;
    if (wrong == 4) ++grant.component;
    if (wrong == 5) grant.arch = 86;
    const auto numerical =
        pl::NumericalQualifications::Bind(std::array{grant}, source_hash, semantic);
    ASSERT_TRUE(numerical) << numerical.error();
    const pl::Policy policy{.numerical = *numerical, .active_stage = 0};
    const pl::SelectionView view(registry, device, policy, false, false);
    EXPECT_EQ(view.Qualification(pl::NumericalChange::kBlock32I16ProductInput, graph,
                                 graph.node(graph.producer(y)))
                  .has_value(),
              wrong == 6);
    const auto plan = pl::Plan(graph.Clone(), registry, device, policy);
    ASSERT_TRUE(plan) << plan.error().detail;
    const auto applied =
        std::ranges::find(plan->applied, "block32_i16_product", &pl::Applied::pattern);
    EXPECT_EQ(applied != plan->applied.end(), wrong == 6);
    if (wrong == 6) {
      ASSERT_NE(applied, plan->applied.end());
      EXPECT_FALSE(applied->numerical_candidate);
      ASSERT_EQ(applied->numerical_proofs.size(), 1U);
      EXPECT_FALSE(applied->numerical_proofs[0].candidate);
      ASSERT_EQ(plan->steps.size(), 1U);
      EXPECT_EQ(registry.at(plan->steps[0].implementation).name,
                "llmp.decode.vector_i16.q8_0.ggml_blocks");
      for (const auto limit : {1U, 2U}) {
        auto limited = policy;
        limited.vector_rows = limit;
        const auto limited_plan = pl::Plan(graph.Clone(), registry, device, limited);
        ASSERT_TRUE(limited_plan) << limited_plan.error().detail;
        EXPECT_EQ(std::ranges::any_of(
                      limited_plan->applied,
                      [](const auto& applied) { return applied.pattern == "block32_i16_product"; }),
                  limit == 2);
      }
    }
  }
}

TEST(DecodeSelectedRows, I16CandidateLeavesRoutedAndOrdinaryGluContractsUnchanged) {
  namespace ex = llmp::execution;
  const auto source = de::DecodeResidentSelectedSource().value();
  auto implementations = kg::Implementations();
  const auto decoded = source->Implementations();
  implementations.insert(implementations.end(), decoded.begin(), decoded.end());
  const auto registry =
      ex::Registry::Create(std::move(implementations), kg::MeasuredRanks()).value();
  const pl::DeviceFacts device{
      .device_class = "sm_121", .arch = 121, .features = ex::kBf16Mma | ex::kInt8Mma};
  for (const bool routed : {false, true}) {
    ir::Builder builder;
    builder.SetOwner(0);
    builder.SetComponent(7);
    const auto w =
        builder.Weight({.encoding = fmt::Encoding::kQ8_0,
                        .layout = fmt::Layout::kGgmlBlocks,
                        .shape = routed ? ir::ShapeOf({256, 128, 4}) : ir::ShapeOf({256, 128})},
                       {.stage = 0, .component = 7, .role = 0, .expert_array = routed});
    const auto x = builder.Input(
        ir::Dense(fmt::Encoding::kF32, routed ? ir::ShapeOf({256, 1, 2}) : ir::ShapeOf({256, 2})));
    if (routed) {
      const auto ids = builder.Input(ir::Dense(fmt::Encoding::kI32, ir::ShapeOf({2, 2})));
      builder.Output(builder.MatMulId(w, x, ids));
    } else {
      const std::array sources{w, w, x};
      builder.Output(builder.Fused(ir::FusedKind::kMatMulGlu, sources,
                                   ir::GluParams{.kind = ir::GluKind::kSwiGlu})[0]);
    }
    const auto graph = std::move(builder).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;
    const auto plain = pl::Plan(graph->Clone(), registry, device, {});
    ASSERT_TRUE(plain) << plain.error().detail;
    pl::Policy candidate;
    candidate.numerical_candidates = {pl::NumericalChange::kBlock32I16ProductInput};
    const auto diagnostic = pl::Plan(graph->Clone(), registry, device, candidate);
    ASSERT_TRUE(diagnostic) << diagnostic.error().detail;
    ASSERT_EQ(plain->steps.size(), diagnostic->steps.size());
    for (std::size_t i = 0; i < plain->steps.size(); ++i)
      EXPECT_EQ(plain->steps[i].implementation, diagnostic->steps[i].implementation);
    EXPECT_FALSE(std::ranges::any_of(diagnostic->applied, [](const auto& applied) {
      return applied.pattern == "block32_i16_product";
    }));
  }
}
}  // namespace

TEST(DecodeSelectedRows, SharedI16RealRegistryPreservesEveryProductsQualification) {
  namespace ex = llmp::execution;
  const auto source = de::DecodeResidentSelectedSource().value();
  auto implementations = kg::Implementations();
  const auto decoded = source->Implementations();
  implementations.insert(implementations.end(), decoded.begin(), decoded.end());
  const auto registry =
      ex::Registry::Create(std::move(implementations), kg::MeasuredRanks()).value();
  const pl::DeviceFacts device{
      .device_class = "sm_121", .arch = 121, .features = ex::kBf16Mma | ex::kInt8Mma};
  ir::Builder b;
  b.SetOwner(0);
  b.SetComponent(kWeight.component);
  const auto raw = b.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({128, 4})));
  const auto viewed = b.Reshape(raw, ir::ShapeOf({256, 2}));
  auto norm_role = kWeight;
  norm_role.role = 100;
  const auto norm_weight = b.Weight(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({256})), norm_role);
  const auto normalized = b.RmsNorm(viewed, 1e-6F);
  const auto x = b.Mul(normalized, norm_weight);
  for (unsigned i = 0; i < 3; ++i) {
    auto role = kWeight;
    role.role = static_cast<std::uint16_t>(role.role + i);
    const auto w = b.Weight({.encoding = fmt::Encoding::kQ8_0,
                             .layout = fmt::Layout::kGgmlBlocks,
                             .shape = ir::ShapeOf({256, 128})},
                            role);
    b.Output(b.MatMul(w, x));
  }
  b.Output(raw);  // Observable guard survives all three rewrite rounds.
  const auto graph = std::move(b).Finish().value();
  const auto source_hash = llmp::base::Sha256{}.Update("synthetic shared input source").Finish();
  const auto semantic = llmp::base::Sha256{}.Update("synthetic shared input spec").Finish();
  for (unsigned grants : {0U, 1U, 2U, 3U}) {
    std::vector<pl::NumericalQualification> qualifications;
    for (unsigned i = 0; i < grants; ++i)
      qualifications.push_back(
          {.change = pl::NumericalChange::kBlock32I16ProductInput,
           .evidence = llmp::base::Sha256{}.Update("synthetic shared control").Finish(),
           .source = source_hash,
           .semantic = semantic,
           .stage = 0,
           .component = kWeight.component,
           .anchor = ir::Primitive(ir::Op::kMatMul),
           .arch = 121,
           .min_rows = 2,
           .max_rows = 2,
           .max_k = 256,
           .max_n = 128,
           .exact_shape = true,
           .weight_role = static_cast<std::uint16_t>(kWeight.role + i)});
    const auto numerical = pl::NumericalQualifications::Bind(qualifications, source_hash, semantic);
    ASSERT_TRUE(numerical) << numerical.error();
    const pl::Policy policy{.numerical = *numerical, .active_stage = 0};
    const auto plan = pl::Plan(graph.Clone(), registry, device, policy);
    ASSERT_TRUE(plan) << plan.error().detail;
    EXPECT_NE(std::ranges::find(plan->applied, "rms_norm_mul", &pl::Applied::pattern),
              plan->applied.end());
    EXPECT_EQ(plan->graph.outputs().back(), plan->tensors.at(raw.v));
    EXPECT_EQ(plan->graph.tensor(plan->graph.outputs().back()).shape().ne,
              graph.tensor(raw).shape().ne);
    const auto shared =
        std::ranges::find(plan->applied, "shared_i16_inputs", &pl::Applied::pattern);
    EXPECT_EQ(shared != plan->applied.end(), grants >= 2);
    if (shared != plan->applied.end()) {
      ASSERT_EQ(shared->numerical_proofs.size(), grants);
      EXPECT_FALSE(shared->numerical_candidate);
      for (const auto& proof : shared->numerical_proofs) {
        EXPECT_FALSE(proof.candidate);
        EXPECT_EQ(graph.node(proof.site).key, ir::Primitive(ir::Op::kMatMul));
        EXPECT_EQ(proof.qualification.source, source_hash);
        EXPECT_EQ(proof.qualification.semantic, semantic);
        const auto weight = graph.node(proof.site).source(0);
        const auto* original = std::get_if<ir::WeightRef>(&graph.tensor(weight).binding);
        ASSERT_NE(original, nullptr);
        EXPECT_EQ(proof.qualification.weight_role, original->role);
        EXPECT_EQ(proof.qualification.component, original->component);
      }
      EXPECT_EQ(plan->steps.size(), 5U);
      // The paid plan must have selected an explicit prepare and three dots.
      unsigned prepares = 0, products = 0;
      for (const auto& step : plan->steps) {
        const auto& name = registry.at(step.implementation).name;
        prepares += name == "llmp.decode.prepare_i16.q8_0.ggml_blocks";
        products += name == "llmp.decode.prepared_i16_product.q8_0.ggml_blocks";
      }
      EXPECT_EQ(prepares, 1U);
      EXPECT_EQ(products, grants);
    }
  }
}

TEST(DecodeSelectedRows, Fp8ScalarPagedRowsLowerSuccessfully) {
  auto source = de::RowsSelectedSource();
  ASSERT_TRUE(source);
  const auto impl = (*source)->Implementations();
  const auto fp8 = std::ranges::find(impl, "llmp.decode.rows.fp8_scaled.split",
                                     &llmp::execution::Implementation::name);
  ASSERT_NE(fp8, impl.end());

  const fmt::TensorFormat table_fmt{.encoding = fmt::Encoding::kFp8Scaled,
                                    .params = {.block_rows = static_cast<std::uint32_t>(kTableRows),
                                               .block_cols = static_cast<std::uint32_t>(kWidth)},
                                    .layout = fmt::Layout::kSplit,
                                    .shape = ir::ShapeOf({kWidth, kTableRows})};
  EXPECT_TRUE(ir::RowAddressable(table_fmt));
  EXPECT_EQ(fmt::RowBytes(table_fmt, Role::kCodes), kWidth);
  EXPECT_FALSE(fmt::RowBytes(table_fmt, Role::kBlockScales).has_value());

  kg::TensorArena arena(std::move(*kg::TensorArena::Create(8)));
  auto* ctx = arena.context();
  std::array<kg::SelectedOperand, 2> inputs;
  std::array<kg::SelectedOperand, 1> outputs;
  ir::Node node;

  auto& w = inputs[0];
  w.desc.format = table_fmt;
  w.paged_weight = kWeight;
  w.parts = {{Role::kCodes, kg::Ref(ggml_new_tensor_2d(ctx, GGML_TYPE_I8, kWidth, kRows))},
             {Role::kBlockScales, kg::Ref(ggml_new_tensor_1d(ctx, GGML_TYPE_I8, 4))}};
  for (std::size_t i = 0; i < w.parts.size(); ++i) {
    kg::TensorArena::Bind(kg::TensorOf(w.parts[i].tensor), 0x100000ULL + i * 0x1000ULL);
  }
  w.tensor = w.parts.front().tensor;

  auto& ids = inputs[1];
  ids.desc.format = ir::Dense(fmt::Encoding::kI32, ir::ShapeOf({kRows}));
  ids.desc.nb = ir::NaturalStrides(ids.desc.format);
  ids.tensor = kg::Ref(ggml_new_tensor_1d(ctx, GGML_TYPE_I32, kRows));
  ids.side_rows_component = kWeight.component;
  kg::TensorArena::Bind(kg::TensorOf(ids.tensor), 0x200000ULL);

  auto& out = outputs[0];
  out.desc.format = ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({kWidth, kRows}));
  out.desc.nb = ir::NaturalStrides(out.desc.format);
  out.tensor = kg::Ref(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kWidth, kRows));
  kg::TensorArena::Bind(kg::TensorOf(out.tensor), 0x300000ULL);

  node.key = ir::Primitive(ir::Op::kGetRows);
  node.nsrc = 2;
  node.nout = 1;

  auto call = (*source)->Lower(*fp8, node, inputs, outputs);
  ASSERT_TRUE(call) << call.error().detail;
  EXPECT_EQ((*call)->launches(), 1U);
  EXPECT_EQ((*call)->scratch_bytes(), 0U);
  EXPECT_LE((*call)->host_bytes(), 2048U);
}

TEST(DecodeSelectedRows, Exl3RingRowsLoweringPagedAndResident) {
  auto source = de::RowsSelectedSource();
  ASSERT_TRUE(source) << source.error();
  const auto native = (*source)->Implementations();
  const auto exl3 = std::ranges::find(native, "llmp.decode.rows.exl3.ring",
                                      &llmp::execution::Implementation::name);
  ASSERT_NE(exl3, native.end());

  auto implementations = kg::Implementations();
  implementations.insert(implementations.end(), native.begin(), native.end());
  auto registry = llmp::execution::Registry::Create(implementations);
  ASSERT_TRUE(registry) << registry.error().detail;

  const auto make_format = [](bool ring_signs) {
    return fmt::TensorFormat{.encoding = fmt::Encoding::kExl3Trellis,
                             .params = {.k_bits = 4,
                                        .codebook = fmt::Codebook::kMul1,
                                        .group = kWidth,
                                        .ring_signs = ring_signs},
                             .layout = fmt::Layout::kSplit,
                             .shape = ir::ShapeOf({kWidth, kTableRows})};
  };

  // Direct selected_rows lowering: 1-part paged (exl3_ngram_trellis),
  // 2-part resident (embed_tokens), and 2-part paged with kInputSigns.
  for (const bool ring_signs : {false, true}) {
    const fmt::TensorFormat table_fmt = make_format(ring_signs);
    ASSERT_TRUE(fmt::Validate(table_fmt));
    const auto row_bytes = fmt::RowBytes(table_fmt, Role::kCodes);
    ASSERT_TRUE(row_bytes);
    if (ring_signs) {
      EXPECT_FALSE(fmt::RowBytes(table_fmt, Role::kInputSigns).has_value());
    }
    for (const bool paged : {false, true}) {
      SCOPED_TRACE(std::format("ring_signs={} paged={}", ring_signs, paged));
      kg::TensorArena arena(std::move(*kg::TensorArena::Create(8)));
      auto* ctx = arena.context();
      std::array<kg::SelectedOperand, 2> inputs;
      std::array<kg::SelectedOperand, 1> outputs;
      auto& w = inputs[0];
      w.desc.format = table_fmt;
      const std::int64_t code_rows = paged ? kRows : kTableRows;
      if (paged) w.paged_weight = kWeight;
      w.parts = {{Role::kCodes,
                  kg::Ref(ggml_new_tensor_2d(ctx, GGML_TYPE_I8,
                                             static_cast<std::int64_t>(*row_bytes), code_rows))}};
      if (ring_signs) {
        w.parts.push_back(
            {Role::kInputSigns, kg::Ref(ggml_new_tensor_1d(ctx, GGML_TYPE_I8, kWidth * 2))});
      }
      for (std::size_t i = 0; i < w.parts.size(); ++i) {
        kg::TensorArena::Bind(kg::TensorOf(w.parts[i].tensor), 0x100000ULL + i * 0x1000ULL);
      }
      w.tensor = w.parts.front().tensor;

      auto& ids = inputs[1];
      ids.desc.format = ir::Dense(fmt::Encoding::kI32, ir::ShapeOf({kRows}));
      ids.desc.nb = ir::NaturalStrides(ids.desc.format);
      ids.tensor = kg::Ref(ggml_new_tensor_1d(ctx, GGML_TYPE_I32, kRows));
      if (paged) ids.side_rows_component = kWeight.component;
      kg::TensorArena::Bind(kg::TensorOf(ids.tensor), 0x200000ULL);

      auto& out = outputs[0];
      out.desc.format = ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({kWidth, kRows}));
      out.desc.nb = ir::NaturalStrides(out.desc.format);
      out.tensor = kg::Ref(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kWidth, kRows));
      kg::TensorArena::Bind(kg::TensorOf(out.tensor), 0x300000ULL);

      ir::Node node;
      node.key = ir::Primitive(ir::Op::kGetRows);
      node.nsrc = 2;
      node.nout = 1;

      auto call = (*source)->Lower(*exl3, node, inputs, outputs);
      ASSERT_TRUE(call) << call.error().detail;
      EXPECT_EQ((*call)->launches(), 1U);
      EXPECT_EQ((*call)->scratch_bytes(), 0U);
      EXPECT_LE((*call)->host_bytes(), 2048U);

      if (ring_signs && paged) {
        // Mismatched kInputSigns byte width must refuse.
        kg::TensorOf(w.parts[1].tensor)->ne[0] = kWidth;
        EXPECT_FALSE((*source)->Lower(*exl3, node, inputs, outputs));
      }
    }
  }

  // Full planner + GGML lowering (MakeLeaf + MakeParts + selected_rows):
  // 1-part paged/resident (exl3_ngram_trellis) and 2-part resident/paged (embed_tokens).
  const pl::DeviceFacts device{.device_class = "sm_121", .arch = 121};
  for (const bool ring_signs : {false, true}) {
    for (const bool paged : {false, true}) {
      SCOPED_TRACE(std::format("LowerStep ring_signs={} paged={}", ring_signs, paged));
      ir::Builder builder;
      const auto weight = builder.Weight(make_format(ring_signs), kWeight);
      const auto ids = builder.Input(ir::Dense(fmt::Encoding::kI32, ir::ShapeOf({kRows})));
      const auto output = builder.GetRows(weight, ids);
      builder.Output(output);
      auto graph = std::move(builder).Finish();
      ASSERT_TRUE(graph) << graph.error().detail;

      co::StepWeight step_weight{
          .tensor = weight, .ref = kWeight, .parts = {{"codes", Role::kCodes}}};
      if (ring_signs) step_weight.parts.emplace_back("input_signs", Role::kInputSigns);
      co::StepGraph step{
          .graph = std::move(*graph),
          .inputs = {{.tensor = ids,
                      .kind = paged ? co::InputKind::kSideRows : co::InputKind::kTokens,
                      .component = kWeight.component}},
          .weights = {std::move(step_weight)},
          .state = {},
          .logits = output};

      auto plan = pl::Plan(step.graph.Clone(), *registry, device, {});
      ASSERT_TRUE(plan) << plan.error().detail;
      ASSERT_EQ(plan->steps.size(), 1U);
      EXPECT_EQ(registry->at(plan->steps.front().implementation).name,
                "llmp.decode.rows.exl3.ring");

      const auto shape = Shape();
      const kn::Addresses addresses{
          .weight = {},
          .weight_rows = [paged](const ir::WeightRef& ref) -> std::uint64_t {
            return paged && ref == kWeight ? kRows : 0;
          },
          .state = {},
          .save = {}};
      auto lowered = kg::LowerStep({*plan, step, shape, addresses, kContext}, *registry, {},
                                   {.selected_source = source->get()});
      ASSERT_TRUE(lowered) << lowered.error().detail;
      ASSERT_EQ(lowered->selected.size(), 1U);
    }
  }
}

TEST(DecodeSelectedRows, Nvfp4RowsAcceptsMuse15HiddenSize6656) {
  auto source = de::RowsSelectedSource();
  ASSERT_TRUE(source);
  auto implementations = kg::Implementations();
  const auto native = (*source)->Implementations();
  implementations.insert(implementations.end(), native.begin(), native.end());
  auto registry = llmp::execution::Registry::Create(implementations);
  ASSERT_TRUE(registry.has_value());
  const pl::DeviceFacts device{
      .device_class = "sm_121", .arch = 121, .features = llmp::execution::kBf16Mma};
  const fmt::TensorFormat f{.encoding = fmt::Encoding::kNvfp4,
                            .params = {.tensor_scale = true},
                            .layout = fmt::Layout::kRowInterleaved,
                            .stacked = 1,
                            .shape = ir::ShapeOf({6656, 128})};
  ir::Builder builder;
  builder.SetOwner(0);
  const auto weight = builder.Weight(f, kWeight);
  const auto ids = builder.Input(ir::Dense(fmt::Encoding::kI32, ir::ShapeOf({4})));
  builder.Output(builder.GetRows(weight, ids));
  auto graph = std::move(builder).Finish();
  ASSERT_TRUE(graph) << graph.error().detail;
  auto plan = pl::Plan(graph->Clone(), *registry, device, {});
  ASSERT_TRUE(plan) << plan.error().detail;
  ASSERT_EQ(plan->steps.size(), 1U);
  EXPECT_EQ(registry->at(plan->steps[0].implementation).name, "llmp.nvfp4.get_rows");
}
