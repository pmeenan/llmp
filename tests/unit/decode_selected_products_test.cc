// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "checked.h"
#include "execution/registry.h"
#include "format/tensor_format.h"
#include "ir/builder.h"
#include "kernels/common/composite_source.h"
#include "kernels/common/nvfp4_gemm_band.h"
#include "kernels/decode/fp4_gemm.h"
#include "kernels/decode/fp8_gemm.h"
#include "kernels/decode/implementations.h"
#include "kernels/decode/launch.h"
#include "kernels/decode/operand.h"
#include "kernels/decode/product_rows.h"
#include "kernels/decode/products.h"
#include "kernels/decode/selected_fp8_rows.h"
#include "kernels/decode/selected_i16.h"
#include "kernels/decode/selected_products.h"
#include "kernels/decode/selected_rows.h"
#include "kernels/decode/selected_source.h"
#include "kernels/ggml/capabilities.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/plan_step.h"
#include "kernels/ggml/tensors.h"
#include "planner/plan.h"
#include "planner/policy.h"
#include "providers/fake/fake_device_execution.h"

using llmp::test_support::Checked;

namespace {

namespace de = llmp::kernels::decode;
namespace kg = llmp::kernels::ggml;
namespace ir = llmp::ir;
namespace fmt = llmp::format;
namespace ex = llmp::execution;
namespace pl = llmp::planner;
using Role = fmt::PartRole;

constexpr std::uint32_t kK = 32;
constexpr std::uint32_t kN = 64;
constexpr std::uint32_t kRows = 4;

// Whether this build plans the W4A4 NVFP4 GEMMs for sm_121: they refuse an
// architecture without this build's sm_121a block-scaled code. The
// GPU-agnostic default build has it; one narrowed by LLMP_CUDA_ARCHITECTURES
// may not.
bool Nvfp4GemmBuiltFor121() {
  return kg::CompiledFor(121) && kg::CompiledForBlockScaledMma(121) &&
         de::CompiledForBlockScaledMma(121);
}
constexpr std::string_view kNotBuiltFor121 =
    "plans for sm_121; this build has no sm_121 code (narrow LLMP_CUDA_ARCHITECTURES)";

fmt::TensorFormat AffineWeightFormat() {
  return {.encoding = fmt::Encoding::kAffine,
          .params = {.bits = 4, .group = 32, .scale = fmt::AffineScale::kBF16},
          .layout = fmt::Layout::kSplit,
          .stacked = 1,
          .shape = ir::ShapeOf({kK, kN})};
}

struct SingleProductFixture {
  kg::TensorArena arena;
  std::array<kg::SelectedOperand, 2> inputs{};
  std::array<kg::SelectedOperand, 1> outputs{};
  ir::Node node;

  explicit SingleProductFixture(std::uint32_t rows = kRows)
      : arena(std::move(*kg::TensorArena::Create(8))) {
    auto* c = arena.context();
    auto& w = inputs[0];
    w.desc.format = AffineWeightFormat();
    w.parts = {{Role::kCodes, kg::Ref(ggml_new_tensor_2d(c, GGML_TYPE_I8, 16, kN))},
               {Role::kBlockScales, kg::Ref(ggml_new_tensor_2d(c, GGML_TYPE_I8, 2, kN))},
               {Role::kBiases, kg::Ref(ggml_new_tensor_2d(c, GGML_TYPE_I8, 2, kN))}};
    const std::array<std::uint64_t, 3> addrs{0x100000ULL, 0x101000ULL, 0x102000ULL};
    for (std::size_t i = 0; i < w.parts.size(); ++i) {
      kg::TensorArena::Bind(kg::TensorOf(w.parts[i].tensor), addrs[i]);
    }
    w.tensor = w.parts[0].tensor;

    auto& x = inputs[1];
    x.desc.format = ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({kK, rows}));
    x.desc.nb = ir::NaturalStrides(x.desc.format);
    x.tensor = kg::Ref(ggml_new_tensor_2d(c, GGML_TYPE_F32, kK, rows));
    kg::TensorArena::Bind(kg::TensorOf(x.tensor), 0x200000ULL);

    auto& y = outputs[0];
    y.desc.format = ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({kN, rows}));
    y.desc.nb = ir::NaturalStrides(y.desc.format);
    y.tensor = kg::Ref(ggml_new_tensor_2d(c, GGML_TYPE_F32, kN, rows));
    kg::TensorArena::Bind(kg::TensorOf(y.tensor), 0x300000ULL);

    node.key = ir::Primitive(ir::Op::kMatMul);
    node.nsrc = 2;
    node.nout = 1;
  }
};

struct GluProductFixture {
  kg::TensorArena arena;
  std::array<kg::SelectedOperand, 3> inputs{};
  std::array<kg::SelectedOperand, 1> outputs{};
  ir::Node node;

  explicit GluProductFixture(bool swapped = false) : arena(std::move(*kg::TensorArena::Create(8))) {
    auto* c = arena.context();

    auto& gate = inputs[0];
    gate.desc.format = AffineWeightFormat();
    gate.parts = {{Role::kCodes, kg::Ref(ggml_new_tensor_2d(c, GGML_TYPE_I8, 16, kN))},
                  {Role::kBlockScales, kg::Ref(ggml_new_tensor_2d(c, GGML_TYPE_I8, 2, kN))},
                  {Role::kBiases, kg::Ref(ggml_new_tensor_2d(c, GGML_TYPE_I8, 2, kN))}};
    const std::array<std::uint64_t, 3> gate_addrs{0x100000ULL, 0x101000ULL, 0x102000ULL};
    for (std::size_t i = 0; i < gate.parts.size(); ++i) {
      kg::TensorArena::Bind(kg::TensorOf(gate.parts[i].tensor), gate_addrs[i]);
    }
    gate.tensor = gate.parts[0].tensor;

    auto& up = inputs[1];
    up.desc.format = AffineWeightFormat();
    up.parts = {{Role::kCodes, kg::Ref(ggml_new_tensor_2d(c, GGML_TYPE_I8, 16, kN))},
                {Role::kBlockScales, kg::Ref(ggml_new_tensor_2d(c, GGML_TYPE_I8, 2, kN))},
                {Role::kBiases, kg::Ref(ggml_new_tensor_2d(c, GGML_TYPE_I8, 2, kN))}};
    const std::array<std::uint64_t, 3> up_addrs{0x110000ULL, 0x111000ULL, 0x112000ULL};
    for (std::size_t i = 0; i < up.parts.size(); ++i) {
      kg::TensorArena::Bind(kg::TensorOf(up.parts[i].tensor), up_addrs[i]);
    }
    up.tensor = up.parts[0].tensor;

    auto& x = inputs[2];
    x.desc.format = ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({kK, kRows}));
    x.desc.nb = ir::NaturalStrides(x.desc.format);
    x.tensor = kg::Ref(ggml_new_tensor_2d(c, GGML_TYPE_F32, kK, kRows));
    kg::TensorArena::Bind(kg::TensorOf(x.tensor), 0x200000ULL);

    auto& y = outputs[0];
    y.desc.format = ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({kN, kRows}));
    y.desc.nb = ir::NaturalStrides(y.desc.format);
    y.tensor = kg::Ref(ggml_new_tensor_2d(c, GGML_TYPE_F32, kN, kRows));
    kg::TensorArena::Bind(kg::TensorOf(y.tensor), 0x300000ULL);

    node.key = ir::Fused(ir::FusedKind::kMatMulGlu);
    node.nsrc = 3;
    node.nout = 1;
    node.SetParams(ir::GluParams{.kind = ir::GluKind::kSwiGlu, .swapped = swapped});
  }
};

// A host-only source that records the exact workspace lent to it.
class WorkspaceSource final : public kg::SelectedSource {
 public:
  explicit WorkspaceSource(std::uint64_t bytes, std::string name = {}, bool capturable = false)
      : bytes_(bytes), name_(std::move(name)), capturable_(capturable) {}
  std::vector<ex::Implementation> Implementations() const override {
    if (name_.empty()) return {};
    ex::Implementation implementation{};
    implementation.name = name_;
    implementation.operation = llmp::ir::Primitive(llmp::ir::Op::kAdd);
    implementation.capability =
        ex::Capability{.op = ir::Primitive(ir::Op::kAdd), .capturable = true};
    return {implementation};
  }
  std::vector<ex::TunedShape> Tuning(std::uint32_t) const override { return {}; }
  bool Owns(std::string_view name) const override { return !name_.empty() && name == name_; }
  std::uint64_t persistent_bytes() const override { return bytes_; }
  std::expected<std::unique_ptr<kg::SelectedCall>, kg::KernelFailure> Lower(
      const ex::Implementation&, const ir::Node&, std::span<const kg::SelectedOperand>,
      std::span<const kg::SelectedOperand>) const override {
    class Call final : public kg::SelectedCall {
     public:
      using SelectedCall::SelectedCall;
      std::uint64_t scratch_bytes() const override { return 0; }
      std::uint64_t host_bytes() const override { return sizeof(*this); }
      std::uint64_t launches() const override { return 0; }
      std::expected<std::unique_ptr<kg::BoundSelectedCall>, kg::KernelFailure> Bind(
          const ex::Implementation&, kg::SelectedLaunch&, kg::SelectedWorkspace) const override {
        class Bound final : public kg::BoundSelectedCall {
         public:
          std::expected<void, kg::KernelFailure> Run(llmp::providers::NativeStream) const override {
            return {};
          }
        };
        return std::make_unique<Bound>();
      }
    };
    if (name_.empty()) return std::unexpected(kg::KernelFailure{.detail = "no calls"});
    return std::make_unique<Call>(this);
  }
  std::expected<std::unique_ptr<kg::SelectedLaunch>, kg::KernelFailure> Launch(
      int, llmp::providers::DeviceExecution& execution, llmp::providers::StreamId stream,
      kg::SelectedWorkspace workspace) const override {
    workspaces.push_back(workspace);
    class LaunchState final : public kg::SelectedLaunch {
     public:
      LaunchState(const kg::SelectedSource* owner, llmp::providers::NativeStream native, bool safe)
          : SelectedLaunch(owner, native), safe_(safe) {}
      bool faulted() const override { return false; }
      bool capturable() const override { return safe_; }

     private:
      bool safe_;
    };
    return std::make_unique<LaunchState>(this, *execution.Submission(stream), capturable_);
  }
  mutable std::vector<kg::SelectedWorkspace> workspaces;

 private:
  std::uint64_t bytes_;
  std::string name_;
  bool capturable_;
};

TEST(DecodeSelectedProducts, CompositeCaptureRequiresOnlyTheExactCallsRuntimeOptIn) {
  llmp::providers::fake::FakeDeviceExecution execution;
  const auto stream = execution.CreateStream();
  ASSERT_TRUE(stream);
  const auto unsafe = std::make_shared<WorkspaceSource>(0, "fake.unsafe", false);
  const auto safe = std::make_shared<WorkspaceSource>(0, "fake.safe", true);
  const auto source = llmp::kernels::CompositeSelectedSource(
      {llmp::kernels::CompositeSelectedSource({unsafe}), safe});
  const auto implementations = source->Implementations();
  auto launch = source->Launch(0, execution, *stream, {});
  ASSERT_TRUE(launch);
  EXPECT_FALSE((*launch)->capturable());  // Composite-wide opt-in is conservative.
  ir::Node node;
  auto unsafe_call =
      source->Lower(implementations[0], node, {}, std::span<const kg::SelectedOperand>{});
  auto safe_call =
      source->Lower(implementations[1], node, {}, std::span<const kg::SelectedOperand>{});
  ASSERT_TRUE(unsafe_call);
  ASSERT_TRUE(safe_call);
  EXPECT_FALSE((*unsafe_call)->capturable(**launch));
  EXPECT_TRUE((*safe_call)->capturable(**launch));
  ASSERT_TRUE((*unsafe_call)->Bind(implementations[0], **launch, {}));
  EXPECT_TRUE((*safe_call)->capturable(**launch));
  ASSERT_TRUE((*safe_call)->Bind(implementations[1], **launch, {}));
  EXPECT_FALSE((*unsafe_call)->capturable(**launch));
  auto foreign = safe->Launch(0, execution, *stream, {});
  ASSERT_TRUE(foreign);
  EXPECT_FALSE((*safe_call)->capturable(**foreign));
}

TEST(DecodeSelectedProducts, CompositeWorkspacesAlignAndRefuseInvalidBoundsBeforeAnyChild) {
  llmp::providers::fake::FakeDeviceExecution execution;
  const auto stream = execution.CreateStream();
  ASSERT_TRUE(stream);
  const auto a = std::make_shared<WorkspaceSource>(1);
  const auto b = std::make_shared<WorkspaceSource>(257);
  const auto source = llmp::kernels::CompositeSelectedSource({a, b});
  EXPECT_EQ(source->persistent_bytes(), 768U);
  for (const kg::SelectedWorkspace workspace :
       {kg::SelectedWorkspace{.base = 0x100000, .bytes = 767},
        kg::SelectedWorkspace{.base = 0x100001, .bytes = 768},
        kg::SelectedWorkspace{.base = 0, .bytes = 768},
        kg::SelectedWorkspace{.base = UINT64_MAX - 255, .bytes = 768}}) {
    EXPECT_FALSE(source->Launch(0, execution, *stream, workspace));
    EXPECT_TRUE(a->workspaces.empty());
    EXPECT_TRUE(b->workspaces.empty());
  }
  auto launched = source->Launch(0, execution, *stream, {.base = 0x100000, .bytes = 768});
  ASSERT_TRUE(launched);
  ASSERT_EQ(a->workspaces.size(), 1U);
  ASSERT_EQ(b->workspaces.size(), 1U);
  EXPECT_EQ(a->workspaces[0].base, 0x100000U);
  EXPECT_EQ(a->workspaces[0].bytes, 1U);
  EXPECT_EQ(b->workspaces[0].base, 0x100100U);
  EXPECT_EQ(b->workspaces[0].bytes, 257U);
  // Overflow while rounding a child, and while summing individually valid children.
  for (const auto sizes : {std::array<std::uint64_t, 2>{UINT64_MAX, 1},
                           std::array<std::uint64_t, 2>{UINT64_MAX - 255, 256}}) {
    const auto huge = std::make_shared<WorkspaceSource>(sizes[0]);
    const auto tail = std::make_shared<WorkspaceSource>(sizes[1]);
    const auto overflow = llmp::kernels::CompositeSelectedSource({huge, tail});
    EXPECT_EQ(overflow->persistent_bytes(), UINT64_MAX);
    EXPECT_FALSE(overflow->Launch(0, execution, *stream, {.base = 0, .bytes = UINT64_MAX}));
    EXPECT_TRUE(huge->workspaces.empty());
    EXPECT_TRUE(tail->workspaces.empty());
  }
  const auto fence = execution.Record(*stream);
  ASSERT_TRUE(fence);
  execution.Drain();
  ASSERT_TRUE(execution.Query(*fence));
  EXPECT_TRUE(execution.Release(*fence));
  EXPECT_TRUE(execution.DestroyStream(*stream));
}

TEST(DecodeSelectedProducts, DeclaresAllAffineImplementations) {
  auto source = de::ProductsSelectedSource();
  ASSERT_TRUE(source);
  const auto implementations = (*source)->Implementations();
  std::size_t product_decoders = 0;
  std::size_t no_mma = 0;
  for (std::uint8_t i = 0; i < static_cast<std::uint8_t>(de::DecoderId::kCount); ++i) {
    const auto id = static_cast<de::DecoderId>(i);
    if (id == de::DecoderId::kExl3Ring || id == de::DecoderId::kFitqRows ||
        id == de::DecoderId::kFitqTiles)
      continue;  // rows-only or FITQ (2 product templates: vector + matrix)
    ++product_decoders;
    if (!de::DecoderHasMma(id)) ++no_mma;
  }
  // + 7: the prefill dequant GEMMs (affine split and act-order, F11-2a; GGML
  // NVFP4, Q35PF; split NVFP4, NB-Bolt-74B-SPEED; scale-atoms NVFP4,
  // NB-Lightning-SPEED; Q1_0 and PQ2_0, F9b-SPEED);
  // + 4 the Q1_0 and PQ2_0 Q8 dp4a
  // vector and vector_glu forms (F9b-SPEED); + 4 the affine
  // vector and vector_glu tiles by rows (DevThresh); + 3 the block-FP8
  // prefill GEMM and its fused GLU and residual forms where the build has it
  // (FP8P, XM4), + 1 its GEMM over prepared rows (XM1); + 8 the NVFP4
  // integer forms (XM8c: split and atoms, vector and vector_glu, int8 and
  // FP4 input); + 4 the declared-W4A4 NVFP4 GEMM's (NV4P: plain, residual and
  // prepared; nv4bias: the GLU form); + 1 the affine split fused prefill
  // SwiGLU (kDequantGemmGlu, F12-MLX-SPEED); + 2 the affine split and
  // permuted_split merged sibling projections (kVectorMulti); + 2 Q1_0 and
  // PQ2_0 prepared Q8 products (kPreparedQ8Product); + 1 affine split
  // fused residual (kVectorAdd.rows, 1..kMaxVectorRows); + 9 fused ReLU^2
  // forms (kVectorRelu2: 5 fp8/mxfp8/nvfp4 + 4 NVFP4 W4A8/W4A4); + 1 affine
  // split fused hc_up + HcMixBf16 (kDequantGemmHcMix, W13B); + 8 pre-Blackwell
  // NVFP4 `.rows` forms (split/atoms x vector/vector_glu/vector_add/vector_relu2,
  // W30C); + 2 pre-Ada FP8 prefill forms (kDequantGemm + kDequantGemmGlu, W30C);
  // + 2 W35B forms (kVectorAdd.rows and kDequantGemmGlu for affine.permuted_split);
  // + 2 declared W8A8 FP8 prefill forms (kDequantGemm.w8a8 + kDequantGemmGlu.w8a8);
  // + 2 exact kBf16F32 NVFP4 prefill GLU forms (split + scale_atoms);
  // + 1 prepared I16 fused GLU form (kPreparedI16ProductGlu for q8_0.ggml_blocks);
  // + 2 FITQ product forms (vector.fitq.tiles + matrix.fitq.tiles).
  ASSERT_EQ(implementations.size(), product_decoders * 4 + 9 + 7 + 4 + 4 + 8 + 9 + 1 + 2 + 2 + 1 +
                                        9 + 1 + 8 + 2 + 2 + 2 + 2 + 1 + 2 - no_mma +
                                        (de::fp8::Available() ? 4 : 0) +
                                        (de::fp4::Available() ? 5 : 0));
  EXPECT_TRUE((*source)->Owns("llmp.decode.prepared_i16_product_glu.q8_0.ggml_blocks"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.dequant_gemm_hc_mix.affine.split"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.vector_add.affine.split.rows"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.vector_add.affine.permuted_split.rows"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.dequant_gemm_glu.affine.permuted_split"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.dequant_gemm_glu.nvfp4.split"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.dequant_gemm_glu.nvfp4.scale_atoms"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.vector_relu2.fp8_scaled.split"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.vector_relu2.mxfp8.split"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.vector_relu2.mxfp8.scale_atoms"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.vector_relu2.nvfp4.split"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.vector_relu2.nvfp4.scale_atoms"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.vector_relu2.nvfp4.split.w4a8"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.vector_relu2.nvfp4.split.w4a4"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.vector_relu2.nvfp4.scale_atoms.w4a8"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.vector_relu2.nvfp4.scale_atoms.w4a4"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.prepared_q8_product.q1_0.ggml_blocks"));
  EXPECT_FALSE((*source)->Owns("llmp.decode.prepare_q8_rows.q1_0.ggml_blocks"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.prepared_q8_product.pq2_0.ggml_blocks"));
  EXPECT_FALSE((*source)->Owns("llmp.decode.prepare_q8_rows.pq2_0.ggml_blocks"));
  EXPECT_EQ((*source)->Owns("llmp.decode.fp4_gemm.nvfp4.scale_atoms"), de::fp4::Available());
  EXPECT_EQ((*source)->Owns("llmp.decode.fp4_glu_gemm.nvfp4.scale_atoms"), de::fp4::Available());
  EXPECT_EQ((*source)->Owns("llmp.decode.fp4_gemm_add.nvfp4.scale_atoms"), de::fp4::Available());
  EXPECT_EQ((*source)->Owns("llmp.decode.fp4_gemm_relu2.nvfp4.scale_atoms"), de::fp4::Available());
  EXPECT_EQ((*source)->Owns("llmp.decode.prepared_fp4_gemm.nvfp4.scale_atoms"),
            de::fp4::Available());
  EXPECT_EQ((*source)->Owns("llmp.decode.fp8_gemm.fp8_scaled.split"), de::fp8::Available());
  EXPECT_EQ((*source)->Owns("llmp.decode.fp8_glu_gemm.fp8_scaled.split"), de::fp8::Available());
  EXPECT_EQ((*source)->Owns("llmp.decode.fp8_gemm_add.fp8_scaled.split"), de::fp8::Available());
  EXPECT_EQ((*source)->Owns("llmp.decode.prepared_fp8_gemm.fp8_scaled.split"),
            de::fp8::Available());
  EXPECT_FALSE((*source)->Owns("llmp.decode.prepare_fp8_rows.fp8_scaled.split"));

  EXPECT_TRUE((*source)->Owns("llmp.decode.vector.affine.split"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.vector_glu.affine.split"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.vector.affine.split.rows"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.vector_glu.affine.permuted_split.rows"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.vector.nvfp4.split.rows"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.vector_glu.nvfp4.scale_atoms.rows"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.matrix.affine.split"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.matrix_fma.affine.split"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.dequant_gemm.affine.split"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.dequant_gemm_glu.affine.split"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.dequant_gemm.affine.permuted_split"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.dequant_gemm.nvfp4.split"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.dequant_gemm.nvfp4.scale_atoms"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.dequant_gemm.fp8_scaled.split"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.dequant_gemm.fp8_scaled.split.w8a8"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.dequant_gemm_glu.fp8_scaled.split"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.dequant_gemm_glu.fp8_scaled.split.w8a8"));
  EXPECT_FALSE((*source)->Owns("llmp.decode.grouped.nvfp4.split"));

  EXPECT_TRUE((*source)->ExecutionIdentity().has_value());
  EXPECT_EQ((*source)->persistent_bytes(), 0U);

  auto affine_source = de::ProductsSelectedSource(fmt::Encoding::kAffine);
  ASSERT_TRUE(affine_source);
  // affine.split's six templates (with the prefill GEMM, F11-2a, and fused
  // prefill SwiGLU, F12-MLX-SPEED) and its mixed GLU, and
  // affine.permuted_split's five (D-133), and each one's vector and vector_glu tiles by rows
  // (DevThresh), plus affine.split's merged sibling projections (kVectorMulti)
  // and fused residual (kVectorAdd.rows, 1..kMaxVectorRows).
  EXPECT_EQ((*affine_source)->Implementations().size(), 22U);
  EXPECT_TRUE((*source)->Owns("llmp.decode.vector.affine.permuted_split"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.vector_glu.affine.permuted_split"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.matrix.affine.permuted_split"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.matrix_fma.affine.permuted_split"));

  auto nvfp4_source = de::ProductsSelectedSource(fmt::Encoding::kNvfp4);
  ASSERT_TRUE(nvfp4_source);
  // Four decoders' vector, vector_glu, matrix and matrix_fma, two mixed GLUs,
  // the GGML-blocks, split, and scale-atoms NVFP4 dequant GEMMs (Q35PF,
  // NB-Bolt-74B-SPEED, NB-Lightning-SPEED),
  // the integer forms (XM8c: split and atoms, product and GLU, int8 and FP4
  // input), the 6 fused residual forms (split/atoms + w4a8/w4a4), the 6 fused
  // ReLU^2 forms (split/atoms + w4a8/w4a4), the 8 pre-Blackwell `.rows` forms
  // (split/atoms x vector/vector_glu/vector_add/vector_relu2), the 2 exact
  // kBf16F32 prefill GLU forms (split + scale_atoms), and the
  // declared-W4A4 GEMM's plain, residual, relu2, prepared and GLU forms over scale
  // atoms (NV4P, nv4bias), where the build has it.
  EXPECT_EQ((*nvfp4_source)->Implementations().size(),
            4U * 4U + 2U + 3U + 8U + 6U + 6U + 8U + 2U + (de::fp4::Available() ? 5U : 0U));
  EXPECT_TRUE((*nvfp4_source)->Owns("llmp.decode.vector.nvfp4.scale_atoms.w4a4"));
  EXPECT_TRUE((*nvfp4_source)->Owns("llmp.decode.vector_add.nvfp4.scale_atoms.w4a4"));
  EXPECT_TRUE((*nvfp4_source)->Owns("llmp.decode.vector_relu2.nvfp4.scale_atoms.w4a4"));
  EXPECT_TRUE((*nvfp4_source)->Owns("llmp.decode.vector_glu.nvfp4.split.w4a8"));

  auto fp8_source = de::ProductsSelectedSource(fmt::Encoding::kFp8Scaled);
  ASSERT_TRUE(fp8_source);
  EXPECT_EQ((*fp8_source)->Implementations().size(), 10U + (de::fp8::Available() ? 4U : 0U));
  EXPECT_TRUE((*source)->Owns("llmp.decode.vector.fp8_scaled.split"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.vector_glu.fp8_scaled.split"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.matrix.fp8_scaled.split"));
  EXPECT_TRUE((*source)->Owns("llmp.decode.matrix_fma.fp8_scaled.split"));
}

TEST(DecodeSelectedProducts, VectorAffineLowersSuccessfully) {
  auto source = de::ProductsSelectedSource();
  ASSERT_TRUE(source);
  const auto impls = (*source)->Implementations();
  const auto at =
      std::ranges::find(impls, "llmp.decode.vector.affine.split", &ex::Implementation::name);
  ASSERT_NE(at, impls.end());

  SingleProductFixture f(kRows);
  auto call = (*source)->Lower(*at, f.node, f.inputs, f.outputs);
  ASSERT_TRUE(call) << call.error().detail;
  EXPECT_EQ((*call)->scratch_bytes(), 0U);
  EXPECT_EQ((*call)->launches(), 1U);
}

TEST(DecodeSelectedProducts, VectorGluAffineLowersSuccessfully) {
  auto source = de::ProductsSelectedSource();
  ASSERT_TRUE(source);
  const auto impls = (*source)->Implementations();
  const auto at =
      std::ranges::find(impls, "llmp.decode.vector_glu.affine.split", &ex::Implementation::name);
  ASSERT_NE(at, impls.end());

  for (const bool swapped : {false, true}) {
    GluProductFixture f(swapped);
    auto call = (*source)->Lower(*at, f.node, f.inputs, f.outputs);
    ASSERT_TRUE(call) << call.error().detail;
    EXPECT_EQ((*call)->scratch_bytes(), 0U);
    EXPECT_EQ((*call)->launches(), 1U);
  }
}

TEST(DecodeSelectedProducts, MatrixAffineAcceptsLargeRows) {
  auto source = de::ProductsSelectedSource();
  ASSERT_TRUE(source);
  const auto impls = (*source)->Implementations();

  const auto vec_at =
      std::ranges::find(impls, "llmp.decode.vector.affine.split", &ex::Implementation::name);
  const auto mat_at =
      std::ranges::find(impls, "llmp.decode.matrix.affine.split", &ex::Implementation::name);
  const auto fma_at =
      std::ranges::find(impls, "llmp.decode.matrix_fma.affine.split", &ex::Implementation::name);
  ASSERT_NE(vec_at, impls.end());
  ASSERT_NE(mat_at, impls.end());
  ASSERT_NE(fma_at, impls.end());

  SingleProductFixture f(32);  // 32 rows > 16 (max vector rows)

  auto vec_call = (*source)->Lower(*vec_at, f.node, f.inputs, f.outputs);
  EXPECT_FALSE(vec_call.has_value());

  auto mat_call = (*source)->Lower(*mat_at, f.node, f.inputs, f.outputs);
  ASSERT_TRUE(mat_call) << mat_call.error().detail;

  auto fma_call = (*source)->Lower(*fma_at, f.node, f.inputs, f.outputs);
  ASSERT_TRUE(fma_call) << fma_call.error().detail;
}

// F7c: an NVFP4 weight's vector kernels (either layout) take at most the
// GB10's measured rows (launch.h Nvfp4VectorRows) outside a D-092 verify
// plan: 7 from N 5120, 15 below; a verify
// plan (row-invariant) and an unmeasured device keep 16.
TEST(DecodeSelectedProducts, Nvfp4VectorKernelsKeepTheirMeasuredRowBands) {
  if (!de::CompiledFor(121)) GTEST_SKIP() << kNotBuiltFor121;
  auto source = de::ProductsSelectedSource(fmt::Encoding::kNvfp4);
  ASSERT_TRUE(source);
  const auto impls = (*source)->Implementations();
  for (const auto layout : {fmt::Layout::kSplit, fmt::Layout::kScaleAtoms}) {
    const std::string name = layout == fmt::Layout::kSplit ? "llmp.decode.vector.nvfp4.split"
                                                           : "llmp.decode.vector.nvfp4.scale_atoms";
    const auto at = std::ranges::find(impls, name, &ex::Implementation::name);
    ASSERT_NE(at, impls.end()) << name;
    const auto accepts = [&](std::uint64_t n, std::uint64_t rows, std::uint32_t arch,
                             bool row_invariant) {
      std::array<ex::OperandFormat, 2> operands{};
      operands[0] = {
          .operand = 0, .encoding = fmt::Encoding::kNvfp4, .layout = layout, .ne = {5120, n, 1, 1}};
      operands[0].params.tensor_scale = true;
      operands[1] = {.operand = 1, .ne = {5120, rows, 1, 1}};
      ex::CapabilityQuery q{.op = llmp::ir::Primitive(llmp::ir::Op::kMatMul),
                            .operands = operands,
                            .rows = rows,
                            .k = 5120,
                            .n = n,
                            .arch = arch,
                            .features = ex::FeaturesForArch(arch),
                            .row_invariant = row_invariant};
      return at->capability->accepts(q);
    };
    EXPECT_TRUE(accepts(5120, 7, 121, false)) << name;
    EXPECT_FALSE(accepts(5120, 8, 121, false)) << name;
    EXPECT_TRUE(accepts(2048, 15, 121, false)) << name;
    EXPECT_FALSE(accepts(2048, 16, 121, false)) << name;
    EXPECT_TRUE(accepts(5120, 16, 121, true)) << name;
    EXPECT_TRUE(accepts(1024, 15, 121, false)) << name;
    EXPECT_FALSE(accepts(1024, 16, 121, false)) << name;
    // The tiles take the rows the vector kernels give up.
    const std::string tiles = layout == fmt::Layout::kSplit
                                  ? "llmp.decode.matrix.nvfp4.split"
                                  : "llmp.decode.matrix.nvfp4.scale_atoms";
    const auto tiles_at = std::ranges::find(impls, tiles, &ex::Implementation::name);
    ASSERT_NE(tiles_at, impls.end()) << tiles;
    std::array<ex::OperandFormat, 2> operands{};
    operands[0] = {.operand = 0,
                   .encoding = fmt::Encoding::kNvfp4,
                   .layout = layout,
                   .ne = {5120, 5120, 1, 1}};
    operands[0].params.tensor_scale = true;
    operands[1] = {.operand = 1, .ne = {5120, 8, 1, 1}};
    const ex::CapabilityQuery q{.op = llmp::ir::Primitive(llmp::ir::Op::kMatMul),
                                .operands = operands,
                                .rows = 8,
                                .k = 5120,
                                .n = 5120,
                                .arch = 121};
    EXPECT_TRUE(tiles_at->capability->accepts == nullptr || tiles_at->capability->accepts(q))
        << tiles;
  }
  EXPECT_EQ(de::Nvfp4VectorRows(ex::FeaturesForArch(86), std::uint64_t{1} << 30U),
            de::kMaxVectorRows);
  EXPECT_EQ(de::GroupedVectorRows(de::DecoderId::kNvfp4Split, 2048U), 8U);
  EXPECT_EQ(de::GroupedVectorRows(de::DecoderId::kNvfp4Atoms, 2048U), 8U);
}

// Q35PF/Q35-DQ: GGML NVFP4's dequant GEMM (re-gated on main's own spread, on) takes
// prefill rows on the GB10 only (the device it was measured on) and never a
// tensor-scaled weight (the GEMM's sum applies no tensor scale); the tiles keep
// the rest.
TEST(DecodeSelectedProducts, GgmlNvfp4DequantGemmIsGb10OnlyAndNeverTensorScaled) {
  if (!de::CompiledFor(121)) GTEST_SKIP() << kNotBuiltFor121;
  auto source = de::ProductsSelectedSource(fmt::Encoding::kNvfp4);
  ASSERT_TRUE(source);
  const auto impls = (*source)->Implementations();
  const auto at = std::ranges::find(impls, "llmp.decode.dequant_gemm.nvfp4.ggml_nvfp4_blocks",
                                    &ex::Implementation::name);
  ASSERT_NE(at, impls.end());
  ASSERT_NE(at->capability->accepts, nullptr);
  const auto accepts = [&](std::uint32_t arch, bool tensor_scale,
                           fmt::Encoding out_enc = fmt::Encoding::kF32) {
    std::array<ex::OperandFormat, 3> operands{};
    operands[0] = {.operand = 0,
                   .encoding = fmt::Encoding::kNvfp4,
                   .layout = fmt::Layout::kGgmlNvfp4Blocks,
                   .ne = {2560, 9216, 1, 1}};
    operands[0].params.tensor_scale = tensor_scale;
    operands[1] = {.operand = 1, .ne = {2560, 4096, 1, 1}};
    operands[2] = {.operand = ex::kOutputOperand,
                   .encoding = out_enc,
                   .layout = fmt::Layout::kDense,
                   .ne = {9216, 4096, 1, 1}};
    const ex::CapabilityQuery q{.op = llmp::ir::Primitive(llmp::ir::Op::kMatMul),
                                .operands = operands,
                                .rows = 4096,
                                .k = 2560,
                                .n = 9216,
                                .arch = arch,
                                .features = ex::FeaturesForArch(arch)};
    return at->capability->accepts(q);
  };
  EXPECT_TRUE(accepts(121, false));  // Q35-DQ re-gate
  EXPECT_TRUE(accepts(121, false, fmt::Encoding::kBF16));
  EXPECT_FALSE(accepts(121, true));
  EXPECT_EQ(accepts(86, false), de::CompiledFor(86));
  EXPECT_EQ(accepts(86, false, fmt::Encoding::kBF16), de::CompiledFor(86));
  EXPECT_FALSE(accepts(75, false));
  EXPECT_FALSE(accepts(0, false));
}

// Q35-MLX-PF2: bf16_inputs shares one BF16 conversion across sibling BF16-activation
// kDequantGemm products at prefill rows (>= kDequantGemmMinRows), skips lone quantized
// products, skips F16-activation weights, and skips below the dequant GEMM threshold.
TEST(DecodeSelectedProducts, AffineDequantGemmSharesBf16InputAcrossSiblingProducts) {
  if (!de::CompiledFor(121)) GTEST_SKIP() << kNotBuiltFor121;
  std::vector<ex::Implementation> impls = kg::PlanningImplementations();
  for (auto& impl : de::Implementations()) impls.push_back(std::move(impl));
  auto created = ex::Registry::Create(std::move(impls));
  ASSERT_TRUE(created);
  const ex::Registry registry = std::move(*created);
  const pl::DeviceFacts gb10{.device_class = "sm_121", .arch = 121, .features = ex::kBf16Mma};

  const auto run_plan = [&](std::uint64_t rows, int siblings,
                            bool f16_activations) -> std::expected<pl::StepPlan, pl::PlanFailure> {
    fmt::TensorFormat w{.encoding = fmt::Encoding::kAffine,
                        .layout = fmt::Layout::kSplit,
                        .stacked = 1,
                        .shape = {.ne = {2048, 1024, 1, 1}, .rank = 2}};
    w.params.bits = 4;
    w.params.group = 64;
    w.params.scale = fmt::AffineScale::kBF16;
    w.params.f16_activations = f16_activations;
    ir::Builder b;
    const auto x = b.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({2048, rows})));
    // Keep product outputs non-external (bf16_inputs skips external outputs).
    ir::TensorId acc{};
    for (int i = 0; i < siblings; ++i) {
      const auto weight = b.Weight(w, ir::WeightRef{.role = static_cast<std::uint16_t>(i)});
      const auto y = b.MatMul(weight, x);
      acc = i == 0 ? b.Scale(y, 1.0f) : b.Add(acc, y);
    }
    b.Output(acc);
    auto g = std::move(b).Finish();
    if (!g) return std::unexpected(pl::PlanFailure{.detail = g.error().detail});
    pl::Policy policy;
    pl::Canonicalize(policy);
    return pl::Plan(std::move(*g), registry, gb10, policy);
  };

  // Two sibling BF16 affine products at 512 rows share one bf16_inputs conversion.
  const auto shared = run_plan(de::kDequantGemmMinRows, 2, false);
  ASSERT_TRUE(shared) << shared.error().detail;
  EXPECT_TRUE(std::ranges::any_of(shared->applied,
                                  [](const auto& a) { return a.pattern == "bf16_inputs"; }));
  int bf16_dequant = 0;
  for (const auto& step : shared->steps) {
    if (registry.at(step.implementation).name == "llmp.decode.dequant_gemm.affine.split")
      ++bf16_dequant;
  }
  EXPECT_EQ(bf16_dequant, 2);

  // Lone affine product converts in its own scratch (no bf16_inputs rewrite).
  const auto lone = run_plan(de::kDequantGemmMinRows, 1, false);
  ASSERT_TRUE(lone) << lone.error().detail;
  EXPECT_FALSE(
      std::ranges::any_of(lone->applied, [](const auto& a) { return a.pattern == "bf16_inputs"; }));

  // F16-activation affine weights never take bf16_inputs.
  const auto f16 = run_plan(de::kDequantGemmMinRows, 2, true);
  ASSERT_TRUE(f16) << f16.error().detail;
  EXPECT_FALSE(
      std::ranges::any_of(f16->applied, [](const auto& a) { return a.pattern == "bf16_inputs"; }));

  // Below kDequantGemmMinRows, tiles are incumbent so bf16_inputs does not fire.
  const auto small = run_plan(64, 2, false);
  ASSERT_TRUE(small) << small.error().detail;
  EXPECT_FALSE(std::ranges::any_of(small->applied,
                                   [](const auto& a) { return a.pattern == "bf16_inputs"; }));
}

// F7c: the planner over the GB10's whole registry (the ggml family's
// declarations and the decode family) finds a product for every row count
// of a dense NVFP4 weight in either layout, and the band edges move it
// from the vector kernels to the tiles exactly at launch.h's
// Nvfp4VectorRows (7 from N 5120, 15 below); a D-092 verify
// plan keeps the vector kernels to 16 rows; a checkpoint-declared W4A4
// weight in the split layout takes llmp.nvfp4.gemm.cutlass from
// Nvfp4GemmMinRows (4 from N 5120, 5 below). No row count is left without a
// kernel.
TEST(DecodeSelectedProducts, Nvfp4PlannerCoversEveryRowAcrossTheBands) {
  if (!Nvfp4GemmBuiltFor121()) GTEST_SKIP() << kNotBuiltFor121;
  std::vector<ex::Implementation> impls = kg::PlanningImplementations();
  for (auto& impl : de::Implementations()) impls.push_back(std::move(impl));
  auto created = ex::Registry::Create(std::move(impls));
  ASSERT_TRUE(created);
  const ex::Registry registry = std::move(*created);
  const pl::DeviceFacts gb10{
      .device_class = "sm_121", .arch = 121, .features = ex::FeaturesForArch(121)};
  struct Choice {
    std::string name;
    std::string refusal;
  };
  const auto chosen = [&](fmt::Layout layout, std::uint64_t n, std::uint64_t rows,
                          bool row_invariant, bool declared) -> Choice {
    fmt::TensorFormat w{.encoding = fmt::Encoding::kNvfp4,
                        .layout = layout,
                        .shape = {.ne = {5120, n, 1, 1}, .rank = 2}};
    w.params.tensor_scale = true;
    w.params.fp4_inputs = declared;
    ir::Builder b;
    const auto x = b.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({5120, rows})));
    const auto wt = b.Weight(w, ir::WeightRef{});
    b.Output(b.MatMul(wt, x));
    auto g = std::move(b).Finish();
    if (!g) return {.name = {}, .refusal = "graph"};
    pl::Policy policy;
    policy.row_invariant = row_invariant;
    policy.products.declared_fp4_inputs = declared;
    pl::Canonicalize(policy);
    auto plan = pl::Plan(std::move(*g), registry, gb10, policy);
    if (!plan) return {.name = {}, .refusal = plan.error().detail};
    for (const auto& step : plan->steps)
      for (const auto id : step.nodes)
        if (plan->graph.node(id).key == ir::Primitive(ir::Op::kMatMul))
          return {.name = std::string(registry.at(step.implementation).name), .refusal = {}};
    return {.name = {}, .refusal = "no product step"};
  };
  const std::string gemm(kg::kNvfp4GemmName);
  for (const auto layout : {fmt::Layout::kSplit, fmt::Layout::kScaleAtoms}) {
    const std::string suffix = layout == fmt::Layout::kSplit ? "split" : "scale_atoms";
    const std::string vector = "llmp.decode.vector.nvfp4." + suffix;
    const std::string tiles = "llmp.decode.matrix.nvfp4." + suffix;
    for (const std::uint64_t n : {std::uint64_t{1024}, std::uint64_t{5120}}) {
      const std::uint32_t band = de::Nvfp4VectorRows(ex::FeaturesForArch(121), n);
      EXPECT_EQ(band, n == 5120 ? 7U : 15U);
      for (std::uint64_t rows = 1; rows <= 18; ++rows) {
        SCOPED_TRACE(std::format("{} N {} rows {}", suffix, n, rows));
        const Choice plain = chosen(layout, n, rows, false, false);
        EXPECT_EQ(plain.name, rows <= band ? vector : tiles) << plain.refusal;
        const Choice verify = chosen(layout, n, rows, true, false);
        EXPECT_EQ(verify.name, rows <= de::kMaxVectorRows ? vector : tiles) << verify.refusal;
        const Choice declared = chosen(layout, n, rows, false, true);
        // F7f: the W4A4 GEMM reads split scales or stored scale atoms;
        // NV4P: stored atoms take the decode module's form of it past the
        // policy's decode rows (it takes a transient workspace; the same
        // arithmetic, its fused and prepared forms beside it).
        const std::string declared_gemm =
            layout == fmt::Layout::kScaleAtoms && de::fp4::Available()
                ? std::string("llmp.decode.fp4_gemm.nvfp4.scale_atoms")
                : gemm;
        const std::string expect_declared = rows >= llmp::kernels::Nvfp4GemmMinRows(n, layout, 5120)
                                                ? declared_gemm
                                                : (rows <= band ? vector : tiles);
        EXPECT_EQ(declared.name, expect_declared) << declared.refusal;
        // A D-092 verify of a declared weight keeps the vector kernels (the
        // GEMM is not row-invariant): each row the one-row step's kernel.
        const Choice declared_verify = chosen(layout, n, rows, true, true);
        EXPECT_EQ(declared_verify.name, rows <= de::kMaxVectorRows ? vector : tiles)
            << declared_verify.refusal;
      }
      for (const std::uint64_t rows : {std::uint64_t{64}, std::uint64_t{2048}}) {
        SCOPED_TRACE(std::format("{} N {} rows {}", suffix, n, rows));
        const Choice plain = chosen(layout, n, rows, false, false);
        EXPECT_FALSE(plain.name.empty()) << plain.refusal;
        EXPECT_NE(plain.name, vector);
        // NV4P: a declared weight in atoms takes the decode module's GEMM.
        const Choice declared = chosen(layout, n, rows, false, true);
        EXPECT_EQ(declared.name, layout == fmt::Layout::kScaleAtoms && de::fp4::Available()
                                     ? std::string("llmp.decode.fp4_gemm.nvfp4.scale_atoms")
                                     : gemm)
            << declared.refusal;
      }
    }
  }
}

TEST(DecodeSelectedProducts, Nvfp4W4A4DownProjAndVectorAddPlannerSelection) {
  if (!de::CompiledFor(121)) GTEST_SKIP() << kNotBuiltFor121;
  std::vector<ex::Implementation> impls = kg::PlanningImplementations();
  for (auto& impl : de::Implementations()) impls.push_back(std::move(impl));
  auto created = ex::Registry::Create(std::move(impls));
  ASSERT_TRUE(created);
  const ex::Registry registry = std::move(*created);
  const pl::DeviceFacts gb10{
      .device_class = "sm_121", .arch = 121, .features = ex::FeaturesForArch(121)};
  const auto plan_impl = [&](const fmt::TensorFormat& w, std::uint64_t rows, bool with_add,
                             bool declared_fp4) -> std::string {
    ir::Builder b;
    const auto x = b.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({w.shape.ne[0], rows})));
    const auto wt = b.Weight(w, ir::WeightRef{});
    auto out = b.MatMul(wt, x);
    if (with_add) {
      const auto res = b.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({w.shape.ne[1], rows})));
      out = b.Add(out, res);
    }
    b.Output(out);
    auto g = std::move(b).Finish();
    if (!g) return {};
    pl::Policy policy;
    policy.products.declared_fp4_inputs = declared_fp4;
    pl::Canonicalize(policy);
    auto plan = pl::Plan(std::move(*g), registry, gb10, policy);
    if (!plan) return {};
    const auto target_key =
        with_add ? ir::Fused(ir::FusedKind::kMatMulAdd) : ir::Primitive(ir::Op::kMatMul);
    for (const auto& step : plan->steps)
      for (const auto id : step.nodes)
        if (plan->graph.node(id).key == target_key)
          return std::string(registry.at(step.implementation).name);
    return {};
  };

  fmt::TensorFormat down{.encoding = fmt::Encoding::kNvfp4,
                         .layout = fmt::Layout::kScaleAtoms,
                         .shape = {.ne = {17408, 5120, 1, 1}, .rank = 2}};
  down.params.tensor_scale = true;
  down.params.fp4_inputs = true;
  for (const std::uint64_t r :
       {std::uint64_t{1}, std::uint64_t{2}, std::uint64_t{3}, std::uint64_t{4}}) {
    EXPECT_EQ(plan_impl(down, r, false, true), "llmp.decode.vector.nvfp4.scale_atoms.w4a4");
    EXPECT_EQ(plan_impl(down, r, true, true), "llmp.decode.vector_add.nvfp4.scale_atoms.w4a4");
  }
  const std::string gemm_name = de::fp4::Available()
                                    ? std::string("llmp.decode.fp4_gemm.nvfp4.scale_atoms")
                                    : std::string(kg::kNvfp4GemmName);
  if (Nvfp4GemmBuiltFor121()) EXPECT_EQ(plan_impl(down, 5, false, true), gemm_name);

  fmt::TensorFormat fp8{.encoding = fmt::Encoding::kFp8Scaled,
                        .layout = fmt::Layout::kSplit,
                        .shape = {.ne = {5120, 5120, 1, 1}, .rank = 2}};
  fp8.params.block_rows = 5120;
  fp8.params.block_cols = 5120;
  for (const std::uint64_t r : {std::uint64_t{1}, std::uint64_t{2}, std::uint64_t{4}}) {
    EXPECT_EQ(plan_impl(fp8, r, true, false), "llmp.decode.vector_add.fp8_scaled.split");
  }

  // Zero-point affine split gets fused vector_add across 1..16 rows (and not 17).
  fmt::TensorFormat affine_zp{.encoding = fmt::Encoding::kAffine,
                              .layout = fmt::Layout::kSplit,
                              .shape = {.ne = {5120, 5120, 1, 1}, .rank = 2}};
  affine_zp.params.bits = 4;
  affine_zp.params.group = 128;
  affine_zp.params.scale = fmt::AffineScale::kBF16;
  affine_zp.params.zero_point = true;
  affine_zp.params.f16_activations = false;
  for (const std::uint64_t r : {std::uint64_t{1}, std::uint64_t{2}, std::uint64_t{4},
                                std::uint64_t{8}, std::uint64_t{12}, std::uint64_t{16}}) {
    EXPECT_EQ(plan_impl(affine_zp, r, true, false), "llmp.decode.vector_add.affine.split.rows")
        << "zp rows=" << r;
  }
  EXPECT_NE(plan_impl(affine_zp, 17, true, false), "llmp.decode.vector_add.affine.split.rows");

  // MLX 4-bit bias-mode BF16 affine split gets fused vector_add at rows=1
  // (AffineBf16OffsetM1Kernel) and leaves rows=2..16 unfused so Round 1's
  // bf16_vector_product can seal kBf16F32 (1-part BF16 MMA) without regressing
  // to 2-part F16.
  fmt::TensorFormat affine_mlx{.encoding = fmt::Encoding::kAffine,
                               .layout = fmt::Layout::kSplit,
                               .shape = {.ne = {5120, 5120, 1, 1}, .rank = 2}};
  affine_mlx.params.bits = 4;
  affine_mlx.params.group = 64;
  affine_mlx.params.scale = fmt::AffineScale::kBF16;
  affine_mlx.params.zero_point = false;
  affine_mlx.params.f16_activations = false;
  EXPECT_EQ(plan_impl(affine_mlx, 1, true, false), "llmp.decode.vector_add.affine.split.rows");
  for (const std::uint64_t r :
       {std::uint64_t{2}, std::uint64_t{4}, std::uint64_t{8}, std::uint64_t{16}}) {
    EXPECT_EQ(plan_impl(affine_mlx, r, true, false), "") << "mlx rows=" << r;
  }

  // Lowering llmp.decode.vector_add.affine.split.rows reserves the same
  // non-zero AffineVectorScratch workspace as llmp.decode.vector.affine.split.rows.
  auto source = de::ProductsSelectedSource(fmt::Encoding::kAffine);
  ASSERT_TRUE(source);
  const auto src_impls = (*source)->Implementations();
  const auto vec_at = std::ranges::find(src_impls, "llmp.decode.vector.affine.split.rows",
                                        &ex::Implementation::name);
  const auto vec_add_at = std::ranges::find(src_impls, "llmp.decode.vector_add.affine.split.rows",
                                            &ex::Implementation::name);
  ASSERT_NE(vec_at, src_impls.end());
  ASSERT_NE(vec_add_at, src_impls.end());
  auto arena = std::move(*kg::TensorArena::Create(16));
  auto* ctx = arena.context();
  constexpr std::uint64_t kWsK = 512, kWsN = 64, kWsRows = 4;
  kg::SelectedOperand ws_w{};
  ws_w.desc.format = affine_zp;
  ws_w.desc.format.shape = {.ne = {kWsK, kWsN, 1, 1}, .rank = 2};
  ws_w.parts = {
      {Role::kCodes, kg::Ref(ggml_new_tensor_2d(ctx, GGML_TYPE_I8, kWsK / 2, kWsN))},
      {Role::kBlockScales, kg::Ref(ggml_new_tensor_2d(ctx, GGML_TYPE_I8, (kWsK / 128) * 2, kWsN))},
      {Role::kZeros, kg::Ref(ggml_new_tensor_2d(ctx, GGML_TYPE_I8, (kWsK / 128) / 2, kWsN))}};
  for (std::size_t i = 0; i < ws_w.parts.size(); ++i) {
    kg::TensorArena::Bind(kg::TensorOf(ws_w.parts[i].tensor), 0x100000ULL + (i * 0x10000ULL));
  }
  ws_w.tensor = ws_w.parts[0].tensor;
  kg::SelectedOperand ws_x{};
  ws_x.desc.format = ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({kWsK, kWsRows}));
  ws_x.desc.nb = ir::NaturalStrides(ws_x.desc.format);
  ws_x.tensor = kg::Ref(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kWsK, kWsRows));
  kg::TensorArena::Bind(kg::TensorOf(ws_x.tensor), 0x200000ULL);
  kg::SelectedOperand ws_y{};
  ws_y.desc.format = ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({kWsN, kWsRows}));
  ws_y.desc.nb = ir::NaturalStrides(ws_y.desc.format);
  ws_y.tensor = kg::Ref(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kWsN, kWsRows));
  kg::TensorArena::Bind(kg::TensorOf(ws_y.tensor), 0x300000ULL);
  ir::Node vec_node{};
  vec_node.key = ir::Primitive(ir::Op::kMatMul);
  vec_node.nsrc = 2;
  vec_node.nout = 1;
  ir::Node add_node{};
  add_node.key = ir::Fused(ir::FusedKind::kMatMulAdd);
  add_node.nsrc = 3;
  add_node.nout = 1;
  const std::array<kg::SelectedOperand, 2> vec_inputs{ws_w, ws_x};
  const std::array<kg::SelectedOperand, 3> add_inputs{ws_w, ws_x, ws_y};
  const std::array<kg::SelectedOperand, 1> ws_outputs{ws_y};
  auto vec_call = (*source)->Lower(*vec_at, vec_node, vec_inputs, ws_outputs);
  auto add_call = (*source)->Lower(*vec_add_at, add_node, add_inputs, ws_outputs);
  ASSERT_TRUE(vec_call) << vec_call.error().detail;
  ASSERT_TRUE(add_call) << add_call.error().detail;
  EXPECT_GT((*add_call)->scratch_bytes(), 0U);
  EXPECT_EQ((*add_call)->scratch_bytes(), (*vec_call)->scratch_bytes());
}

TEST(DecodeSelectedProducts, AffineGroup32SiblingProductsSelectedAsVectorMulti) {
  if (!de::CompiledFor(121)) GTEST_SKIP() << kNotBuiltFor121;
  std::vector<ex::Implementation> impls = kg::PlanningImplementations();
  for (auto& impl : de::Implementations()) impls.push_back(std::move(impl));
  auto created = ex::Registry::Create(std::move(impls));
  ASSERT_TRUE(created);
  const ex::Registry registry = std::move(*created);
  const pl::DeviceFacts gb10{
      .device_class = "sm_121", .arch = 121, .features = ex::FeaturesForArch(121)};

  const auto make_weight = [](std::uint64_t k, std::uint64_t n, std::uint32_t group,
                              bool zero_point) {
    fmt::TensorFormat w{.encoding = fmt::Encoding::kAffine,
                        .layout = fmt::Layout::kSplit,
                        .shape = {.ne = {k, n, 1, 1}, .rank = 2}};
    w.params.bits = 4;
    w.params.group = group;
    w.params.scale = fmt::AffineScale::kBF16;
    w.params.zero_point = zero_point;
    w.params.f16_activations = false;
    return w;
  };
  const auto plan_multi = [&](std::uint32_t group, bool zero_point, ir::ProductArithmetic arith,
                              std::uint64_t rows, bool expect_plan = true) -> std::string {
    ir::Builder b;
    const auto x = b.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({1024, rows})));
    const ir::ProductParams params{.accumulate = ir::Accumulate::kF32, .arithmetic = arith};
    const auto w0 = b.Weight(make_weight(1024, 512, group, zero_point), ir::WeightRef{.role = 0});
    const auto w1 = b.Weight(make_weight(1024, 256, group, zero_point), ir::WeightRef{.role = 1});
    const auto w2 = b.Weight(make_weight(1024, 48, group, zero_point), ir::WeightRef{.role = 2});
    b.Output(b.MatMul(w0, x, params));
    b.Output(b.MatMul(w1, x, params));
    b.Output(b.MatMul(w2, x, params));
    auto g = std::move(b).Finish();
    EXPECT_TRUE(g) << (g ? "" : g.error().detail);
    if (!g) return {};
    pl::Policy policy;
    pl::Canonicalize(policy);
    auto plan = pl::Plan(std::move(*g), registry, gb10, policy);
    if (expect_plan) EXPECT_TRUE(plan) << (plan ? "" : plan.error().detail);
    if (!plan) return {};
    for (const auto& step : plan->steps) {
      for (const auto id : step.nodes) {
        if (plan->graph.node(id).key == ir::Fused(ir::FusedKind::kPreparedProducts)) {
          return std::string(registry.at(step.implementation).name);
        }
      }
    }
    return {};
  };

  for (const std::uint64_t r : {std::uint64_t{1}, std::uint64_t{2}, std::uint64_t{4}}) {
    EXPECT_EQ(plan_multi(32, false, ir::ProductArithmetic::kBf16F32, r),
              "llmp.decode.vector_multi.affine.split.rows")
        << "group=32 rows=" << r;
  }
  // Group=32 zero-point or non-Bf16F32 arithmetic must not be accepted as vector_multi.
  EXPECT_EQ(plan_multi(32, true, ir::ProductArithmetic::kBf16F32, 4, false), "");
  EXPECT_EQ(plan_multi(32, false, ir::ProductArithmetic::kImplementation, 4), "");
}

// FP8P: a block-FP8 weight whose checkpoint declares FP8 activations takes
// llmp.decode.fp8_gemm.fp8_scaled.split from kFp8GemmMinRows on the GB10 only
// where the stage's policy names it (product declared_fp8_inputs, which the
// runtime leaves off for an alias at fp8_activation_encoding = "bf16");
// otherwise, for an undeclared weight, a D-092 verify plan or fewer rows, the
// W8A16 tiles or vector kernels.
TEST(DecodeSelectedProducts, DeclaredFp8GemmFollowsThePolicyOption) {
  if (!de::fp8::Available()) GTEST_SKIP() << "the build has no sm_121a SASS";
  std::vector<ex::Implementation> impls = kg::PlanningImplementations();
  for (auto& impl : de::Implementations()) impls.push_back(std::move(impl));
  auto created = ex::Registry::Create(std::move(impls));
  ASSERT_TRUE(created);
  const ex::Registry registry = std::move(*created);
  const pl::DeviceFacts gb10{
      .device_class = "sm_121", .arch = 121, .features = ex::FeaturesForArch(121)};
  const auto chosen = [&](std::uint64_t rows, bool declared_weight, bool option,
                          bool row_invariant) -> std::string {
    fmt::TensorFormat w{.encoding = fmt::Encoding::kFp8Scaled,
                        .layout = fmt::Layout::kSplit,
                        .shape = {.ne = {5120, 5120, 1, 1}, .rank = 2}};
    w.params.block_rows = 128;
    w.params.block_cols = 128;
    w.params.fp8_inputs = declared_weight;
    ir::Builder b;
    const auto x = b.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({5120, rows})));
    const auto wt = b.Weight(w, ir::WeightRef{});
    b.Output(b.MatMul(wt, x));
    auto g = std::move(b).Finish();
    if (!g) return "graph";
    pl::Policy policy;
    policy.row_invariant = row_invariant;
    policy.products.declared_fp8_inputs = option;
    pl::Canonicalize(policy);
    auto plan = pl::Plan(std::move(*g), registry, gb10, policy);
    if (!plan) return "refused: " + plan.error().detail;
    for (const auto& step : plan->steps)
      for (const auto id : step.nodes)
        if (plan->graph.node(id).key == ir::Primitive(ir::Op::kMatMul))
          return std::string(registry.at(step.implementation).name);
    return "no product step";
  };
  const std::string gemm = "llmp.decode.fp8_gemm.fp8_scaled.split";
  for (const std::uint64_t rows :
       {std::uint64_t{16}, std::uint64_t{32}, std::uint64_t{512}, std::uint64_t{4096}}) {
    SCOPED_TRACE(std::format("rows {}", rows));
    EXPECT_EQ(chosen(rows, true, true, false), gemm);
    // The alias's "bf16": no option, the tiles.
    EXPECT_NE(chosen(rows, true, false, false), gemm);
    // An undeclared weight never takes it, option or not.
    EXPECT_NE(chosen(rows, false, true, false), gemm);
    // A verify plan is row-invariant: the tiles.
    EXPECT_NE(chosen(rows, true, true, true), gemm);
  }
  EXPECT_NE(chosen(8, true, true, false), gemm);
  // The option is canonical policy text (a plan's identity) only when set.
  pl::Policy off, on;
  on.products.declared_fp8_inputs = true;
  EXPECT_EQ(pl::ToText(off).find("declared_fp8_inputs"), std::string::npos);
  EXPECT_NE(pl::ToText(on).find("\nproduct declared_fp8_inputs\n"), std::string::npos);
  const auto parsed = pl::ParsePolicy(pl::ToText(on));
  ASSERT_TRUE(parsed);
  EXPECT_TRUE(parsed->products.declared_fp8_inputs);
}

// XM4: in a plan that takes the FP8 GEMM, a SwiGLU feeding a product folds
// into it with the residual add after it (fused.glu_mul_mat, four sources,
// llmp.decode.fp8_glu_gemm), and a plain product's residual add joins it
// (fused.mul_mat_add, llmp.decode.fp8_gemm_add); where the GEMM does not run
// (the option off, 16 rows, a verify plan) nothing fuses.
TEST(DecodeSelectedProducts, Fp8GemmTakesTheGluAndTheResidual) {
  if (!de::fp8::Available()) GTEST_SKIP() << "the build has no sm_121a SASS";
  std::vector<ex::Implementation> impls = kg::PlanningImplementations();
  for (auto& impl : de::Implementations()) impls.push_back(std::move(impl));
  auto created = ex::Registry::Create(std::move(impls));
  ASSERT_TRUE(created);
  const ex::Registry registry = std::move(*created);
  const pl::DeviceFacts gb10{
      .device_class = "sm_121", .arch = 121, .features = ex::FeaturesForArch(121)};
  const auto weight = [](std::uint64_t k, std::uint64_t n) {
    fmt::TensorFormat w{.encoding = fmt::Encoding::kFp8Scaled,
                        .layout = fmt::Layout::kSplit,
                        .shape = {.ne = {k, n, 1, 1}, .rank = 2}};
    w.params.block_rows = 128;
    w.params.block_cols = 128;
    w.params.fp8_inputs = true;
    return w;
  };
  // The fused nodes' implementations, by kind name and source count.
  const auto fused = [&](std::uint64_t rows, bool option,
                         bool row_invariant) -> std::vector<std::string> {
    ir::Builder b;
    const auto x = b.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({1024, rows})));
    const auto residual = b.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({1024, rows})));
    const auto ref = [](std::uint16_t layer) { return ir::WeightRef{.layer = layer}; };
    const auto o = b.Add(residual, b.MatMul(b.Weight(weight(1024, 1024), ref(0)), x));
    const auto gate = b.MatMul(b.Weight(weight(1024, 2048), ref(1)), o);
    const auto up = b.MatMul(b.Weight(weight(1024, 2048), ref(2)), o);
    const auto glu = b.Glu(gate, up, ir::GluParams{});
    b.Output(b.Add(b.MatMul(b.Weight(weight(2048, 1024), ref(3)), glu), o));
    auto g = std::move(b).Finish();
    if (!g) return {"graph"};
    pl::Policy policy;
    policy.row_invariant = row_invariant;
    policy.products.declared_fp8_inputs = option;
    pl::Canonicalize(policy);
    auto plan = pl::Plan(std::move(*g), registry, gb10, policy);
    if (!plan) return {"refused: " + plan.error().detail};
    std::vector<std::string> out;
    for (const auto& step : plan->steps)
      for (const auto id : step.nodes) {
        const auto& node = plan->graph.node(id);
        if (node.key == ir::Fused(ir::FusedKind::kGluMatMul) ||
            node.key == ir::Fused(ir::FusedKind::kMatMulAdd))
          out.push_back(std::format("{}/{} {}", ir::FusedKindName(node.key.fused), node.nsrc,
                                    registry.at(step.implementation).name));
      }
    std::ranges::sort(out);
    return out;
  };
  for (const std::uint64_t rows : {std::uint64_t{1024}, std::uint64_t{4096}}) {
    SCOPED_TRACE(std::format("rows {}", rows));
    EXPECT_EQ(
        fused(rows, true, false),
        (std::vector<std::string>{"glu_mul_mat/4 llmp.decode.fp8_glu_gemm.fp8_scaled.split",
                                  "mul_mat_add/3 llmp.decode.fp8_gemm_add.fp8_scaled.split"}));
    EXPECT_TRUE(fused(rows, false, false).empty());
    EXPECT_TRUE(fused(rows, true, true).empty());
  }
  // Below the FP8 vector row cap (<= 4, or row-invariant verify at <= 16), the
  // zero-SMEM register vector_add epilogue fuses the residual; from
  // kFp8FusedMinRows (16), fp8_glu_gemm fuses every GLU consistently across
  // row counts (eliminating the F32<->BF16 rounding cliff), while fp8_gemm_add
  // joins at kFp8AddMinRows (512).
  EXPECT_EQ(fused(4, true, false),
            (std::vector<std::string>{"mul_mat_add/3 llmp.decode.vector_add.fp8_scaled.split",
                                      "mul_mat_add/3 llmp.decode.vector_add.fp8_scaled.split"}));
  EXPECT_TRUE(fused(8, true, false).empty());
  EXPECT_EQ(fused(16, true, true),
            (std::vector<std::string>{"mul_mat_add/3 llmp.decode.vector_add.fp8_scaled.split",
                                      "mul_mat_add/3 llmp.decode.vector_add.fp8_scaled.split"}));
  for (const std::uint64_t rows : {std::uint64_t{16}, std::uint64_t{32}, std::uint64_t{256}})
    EXPECT_EQ(fused(rows, true, false),
              (std::vector<std::string>{"glu_mul_mat/4 llmp.decode.fp8_glu_gemm.fp8_scaled.split"}))
        << rows;
  EXPECT_EQ(fused(512, true, false),
            (std::vector<std::string>{"glu_mul_mat/4 llmp.decode.fp8_glu_gemm.fp8_scaled.split",
                                      "mul_mat_add/3 llmp.decode.fp8_gemm_add.fp8_scaled.split"}));
}

// XM1: in a plan that takes the FP8 GEMM, the products of one input (a
// GLU's gate and up, attention's q, k and v) share one quantization: one
// llmp.decode.prepare_fp8_rows and a prepared_fp8_gemm per product; where
// the GEMM does not run (the option off, 16 rows, a verify plan) each
// product stays its own, and a product the residual fusion took (from
// kFp8FusedMinRows) keeps its own quantization.
TEST(DecodeSelectedProducts, Fp8SiblingProductsShareOneQuantization) {
  if (!de::fp8::Available()) GTEST_SKIP() << "the build has no sm_121a SASS";
  std::vector<ex::Implementation> impls = kg::PlanningImplementations();
  for (auto& impl : de::Implementations()) impls.push_back(std::move(impl));
  auto created = ex::Registry::Create(std::move(impls));
  ASSERT_TRUE(created);
  const ex::Registry registry = std::move(*created);
  const pl::DeviceFacts gb10{
      .device_class = "sm_121", .arch = 121, .features = ex::FeaturesForArch(121)};
  const auto weight = [](std::uint64_t k, std::uint64_t n) {
    fmt::TensorFormat w{.encoding = fmt::Encoding::kFp8Scaled,
                        .layout = fmt::Layout::kSplit,
                        .shape = {.ne = {k, n, 1, 1}, .rank = 2}};
    w.params.block_rows = 128;
    w.params.block_cols = 128;
    w.params.fp8_inputs = true;
    return w;
  };
  // The steps' implementations of products and preparations, sorted.
  const auto steps = [&](std::uint64_t rows, bool option,
                         bool row_invariant) -> std::vector<std::string> {
    ir::Builder b;
    const auto x = b.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({1024, rows})));
    const auto ref = [](std::uint16_t layer) { return ir::WeightRef{.layer = layer}; };
    const auto q = b.MatMul(b.Weight(weight(1024, 1024), ref(0)), x);
    const auto k = b.MatMul(b.Weight(weight(1024, 256), ref(1)), x);
    const auto v = b.MatMul(b.Weight(weight(1024, 256), ref(2)), x);
    const auto o = b.Add(x, b.MatMul(b.Weight(weight(1024, 1024), ref(3)), q));
    b.Output(k);
    b.Output(v);
    const auto gate = b.MatMul(b.Weight(weight(1024, 2048), ref(4)), o);
    const auto up = b.MatMul(b.Weight(weight(1024, 2048), ref(5)), o);
    b.Output(b.Glu(gate, up, ir::GluParams{}));
    auto g = std::move(b).Finish();
    if (!g) return {"graph"};
    pl::Policy policy;
    policy.row_invariant = row_invariant;
    policy.products.declared_fp8_inputs = option;
    pl::Canonicalize(policy);
    auto plan = pl::Plan(std::move(*g), registry, gb10, policy);
    if (!plan) return {"refused: " + plan.error().detail};
    std::vector<std::string> out;
    for (const auto& step : plan->steps)
      for (const auto id : step.nodes) {
        const auto& node = plan->graph.node(id);
        if (node.key == ir::Primitive(ir::Op::kMatMul) ||
            node.key == ir::Fused(ir::FusedKind::kMatMulAdd) ||
            node.key == ir::Fused(ir::FusedKind::kPrepareFp8Rows) ||
            node.key == ir::Fused(ir::FusedKind::kPreparedFp8Product))
          out.push_back(
              std::format("{} {}", ir::OpKeyName(node.key), registry.at(step.implementation).name));
      }
    std::ranges::sort(out);
    return out;
  };
  const std::string prepare =
      "fused.prepare_fp8_rows llmp.decode.prepare_fp8_rows.fp8_scaled.split";
  const std::string prepared =
      "fused.prepared_fp8_product llmp.decode.prepared_fp8_gemm.fp8_scaled.split";
  for (const std::uint64_t rows :
       {std::uint64_t{32}, std::uint64_t{512}, std::uint64_t{1024}, std::uint64_t{4096}}) {
    SCOPED_TRACE(std::format("rows {}", rows));
    const auto got = steps(rows, true, false);
    // Two inputs shared (x by q, k, v; o by gate and up): two preparations,
    // five prepared products; o_proj its own (fused with the add from 1024).
    EXPECT_EQ(std::ranges::count(got, prepare), 2);
    EXPECT_EQ(std::ranges::count(got, prepared), 5);
    const auto own = rows >= de::kFp8AddMinRows
                         ? "fused.mul_mat_add llmp.decode.fp8_gemm_add.fp8_scaled.split"
                         : "mul_mat llmp.decode.fp8_gemm.fp8_scaled.split";
    EXPECT_EQ(std::ranges::count(got, std::string(own)), 1);
    EXPECT_EQ(got.size(), 8U);
    for (const auto& [option, row_invariant] : {std::pair{false, false}, std::pair{true, true}}) {
      const auto none = steps(rows, option, row_invariant);
      EXPECT_EQ(std::ranges::count(none, prepare), 0);
      EXPECT_EQ(std::ranges::count(none, prepared), 0);
    }
  }
  const auto r16 = steps(16, true, false);
  EXPECT_EQ(std::ranges::count(r16, prepare), 2);
  EXPECT_EQ(std::ranges::count(r16, prepared), 5);
  const auto decode = steps(8, true, false);
  EXPECT_EQ(std::ranges::count(decode, prepare), 0);
  EXPECT_EQ(std::ranges::count(decode, prepared), 0);
}

TEST(DecodeSelectedProducts, Q1SiblingProductsShareOneQuantization) {
  if (!de::CompiledFor(121)) GTEST_SKIP() << kNotBuiltFor121;
  std::vector<ex::Implementation> impls = kg::PlanningImplementations();
  for (auto& impl : de::Implementations()) impls.push_back(std::move(impl));
  auto created = ex::Registry::Create(std::move(impls));
  ASSERT_TRUE(created);
  const ex::Registry registry = std::move(*created);
  const pl::DeviceFacts gb10{
      .device_class = "sm_121", .arch = 121, .features = ex::FeaturesForArch(121)};
  for (const fmt::Encoding enc : {fmt::Encoding::kQ1_0, fmt::Encoding::kPq2_0}) {
    const auto weight = [enc](std::uint64_t k, std::uint64_t n) {
      return fmt::TensorFormat{.encoding = enc,
                               .layout = fmt::Layout::kGgmlBlocks,
                               .shape = {.ne = {k, n, 1, 1}, .rank = 2}};
    };
    const auto expected_layout = enc == fmt::Encoding::kQ1_0 ? ir::Q8PrepareLayout::kQ1BitTransposed
                                                             : ir::Q8PrepareLayout::kPq2Stride4;
    for (const std::uint64_t rows : {std::uint64_t{1}, std::uint64_t{2}, std::uint64_t{4}}) {
      ir::Builder b;
      const auto x = b.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({5120, rows})));
      const auto ref = [](std::uint16_t layer) { return ir::WeightRef{.layer = layer}; };
      const auto q = b.MatMul(b.Weight(weight(5120, 10240), ref(0)), x);
      const auto k = b.MatMul(b.Weight(weight(5120, 1024), ref(1)), x);
      const auto v = b.MatMul(b.Weight(weight(5120, 1024), ref(2)), x);
      const auto o = b.MatMul(b.Weight(weight(10240, 5120), ref(3)), q);
      b.Output(k);
      b.Output(v);
      b.Output(o);
      auto g = std::move(b).Finish();
      ASSERT_TRUE(g);
      pl::Policy policy;
      pl::Canonicalize(policy);
      auto plan = pl::Plan(std::move(*g), registry, gb10, policy);
      ASSERT_TRUE(plan) << plan.error().detail;
      int n_prep = 0;
      int n_prepared = 0;
      int n_own = 0;
      for (const auto& step : plan->steps) {
        for (const auto id : step.nodes) {
          const auto& node = plan->graph.node(id);
          if (node.key == ir::Fused(ir::FusedKind::kPrepareQ8Rows)) {
            ++n_prep;
            EXPECT_EQ(node.Params<ir::Q8PrepareParams>().layout, expected_layout);
          }
          if (node.key == ir::Fused(ir::FusedKind::kPreparedQ8Product)) ++n_prepared;
          if (node.key == ir::Primitive(ir::Op::kMatMul)) ++n_own;
        }
      }
      EXPECT_EQ(n_prep, 1) << "rows=" << rows;
      EXPECT_EQ(n_prepared, 3) << "rows=" << rows;
      EXPECT_EQ(n_own, 1) << "rows=" << rows;
    }
  }
}

// F7d: a checkpoint-declared W4A4 GLU's products (a shared expert's gate
// and up) take llmp.nvfp4.gemm.cutlass from Nvfp4GemmMinRows (4 from N
// 5120: 1.23x to 1.51x the fused vector GLU and 1.27x to 1.49x the vector
// product at 4 rows); below it neither product does. A fused vector GLU
// never keeps them from it: the vector kernels refuse a declared weight in
// the GEMM's band (Nvfp4DeclaredGemmTakes).
TEST(DecodeSelectedProducts, DeclaredNvfp4GluGivesWayToTheGemm) {
  if (!Nvfp4GemmBuiltFor121()) GTEST_SKIP() << kNotBuiltFor121;
  std::vector<ex::Implementation> impls = kg::PlanningImplementations();
  for (auto& impl : de::Implementations()) impls.push_back(std::move(impl));
  auto created = ex::Registry::Create(std::move(impls));
  ASSERT_TRUE(created);
  const ex::Registry registry = std::move(*created);
  const pl::DeviceFacts gb10{
      .device_class = "sm_121", .arch = 121, .features = ex::FeaturesForArch(121)};
  // The names of the steps that run the products, in plan order.
  const auto chosen = [&](std::uint64_t n, std::uint64_t rows,
                          bool declared) -> std::vector<std::string> {
    fmt::TensorFormat w{.encoding = fmt::Encoding::kNvfp4,
                        .layout = fmt::Layout::kSplit,
                        .shape = {.ne = {5120, n, 1, 1}, .rank = 2}};
    w.params.tensor_scale = true;
    w.params.fp4_inputs = declared;
    ir::Builder b;
    const auto x = b.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({5120, rows})));
    const auto gate = b.Weight(w, ir::WeightRef{.role = 0});
    const auto up = b.Weight(w, ir::WeightRef{.role = 1});
    b.Output(b.Glu(b.MatMul(gate, x), b.MatMul(up, x), {.kind = ir::GluKind::kSwiGlu}));
    auto g = std::move(b).Finish();
    if (!g) return {"graph"};
    pl::Policy policy;
    policy.products.declared_fp4_inputs = declared;
    pl::Canonicalize(policy);
    auto plan = pl::Plan(std::move(*g), registry, gb10, policy);
    if (!plan) return {plan.error().detail};
    std::vector<std::string> names;
    for (const auto& step : plan->steps)
      for (const auto id : step.nodes) {
        const auto key = plan->graph.node(id).key;
        if (key == ir::Primitive(ir::Op::kMatMul) || key == ir::Fused(ir::FusedKind::kMatMulGlu))
          names.emplace_back(registry.at(step.implementation).name);
      }
    return names;
  };
  const std::string gemm(kg::kNvfp4GemmName);
  for (const std::uint64_t n : {std::uint64_t{1024}, std::uint64_t{5120}, std::uint64_t{8192}}) {
    const std::uint64_t from = llmp::kernels::Nvfp4GemmMinRows(n);
    EXPECT_EQ(from, n >= 5120 ? 4U : 5U);
    for (std::uint64_t rows = 1; rows <= 8; ++rows) {
      SCOPED_TRACE(std::format("N {} rows {}", n, rows));
      const auto declared = chosen(n, rows, true);
      if (rows >= from) {
        EXPECT_EQ(declared, (std::vector<std::string>{gemm, gemm}));
      } else {
        EXPECT_FALSE(declared.empty());
        EXPECT_EQ(std::ranges::count(declared, gemm), 0);
      }
    }
  }
}

TEST(DecodeSelectedProducts, DecodeSelectedSourceMultiplexesAll) {
  auto decode_source = de::DecodeSelectedSource();
  ASSERT_TRUE(decode_source);

  EXPECT_TRUE((*decode_source)->Owns("llmp.decode.grouped.affine.split"));
  EXPECT_TRUE((*decode_source)->Owns("llmp.decode.grouped.nvfp4.split"));
  EXPECT_TRUE((*decode_source)->Owns("llmp.decode.grouped.fp8_scaled.split"));
  EXPECT_TRUE((*decode_source)->Owns("llmp.decode.rows.affine.split"));
  EXPECT_TRUE((*decode_source)->Owns("llmp.decode.rows.nvfp4.split"));
  EXPECT_TRUE((*decode_source)->Owns("llmp.decode.rows.fp8_scaled.split"));
  EXPECT_TRUE((*decode_source)->Owns("llmp.decode.vector.affine.split"));
  EXPECT_TRUE((*decode_source)->Owns("llmp.decode.vector.fp8_scaled.split"));
  EXPECT_TRUE((*decode_source)->Owns("llmp.decode.vector_glu.affine.split"));
  EXPECT_TRUE((*decode_source)->Owns("llmp.decode.vector_glu.fp8_scaled.split"));
  EXPECT_TRUE((*decode_source)->Owns("llmp.decode.matrix.affine.split"));
  EXPECT_TRUE((*decode_source)->Owns("llmp.decode.matrix.fp8_scaled.split"));
  EXPECT_TRUE((*decode_source)->Owns("llmp.decode.matrix_fma.affine.split"));
  EXPECT_TRUE((*decode_source)->Owns("llmp.decode.matrix_fma.fp8_scaled.split"));

  EXPECT_TRUE((*decode_source)->ExecutionIdentity().has_value());
}

// Every declared decoder must cross the selected-source boundary, rather
// than being covered only by direct RunVector/RunMatrix kernel controls.
fmt::TensorFormat DecoderFormat(de::DecoderId decoder, std::uint64_t matrices = 1) {
  fmt::TensorFormat f{.encoding = de::DecoderEncoding(decoder),
                      .layout = de::DecoderLayout(decoder),
                      .shape = ir::ShapeOf({256, 130, matrices})};
  if (f.encoding == fmt::Encoding::kNvfp4) {
    f.params.tensor_scale = true;
    f.stacked = 2;
  }
  if (f.encoding == fmt::Encoding::kAffine) {
    f.params.bits = 4;
    f.params.group = 32;
    f.params.scale = fmt::AffineScale::kBF16;
  }
  if (f.encoding == fmt::Encoding::kFp8Scaled) {
    f.params.block_rows = 128;
    f.params.block_cols = 128;
  }
  if (f.encoding == fmt::Encoding::kExl3Trellis) {
    f.params.k_bits = 8;
    f.params.codebook = fmt::Codebook::kMul1;
    f.params.group = 128;
  }
  if (f.encoding == fmt::Encoding::kFitqTrellis) {
    f.params.fitq_code = fmt::FitqCode::kT4;
    f.params.fitq_scale = fmt::AffineScale::kF16;
    f.params.unit_bits = 0x3D4CCCCDU;
    if (f.layout == fmt::Layout::kFitqTiles) {
      f.params.rot_in = 128;
      f.params.rot_out = 64;
    }
  }
  return f;
}
kg::SelectedOperand RawWeight(ggml_context* c, const fmt::TensorFormat& format,
                              std::uint64_t base) {
  kg::SelectedOperand weight;
  weight.desc.format = format;
  weight.desc.nb = ir::NaturalStrides(format);
  const auto extents = Checked(fmt::PartsOf(format));
  for (const auto& extent : extents.parts()) {
    auto* t = ggml_new_tensor_1d(c, GGML_TYPE_I8, static_cast<std::int64_t>(extent.readable));
    kg::TensorArena::Bind(t, base);
    base += 0x100000;
    weight.parts.push_back({extent.role, kg::Ref(t)});
  }
  weight.tensor = weight.parts.front().tensor;
  return weight;
}
kg::SelectedOperand Activation(ggml_context* c, const fmt::Shape& shape, fmt::Encoding encoding,
                               ggml_type type, std::uint64_t base) {
  kg::SelectedOperand operand;
  operand.desc.format = ir::Dense(encoding, shape);
  operand.desc.nb = ir::NaturalStrides(operand.desc.format);
  std::array<std::int64_t, 4> ne{};
  for (std::size_t d = 0; d < 4; ++d) ne[d] = static_cast<std::int64_t>(shape.ne[d]);
  operand.tensor = kg::Ref(ggml_new_tensor(c, type, std::max<int>(1, shape.rank), ne.data()));
  kg::TensorArena::Bind(kg::TensorOf(operand.tensor), base);
  return operand;
}
TEST(DecodeSelectedProducts, ProductRowSpansFollowPhysicalAxesAndRejectInvalidStorage) {
  const std::array<std::uint64_t, 4> shape{32, 3, 4, 2};
  std::array<std::size_t, 3> order{1, 2, 3};
  do {
    std::array<std::uint64_t, 4> strides{4, 0, 0, 0};
    std::uint64_t span = 144;  // a padded row, with no trailing pitch charged
    for (const auto axis : order) {
      strides[axis] = span;
      span *= shape[axis];
    }
    EXPECT_EQ(de::ProductRowsExtent(shape, strides), span - 16);
    auto bad = strides;
    bad[order[1]] = bad[order[0]];  // two live axes overlap
    EXPECT_FALSE(de::ProductRowsExtent(shape, bad));
    bad = strides;
    bad[order[0]] += 4;  // the templates use aligned float4 input loads
    EXPECT_FALSE(de::ProductRowsExtent(shape, bad));
  } while (std::ranges::next_permutation(order).found);
  EXPECT_EQ(de::ProductRowsExtent({32, 1, 4, 1}, {4, 3, 128, UINT64_MAX}), 512U);
  EXPECT_FALSE(de::ProductRowsExtent({0, 1, 1, 1}, {4, 0, 0, 0}));
  EXPECT_FALSE(de::ProductRowsExtent({UINT64_MAX, 1, 1, 1}, {4, 0, 0, 0}));
  EXPECT_FALSE(de::ProductRowsExtent({32, UINT64_MAX, 1, 1}, {4, 128, 0, 0}));
  EXPECT_FALSE(de::ProductRowsExtent({32, 2, 1, 1}, {4, UINT64_MAX - 15, 0, 0}));
}

TEST(DecodeSelectedProducts, EveryDecoderLowersAllProductTemplatesWithBatchedBroadcast) {
  auto source = de::ProductsSelectedSource();
  ASSERT_TRUE(source);
  const auto implementations = (*source)->Implementations();
  for (std::size_t index = 0; index < static_cast<std::size_t>(de::DecoderId::kCount); ++index) {
    const auto decoder = static_cast<de::DecoderId>(index);
    if (decoder == de::DecoderId::kExl3Ring || decoder == de::DecoderId::kFitqRows ||
        decoder == de::DecoderId::kFitqTiles)
      continue;  // rows-only or FITQ (tested in fitq_e2e_test with 16-aligned N)
    SCOPED_TRACE(de::DecoderName(decoder));
    auto arena = kg::TensorArena::Create(16);
    ASSERT_TRUE(arena);
    auto* c = arena->context();
    const auto format = DecoderFormat(decoder, 2);
    std::array inputs{
        RawWeight(c, format, 0x100000),
        Activation(c, ir::ShapeOf({256, 3, 4, 2}), fmt::Encoding::kF32, GGML_TYPE_F32, 0x1000000)};
    std::array outputs{
        Activation(c, ir::ShapeOf({130, 3, 4, 2}), fmt::Encoding::kF32, GGML_TYPE_F32, 0x2000000)};
    ir::Node node;
    node.key = ir::Primitive(ir::Op::kMatMul);
    node.nsrc = 2;
    node.nout = 1;
    for (const auto tmpl :
         {de::Template::kVector, de::Template::kMatrix, de::Template::kMatrixFma}) {
      if (tmpl == de::Template::kMatrix && !de::DecoderHasMma(decoder)) continue;
      const auto name = de::ImplementationName({.tmpl = tmpl, .gate = decoder, .up = decoder});
      const auto at = std::ranges::find(implementations, name, &ex::Implementation::name);
      ASSERT_NE(at, implementations.end());
      auto call = (*source)->Lower(*at, node, inputs, outputs);
      ASSERT_TRUE(call) << call.error().detail;
      // An act-order weight gathers its 3 input rows first, each batch (D-133);
      // an affine vector product may prepare its input first (F11-2d).
      const bool permuted = decoder == de::DecoderId::kAffinePermuted;
      const bool affine_vector =
          tmpl == de::Template::kVector && (permuted || decoder == de::DecoderId::kAffineSplit);
      EXPECT_EQ((*call)->launches(), ((permuted ? 2U : 1U) + (affine_vector ? 1U : 0U)) * 8U);
      EXPECT_EQ((*call)->scratch_bytes(), affine_vector
                                              ? de::AffineVectorScratch(format, 256, 3, false)
                                          : permuted ? de::PermutedProductScratch(256, 3)
                                                     : 0U);
      // A different matrix count cannot be hidden by equal total elements.
      auto wrong = outputs;
      wrong[0].desc.format.shape = ir::ShapeOf({130, 6, 2, 2});
      EXPECT_FALSE((*source)->Lower(*at, node, inputs, wrong));
    }
    // A row pitch supported by the product templates remains reachable.
    inputs[1].desc.nb = {4, 1040, 3120, 12480};
    std::ranges::copy(inputs[1].desc.nb, kg::TensorOf(inputs[1].tensor)->nb);
    const auto vector = std::ranges::find(
        implementations,
        de::ImplementationName({.tmpl = de::Template::kVector, .gate = decoder, .up = decoder}),
        &ex::Implementation::name);
    ASSERT_TRUE((*source)->Lower(*vector, node, inputs, outputs));
    std::array<std::size_t, 3> order{1, 2, 3};
    do {
      std::uint64_t stride = 1040;
      for (const auto axis : order) {
        inputs[1].desc.nb[axis] = stride;
        stride *= inputs[1].desc.ne(axis);
      }
      std::ranges::copy(inputs[1].desc.nb, kg::TensorOf(inputs[1].tensor)->nb);
      ASSERT_TRUE((*source)->Lower(*vector, node, inputs, outputs));
    } while (std::ranges::next_permutation(order).found);
    inputs[1].desc.nb[2] = inputs[1].desc.nb[1];
    std::ranges::copy(inputs[1].desc.nb, kg::TensorOf(inputs[1].tensor)->nb);
    EXPECT_FALSE((*source)->Lower(*vector, node, inputs, outputs));
  }
}
// A one-row view of per-head activations (Mistral Small 4's MLA products at
// one row, M6 F66): the descriptor keeps the parent's row pitch on the
// singleton row axis, the backend the packed one. A singleton axis addresses
// nothing, so the product lowers; a live axis's stride must still match.
TEST(DecodeSelectedProducts, SingletonAxisStridesNeedNotMatchTheBackend) {
  auto source = de::ProductsSelectedSource();
  ASSERT_TRUE(source);
  const auto implementations = (*source)->Implementations();
  for (std::size_t index = 0; index < static_cast<std::size_t>(de::DecoderId::kCount); ++index) {
    const auto decoder = static_cast<de::DecoderId>(index);
    if (decoder == de::DecoderId::kExl3Ring || decoder == de::DecoderId::kFitqRows ||
        decoder == de::DecoderId::kFitqTiles)
      continue;  // rows-only or FITQ (tested in fitq_e2e_test with 16-aligned N)
    SCOPED_TRACE(de::DecoderName(decoder));
    auto arena = kg::TensorArena::Create(16);
    ASSERT_TRUE(arena);
    auto* c = arena->context();
    const auto format = DecoderFormat(decoder, 2);
    std::array inputs{
        RawWeight(c, format, 0x100000),
        Activation(c, ir::ShapeOf({256, 1, 4, 2}), fmt::Encoding::kF32, GGML_TYPE_F32, 0x1000000)};
    std::array outputs{
        Activation(c, ir::ShapeOf({130, 1, 4, 2}), fmt::Encoding::kF32, GGML_TYPE_F32, 0x2000000)};
    // Heads at a padded 1,040-byte pitch; the row axis has one row.
    inputs[1].desc.nb = {4, 8320, 1040, 4160};
    const std::array<std::size_t, 4> backend{4, 1040, 1040, 4160};
    std::ranges::copy(backend, kg::TensorOf(inputs[1].tensor)->nb);
    ir::Node node;
    node.key = ir::Primitive(ir::Op::kMatMul);
    node.nsrc = 2;
    node.nout = 1;
    for (const auto tmpl :
         {de::Template::kVector, de::Template::kMatrix, de::Template::kMatrixFma}) {
      if (tmpl == de::Template::kMatrix && !de::DecoderHasMma(decoder)) continue;
      const auto name = de::ImplementationName({.tmpl = tmpl, .gate = decoder, .up = decoder});
      const auto at = std::ranges::find(implementations, name, &ex::Implementation::name);
      ASSERT_NE(at, implementations.end());
      auto call = (*source)->Lower(*at, node, inputs, outputs);
      ASSERT_TRUE(call) << call.error().detail;
      // A live axis (the heads) whose strides differ is still refused.
      auto wrong = inputs;
      wrong[1].desc.nb[2] = 1024;
      EXPECT_FALSE((*source)->Lower(*at, node, wrong, outputs));
    }
  }
}
// The I16, FP8 rows and RMS-norm FP8 prepares at one row (F66): the
// descriptor may carry a parent's pitch on the singleton row and batch axes
// while the backend is packed; at two rows the row axis is live and a
// differing pitch is still refused.
TEST(DecodeSelectedProducts, PrepareSourcesIgnoreSingletonAxisStrides) {
  constexpr std::uint64_t kWidth = 256;
  enum class Kind : std::uint8_t { kI16, kFp8Rows, kNormFp8 };
  for (const auto kind : {Kind::kI16, Kind::kFp8Rows, Kind::kNormFp8}) {
    SCOPED_TRACE(static_cast<int>(kind));
    if (kind != Kind::kI16 && !de::fp8::Available()) continue;  // FP8 compiled out
    const auto source = Checked(kind == Kind::kI16       ? de::I16PrepareSelectedSource()
                                : kind == Kind::kFp8Rows ? de::Fp8RowsPrepareSelectedSource()
                                                         : de::RmsNormFp8PrepareSelectedSource());
    const auto implementations = source->Implementations();
    ASSERT_FALSE(implementations.empty());
    const auto& impl = implementations.front();
    for (const std::uint64_t rows : {1U, 2U}) {
      SCOPED_TRACE(rows);
      for (const bool padded : {false, true}) {
        SCOPED_TRACE(padded);
        auto arena = Checked(kg::TensorArena::Create(8));
        auto* c = arena.context();
        auto x = Activation(c, ir::ShapeOf({kWidth, rows}), fmt::Encoding::kF32, GGML_TYPE_F32,
                            0x200000);
        const auto p_shape = kind == Kind::kI16 ? ir::ShapeOf({72 * (kWidth / 32), rows})
                                                : ir::ShapeOf({ir::Fp8PreparedBytes(kWidth, rows)});
        auto p = Activation(c, p_shape, fmt::Encoding::kU8, GGML_TYPE_I8, 0x400000);
        auto w = Activation(c, ir::ShapeOf({kWidth}), fmt::Encoding::kF32, GGML_TYPE_F32, 0x300000);
        // A row of a padded parent: 4 KiB pitch rows, 3 rows a batch.
        if (padded) x.desc.nb = {4, 4096, 3 * 4096, 3 * 4096};
        std::vector<kg::SelectedOperand> inputs{x};
        if (kind == Kind::kNormFp8) inputs.push_back(w);
        std::array outputs{p};
        ir::Node node;
        node.key = ir::Fused(kind == Kind::kI16       ? ir::FusedKind::kPrepareI16
                             : kind == Kind::kFp8Rows ? ir::FusedKind::kPrepareFp8Rows
                                                      : ir::FusedKind::kRmsNormPrepareFp8);
        node.nsrc = static_cast<std::uint8_t>(inputs.size());
        node.nout = 1;
        if (kind == Kind::kNormFp8) node.SetParams(ir::NormPrepareParams{.eps = 1e-6F});
        auto call = source->Lower(impl, node, inputs, outputs);
        if (!padded || rows == 1) {
          EXPECT_TRUE(call) << call.error().detail;
        } else {
          EXPECT_FALSE(call);
        }
      }
    }
  }
}
TEST(DecodeSelectedProducts, EverySameAndMixedGluPairLowersInBothOperandOrders) {
  auto source = de::ProductsSelectedSource();
  ASSERT_TRUE(source);
  for (const auto& impl : (*source)->Implementations()) {
    const auto bound = de::Bind(impl);
    ASSERT_TRUE(bound);
    if (bound->tmpl != de::Template::kVectorGlu) continue;
    SCOPED_TRACE(impl.name);
    for (const bool swapped : {false, true}) {
      auto arena = kg::TensorArena::Create(16);
      ASSERT_TRUE(arena);
      auto* c = arena->context();
      auto gate = RawWeight(c, DecoderFormat(bound->gate), 0x100000);
      auto up = RawWeight(c, DecoderFormat(bound->up), 0x500000);
      std::array inputs{
          swapped ? up : gate, swapped ? gate : up,
          Activation(c, ir::ShapeOf({256, 3, 2}), fmt::Encoding::kF32, GGML_TYPE_F32, 0x1000000)};
      std::array outputs{
          Activation(c, ir::ShapeOf({130, 3, 2}), fmt::Encoding::kF32, GGML_TYPE_F32, 0x2000000)};
      ir::Node node;
      node.key = ir::Fused(ir::FusedKind::kMatMulGlu);
      node.nsrc = 3;
      node.nout = 1;
      const ir::GluParams params{.kind = ir::GluKind::kSwiGlu, .swapped = swapped};
      node.SetParams(params);
      auto call = (*source)->Lower(impl, node, inputs, outputs);
      ASSERT_TRUE(call) << call.error().detail;
      // An act-order gate and up gather each by its own order first (D-133);
      // an affine gate's product may prepare its input first (F11-2d).
      const bool permuted = bound->gate == de::DecoderId::kAffinePermuted;
      const bool affine = permuted || bound->gate == de::DecoderId::kAffineSplit;
      // The NVFP4 integer forms quantize the input first (XM8c).
      const std::uint32_t each = bound->w4a8 ? 2U : (permuted ? 3U : 1U) + (affine ? 1U : 0U);
      EXPECT_EQ((*call)->launches(), each * 2U);
    }
  }
}
TEST(DecodeSelectedProducts, CanonicalSingletonRowsAndExpertsUseLogicalExtents) {
  auto source = de::DecodeSelectedSource();
  ASSERT_TRUE(source);
  auto resident = de::DecodeResidentSelectedSource();
  ASSERT_TRUE(resident);
  const auto implementations = (*source)->Implementations();
  constexpr auto count = static_cast<std::size_t>(de::DecoderId::kCount);
  for (std::size_t index = 0; index < 2 * count; ++index) {
    const auto decoder = static_cast<de::DecoderId>(index % count);
    if (decoder == de::DecoderId::kFitqTiles || decoder == de::DecoderId::kFitqRows) continue;
    const bool native = index >= count;
    SCOPED_TRACE(de::DecoderName(decoder));
    SCOPED_TRACE(native ? "native descriptor" : "raw parts");
    auto arena = Checked(kg::TensorArena::Create(24));
    auto* c = arena.context();
    auto format = DecoderFormat(decoder);
    format.shape = ir::ShapeOf({256});
    format.stacked = 1;
    const auto extents = Checked(fmt::PartsOf(format));
    if (native && (extents.size() != 1 || extents[0].role != Role::kData ||
                   !fmt::Info(format.encoding).ggml.has_value()))
      continue;
    // Actual native GGML descriptors must cross the same shared boundary as
    // raw parts. This catches missing storage identities before GPU execution.
    const auto weight = [&](std::uint64_t base) {
      if (!native) return RawWeight(c, format, base);
      kg::SelectedOperand w;
      w.desc.format = format;
      w.desc.nb = ir::NaturalStrides(format);
      const auto type = Checked(kg::GgmlTypeOf(fmt::Info(format.encoding).name));
      w.tensor = kg::Ref(ggml_new_tensor_1d(c, type, 256));
      kg::TensorArena::Bind(kg::TensorOf(w.tensor), base);
      return w;
    };
    std::array inputs{weight(0x100000), Activation(c, ir::ShapeOf({256, 2}), fmt::Encoding::kF32,
                                                   GGML_TYPE_F32, 0x1000000)};
    std::array outputs{
        Activation(c, ir::ShapeOf({1, 2}), fmt::Encoding::kF32, GGML_TYPE_F32, 0x2000000)};
    const auto implementation = [&](de::Template tmpl) -> const ex::Implementation& {
      return *std::ranges::find(
          implementations, de::ImplementationName({.tmpl = tmpl, .gate = decoder, .up = decoder}),
          &ex::Implementation::name);
    };
    ir::Node node;
    node.nout = 1;
    if (decoder != de::DecoderId::kExl3Ring && decoder != de::DecoderId::kFitqRows &&
        decoder != de::DecoderId::kFitqTiles) {
      node.key = ir::Primitive(ir::Op::kMatMul);
      node.nsrc = 2;
      node.SetParams(ir::ProductParams{});
      for (const auto tmpl :
           {de::Template::kVector, de::Template::kMatrix, de::Template::kMatrixFma}) {
        if (tmpl == de::Template::kMatrix && !de::DecoderHasMma(decoder)) continue;
        auto call = (*source)->Lower(implementation(tmpl), node, inputs, outputs);
        ASSERT_TRUE(call) << call.error().detail;
        if (native) {
          auto wrong = inputs;
          // Keep the exact dimensions, byte extent and strides; change only
          // the backend's claimed storage identity, which must be refused.
          auto facts = inputs[0].tensor.facts();
          facts.type = llmp::kernels::StorageType::kOther;
          wrong[0].tensor = llmp::kernels::TensorRef{
              &facts,
              [](const void* p) { return *static_cast<const llmp::kernels::TensorFacts*>(p); }};
          EXPECT_FALSE((*source)->Lower(implementation(tmpl), node, wrong, outputs));
        }
      }
      std::array glu{inputs[0], weight(0x500000), inputs[1]};
      node.key = ir::Fused(ir::FusedKind::kMatMulGlu);
      node.nsrc = 3;
      node.SetParams(ir::GluParams{.kind = ir::GluKind::kSwiGlu});
      ASSERT_TRUE((*source)->Lower(implementation(de::Template::kVectorGlu), node, glu, outputs));
    }
    std::array rows{inputs[0],
                    Activation(c, ir::ShapeOf({3}), fmt::Encoding::kI32, GGML_TYPE_I32, 0x3000000)};
    std::array gathered{
        Activation(c, ir::ShapeOf({256, 3}), fmt::Encoding::kF32, GGML_TYPE_F32, 0x4000000)};
    node.key = ir::Primitive(ir::Op::kGetRows);
    node.nsrc = 2;
    ASSERT_TRUE((*source)->Lower(implementation(de::Template::kRows), node, rows, gathered));
    if (decoder == de::DecoderId::kExl3Ring || decoder == de::DecoderId::kFitqRows ||
        decoder == de::DecoderId::kFitqTiles)
      continue;  // rows-only or FITQ (tested in fitq_e2e_test with 16-aligned N)
    std::array grouped{
        inputs[0],
        Activation(c, ir::ShapeOf({256, 1, 2}), fmt::Encoding::kF32, GGML_TYPE_F32, 0x5000000),
        Activation(c, ir::ShapeOf({1, 2}), fmt::Encoding::kI32, GGML_TYPE_I32, 0x6000000)};
    grouped[0].expert_weight =
        ir::WeightRef{.stage = 0, .component = 7, .role = 0, .expert_array = true};
    std::array products{
        Activation(c, ir::ShapeOf({1, 1, 2}), fmt::Encoding::kF32, GGML_TYPE_F32, 0x7000000)};
    node.key = ir::Primitive(ir::Op::kMatMulId);
    node.nsrc = 3;
    auto call = (*source)->Lower(implementation(de::Template::kGrouped), node, grouped, products);
    ASSERT_TRUE(call) << call.error().detail;
    alignas(256) std::array<de::Operand, 1> descriptor{};
    auto staged = (*call)->StageDescriptors(std::as_writable_bytes(std::span(descriptor)));
    ASSERT_TRUE(staged) << staged.error().detail;
    EXPECT_EQ(descriptor[0].k, 256U);
    EXPECT_EQ(descriptor[0].rows, 1U);
    ASSERT_TRUE(
        (*resident)->Lower(implementation(de::Template::kGrouped), node, grouped, products));
    if (native) {
      auto facts = grouped[0].tensor.facts();
      facts.type = llmp::kernels::StorageType::kOther;
      grouped[0].tensor = llmp::kernels::TensorRef{
          &facts, [](const void* p) { return *static_cast<const llmp::kernels::TensorFacts*>(p); }};
      auto wrong =
          (*source)->Lower(implementation(de::Template::kGrouped), node, grouped, products);
      ASSERT_TRUE(wrong) << wrong.error().detail;
      EXPECT_FALSE((*wrong)->StageDescriptors(std::as_writable_bytes(std::span(descriptor))));
    }
  }
}

TEST(DecodeSelectedProducts, EveryResidentRowDecoderLowersBatchedTables) {
  auto source = de::RowsSelectedSource();
  ASSERT_TRUE(source);
  const auto implementations = (*source)->Implementations();
  EXPECT_EQ(implementations.size(), static_cast<std::size_t>(de::DecoderId::kCount) - 1U);
  for (std::size_t index = 0; index < static_cast<std::size_t>(de::DecoderId::kCount); ++index) {
    const auto decoder = static_cast<de::DecoderId>(index);
    if (decoder == de::DecoderId::kFitqTiles || decoder == de::DecoderId::kFitqRows)
      continue;  // FITQ tiles are MatMul-only; FITQ packedrow is rank-2 (tested in fitq_e2e_test)
    SCOPED_TRACE(de::DecoderName(decoder));
    auto arena = kg::TensorArena::Create(12);
    ASSERT_TRUE(arena);
    auto* c = arena->context();
    std::array inputs{
        RawWeight(c, DecoderFormat(decoder, 2), 0x100000),
        Activation(c, ir::ShapeOf({5, 2}), fmt::Encoding::kI32, GGML_TYPE_I32, 0x1000000)};
    std::array outputs{
        Activation(c, ir::ShapeOf({256, 5, 2}), fmt::Encoding::kF32, GGML_TYPE_F32, 0x2000000)};
    ir::Node node;
    node.key = ir::Primitive(ir::Op::kGetRows);
    node.nsrc = 2;
    node.nout = 1;
    const auto at = std::ranges::find(
        implementations,
        de::ImplementationName({.tmpl = de::Template::kRows, .gate = decoder, .up = decoder}),
        &ex::Implementation::name);
    ASSERT_NE(at, implementations.end());
    auto call = (*source)->Lower(*at, node, inputs, outputs);
    ASSERT_TRUE(call) << call.error().detail;
    EXPECT_EQ((*call)->launches(), 2U);
  }
}

TEST(DecodeSelectedProducts, AffineWithF32ScaleAndZeroPointLowersSuccessfully) {
  auto source = de::ProductsSelectedSource();
  ASSERT_TRUE(source);
  const auto implementations = (*source)->Implementations();
  const auto affine_impl = std::ranges::find(implementations, "llmp.decode.vector.affine.split",
                                             &ex::Implementation::name);
  ASSERT_NE(affine_impl, implementations.end());

  for (const bool zero_point : {false, true}) {
    for (const auto scale :
         {fmt::AffineScale::kF16, fmt::AffineScale::kBF16, fmt::AffineScale::kF32}) {
      SCOPED_TRACE(std::format("scale {} zero_point {}", static_cast<int>(scale), zero_point));
      auto arena = kg::TensorArena::Create(16);
      ASSERT_TRUE(arena);
      auto* c = arena->context();
      fmt::TensorFormat format{
          .encoding = fmt::Encoding::kAffine,
          .params = {.bits = 4, .group = 32, .scale = scale, .zero_point = zero_point},
          .layout = fmt::Layout::kSplit,
          .shape = ir::ShapeOf({256, 128})};
      std::array inputs{
          RawWeight(c, format, 0x100000),
          Activation(c, ir::ShapeOf({256, 1}), fmt::Encoding::kF32, GGML_TYPE_F32, 0x1000000)};
      std::array outputs{
          Activation(c, ir::ShapeOf({128, 1}), fmt::Encoding::kF32, GGML_TYPE_F32, 0x2000000)};
      ir::Node node;
      node.key = ir::Primitive(ir::Op::kMatMul);
      node.nsrc = 2;
      node.nout = 1;
      auto call = (*source)->Lower(*affine_impl, node, inputs, outputs);
      ASSERT_TRUE(call) << call.error().detail;
    }
  }
}

TEST(DecodeSelectedProducts, WholeWeightRegroupedProductsLowerAcrossRowAddressableDecoders) {
  auto source = de::ProductsSelectedSource();
  ASSERT_TRUE(source);
  const auto implementations = (*source)->Implementations();

  struct Case {
    de::DecoderId decoder;
    std::uint8_t stacked = 1;
    bool tensor_scale = false;
    std::uint32_t block_rows = 1;
  };

  const std::array cases{
      Case{.decoder = de::DecoderId::kNvfp4Split, .stacked = 1, .tensor_scale = true},
      Case{.decoder = de::DecoderId::kNvfp4Split, .stacked = 2, .tensor_scale = true},
      Case{.decoder = de::DecoderId::kNvfp4Interleaved, .stacked = 1, .tensor_scale = false},
      Case{.decoder = de::DecoderId::kMxfp8Split, .stacked = 1},
      Case{.decoder = de::DecoderId::kMxfp4Split, .stacked = 1},
      Case{.decoder = de::DecoderId::kAffineSplit, .stacked = 1},
      Case{.decoder = de::DecoderId::kFp8ScaledSplit, .stacked = 1, .block_rows = 1},
      Case{.decoder = de::DecoderId::kQ8_0Blocks, .stacked = 1},
      Case{.decoder = de::DecoderId::kBf16Dense, .stacked = 1},
      Case{.decoder = de::DecoderId::kF16Dense, .stacked = 1},
      Case{.decoder = de::DecoderId::kQ1_0Blocks, .stacked = 1},
      Case{.decoder = de::DecoderId::kIq1MBlocks, .stacked = 1},
      Case{.decoder = de::DecoderId::kTq1_0Blocks, .stacked = 1},
      Case{.decoder = de::DecoderId::kTq2_0Blocks, .stacked = 1},
      Case{.decoder = de::DecoderId::kQ8_1Blocks, .stacked = 1},
      Case{.decoder = de::DecoderId::kQ8_KBlocks, .stacked = 1},
  };

  constexpr std::uint64_t k = 256;
  constexpr std::uint64_t n = 128;
  constexpr std::uint64_t groups = 2;
  constexpr std::uint64_t n_total = n * groups;

  for (const auto& c_info : cases) {
    SCOPED_TRACE(
        std::format("decoder {} stacked {}", de::DecoderName(c_info.decoder), c_info.stacked));
    fmt::TensorFormat stored{.encoding = de::DecoderEncoding(c_info.decoder),
                             .layout = de::DecoderLayout(c_info.decoder),
                             .stacked = c_info.stacked,
                             .shape = ir::ShapeOf({k, n_total})};
    if (stored.encoding == fmt::Encoding::kNvfp4) {
      stored.params.tensor_scale = c_info.tensor_scale;
    } else if (stored.encoding == fmt::Encoding::kAffine) {
      stored.params.bits = 4;
      stored.params.group = 32;
      stored.params.scale = fmt::AffineScale::kBF16;
    } else if (stored.encoding == fmt::Encoding::kFp8Scaled) {
      stored.params.block_rows = c_info.block_rows;
      stored.params.block_cols = 128;
    }

    ASSERT_TRUE(ir::RowAddressable(stored));

    fmt::TensorFormat logical = stored;
    logical.shape = ir::ShapeOf({k, n, groups});

    auto arena = kg::TensorArena::Create(32);
    ASSERT_TRUE(arena);
    auto* ctx = arena->context();

    auto raw_w = RawWeight(ctx, stored, 0x100000);
    raw_w.desc.format = logical;
    raw_w.desc.nb = ir::NaturalStrides(logical);
    raw_w.desc.view_of = ir::TensorId{1};
    std::vector<kg::SelectedRowRange> ranges;
    for (std::uint64_t m = 0; m < groups; ++m) {
      ranges.push_back(kg::SelectedRowRange{.matrix = 0, .first = m * n, .rows = n});
    }
    raw_w.regrouped_weight = kg::SelectedWeightRegroup{
        .stored_format = stored, .stored_tensor = raw_w.tensor, .logical_matrices = ranges};

    for (const auto tmpl :
         {de::Template::kVector, de::Template::kMatrix, de::Template::kMatrixFma}) {
      if (tmpl == de::Template::kMatrix && !de::DecoderHasMma(c_info.decoder)) continue;
      const auto impl = std::ranges::find(
          implementations,
          de::ImplementationName({.tmpl = tmpl, .gate = c_info.decoder, .up = c_info.decoder}),
          &ex::Implementation::name);
      ASSERT_NE(impl, implementations.end());

      const std::uint64_t rows = tmpl == de::Template::kVector ? 2 : 32;
      std::array inputs{raw_w, Activation(ctx, ir::ShapeOf({k, rows, groups}), fmt::Encoding::kF32,
                                          GGML_TYPE_F32, 0x1000000)};
      std::array outputs{Activation(ctx, ir::ShapeOf({n, rows, groups}), fmt::Encoding::kF32,
                                    GGML_TYPE_F32, 0x2000000)};

      ir::Node node;
      node.key = ir::Primitive(ir::Op::kMatMul);
      node.nsrc = 2;
      node.nout = 1;
      node.SetParams(ir::ProductParams{});

      auto call = (*source)->Lower(*impl, node, inputs, outputs);
      ASSERT_TRUE(call) << call.error().detail;
      // An affine weight's vector product may prepare its input first
      // (F11-2d): it then takes AffineVectorScratch.
      const bool prepares =
          c_info.decoder == de::DecoderId::kAffineSplit && (*call)->scratch_bytes() != 0;
      EXPECT_EQ((*call)->launches(), groups * (prepares ? 2U : 1U));
    }

    const auto glu_impl = std::ranges::find(
        implementations,
        de::ImplementationName(
            {.tmpl = de::Template::kVectorGlu, .gate = c_info.decoder, .up = c_info.decoder}),
        &ex::Implementation::name);
    if (glu_impl != implementations.end()) {
      auto raw_up = RawWeight(ctx, stored, 0x500000);
      raw_up.desc.format = logical;
      raw_up.desc.nb = ir::NaturalStrides(logical);
      raw_up.desc.view_of = ir::TensorId{2};
      std::vector<kg::SelectedRowRange> up_ranges;
      for (std::uint64_t m = 0; m < groups; ++m) {
        up_ranges.push_back(kg::SelectedRowRange{.matrix = 0, .first = m * n, .rows = n});
      }
      raw_up.regrouped_weight = kg::SelectedWeightRegroup{
          .stored_format = stored, .stored_tensor = raw_up.tensor, .logical_matrices = up_ranges};

      std::array glu_inputs{raw_w, raw_up,
                            Activation(ctx, ir::ShapeOf({k, 2, groups}), fmt::Encoding::kF32,
                                       GGML_TYPE_F32, 0x3000000)};
      std::array glu_outputs{Activation(ctx, ir::ShapeOf({n, 2, groups}), fmt::Encoding::kF32,
                                        GGML_TYPE_F32, 0x4000000)};

      ir::Node glu_node;
      glu_node.key = ir::Fused(ir::FusedKind::kMatMulGlu);
      glu_node.nsrc = 3;
      glu_node.nout = 1;
      glu_node.SetParams(ir::GluParams{.kind = ir::GluKind::kSwiGlu, .swapped = false});

      auto glu_call = (*source)->Lower(*glu_impl, glu_node, glu_inputs, glu_outputs);
      ASSERT_TRUE(glu_call) << glu_call.error().detail;
      EXPECT_EQ((*glu_call)->launches(),
                groups * (c_info.decoder == de::DecoderId::kAffineSplit ? 2U : 1U));
    }
  }
}

TEST(DecodeSelectedProducts, WholeWeightRegroupingRejectsUnauthenticatedMultipartViews) {
  auto source = de::ProductsSelectedSource();
  ASSERT_TRUE(source);
  const auto implementations = (*source)->Implementations();
  const auto impl = std::ranges::find(implementations, "llmp.decode.vector.affine.split",
                                      &ex::Implementation::name);
  ASSERT_NE(impl, implementations.end());

  auto arena = kg::TensorArena::Create(16);
  ASSERT_TRUE(arena);
  auto* ctx = arena->context();

  fmt::TensorFormat format{.encoding = fmt::Encoding::kAffine,
                           .params = {.bits = 4, .group = 32, .scale = fmt::AffineScale::kBF16},
                           .layout = fmt::Layout::kSplit,
                           .shape = ir::ShapeOf({256, 128, 2})};
  auto raw_w = RawWeight(ctx, format, 0x100000);
  raw_w.desc.view_of = ir::TensorId{1};  // is_view() == true
  // BUT regrouped_weight is not set!

  std::array inputs{raw_w, Activation(ctx, ir::ShapeOf({256, 2, 2}), fmt::Encoding::kF32,
                                      GGML_TYPE_F32, 0x1000000)};
  std::array outputs{
      Activation(ctx, ir::ShapeOf({128, 2, 2}), fmt::Encoding::kF32, GGML_TYPE_F32, 0x2000000)};

  ir::Node node;
  node.key = ir::Primitive(ir::Op::kMatMul);
  node.nsrc = 2;
  node.nout = 1;
  node.SetParams(ir::ProductParams{});

  auto call = (*source)->Lower(*impl, node, inputs, outputs);
  EXPECT_FALSE(call.has_value());
}

TEST(DecodeSelectedProducts, WholeWeightRegroupingRejectsNonRowAddressableFormats) {
  auto source = de::ProductsSelectedSource();
  ASSERT_TRUE(source);
  const auto implementations = (*source)->Implementations();

  auto arena = kg::TensorArena::Create(16);
  ASSERT_TRUE(arena);
  auto* ctx = arena->context();

  const std::array non_row_addressable{
      fmt::TensorFormat{.encoding = fmt::Encoding::kNvfp4,
                        .layout = fmt::Layout::kScaleAtoms,
                        .shape = ir::ShapeOf({256, 256})},
      fmt::TensorFormat{.encoding = fmt::Encoding::kMxfp8,
                        .layout = fmt::Layout::kScaleAtoms,
                        .shape = ir::ShapeOf({256, 256})},
      fmt::TensorFormat{.encoding = fmt::Encoding::kMxfp4,
                        .layout = fmt::Layout::kScaleAtoms,
                        .shape = ir::ShapeOf({256, 256})},
      // Misaligned kFp8Scaled (128 is not a multiple of block_rows=256) splits a scale tile.
      fmt::TensorFormat{.encoding = fmt::Encoding::kFp8Scaled,
                        .params = {.block_rows = 256, .block_cols = 128},
                        .layout = fmt::Layout::kSplit,
                        .shape = ir::ShapeOf({256, 256})},
  };

  for (const auto& stored : non_row_addressable) {
    SCOPED_TRACE(fmt::Info(stored.encoding).name);
    EXPECT_FALSE(ir::RowAddressable(stored));

    fmt::TensorFormat logical = stored;
    logical.shape = ir::ShapeOf({256, 128, 2});

    const auto decoder = de::DecoderOf(stored);
    if (!decoder) continue;
    const auto impl = std::ranges::find(
        implementations,
        de::ImplementationName({.tmpl = de::Template::kVector, .gate = *decoder, .up = *decoder}),
        &ex::Implementation::name);
    if (impl == implementations.end()) continue;

    auto raw_w = RawWeight(ctx, stored, 0x100000);
    raw_w.desc.format = logical;
    raw_w.desc.nb = ir::NaturalStrides(logical);
    raw_w.desc.view_of = ir::TensorId{1};
    std::vector<kg::SelectedRowRange> ranges;
    for (std::uint64_t m = 0; m < 2; ++m) {
      ranges.push_back(kg::SelectedRowRange{.matrix = 0, .first = m * 128, .rows = 128});
    }
    raw_w.regrouped_weight = kg::SelectedWeightRegroup{
        .stored_format = stored, .stored_tensor = raw_w.tensor, .logical_matrices = ranges};

    std::array inputs{raw_w, Activation(ctx, ir::ShapeOf({256, 2, 2}), fmt::Encoding::kF32,
                                        GGML_TYPE_F32, 0x1000000)};
    std::array outputs{
        Activation(ctx, ir::ShapeOf({128, 2, 2}), fmt::Encoding::kF32, GGML_TYPE_F32, 0x2000000)};

    ir::Node node;
    node.key = ir::Primitive(ir::Op::kMatMul);
    node.nsrc = 2;
    node.nout = 1;
    node.SetParams(ir::ProductParams{});

    auto call = (*source)->Lower(*impl, node, inputs, outputs);
    EXPECT_FALSE(call.has_value());
  }
}

TEST(DecodeSelectedProducts, WholeWeightRegroupingRejectsMismatchedRowRanges) {
  auto source = de::ProductsSelectedSource();
  ASSERT_TRUE(source);
  const auto implementations = (*source)->Implementations();
  const auto impl = std::ranges::find(implementations, "llmp.decode.vector.affine.split",
                                      &ex::Implementation::name);
  ASSERT_NE(impl, implementations.end());

  auto arena = kg::TensorArena::Create(16);
  ASSERT_TRUE(arena);
  auto* ctx = arena->context();

  fmt::TensorFormat stored{.encoding = fmt::Encoding::kAffine,
                           .params = {.bits = 4, .group = 32, .scale = fmt::AffineScale::kBF16},
                           .layout = fmt::Layout::kSplit,
                           .shape = ir::ShapeOf({256, 256})};
  fmt::TensorFormat logical = stored;
  logical.shape = ir::ShapeOf({256, 128, 2});

  auto raw_w = RawWeight(ctx, stored, 0x100000);
  raw_w.desc.format = logical;
  raw_w.desc.nb = ir::NaturalStrides(logical);
  raw_w.desc.view_of = ir::TensorId{1};
  // Mismatched row range: rows = 64 != 128
  std::vector<kg::SelectedRowRange> bad_ranges{
      kg::SelectedRowRange{.matrix = 0, .first = 0, .rows = 64},
      kg::SelectedRowRange{.matrix = 0, .first = 64, .rows = 64},
  };
  raw_w.regrouped_weight = kg::SelectedWeightRegroup{
      .stored_format = stored, .stored_tensor = raw_w.tensor, .logical_matrices = bad_ranges};

  std::array inputs{raw_w, Activation(ctx, ir::ShapeOf({256, 2, 2}), fmt::Encoding::kF32,
                                      GGML_TYPE_F32, 0x1000000)};
  std::array outputs{
      Activation(ctx, ir::ShapeOf({128, 2, 2}), fmt::Encoding::kF32, GGML_TYPE_F32, 0x2000000)};

  ir::Node node;
  node.key = ir::Primitive(ir::Op::kMatMul);
  node.nsrc = 2;
  node.nout = 1;
  node.SetParams(ir::ProductParams{});

  auto call = (*source)->Lower(*impl, node, inputs, outputs);
  EXPECT_FALSE(call.has_value());
}

TEST(DecodeSelectedProductsGpuTest, I16ExplicitArithmeticPaysTwoLaunchesAndBindsCheckedWorkspace) {
  const auto source = Checked(de::ProductsSelectedSource());
  const auto implementations = source->Implementations();
  const auto at = std::ranges::find(implementations, "llmp.decode.vector_i16.q8_0.ggml_blocks",
                                    &ex::Implementation::name);
  ASSERT_NE(at, implementations.end());
  llmp::providers::fake::FakeDeviceExecution execution;
  const auto stream = execution.CreateStream();
  ASSERT_TRUE(stream);
  auto launch = source->Launch(0, execution, *stream, {});
  ASSERT_TRUE(launch) << launch.error().detail;
  for (const auto rows : {1U, 2U, 8U, 16U, 17U}) {
    auto arena = Checked(kg::TensorArena::Create(12));
    const fmt::TensorFormat f{.encoding = fmt::Encoding::kQ8_0,
                              .layout = fmt::Layout::kGgmlBlocks,
                              .shape = ir::ShapeOf({160, 11})};
    std::array inputs{RawWeight(arena.context(), f, 0x100000),
                      Activation(arena.context(), ir::ShapeOf({160, rows}), fmt::Encoding::kF32,
                                 GGML_TYPE_F32, 0x200000)};
    std::array outputs{Activation(arena.context(), ir::ShapeOf({11, rows}), fmt::Encoding::kF32,
                                  GGML_TYPE_F32, 0x300000)};
    ir::Node node;
    node.key = ir::Primitive(ir::Op::kMatMul);
    node.nsrc = 2;
    node.nout = 1;
    EXPECT_FALSE(source->Lower(*at, node, inputs, outputs));
    node.SetParams(ir::ProductParams{.arithmetic = ir::ProductArithmetic::kBf16F32});
    EXPECT_FALSE(source->Lower(*at, node, inputs, outputs));
    node.SetParams(ir::ProductParams{.arithmetic = ir::ProductArithmetic::kBlock32I16F32});
    auto call = source->Lower(*at, node, inputs, outputs);
    if (rows > 16) {
      EXPECT_FALSE(call);
      continue;
    }
    ASSERT_TRUE(call) << call.error().detail;
    const auto bytes = 72ULL * 5 * rows;
    EXPECT_EQ((*call)->scratch_bytes(), bytes);
    EXPECT_EQ((*call)->launches(), 2U);
    EXPECT_TRUE((*call)->capturable(**launch));
    for (const kg::SelectedWorkspace bad : {kg::SelectedWorkspace{},
                                            {.base = 0x400000, .bytes = bytes - 1},
                                            {.base = 0x400001, .bytes = bytes},
                                            {.base = 0x400004, .bytes = bytes},
                                            {.base = 0x100000, .bytes = bytes},
                                            {.base = 0x200000, .bytes = bytes},
                                            {.base = 0x300000, .bytes = bytes},
                                            {.base = UINT64_MAX - 7, .bytes = bytes}})
      EXPECT_FALSE((*call)->Bind(*at, **launch, bad));
    auto bound = (*call)->Bind(*at, **launch, {.base = 0x400000, .bytes = bytes});
    ASSERT_TRUE(bound) << bound.error().detail;
    EXPECT_FALSE((*bound)->Run({.handle = reinterpret_cast<void*>(0x1234)}));
    // Changing descriptor geometry after binding cannot enqueue a stale graph.
    kg::TensorOf(inputs[1].tensor)->nb[1] += 16;
    EXPECT_FALSE((*bound)->Run((*launch)->stream()));
  }
  const auto fence = execution.Record(*stream);
  ASSERT_TRUE(fence);
  execution.Drain();
  ASSERT_TRUE(execution.Query(*fence));
  EXPECT_TRUE(execution.Release(*fence));
  EXPECT_TRUE(execution.DestroyStream(*stream));
}
TEST(DecodeSelectedProductsGpuTest, ExplicitI16PreparedActivationBindsCurrentPaidStorage) {
  const auto prep_source = Checked(de::I16PrepareSelectedSource());
  const auto dot_source = Checked(de::ProductsSelectedSource());
  for (const bool prepare : {true, false}) {
    const auto source = prepare ? prep_source : dot_source;
    const auto implementations = source->Implementations();
    const auto name = prepare ? "llmp.decode.prepare_i16.q8_0.ggml_blocks"
                              : "llmp.decode.prepared_i16_product.q8_0.ggml_blocks";
    const auto at = std::ranges::find(implementations, name, &ex::Implementation::name);
    ASSERT_NE(at, implementations.end());
    llmp::providers::fake::FakeDeviceExecution execution;
    const auto stream = Checked(execution.CreateStream());
    auto launch = source->Launch(0, execution, stream, {});
    ASSERT_TRUE(launch) << launch.error().detail;
    auto arena = Checked(kg::TensorArena::Create(12));
    auto x = Activation(arena.context(), ir::ShapeOf({160, 2}), fmt::Encoding::kF32, GGML_TYPE_F32,
                        0x200000);
    auto p = Activation(arena.context(), ir::ShapeOf({360, 2}), fmt::Encoding::kU8, GGML_TYPE_I8,
                        0x400000);
    const auto w = RawWeight(arena.context(),
                             {.encoding = fmt::Encoding::kQ8_0,
                              .layout = fmt::Layout::kGgmlBlocks,
                              .shape = ir::ShapeOf({160, 11})},
                             0x100000);
    auto y = Activation(arena.context(), ir::ShapeOf({11, 2}), fmt::Encoding::kF32, GGML_TYPE_F32,
                        0x300000);
    std::vector<kg::SelectedOperand> inputs = prepare ? std::vector{x} : std::vector{w, x, p};
    std::array outputs{prepare ? p : y};
    ir::Node node;
    node.key = ir::Fused(prepare ? ir::FusedKind::kPrepareI16 : ir::FusedKind::kPreparedI16Product);
    node.nsrc = prepare ? 1 : 3;
    node.nout = 1;
    if (!prepare)
      node.SetParams(ir::ProductParams{.arithmetic = ir::ProductArithmetic::kBlock32I16F32});
    auto call = source->Lower(*at, node, inputs, outputs);
    ASSERT_TRUE(call) << call.error().detail;
    EXPECT_EQ((*call)->scratch_bytes(), 0U);
    EXPECT_EQ((*call)->launches(), 1U);
    auto bound = (*call)->Bind(*at, **launch, {});
    ASSERT_TRUE(bound) << bound.error().detail;
    // Every external call receives the executor's shared pool capacity, even
    // when this operation consumes none of it. This address is never accessed.
    const auto shared_pool = (*call)->Bind(*at, **launch, {.base = 0x900000, .bytes = 4096});
    ASSERT_TRUE(shared_pool) << shared_pool.error().detail;
    EXPECT_FALSE((*bound)->Run({.handle = reinterpret_cast<void*>(0x1234)}));
    for (const auto address : {0x400001ULL, 0x400004ULL, 0x200000ULL, 0x100000ULL}) {
      if (prepare && address == 0x100000ULL) continue;  // W is not a prepare dependency.
      kg::TensorArena::Bind(kg::TensorOf(p.tensor), address);
      EXPECT_FALSE((*call)->Bind(*at, **launch, {}));
      EXPECT_FALSE((*bound)->Run((*launch)->stream()));
    }
    kg::TensorArena::Bind(kg::TensorOf(p.tensor), 0x400000);
    kg::TensorOf(p.tensor)->nb[1] += 8;
    EXPECT_FALSE((*bound)->Run((*launch)->stream()));
    EXPECT_FALSE((*call)->Bind(*at, **launch, {}));
    const auto fence = Checked(execution.Record(stream));
    execution.Drain();
    EXPECT_TRUE(execution.Query(fence));
    EXPECT_TRUE(execution.Release(fence));
    EXPECT_TRUE(execution.DestroyStream(stream));
  }
}

// Track 2AY: kPermutedSplit BF16 zero-point affine supports bf16_inputs,
// bf16_x + bf16_y + kBf16F32, allocates permuted input scratch, and balances
// DequantGemmSlice evenly across slices.
TEST(DecodeSelectedProducts, PermutedSplitBf16IoAndBalancedSlice) {
  EXPECT_EQ(de::DequantGemmSlice(28672, 8192), 1024U);
  EXPECT_EQ(de::DequantGemmSlice(8192, 28672), 4096U);
  EXPECT_EQ(de::DequantGemmSlice(8192, 1024), 1024U);
  EXPECT_EQ(de::DequantGemmSlice(28672, 1024), 1024U);
  // Permuted BF16 input still allocates the permuted input scratch buffer.
  EXPECT_GT(de::DequantGemmScratch(8192, 4096, 512, /*bf16_input=*/true, /*permuted=*/true),
            de::DequantGemmScratch(8192, 4096, 512, /*bf16_input=*/true, /*permuted=*/false));
  EXPECT_EQ(de::DequantGemmScratch(8192, 4096, 512, /*bf16_input=*/true, /*permuted=*/true),
            de::DequantGemmScratch(8192, 4096, 512, /*bf16_input=*/false, /*permuted=*/true));

  if (!de::CompiledFor(121)) GTEST_SKIP() << kNotBuiltFor121;
  std::vector<ex::Implementation> impls = kg::PlanningImplementations();
  for (auto& impl : de::Implementations()) impls.push_back(std::move(impl));
  auto created = ex::Registry::Create(std::move(impls));
  ASSERT_TRUE(created);
  const ex::Registry registry = std::move(*created);
  const pl::DeviceFacts gb10{.device_class = "sm_121", .arch = 121, .features = ex::kBf16Mma};

  fmt::TensorFormat w{.encoding = fmt::Encoding::kAffine,
                      .layout = fmt::Layout::kPermutedSplit,
                      .stacked = 1,
                      .shape = {.ne = {2048, 1024, 1, 1}, .rank = 2}};
  w.params.bits = 4;
  w.params.group = 128;
  w.params.scale = fmt::AffineScale::kBF16;
  w.params.zero_point = true;
  w.params.f16_activations = false;
  ir::Builder b;
  const auto x =
      b.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({2048, de::kDequantGemmMinRows})));
  const auto w0 = b.Weight(w, ir::WeightRef{.role = 0});
  const auto w1 = b.Weight(w, ir::WeightRef{.role = 1});
  const auto y0 = b.MatMul(w0, x);
  const auto y1 = b.MatMul(w1, x);
  b.Output(b.Add(y0, y1));
  auto g = std::move(b).Finish();
  ASSERT_TRUE(g) << g.error().detail;
  pl::Policy policy;
  pl::Canonicalize(policy);
  const auto plan = pl::Plan(std::move(*g), registry, gb10, policy);
  ASSERT_TRUE(plan) << plan.error().detail;
  EXPECT_TRUE(
      std::ranges::any_of(plan->applied, [](const auto& a) { return a.pattern == "bf16_inputs"; }));
  int permuted_dequant = 0;
  for (const auto& step : plan->steps) {
    if (registry.at(step.implementation).name == "llmp.decode.dequant_gemm.affine.permuted_split")
      ++permuted_dequant;
  }
  EXPECT_EQ(permuted_dequant, 2);

  // Lowering kPermutedSplit kDequantGemm with BF16 input + BF16 output + kBf16F32.
  auto source = de::ProductsSelectedSource();
  ASSERT_TRUE(source);
  const auto prod_impls = (*source)->Implementations();
  const auto it = std::ranges::find(prod_impls, "llmp.decode.dequant_gemm.affine.permuted_split",
                                    &ex::Implementation::name);
  ASSERT_NE(it, prod_impls.end());
  auto arena = kg::TensorArena::Create(16);
  ASSERT_TRUE(arena);
  auto* c = arena->context();
  auto rw = RawWeight(c, w, 0x100000);
  std::array inputs{rw, Activation(c, ir::ShapeOf({2048, de::kDequantGemmMinRows}),
                                   fmt::Encoding::kBF16, GGML_TYPE_BF16, 0x1000000)};
  std::array outputs{Activation(c, ir::ShapeOf({1024, de::kDequantGemmMinRows}),
                                fmt::Encoding::kBF16, GGML_TYPE_BF16, 0x2000000)};
  ir::Node node;
  node.key = ir::Primitive(ir::Op::kMatMul);
  node.nsrc = 2;
  node.nout = 1;
  node.SetParams(ir::ProductParams{.arithmetic = ir::ProductArithmetic::kBf16F32});
  auto call = (*source)->Lower(*it, node, inputs, outputs);
  ASSERT_TRUE(call) << call.error().detail;
  EXPECT_EQ((*call)->scratch_bytes(),
            de::DequantGemmScratch(2048, 1024, de::kDequantGemmMinRows, true, true));
  EXPECT_EQ((*call)->launches(), 3U);  // 1 permute + 1 slice * (dequant + gemm)
}

TEST(SelectedProducts, LowersDequantGemmHcMix) {
  auto source = de::ProductsSelectedSource();
  ASSERT_TRUE(source);
  const auto prod_impls = (*source)->Implementations();
  const auto it = std::ranges::find(prod_impls, "llmp.decode.dequant_gemm_hc_mix.affine.split",
                                    &ex::Implementation::name);
  ASSERT_NE(it, prod_impls.end());

  fmt::TensorFormat w;
  w.encoding = fmt::Encoding::kAffine;
  w.layout = fmt::Layout::kSplit;
  w.shape = ir::ShapeOf({320, 10240});
  w.params.bits = 4;
  w.params.group = 32;
  w.params.scale = fmt::AffineScale::kBF16;
  w.params.zero_point = false;
  w.params.f16_activations = false;

  for (const bool rounded : {true, false}) {
    auto arena = kg::TensorArena::Create(16);
    ASSERT_TRUE(arena);
    auto* c = arena->context();
    auto rw = RawWeight(c, w, 0x100000);
    auto lob =
        Activation(c, ir::ShapeOf({320, 128}), fmt::Encoding::kBF16, GGML_TYPE_BF16, 0x2000000);
    auto xn =
        Activation(c, ir::ShapeOf({10240, 128}), fmt::Encoding::kBF16, GGML_TYPE_BF16, 0x3000000);
    auto out = Activation(c, ir::ShapeOf({2560, 128}),
                          rounded ? fmt::Encoding::kBF16 : fmt::Encoding::kF32,
                          rounded ? GGML_TYPE_BF16 : GGML_TYPE_F32, 0x4000000);
    ir::Node node;
    node.key = ir::Fused(ir::FusedKind::kMatMulHcFold);
    node.nsrc = 3;
    node.nout = 1;
    node.SetParams(ir::HcFoldParams{.streams = 4, .prepared = false, .rounded = rounded});
    std::array inputs{rw, lob, xn};
    std::array outputs{out};
    auto call = (*source)->Lower(*it, node, inputs, outputs);
    ASSERT_TRUE(call) << "rounded=" << rounded << ": " << call.error().detail;
    EXPECT_EQ((*call)->scratch_bytes(), 0U);
    EXPECT_EQ((*call)->launches(), 1U);
  }
}

TEST(DecodeSelectedProducts, CapabilityGatedDispatchCoversUntestedArchitectures) {
  const auto impls = de::Implementations();
  const auto find = [&](std::string_view name) -> const ex::Implementation* {
    const auto it = std::ranges::find(impls, name, &ex::Implementation::name);
    return it == impls.end() ? nullptr : &*it;
  };

  // NVFP4 small-M MMA (.rows) uses needs = kF16Mma, forbids = kHwFp4 instead of
  // hardcoded min_arch = 80 / max_arch = 89, so H100 (sm_90) and RTX 4090 (sm_89)
  // inherit it while Blackwell (sm_100/sm_120/sm_121) is excluded.
  const auto* nvfp4_rows = find("llmp.decode.vector.nvfp4.split.rows");
  ASSERT_NE(nvfp4_rows, nullptr);
  ASSERT_TRUE(nvfp4_rows->capability.has_value());
  EXPECT_EQ(nvfp4_rows->capability->device.min_arch, 0U);
  EXPECT_EQ(nvfp4_rows->capability->device.max_arch, 0xFFFFFFFFU);
  EXPECT_NE(nvfp4_rows->capability->device.needs & ex::kF16Mma, 0U);
  EXPECT_NE(nvfp4_rows->capability->device.forbids & ex::kHwFp4, 0U);

  auto device_matches = [](const ex::DeviceRange& d, std::uint32_t arch) {
    const std::uint32_t f = ex::FeaturesForArch(arch);
    return arch >= d.min_arch && arch <= d.max_arch && (f & d.needs) == d.needs &&
           (f & d.forbids) == 0U;
  };
  for (const std::uint32_t arch : {86U, 89U, 90U}) {
    EXPECT_TRUE(device_matches(nvfp4_rows->capability->device, arch)) << "sm_" << arch;
  }
  for (const std::uint32_t arch : {100U, 120U, 121U}) {
    EXPECT_FALSE(device_matches(nvfp4_rows->capability->device, arch)) << "sm_" << arch;
  }

  // Hardware FP8/FP4 TMA GEMMs (when compiled into this build) gate on
  // capability bits without max_arch = 121.
  if (const auto* fp8_gemm = find("llmp.decode.fp8_gemm.fp8_scaled.split")) {
    ASSERT_TRUE(fp8_gemm->capability.has_value());
    EXPECT_EQ(fp8_gemm->capability->device.max_arch, 0xFFFFFFFFU);
    EXPECT_EQ(fp8_gemm->capability->device.needs, ex::kHwFp8 | ex::kTma);
    EXPECT_FALSE(device_matches(fp8_gemm->capability->device, 86));
    EXPECT_FALSE(device_matches(fp8_gemm->capability->device, 89));
    for (const std::uint32_t arch : {90U, 100U, 120U, 121U}) {
      EXPECT_TRUE(device_matches(fp8_gemm->capability->device, arch)) << "sm_" << arch;
    }
  }
  if (const auto* fp4_gemm = find("llmp.decode.fp4_gemm.nvfp4.scale_atoms")) {
    ASSERT_TRUE(fp4_gemm->capability.has_value());
    EXPECT_EQ(fp4_gemm->capability->device.max_arch, 0xFFFFFFFFU);
    EXPECT_EQ(fp4_gemm->capability->device.needs, ex::kHwFp4 | ex::kBlockScaledMma | ex::kTma);
    for (const std::uint32_t arch : {86U, 89U, 90U}) {
      EXPECT_FALSE(device_matches(fp4_gemm->capability->device, arch)) << "sm_" << arch;
    }
    for (const std::uint32_t arch : {100U, 120U, 121U}) {
      EXPECT_TRUE(device_matches(fp4_gemm->capability->device, arch)) << "sm_" << arch;
    }
  }

  // Positive-capability FP8 prefill & GLU dispatch across architectures:
  // pre-TMA MMA GPUs (sm_80, sm_86, sm_89) select dequant_gemm / dequant_gemm_glu
  // (never falling into a no-man's-land kMatrix hole on sm_89 where kHwFp8 && !kTma);
  // TMA GPUs (sm_90+) promote to native fp8_gemm when compiled.
  auto created = ex::Registry::Create(de::Implementations());
  ASSERT_TRUE(created);

  // Pick a compiled arch so CompiledFor(q.arch) passes while we sweep synthetic
  // capability feature masks (and verify portable arch=0 DeviceRange matching).
  std::uint32_t probe_arch = 0;
  for (const std::uint32_t a : {89U, 86U, 80U, 90U, 120U, 121U}) {
    if (de::CompiledFor(a)) {
      probe_arch = a;
      break;
    }
  }
  if (probe_arch != 0U) {
    const std::array fp8_matmul_ops = {
        ex::OperandFormat{.operand = 0,
                          .encoding = fmt::Encoding::kFp8Scaled,
                          .layout = fmt::Layout::kSplit,
                          .params = {.fp8_inputs = true, .block_rows = 128, .block_cols = 128},
                          .ne = {128, 128, 1, 1}},
        ex::OperandFormat{.operand = 1,
                          .encoding = fmt::Encoding::kF32,
                          .layout = fmt::Layout::kDense,
                          .ne = {128, 512, 1, 1}},
        ex::OperandFormat{.operand = ex::kOutputOperand,
                          .encoding = fmt::Encoding::kF32,
                          .layout = fmt::Layout::kDense,
                          .ne = {128, 512, 1, 1}},
    };
    const std::array fp8_glu_ops = {
        ex::OperandFormat{.operand = 0,
                          .encoding = fmt::Encoding::kFp8Scaled,
                          .layout = fmt::Layout::kSplit,
                          .params = {.block_rows = 128, .block_cols = 128},
                          .ne = {128, 128, 1, 1}},
        ex::OperandFormat{.operand = 1,
                          .encoding = fmt::Encoding::kFp8Scaled,
                          .layout = fmt::Layout::kSplit,
                          .params = {.block_rows = 128, .block_cols = 128},
                          .ne = {128, 128, 1, 1}},
        ex::OperandFormat{.operand = 2,
                          .encoding = fmt::Encoding::kF32,
                          .layout = fmt::Layout::kDense,
                          .ne = {128, 512, 1, 1}},
        ex::OperandFormat{.operand = ex::kOutputOperand,
                          .encoding = fmt::Encoding::kF32,
                          .layout = fmt::Layout::kDense,
                          .ne = {128, 512, 1, 1}},
    };
    for (const std::uint32_t synth_arch : {80U, 86U, 89U}) {
      ex::CapabilityQuery q{.op = ir::Primitive(ir::Op::kMatMul),
                            .operands = fp8_matmul_ops,
                            .rows = 512,
                            .k = 128,
                            .n = 128,
                            .arch = probe_arch,
                            .features = ex::FeaturesForArch(synth_arch)};
      const auto cands = ex::Candidates(*created, q);
      ASSERT_FALSE(cands.empty()) << "sm_" << synth_arch;
      EXPECT_EQ(created->at(cands.front()).name, "llmp.decode.dequant_gemm.fp8_scaled.split")
          << "sm_" << synth_arch << " must not fall into generic kMatrix";

      ex::CapabilityQuery q_glu{.op = ir::Fused(ir::FusedKind::kMatMulGlu),
                                .operands = fp8_glu_ops,
                                .rows = 512,
                                .k = 128,
                                .n = 128,
                                .arch = probe_arch,
                                .features = ex::FeaturesForArch(synth_arch)};
      const auto glu_cands = ex::Candidates(*created, q_glu);
      ASSERT_FALSE(glu_cands.empty()) << "sm_" << synth_arch;
      EXPECT_EQ(created->at(glu_cands.front()).name,
                "llmp.decode.dequant_gemm_glu.fp8_scaled.split")
          << "sm_" << synth_arch;
    }

    // P1 #3: explicit fp8_activation_encoding="bf16" (no kDeclaredFp8Inputs in
    // policy options) keeps W8A16 dequant_gemm / dequant_gemm_glu even when the
    // checkpoint sets fp8_inputs=true; enabling kDeclaredFp8Inputs on sm_89
    // selects the declared .w8a8 form. The .w8a8 kernels need an image with
    // FP8 MMA for the probe architecture (CompiledFor(arch, kHwFp8)); a build
    // narrowed below sm_89 has none, and there they must give way cleanly.
    const bool w8a8_built = de::CompiledFor(probe_arch, ex::kHwFp8);
    const std::string w8a8 = w8a8_built ? "llmp.decode.dequant_gemm.fp8_scaled.split.w8a8"
                                        : "llmp.decode.dequant_gemm.fp8_scaled.split";
    const std::string glu_w8a8 = w8a8_built ? "llmp.decode.dequant_gemm_glu.fp8_scaled.split.w8a8"
                                            : "llmp.decode.dequant_gemm_glu.fp8_scaled.split";
    {
      auto fp8_glu_declared = fp8_glu_ops;
      fp8_glu_declared[0].params.fp8_inputs = true;
      fp8_glu_declared[1].params.fp8_inputs = true;
      const std::array<std::string_view, 1> fp8_opts{ex::kDeclaredFp8Inputs};

      ex::CapabilityQuery q_bf16{.op = ir::Primitive(ir::Op::kMatMul),
                                 .operands = fp8_matmul_ops,
                                 .rows = 512,
                                 .k = 128,
                                 .n = 128,
                                 .arch = probe_arch,
                                 .features = ex::FeaturesForArch(89U)};
      const auto bf16_cands = ex::Candidates(*created, q_bf16);
      ASSERT_FALSE(bf16_cands.empty());
      EXPECT_EQ(created->at(bf16_cands.front()).name, "llmp.decode.dequant_gemm.fp8_scaled.split");

      ex::CapabilityQuery q_w8a8 = q_bf16;
      q_w8a8.policy.options = fp8_opts;
      const auto w8a8_cands = ex::Candidates(*created, q_w8a8);
      ASSERT_FALSE(w8a8_cands.empty());
      EXPECT_EQ(created->at(w8a8_cands.front()).name, w8a8);

      ex::CapabilityQuery q_glu_bf16{.op = ir::Fused(ir::FusedKind::kMatMulGlu),
                                     .operands = fp8_glu_declared,
                                     .rows = 512,
                                     .k = 128,
                                     .n = 128,
                                     .arch = probe_arch,
                                     .features = ex::FeaturesForArch(89U)};
      const auto glu_bf16_cands = ex::Candidates(*created, q_glu_bf16);
      ASSERT_FALSE(glu_bf16_cands.empty());
      EXPECT_EQ(created->at(glu_bf16_cands.front()).name,
                "llmp.decode.dequant_gemm_glu.fp8_scaled.split");

      ex::CapabilityQuery q_glu_w8a8 = q_glu_bf16;
      q_glu_w8a8.policy.options = fp8_opts;
      const auto glu_w8a8_cands = ex::Candidates(*created, q_glu_w8a8);
      ASSERT_FALSE(glu_w8a8_cands.empty());
      EXPECT_EQ(created->at(glu_w8a8_cands.front()).name, glu_w8a8);

      // P2 #3: BF16-stored activations with kDeclaredFp8Inputs on sm_89 must
      // still select .w8a8 (dense and SwiGLU) rather than falling back to W8A16.
      {
        auto fp8_matmul_bf16_x = fp8_matmul_ops;
        fp8_matmul_bf16_x[1].encoding = fmt::Encoding::kBF16;
        ex::CapabilityQuery q_w8a8_bf16_x = q_w8a8;
        q_w8a8_bf16_x.operands = fp8_matmul_bf16_x;
        const auto cands = ex::Candidates(*created, q_w8a8_bf16_x);
        ASSERT_FALSE(cands.empty());
        EXPECT_EQ(created->at(cands.front()).name, w8a8);

        auto fp8_glu_bf16_x = fp8_glu_declared;
        fp8_glu_bf16_x[2].encoding = fmt::Encoding::kBF16;
        ex::CapabilityQuery q_glu_w8a8_bf16_x = q_glu_w8a8;
        q_glu_w8a8_bf16_x.operands = fp8_glu_bf16_x;
        const auto glu_cands = ex::Candidates(*created, q_glu_w8a8_bf16_x);
        ASSERT_FALSE(glu_cands.empty());
        EXPECT_EQ(created->at(glu_cands.front()).name, glu_w8a8);
      }

      // Ada's dense W8A8 crossover at kFp8W8A8MinRows (128) applies
      // identically to F32 and BF16 input storage.
      for (const std::uint64_t rows :
           {std::uint64_t{17}, std::uint64_t{64}, std::uint64_t{127}, std::uint64_t{128}}) {
        const bool expect_w8a8 = w8a8_built && rows >= de::kFp8W8A8MinRows;
        for (const bool bf16_x : {false, true}) {
          SCOPED_TRACE(std::format("rows={} bf16_x={}", rows, bf16_x));
          auto dense_ops = fp8_matmul_ops;
          dense_ops[1].encoding = bf16_x ? fmt::Encoding::kBF16 : fmt::Encoding::kF32;
          dense_ops[1].ne[1] = rows;
          dense_ops[2].ne[1] = rows;
          ex::CapabilityQuery q_dense = q_w8a8;
          q_dense.operands = dense_ops;
          q_dense.rows = rows;
          const auto cands = ex::Candidates(*created, q_dense);
          ASSERT_FALSE(cands.empty());
          const bool has_w8a8 = std::ranges::any_of(cands, [&](std::size_t idx) {
            return created->at(idx).name == "llmp.decode.dequant_gemm.fp8_scaled.split.w8a8";
          });
          EXPECT_EQ(has_w8a8, expect_w8a8);
          if (expect_w8a8) {
            EXPECT_EQ(created->at(cands.front()).name,
                      "llmp.decode.dequant_gemm.fp8_scaled.split.w8a8");
          } else {
            EXPECT_NE(created->at(cands.front()).name,
                      "llmp.decode.dequant_gemm.fp8_scaled.split.w8a8");
          }

          auto glu_ops = fp8_glu_declared;
          glu_ops[2].encoding = bf16_x ? fmt::Encoding::kBF16 : fmt::Encoding::kF32;
          glu_ops[2].ne[1] = rows;
          glu_ops[3].ne[1] = rows;
          ex::CapabilityQuery q_glu = q_glu_w8a8;
          q_glu.operands = glu_ops;
          q_glu.rows = rows;
          const auto glu_cands = ex::Candidates(*created, q_glu);
          const bool has_glu_w8a8 = std::ranges::any_of(glu_cands, [&](std::size_t idx) {
            return created->at(idx).name == "llmp.decode.dequant_gemm_glu.fp8_scaled.split.w8a8";
          });
          EXPECT_EQ(has_glu_w8a8, expect_w8a8);
          if (expect_w8a8) {
            ASSERT_FALSE(glu_cands.empty());
            EXPECT_EQ(created->at(glu_cands.front()).name,
                      "llmp.decode.dequant_gemm_glu.fp8_scaled.split.w8a8");
          }
        }
      }

      // P2: .w8a8 requires K % 128 == 0 to match TryLaunchFp8MmaDequantGemm{,Glu}.
      // Per-tensor FP8 with K=192 must decline .w8a8 and select .split (W8A16),
      // while K=256 selects .w8a8.
      for (const std::uint64_t k : {std::uint64_t{192}, std::uint64_t{256}}) {
        const std::array pt_matmul_ops = {
            ex::OperandFormat{.operand = 0,
                              .encoding = fmt::Encoding::kFp8Scaled,
                              .layout = fmt::Layout::kSplit,
                              .params = {.fp8_inputs = true,
                                         .block_rows = 128,
                                         .block_cols = static_cast<std::uint32_t>(k)},
                              .ne = {k, 128, 1, 1}},
            ex::OperandFormat{.operand = 1,
                              .encoding = fmt::Encoding::kF32,
                              .layout = fmt::Layout::kDense,
                              .ne = {k, 512, 1, 1}},
            ex::OperandFormat{.operand = ex::kOutputOperand,
                              .encoding = fmt::Encoding::kF32,
                              .layout = fmt::Layout::kDense,
                              .ne = {128, 512, 1, 1}},
        };
        ex::CapabilityQuery q_pt{.op = ir::Primitive(ir::Op::kMatMul),
                                 .operands = pt_matmul_ops,
                                 .rows = 512,
                                 .k = k,
                                 .n = 128,
                                 .arch = probe_arch,
                                 .features = ex::FeaturesForArch(89U),
                                 .policy = {.options = fp8_opts}};
        const auto pt_cands = ex::Candidates(*created, q_pt);
        ASSERT_FALSE(pt_cands.empty()) << "K=" << k;
        EXPECT_EQ(created->at(pt_cands.front()).name,
                  k == 192 ? std::string("llmp.decode.dequant_gemm.fp8_scaled.split") : w8a8)
            << "K=" << k;

        const std::array pt_glu_ops = {
            ex::OperandFormat{.operand = 0,
                              .encoding = fmt::Encoding::kFp8Scaled,
                              .layout = fmt::Layout::kSplit,
                              .params = {.fp8_inputs = true,
                                         .block_rows = 128,
                                         .block_cols = static_cast<std::uint32_t>(k)},
                              .ne = {k, 128, 1, 1}},
            ex::OperandFormat{.operand = 1,
                              .encoding = fmt::Encoding::kFp8Scaled,
                              .layout = fmt::Layout::kSplit,
                              .params = {.fp8_inputs = true,
                                         .block_rows = 128,
                                         .block_cols = static_cast<std::uint32_t>(k)},
                              .ne = {k, 128, 1, 1}},
            ex::OperandFormat{.operand = 2,
                              .encoding = fmt::Encoding::kF32,
                              .layout = fmt::Layout::kDense,
                              .ne = {k, 512, 1, 1}},
            ex::OperandFormat{.operand = ex::kOutputOperand,
                              .encoding = fmt::Encoding::kF32,
                              .layout = fmt::Layout::kDense,
                              .ne = {128, 512, 1, 1}},
        };
        ex::CapabilityQuery q_pt_glu{.op = ir::Fused(ir::FusedKind::kMatMulGlu),
                                     .operands = pt_glu_ops,
                                     .rows = 512,
                                     .k = k,
                                     .n = 128,
                                     .arch = probe_arch,
                                     .features = ex::FeaturesForArch(89U),
                                     .policy = {.options = fp8_opts}};
        const auto pt_glu_cands = ex::Candidates(*created, q_pt_glu);
        ASSERT_FALSE(pt_glu_cands.empty()) << "GLU K=" << k;
        EXPECT_EQ(
            created->at(pt_glu_cands.front()).name,
            k == 192 ? std::string("llmp.decode.dequant_gemm_glu.fp8_scaled.split") : glu_w8a8)
            << "GLU K=" << k;
      }
    }

    // P1 #1: NVFP4 fused GLU requires cp.async (kInt8Mma | kBf16Mma, sm_80+),
    // so sm_75 (which has kInt8Mma but not kBf16Mma) must never select it.
    for (const auto layout : {fmt::Layout::kSplit, fmt::Layout::kScaleAtoms}) {
      const std::array nvfp4_glu_ops = {
          ex::OperandFormat{.operand = 0,
                            .encoding = fmt::Encoding::kNvfp4,
                            .layout = layout,
                            .ne = {128, 128, 1, 1}},
          ex::OperandFormat{.operand = 1,
                            .encoding = fmt::Encoding::kNvfp4,
                            .layout = layout,
                            .ne = {128, 128, 1, 1}},
          ex::OperandFormat{.operand = 2,
                            .encoding = fmt::Encoding::kF32,
                            .layout = fmt::Layout::kDense,
                            .ne = {128, 512, 1, 1}},
          ex::OperandFormat{.operand = ex::kOutputOperand,
                            .encoding = fmt::Encoding::kF32,
                            .layout = fmt::Layout::kDense,
                            .ne = {128, 512, 1, 1}},
      };
      ex::CapabilityQuery q_sm75{.op = ir::Fused(ir::FusedKind::kMatMulGlu),
                                 .operands = nvfp4_glu_ops,
                                 .rows = 512,
                                 .k = 128,
                                 .n = 128,
                                 .arch = probe_arch,
                                 .features = ex::FeaturesForArch(75U)};
      const auto sm75_cands = ex::Candidates(*created, q_sm75);
      for (const std::size_t idx : sm75_cands) {
        EXPECT_NE(created->at(idx).name, "llmp.decode.dequant_gemm_glu.nvfp4.split");
        EXPECT_NE(created->at(idx).name, "llmp.decode.dequant_gemm_glu.nvfp4.scale_atoms");
      }
    }

    // AWQ/GPTQ F16-zp GLU fusion must stay enabled past 1024 rows (e.g. PF2048).
    const std::array f16_zp_glu_ops = {
        ex::OperandFormat{.operand = 0,
                          .encoding = fmt::Encoding::kAffine,
                          .layout = fmt::Layout::kSplit,
                          .params = {.bits = 4,
                                     .group = 128,
                                     .scale = fmt::AffineScale::kF16,
                                     .zero_point = true,
                                     .f16_activations = true},
                          .ne = {128, 128, 1, 1}},
        ex::OperandFormat{.operand = 1,
                          .encoding = fmt::Encoding::kAffine,
                          .layout = fmt::Layout::kSplit,
                          .params = {.bits = 4,
                                     .group = 128,
                                     .scale = fmt::AffineScale::kF16,
                                     .zero_point = true,
                                     .f16_activations = true},
                          .ne = {128, 128, 1, 1}},
        ex::OperandFormat{.operand = 2,
                          .encoding = fmt::Encoding::kF32,
                          .layout = fmt::Layout::kDense,
                          .ne = {128, 2048, 1, 1}},
        ex::OperandFormat{.operand = ex::kOutputOperand,
                          .encoding = fmt::Encoding::kF32,
                          .layout = fmt::Layout::kDense,
                          .ne = {128, 2048, 1, 1}},
    };
    ex::CapabilityQuery q_awq_glu{.op = ir::Fused(ir::FusedKind::kMatMulGlu),
                                  .operands = f16_zp_glu_ops,
                                  .rows = 2048,
                                  .k = 128,
                                  .n = 128,
                                  .arch = probe_arch,
                                  .features = ex::FeaturesForArch(89)};
    const auto awq_glu_cands = ex::Candidates(*created, q_awq_glu);
    ASSERT_FALSE(awq_glu_cands.empty());
    EXPECT_EQ(created->at(awq_glu_cands.front()).name, "llmp.decode.dequant_gemm_glu.affine.split");

    // Feature Monotonicity invariant: across sm_75..sm_130 synthetic profiles
    // (with kDeclaredFp8Inputs enabled so native kFp8Gemm participates when
    // compiled), adding any single capability bit F never degrades the winning
    // candidate's (rung, priority) rank.
    constexpr std::array kProfileArches = {75U, 80U, 86U, 89U, 90U, 100U, 120U, 121U, 130U};
    constexpr std::array kAllFeatureBits = {
        ex::kBf16Mma, ex::kInt8Mma,  ex::kHwFp8, ex::kHwFp4, ex::kBlockScaledMma,
        ex::kF16Mma,  ex::kClusters, ex::kPdl,   ex::kTma,
    };
    const std::array<std::string_view, 1> fp8_opts{ex::kDeclaredFp8Inputs};
    const bool has_fp8_gemm = find("llmp.decode.fp8_gemm.fp8_scaled.split") != nullptr;
    for (const std::uint32_t synth_arch : kProfileArches) {
      const std::uint32_t base_f = ex::FeaturesForArch(synth_arch);
      const std::uint32_t query_arch = de::CompiledFor(synth_arch) ? synth_arch : probe_arch;
      ex::CapabilityQuery q_base{.op = ir::Primitive(ir::Op::kMatMul),
                                 .operands = fp8_matmul_ops,
                                 .rows = 512,
                                 .k = 128,
                                 .n = 128,
                                 .arch = query_arch,
                                 .features = base_f};
      q_base.policy.options = fp8_opts;
      const auto base_cands = ex::Candidates(*created, q_base);
      ASSERT_FALSE(base_cands.empty()) << "sm_" << synth_arch;
      const auto& base_cap = *created->at(base_cands.front()).capability;
      if (has_fp8_gemm && synth_arch >= 90U) {
        if (de::CompiledForBlockScaledMma(query_arch)) {
          EXPECT_EQ(created->at(base_cands.front()).name, "llmp.decode.fp8_gemm.fp8_scaled.split")
              << "sm_" << synth_arch;
        } else {
          EXPECT_EQ(created->at(base_cands.front()).name,
                    "llmp.decode.dequant_gemm.fp8_scaled.split.w8a8")
              << "sm_" << synth_arch << " lacks SM120 CUTLASS SASS and must fall back cleanly";
        }
      }
      for (const std::uint32_t bit : kAllFeatureBits) {
        ex::CapabilityQuery q_plus = q_base;
        q_plus.features = base_f | bit;
        const auto plus_cands = ex::Candidates(*created, q_plus);
        ASSERT_FALSE(plus_cands.empty()) << "sm_" << synth_arch << " | " << bit;
        const auto& plus_cap = *created->at(plus_cands.front()).capability;
        EXPECT_TRUE(static_cast<int>(plus_cap.rung) < static_cast<int>(base_cap.rung) ||
                    (plus_cap.rung == base_cap.rung && plus_cap.priority >= base_cap.priority))
            << "monotonicity violated on sm_" << synth_arch << " adding bit " << bit << " ("
            << created->at(base_cands.front()).name << " -> "
            << created->at(plus_cands.front()).name << ")";
      }
    }

    // D-143: llmp_decode_cutlass (fp8_gemm / fp4_gemm) is compiled only for
    // SM120-family block-scaled MMA archs (120a, 121a). sm_90, sm_100 and
    // sm_130 (PTX) must never select CUTLASS fp8_gemm/fp4_gemm, while sm_120
    // and sm_121 must select them.
    {
      const std::array fp4_matmul_ops = {
          ex::OperandFormat{.operand = 0,
                            .encoding = fmt::Encoding::kNvfp4,
                            .layout = fmt::Layout::kScaleAtoms,
                            .params = {.tensor_scale = true, .fp4_inputs = true},
                            .ne = {128, 128, 1, 1}},
          ex::OperandFormat{.operand = 1,
                            .encoding = fmt::Encoding::kF32,
                            .layout = fmt::Layout::kDense,
                            .ne = {128, 512, 1, 1}},
          ex::OperandFormat{.operand = ex::kOutputOperand,
                            .encoding = fmt::Encoding::kF32,
                            .layout = fmt::Layout::kDense,
                            .ne = {128, 512, 1, 1}},
      };
      const std::array<std::string_view, 1> fp4_opts{ex::kDeclaredFp4Inputs};
      const bool has_fp4_gemm = find("llmp.decode.fp4_gemm.nvfp4.scale_atoms") != nullptr;
      for (const std::uint32_t a : {90U, 100U, 120U, 121U, 130U}) {
        if (!de::CompiledFor(a)) continue;
        const bool expect_cutlass = de::CompiledForBlockScaledMma(a);
        if (has_fp8_gemm) {
          ex::CapabilityQuery q_fp8{.op = ir::Primitive(ir::Op::kMatMul),
                                    .operands = fp8_matmul_ops,
                                    .rows = 512,
                                    .k = 128,
                                    .n = 128,
                                    .arch = a,
                                    .features = ex::FeaturesForArch(a)};
          q_fp8.policy.options = fp8_opts;
          const auto cands = ex::Candidates(*created, q_fp8);
          ASSERT_FALSE(cands.empty()) << "sm_" << a;
          EXPECT_EQ(created->at(cands.front()).name,
                    expect_cutlass ? "llmp.decode.fp8_gemm.fp8_scaled.split"
                                   : "llmp.decode.dequant_gemm.fp8_scaled.split.w8a8")
              << "sm_" << a;
        }
        if (has_fp4_gemm) {
          ex::CapabilityQuery q_fp4{.op = ir::Primitive(ir::Op::kMatMul),
                                    .operands = fp4_matmul_ops,
                                    .rows = 512,
                                    .k = 128,
                                    .n = 128,
                                    .arch = a,
                                    .features = ex::FeaturesForArch(a)};
          q_fp4.policy.options = fp4_opts;
          const auto cands = ex::Candidates(*created, q_fp4);
          ASSERT_FALSE(cands.empty()) << "sm_" << a;
          if (expect_cutlass) {
            EXPECT_EQ(created->at(cands.front()).name, "llmp.decode.fp4_gemm.nvfp4.scale_atoms")
                << "sm_" << a;
          } else {
            EXPECT_NE(created->at(cands.front()).name, "llmp.decode.fp4_gemm.nvfp4.scale_atoms")
                << "sm_" << a;
          }
        }
      }
    }
  }

  // Portable arch=0 DeviceRange check: core MMA kernels do not require CUDA min_arch=80.
  for (const char* name :
       {"llmp.decode.matrix.fp8_scaled.split", "llmp.decode.dequant_gemm.fp8_scaled.split",
        "llmp.decode.dequant_gemm_glu.affine.split", "llmp.decode.dequant_gemm_glu.nvfp4.split",
        "llmp.decode.dequant_gemm_glu.nvfp4.scale_atoms"}) {
    const auto* impl = find(name);
    ASSERT_NE(impl, nullptr) << name;
    ASSERT_TRUE(impl->capability.has_value()) << name;
    EXPECT_EQ(impl->capability->device.min_arch, 0U) << name;
    EXPECT_EQ(impl->capability->device.max_arch, 0xFFFFFFFFU) << name;
  }

  // Exact kBf16F32 NVFP4 DequantGemmGlu is gated on kBf16Mma && !kHwFp4 from 32 rows.
  for (const char* name : {"llmp.decode.dequant_gemm_glu.nvfp4.split",
                           "llmp.decode.dequant_gemm_glu.nvfp4.scale_atoms"}) {
    const auto* impl = find(name);
    ASSERT_NE(impl, nullptr) << name;
    ASSERT_TRUE(impl->capability.has_value()) << name;
    EXPECT_EQ(impl->capability->shape.min_rows, 32U) << name;
    EXPECT_NE(impl->capability->device.needs & ex::kBf16Mma, 0U) << name;
    EXPECT_NE(impl->capability->device.forbids & ex::kHwFp4, 0U) << name;
  }
}

// On kBf16Mma && !kHwFp4 GPUs (sm_86, sm_89), NVFP4 dense and fused GLU prefill
// with F32 I/O must select dequant_gemm.nvfp4.* and dequant_gemm_glu.nvfp4.*
// at M=32, 64, 256, 512, while M < 32 stays covered by vector/matrix bands.
TEST(DecodeSelectedProducts, Nvfp4PreBlackwellF32PrefillSelectsDequantGemmFrom32Rows) {
  std::vector<ex::Implementation> impls = kg::PlanningImplementations();
  for (auto& impl : de::Implementations()) impls.push_back(std::move(impl));
  auto created = ex::Registry::Create(std::move(impls));
  ASSERT_TRUE(created);
  const ex::Registry registry = std::move(*created);

  for (const std::uint32_t arch : {86U, 89U}) {
    if (!de::CompiledFor(arch, ex::kBf16Mma)) continue;
    const pl::DeviceFacts dev{.device_class = std::format("sm_{}", arch),
                              .arch = arch,
                              .features = ex::FeaturesForArch(arch)};
    for (const auto layout : {fmt::Layout::kSplit, fmt::Layout::kScaleAtoms}) {
      const std::string suffix = layout == fmt::Layout::kSplit ? "split" : "scale_atoms";
      fmt::TensorFormat w{.encoding = fmt::Encoding::kNvfp4,
                          .layout = layout,
                          .shape = {.ne = {4096, 4096, 1, 1}, .rank = 2}};
      w.params.tensor_scale = true;

      auto plan_matmul = [&](std::uint64_t rows) -> std::string {
        ir::Builder b;
        const auto x = b.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({4096, rows})));
        const auto wt = b.Weight(w, ir::WeightRef{});
        b.Output(b.MatMul(wt, x));
        auto g = std::move(b).Finish();
        if (!g) return {};
        pl::Policy policy;
        pl::Canonicalize(policy);
        auto plan = pl::Plan(std::move(*g), registry, dev, policy);
        if (!plan) return {};
        for (const auto& step : plan->steps)
          for (const auto id : step.nodes)
            if (plan->graph.node(id).key == ir::Primitive(ir::Op::kMatMul))
              return std::string(registry.at(step.implementation).name);
        return {};
      };

      auto plan_glu = [&](std::uint64_t rows) -> std::string {
        ir::Builder b;
        const auto x = b.Input(ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({4096, rows})));
        const auto wg = b.Weight(w, ir::WeightRef{.role = 0});
        const auto wu = b.Weight(w, ir::WeightRef{.role = 1});
        b.Output(
            b.Glu(b.MatMul(wg, x), b.MatMul(wu, x), ir::GluParams{.kind = ir::GluKind::kSwiGlu}));
        auto g = std::move(b).Finish();
        if (!g) return {};
        pl::Policy policy;
        pl::Canonicalize(policy);
        auto plan = pl::Plan(std::move(*g), registry, dev, policy);
        if (!plan) return {};
        for (const auto& step : plan->steps)
          for (const auto id : step.nodes)
            if (plan->graph.node(id).key == ir::Fused(ir::FusedKind::kMatMulGlu))
              return std::string(registry.at(step.implementation).name);
        return {};
      };

      // M < 32: covered by vector/matrix bands (not dequant_gemm).
      for (const std::uint64_t rows : {std::uint64_t{1}, std::uint64_t{16}, std::uint64_t{31}}) {
        SCOPED_TRACE(std::format("sm_{} {} rows={}", arch, suffix, rows));
        const std::string mm = plan_matmul(rows);
        EXPECT_FALSE(mm.empty());
        EXPECT_NE(mm, "llmp.decode.dequant_gemm.nvfp4." + suffix);
      }
      // M >= 32 (including 64 and 256): selects dequant_gemm and dequant_gemm_glu.
      for (const std::uint64_t rows :
           {std::uint64_t{32}, std::uint64_t{64}, std::uint64_t{256}, std::uint64_t{512}}) {
        SCOPED_TRACE(std::format("sm_{} {} rows={}", arch, suffix, rows));
        EXPECT_EQ(plan_matmul(rows), "llmp.decode.dequant_gemm.nvfp4." + suffix);
        EXPECT_EQ(plan_glu(rows), "llmp.decode.dequant_gemm_glu.nvfp4." + suffix);
      }
    }
  }
}

// Regression test: on pre-Blackwell GPUs (kBf16Mma && !kHwFp4), the selected
// fused NVFP4 DequantGemm product (4096x4096 at 256 rows) must size scratch
// ONLY for the converted BF16 input buffer (2 MiB for F32 input, 0 for BF16
// input), NOT the 32 MiB decoded-weight slice.
TEST(DecodeSelectedProducts, Nvfp4SelectedDequantGemmScratchMatchesFusedPipe) {
  const std::uint32_t dev_features = ex::FeaturesForArch(de::AffineDeviceArch());
  if ((dev_features & ex::kBf16Mma) == 0U || (dev_features & ex::kHwFp4) != 0U) {
    GTEST_SKIP() << "Fused NVFP4 BF16 pipe scratch sizing applies on kBf16Mma && !kHwFp4 GPUs";
  }

  auto source = de::ProductsSelectedSource();
  ASSERT_TRUE(source);
  const auto impls = (*source)->Implementations();
  constexpr std::uint64_t kTestK = 4096;
  constexpr std::uint64_t kTestN = 4096;
  constexpr std::uint64_t kTestRows = 256;
  constexpr std::uint64_t kExpectedF32Scratch = kTestRows * kTestK * 2U;  // 2 MiB

  for (const auto layout : {fmt::Layout::kSplit, fmt::Layout::kScaleAtoms}) {
    const std::string name = std::string("llmp.decode.dequant_gemm.nvfp4.") +
                             (layout == fmt::Layout::kSplit ? "split" : "scale_atoms");
    const auto it = std::ranges::find(impls, name, &ex::Implementation::name);
    ASSERT_NE(it, impls.end()) << name;

    fmt::TensorFormat wf{.encoding = fmt::Encoding::kNvfp4,
                         .layout = layout,
                         .shape = {.ne = {kTestK, kTestN, 1, 1}, .rank = 2}};
    wf.params.tensor_scale = true;

    for (const bool bf16_in : {false, true}) {
      SCOPED_TRACE(std::format("{} bf16_in={}", name, bf16_in));
      const auto x_enc = bf16_in ? fmt::Encoding::kBF16 : fmt::Encoding::kF32;
      const ggml_type x_gt = bf16_in ? GGML_TYPE_BF16 : GGML_TYPE_F32;

      auto arena = kg::TensorArena::Create(16);
      ASSERT_TRUE(arena);
      auto* c = arena->context();
      auto rw = RawWeight(c, wf, 0x100000);
      std::array inputs{rw,
                        Activation(c, ir::ShapeOf({kTestK, kTestRows}), x_enc, x_gt, 0x4000000)};
      std::array outputs{Activation(c, ir::ShapeOf({kTestN, kTestRows}), fmt::Encoding::kF32,
                                    GGML_TYPE_F32, 0x8000000)};
      ir::Node node;
      node.key = ir::Primitive(ir::Op::kMatMul);
      node.nsrc = 2;
      node.nout = 1;
      node.SetParams(ir::ProductParams{.arithmetic = ir::ProductArithmetic::kBf16F32});

      const auto call = (*source)->Lower(*it, node, inputs, outputs);
      ASSERT_TRUE(call.has_value()) << call.error().detail;
      if (bf16_in) {
        EXPECT_EQ((*call)->scratch_bytes(), 0U);
      } else {
        EXPECT_LE((*call)->scratch_bytes(), kExpectedF32Scratch);
        EXPECT_EQ((*call)->scratch_bytes(), kExpectedF32Scratch);
      }
    }
  }
}

TEST(DecodeSelectedProducts, Fp8W8A8Bf16InputAllocatesQuantScratch) {
  auto source = de::ProductsSelectedSource();
  ASSERT_TRUE(source);
  const auto impls = (*source)->Implementations();
  constexpr std::uint64_t kTestK = 256;
  constexpr std::uint64_t kTestN = 128;
  constexpr std::uint64_t kTestRows = 64;
  constexpr std::uint64_t kExpectedW8A8Scratch = ((((kTestRows * kTestK) + 255U) / 256U) * 256U) +
                                                 (kTestRows * (kTestK >> 7U) * sizeof(float));

  fmt::TensorFormat wf{.encoding = fmt::Encoding::kFp8Scaled,
                       .params = {.fp8_inputs = true, .block_rows = 128, .block_cols = 128},
                       .layout = fmt::Layout::kSplit,
                       .shape = {.ne = {kTestK, kTestN, 1, 1}, .rank = 2}};

  const auto dense_it = std::ranges::find(impls, "llmp.decode.dequant_gemm.fp8_scaled.split.w8a8",
                                          &ex::Implementation::name);
  ASSERT_NE(dense_it, impls.end());
  const auto glu_it = std::ranges::find(impls, "llmp.decode.dequant_gemm_glu.fp8_scaled.split.w8a8",
                                        &ex::Implementation::name);
  ASSERT_NE(glu_it, impls.end());

  for (const bool bf16_in : {false, true}) {
    SCOPED_TRACE(std::format("bf16_in={}", bf16_in));
    const auto x_enc = bf16_in ? fmt::Encoding::kBF16 : fmt::Encoding::kF32;
    const ggml_type x_gt = bf16_in ? GGML_TYPE_BF16 : GGML_TYPE_F32;

    {
      auto arena = kg::TensorArena::Create(16);
      ASSERT_TRUE(arena);
      auto* c = arena->context();
      auto rw = RawWeight(c, wf, 0x100000);
      std::array inputs{rw,
                        Activation(c, ir::ShapeOf({kTestK, kTestRows}), x_enc, x_gt, 0x4000000)};
      std::array outputs{Activation(c, ir::ShapeOf({kTestN, kTestRows}), fmt::Encoding::kF32,
                                    GGML_TYPE_F32, 0x8000000)};
      ir::Node node;
      node.key = ir::Primitive(ir::Op::kMatMul);
      node.nsrc = 2;
      node.nout = 1;

      const auto call = (*source)->Lower(*dense_it, node, inputs, outputs);
      ASSERT_TRUE(call.has_value()) << call.error().detail;
      EXPECT_EQ((*call)->scratch_bytes(), kExpectedW8A8Scratch);
    }
    {
      auto arena = kg::TensorArena::Create(16);
      ASSERT_TRUE(arena);
      auto* c = arena->context();
      auto rg = RawWeight(c, wf, 0x100000);
      auto ru = RawWeight(c, wf, 0x200000);
      std::array inputs{rg, ru,
                        Activation(c, ir::ShapeOf({kTestK, kTestRows}), x_enc, x_gt, 0x4000000)};
      std::array outputs{Activation(c, ir::ShapeOf({kTestN, kTestRows}), fmt::Encoding::kF32,
                                    GGML_TYPE_F32, 0x8000000)};
      ir::Node node;
      node.key = ir::Fused(ir::FusedKind::kMatMulGlu);
      node.nsrc = 3;
      node.nout = 1;
      node.SetParams(ir::GluParams{.kind = ir::GluKind::kSwiGlu});

      const auto call = (*source)->Lower(*glu_it, node, inputs, outputs);
      ASSERT_TRUE(call.has_value()) << call.error().detail;
      EXPECT_EQ((*call)->scratch_bytes(), kExpectedW8A8Scratch);
    }
  }
}

TEST(DecodeSelectedProducts, FracQ4MatrixW4A8RequiresF32IoAndBindsZeroScratchOnFallback) {
  auto source = de::ProductsSelectedSource();
  ASSERT_TRUE(source);
  const auto impls = (*source)->Implementations();
  llmp::providers::fake::FakeDeviceExecution execution;
  const auto stream = execution.CreateStream();
  ASSERT_TRUE(stream);
  auto launch = (*source)->Launch(0, execution, *stream, {});
  ASSERT_TRUE(launch) << launch.error().detail;

  const auto mat_it =
      std::ranges::find(impls, "llmp.decode.matrix.affine.split", &ex::Implementation::name);
  ASSERT_NE(mat_it, impls.end());

  constexpr std::uint64_t kTestK = 512;
  constexpr std::uint64_t kTestN = 128;
  constexpr std::uint64_t kTestRows = 32;
  fmt::TensorFormat wf{.encoding = fmt::Encoding::kAffine,
                       .params = {.bits = 4,
                                  .group = 256,
                                  .scale = fmt::AffineScale::kF16,
                                  .fractional_offset = true,
                                  .i8_inputs = true},
                       .layout = fmt::Layout::kSplit,
                       .shape = ir::ShapeOf({kTestK, kTestN})};

  // 1. F32 input & F32 output with k % 256 == 0: provisions FracQ4W4A8ScratchBytes when device
  //    supports DP4A, and refuses 0-byte workspace in Bind().
  {
    auto arena = kg::TensorArena::Create(16);
    ASSERT_TRUE(arena);
    auto* c = arena->context();
    auto rw = RawWeight(c, wf, 0x100000);
    std::array inputs{rw, Activation(c, ir::ShapeOf({kTestK, kTestRows}), fmt::Encoding::kF32,
                                     GGML_TYPE_F32, 0x4000000)};
    std::array outputs{Activation(c, ir::ShapeOf({kTestN, kTestRows}), fmt::Encoding::kF32,
                                  GGML_TYPE_F32, 0x8000000)};
    ir::Node node;
    node.key = ir::Primitive(ir::Op::kMatMul);
    node.nsrc = 2;
    node.nout = 1;
    auto call = (*source)->Lower(*mat_it, node, inputs, outputs);
    ASSERT_TRUE(call) << call.error().detail;
    const std::uint64_t want = de::FracQ4W4A8ScratchBytes(kTestK, kTestRows);
    EXPECT_EQ((*call)->scratch_bytes(), want);
    if (want > 0U) {
      EXPECT_FALSE((*call)->Bind(*mat_it, **launch, {}).has_value());
      EXPECT_TRUE((*call)->Bind(*mat_it, **launch, {.base = 0xC000000, .bytes = want}).has_value());
    }
  }

  // 2. Non-256-multiple K (k = 384, group = 128) or BF16-scale on Template::kMatrix:
  //    frac_q4_matrix_w4a8() returns false, scratch_bytes() is 0, and Bind() succeeds cleanly
  //    with an empty 0-byte workspace.
  for (const int variant : {0, 1}) {
    const std::uint64_t vk = variant == 0 ? 384ULL : kTestK;
    fmt::TensorFormat vwf = wf;
    if (variant == 0) {
      vwf.params.group = 128;
      vwf.shape = ir::ShapeOf({vk, kTestN});
    } else {
      vwf.params.scale = fmt::AffineScale::kBF16;
    }
    auto arena = kg::TensorArena::Create(16);
    ASSERT_TRUE(arena);
    auto* c = arena->context();
    auto rw = RawWeight(c, vwf, 0x100000);
    std::array inputs{rw, Activation(c, ir::ShapeOf({vk, kTestRows}), fmt::Encoding::kF32,
                                     GGML_TYPE_F32, 0x4000000)};
    std::array outputs{Activation(c, ir::ShapeOf({kTestN, kTestRows}), fmt::Encoding::kF32,
                                  GGML_TYPE_F32, 0x8000000)};
    ir::Node node;
    node.key = ir::Primitive(ir::Op::kMatMul);
    node.nsrc = 2;
    node.nout = 1;
    auto call = (*source)->Lower(*mat_it, node, inputs, outputs);
    ASSERT_TRUE(call) << call.error().detail;
    EXPECT_EQ((*call)->scratch_bytes(), 0U);
    EXPECT_TRUE((*call)->Bind(*mat_it, **launch, {}).has_value());
  }

  // 3. Template::kDequantGemm: F32 I/O takes FracQ4W4A8ScratchBytes, while BF16 input falls back
  //    to DequantGemmScratch instead of 0-byte or mismatched W4A8 scratch.
  const auto dq_it =
      std::ranges::find(impls, "llmp.decode.dequant_gemm.affine.split", &ex::Implementation::name);
  ASSERT_NE(dq_it, impls.end());
  for (const bool bf16_in : {false, true}) {
    auto arena = kg::TensorArena::Create(16);
    ASSERT_TRUE(arena);
    auto* c = arena->context();
    auto rw = RawWeight(c, wf, 0x100000);
    std::array inputs{rw, Activation(c, ir::ShapeOf({kTestK, kTestRows}),
                                     bf16_in ? fmt::Encoding::kBF16 : fmt::Encoding::kF32,
                                     bf16_in ? GGML_TYPE_BF16 : GGML_TYPE_F32, 0x4000000)};
    std::array outputs{Activation(c, ir::ShapeOf({kTestN, kTestRows}), fmt::Encoding::kF32,
                                  GGML_TYPE_F32, 0x8000000)};
    ir::Node node;
    node.key = ir::Primitive(ir::Op::kMatMul);
    node.nsrc = 2;
    node.nout = 1;
    auto call = (*source)->Lower(*dq_it, node, inputs, outputs);
    ASSERT_TRUE(call) << call.error().detail;
    if (!bf16_in) {
      EXPECT_EQ((*call)->scratch_bytes(), de::FracQ4W4A8ScratchBytes(kTestK, kTestRows));
    } else {
      EXPECT_GT((*call)->scratch_bytes(), de::FracQ4W4A8ScratchBytes(kTestK, kTestRows));
    }
  }
}

TEST(DecodeSelectedProductsGpuTest,
     PrefetchSpansCoversNvfp4Fp8AffineSingleMultiGluAndSkipsHugeLmHead) {
  auto source = de::ProductsSelectedSource();
  ASSERT_TRUE(source);
  const auto impls = (*source)->Implementations();
  llmp::providers::fake::FakeDeviceExecution execution;
  const auto stream = execution.CreateStream();
  ASSERT_TRUE(stream);
  auto launch = (*source)->Launch(0, execution, *stream, {});
  ASSERT_TRUE(launch) << launch.error().detail;

  const auto find_impl = [&](std::string_view name) {
    const auto it = std::ranges::find(impls, name, &ex::Implementation::name);
    EXPECT_NE(it, impls.end()) << name;
    return it;
  };

  constexpr std::uint64_t kBudget12M = 12ULL << 20;

  // 1. NVFP4 SingleGeometry: emits kCodes + kBlockScales, skips 4-byte kTensorScale.
  {
    constexpr std::uint64_t kTestK = 512;
    constexpr std::uint64_t kTestN = 512;
    fmt::TensorFormat wf{.encoding = fmt::Encoding::kNvfp4,
                         .params = {.tensor_scale = true},
                         .layout = fmt::Layout::kSplit,
                         .shape = ir::ShapeOf({kTestK, kTestN})};
    auto arena = kg::TensorArena::Create(16);
    ASSERT_TRUE(arena);
    auto* c = arena->context();
    auto rw = RawWeight(c, wf, 0x1000000);
    std::array inputs{
        rw, Activation(c, ir::ShapeOf({kTestK, 2}), fmt::Encoding::kF32, GGML_TYPE_F32, 0x4000000)};
    std::array outputs{
        Activation(c, ir::ShapeOf({kTestN, 2}), fmt::Encoding::kF32, GGML_TYPE_F32, 0x5000000)};
    ir::Node node;
    node.key = ir::Primitive(ir::Op::kMatMul);
    node.nsrc = 2;
    node.nout = 1;
    const auto it = find_impl("llmp.decode.vector.nvfp4.split");
    auto call = (*source)->Lower(*it, node, inputs, outputs);
    ASSERT_TRUE(call) << call.error().detail;
    auto bound = (*call)->Bind(*it, **launch, {.base = 0x6000000, .bytes = 1ULL << 20});
    ASSERT_TRUE(bound) << bound.error().detail;

    std::array<llmp::kernels::SelectedPrefetchSpan, 8> spans{};
    EXPECT_EQ((*bound)->PrefetchSpans(16, kBudget12M, spans), 2U);
    EXPECT_EQ(spans[0].data, kg::TensorOf(rw.parts[0].tensor)->data);
    EXPECT_EQ(spans[0].bytes, ggml_nbytes(kg::TensorOf(rw.parts[0].tensor)));
    EXPECT_EQ(spans[1].data, kg::TensorOf(rw.parts[1].tensor)->data);
    EXPECT_EQ(spans[1].bytes, ggml_nbytes(kg::TensorOf(rw.parts[1].tensor)));
    // Respects max_batch_rows (rows = 2 > 1).
    EXPECT_EQ((*bound)->PrefetchSpans(1, kBudget12M, spans), 0U);
  }

  // 2. FP8 SingleGeometry: emits kCodes + kBlockScales.
  {
    constexpr std::uint64_t kTestK = 512;
    constexpr std::uint64_t kTestN = 512;
    fmt::TensorFormat wf{.encoding = fmt::Encoding::kFp8Scaled,
                         .params = {.block_rows = 128, .block_cols = 128},
                         .layout = fmt::Layout::kSplit,
                         .shape = ir::ShapeOf({kTestK, kTestN})};
    auto arena = kg::TensorArena::Create(16);
    ASSERT_TRUE(arena);
    auto* c = arena->context();
    auto rw = RawWeight(c, wf, 0x1000000);
    std::array inputs{
        rw, Activation(c, ir::ShapeOf({kTestK, 1}), fmt::Encoding::kF32, GGML_TYPE_F32, 0x4000000)};
    std::array outputs{
        Activation(c, ir::ShapeOf({kTestN, 1}), fmt::Encoding::kF32, GGML_TYPE_F32, 0x5000000)};
    ir::Node node;
    node.key = ir::Primitive(ir::Op::kMatMul);
    node.nsrc = 2;
    node.nout = 1;
    const auto it = find_impl("llmp.decode.vector.fp8_scaled.split");
    auto call = (*source)->Lower(*it, node, inputs, outputs);
    ASSERT_TRUE(call) << call.error().detail;
    auto bound = (*call)->Bind(*it, **launch, {.base = 0x6000000, .bytes = 1ULL << 20});
    ASSERT_TRUE(bound) << bound.error().detail;

    std::array<llmp::kernels::SelectedPrefetchSpan, 8> spans{};
    EXPECT_EQ((*bound)->PrefetchSpans(16, kBudget12M, spans), 2U);
    EXPECT_EQ(spans[0].data, kg::TensorOf(rw.parts[0].tensor)->data);
    EXPECT_EQ(spans[0].bytes, ggml_nbytes(kg::TensorOf(rw.parts[0].tensor)));
    EXPECT_EQ(spans[1].data, kg::TensorOf(rw.parts[1].tensor)->data);
    EXPECT_EQ(spans[1].bytes, ggml_nbytes(kg::TensorOf(rw.parts[1].tensor)));
  }

  // 3. Affine SingleGeometry (kCodes + kBlockScales + kBiases) and budget clamping.
  {
    SingleProductFixture fix(2);
    const auto it = find_impl("llmp.decode.vector.affine.split");
    auto call = (*source)->Lower(*it, fix.node, fix.inputs, fix.outputs);
    ASSERT_TRUE(call) << call.error().detail;
    auto bound = (*call)->Bind(*it, **launch, {.base = 0x6000000, .bytes = 1ULL << 20});
    ASSERT_TRUE(bound) << bound.error().detail;

    std::array<llmp::kernels::SelectedPrefetchSpan, 8> spans{};
    EXPECT_EQ((*bound)->PrefetchSpans(16, kBudget12M, spans), 3U);
    EXPECT_EQ(spans[0].data, kg::TensorOf(fix.inputs[0].parts[0].tensor)->data);
    EXPECT_EQ(spans[0].bytes, ggml_nbytes(kg::TensorOf(fix.inputs[0].parts[0].tensor)));
    EXPECT_EQ(spans[1].data, kg::TensorOf(fix.inputs[0].parts[1].tensor)->data);
    EXPECT_EQ(spans[1].bytes, ggml_nbytes(kg::TensorOf(fix.inputs[0].parts[1].tensor)));
    EXPECT_EQ(spans[2].data, kg::TensorOf(fix.inputs[0].parts[2].tensor)->data);
    EXPECT_EQ(spans[2].bytes, ggml_nbytes(kg::TensorOf(fix.inputs[0].parts[2].tensor)));
    // Clamps cumulative spans to max_weight_bytes.
    const std::uint64_t first_bytes = spans[0].bytes;
    EXPECT_EQ((*bound)->PrefetchSpans(16, first_bytes + 16U, spans), 2U);
    EXPECT_EQ(spans[0].bytes, first_bytes);
    EXPECT_EQ(spans[1].bytes, 16U);
  }

  // 4. Affine GluGeometry (gate + up = 6 spans).
  {
    GluProductFixture fix;
    const auto it = find_impl("llmp.decode.vector_glu.affine.split");
    auto call = (*source)->Lower(*it, fix.node, fix.inputs, fix.outputs);
    ASSERT_TRUE(call) << call.error().detail;
    auto bound = (*call)->Bind(*it, **launch, {.base = 0x6000000, .bytes = 1ULL << 20});
    ASSERT_TRUE(bound) << bound.error().detail;

    std::array<llmp::kernels::SelectedPrefetchSpan, 8> spans{};
    EXPECT_EQ((*bound)->PrefetchSpans(16, kBudget12M, spans), 6U);
    EXPECT_EQ(spans[0].data, kg::TensorOf(fix.inputs[0].parts[0].tensor)->data);
    EXPECT_EQ(spans[3].data, kg::TensorOf(fix.inputs[1].parts[0].tensor)->data);
  }

  // 5. Affine MultiGeometry (2 projections = 6 spans).
  {
    constexpr std::uint64_t kTestK = 512;
    constexpr std::uint64_t kTestN0 = 128;
    constexpr std::uint64_t kTestN1 = 64;
    fmt::TensorFormat wf0{.encoding = fmt::Encoding::kAffine,
                          .params = {.bits = 4, .group = 128, .scale = fmt::AffineScale::kF16},
                          .layout = fmt::Layout::kSplit,
                          .shape = ir::ShapeOf({kTestK, kTestN0})};
    fmt::TensorFormat wf1 = wf0;
    wf1.shape = ir::ShapeOf({kTestK, kTestN1});
    auto arena = kg::TensorArena::Create(32);
    ASSERT_TRUE(arena);
    auto* c = arena->context();
    auto w0 = RawWeight(c, wf0, 0x1000000);
    auto w1 = RawWeight(c, wf1, 0x2000000);
    auto x = Activation(c, ir::ShapeOf({kTestK, 1}), fmt::Encoding::kF32, GGML_TYPE_F32, 0x3000000);
    auto y0 =
        Activation(c, ir::ShapeOf({kTestN0, 1}), fmt::Encoding::kF32, GGML_TYPE_F32, 0x4000000);
    auto y1 =
        Activation(c, ir::ShapeOf({kTestN1, 1}), fmt::Encoding::kF32, GGML_TYPE_F32, 0x5000000);
    std::array inputs{w0, w1, x};
    std::array outputs{y0, y1};
    ir::Node node;
    node.key = ir::Fused(ir::FusedKind::kPreparedProducts);
    node.nsrc = 3;
    node.nout = 2;
    const auto it = find_impl("llmp.decode.vector_multi.affine.split.rows");
    auto call = (*source)->Lower(*it, node, inputs, outputs);
    ASSERT_TRUE(call) << call.error().detail;
    auto bound = (*call)->Bind(*it, **launch, {.base = 0x6000000, .bytes = 1ULL << 20});
    ASSERT_TRUE(bound) << bound.error().detail;

    std::array<llmp::kernels::SelectedPrefetchSpan, 8> spans{};
    EXPECT_EQ((*bound)->PrefetchSpans(16, kBudget12M, spans), 6U);
    EXPECT_EQ(spans[0].data, kg::TensorOf(w0.parts[0].tensor)->data);
    EXPECT_EQ(spans[3].data, kg::TensorOf(w1.parts[0].tensor)->data);
  }

  // 6. Huge > 64 MiB lm_head (NVFP4 4096 x 65536 = 128 MiB codes + 16 MiB scales) is skipped.
  {
    constexpr std::uint64_t kTestK = 4096;
    constexpr std::uint64_t kTestN = 65536;
    fmt::TensorFormat wf{.encoding = fmt::Encoding::kNvfp4,
                         .params = {.tensor_scale = true},
                         .layout = fmt::Layout::kSplit,
                         .shape = ir::ShapeOf({kTestK, kTestN})};
    auto arena = kg::TensorArena::Create(16);
    ASSERT_TRUE(arena);
    auto* c = arena->context();
    auto rw = RawWeight(c, wf, 0x10000000ULL);
    std::uint64_t next_addr = 0x10000000ULL;
    for (auto& part : rw.parts) {
      auto* t = kg::TensorOf(part.tensor);
      kg::TensorArena::Bind(t, next_addr);
      const std::uint64_t bytes = static_cast<std::uint64_t>(ggml_nbytes(t));
      next_addr += ((bytes + 0xFFFFULL) & ~0xFFFFULL) + 0x10000ULL;
    }
    std::array inputs{rw, Activation(c, ir::ShapeOf({kTestK, 1}), fmt::Encoding::kF32,
                                     GGML_TYPE_F32, 0x40000000ULL)};
    std::array outputs{
        Activation(c, ir::ShapeOf({kTestN, 1}), fmt::Encoding::kF32, GGML_TYPE_F32, 0x50000000ULL)};
    ir::Node node;
    node.key = ir::Primitive(ir::Op::kMatMul);
    node.nsrc = 2;
    node.nout = 1;
    const auto it = find_impl("llmp.decode.vector.nvfp4.split");
    auto call = (*source)->Lower(*it, node, inputs, outputs);
    ASSERT_TRUE(call) << call.error().detail;
    auto bound = (*call)->Bind(*it, **launch, {.base = 0x60000000ULL, .bytes = 1ULL << 20});
    ASSERT_TRUE(bound) << bound.error().detail;

    std::array<llmp::kernels::SelectedPrefetchSpan, 8> spans{};
    EXPECT_EQ((*bound)->PrefetchSpans(16, kBudget12M, spans), 0U);
  }
}
}  // namespace
