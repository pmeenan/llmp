// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Selected-source descriptor controls and bounded native binding checks.
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <format>
#include <memory>
#include <thread>
#include <tuple>
#include <vector>

#include "checked.h"
#include "components/step.h"
#include "engine/component_source.h"
#include "execution/registry.h"
#include "expected_error.h"
#include "families/qwen.h"
#include "ir/graph.h"
#include "kernels/common/composite_source.h"
#include "kernels/compose/kernel_set.h"
#include "kernels/decode/selected_source.h"
#include "kernels/exl3/grouped_moe.h"
#include "kernels/exl3/heavy_moe.h"
#include "kernels/exl3/implementations.h"
#include "kernels/exl3/mxfp8_recon.h"
#include "kernels/exl3/packed_tuning.h"
#include "kernels/exl3/reconstruction_tuning.h"
#include "kernels/exl3/selected_source.h"
#include "kernels/exl3/validate.h"
#include "kernels/ggml/capabilities.h"
#include "kernels/ggml/implementations.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/lower.h"
#include "kernels/ggml/sinkhorn_corridor.h"
#include "kernels/ggml/step_program.h"
#include "kernels/ggml/tensors.h"
#include "legacy_stream.h"
#include "planner/plan.h"
#include "planner/policy.h"
#include "providers/cuda/cuda_device_execution.h"
#include "providers/device_runtime.h"
#include "spec/mapping.h"
#include "spec/mappings/dense.h"

using llmp::test_support::Checked;

namespace {
namespace ex = llmp::kernels::exl3;
namespace kg = llmp::kernels::ggml;
namespace ir = llmp::ir;
namespace fmt = llmp::format;
using fmt::Encoding;

namespace sp = llmp::spec;
namespace fam = llmp::test_support::families;

using llmp::test_support::AwaitLegacySetup;

sp::Source Source(bool exl3) {
  const auto& p = exl3 ? fam::Qwen25Instruct05BExl3() : fam::Qwen25Instruct05B();
  sp::Source source{.architecture = "qwen2", .container = exl3 ? "exl3" : "gguf"};
  const auto add = [&](std::string name, Encoding encoding, fmt::Shape shape) {
    source.tensors.push_back({.name = std::move(name), .format = ir::Dense(encoding, shape)});
  };
  const auto linear = [&](std::string name, std::uint64_t k, std::uint64_t n, bool head = false) {
    if (!exl3) {
      add(name + ".weight", Encoding::kF16, ir::ShapeOf({k, n}));
      return;
    }
    fmt::TensorFormat format{.encoding = Encoding::kExl3Trellis,
                             .params = {.k_bits = static_cast<std::uint8_t>(head ? 8 : 4),
                                        .codebook = fmt::Codebook::kMcg},
                             .layout = fmt::Layout::kExl3Tiles,
                             .shape = ir::ShapeOf({k, n})};
    for (const auto& [suffix, role] :
         {std::pair{"trellis", fmt::PartRole::kCodes}, std::pair{"suh", fmt::PartRole::kInputSigns},
          std::pair{"svh", fmt::PartRole::kOutputSigns},
          std::pair{"mcg", fmt::PartRole::kCodebookMarker}}) {
      source.tensors.push_back({.name = name + "." + suffix, .format = format, .part = role});
    }
  };
  const auto norm = exl3 ? Encoding::kBF16 : Encoding::kF32;
  add(exl3 ? "model.embed_tokens.weight" : "token_embd.weight",
      exl3 ? Encoding::kBF16 : Encoding::kF16, ir::ShapeOf({p.width, p.vocab}));
  add(exl3 ? "model.norm.weight" : "output_norm.weight", norm, ir::ShapeOf({p.width}));
  if (exl3) linear("lm_head", p.width, p.vocab, true);
  for (std::uint32_t layer = 0; layer < p.layers; ++layer) {
    const auto b = exl3 ? std::format("model.layers.{}.", layer) : std::format("blk.{}.", layer);
    add(b + (exl3 ? "input_layernorm.weight" : "attn_norm.weight"), norm, ir::ShapeOf({p.width}));
    add(b + (exl3 ? "post_attention_layernorm.weight" : "ffn_norm.weight"), norm,
        ir::ShapeOf({p.width}));
    const std::array<const char*, 3> names =
        exl3 ? std::array{"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"}
             : std::array{"attn_q", "attn_k", "attn_v"};
    for (std::size_t i = 0; i < names.size(); ++i) {
      const auto n = i == 0 ? p.width : p.kv_width();
      linear(b + names[i], p.width, n);
      add(b + names[i] + ".bias", exl3 ? Encoding::kF16 : Encoding::kF32, ir::ShapeOf({n}));
    }
    linear(b + (exl3 ? "self_attn.o_proj" : "attn_output"), p.width, p.width);
    linear(b + (exl3 ? "mlp.gate_proj" : "ffn_gate"), p.width, p.ffn);
    linear(b + (exl3 ? "mlp.up_proj" : "ffn_up"), p.width, p.ffn);
    linear(b + (exl3 ? "mlp.down_proj" : "ffn_down"), p.ffn, p.width);
  }
  return source;
}

struct Product {
  std::array<kg::SelectedOperand, 2> inputs;
  kg::SelectedOperand output;
  ir::Node node;
};
Product Make(ggml_context* context, int rows, int k, int n, Encoding output, int bits = 4,
             fmt::Codebook codebook = fmt::Codebook::kMcg, bool half_bit = false) {
  Product result;
  auto& weight = result.inputs[0];
  weight.desc.format = {.encoding = Encoding::kExl3Trellis,
                        .params = {.k_bits = static_cast<std::uint8_t>(bits),
                                   .codebook = codebook,
                                   .half_bit = half_bit},
                        .layout = fmt::Layout::kExl3Tiles,
                        .shape = ir::ShapeOf({static_cast<unsigned>(k), static_cast<unsigned>(n)})};
  const auto extents = fmt::PartsOf(weight.desc.format);
  for (const auto& extent : extents->parts()) {
    auto* tensor =
        ggml_new_tensor_1d(context, GGML_TYPE_I8, static_cast<std::int64_t>(extent.readable));
    weight.parts.push_back({extent.role, kg::Ref(tensor)});
  }
  weight.tensor = weight.parts[0].tensor;
  const auto dense = [&](int width, Encoding encoding) {
    kg::SelectedOperand operand;
    operand.desc.format = ir::Dense(
        encoding, ir::ShapeOf({static_cast<unsigned>(width), static_cast<unsigned>(rows)}));
    operand.desc.nb = ir::NaturalStrides(operand.desc.format);
    operand.tensor = kg::Ref(ggml_new_tensor_2d(
        context, encoding == Encoding::kF16 ? GGML_TYPE_F16 : GGML_TYPE_F32, width, rows));
    return operand;
  };
  result.inputs[1] = dense(k, Encoding::kF16);
  result.output = dense(n, output);
  result.node.key = ir::Primitive(ir::Op::kMatMul);
  result.node.nsrc = 2;
  result.node.nout = 1;
  result.node.SetParams(ir::ProductParams{});
  return result;
}

// The production (device) source declares the 32/48/64-row tiles (ExLlamaV3
// v1.6.6 shapes 5 to 7) as .row_tiles companions of the packed GEMM and
// multi-GEMM from 17 rows to the device's largest crossover (767 on the
// GB10, DevThresh), preferred there but not row-invariant: D-092
// verify plans keep the plain declarations, whose plan ignores the row count.
TEST(Exl3SelectedTest, RowTileCompanionsAreNotRowInvariantAndCoverOnlyPastSixteenRows) {
  if (!ex::CompiledForDevice(121))
    GTEST_SKIP()
        << "plans for sm_121; this build has no sm_121 code (narrow LLMP_CUDA_ARCHITECTURES)";
  ex::PackedCapacity packed{.arch = 121, .sms = 48};
  for (auto* table : {&packed.gemm, &packed.multi})
    for (auto& output : *table)
      for (auto& rate : output) rate.fill(48);
  ex::GemvCapacity gemv{.arch = 121, .sms = 48};
  for (auto& rate : gemv.blocks)
    for (auto& output : rate)
      for (auto& rows : output) rows.fill(48);
  const auto source = ex::SelectedSource(ex::FrozenCache::k40G, gemv, packed, true);
  ASSERT_TRUE(source) << source.error();
  const auto declarations = (*source)->Implementations();
  const auto find = [&](std::string_view name) {
    return std::ranges::find(declarations, name, &llmp::execution::Implementation::name);
  };
  for (const std::string plain : {"exl3.device.linear.gemm", "exl3.device.multi_linear.mgemm"}) {
    const auto base = find(plain);
    const auto tiles = find(plain + ".row_tiles");
    ASSERT_NE(base, declarations.end()) << plain;
    ASSERT_NE(tiles, declarations.end()) << plain;
    EXPECT_TRUE(base->capability->row_invariant) << plain;
    EXPECT_FALSE(tiles->capability->row_invariant) << plain;
    EXPECT_EQ(tiles->capability->shape.min_rows, 17U) << plain;
    // The packed GEMM's to the GB10's largest crossover less one, the
    // multi-GEMM's to D2's measured 144.
    EXPECT_EQ(tiles->capability->shape.max_rows, plain == "exl3.device.linear.gemm" ? 767U : 144U)
        << plain;
    EXPECT_GT(tiles->capability->priority, base->capability->priority) << plain;
    EXPECT_EQ(tiles->capability->device.min_arch, base->capability->device.min_arch) << plain;
    EXPECT_EQ(tiles->capability->device.max_arch, base->capability->device.max_arch) << plain;
  }
  // What the planner selects (Candidates() ranks as the planner does): the
  // companion first at 17 rows to a 896 x 896 weight's crossover (64 rows on
  // the GB10, DevThresh), never at 16, past 767 or for a row-invariant
  // (D-092) query.
  auto registry = llmp::execution::Registry::Create(declarations);
  ASSERT_TRUE(registry.has_value());
  std::array<llmp::execution::OperandFormat, 3> operands{
      llmp::execution::OperandFormat{.operand = 0,
                                     .encoding = Encoding::kExl3Trellis,
                                     .layout = fmt::Layout::kExl3Tiles,
                                     .params = {.k_bits = 4, .codebook = fmt::Codebook::kMcg},
                                     .ne = {896, 896, 1, 1}},
      llmp::execution::OperandFormat{
          .operand = 1, .encoding = Encoding::kF16, .layout = fmt::Layout::kDense},
      llmp::execution::OperandFormat{.operand = llmp::execution::kOutputOperand,
                                     .encoding = Encoding::kF16,
                                     .layout = fmt::Layout::kDense}};
  for (const std::uint64_t rows :
       {16ULL, 17ULL, 40ULL, 63ULL, 64ULL, 128ULL, 144ULL, 145ULL, 767ULL, 768ULL}) {
    for (const bool invariant : {false, true}) {
      llmp::execution::CapabilityQuery q;
      q.op = ir::Primitive(ir::Op::kMatMul);
      operands[1].ne = operands[2].ne = {896, rows, 1, 1};
      q.operands = operands;
      q.rows = rows;
      q.k = 896;
      q.n = 896;
      q.arch = 121;
      q.features = llmp::execution::FeaturesForArch(121);
      q.row_invariant = invariant;
      const auto candidates = llmp::execution::Candidates(*registry, q);
      // A row-invariant packed product takes at most 128 rows (AcceptsLinear).
      if (invariant && rows > 128) {
        EXPECT_TRUE(candidates.empty()) << rows;
        continue;
      }
      ASSERT_FALSE(candidates.empty()) << rows << " " << invariant;
      const std::string first = registry->at(candidates.front()).name;
      const bool tiles = !invariant && rows >= 17 && rows < 64;
      // From 64 rows a plain query takes the reconstruction (D2f-1, the
      // GB10's measured crossover for the size), fused from 129 (DevThresh).
      const bool reconstruct = !invariant && rows >= 64;
      EXPECT_EQ(first, tiles         ? "exl3.device.linear.gemm.row_tiles"
                       : reconstruct ? (rows >= 129 ? "exl3.device.linear.reconstruct_fused"
                                                    : "exl3.device.linear.reconstruct")
                                     : "exl3.device.linear.gemm")
          << rows << " " << invariant;
      for (const auto i : candidates)
        if (invariant || rows < 17 || rows > 767)
          EXPECT_EQ(registry->at(i).name.find(".row_tiles"), std::string::npos)
              << rows << " " << invariant;
    }
  }
  EXPECT_NE(find("exl3.device.linear.gemm.row_tiles.f32_input"), declarations.end());
  // The routed declarations share the multi-GEMM's canonical but launch no
  // row tiles: they get no companion (it would only drop row invariance).
  ASSERT_NE(find("exl3.device.moe.matmul_id"), declarations.end());
  ASSERT_NE(find("exl3.device.moe.matmul_id.f32_input"), declarations.end());
  for (const auto& impl : declarations)
    if (impl.name.starts_with("exl3.device.moe."))
      EXPECT_EQ(impl.name.find(".row_tiles"), std::string::npos) << impl.name;
  // A frozen (pinned) profile has none.
  const auto pinned = ex::SelectedSource(ex::FrozenCache::k40G);
  ASSERT_TRUE(pinned);
  for (const auto& impl : (*pinned)->Implementations())
    EXPECT_EQ(impl.name.find(".row_tiles"), std::string::npos) << impl.name;
  // Lowering works at a row count the tiles take.
  auto arena = Checked(kg::TensorArena::Create(128));
  auto product = Make(arena.context(), 40, 384, 640, Encoding::kF32, 4);
  EXPECT_TRUE((*source)->Lower(*find("exl3.device.linear.gemm.row_tiles"), product.node,
                               product.inputs, product.output));
}

// On sm_86 and the GB10 the generic source takes the device's measured
// crossover by weight size (validate.h DeviceCrossover, DevThresh): the
// fused reconstruction from 64, 192 or 768 rows, the row-tile GEMM before
// it; the GB10's 896 x 896 class reconstructs unfused from 64 to 128 rows
// (measured faster there; fused faster from 192, 145 to 191 untimed).
// Sizes outside the measured span keep upstream's (main's) 145 and 1,024.
TEST(Exl3SelectedTest, TheGenericSourceTakesTheDevicesMeasuredCrossover) {
  EXPECT_EQ(ex::DevicePath(121, 767, 4096, 4096), ex::LinearPath::kPacked);
  EXPECT_EQ(ex::DevicePath(121, 768, 4096, 4096), ex::LinearPath::kReconstructFused);
  // Pre-F16-MMA device (sm_75) keeps upstream's fallback crossover.
  EXPECT_EQ(ex::DevicePath(75, 144, 896, 896), ex::LinearPath::kPacked);
  EXPECT_EQ(ex::DevicePath(75, 145, 896, 896), ex::LinearPath::kReconstruct);
  EXPECT_EQ(ex::DevicePath(75, 1024, 896, 896), ex::LinearPath::kReconstructFused);
  // Untested F16-MMA devices (sm_89 RTX 4090, sm_90 H100, sm_100 B200, sm_120 RTX 5090)
  // automatically inherit capability-gated DevThresh crossovers.
  for (const std::uint32_t arch : {89U, 90U}) {
    EXPECT_EQ(ex::DevicePath(arch, 63, 896, 896), ex::LinearPath::kPacked);
    EXPECT_EQ(ex::DevicePath(arch, 64, 896, 896), ex::LinearPath::kReconstructFused);
    EXPECT_EQ(ex::DevicePath(arch, 191, 896, 4864), ex::LinearPath::kPacked);
    EXPECT_EQ(ex::DevicePath(arch, 192, 4864, 896), ex::LinearPath::kReconstructFused);
    EXPECT_EQ(ex::DevicePath(arch, 767, 4096, 4096), ex::LinearPath::kPacked);
    EXPECT_EQ(ex::DevicePath(arch, 768, 4096, 4096), ex::LinearPath::kReconstructFused);
  }
  for (const std::uint32_t arch : {100U, 120U}) {
    EXPECT_EQ(ex::DevicePath(arch, 63, 896, 896), ex::LinearPath::kPacked);
    EXPECT_EQ(ex::DevicePath(arch, 64, 896, 896), ex::LinearPath::kReconstruct);
    EXPECT_EQ(ex::DevicePath(arch, 129, 896, 896), ex::LinearPath::kReconstructFused);
    EXPECT_EQ(ex::DevicePath(arch, 767, 4096, 4096), ex::LinearPath::kPacked);
    EXPECT_EQ(ex::DevicePath(arch, 768, 4096, 4096), ex::LinearPath::kReconstructFused);
  }
  EXPECT_EQ(ex::DevicePath(86, 63, 896, 896), ex::LinearPath::kPacked);
  EXPECT_EQ(ex::DevicePath(86, 64, 896, 896), ex::LinearPath::kReconstructFused);
  EXPECT_EQ(ex::DevicePath(86, 191, 896, 4864), ex::LinearPath::kPacked);
  EXPECT_EQ(ex::DevicePath(86, 192, 4864, 896), ex::LinearPath::kReconstructFused);
  EXPECT_EQ(ex::DevicePath(86, 767, 4096, 4096), ex::LinearPath::kPacked);
  EXPECT_EQ(ex::DevicePath(86, 768, 4096, 4096), ex::LinearPath::kReconstructFused);
  // An unmeasured size takes the next larger measured size's crossover.
  EXPECT_EQ(ex::DevicePath(121, 191, 1536, 1536), ex::LinearPath::kPacked);
  EXPECT_EQ(ex::DevicePath(121, 192, 1536, 1536), ex::LinearPath::kReconstructFused);
  EXPECT_EQ(ex::DevicePath(121, 767, 2304, 2304), ex::LinearPath::kPacked);
  EXPECT_EQ(ex::DevicePath(121, 63, 896, 896), ex::LinearPath::kPacked);
  EXPECT_EQ(ex::DevicePath(121, 64, 896, 896), ex::LinearPath::kReconstruct);
  EXPECT_EQ(ex::DevicePath(121, 128, 896, 896), ex::LinearPath::kReconstruct);
  EXPECT_EQ(ex::DevicePath(121, 129, 896, 896), ex::LinearPath::kReconstructFused);
  EXPECT_EQ(ex::DevicePath(121, 144, 896, 896), ex::LinearPath::kReconstructFused);
  EXPECT_EQ(ex::DevicePath(121, 192, 896, 896), ex::LinearPath::kReconstructFused);
  // Unmeasured sizes outside the span (Qwen2.5 0.5B's 896 x 128 k/v
  // projections, its 896 x 151,936 head) keep upstream's crossover.
  for (const std::uint32_t arch : {86U, 121U}) {
    for (const auto& [k, n] : {std::pair{896ULL, 128ULL}, std::pair{896ULL, 151936ULL}}) {
      EXPECT_EQ(ex::DevicePath(arch, 64, k, n), ex::LinearPath::kPacked);
      EXPECT_EQ(ex::DevicePath(arch, 144, k, n), ex::LinearPath::kPacked);
      EXPECT_EQ(ex::DevicePath(arch, 145, k, n), ex::LinearPath::kReconstruct);
      EXPECT_EQ(ex::DevicePath(arch, 1023, k, n), ex::LinearPath::kReconstruct);
      EXPECT_EQ(ex::DevicePath(arch, 1024, k, n), ex::LinearPath::kReconstructFused);
    }
  }
  for (const auto& [arch, sms] : {std::pair{86U, 80}, std::pair{121U, 48}}) {
    SCOPED_TRACE(arch);
    if (!ex::CompiledForDevice(arch)) continue;  // the build has no SASS for it
    ex::PackedCapacity packed{.arch = arch, .sms = sms};
    for (auto* table : {&packed.gemm, &packed.multi})
      for (auto& output : *table)
        for (auto& rate : output) rate.fill(sms);
    ex::GemvCapacity gemv{.arch = arch, .sms = sms};
    for (auto& rate : gemv.blocks)
      for (auto& output : rate)
        for (auto& rows : output) rows.fill(sms);
    // Without the packed GEMM, rows between the GEMV's and a weight's
    // crossover would have no candidate: such a source is refused.
    EXPECT_FALSE(ex::SelectedSource(ex::FrozenCache::k40G, gemv, std::nullopt, true));
    const auto source = ex::SelectedSource(ex::FrozenCache::k40G, gemv, packed, true);
    ASSERT_TRUE(source) << source.error();
    const auto declarations = (*source)->Implementations();
    const auto find = [&](std::string_view name) {
      return std::ranges::find(declarations, name, &llmp::execution::Implementation::name);
    };
    // Both keep upstream's unfused range for unmeasured sizes; the GB10's
    // 896 x 896 class adds 64 to 128 rows.
    EXPECT_NE(find("exl3.device.linear.reconstruct"), declarations.end());
    // Its tuning facts name only declared implementations (an empty name is
    // an invalid tuning key, which refuses every model's plan).
    for (const auto& fact : (*source)->Tuning(arch)) {
      EXPECT_FALSE(fact.implementation.empty());
      EXPECT_NE(find(fact.implementation), declarations.end()) << fact.implementation;
    }
    const auto fused = find("exl3.device.linear.reconstruct_fused");
    ASSERT_NE(fused, declarations.end());
    EXPECT_EQ(fused->capability->shape.min_rows, arch == 86U ? 64U : 129U);
    EXPECT_EQ(fused->capability->device.min_arch, arch);
    const auto tiles = find("exl3.device.linear.gemm.row_tiles");
    ASSERT_NE(tiles, declarations.end());
    EXPECT_EQ(tiles->capability->shape.max_rows, 767U);
    auto registry = llmp::execution::Registry::Create(declarations);
    ASSERT_TRUE(registry.has_value());
    std::array<llmp::execution::OperandFormat, 3> operands{
        llmp::execution::OperandFormat{.operand = 0,
                                       .encoding = Encoding::kExl3Trellis,
                                       .layout = fmt::Layout::kExl3Tiles,
                                       .params = {.k_bits = 4, .codebook = fmt::Codebook::kMcg}},
        llmp::execution::OperandFormat{
            .operand = 1, .encoding = Encoding::kF16, .layout = fmt::Layout::kDense},
        llmp::execution::OperandFormat{.operand = llmp::execution::kOutputOperand,
                                       .encoding = Encoding::kF16,
                                       .layout = fmt::Layout::kDense}};
    struct Case {
      std::uint64_t k, n, from;
    };
    // The GB10's 896 x 896 class reconstructs unfused to 128 rows; an
    // unmeasured size (896 x 128) to upstream's 1,023 on both.
    const auto reconstruction = [&](const Case& c, std::uint64_t rows) -> std::string {
      const bool unfused = c.k * c.n < 896 * 896
                               ? rows < 1024
                               : arch == 121U && c.k * c.n == 896 * 896 && rows < 129;
      return unfused ? "exl3.device.linear.reconstruct" : "exl3.device.linear.reconstruct_fused";
    };
    for (const Case c :
         {Case{896, 896, 64}, Case{896, 4864, 192}, Case{4096, 4096, 768}, Case{896, 128, 145}}) {
      operands[0].ne = {c.k, c.n, 1, 1};
      // Every row count has a candidate, and past the 16-row GEMM passes the
      // row tiles hold until the weight's own crossover.
      for (std::uint64_t rows = 1; rows <= 2048; ++rows) {
        llmp::execution::CapabilityQuery q;
        q.op = ir::Primitive(ir::Op::kMatMul);
        operands[1].ne = {c.k, rows, 1, 1};
        operands[2].ne = {c.n, rows, 1, 1};
        q.operands = operands;
        q.rows = rows;
        q.k = c.k;
        q.n = c.n;
        q.arch = arch;
        q.features = llmp::execution::FeaturesForArch(arch);
        const auto candidates = llmp::execution::Candidates(*registry, q);
        ASSERT_FALSE(candidates.empty()) << c.k << "x" << c.n << " " << rows;
        if (rows >= c.from)
          EXPECT_EQ(registry->at(candidates.front()).name, reconstruction(c, rows))
              << c.k << "x" << c.n << " " << rows;
        else
          EXPECT_FALSE(
              registry->at(candidates.front()).name.starts_with("exl3.device.linear.reconstruct"))
              << c.k << "x" << c.n << " " << rows;
      }
      for (const std::uint64_t rows : {40ULL, 63ULL, 64ULL, 128ULL, 129ULL, 144ULL, 145ULL, 191ULL,
                                       192ULL, 767ULL, 768ULL, 1023ULL, 1024ULL}) {
        llmp::execution::CapabilityQuery q;
        q.op = ir::Primitive(ir::Op::kMatMul);
        operands[1].ne = {c.k, rows, 1, 1};
        operands[2].ne = {c.n, rows, 1, 1};
        q.operands = operands;
        q.rows = rows;
        q.k = c.k;
        q.n = c.n;
        q.arch = arch;
        q.features = llmp::execution::FeaturesForArch(arch);
        const auto candidates = llmp::execution::Candidates(*registry, q);
        ASSERT_FALSE(candidates.empty()) << rows;
        EXPECT_EQ(registry->at(candidates.front()).name,
                  rows < c.from ? "exl3.device.linear.gemm.row_tiles" : reconstruction(c, rows))
            << c.k << "x" << c.n << " " << rows;
      }
    }
  }
}

// A pinned source's tuned unfused reconstruction outranks the generic paths
// only where the device's crossover keeps the unfused path (DevThresh): at
// 1,023 rows the generic fused path ran 35.9 us against its 50.7 at
// 896 x 896, so it ranks below them there; at the unmeasured 896 x 128 it
// keeps its rank. Its fused reconstruction keeps 5.
TEST(Exl3SelectedTest, PinnedUnfusedReconstructionRanksOnlyWhereTheCrossoverKeepsIt) {
  const auto pinned = ex::SelectedSource(ex::FrozenCache::k40G);
  ASSERT_TRUE(pinned);
  const auto declarations = (*pinned)->Implementations();
  const auto unfused = std::ranges::find(declarations, "exl3.pinned.40g.linear.reconstruct",
                                         &llmp::execution::Implementation::name);
  const auto fused = std::ranges::find(declarations, "exl3.pinned.40g.linear.reconstruct_fused",
                                       &llmp::execution::Implementation::name);
  ASSERT_NE(unfused, declarations.end());
  ASSERT_NE(fused, declarations.end());
  EXPECT_EQ(fused->capability->priority, 5);
  EXPECT_EQ(fused->capability->priority_for, nullptr);
  ASSERT_NE(unfused->capability->priority_for, nullptr);
  const auto rank = [&](std::uint64_t rows, std::uint64_t k, std::uint64_t n) {
    llmp::execution::CapabilityQuery q;
    q.op = ir::Primitive(ir::Op::kMatMul);
    q.rows = rows;
    q.k = k;
    q.n = n;
    q.arch = 121;
    return unfused->capability->priority_for(q);
  };
  EXPECT_EQ(rank(1023, 896, 896), 0);
  EXPECT_EQ(rank(145, 896, 896), 0);
  EXPECT_EQ(rank(1023, 896, 4864), 0);
  EXPECT_EQ(rank(1023, 4864, 896), 0);
  EXPECT_EQ(rank(145, 896, 128), 5);
  EXPECT_EQ(rank(1023, 896, 128), 5);
  EXPECT_EQ(rank(128, 896, 896), 5);
}

TEST(Exl3SelectedTest, LowBitsUseTheirOwnCapacityAndExactPhysicalParts) {
  ex::PackedCapacity packed{.arch = 121, .sms = 48};
  for (auto* table : {&packed.gemm, &packed.multi})
    for (auto& output : *table)
      for (auto& rate : output) rate.fill(48);
  ex::GemvCapacity gemv{.arch = 121, .sms = 48};
  for (std::size_t rate = 0; rate < ex::kGemvVariants.size(); ++rate)
    for (auto& output : gemv.blocks[rate])
      for (auto& rows : output) rows.fill(static_cast<int>(rate + 1) * 48);
  const auto source = ex::SelectedSource(ex::FrozenCache::k40G, gemv, packed, true);
  ASSERT_TRUE(source);
  const auto declarations = (*source)->Implementations();
  auto arena = Checked(kg::TensorArena::Create(128));
  for (const int bits : {2, 3}) {
    for (const auto output : {Encoding::kF16, Encoding::kF32}) {
      auto product = Make(arena.context(), 2, 384, 640, output, bits);
      for (const auto name : {"exl3.device.linear.gemm", "exl3.device.linear.gemv"}) {
        const auto impl =
            std::ranges::find(declarations, name, &llmp::execution::Implementation::name);
        ASSERT_NE(impl, declarations.end());
        EXPECT_TRUE((*source)->Lower(*impl, product.node, product.inputs, product.output));
        auto short_parts = product.inputs;
        short_parts[0].parts.pop_back();
        EXPECT_FALSE((*source)->Lower(*impl, product.node, short_parts, product.output));
      }
      EXPECT_FALSE(ex::FrozenGemmPlan(llmp::format::Codebook::kMcg, ex::FrozenCache::k40G, 121, 48,
                                      2, 896, 896, bits, ex::Output::kF32));
    }
  }
  // K3's upstream shape policy declines a large input and wide output;
  // the same physical product remains executable with a packed GEMM.
  auto large = Make(arena.context(), 1, 4096, 12288, Encoding::kF32, 3);
  for (const auto& impl : declarations) {
    if (impl.name == "exl3.device.linear.gemm")
      EXPECT_TRUE((*source)->Lower(impl, large.node, large.inputs, large.output));
    if (impl.name == "exl3.device.linear.gemv")
      EXPECT_FALSE((*source)->Lower(impl, large.node, large.inputs, large.output));
  }
  auto missing = packed;
  const auto k2_index = static_cast<std::size_t>(
      std::ranges::find(ex::kCompiledVariants, ex::Variant{2, llmp::format::Codebook::kMcg}) -
      ex::kCompiledVariants.begin());
  missing.gemm[0][k2_index].fill(0);  // K2 alone.
  EXPECT_FALSE(
      ex::DefaultGemmPlan(llmp::format::Codebook::kMcg, missing, 1, 384, 640, 2, ex::Output::kF16));
  EXPECT_TRUE(
      ex::DefaultGemmPlan(llmp::format::Codebook::kMcg, missing, 1, 384, 640, 3, ex::Output::kF16));
  EXPECT_TRUE(
      ex::DefaultGemmPlan(llmp::format::Codebook::kMcg, missing, 1, 384, 640, 4, ex::Output::kF16));
}

// The generic source offers its GEMV exactly where upstream's heuristic plans it with the
// device's co-resident counts (96 narrow blocks on the GB10: n / 32 within them is GEMV
// config 0 at any k), and the GEMM otherwise: Muse Glimmer's down projection (k 19,968, n 6,656)
// has no GEMV plan and its k and v projections (k 6,656, n 256) have one.
TEST(Exl3SelectedTest, GenericGemvIsOfferedWhereTheDeviceCountsGiveItAPlan) {
  if (!ex::CompiledForDevice(121))
    GTEST_SKIP()
        << "plans for sm_121; this build has no sm_121 code (narrow LLMP_CUDA_ARCHITECTURES)";
  ex::PackedCapacity packed{.arch = 121, .sms = 48};
  for (auto* table : {&packed.gemm, &packed.multi})
    for (auto& output : *table)
      for (auto& rate : output) rate.fill(48);
  ex::GemvCapacity gemv{.arch = 121, .sms = 48};
  for (auto& rate : gemv.blocks)
    for (auto& output : rate)
      for (auto& rows : output) rows = {96, 48};  // synthetic GB10-like counts, no device claim
  const auto source = ex::SelectedSource(ex::FrozenCache::k45O, gemv, packed, true);
  ASSERT_TRUE(source);
  auto registry = llmp::execution::Registry::Create((*source)->Implementations());
  ASSERT_TRUE(registry.has_value());
  const std::array<llmp::execution::OperandFormat, 3> operands = {
      llmp::execution::OperandFormat{.operand = 0,
                                     .encoding = Encoding::kExl3Trellis,
                                     .layout = fmt::Layout::kExl3Tiles,
                                     .params = {.k_bits = 4, .codebook = fmt::Codebook::kMcg}},
      llmp::execution::OperandFormat{
          .operand = 1, .encoding = Encoding::kF16, .layout = fmt::Layout::kDense},
      llmp::execution::OperandFormat{.operand = llmp::execution::kOutputOperand,
                                     .encoding = Encoding::kF16,
                                     .layout = fmt::Layout::kDense}};
  struct Case {
    std::uint64_t rows, k, n;
    bool gemv;
  };
  for (const Case c :
       {Case{1, 6656, 256, true}, Case{1, 5120, 1024, true}, Case{8, 6656, 3072, true},
        Case{1, 896, 896, true}, Case{1, 896, 151936, true}, Case{1, 6656, 4096, false},
        Case{1, 19968, 6656, false}, Case{1, 6656, 19968, false}, Case{9, 6656, 256, false}}) {
    SCOPED_TRACE(std::format("{} rows, k {}, n {}", c.rows, c.k, c.n));
    llmp::execution::CapabilityQuery q;
    q.op = ir::Primitive(ir::Op::kMatMul);
    q.operands = operands;
    q.rows = c.rows;
    q.k = c.k;
    q.n = c.n;
    q.arch = 121;
    bool offered = false;
    for (const auto i : llmp::execution::Candidates(*registry, q))
      offered = offered || registry->at(i).name == "exl3.device.linear.gemv";
    EXPECT_EQ(offered, c.gemv);
  }
}

TEST(Exl3SelectedTest, ThreeInstHasThreePartsExactCapacityAndRealGemmFallback) {
  ex::PackedCapacity packed{.arch = 121, .sms = 48};
  for (auto* table : {&packed.gemm, &packed.multi})
    for (auto& output : *table)
      for (auto& variant : output) variant.fill(48);
  ex::GemvCapacity gemv{.arch = 121, .sms = 48};
  for (auto& variant : gemv.blocks)
    for (auto& output : variant)
      for (auto& rows : output) rows.fill(48);
  auto source = Checked(ex::SelectedSource(ex::FrozenCache::k40G, gemv, packed, true));
  const auto declarations = source->Implementations();
  const auto impl = [&](std::string_view name) -> const llmp::execution::Implementation& {
    return *std::ranges::find(declarations, name, &llmp::execution::Implementation::name);
  };
  auto arena = Checked(kg::TensorArena::Create(128));
  for (int bits = 1; bits <= 8; ++bits) {
    auto product = Make(arena.context(), 2, 384, 512, Encoding::kF32, bits, fmt::Codebook::k3Inst);
    ASSERT_EQ(product.inputs[0].parts.size(), 3U);
    EXPECT_TRUE(source->Lower(impl("exl3.device.linear.gemm"), product.node, product.inputs,
                              product.output));
    EXPECT_EQ(
        source->Lower(impl("exl3.device.linear.gemv"), product.node, product.inputs, product.output)
            .has_value(),
        bits == 4);
    auto broken = product.inputs;
    broken[0].parts.push_back({fmt::PartRole::kCodebookMarker, broken[0].parts[0].tensor});
    EXPECT_FALSE(
        source->Lower(impl("exl3.device.linear.gemm"), product.node, broken, product.output));
    broken = product.inputs;
    broken[0].parts.pop_back();
    EXPECT_FALSE(
        source->Lower(impl("exl3.device.linear.gemm"), product.node, broken, product.output));
    broken = product.inputs;
    broken[0].parts[1] = broken[0].parts[0];
    EXPECT_FALSE(
        source->Lower(impl("exl3.device.linear.gemm"), product.node, broken, product.output));
    EXPECT_FALSE(ex::FrozenGemmPlan(fmt::Codebook::k3Inst, ex::FrozenCache::k40G, 121, 48, 1, 896,
                                    896, bits, ex::Output::kF16));
  }
  EXPECT_FALSE(ex::ReconstructionAlgorithms(fmt::Codebook::k3Inst, 121, 48, 145, 896, 896,
                                            ex::Output::kF32));
  auto missing = packed;
  for (std::size_t i = 0; i < ex::kCompiledVariants.size(); ++i)
    if (ex::kCompiledVariants[i].codebook == fmt::Codebook::k3Inst) missing.gemm[0][i].fill(0);
  EXPECT_FALSE(
      ex::DefaultGemmPlan(fmt::Codebook::k3Inst, missing, 1, 384, 512, 4, ex::Output::kF16));
  EXPECT_TRUE(ex::DefaultGemmPlan(fmt::Codebook::kMcg, missing, 1, 384, 512, 4, ex::Output::kF16));
  for (const auto& fact : Checked(ex::SelectedSource(ex::FrozenCache::k40G))->Tuning(121))
    EXPECT_EQ(fact.weight_codebook, fmt::Codebook::kMcg);
}

TEST(Exl3SelectedTest, Mul1UsesExactPartsCapacityAndSourceIdentityWithoutFrozenPins) {
  ex::PackedCapacity packed{.arch = 121, .sms = 48};
  for (auto* table : {&packed.gemm, &packed.multi})
    for (auto& output : *table)
      for (auto& variant : output) variant.fill(48);
  ex::GemvCapacity gemv{.arch = 121, .sms = 48};
  for (auto& variant : gemv.blocks)
    for (auto& output : variant)
      for (auto& rows : output) rows.fill(48);
  auto created = ex::SelectedSource(ex::FrozenCache::k40G, gemv, packed, true);
  ASSERT_TRUE(created) << llmp::test_support::Failed(created).value_or(std::string{});
  auto source = *created;
  const auto declarations = source->Implementations();
  const auto& gemm = *std::ranges::find(declarations, "exl3.device.linear.gemm",
                                        &llmp::execution::Implementation::name);
  const auto& vector = *std::ranges::find(declarations, "exl3.device.linear.gemv",
                                          &llmp::execution::Implementation::name);
  class ForeignLaunch final : public llmp::kernels::SelectedLaunch {
   public:
    ForeignLaunch() : SelectedLaunch(nullptr, {}) {}
    bool faulted() const override { return false; }
  } foreign_launch;
  auto arena = Checked(kg::TensorArena::Create(512));
  for (int bits = 1; bits <= 8; ++bits) {
    SCOPED_TRACE(bits);
    auto product = Make(arena.context(), 2, 384, 512, Encoding::kF32, bits, fmt::Codebook::kMul1);
    ASSERT_EQ(product.inputs[0].parts.size(), 4U);
    const auto call = source->Lower(gemm, product.node, product.inputs, product.output);
    ASSERT_TRUE(call);
    EXPECT_EQ((*call)->owner(), source.get());
    EXPECT_FALSE((*call)->Bind(gemm, foreign_launch, {}));
    EXPECT_EQ((*call)->scratch_bytes(), 2U * 384U * 2U);
    EXPECT_TRUE(gemm.capability->capturable);
    EXPECT_EQ(source->Lower(vector, product.node, product.inputs, product.output).has_value(),
              bits >= 2 && bits <= 4);
    auto foreign = gemm;
    foreign.revision += "; different source";
    EXPECT_FALSE(source->Lower(foreign, product.node, product.inputs, product.output));
    auto broken = product.inputs;
    broken[0].parts.pop_back();
    EXPECT_FALSE(source->Lower(gemm, product.node, broken, product.output));
    broken = product.inputs;
    broken[0].parts[1] = broken[0].parts[0];
    EXPECT_FALSE(source->Lower(gemm, product.node, broken, product.output));
    broken = product.inputs;
    broken[0].parts[0].tensor = kg::Ref(ggml_new_tensor_3d(
        arena.context(), GGML_TYPE_I16, 16 * (bits == 8 ? 7 : bits + 1), 512 / 16, 384 / 16));
    EXPECT_FALSE(source->Lower(gemm, product.node, broken, product.output));
    auto missing = packed;
    const auto index = static_cast<std::size_t>(
        std::ranges::find(ex::kCompiledVariants, ex::Variant{bits, fmt::Codebook::kMul1}) -
        ex::kCompiledVariants.begin());
    missing.gemm[1][index].fill(0);
    EXPECT_FALSE(
        ex::DefaultGemmPlan(fmt::Codebook::kMul1, missing, 2, 384, 512, bits, ex::Output::kF32));
    EXPECT_TRUE(
        ex::DefaultGemmPlan(fmt::Codebook::kMcg, missing, 2, 384, 512, 4, ex::Output::kF32));
    EXPECT_FALSE(ex::FrozenGemmPlan(fmt::Codebook::kMul1, ex::FrozenCache::k40G, 121, 48, 1, 896,
                                    896, bits, ex::Output::kF16));
    EXPECT_FALSE(ex::SelectedSource(ex::FrozenCache::k40G, gemv, missing, true));
    auto changed_capacity = packed;
    changed_capacity.gemm[1][index].fill(96);
    auto changed = ex::SelectedSource(ex::FrozenCache::k40G, gemv, changed_capacity, true);
    ASSERT_TRUE(changed) << llmp::test_support::Failed(changed).value_or(std::string{});
    EXPECT_NE(source->ExecutionIdentity(), (*changed)->ExecutionIdentity());
  }
  for (int bits = 1; bits <= 3; ++bits) {
    SCOPED_TRACE(std::format("{}.5", bits));
    auto product =
        Make(arena.context(), 2, 384, 512, Encoding::kF32, bits, fmt::Codebook::kMul1, true);
    ASSERT_EQ(product.inputs[0].parts.size(), 4U);
    const auto call = source->Lower(gemm, product.node, product.inputs, product.output);
    ASSERT_TRUE(call)
        << llmp::test_support::Failed(call).value_or(llmp::kernels::KernelFailure{}).detail;
    // Small widths (n < 4096) keep GEMM/SiblingGemm; wide widths (n >= 4096) lower to wide GEMV.
    EXPECT_FALSE(source->Lower(vector, product.node, product.inputs, product.output));
    auto wide_product =
        Make(arena.context(), 1, 5120, 5376, Encoding::kF32, bits, fmt::Codebook::kMul1, true);
    EXPECT_TRUE(source->Lower(vector, wide_product.node, wide_product.inputs, wide_product.output));
  }
  for (const auto& fact : source->Tuning(121)) {
    EXPECT_NE(fact.weight_codebook, fmt::Codebook::kMul1);
  }
  EXPECT_FALSE(
      ex::ReconstructionAlgorithms(fmt::Codebook::kMul1, 121, 48, 145, 896, 896, ex::Output::kF32));
}

TEST(Exl3SelectedTest, DefaultsCoverNonfixtureWidthsAndDropMissingCapacityOrPins) {
  for (const auto arch : {86U, 121U}) {
    ex::PackedCapacity capacity{.arch = arch, .sms = arch == 86 ? 84 : 48};
    for (auto* table : {&capacity.gemm, &capacity.multi})
      for (auto& output : *table)
        for (auto& rate : output) rate.fill(capacity.sms);
    const auto source = ex::SelectedSource(ex::FrozenCache::k40G, {}, capacity);
    ASSERT_TRUE(source) << (source ? "" : source.error());
    auto arena = Checked(kg::TensorArena::Create(32));
    auto product = Make(arena.context(), 257, 2048, 6144, Encoding::kF32, 6);
    const auto declarations = (*source)->Implementations();
    const auto gemm = std::ranges::find(declarations, "exl3.pinned.40g.linear.gemm",
                                        &llmp::execution::Implementation::name);
    ASSERT_NE(gemm, declarations.end());
    EXPECT_FALSE(gemm->capability->needs_tuning);
    EXPECT_EQ(gemm->capability->device.min_arch, arch);
    const auto call = (*source)->Lower(*gemm, product.node, product.inputs, product.output);
    ASSERT_TRUE(call) << (call ? "" : call.error().detail);
    const auto fallback = ex::DefaultGemmPlan(llmp::format::Codebook::kMcg, capacity, 257, 2048,
                                              6144, 6, ex::Output::kF32);
    ASSERT_TRUE(fallback);
    EXPECT_GE(fallback->shape, 1);
    EXPECT_LE(fallback->shape, ex::kShapes);
    EXPECT_LE(fallback->blocks, capacity.sms);
    auto missing = capacity;
    for (auto* table : {&missing.gemm, &missing.multi})
      for (auto& output : *table)
        for (auto& rate : output) rate.fill(0);
    EXPECT_FALSE(ex::DefaultGemmPlan(llmp::format::Codebook::kMcg, missing, 257, 2048, 6144, 6,
                                     ex::Output::kF32));
    EXPECT_FALSE(ex::SelectedSource(ex::FrozenCache::k40G, {}, missing));
    EXPECT_FALSE(ex::ReconstructionAlgorithms(llmp::format::Codebook::kMcg, arch, 48, 257, 2048,
                                              6144, ex::Output::kF32));
    EXPECT_FALSE(ex::DefaultGemmPlan(llmp::format::Codebook::kMcg, capacity, 257, 2049, 6144, 6,
                                     ex::Output::kF32));
    if (arch == 121 && ex::CompiledForDevice(121)) {
      namespace execution = llmp::execution;
      const auto operand = [](std::uint8_t index, const kg::SelectedOperand& value) {
        const auto& f = value.desc.format;
        return execution::OperandFormat{
            .operand = index,
            .encoding = f.encoding,
            .layout = f.layout,
            .params = f.params,
            .ne = {value.desc.ne(0), value.desc.ne(1), value.desc.ne(2), value.desc.ne(3)}};
      };
      auto registry = execution::Registry::Create(declarations);
      ASSERT_TRUE(registry);
      std::array operands{operand(0, product.inputs[0]), operand(1, product.inputs[1]),
                          operand(execution::kOutputOperand, product.output)};
      execution::CapabilityQuery query{.op = product.node.key,
                                       .operands = operands,
                                       .rows = 257,
                                       .k = 2048,
                                       .n = 6144,
                                       .arch = arch,
                                       .features = execution::FeaturesForArch(arch),
                                       .params = product.node.params};
      const auto candidates = execution::Candidates(*registry, query);
      ASSERT_EQ(candidates.size(), 1U);
      EXPECT_EQ(registry->at(candidates.front()).name, gemm->name);
      // Planner queries use Node's full fixed storage; direct capability
      // callers may provide only ProductParams. Both carry the same values.
      ir::ProductParams params{};
      query.params = {};
      EXPECT_EQ(execution::Candidates(*registry, query).size(), 1U);
      query.params = std::as_bytes(std::span(&params, 1));
      EXPECT_EQ(execution::Candidates(*registry, query).size(), 1U);
      query.params = query.params.first(sizeof(params) - 1);
      EXPECT_TRUE(execution::Candidates(*registry, query).empty());
      params = {.accumulate = ir::Accumulate::kF32};
      query.params = std::as_bytes(std::span(&params, 1));
      EXPECT_TRUE(execution::Candidates(*registry, query).empty());
      product.node.SetParams(params);
      query.params = product.node.params;
      EXPECT_TRUE(execution::Candidates(*registry, query).empty());
      params = {.hint = ir::ProductHint::kHadamard};
      query.params = std::as_bytes(std::span(&params, 1));
      EXPECT_TRUE(execution::Candidates(*registry, query).empty());
      product.node.SetParams(params);
      query.params = product.node.params;
      EXPECT_TRUE(execution::Candidates(*registry, query).empty());
      product.node.SetParams(ir::ProductParams{});
      EXPECT_EQ(execution::Candidates(*registry, query).size(), 1U);
      // Multipart alias descriptors cannot carry all four physical-part
      // views through shared lowering, including a zero-offset alias.
      operands[0].memory = execution::OperandMemory{.is_view = true};
      EXPECT_TRUE(execution::Candidates(*registry, query).empty());
      operands[0].memory = execution::OperandMemory{.view_offset = 16};
      EXPECT_TRUE(execution::Candidates(*registry, query).empty());
      operands[0].memory.reset();
      auto pinned = ex::SelectedSource(ex::FrozenCache::k40G);
      ASSERT_TRUE(pinned);
      auto no_defaults = execution::Registry::Create((*pinned)->Implementations());
      ASSERT_TRUE(no_defaults);
      const auto pins = (*pinned)->Tuning(arch);
      query.tuned = pins;
      EXPECT_TRUE(execution::Candidates(*no_defaults, query).empty());
      operands[2].encoding = Encoding::kBF16;
      EXPECT_TRUE(execution::Candidates(*registry, query).empty());

      std::array pair{operand(0, product.inputs[0]), operand(1, product.inputs[0]),
                      operand(2, product.inputs[1]),
                      operand(execution::kOutputOperand, product.output),
                      operand(execution::kOutputOperand + 1, product.output)};
      query.op = ir::Fused(ir::FusedKind::kPreparedProducts);
      query.operands = pair;
      const auto paired = execution::Candidates(*registry, query);
      ASSERT_EQ(paired.size(), 1U);
      EXPECT_EQ(registry->at(paired.front()).name, "exl3.pinned.40g.multi_linear.mgemm");
      for (const auto index : {0U, 1U}) {
        pair[index].memory = execution::OperandMemory{.is_view = true};
        EXPECT_TRUE(execution::Candidates(*registry, query).empty());
        pair[index].memory.reset();
      }
      for (const auto index : {3U, 4U}) {
        pair[index].encoding = Encoding::kF16;
        EXPECT_TRUE(execution::Candidates(*registry, query).empty());
        pair[index].encoding = Encoding::kF32;
      }
    }
  }
}

TEST(Exl3SelectedTest, GemvCapacityCannotBorrowPackedPinsFromAnotherSmCount) {
  ex::GemvCapacity capacity{.arch = 121, .sms = 24};  // Synthetic device facts.
  for (auto& rate : capacity.blocks)
    for (auto& output : rate)
      for (auto& rows : output) rows.fill(capacity.sms);
  const auto source = ex::SelectedSource(ex::FrozenCache::k40O, capacity);
  ASSERT_TRUE(source);
  for (const auto& fact : (*source)->Tuning(121))
    EXPECT_TRUE(fact.implementation.ends_with(".linear.gemv") ||
                fact.implementation.ends_with(".linear.gemv.f32_input"));
  const auto declarations = (*source)->Implementations();
  const auto gemm = std::ranges::find(declarations, "exl3.pinned.40o.linear.gemm",
                                      &llmp::execution::Implementation::name);
  const auto multi = std::ranges::find(declarations, "exl3.pinned.40o.multi_linear.mgemm",
                                       &llmp::execution::Implementation::name);
  ASSERT_NE(gemm, declarations.end());
  ASSERT_NE(multi, declarations.end());
  auto arena = Checked(kg::TensorArena::Create(32));
  const auto a = Make(arena.context(), 16, 896, 4864, Encoding::kF32);
  const auto b = Make(arena.context(), 16, 896, 4864, Encoding::kF32);
  EXPECT_FALSE((*source)->Lower(*gemm, a.node, a.inputs, a.output));
  auto pair = a.node;
  pair.key = ir::Fused(ir::FusedKind::kPreparedProducts);
  pair.nsrc = 3;
  pair.nout = 2;
  const std::array inputs{a.inputs[0], b.inputs[0], a.inputs[1]};
  const std::array outputs{a.output, b.output};
  EXPECT_FALSE((*source)->Lower(*multi, pair, inputs, outputs));
}

TEST(Exl3SelectedTest, AllCompletePinnedReconstructionsRetainFourPartsAndBoundScratch) {
  auto source = ex::SelectedSource(ex::FrozenCache::k40G);
  ASSERT_TRUE(source.has_value()) << source.error();
  const auto implementations = (*source)->Implementations();
  struct Shape {
    int k, n;
    Encoding output;
  };
  const std::array shapes{Shape{896, 896, Encoding::kF16},  Shape{896, 128, Encoding::kF16},
                          Shape{896, 896, Encoding::kF32},  Shape{896, 4864, Encoding::kF32},
                          Shape{4864, 896, Encoding::kF32}, Shape{896, 151936, Encoding::kF16}};
  for (const int rows : {145, 1023, 1024}) {
    for (const auto shape : shapes) {
      SCOPED_TRACE(rows);
      SCOPED_TRACE(shape.n);
      auto arena = kg::TensorArena::Create(8);
      ASSERT_TRUE(arena.has_value()) << arena.error().detail;
      const auto p = Make(arena->context(), rows, shape.k, shape.n, shape.output);
      const auto name = rows == 1024 ? "exl3.pinned.40g.linear.reconstruct_fused"
                                     : "exl3.pinned.40g.linear.reconstruct";
      const auto impl =
          std::ranges::find(implementations, name, &llmp::execution::Implementation::name);
      ASSERT_NE(impl, implementations.end());
      const auto call = (*source)->Lower(*impl, p.node, p.inputs, p.output);
      ASSERT_TRUE(call.has_value()) << call.error().detail;
      EXPECT_EQ((*call)->owner(), source->get());
      const std::uint64_t weight_slice = static_cast<std::uint64_t>(shape.k) *
                                         static_cast<unsigned>(std::min(shape.n, 32768)) * 2U;
      const auto input = static_cast<std::uint64_t>(rows) * static_cast<unsigned>(shape.k) * 2U;
      EXPECT_EQ((*call)->scratch_bytes(), weight_slice + (rows == 1024 ? 0 : input));
      EXPECT_LE((*call)->host_bytes(), 16384U);
      EXPECT_EQ(p.inputs[0].parts.size(), 4U);
    }
  }
}

TEST(Exl3SelectedTest, RefusesMissingDuplicateShortPartsAndWrongNumericalPath) {
  auto source = ex::SelectedSource(ex::FrozenCache::k40G);
  ASSERT_TRUE(source.has_value());
  const auto implementations = (*source)->Implementations();
  const auto impl = std::ranges::find(implementations, "exl3.pinned.40g.linear.reconstruct",
                                      &llmp::execution::Implementation::name);
  ASSERT_NE(impl, implementations.end());
  auto arena = kg::TensorArena::Create(64);
  ASSERT_TRUE(arena.has_value());
  auto p = Make(arena->context(), 145, 896, 896, Encoding::kF16);
  ASSERT_TRUE((*source)->Lower(*impl, p.node, p.inputs, p.output));
  p.inputs[0].parts.pop_back();
  EXPECT_FALSE((*source)->Lower(*impl, p.node, p.inputs, p.output));
  p = Make(arena->context(), 145, 896, 896, Encoding::kF16);
  p.inputs[0].parts[3] = p.inputs[0].parts[0];
  EXPECT_FALSE((*source)->Lower(*impl, p.node, p.inputs, p.output));
  p = Make(arena->context(), 145, 896, 896, Encoding::kF16);
  p.inputs[0].parts[0].tensor = kg::Ref(ggml_new_tensor_1d(arena->context(), GGML_TYPE_I8, 16));
  EXPECT_FALSE((*source)->Lower(*impl, p.node, p.inputs, p.output));
  for (const int rows : {144, 1024}) {
    p = Make(arena->context(), rows, 896, 896, Encoding::kF16);
    EXPECT_FALSE((*source)->Lower(*impl, p.node, p.inputs, p.output));
  }
  p = Make(arena->context(), 145, 896, 151936, Encoding::kF32);
  EXPECT_FALSE((*source)->Lower(*impl, p.node, p.inputs, p.output));
  EXPECT_FALSE(ex::SelectedSource(ex::FrozenCache::k40O));
}
TEST(Exl3SelectedTest, AutomaticPairedProductsNeedQualificationAcrossTheCompleteRegistry) {
  namespace pl = llmp::planner;
  namespace execution = llmp::execution;
  namespace de = llmp::kernels::decode;
  const auto hardware = llmp::providers::QueryDeviceFacts(0);
  ASSERT_TRUE(hardware);
  if (!ex::MeasuredTuningDevice(hardware->architecture / 10, hardware->multiprocessors))
    GTEST_SKIP() << "the reconstruction pins need the measured capabilities (packed_tuning.h)";
  const auto pinned = ex::SelectedSource(ex::FrozenCache::k40G);
  const auto decoders = de::DecodeResidentSelectedSource();
  const auto device = ex::DeviceSelectedSource(0);
  ASSERT_TRUE(pinned) << pinned.error();
  ASSERT_TRUE(decoders) << decoders.error();
  ASSERT_TRUE(device) << device.error();
  const auto complete = llmp::kernels::CompositeSelectedSource({*pinned, *decoders, *device});
  auto implementations = kg::Implementations();
  for (auto& implementation : complete->Implementations())
    implementations.push_back(std::move(implementation));
  const auto registry = execution::Registry::Create(std::move(implementations));
  ASSERT_TRUE(registry);
  auto device_execution = llmp::providers::cuda::OpenDeviceExecution(0);
  ASSERT_TRUE(device_execution) << (device_execution ? "" : device_execution.error().detail);
  const auto stream = (*device_execution)->CreateStream();
  ASSERT_TRUE(stream);
  static_cast<void>(llmp::kernels::RegisterBuildKernels());
  auto default_backend = kg::GgmlBackend::Create(0, **device_execution, *stream, nullptr);
  ASSERT_TRUE(default_backend);
  const auto ordinary_backend = (*default_backend)->Backend();
  ASSERT_TRUE(ordinary_backend.device.preferred.empty());
  pl::DeviceFacts facts{.device_class = "sm_121",
                        .arch = 121,
                        .features = execution::FeaturesForArch(121),
                        .tuned = complete->Tuning(121)};
  for (const auto& implementation : (*pinned)->Implementations())
    facts.preferred.push_back(implementation.name);
  const auto graph = [](std::uint32_t rows, bool direct, bool decode_glu = false,
                        std::uint32_t width = 896) {
    ir::Builder b;
    const fmt::TensorFormat weight{
        .encoding = decode_glu ? Encoding::kMxfp8 : Encoding::kExl3Trellis,
        .params = decode_glu ? fmt::EncodingParams{}
                             : fmt::EncodingParams{.k_bits = 4, .codebook = fmt::Codebook::kMcg},
        .layout = decode_glu ? fmt::Layout::kSplit : fmt::Layout::kExl3Tiles,
        .shape = ir::ShapeOf({width, 4864})};
    const auto wg = b.Weight(weight, {.stage = 0, .component = 1, .role = 0});
    const auto wu = b.Weight(weight, {.stage = 0, .component = 1, .role = 1});
    const auto x = b.Input(
        ir::Dense(decode_glu ? Encoding::kF32 : Encoding::kF16, ir::ShapeOf({width, rows})));
    if (direct) {
      const auto output =
          b.Fused(ir::FusedKind::kPreparedProducts, std::array{wg, wu, x}, ir::ProductParams{});
      b.Output(output[0]);
      b.Output(output[1]);
    } else {
      const auto gate = b.MatMul(wg, x);
      const auto up = b.MatMul(wu, x);
      b.Output(b.Glu(gate, up, {.kind = ir::GluKind::kSwiGlu}));
    }
    return std::move(b).Finish();
  };
  const auto names = [&](const pl::StepPlan& plan) {
    std::vector<std::string> result;
    for (const auto& step : plan.steps) result.push_back(registry->at(step.implementation).name);
    return result;
  };
  // An already available native quantized GLU stays eligible alongside the
  // newly registered decoder GLU; the qualification gate is not a blanket
  // prohibition on automatic fused operations.
  ir::Builder native_glu;
  const fmt::TensorFormat q8{.encoding = Encoding::kQ8_0,
                             .layout = fmt::Layout::kGgmlBlocks,
                             .shape = ir::ShapeOf({896, 4864})};
  const auto qg = native_glu.Weight(q8, {.stage = 0, .component = 1, .role = 0});
  const auto qu = native_glu.Weight(q8, {.stage = 0, .component = 1, .role = 1});
  const auto qx = native_glu.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({896, 1})));
  const auto qgate = native_glu.MatMul(qg, qx);
  const auto qup = native_glu.MatMul(qu, qx);
  native_glu.Output(native_glu.Glu(qgate, qup, {.kind = ir::GluKind::kSwiGlu}));
  auto native_graph = std::move(native_glu).Finish();
  ASSERT_TRUE(native_graph);
  const auto native_plan = pl::Plan(std::move(*native_graph), *registry, facts, {});
  ASSERT_TRUE(native_plan) << native_plan.error().detail;
  EXPECT_EQ(names(*native_plan), std::vector<std::string>{"ggml.mul_mat_glu.mmvq_fused"});
  for (const auto rows : {1U, 145U, 1024U}) {
    SCOPED_TRACE(rows);
    auto primitive = graph(rows, false);
    ASSERT_TRUE(primitive);
    const auto ordinary = pl::Plan(primitive->Clone(), *registry, facts, {});
    ASSERT_TRUE(ordinary) << ordinary.error().detail;
    // The ordinary production backend has no explicit-source preference to
    // hide a later unqualified competitor behind the matcher-approved pin.
    const auto default_plan =
        pl::Plan(primitive->Clone(), *ordinary_backend.registry, ordinary_backend.device, {});
    ASSERT_TRUE(default_plan) << default_plan.error().detail;
    for (const auto& step : default_plan->steps) {
      const auto& implementation = ordinary_backend.registry->at(step.implementation);
      EXPECT_NE(implementation.name, "exl3.device.multi_linear.mgemm");
    }
    EXPECT_EQ(default_plan->steps.size(), rows == 1 ? 2U : 3U);
    if (rows == 1)
      EXPECT_EQ(ordinary_backend.registry->at(default_plan->steps.front().implementation).name,
                "exl3.device.sibling2_linear.mgemm");
    auto default_direct = graph(rows, true);
    ASSERT_TRUE(default_direct);
    const auto default_typed = pl::Plan(std::move(*default_direct), *ordinary_backend.registry,
                                        ordinary_backend.device, {});
    ASSERT_TRUE(default_typed) << default_typed.error().detail;
    ASSERT_EQ(default_typed->steps.size(), 1U);
    // At rows == 1 under PDL, 2-sibling PDL GEMV (min_n <= 12288) wins;
    // the multi-GEMM's row tiles cover 17..144 rows.
    const std::string paired =
        rows == 1 ? "exl3.device.sibling2_linear.mgemm"
                  : (rows >= 17 && rows <= 144 ? "exl3.device.multi_linear.mgemm.row_tiles"
                                               : "exl3.device.multi_linear.mgemm");
    EXPECT_EQ(ordinary_backend.registry->at(default_typed->steps.front().implementation).name,
              paired);
    if (rows == 1) {
      EXPECT_EQ(names(*ordinary),
                (std::vector<std::string>{"exl3.pinned.40g.multi_linear.mgemm", "ggml.swiglu"}));
    } else {
      const auto linear = rows == 145 ? "exl3.pinned.40g.linear.reconstruct"
                                      : "exl3.pinned.40g.linear.reconstruct_fused";
      EXPECT_EQ(names(*ordinary), (std::vector<std::string>{linear, linear, "ggml.swiglu"}));
      // Direct typed use and a caller's actual measured preference remain
      // available. These synthetic facts qualify only this test, not a device
      // measurement or a production rank-table entry.
      auto direct = graph(rows, true);
      ASSERT_TRUE(direct);
      const auto typed = pl::Plan(std::move(*direct), *registry, facts, {});
      ASSERT_TRUE(typed) << typed.error().detail;
      EXPECT_EQ(names(*typed), std::vector<std::string>{paired});
      pl::Policy measured;
      measured.ranks = {{.device_class = "sm_121",
                         .implementation = "exl3.device.multi_linear.mgemm",
                         .rank = 0}};
      const auto qualified = pl::Plan(primitive->Clone(), *registry, facts, measured);
      ASSERT_TRUE(qualified) << qualified.error().detail;
      EXPECT_EQ(names(*qualified),
                (std::vector<std::string>{"exl3.device.multi_linear.mgemm", "ggml.swiglu"}));
      auto unsupported = graph(rows, false, false, 912);  // valid tiles, no packed K=128 grid
      ASSERT_TRUE(unsupported);
      EXPECT_FALSE(pl::Plan(std::move(*unsupported), *registry, facts, measured));
      measured.ranks[0].device_class = "different_device";
      const auto other_device = pl::Plan(primitive->Clone(), *registry, facts, measured);
      ASSERT_TRUE(other_device) << other_device.error().detail;
      EXPECT_EQ(names(*other_device), names(*ordinary));
      measured.ranks[0].device_class = "sm_121";
      measured.ranks[0].implementation = "different_implementation";
      const auto other_impl = pl::Plan(primitive->Clone(), *registry, facts, measured);
      ASSERT_TRUE(other_impl) << other_impl.error().detail;
      EXPECT_EQ(names(*other_impl), names(*ordinary));
    }
    auto decode = graph(rows, false, true);
    ASSERT_TRUE(decode);
    const auto decoded = pl::Plan(std::move(*decode), *registry, facts, {});
    ASSERT_TRUE(decoded) << decoded.error().detail;
    EXPECT_FALSE(std::ranges::any_of(decoded->graph.nodes(), [](const auto& node) {
      return node.key == ir::Fused(ir::FusedKind::kMatMulGlu) ||
             node.key == ir::Fused(ir::FusedKind::kPreparedProducts);
    }));
  }
  // Backend creation borrows Submission even without payload launches. The
  // provider requires a seen-complete, released fence before stream retirement.
  const auto fence = (*device_execution)->Record(*stream);
  ASSERT_TRUE(fence)
      << llmp::test_support::Failed(fence, &llmp::providers::Failure::detail).value_or("");
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
  auto state = (*device_execution)->Query(*fence);
  while (state && *state == llmp::providers::FenceState::kPending &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::microseconds(50));
    state = (*device_execution)->Query(*fence);
  }
  ASSERT_TRUE(state)
      << llmp::test_support::Failed(state, &llmp::providers::Failure::detail).value_or("");
  ASSERT_EQ(*state, llmp::providers::FenceState::kComplete);
  const auto released = (*device_execution)->Release(*fence);
  ASSERT_TRUE(released)
      << llmp::test_support::Failed(released, &llmp::providers::Failure::detail).value_or("");
  default_backend->reset();
  const auto destroyed = (*device_execution)->DestroyStream(*stream);
  EXPECT_TRUE(destroyed)
      << llmp::test_support::Failed(destroyed, &llmp::providers::Failure::detail).value_or("");
}

TEST(Exl3SelectedTest, SharedGraphKeepsEveryWeightPartAndExactSelectedOperation) {
  if (!ex::CompiledForDevice(121) || !kg::CompiledFor(121))
    GTEST_SKIP()
        << "plans for sm_121; this build has no sm_121 code (narrow LLMP_CUDA_ARCHITECTURES)";
  namespace co = llmp::components;
  namespace sp = llmp::spec;
  namespace pl = llmp::planner;
  auto native = ex::SelectedSource(ex::FrozenCache::k40G);
  ASSERT_TRUE(native.has_value()) << native.error();
  auto declarations = kg::Implementations();
  for (auto& implementation : (*native)->Implementations())
    declarations.push_back(std::move(implementation));
  auto registry = llmp::execution::Registry::Create(std::move(declarations));
  ASSERT_TRUE(registry.has_value()) << registry.error().detail;
  const auto source = Source(true);
  const auto& mapping = sp::mappings::Qwen2Mapping();
  const auto values = fam::Qwen2Values(fam::Qwen25Instruct05BExl3());
  ASSERT_TRUE(values.has_value());
  const auto spec = sp::Synthesize(mapping, source, *values);
  ASSERT_TRUE(spec.has_value()) << spec.error();
  const auto state = co::StageLayout(*spec, 0, 2048, 1024);
  ASSERT_TRUE(state.has_value()) << state.error();
  auto policy = pl::ParsePolicy(mapping.policies.front().text);
  ASSERT_TRUE(policy.has_value()) << policy.error();
  ASSERT_EQ(policy->vector_rows, 16U);
  kg::DeviceChoices choices;
  choices.mul_mat = [](const ggml_tensor*) -> std::expected<kg::MulMatPath, kg::KernelFailure> {
    return kg::MulMatPath::kCublas;
  };
  const llmp::kernels::Addresses addresses{};
  // This manually assembled backend supplies one exact source, just as
  // GgmlBackend::Create's explicit-source preference does in production.
  std::vector<std::string> preferred;
  for (const auto& implementation : (*native)->Implementations())
    preferred.push_back(implementation.name);
  for (const auto rows : {1U, 3U, 7U, 8U, 16U, 17U, 32U, 33U, 144U, 145U, 1023U, 1024U}) {
    SCOPED_TRACE(rows);
    const pl::StepShape shape{.phase = (rows <= 8) ? pl::Phase::kScore : pl::Phase::kPrefill,
                              .segments = {{.slot = 0,
                                            .rows = rows,
                                            .past = 0,
                                            .read_cells = (rows + 255U) / 256U * 256U,
                                            .outputs = rows}}};
    auto step = co::BuildStep(*spec, 0, shape, {.tensors = source.tensors, .state = &*state});
    ASSERT_TRUE(step.has_value()) << step.error();
    std::vector<ir::TensorId> staged;
    for (const auto& input : step->inputs)
      if (input.kind != co::InputKind::kCellPositions) staged.push_back(input.tensor);
    auto plan = pl::Plan(step->graph.Clone(), *registry,
                         {.device_class = "sm_121",
                          .arch = 121,
                          .features = llmp::execution::FeaturesForArch(121),
                          .tuned = (*native)->Tuning(121),
                          .preferred = preferred},
                         *policy,
                         {.staged = staged,
                          .written = &kg::WrittenBytes,
                          .within = &kg::WithinRoot,
                          .shape = &shape});
    if (rows == 3) {
      // The frozen G cache has no bucket4 fact for this required product.
      // Refuse instead of manufacturing tuning for the natural43 tail.
      ASSERT_FALSE(plan.has_value());
      EXPECT_NE(plan.error().detail.find("mul_mat exl3_trellis[896,896"), std::string::npos);
      continue;
    }
    ASSERT_TRUE(plan.has_value()) << plan.error().detail;
    const llmp::kernels::LowerInput input{*plan, *step, shape, addresses, 2048};
    auto lowered = kg::LowerStep(input, *registry, choices, {.selected_source = native->get()});
    ASSERT_TRUE(lowered.has_value()) << lowered.error().detail;
    EXPECT_EQ(lowered->selected.size(),
              rows > 32 ? 241U : 217U);  // 169 products, 72 q/k/v bias additions
    std::size_t products = 0, pairs = 0, biases = 0, attention = 0, parts = 0;
    for (const auto& selected : lowered->selected) {
      ASSERT_NE(selected.tensor, nullptr);
      ASSERT_NE(selected.implementation, nullptr);
      ASSERT_NE(selected.call, nullptr);
      EXPECT_EQ(selected.call->owner(), native->get());
      if (selected.implementation->name == "exl3.pinned.40g.bias_add") {
        ++biases;
      } else if (selected.implementation->name == "exl3.pinned.40g.multi_linear.mgemm") {
        ++pairs;
        products += 2;
        std::size_t sources = 0;
        for (const auto* source_tensor : selected.tensor->src) sources += source_tensor != nullptr;
        EXPECT_EQ(sources, 9U);
      } else {
        ++products;
        EXPECT_EQ(selected.implementation->name, rows == 1024
                                                     ? "exl3.pinned.40g.linear.reconstruct_fused"
                                                 : rows > 144 ? "exl3.pinned.40g.linear.reconstruct"
                                                              : "exl3.pinned.40g.linear.gemm");
        std::size_t sources = 0;
        for (const auto* source_tensor : selected.tensor->src) sources += source_tensor != nullptr;
        EXPECT_EQ(sources, 5U);  // four physical parts and the activation
      }
    }
    // The shared policy keeps vector attention through 16 rows, then selects
    // common MMA. Count the operation independently so a missing or unexpected
    // attention implementation cannot satisfy the 24-layer contract.
    for (const auto& selected : lowered->plan.steps) {
      if (selected.operation != ir::Primitive(ir::Op::kAttention)) continue;
      ++attention;
      EXPECT_EQ(selected.implementation,
                rows <= 16 ? "ggml.flash_attn_ext.vec" : "ggml.flash_attn_ext.mma_common");
    }
    for (const auto& leaf : lowered->leaves) parts += leaf.part.has_value();
    EXPECT_EQ(pairs, rows > 32 ? 0U : 24U);
    EXPECT_EQ(products, 169U);
    EXPECT_EQ(biases, 72U);
    EXPECT_EQ(attention, 24U);
    EXPECT_EQ(parts, 676U);
  }
}

TEST(Exl3SelectedTest, ProfileIdentityAndGemvFactsAreExplicit) {
  ex::GemvCapacity capacity;
  for (auto& rate : capacity.blocks)
    for (auto& output : rate)
      for (auto& rows : output) rows = {96, 96};  // synthetic capacity, no device claim
  const auto g = ex::SelectedSource(ex::FrozenCache::k40G);
  const auto o = ex::SelectedSource(ex::FrozenCache::k40O, capacity);
  ASSERT_TRUE(g.has_value());
  ASSERT_TRUE(o.has_value());
  EXPECT_FALSE(ex::SelectedSource(ex::FrozenCache::k40G, capacity));
  EXPECT_FALSE(ex::SelectedSource(ex::FrozenCache::k40O));
  auto invalid = capacity;
  invalid.blocks[0][0][0][0] = 95;
  EXPECT_FALSE(ex::SelectedSource(ex::FrozenCache::k40O, invalid));
  const auto gfacts = (*g)->Tuning(121);
  const auto ofacts = (*o)->Tuning(121);
  EXPECT_FALSE(std::ranges::any_of(
      gfacts, [](const auto& fact) { return fact.implementation.ends_with("linear.gemv"); }));
  EXPECT_TRUE(std::ranges::any_of(ofacts, [](const auto& fact) {
    return fact.implementation == "exl3.pinned.40o.linear.gemv" && fact.rows == 1 &&
           fact.k == 896 && fact.n == 896 && fact.output_encoding == Encoding::kF16;
  }));
  EXPECT_TRUE((*o)->Tuning(120).empty());
  for (const auto& fact : ofacts)
    if (fact.implementation.ends_with("multi_linear.mgemm")) EXPECT_LE(fact.rows, 32U);
  const auto declarations = (*g)->Implementations();
  const auto at = std::ranges::find(declarations, "exl3.pinned.40g.linear.reconstruct",
                                    &llmp::execution::Implementation::name);
  ASSERT_NE(at, declarations.end());
  auto arena = kg::TensorArena::Create(8);
  ASSERT_TRUE(arena.has_value());
  const auto p = Make(arena->context(), 145, 896, 896, Encoding::kF16);
  EXPECT_FALSE((*o)->Lower(*at, p.node, p.inputs, p.output));
  auto stale = *at;
  stale.variant += "; stale";
  EXPECT_FALSE((*g)->Lower(stale, p.node, p.inputs, p.output));
}

TEST(Exl3SelectedTest, F32InputCompanionsRetainNativePartsAndAccountForConversion) {
  namespace execution = llmp::execution;
  auto source = ex::SelectedSource(ex::FrozenCache::k40G);
  ASSERT_TRUE(source);
  const auto declarations = (*source)->Implementations();
  const auto native = std::ranges::find(declarations, "exl3.pinned.40g.linear.gemm",
                                        &execution::Implementation::name);
  const auto companion = std::ranges::find(declarations, "exl3.pinned.40g.linear.gemm.f32_input",
                                           &execution::Implementation::name);
  ASSERT_NE(native, declarations.end());
  ASSERT_NE(companion, declarations.end());
  ASSERT_TRUE(companion->capability);
  // The conversion captures where its packed product does (XM3b).
  EXPECT_TRUE(companion->capability->capturable);
  EXPECT_EQ(companion->capability->capturable, native->capability->capturable);
  EXPECT_NE(execution::IdentityOf(*native), execution::IdentityOf(*companion));
  EXPECT_FALSE(std::ranges::any_of(declarations, [](const auto& item) {
    return item.name.ends_with("multi_linear.mgemm.f32_input");
  }));
  auto arena = Checked(kg::TensorArena::Create(16));
  auto product = Make(arena.context(), 1, 896, 896, Encoding::kF32);
  auto old_call = (*source)->Lower(*native, product.node, product.inputs, product.output);
  ASSERT_TRUE(old_call) << llmp::test_support::Failed(old_call)->detail;
  EXPECT_FALSE((*source)->Lower(*companion, product.node, product.inputs, product.output));
  product.inputs[1].desc.format.encoding = Encoding::kF32;
  product.inputs[1].desc.nb = ir::NaturalStrides(product.inputs[1].desc.format);
  product.inputs[1].tensor = kg::Ref(ggml_new_tensor_2d(arena.context(), GGML_TYPE_F32, 896, 1));
  EXPECT_FALSE((*source)->Lower(*native, product.node, product.inputs, product.output));
  auto call = (*source)->Lower(*companion, product.node, product.inputs, product.output);
  ASSERT_TRUE(call) << llmp::test_support::Failed(call)->detail;
  EXPECT_EQ((*call)->scratch_bytes(), (*old_call)->scratch_bytes() + 1792U);
  EXPECT_EQ((*call)->launches(), (*old_call)->launches() + 1U);
  const auto tuning = (*source)->Tuning(121);
  EXPECT_TRUE(std::ranges::any_of(tuning, [&](const auto& item) {
    return item.implementation == companion->name && item.rows == 1 && item.k == 896 &&
           item.n == 896 && item.output_encoding == Encoding::kF32;
  }));
  auto malformed = product;
  malformed.inputs[1].desc.nb[0] += 4;
  EXPECT_FALSE((*source)->Lower(*companion, malformed.node, malformed.inputs, malformed.output));
  malformed = product;
  malformed.inputs[0].parts.pop_back();
  EXPECT_FALSE((*source)->Lower(*companion, malformed.node, malformed.inputs, malformed.output));
  for (const auto arithmetic :
       {ir::ProductArithmetic::kBf16F32, ir::ProductArithmetic::kBlock32Q8SumF32}) {
    auto params = ir::ProductParams{};
    params.arithmetic = arithmetic;
    product.node.SetParams(params);
    EXPECT_FALSE((*source)->Lower(*companion, product.node, product.inputs, product.output));
  }
  auto foreign = *companion;
  foreign.variant += "; stale converter";
  product.node.SetParams(ir::ProductParams{});
  EXPECT_FALSE((*source)->Lower(foreign, product.node, product.inputs, product.output));
}

TEST(Exl3SelectedTest, F32InputBindRejectsInsufficientAndAliasedActualScratch) {
  for (const auto codebook : {fmt::Codebook::kMcg, fmt::Codebook::k3Inst, fmt::Codebook::kMul1}) {
    auto capacity = Checked(ex::QueryPackedCapacity(0));
    auto source = ex::SelectedSource(ex::FrozenCache::k40G, {}, capacity, true);
    ASSERT_TRUE(source);
    const auto declarations = (*source)->Implementations();
    const auto implementation = std::ranges::find(declarations, "exl3.device.linear.gemm.f32_input",
                                                  &llmp::execution::Implementation::name);
    ASSERT_NE(implementation, declarations.end());
    auto arena = Checked(kg::TensorArena::Create(16));
    auto product = Make(arena.context(), 1, 896, 896, Encoding::kF32, 4, codebook);
    product.inputs[1].desc.format.encoding = Encoding::kF32;
    product.inputs[1].desc.nb = ir::NaturalStrides(product.inputs[1].desc.format);
    product.inputs[1].tensor = kg::Ref(ggml_new_tensor_2d(arena.context(), GGML_TYPE_F32, 896, 1));
    auto call = (*source)->Lower(*implementation, product.node, product.inputs, product.output);
    ASSERT_TRUE(call) << llmp::test_support::Failed(call)->detail;
    auto free = [](void* pointer) { EXPECT_EQ(cudaFree(pointer), cudaSuccess); };
    std::vector<std::unique_ptr<void, decltype(free)>> allocations;
    const auto allocate = [&](std::uint64_t bytes) {
      void* pointer = nullptr;
      EXPECT_EQ(cudaMalloc(&pointer, bytes), cudaSuccess);
      allocations.emplace_back(pointer, free);
      return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(pointer));
    };
    const auto needed = (*call)->scratch_bytes();
    const auto input = allocate(std::max<std::uint64_t>(needed, 896 * sizeof(float)));
    kg::TensorOf(product.inputs[1].tensor)->data = reinterpret_cast<void*>(input);
    kg::TensorOf(product.output.tensor)->data =
        reinterpret_cast<void*>(allocate(896 * sizeof(float)));
    for (auto& part : product.inputs[0].parts)
      kg::TensorOf(part.tensor)->data =
          reinterpret_cast<void*>(allocate(ggml_nbytes(kg::TensorOf(part.tensor))));
    const auto scratch = allocate(needed);
    auto execution = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
    const auto stream = Checked(execution->CreateStream());
    auto launch = (*source)->Launch(
        0, *execution, stream,
        {.base = allocate((*source)->persistent_bytes()), .bytes = (*source)->persistent_bytes()});
    ASSERT_TRUE(launch);
    auto bound = (*call)->Bind(*implementation, **launch, {.base = scratch, .bytes = needed});
    ASSERT_TRUE(bound) << llmp::test_support::Failed(bound)->detail;
    // Capturable before any run (XM3c): the lock area's deferred zeroing is
    // queued by the first eager run or before the first replay, never recorded.
    EXPECT_TRUE((*call)->capturable(**launch));
    {
      const auto first = Checked(execution->Submission(stream));
      const auto ran = (*bound)->Run(first);
      ASSERT_TRUE(ran) << ran.error().detail;
    }
    EXPECT_TRUE((*call)->capturable(**launch));
    EXPECT_FALSE((*call)->Bind(*implementation, **launch, {.base = scratch, .bytes = needed - 1}));
    EXPECT_FALSE((*call)->Bind(*implementation, **launch, {.base = input, .bytes = needed}));
    for (const auto& part : product.inputs[0].parts) {
      auto* tensor = kg::TensorOf(part.tensor);
      void* saved = tensor->data;
      tensor->data = reinterpret_cast<void*>(scratch);
      EXPECT_FALSE((*call)->Bind(*implementation, **launch, {.base = scratch, .bytes = needed}));
      tensor->data = saved;
    }
    kg::TensorOf(product.inputs[1].tensor)->nb[0] += 4;
    EXPECT_FALSE((*call)->Bind(*implementation, **launch, {.base = scratch, .bytes = needed}));
    kg::TensorOf(product.inputs[1].tensor)->nb[0] -= 4;
    // Bind performs no operand work; retire the source's borrowed submission
    // and live context before releasing its actual buffers and provider stream.
    const auto native = Checked(execution->Submission(stream));
    const auto fence = Checked(execution->Record(stream));
    ASSERT_EQ(cudaStreamSynchronize(static_cast<cudaStream_t>(native.handle)), cudaSuccess);
    EXPECT_EQ(Checked(execution->Query(fence)), llmp::providers::FenceState::kComplete);
    EXPECT_TRUE(execution->Release(fence));
    bound->reset();
    launch->reset();
    EXPECT_TRUE(execution->DestroyStream(stream));
  }
}

TEST(Exl3SelectedTest, BiasCandidatesRequireTheSamePackedGeometryAsLowering) {
  namespace execution = llmp::execution;
  auto source = ex::SelectedSource(ex::FrozenCache::k40G);
  ASSERT_TRUE(source);
  const auto declarations = (*source)->Implementations();
  const auto bias =
      std::ranges::find(declarations, "exl3.pinned.40g.bias_add", &execution::Implementation::name);
  ASSERT_NE(bias, declarations.end());
  auto registry = Checked(execution::Registry::Create(declarations));
  auto arena = Checked(kg::TensorArena::Create(4));
  const auto dense = [&](std::uint64_t rows) {
    kg::SelectedOperand value;
    value.desc.format = ir::Dense(Encoding::kF16, ir::ShapeOf({64, rows}));
    value.desc.nb = ir::NaturalStrides(value.desc.format);
    value.tensor = kg::Ref(
        ggml_new_tensor_2d(arena.context(), GGML_TYPE_F16, 64, static_cast<std::int64_t>(rows)));
    return value;
  };
  std::array inputs{dense(7), dense(1)};
  auto output = dense(7);
  const std::array descriptors{&inputs[0], &inputs[1], &output};
  std::array<execution::OperandFormat, 3> operands{};
  for (std::size_t index = 0; index < operands.size(); ++index) {
    operands[index] = {
        .operand = index == 2 ? execution::kOutputOperand : static_cast<std::uint8_t>(index),
        .encoding = Encoding::kF16,
        .layout = fmt::Layout::kDense,
        .ne = descriptors[index]->desc.shape().ne,
        .memory = execution::OperandMemory{.nb = descriptors[index]->desc.nb}};
  }
  ir::Node node;
  node.key = ir::Primitive(ir::Op::kAdd);
  node.nsrc = 2;
  node.nout = 1;
  execution::CapabilityQuery query{.op = node.key,
                                   .operands = operands,
                                   .arch = 121,
                                   .features = execution::FeaturesForArch(121)};
  ASSERT_EQ(execution::Candidates(registry, query).size(), 1U);
  ASSERT_TRUE((*source)->Lower(*bias, node, inputs, output));
  for (std::size_t index = 0; index < descriptors.size(); ++index) {
    for (std::size_t dimension = 0; dimension < 4; ++dimension) {
      SCOPED_TRACE(std::format("operand{} stride{}", index, dimension));
      auto& desc = descriptors[index]->desc;
      const auto packed = desc.nb;
      desc.nb[dimension] += 2;
      operands[index].memory->nb = desc.nb;
      // A singleton axis never advances the address. Its stride is not a
      // physical packing requirement; every live axis remains exact.
      const bool observable = desc.ne(dimension) > 1;
      EXPECT_EQ(execution::Candidates(registry, query).empty(), observable);
      EXPECT_EQ((*source)->Lower(*bias, node, inputs, output).has_value(), !observable);
      desc.nb = packed;
      operands[index].memory->nb = packed;
    }
  }
}

TEST(Exl3SelectedTest, UncapturedComponentSelectionIsExplicitAndKeyed) {
  if (!ex::CompiledForDevice(121) || !kg::CompiledFor(121))
    GTEST_SKIP()
        << "plans for sm_121; this build has no sm_121 code (narrow LLMP_CUDA_ARCHITECTURES)";
  namespace co = llmp::components;
  namespace sp = llmp::spec;
  namespace pl = llmp::planner;
  namespace en = llmp::engine;
  auto native = ex::SelectedSource(ex::FrozenCache::k40G);
  ASSERT_TRUE(native.has_value());
  auto declarations = kg::Implementations();
  for (auto& implementation : (*native)->Implementations())
    declarations.push_back(std::move(implementation));
  auto registry = llmp::execution::Registry::Create(std::move(declarations));
  ASSERT_TRUE(registry.has_value());
  const auto source = Source(true);
  const auto& mapping = sp::mappings::Qwen2Mapping();
  const auto values = fam::Qwen2Values(fam::Qwen25Instruct05BExl3());
  ASSERT_TRUE(values.has_value());
  const auto spec = sp::Synthesize(mapping, source, *values);
  ASSERT_TRUE(spec.has_value());
  const auto state = co::StageLayout(*spec, 0, 512, 145);
  ASSERT_TRUE(state.has_value());
  const pl::StepShape shape{
      .segments = {{.slot = 0, .rows = 145, .past = 0, .read_cells = 256, .outputs = 145}}};
  bool lowered = false;
  const llmp::kernels::StepBackend backend{
      .registry = &*registry,
      .device = {.device_class = "sm_121",
                 .arch = 121,
                 .features = llmp::execution::FeaturesForArch(121),
                 .tuned = (*native)->Tuning(121)},
      .written = &kg::WrittenBytes,
      .within = &kg::WithinRoot,
      .lower = [&](const llmp::kernels::LowerInput&)
          -> std::expected<std::unique_ptr<llmp::kernels::StepProgram>, std::string> {
        lowered = true;
        return std::unexpected("selection reached diagnostic lowering");
      }};
  const auto create = [&](bool require_capture) {
    return en::ComponentStepSource::Create(
        {.spec = &*spec,
         .bindings = {.tensors = source.tensors, .state = &*state},
         .bound_digest = spec->Digest(),
         .mapping = &mapping,
         .values = *values,
         .slots = 1,
         .backend = backend,
         .require_capture = require_capture});
  };
  auto captured = create(true);
  auto uncaptured = create(false);
  ASSERT_TRUE(captured.has_value());
  ASSERT_TRUE(uncaptured.has_value());
  EXPECT_NE((*captured)->ShapeParameters(shape), (*uncaptured)->ShapeParameters(shape));
  EXPECT_FALSE((*captured)->Build(shape, {}));
  EXPECT_FALSE(lowered);
  const auto result = (*uncaptured)->Build(shape, {});
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error(), "selection reached diagnostic lowering");
  EXPECT_TRUE(lowered);
}

// These complete logical problems are the unique shape/rate/output tuples
// in backend-proof-p3/results.json's authenticated approved fixture inventory.
TEST(Exl3SelectedTest, AllProfilesCoverPackedPairsGemvAndReconstructionBoundaries) {
  struct Problem {
    int k, n, bits;
    Encoding output;
  };
  const std::array problems40{
      Problem{896, 896, 4, Encoding::kF16},  Problem{896, 128, 4, Encoding::kF16},
      Problem{896, 896, 4, Encoding::kF32},  Problem{896, 4864, 4, Encoding::kF32},
      Problem{4864, 896, 4, Encoding::kF32}, Problem{896, 151936, 8, Encoding::kF16}};
  const std::array problems45{
      Problem{896, 896, 5, Encoding::kF16},   Problem{896, 896, 6, Encoding::kF16},
      Problem{896, 128, 5, Encoding::kF16},   Problem{896, 128, 6, Encoding::kF16},
      Problem{896, 896, 5, Encoding::kF32},   Problem{896, 896, 6, Encoding::kF32},
      Problem{896, 4864, 4, Encoding::kF32},  Problem{896, 4864, 5, Encoding::kF32},
      Problem{4864, 896, 4, Encoding::kF32},  Problem{4864, 896, 5, Encoding::kF32},
      Problem{896, 151936, 8, Encoding::kF16}};
  ex::GemvCapacity capacity;
  for (auto& rate : capacity.blocks)
    for (auto& output : rate)
      for (auto& rows : output) rows = {96, 96};  // synthetic host control only
  for (const auto cache : {ex::FrozenCache::k40G, ex::FrozenCache::k45G, ex::FrozenCache::k40O,
                           ex::FrozenCache::k45O}) {
    const bool optimized = cache == ex::FrozenCache::k40O || cache == ex::FrozenCache::k45O;
    const bool forty = cache == ex::FrozenCache::k40G || cache == ex::FrozenCache::k40O;
    const std::string profile = forty ? (optimized ? "40o" : "40g") : (optimized ? "45o" : "45g");
    auto source = ex::SelectedSource(cache, optimized ? std::optional(capacity) : std::nullopt);
    ASSERT_TRUE(source.has_value());
    const auto declarations = (*source)->Implementations();
    const auto facts = (*source)->Tuning(121);
    const std::span<const Problem> problems =
        forty ? std::span<const Problem>(problems40) : std::span<const Problem>(problems45);
    for (const auto rows : {1, 7, 8, 9, 16, 32, 33, 144, 145, 1023, 1024}) {
      for (const auto problem : problems) {
        SCOPED_TRACE(std::format("{} rows={} k={} n={} bits={}", profile, rows, problem.k,
                                 problem.n, problem.bits));
        auto arena = kg::TensorArena::Create(16);
        ASSERT_TRUE(arena.has_value());
        auto a = Make(arena->context(), rows, problem.k, problem.n, problem.output, problem.bits);
        const bool paired = rows <= 32 && problem.n == 4864;
        const bool gemv = !paired && optimized && problem.bits == 4 && rows <= 8;
        const std::string name = "exl3.pinned." + profile + "." +
                                 (paired         ? "multi_linear.mgemm"
                                  : rows == 1024 ? "linear.reconstruct_fused"
                                  : rows > 144   ? "linear.reconstruct"
                                  : gemv         ? "linear.gemv"
                                                 : "linear.gemm");
        const auto implementation =
            std::ranges::find(declarations, name, &llmp::execution::Implementation::name);
        ASSERT_NE(implementation, declarations.end());
        EXPECT_TRUE(std::ranges::any_of(facts, [&](const auto& fact) {
          return fact.implementation == name && fact.rows == static_cast<unsigned>(rows) &&
                 fact.k == static_cast<unsigned>(problem.k) &&
                 fact.n == static_cast<unsigned>(problem.n) &&
                 fact.output_encoding == problem.output;
        }));
        if (!paired) {
          const auto call = (*source)->Lower(*implementation, a.node, a.inputs, a.output);
          ASSERT_TRUE(call.has_value()) << call.error().detail;
          continue;
        }
        auto b = Make(arena->context(), rows, problem.k, problem.n, problem.output, problem.bits);
        const std::array inputs{a.inputs[0], b.inputs[0], a.inputs[1]};
        const std::array outputs{a.output, b.output};
        a.node.key = ir::Fused(ir::FusedKind::kPreparedProducts);
        a.node.nsrc = 3;
        a.node.nout = 2;
        const auto call = (*source)->Lower(*implementation, a.node, inputs, outputs);
        ASSERT_TRUE(call.has_value()) << call.error().detail;
        const auto input_bytes =
            static_cast<std::uint64_t>(rows) * static_cast<unsigned>(problem.k) * 2;
        EXPECT_EQ((*call)->scratch_bytes(), 256 + 2 * ((input_bytes + 255) / 256 * 256));
        auto missing = inputs;
        missing[1].parts.pop_back();
        EXPECT_FALSE((*source)->Lower(*implementation, a.node, missing, outputs));
      }
    }
  }
}

TEST(Exl3SelectedTest, GenericSourceKeepsGemvAndBiasAdd) {
  if (!ex::CompiledForDevice(121))
    GTEST_SKIP()
        << "plans for sm_121; this build has no sm_121 code (narrow LLMP_CUDA_ARCHITECTURES)";
  ex::PackedCapacity capacity{.arch = 121, .sms = 48};
  for (auto* table : {&capacity.gemm, &capacity.multi}) {
    for (auto& output : *table) {
      for (auto& rate : output) {
        rate.fill(capacity.sms);
      }
    }
  }
  ex::GemvCapacity gemv_capacity{.arch = 121, .sms = 48};
  for (auto& rate : gemv_capacity.blocks) {
    for (auto& output : rate) {
      for (auto& rows : output) {
        rows.fill(gemv_capacity.sms);
      }
    }
  }
  auto generic_source =
      ex::SelectedSource(ex::FrozenCache::k40G, gemv_capacity, capacity, /*generic=*/true);
  ASSERT_TRUE(generic_source);
  const auto impls = (*generic_source)->Implementations();
  const auto has = [&](std::string_view name) {
    return std::ranges::any_of(impls, [&](const auto& i) { return i.name == name; });
  };
  EXPECT_TRUE(has("exl3.device.linear.gemm"));
  EXPECT_TRUE(has("exl3.device.multi_linear.mgemm"));
  EXPECT_TRUE(has("exl3.device.linear.gemv"));
  EXPECT_TRUE(has("exl3.device.bias_add"));
  // The GB10's unfused ranges (DevThresh: 896 x 896 weights from 64 to 128
  // rows; unmeasured sizes upstream's 145 to 1,023).
  EXPECT_TRUE(has("exl3.device.linear.reconstruct"));
  EXPECT_TRUE(has("exl3.device.linear.reconstruct_fused"));

  for (const auto& impl : impls) {
    std::string_view native_name = impl.name;
    if (native_name.ends_with(".f32_input")) native_name.remove_suffix(10);
    if (native_name.ends_with(".row_tiles")) {
      // The 32/48/64-row tile companions (D2), above the plain GEMM past 16 rows.
      EXPECT_EQ(impl.capability->priority, 3);
      EXPECT_FALSE(impl.capability->row_invariant);
      continue;
    }
    if (native_name == "exl3.device.linear.gemv") {
      EXPECT_EQ(impl.capability->priority, 2);
    } else if (native_name == "exl3.device.linear.gemm") {
      EXPECT_EQ(impl.capability->priority, 1);
    } else if (native_name == "exl3.device.linear.reconstruct" ||
               native_name == "exl3.device.linear.reconstruct_fused") {
      // Above the packed GEMM from the device's crossover (D2f-1,
      // DevThresh), below the pinned sources' reconstructions.
      EXPECT_EQ(impl.capability->priority, 3);
      EXPECT_FALSE(impl.capability->row_invariant);
    } else if (native_name == "exl3.device.moe.coop") {
      // The fused decode MoE (D2f-2): its k-split follows the slot count.
      EXPECT_EQ(impl.capability->priority, 1);
      EXPECT_FALSE(impl.capability->row_invariant);
      EXPECT_TRUE(impl.capability->capturable);
      EXPECT_EQ(impl.capability->shape.max_rows, 32U);
    } else if (native_name == "exl3.device.moe.matmul_id.grouped") {
      // The grouped prefill product (D2f-2b): above the per-pair product where
      // GroupedRouted puts it, not row-invariant, uncaptured (Runtime::capturable() == false).
      EXPECT_EQ(impl.capability->priority, 2);
      EXPECT_FALSE(impl.capability->row_invariant);
      EXPECT_FALSE(impl.capability->capturable);
      EXPECT_EQ(impl.capability->shape.min_rows, ex::kGroupedMinRows);
    } else if (native_name == "exl3.device.moe.fused") {
      // The fused prefill MoE (F8b): from 9 tokens, above the decode MoE's 8;
      // its row tiers follow the experts' row counts, uncaptured.
      EXPECT_EQ(impl.capability->priority, 3);
      EXPECT_FALSE(impl.capability->row_invariant);
      EXPECT_FALSE(impl.capability->capturable);
      EXPECT_EQ(impl.capability->shape.min_rows, 9U);
    } else if (native_name == "exl3.device.linear.mxfp8" ||
               native_name == "exl3.device.sibling2_linear.mxfp8" ||
               native_name == "exl3.device.sibling3_linear.mxfp8" ||
               native_name == "exl3.device.sibling4_linear.mxfp8") {
      // Dense EXL3 MXFP8 prefill (W75-Glue / W8-B): gated on kHwFp8 | kBlockScaledMma and
      // kMxfp8F32.
      EXPECT_EQ(impl.capability->priority, 6);
      EXPECT_FALSE(impl.capability->row_invariant);
      EXPECT_FALSE(impl.capability->capturable);
      EXPECT_EQ(impl.capability->shape.min_rows, 128U);
      EXPECT_EQ(impl.capability->device.needs,
                llmp::execution::kHwFp8 | llmp::execution::kBlockScaledMma);
    } else if (native_name == "exl3.device.sibling2_linear.mgemm" ||
               native_name == "exl3.device.sibling3_linear.mgemm") {
      // Column-sliced decode multi-GEMM for 2 or 3 sibling projections.
      EXPECT_EQ(impl.capability->priority, 2);
      EXPECT_TRUE(impl.capability->row_invariant);
      EXPECT_TRUE(impl.capability->capturable);
      EXPECT_EQ(impl.capability->shape.max_rows, 32U);
    } else {
      EXPECT_EQ(impl.capability->priority, 0);
    }
    if (native_name == "exl3.device.moe.matmul_id") {
      EXPECT_TRUE(impl.capability->capturable);
    }
    if (native_name == "exl3.device.linear.gemv" || native_name == "exl3.device.linear.gemm" ||
        native_name == "exl3.device.linear.reconstruct" ||
        native_name == "exl3.device.linear.reconstruct_fused") {
      EXPECT_FALSE(impl.capability->needs_tuning);
    }
  }
  EXPECT_FALSE((*generic_source)->Tuning(121).empty());
  EXPECT_FALSE(ex::SelectedSource(ex::FrozenCache::k40G, std::nullopt, std::nullopt, true));

  namespace execution = llmp::execution;
  auto arena = Checked(kg::TensorArena::Create(16));
  auto product = Make(arena.context(), 1, 896, 896, Encoding::kF16, 4);
  const auto operand = [](std::uint8_t index, const kg::SelectedOperand& value) {
    const auto& f = value.desc.format;
    return execution::OperandFormat{
        .operand = index,
        .encoding = f.encoding,
        .layout = f.layout,
        .params = f.params,
        .ne = {value.desc.ne(0), value.desc.ne(1), value.desc.ne(2), value.desc.ne(3)}};
  };
  std::array operands{operand(0, product.inputs[0]), operand(1, product.inputs[1]),
                      operand(execution::kOutputOperand, product.output)};
  auto registry = execution::Registry::Create(impls);
  ASSERT_TRUE(registry.has_value());
  execution::CapabilityQuery query{.op = product.node.key,
                                   .operands = operands,
                                   .rows = 1,
                                   .k = 896,
                                   .n = 896,
                                   .arch = 121,
                                   .features = execution::FeaturesForArch(121)};
  const auto candidates = execution::Candidates(*registry, query);
  ASSERT_GE(candidates.size(), 2U);
  EXPECT_EQ(registry->at(candidates[0]).name, "exl3.device.linear.gemv");
  EXPECT_EQ(registry->at(candidates[1]).name, "exl3.device.linear.gemm");

  auto product_200 = Make(arena.context(), 200, 896, 896, Encoding::kF16, 4);
  std::array operands_200{operand(0, product_200.inputs[0]), operand(1, product_200.inputs[1]),
                          operand(execution::kOutputOperand, product_200.output)};
  execution::CapabilityQuery query_200{.op = product_200.node.key,
                                       .operands = operands_200,
                                       .rows = 200,
                                       .k = 896,
                                       .n = 896,
                                       .arch = 121,
                                       .features = execution::FeaturesForArch(121)};
  const auto candidates_200 = execution::Candidates(*registry, query_200);
  ASSERT_GE(candidates_200.size(), 2U);
  EXPECT_EQ(registry->at(candidates_200[0]).name, "exl3.device.linear.reconstruct_fused");
  EXPECT_EQ(registry->at(candidates_200[1]).name, "exl3.device.linear.gemm.row_tiles");

  // From the GB10's crossover for a 896 x 896 weight (64 rows, DevThresh) the
  // unfused reconstruction leads, the fused one from 129; below it the packed
  // paths stay.
  for (const auto& [rows, first] : {std::pair{63, "exl3.device.linear.gemm.row_tiles"},
                                    std::pair{64, "exl3.device.linear.reconstruct"},
                                    std::pair{128, "exl3.device.linear.reconstruct"},
                                    std::pair{129, "exl3.device.linear.reconstruct_fused"},
                                    std::pair{192, "exl3.device.linear.reconstruct_fused"},
                                    std::pair{1024, "exl3.device.linear.reconstruct_fused"},
                                    std::pair{4096, "exl3.device.linear.reconstruct_fused"}}) {
    SCOPED_TRACE(rows);
    auto local = Checked(kg::TensorArena::Create(16));
    auto at = Make(local.context(), rows, 896, 896, Encoding::kF16, 4);
    std::array at_operands{operand(0, at.inputs[0]), operand(1, at.inputs[1]),
                           operand(execution::kOutputOperand, at.output)};
    execution::CapabilityQuery at_query{.op = at.node.key,
                                        .operands = at_operands,
                                        .rows = static_cast<std::uint64_t>(rows),
                                        .k = 896,
                                        .n = 896,
                                        .arch = 121,
                                        .features = execution::FeaturesForArch(121)};
    const auto ranked = execution::Candidates(*registry, at_query);
    ASSERT_FALSE(ranked.empty());
    EXPECT_EQ(registry->at(ranked[0]).name, first);
    // A D-092 verify plan keeps the row-invariant packed GEMM (to 128 rows).
    at_query.row_invariant = true;
    const auto invariant = execution::Candidates(*registry, at_query);
    if (rows > 128) {
      EXPECT_TRUE(invariant.empty());  // the packed GEMM's row-invariant limit (AcceptsLinear)
    } else {
      ASSERT_FALSE(invariant.empty());
      EXPECT_EQ(registry->at(invariant[0]).name, "exl3.device.linear.gemm");
    }
  }

  const auto plan = ex::DefaultMultiGemmPlan(llmp::format::Codebook::kMcg, capacity, 1, 2048, 6144,
                                             4, ex::Output::kF32);
  ASSERT_TRUE(plan);
  EXPECT_GE(plan->concurrency, 1);
  EXPECT_LE(plan->concurrency, 2);
}

// XM3b: the dense decode calls (GEMM, GEMV, multi-GEMM, bias, and the F32
// input companion) record into a CUDA graph after one eager run, and every
// replay reproduces the eager bytes exactly (same kernels, same inputs) and
// leaves the cooperative kernels' shared lock area zeroed. The lock area
// starts as 0xFF so the first owned run's deferred zeroing is exercised too.
class DeviceBuffers {
 public:
  DeviceBuffers() = default;
  DeviceBuffers(const DeviceBuffers&) = delete;
  DeviceBuffers& operator=(const DeviceBuffers&) = delete;
  ~DeviceBuffers() {
    for (void* pointer : pointers_) EXPECT_EQ(cudaFree(pointer), cudaSuccess);
  }
  std::uint64_t Take(std::uint64_t bytes, int fill = 0) {
    void* pointer = nullptr;
    EXPECT_EQ(cudaMalloc(&pointer, bytes), cudaSuccess);
    EXPECT_EQ(cudaMemset(pointer, fill, bytes), cudaSuccess);
    // cudaMemset is asynchronous to the host and queued on the legacy
    // stream, which never orders against the provider's non-blocking
    // streams: without this wait a 0xFF lock fill can land after the
    // launch context's zeroing, and the GEMM's split-K barrier then spins
    // forever on a slot that never reads its stage (RE-089; seen when
    // another process's GPU work delayed the fill).
    EXPECT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    pointers_.push_back(pointer);
    return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(pointer));
  }
  std::uint64_t Upload(const std::vector<std::uint8_t>& bytes) {
    const auto address = Take(bytes.size());
    EXPECT_EQ(cudaMemcpy(reinterpret_cast<void*>(address), bytes.data(), bytes.size(),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    // A pageable upload may return before its DMA lands; the kernels read
    // it from a non-blocking stream.
    EXPECT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    return address;
  }

 private:
  std::vector<void*> pointers_;
};

std::vector<std::uint8_t> Pseudo(std::uint64_t bytes, std::uint32_t seed) {
  std::vector<std::uint8_t> result(bytes);
  std::uint32_t state = seed * 2654435761U + 1U;
  for (auto& byte : result) {
    state = state * 1664525U + 1013904223U;
    byte = static_cast<std::uint8_t>(state >> 24);
  }
  return result;
}
// Small exact F16 values (+-0.5, +-0.25, +-1) or F32 equivalents.
std::vector<std::uint8_t> SmallValues(std::uint64_t elements, bool f32, std::uint32_t seed) {
  static constexpr std::array<std::uint16_t, 6> kHalf{0x3800, 0xB800, 0x3400,
                                                      0xB400, 0x3C00, 0xBC00};
  static constexpr std::array<float, 6> kFloat{0.5F, -0.5F, 0.25F, -0.25F, 1.0F, -1.0F};
  const auto noise = Pseudo(elements, seed);
  std::vector<std::uint8_t> result(elements * (f32 ? 4 : 2));
  for (std::uint64_t i = 0; i < elements; ++i) {
    const std::size_t pick = noise[i] % 6U;
    if (f32) {
      std::memcpy(&result[i * 4], &kFloat[pick], 4);
    } else {
      std::memcpy(&result[i * 2], &kHalf[pick], 2);
    }
  }
  return result;
}

void UploadWeight(DeviceBuffers& buffers, Product& product, std::size_t operand,
                  std::uint32_t seed) {
  for (auto& part : product.inputs[operand].parts) {
    auto* tensor = kg::TensorOf(part.tensor);
    const auto bytes = ggml_nbytes(tensor);
    std::vector<std::uint8_t> host(bytes);
    if (part.role == fmt::PartRole::kCodes) {
      host = Pseudo(bytes, seed);
    } else if (part.role == fmt::PartRole::kInputSigns ||
               part.role == fmt::PartRole::kOutputSigns) {
      host = SmallValues(bytes / 2, false, seed + 7);
      for (std::uint64_t i = 0; i + 1 < bytes; i += 2) {  // signs: exactly +-1
        const std::uint16_t one = (host[i] & 1U) ? 0xBC00 : 0x3C00;
        std::memcpy(&host[i], &one, 2);
      }
    }
    tensor->data = reinterpret_cast<void*>(buffers.Upload(host));
  }
}

void CheckBatchedGroupProducts(unsigned rows, int bits, std::string_view implementation) {
  const auto packed = Checked(ex::QueryPackedCapacity(0));
  const auto gemv = Checked(ex::QueryGemvCapacity(0));
  const auto source = Checked(ex::SelectedSource(ex::FrozenCache::k40G, gemv, packed, true));
  const auto declarations = source->Implementations();
  auto execution = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Checked(execution->CreateStream());
  const auto native = Checked(execution->Submission(stream));
  DeviceBuffers buffers;
  const auto persistent = source->persistent_bytes();
  auto launch = Checked(source->Launch(0, *execution, stream,
                                       {.base = buffers.Take(persistent), .bytes = persistent}));
  constexpr unsigned k = 256, n = 128, groups = 8;
  auto arena = Checked(kg::TensorArena::Create(512));
  auto* ctx = arena.context();
  auto full = Make(ctx, static_cast<int>(rows), k, n, Encoding::kF32, bits);
  for (auto& part : full.inputs[0].parts)
    part.tensor = kg::Ref(
        ggml_new_tensor_2d(ctx, GGML_TYPE_I8, ggml_nelements(kg::TensorOf(part.tensor)), groups));
  UploadWeight(buffers, full, 0, 39);
  const auto x = buffers.Upload(SmallValues(groups * rows * k, true, 13));
  const auto impl =
      std::ranges::find(declarations, implementation, &llmp::execution::Implementation::name);
  ASSERT_NE(impl, declarations.end());
  std::vector<float> reference(groups * rows * n);
  // Independent calls, full batches and partial four-head groups
  // share a handle to catch descriptor cache collisions between batch counts.
  for (unsigned batch : {1U, 3U, 4U, 5U, 6U, 8U}) {
    if (rows > 4 && groups % batch != 0) continue;
    for (unsigned first = 0; first + batch <= groups; first += batch) {
      auto product = Make(ctx, static_cast<int>(rows), k, n, Encoding::kF32, bits);
      auto& weight = product.inputs[0];
      if (batch > 1) weight.desc.format.shape = ir::ShapeOf({k, n, batch});
      for (std::size_t j = 0; j < weight.parts.size(); ++j) {
        const auto* all = kg::TensorOf(full.inputs[0].parts[j].tensor);
        auto* part = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, all->ne[0], batch);
        part->data = static_cast<std::byte*>(all->data) + first * all->nb[1];
        weight.parts[j].tensor = kg::Ref(part);
      }
      weight.tensor = weight.parts[0].tensor;
      const auto dense = [&](kg::SelectedOperand& operand, unsigned width, std::uint64_t address) {
        operand.desc.format = ir::Dense(Encoding::kF32, ir::ShapeOf({width, rows, batch}));
        operand.desc.nb = ir::NaturalStrides(operand.desc.format);
        auto* tensor = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, rows, batch);
        tensor->data = reinterpret_cast<void*>(address);
        operand.tensor = kg::Ref(tensor);
      };
      dense(product.inputs[1], k, x + first * rows * k * sizeof(float));
      const auto bytes = batch * rows * n * sizeof(float);
      const auto y = buffers.Take(bytes);
      dense(product.output, n, y);
      auto call = source->Lower(*impl, product.node, product.inputs, std::span(&product.output, 1));
      ASSERT_TRUE(call) << call.error().detail;
      const auto size = (*call)->scratch_bytes();
      auto bound = (*call)->Bind(*impl, *launch, {.base = buffers.Take(size), .bytes = size});
      ASSERT_TRUE(bound) << bound.error().detail;
      auto ran = (*bound)->Run(native);
      ASSERT_TRUE(ran) << ran.error().detail;
      ASSERT_EQ(cudaStreamSynchronize(static_cast<cudaStream_t>(native.handle)), cudaSuccess);
      if (rows <= 4 && batch > 1) {
        // One GEMV per group of four heads, with a shared rotation
        // launch for multirow products. No separate input conversion.
        auto* cuda_stream = static_cast<cudaStream_t>(native.handle);
        ASSERT_EQ(cudaStreamBeginCapture(cuda_stream, cudaStreamCaptureModeRelaxed), cudaSuccess);
        const auto captured = (*bound)->Run(native);
        cudaGraph_t graph = nullptr;
        ASSERT_EQ(cudaStreamEndCapture(cuda_stream, &graph), cudaSuccess);
        ASSERT_TRUE(captured) << captured.error().detail;
        std::size_t nodes = 0;
        ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &nodes), cudaSuccess);
        EXPECT_EQ(nodes, ((batch + 3) / 4) * (rows == 1 ? 1U : 2U));
        ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
      }
      std::vector<float> values(batch * rows * n);
      ASSERT_EQ(
          cudaMemcpy(values.data(), reinterpret_cast<void*>(y), bytes, cudaMemcpyDeviceToHost),
          cudaSuccess);
      auto start = reference.begin() + first * rows * n;
      if (batch == 1)
        std::ranges::copy(values, start);
      else
        for (float value : values) {
          const float expected = *start++;
          EXPECT_NEAR(value, expected, 1e-5F * (1.0F + std::abs(expected)));
        }
    }
  }
  EXPECT_TRUE(std::ranges::any_of(reference, [](float v) { return v != 0; }));
  const auto fence = Checked(execution->Record(stream));
  ASSERT_EQ(cudaStreamSynchronize(static_cast<cudaStream_t>(native.handle)), cudaSuccess);
  EXPECT_EQ(Checked(execution->Query(fence)), llmp::providers::FenceState::kComplete);
  EXPECT_TRUE(execution->Release(fence));
  launch.reset();
  EXPECT_TRUE(execution->DestroyStream(stream));
}

TEST(Exl3SelectedTest, BatchedReconstructionMatchesIndependentGroupProducts) {
  CheckBatchedGroupProducts(1024, 4, "exl3.device.linear.reconstruct_fused.f32_input");
}

TEST(Exl3SelectedTest, BatchedDecodeMatchesIndependentGroupProducts) {
  for (unsigned rows : {1U, 2U, 4U})
    for (int bits : {5, 6, 8})
      CheckBatchedGroupProducts(rows, bits, "exl3.device.linear.gemm.f32_input");
}

struct ReplayCase {
  std::string implementation;
  ir::Node node;
  std::vector<kg::SelectedOperand> inputs;
  std::vector<kg::SelectedOperand> outputs;
  std::uint64_t output_bytes = 0;
  std::uint64_t output_address = 0;
  bool f32_output = false;
  std::size_t expected_nodes = 0;
};

// Eager first (the eager run owns the lock area's zeroing), or captured
// first (XM3c: a plan bound before any EXL3 run captures, the recording
// holds no zeroing, and BeforeReplay queues it before the first replay).
void CaptureAndReplayEqualsEager(const std::shared_ptr<const llmp::kernels::SelectedSource>& source,
                                 DeviceBuffers& buffers, ReplayCase& test, bool uses_locks,
                                 bool capture_first) {
  SCOPED_TRACE(capture_first ? "captured before any run" : "eager run first");
  const auto declarations = source->Implementations();
  const auto implementation =
      std::ranges::find(declarations, test.implementation, &llmp::execution::Implementation::name);
  ASSERT_NE(implementation, declarations.end()) << test.implementation;
  auto call = source->Lower(*implementation, test.node, test.inputs, test.outputs);
  ASSERT_TRUE(call) << llmp::test_support::Failed(call)->detail;
  auto execution = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Checked(execution->CreateStream());
  const auto persistent = source->persistent_bytes();
  const auto locks = buffers.Take(persistent, 0xFF);
  auto launch = source->Launch(0, *execution, stream, {.base = locks, .bytes = persistent});
  ASSERT_TRUE(launch);
  const auto needed = (*call)->scratch_bytes();
  const auto scratch = needed == 0 ? 0 : buffers.Take(needed);
  auto bound = (*call)->Bind(*implementation, **launch, {.base = scratch, .bytes = needed});
  ASSERT_TRUE(bound) << llmp::test_support::Failed(bound)->detail;
  const auto native = Checked(execution->Submission(stream));
  const auto cuda_stream = static_cast<cudaStream_t>(native.handle);
  const auto download = [&](std::uint64_t address, std::uint64_t bytes) {
    std::vector<std::uint8_t> host(bytes);
    EXPECT_EQ(cudaMemcpy(host.data(), reinterpret_cast<const void*>(address), bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    return host;
  };
  // Tile locks [0..MAX_TILES_C), barrier counters (even words in
  // [BARRIER_LOCKS_OFFSET..MOE_SCHED_OFFSET)), and MoE scheduler words must
  // all be 0 after every run; persistent group_barrier sense words (odd words
  // in [BARRIER_LOCKS_OFFSET..MOE_SCHED_OFFSET)) toggle 0 <-> 1 across runs
  // when a kernel executes an odd number of group_barrier calls (patch 0014).
  // The v1.7.0 partial-sum slot buffer starting at EXL3_SLOT_OFFSET is scratch
  // written during TILESIZE_M==16 reductions and not required to be zeroed.
  const auto locks_zero = [&] {
    constexpr std::size_t kMaxTilesC = 1024U * 1024U;
    constexpr std::size_t kMaxBarriers = 1024U;
    constexpr std::size_t kBarrierEnd = kMaxTilesC + (2U * kMaxBarriers);
    constexpr std::size_t kSlotOffsetWords = 1050692U;
    const auto host = download(locks, kSlotOffsetWords * sizeof(std::uint32_t));
    for (std::size_t i = 0; i < kSlotOffsetWords; ++i) {
      std::uint32_t word = 0;
      std::memcpy(&word, host.data() + (i * sizeof(std::uint32_t)), sizeof(word));
      const bool is_sense = i >= kMaxTilesC && i < kBarrierEnd && ((i - kMaxTilesC) & 1U) == 1U;
      if (is_sense ? (word > 1U) : (word != 0U)) return false;
    }
    return true;
  };
  const auto sentinel = std::vector<std::uint8_t>(test.output_bytes, 0xFF);
  const auto run_eager = [&] {
    ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(test.output_address), 0xFF, test.output_bytes,
                              cuda_stream),
              cudaSuccess);
    const auto ran = (*bound)->Run(native);
    ASSERT_TRUE(ran) << ran.error().detail;
    ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
    if (uses_locks) EXPECT_TRUE(locks_zero()) << "lock area not zero after the eager run";
  };
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  const auto capture = [&] {
    ASSERT_EQ(cudaStreamBeginCapture(cuda_stream, cudaStreamCaptureModeRelaxed), cudaSuccess);
    const auto captured = (*bound)->Run(native);
    // Refused inside a capture: the zeroing is never recorded.
    const auto inside = (*launch)->BeforeReplay();
    ASSERT_EQ(cudaStreamEndCapture(cuda_stream, &graph), cudaSuccess);
    ASSERT_TRUE(captured) << captured.error().detail;
    ASSERT_NE(graph, nullptr);
    if (capture_first) EXPECT_FALSE(inside) << "BeforeReplay queued work into a capture";
    std::size_t count = 0;
    ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &count), cudaSuccess);
    if (test.expected_nodes != 0) {
      EXPECT_EQ(count, test.expected_nodes)
          << test.implementation << " recorded unexpected graph node count";
    }
    std::vector<cudaGraphNode_t> nodes(count);
    ASSERT_EQ(cudaGraphGetNodes(graph, nodes.data(), &count), cudaSuccess);
    for (cudaGraphNode_t node : nodes) {
      cudaGraphNodeType type{};
      ASSERT_EQ(cudaGraphNodeGetType(node, &type), cudaSuccess);
      EXPECT_EQ(type, cudaGraphNodeTypeKernel) << "a recording holds a non-kernel node";
    }
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), cudaSuccess);
  };
  const auto replay = [&] {
    ASSERT_TRUE((*launch)->BeforeReplay());
    ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(test.output_address), 0xFF, test.output_bytes,
                              cuda_stream),
              cudaSuccess);
    ASSERT_EQ(cudaGraphLaunch(exec, cuda_stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
    if (uses_locks) EXPECT_TRUE(locks_zero()) << "lock area not zero after the replay";
  };

  // The driver-thread contract: another thread is never told a call captures.
  bool elsewhere = true;
  std::thread([&] { elsewhere = (*call)->capturable(**launch); }).join();
  EXPECT_FALSE(elsewhere);
  // Capturable before the first owned run: the deferred zeroing is no reason
  // to refuse (XM3c).
  EXPECT_TRUE((*call)->capturable(**launch));
  std::vector<std::uint8_t> eager;
  if (capture_first) {
    capture();
    if (::testing::Test::HasFatalFailure()) return;
    if (uses_locks) EXPECT_FALSE(locks_zero()) << "a capture zeroed the lock area";
    replay();
    if (::testing::Test::HasFatalFailure()) return;
    const auto first = download(test.output_address, test.output_bytes);
    run_eager();
    if (::testing::Test::HasFatalFailure()) return;
    eager = download(test.output_address, test.output_bytes);
    EXPECT_TRUE(first == eager) << "the first replay differs from the eager run";
  } else {
    run_eager();
    if (::testing::Test::HasFatalFailure()) return;
    eager = download(test.output_address, test.output_bytes);
    EXPECT_TRUE((*call)->capturable(**launch));
    capture();
    if (::testing::Test::HasFatalFailure()) return;
  }
  if (test.f32_output) {
    for (std::uint64_t i = 0; i + 3 < eager.size(); i += 4) {
      float value = 0;
      std::memcpy(&value, &eager[i], 4);
      ASSERT_TRUE(std::isfinite(value)) << "non-finite eager output at " << i / 4;
    }
  }
  ASSERT_NE(eager, sentinel);
  for (int round = 0; round < 4; ++round) {
    SCOPED_TRACE(std::format("{} replay {}", test.implementation, round));
    replay();
    if (::testing::Test::HasFatalFailure()) return;
    EXPECT_TRUE(download(test.output_address, test.output_bytes) == eager);
  }
  EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
  EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  const auto fence = Checked(execution->Record(stream));
  ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
  EXPECT_EQ(Checked(execution->Query(fence)), llmp::providers::FenceState::kComplete);
  EXPECT_TRUE(execution->Release(fence));
  bound->reset();
  launch->reset();
  EXPECT_TRUE(execution->DestroyStream(stream));
}

TEST(Exl3SelectedTest, CapturedDecodeCallsReplayEqualToEagerAndLeaveTheLockAreaZero) {
  auto packed = ex::QueryPackedCapacity(0);
  auto gemv = ex::QueryGemvCapacity(0);
  ASSERT_TRUE(packed) << packed.error();
  ASSERT_TRUE(gemv) << gemv.error();
  auto created = ex::SelectedSource(ex::FrozenCache::k40G, *gemv, *packed, true);
  ASSERT_TRUE(created);
  const auto source = *created;
  constexpr int kK = 896, kN = 896;

  const auto linear = [&](DeviceBuffers& buffers, kg::TensorArena& arena, const char* name,
                          int rows, bool f32_input, Encoding output) {
    auto product = Make(arena.context(), rows, kK, kN, output, 4);
    if (f32_input) {
      product.inputs[1].desc.format.encoding = Encoding::kF32;
      product.inputs[1].desc.nb = ir::NaturalStrides(product.inputs[1].desc.format);
      product.inputs[1].tensor =
          kg::Ref(ggml_new_tensor_2d(arena.context(), GGML_TYPE_F32, kK, rows));
    }
    UploadWeight(buffers, product, 0, 11);
    kg::TensorOf(product.inputs[1].tensor)->data = reinterpret_cast<void*>(
        buffers.Upload(SmallValues(static_cast<std::uint64_t>(rows) * kK, f32_input, 3)));
    const std::uint64_t bytes =
        static_cast<std::uint64_t>(rows) * kN * (output == Encoding::kF32 ? 4U : 2U);
    const auto address = buffers.Take(bytes);
    kg::TensorOf(product.output.tensor)->data = reinterpret_cast<void*>(address);
    ReplayCase test{.implementation = name,
                    .node = product.node,
                    .inputs = {product.inputs[0], product.inputs[1]},
                    .outputs = {product.output},
                    .output_bytes = bytes,
                    .output_address = address,
                    .f32_output = output == Encoding::kF32};
    return test;
  };

  for (const bool capture_first : {false, true}) {
    for (const auto& [name, rows, f32_input, output, label] :
         {std::tuple{"exl3.device.linear.gemm", 2, false, Encoding::kF32, "GEMM F32 out"},
          std::tuple{"exl3.device.linear.gemm", 3, false, Encoding::kF16, "GEMM F16 out"},
          std::tuple{"exl3.device.linear.gemm.f32_input", 2, true, Encoding::kF32,
                     "GEMM F32 companion"},
          std::tuple{"exl3.device.linear.gemv", 1, false, Encoding::kF32, "GEMV F32 out"},
          std::tuple{"exl3.device.linear.gemv", 1, false, Encoding::kF16, "GEMV F16 out"},
          std::tuple{"exl3.device.linear.gemv.f32_input", 1, true, Encoding::kF32,
                     "GEMV F32 companion"}}) {
      SCOPED_TRACE(label);
      DeviceBuffers buffers;
      auto arena = Checked(kg::TensorArena::Create(32));
      auto test = linear(buffers, arena, name, rows, f32_input, output);
      CaptureAndReplayEqualsEager(source, buffers, test, true, capture_first);
    }

    {
      SCOPED_TRACE("multi-GEMM");
      DeviceBuffers buffers;
      auto arena = Checked(kg::TensorArena::Create(32));
      constexpr int kRows = 2;
      auto first = Make(arena.context(), kRows, kK, kN, Encoding::kF32, 4);
      auto second = Make(arena.context(), kRows, kK, kN, Encoding::kF32, 4);
      UploadWeight(buffers, first, 0, 21);
      UploadWeight(buffers, second, 0, 22);
      kg::TensorOf(first.inputs[1].tensor)->data = reinterpret_cast<void*>(
          buffers.Upload(SmallValues(static_cast<std::uint64_t>(kRows) * kK, false, 5)));
      const std::uint64_t one = static_cast<std::uint64_t>(kRows) * kN * 4U;
      const auto address = buffers.Take(2 * one);
      kg::TensorOf(first.output.tensor)->data = reinterpret_cast<void*>(address);
      kg::TensorOf(second.output.tensor)->data = reinterpret_cast<void*>(address + one);
      ir::Node node;
      node.key = ir::Fused(ir::FusedKind::kPreparedProducts);
      node.nsrc = 3;
      node.nout = 2;
      ReplayCase test{.implementation = "exl3.device.multi_linear.mgemm",
                      .node = node,
                      .inputs = {first.inputs[0], second.inputs[0], first.inputs[1]},
                      .outputs = {first.output, second.output},
                      .output_bytes = 2 * one,
                      .output_address = address,
                      .f32_output = true,
                      .expected_nodes = 1};
      CaptureAndReplayEqualsEager(source, buffers, test, true, capture_first);
    }

    {
      SCOPED_TRACE("sibling3-GEMM");
      DeviceBuffers buffers;
      auto arena = Checked(kg::TensorArena::Create(48));
      constexpr int kRows = 4;
      constexpr int kN0 = 896, kN1 = 128, kN2 = 128;
      auto q = Make(arena.context(), kRows, kK, kN0, Encoding::kF32, 4);
      auto k = Make(arena.context(), kRows, kK, kN1, Encoding::kF32, 4);
      auto v = Make(arena.context(), kRows, kK, kN2, Encoding::kF32, 4);
      UploadWeight(buffers, q, 0, 31);
      UploadWeight(buffers, k, 0, 32);
      UploadWeight(buffers, v, 0, 33);
      kg::TensorOf(q.inputs[1].tensor)->data = reinterpret_cast<void*>(
          buffers.Upload(SmallValues(static_cast<std::uint64_t>(kRows) * kK, false, 6)));
      const std::uint64_t b0 = static_cast<std::uint64_t>(kRows) * kN0 * 4U;
      const std::uint64_t b1 = static_cast<std::uint64_t>(kRows) * kN1 * 4U;
      const std::uint64_t b2 = static_cast<std::uint64_t>(kRows) * kN2 * 4U;
      const auto address = buffers.Take(b0 + b1 + b2);
      kg::TensorOf(q.output.tensor)->data = reinterpret_cast<void*>(address);
      kg::TensorOf(k.output.tensor)->data = reinterpret_cast<void*>(address + b0);
      kg::TensorOf(v.output.tensor)->data = reinterpret_cast<void*>(address + b0 + b1);
      ir::Node node;
      node.key = ir::Fused(ir::FusedKind::kPreparedProducts);
      node.nsrc = 4;
      node.nout = 3;
      ReplayCase test{.implementation = "exl3.device.sibling3_linear.mgemm",
                      .node = node,
                      .inputs = {q.inputs[0], k.inputs[0], v.inputs[0], q.inputs[1]},
                      .outputs = {q.output, k.output, v.output},
                      .output_bytes = b0 + b1 + b2,
                      .output_address = address,
                      .f32_output = true,
                      .expected_nodes = 1};
      CaptureAndReplayEqualsEager(source, buffers, test, true, capture_first);
    }

    {
      SCOPED_TRACE("bias add");
      DeviceBuffers buffers;
      auto arena = Checked(kg::TensorArena::Create(8));
      constexpr int kRows = 5, kWidth = 128;
      const auto dense = [&](std::uint64_t rows) {
        kg::SelectedOperand value;
        value.desc.format = ir::Dense(Encoding::kF16, ir::ShapeOf({kWidth, rows}));
        value.desc.nb = ir::NaturalStrides(value.desc.format);
        value.tensor = kg::Ref(ggml_new_tensor_2d(arena.context(), GGML_TYPE_F16, kWidth,
                                                  static_cast<std::int64_t>(rows)));
        return value;
      };
      auto x = dense(kRows), bias = dense(1), out = dense(kRows);
      kg::TensorOf(x.tensor)->data = reinterpret_cast<void*>(
          buffers.Upload(SmallValues(static_cast<std::uint64_t>(kRows) * kWidth, false, 9)));
      kg::TensorOf(bias.tensor)->data =
          reinterpret_cast<void*>(buffers.Upload(SmallValues(kWidth, false, 10)));
      const std::uint64_t bytes = static_cast<std::uint64_t>(kRows) * kWidth * 2U;
      const auto address = buffers.Take(bytes);
      kg::TensorOf(out.tensor)->data = reinterpret_cast<void*>(address);
      ir::Node node;
      node.key = ir::Primitive(ir::Op::kAdd);
      node.nsrc = 2;
      node.nout = 1;
      ReplayCase test{.implementation = "exl3.device.bias_add",
                      .node = node,
                      .inputs = {x, bias},
                      .outputs = {out},
                      .output_bytes = bytes,
                      .output_address = address};
      // The bias add launches no cooperative kernel, but its first run still
      // owns the lock-area zeroing, which the replays must not disturb.
      CaptureAndReplayEqualsEager(source, buffers, test, true, capture_first);
    }
  }
}

// Persistent pointer-table slots are content-addressed and immutable for the
// lifetime of the SelectedLaunch (Runtime): destroying a Bound after capturing
// a CUDA graph and binding/running a different Bound on the same launch must
// not overwrite or alias the first graph's persistent slot.
TEST(Exl3SelectedTest, CapturedPersistentTablesSurviveBoundDestructionAndDifferentRebind) {
  auto packed = ex::QueryPackedCapacity(0);
  auto gemv = ex::QueryGemvCapacity(0);
  ASSERT_TRUE(packed) << packed.error();
  ASSERT_TRUE(gemv) << gemv.error();
  auto created = ex::SelectedSource(ex::FrozenCache::k40G, *gemv, *packed, true);
  ASSERT_TRUE(created);
  const auto source = *created;
  const auto declarations = source->Implementations();

  auto execution = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Checked(execution->CreateStream());
  const auto native = Checked(execution->Submission(stream));
  const auto cuda_stream = static_cast<cudaStream_t>(native.handle);

  DeviceBuffers buffers;
  const auto persistent = source->persistent_bytes();
  const auto locks = buffers.Take(persistent, 0xFF);
  auto launch = source->Launch(0, *execution, stream, {.base = locks, .bytes = persistent});
  ASSERT_TRUE(launch);

  const auto download = [&](std::uint64_t address, std::uint64_t bytes) {
    std::vector<std::uint8_t> host(bytes);
    EXPECT_EQ(cudaMemcpy(host.data(), reinterpret_cast<const void*>(address), bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    return host;
  };

  const auto verify_survives = [&](std::string_view impl_name, const ir::Node& node,
                                   std::span<const kg::SelectedOperand> inputs_a,
                                   std::span<const kg::SelectedOperand> outputs_a,
                                   std::uint64_t out_a_addr, std::uint64_t out_a_bytes,
                                   std::span<const kg::SelectedOperand> inputs_b,
                                   std::span<const kg::SelectedOperand> outputs_b) {
    SCOPED_TRACE(std::string(impl_name));
    const auto impl =
        std::ranges::find(declarations, impl_name, &llmp::execution::Implementation::name);
    ASSERT_NE(impl, declarations.end());

    auto call_a = source->Lower(*impl, node, inputs_a, outputs_a);
    ASSERT_TRUE(call_a) << llmp::test_support::Failed(call_a)->detail;
    const auto scratch_a = buffers.Take((*call_a)->scratch_bytes());
    auto bound_a =
        (*call_a)->Bind(*impl, **launch, {.base = scratch_a, .bytes = (*call_a)->scratch_bytes()});
    ASSERT_TRUE(bound_a) << llmp::test_support::Failed(bound_a)->detail;

    // Capture graph A before destroying bound_a.
    cudaGraph_t graph_a = nullptr;
    cudaGraphExec_t exec_a = nullptr;
    ASSERT_EQ(cudaStreamBeginCapture(cuda_stream, cudaStreamCaptureModeRelaxed), cudaSuccess);
    ASSERT_TRUE((*bound_a)->Run(native));
    ASSERT_EQ(cudaStreamEndCapture(cuda_stream, &graph_a), cudaSuccess);
    std::size_t node_count = 0;
    ASSERT_EQ(cudaGraphGetNodes(graph_a, nullptr, &node_count), cudaSuccess);
    EXPECT_EQ(node_count, 1U);
    ASSERT_EQ(cudaGraphInstantiate(&exec_a, graph_a, nullptr, nullptr, 0), cudaSuccess);

    // Run eager A as ground truth, then destroy bound_a.
    ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(out_a_addr), 0xFF, out_a_bytes, cuda_stream),
              cudaSuccess);
    ASSERT_TRUE((*bound_a)->Run(native));
    ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
    const auto eager_a = download(out_a_addr, out_a_bytes);
    bound_a->reset();

    // Bind and run a completely different call B on the same Runtime.
    auto call_b = source->Lower(*impl, node, inputs_b, outputs_b);
    ASSERT_TRUE(call_b) << llmp::test_support::Failed(call_b)->detail;
    const auto scratch_b = buffers.Take((*call_b)->scratch_bytes());
    auto bound_b =
        (*call_b)->Bind(*impl, **launch, {.base = scratch_b, .bytes = (*call_b)->scratch_bytes()});
    ASSERT_TRUE(bound_b) << llmp::test_support::Failed(bound_b)->detail;
    ASSERT_TRUE((*bound_b)->Run(native));
    ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);

    // Replaying graph A must still reproduce eager_a bit-for-bit.
    ASSERT_TRUE((*launch)->BeforeReplay());
    ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(out_a_addr), 0xFF, out_a_bytes, cuda_stream),
              cudaSuccess);
    ASSERT_EQ(cudaGraphLaunch(exec_a, cuda_stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
    EXPECT_EQ(download(out_a_addr, out_a_bytes), eager_a);

    EXPECT_EQ(cudaGraphExecDestroy(exec_a), cudaSuccess);
    EXPECT_EQ(cudaGraphDestroy(graph_a), cudaSuccess);
    bound_b->reset();
  };

  constexpr int kK = 896, kN = 896;
  // 1. Multi-GEMM case
  {
    auto arena = Checked(kg::TensorArena::Create(64));
    constexpr int kRows = 2;
    auto a1 = Make(arena.context(), kRows, kK, kN, Encoding::kF32, 4);
    auto a2 = Make(arena.context(), kRows, kK, kN, Encoding::kF32, 4);
    auto b1 = Make(arena.context(), kRows, kK, kN, Encoding::kF32, 4);
    auto b2 = Make(arena.context(), kRows, kK, kN, Encoding::kF32, 4);
    UploadWeight(buffers, a1, 0, 41);
    UploadWeight(buffers, a2, 0, 42);
    UploadWeight(buffers, b1, 0, 43);
    UploadWeight(buffers, b2, 0, 44);
    kg::TensorOf(a1.inputs[1].tensor)->data = reinterpret_cast<void*>(
        buffers.Upload(SmallValues(static_cast<std::uint64_t>(kRows) * kK, false, 11)));
    kg::TensorOf(b1.inputs[1].tensor)->data = reinterpret_cast<void*>(
        buffers.Upload(SmallValues(static_cast<std::uint64_t>(kRows) * kK, false, 12)));
    const std::uint64_t one = static_cast<std::uint64_t>(kRows) * kN * 4U;
    const auto out_a = buffers.Take(2 * one);
    const auto out_b = buffers.Take(2 * one);
    kg::TensorOf(a1.output.tensor)->data = reinterpret_cast<void*>(out_a);
    kg::TensorOf(a2.output.tensor)->data = reinterpret_cast<void*>(out_a + one);
    kg::TensorOf(b1.output.tensor)->data = reinterpret_cast<void*>(out_b);
    kg::TensorOf(b2.output.tensor)->data = reinterpret_cast<void*>(out_b + one);
    ir::Node node;
    node.key = ir::Fused(ir::FusedKind::kPreparedProducts);
    node.nsrc = 3;
    node.nout = 2;
    const std::array in_a{a1.inputs[0], a2.inputs[0], a1.inputs[1]};
    const std::array out_ops_a{a1.output, a2.output};
    const std::array in_b{b1.inputs[0], b2.inputs[0], b1.inputs[1]};
    const std::array out_ops_b{b1.output, b2.output};
    verify_survives("exl3.device.multi_linear.mgemm", node, in_a, out_ops_a, out_a, 2 * one, in_b,
                    out_ops_b);
  }

  // 2. Sibling3-GEMM case
  {
    auto arena = Checked(kg::TensorArena::Create(96));
    constexpr int kRows = 4;
    constexpr int kN0 = 896, kN1 = 128, kN2 = 128;
    auto qa = Make(arena.context(), kRows, kK, kN0, Encoding::kF32, 4);
    auto ka = Make(arena.context(), kRows, kK, kN1, Encoding::kF32, 4);
    auto va = Make(arena.context(), kRows, kK, kN2, Encoding::kF32, 4);
    auto qb = Make(arena.context(), kRows, kK, kN0, Encoding::kF32, 4);
    auto kb = Make(arena.context(), kRows, kK, kN1, Encoding::kF32, 4);
    auto vb = Make(arena.context(), kRows, kK, kN2, Encoding::kF32, 4);
    UploadWeight(buffers, qa, 0, 51);
    UploadWeight(buffers, ka, 0, 52);
    UploadWeight(buffers, va, 0, 53);
    UploadWeight(buffers, qb, 0, 54);
    UploadWeight(buffers, kb, 0, 55);
    UploadWeight(buffers, vb, 0, 56);
    kg::TensorOf(qa.inputs[1].tensor)->data = reinterpret_cast<void*>(
        buffers.Upload(SmallValues(static_cast<std::uint64_t>(kRows) * kK, false, 13)));
    kg::TensorOf(qb.inputs[1].tensor)->data = reinterpret_cast<void*>(
        buffers.Upload(SmallValues(static_cast<std::uint64_t>(kRows) * kK, false, 14)));
    const std::uint64_t b0 = static_cast<std::uint64_t>(kRows) * kN0 * 4U;
    const std::uint64_t b1 = static_cast<std::uint64_t>(kRows) * kN1 * 4U;
    const std::uint64_t b2 = static_cast<std::uint64_t>(kRows) * kN2 * 4U;
    const auto out_a = buffers.Take(b0 + b1 + b2);
    const auto out_b = buffers.Take(b0 + b1 + b2);
    kg::TensorOf(qa.output.tensor)->data = reinterpret_cast<void*>(out_a);
    kg::TensorOf(ka.output.tensor)->data = reinterpret_cast<void*>(out_a + b0);
    kg::TensorOf(va.output.tensor)->data = reinterpret_cast<void*>(out_a + b0 + b1);
    kg::TensorOf(qb.output.tensor)->data = reinterpret_cast<void*>(out_b);
    kg::TensorOf(kb.output.tensor)->data = reinterpret_cast<void*>(out_b + b0);
    kg::TensorOf(vb.output.tensor)->data = reinterpret_cast<void*>(out_b + b0 + b1);
    ir::Node node;
    node.key = ir::Fused(ir::FusedKind::kPreparedProducts);
    node.nsrc = 4;
    node.nout = 3;
    const std::array in_a{qa.inputs[0], ka.inputs[0], va.inputs[0], qa.inputs[1]};
    const std::array out_ops_a{qa.output, ka.output, va.output};
    const std::array in_b{qb.inputs[0], kb.inputs[0], vb.inputs[0], qb.inputs[1]};
    const std::array out_ops_b{qb.output, kb.output, vb.output};
    verify_survives("exl3.device.sibling3_linear.mgemm", node, in_a, out_ops_a, out_a, b0 + b1 + b2,
                    in_b, out_ops_b);
  }

  const auto fence = Checked(execution->Record(stream));
  ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
  EXPECT_EQ(Checked(execution->Query(fence)), llmp::providers::FenceState::kComplete);
  EXPECT_TRUE(execution->Release(fence));
  launch->reset();
  EXPECT_TRUE(execution->DestroyStream(stream));
}

TEST(Exl3SelectedTest, HeavyL2SlabAndGroupedBf16Output) {
  // 1. Dynamic L2-aware batch sizing in heavy_moe.h (max(64 MiB, l2_bytes)):
  //    width=2048, hidden=768 -> one expert [gate; up] = 4 * 2048 * 768 = 6 MiB.
  EXPECT_EQ(ex::heavy::BatchExperts(128, 2048, 768, 24ULL << 20), 10);  // 64 MiB floor -> 10
  EXPECT_EQ(ex::heavy::BatchExperts(128, 2048, 768, 96ULL << 20), 16);  // 96 MiB L2 -> 16
  EXPECT_EQ(ex::heavy::BatchExperts(128, 2048, 768, 0), 10);            // fallback 64 MiB -> 10
  //    width=4096, hidden=2048 -> one expert [gate; up] = 32 MiB -> 2 at 64 MiB.
  EXPECT_EQ(ex::heavy::BatchExperts(128, 4096, 2048, 24ULL << 20), 2);
  EXPECT_EQ(ex::heavy::BatchExperts(128, 4096, 2048, 96ULL << 20), 3);
  //    Smaller batch shrinks scratch weight slab proportionally.
  const auto l_small = ex::heavy::ScratchLayout(128, 65536, 2048, 768, 2);
  const auto l_large = ex::heavy::ScratchLayout(128, 65536, 2048, 768, 10);
  EXPECT_LT(l_small.total, l_large.total);

  // 2. Grouped MoE scratch halves ys buffer when output is BF16.
  const auto gl_f32 =
      ex::grouped::ScratchLayout(128, 8, 512, 768, 2816, 4, ex::grouped::OutputType::kF32);
  const auto gl_bf16 =
      ex::grouped::ScratchLayout(128, 8, 512, 768, 2816, 4, ex::grouped::OutputType::kBF16);
  EXPECT_LT(gl_bf16.total, gl_f32.total);
  EXPECT_EQ(gl_f32.total - gl_bf16.total, ex::grouped::AlignUp(8ULL * 512ULL * 2816ULL * 2ULL));

  // 3. Capability declaration for exl3.device.moe.matmul_id.grouped accepts BF16 output.
  auto packed_cap = ex::QueryPackedCapacity(0);
  auto gemv_cap = ex::QueryGemvCapacity(0);
  if (!packed_cap || !gemv_cap) GTEST_SKIP() << "no CUDA device";
  auto generic_source =
      ex::SelectedSource(ex::FrozenCache::k40G, *gemv_cap, *packed_cap, /*generic=*/true);
  ASSERT_TRUE(generic_source.has_value()) << generic_source.error();
  bool checked_f16_in = false, checked_f32_in = false;
  for (const auto& impl : (*generic_source)->Implementations()) {
    if (impl.name == "exl3.device.moe.matmul_id.grouped" ||
        impl.name == "exl3.device.moe.matmul_id.grouped.f32_input") {
      ASSERT_TRUE(impl.capability.has_value());
      bool has_bf16_out = false;
      for (const auto& rule : impl.capability->operands) {
        if (rule.operand == llmp::execution::kOutputOperand) {
          has_bf16_out = std::ranges::find(rule.encodings, Encoding::kBF16) != rule.encodings.end();
        }
      }
      EXPECT_TRUE(has_bf16_out) << impl.name;
      if (impl.name.ends_with(".f32_input")) {
        checked_f32_in = true;
      } else {
        checked_f16_in = true;
      }
    }
  }
  EXPECT_TRUE(checked_f16_in);
  EXPECT_TRUE(checked_f32_in);

  // 4. Planner registry selects exl3.device.moe.matmul_id.grouped (and .f32_input)
  //    for Op::kMatMulId with BF16 output (enabling Bf16MoeDownMatch).
  auto reg = llmp::execution::Registry::Create((*generic_source)->Implementations());
  ASSERT_TRUE(reg.has_value()) << reg.error().detail;
  for (const auto x_enc : {Encoding::kF16, Encoding::kF32}) {
    const std::array<llmp::execution::OperandFormat, 4> ops{
        llmp::execution::OperandFormat{.operand = 0,
                                       .encoding = Encoding::kExl3Trellis,
                                       .layout = fmt::Layout::kExl3Tiles,
                                       .params = {.k_bits = 4, .codebook = fmt::Codebook::kMcg},
                                       .ne = {768, 2816, 128, 1}},
        llmp::execution::OperandFormat{
            .operand = 1, .encoding = x_enc, .layout = fmt::Layout::kDense, .ne = {768, 8, 256, 1}},
        llmp::execution::OperandFormat{.operand = 2,
                                       .encoding = Encoding::kI32,
                                       .layout = fmt::Layout::kDense,
                                       .ne = {8, 256, 1, 1}},
        llmp::execution::OperandFormat{.operand = llmp::execution::kOutputOperand,
                                       .encoding = Encoding::kBF16,
                                       .layout = fmt::Layout::kDense,
                                       .ne = {2816, 8, 256, 1}},
    };
    llmp::execution::CapabilityQuery q;
    q.op = ir::Primitive(ir::Op::kMatMulId);
    q.operands = ops;
    q.rows = 256;
    q.k = 768;
    q.n = 2816;
    q.arch = static_cast<std::uint32_t>(packed_cap->arch);
    q.features = llmp::execution::FeaturesForArch(q.arch);
    q.row_invariant = false;
    const auto cands = llmp::execution::Candidates(*reg, q);
    ASSERT_FALSE(cands.empty()) << (x_enc == Encoding::kF32 ? "f32" : "f16");
    EXPECT_EQ(reg->at(cands.front()).name, x_enc == Encoding::kF32
                                               ? "exl3.device.moe.matmul_id.grouped.f32_input"
                                               : "exl3.device.moe.matmul_id.grouped");
  }
}

TEST(Exl3SelectedTest, MoeFusedL2SubChunkAndShapeAwareHeavy) {
  constexpr std::uint64_t kGb10L2 = 24ULL << 20;
  constexpr std::uint64_t kLargeL2 = 64ULL << 20;

  // 1. L2-budgeted sub-chunk sizing (capability/budget-driven, zero arch numbers):
  //    Bounds the co-resident expert groups' active temp buffers against L2
  //    without re-streaming all active expert weights just for once-read hidden_state.
  //    Qwen3.5/4 (H=2048, I=512, E=256, topk=8, groups=6, rows_max=256) on 24 MiB L2:
  //    4096 tokens -> 7.5 MiB <= 24 MiB; 8192 tokens -> 15.0 MiB <= 24 MiB.
  EXPECT_EQ(ex::MoeFusedSubChunkTokens(4096, 8, 256, 2048, 512, 6, 256, kGb10L2), 4096);
  EXPECT_EQ(ex::MoeFusedSubChunkTokens(2048, 8, 256, 2048, 512, 6, 256, kGb10L2), 2048);
  EXPECT_EQ(ex::MoeFusedSubChunkTokens(8192, 8, 256, 2048, 512, 6, 256, kGb10L2), 8192);
  //    Qwen3-30B (H=2048, I=768, E=128, topk=8, groups=6) on 24 MiB L2:
  //    4096 tokens -> 16.5 MiB <= 24 MiB.
  EXPECT_EQ(ex::MoeFusedSubChunkTokens(4096, 8, 128, 2048, 768, 6, 256, kGb10L2), 4096);
  //    Gemma 4 26B (H=2816, I=768, E=128, topk=8, groups=6) on 24 MiB L2:
  //    4096 tokens -> 21.0 MiB <= 24 MiB.
  EXPECT_EQ(ex::MoeFusedSubChunkTokens(4096, 8, 128, 2816, 768, 6, 256, kGb10L2), 4096);
  //    GLM-5.3 (H=4096, I=2048, E=288, topk=8, groups=6) on 24 MiB L2:
  //    PromptMoE stages without legacy temp buffers, so 8192 runs in 1 chunk.
  EXPECT_EQ(ex::MoeFusedSubChunkTokens(4096, 8, 288, 4096, 2048, 6, 256, kGb10L2), 4096);
  EXPECT_EQ(ex::MoeFusedSubChunkTokens(8192, 8, 288, 4096, 2048, 6, 256, kGb10L2), 8192);
  //    Larger L2 (64 MiB): 8192 fits in one shot even for H=4096, I=2048.
  EXPECT_EQ(ex::MoeFusedSubChunkTokens(8192, 8, 288, 4096, 2048, 6, 256, kLargeL2), 8192);
  //    Above kPromptMaxExperts, legacy fallback still sub-chunks temp_bytes to L2.
  EXPECT_EQ(
      ex::MoeFusedSubChunkTokens(8192, 32, ex::kPromptMaxExperts + 1, 4096, 2048, 6, 256, kGb10L2),
      4096);
  //    Small chunks or unknown L2 never split below kMoeFusedMaxSubTokens.
  EXPECT_EQ(ex::MoeFusedSubChunkTokens(512, 8, 256, 2048, 512, 6, 256, kGb10L2), 512);
  EXPECT_EQ(ex::MoeFusedSubChunkTokens(4096, 8, 256, 2048, 512, 6, 256, 0), 4096);
  //    Long-context (32K-128K) prefill stays capped at kMoeFusedMaxSubTokens.
  EXPECT_EQ(ex::MoeFusedSubChunkTokens(32768, 8, 256, 2048, 512, 6, 256, kGb10L2),
            ex::kMoeFusedMaxSubTokens);
  EXPECT_EQ(ex::MoeFusedSubChunkTokens(131072, 8, 256, 2048, 512, 6, 256, 0),
            ex::kMoeFusedMaxSubTokens);

  // 2. HeavyExpertRowsForShape: MCG uses 512 rows, mul1 and 3INST stay off (0)
  //    regardless of slab/L2 size so mul1's fused 64-row tiles avoid heavy-tier
  //    reconstruction and cudaEventSynchronize stalls.
  EXPECT_EQ(ex::HeavyExpertRowsForShape(fmt::Codebook::kMul1, 2048, 512, kGb10L2),
            ex::kMoeHeavyRowsMul1);
  EXPECT_EQ(ex::HeavyExpertRowsForShape(fmt::Codebook::kMcg, 2048, 512, kGb10L2),
            ex::kMoeHeavyRowsMcg);
  EXPECT_EQ(ex::HeavyExpertRowsForShape(fmt::Codebook::kMul1, 2816, 768, kGb10L2),
            ex::kMoeHeavyRowsMul1);
  EXPECT_EQ(ex::HeavyExpertRowsForShape(fmt::Codebook::kMcg, 2816, 768, kGb10L2),
            ex::kMoeHeavyRowsMcg);
  EXPECT_EQ(ex::HeavyExpertRowsForShape(fmt::Codebook::kMcg, 4096, 2048, kGb10L2),
            ex::kMoeHeavyRowsMcg);
  EXPECT_EQ(ex::HeavyExpertRowsForShape(fmt::Codebook::kMul1, 4096, 2048, kGb10L2),
            ex::kMoeHeavyRowsMul1);
  EXPECT_EQ(ex::HeavyExpertRowsForShape(fmt::Codebook::k3Inst, 2048, 512, kGb10L2), 0);
}

TEST(Exl3SelectedTest, MoeFusedPromptScratchSkipsAboveMaxExperts) {
  ex::PackedCapacity packed{.arch = 121, .sms = 48};
  for (auto* table : {&packed.gemm, &packed.multi})
    for (auto& output : *table)
      for (auto& rate : output) rate.fill(48);
  ex::GemvCapacity gemv{.arch = 121, .sms = 48};
  for (auto& rate : gemv.blocks)
    for (auto& output : rate)
      for (auto& rows : output) rows.fill(48);
  const auto source = ex::SelectedSource(ex::FrozenCache::k40G, gemv, packed, true);
  ASSERT_TRUE(source) << source.error();
  const auto declarations = (*source)->Implementations();
  const auto impl = std::ranges::find(declarations, "exl3.device.moe.fused",
                                      &llmp::execution::Implementation::name);
  ASSERT_NE(impl, declarations.end());

  constexpr int kTopK = 8;
  constexpr int kTokens = 64;
  constexpr int kWidth = 512;
  constexpr int kHidden = 256;
  auto lower_for = [&](int experts) {
    auto arena = Checked(kg::TensorArena::Create(32));
    auto make_trellis = [&](int k, int n) {
      kg::SelectedOperand op;
      op.desc.format = {.encoding = Encoding::kExl3Trellis,
                        .params = {.k_bits = 2, .codebook = fmt::Codebook::kMul1, .half_bit = true},
                        .layout = fmt::Layout::kExl3Tiles,
                        .shape = ir::ShapeOf({static_cast<unsigned>(k), static_cast<unsigned>(n),
                                              static_cast<unsigned>(experts)})};
      const auto extents = fmt::PartsOf(op.desc.format);
      for (const auto& extent : extents->parts()) {
        auto* tensor = ggml_new_tensor_1d(arena.context(), GGML_TYPE_I8,
                                          static_cast<std::int64_t>(extent.readable));
        op.parts.push_back({extent.role, kg::Ref(tensor)});
      }
      op.tensor = op.parts[0].tensor;
      return op;
    };
    auto make_dense = [&](int d0, int d1, Encoding enc, ggml_type gtype) {
      kg::SelectedOperand op;
      op.desc.format =
          ir::Dense(enc, ir::ShapeOf({static_cast<unsigned>(d0), static_cast<unsigned>(d1)}));
      op.desc.nb = ir::NaturalStrides(op.desc.format);
      op.tensor = kg::Ref(ggml_new_tensor_2d(arena.context(), gtype, d0, d1));
      return op;
    };
    std::array<kg::SelectedOperand, 6> inputs{
        make_trellis(kWidth, kHidden),
        make_trellis(kWidth, kHidden),
        make_trellis(kHidden, kWidth),
        make_dense(kWidth, kTokens, Encoding::kF16, GGML_TYPE_F16),
        make_dense(kTopK, kTokens, Encoding::kI32, GGML_TYPE_I32),
        make_dense(kTopK, kTokens, Encoding::kF32, GGML_TYPE_F32),
    };
    kg::SelectedOperand output = make_dense(kWidth, kTokens, Encoding::kF32, GGML_TYPE_F32);
    ir::Node node{};
    node.key = ir::Fused(ir::FusedKind::kRoutedExperts);
    node.nsrc = 6;
    node.nout = 1;
    ir::MoeExpertsParams params{};
    params.hidden = kHidden;
    params.glu = ir::GluParams{.kind = ir::GluKind::kSwiGluClamp, .limit = 10.0F};
    node.SetParams(params);
    return (*source)->Lower(*impl, node, inputs, output);
  };
  const auto at_limit = lower_for(ex::kPromptMaxExperts);
  ASSERT_TRUE(at_limit) << llmp::test_support::Failed(at_limit)->detail;
  const auto above_limit = lower_for(ex::kPromptMaxExperts + 1);
  ASSERT_TRUE(above_limit) << llmp::test_support::Failed(above_limit)->detail;
  EXPECT_EQ((*at_limit)->launches(), 7U);
  EXPECT_EQ((*above_limit)->launches(), 6U);
  // PromptMoE omits unused legacy state_g/u, interm_g/u, and (with heavy_rows==0) slots.
  EXPECT_LT((*at_limit)->scratch_bytes(), (*above_limit)->scratch_bytes());
  // Two-wave item-packing activates above kPromptTwoWaveMinAssignments and halves prompt_xgu/xd.
  EXPECT_EQ(ex::MoeFusedPromptWaveCount(512, 8), 1);
  EXPECT_EQ(ex::MoeFusedPromptRowCap(512, 8), 4096U);
  EXPECT_EQ(ex::MoeFusedPromptWaveCount(8192, 8), 2);
  EXPECT_EQ(ex::MoeFusedPromptRowCap(8192, 8), 32896U);
}

TEST(Exl3SelectedTest, HalfBitMul1GemvBindsAndRuns) {
  auto gemv_cap = ex::QueryGemvCapacity(0);
  ASSERT_TRUE(gemv_cap.has_value()) << gemv_cap.error();
  auto packed_cap = ex::QueryPackedCapacity(0);
  ASSERT_TRUE(packed_cap.has_value()) << packed_cap.error();
  // DeviceGemvPlan plans the half-bit Mul1 wide GEMV only where it was
  // measured (kHwFp4); elsewhere the planner keeps the packed GEMM for it.
  if ((llmp::execution::FeaturesForArch(packed_cap->arch) & llmp::execution::kHwFp4) == 0U)
    GTEST_SKIP() << "the half-bit Mul1 wide GEMV is planned on kHwFp4 devices only";
  auto source = ex::SelectedSource(ex::FrozenCache::k40G, *gemv_cap, *packed_cap, /*generic=*/true);
  ASSERT_TRUE(source.has_value()) << source.error();
  const auto declarations = (*source)->Implementations();
  const auto implementation = std::ranges::find(declarations, "exl3.device.linear.gemv",
                                                &llmp::execution::Implementation::name);
  ASSERT_NE(implementation, declarations.end());

  auto arena = Checked(kg::TensorArena::Create(16));
  // 1.5-bpw (bits=1, half_bit=true) Mul1 decode at a GEMV-eligible wide matrix
  // (n >= 4096): previously failed Bind because GemvCoresident omitted half_bit
  // and queried unavailable integer 1-bpw Mul1.
  constexpr int kK = 1024;
  constexpr int kN = 8192;
  auto product = Make(arena.context(), 1, kK, kN, Encoding::kF16, /*bits=*/1, fmt::Codebook::kMul1,
                      /*half_bit=*/true);
  auto call = (*source)->Lower(*implementation, product.node, product.inputs, product.output);
  ASSERT_TRUE(call) << llmp::test_support::Failed(call)->detail;

  auto free = [](void* pointer) { EXPECT_EQ(cudaFree(pointer), cudaSuccess); };
  std::vector<std::unique_ptr<void, decltype(free)>> allocations;
  const auto allocate = [&](std::uint64_t bytes) {
    void* pointer = nullptr;
    EXPECT_EQ(cudaMalloc(&pointer, std::max<std::uint64_t>(bytes, 16)), cudaSuccess);
    EXPECT_EQ(cudaMemset(pointer, 0, std::max<std::uint64_t>(bytes, 16)), cudaSuccess);
    AwaitLegacySetup();
    allocations.emplace_back(pointer, free);
    return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(pointer));
  };
  kg::TensorOf(product.inputs[1].tensor)->data =
      reinterpret_cast<void*>(allocate(kK * sizeof(ggml_fp16_t)));
  kg::TensorOf(product.output.tensor)->data =
      reinterpret_cast<void*>(allocate(kN * sizeof(ggml_fp16_t)));
  for (auto& part : product.inputs[0].parts) {
    kg::TensorOf(part.tensor)->data =
        reinterpret_cast<void*>(allocate(ggml_nbytes(kg::TensorOf(part.tensor))));
  }
  const auto needed = (*call)->scratch_bytes();
  const auto scratch = allocate(needed);
  auto execution = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Checked(execution->CreateStream());
  auto launch = (*source)->Launch(
      0, *execution, stream,
      {.base = allocate((*source)->persistent_bytes()), .bytes = (*source)->persistent_bytes()});
  ASSERT_TRUE(launch);
  auto bound = (*call)->Bind(*implementation, **launch, {.base = scratch, .bytes = needed});
  ASSERT_TRUE(bound) << llmp::test_support::Failed(bound)->detail;
  const auto submission = Checked(execution->Submission(stream));
  const auto ran = (*bound)->Run(submission);
  ASSERT_TRUE(ran) << ran.error().detail;
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

TEST(Exl3SelectedTest, RoutedExpertsAcceptsSwiGluClampAtHalfBitMul1) {
  auto gemv_cap = ex::QueryGemvCapacity(0);
  ASSERT_TRUE(gemv_cap.has_value()) << gemv_cap.error();
  auto packed_cap = ex::QueryPackedCapacity(0);
  ASSERT_TRUE(packed_cap.has_value()) << packed_cap.error();
  auto source = ex::SelectedSource(ex::FrozenCache::k40G, *gemv_cap, *packed_cap, /*generic=*/true);
  ASSERT_TRUE(source.has_value()) << source.error();
  auto reg = llmp::execution::Registry::Create((*source)->Implementations());
  ASSERT_TRUE(reg.has_value()) << reg.error().detail;

  constexpr std::uint64_t kWidth = 4096;
  constexpr std::uint64_t kHidden = 2048;
  constexpr std::uint64_t kExperts = 288;
  constexpr std::uint64_t kTopK = 8;

  const auto query_names = [&](std::uint64_t rows, float limit) {
    llmp::ir::MoeExpertsParams params{};
    params.hidden = kHidden;
    params.glu = llmp::ir::GluParams{.kind = llmp::ir::GluKind::kSwiGluClamp, .limit = limit};
    std::vector<std::byte> raw(sizeof(params));
    std::memcpy(raw.data(), &params, sizeof(params));
    fmt::EncodingParams trellis_p{};
    trellis_p.codebook = fmt::Codebook::kMul1;
    trellis_p.k_bits = 2;
    trellis_p.half_bit = true;
    const std::array<llmp::execution::OperandFormat, 7> ops{
        llmp::execution::OperandFormat{.operand = 0,
                                       .encoding = Encoding::kExl3Trellis,
                                       .layout = fmt::Layout::kExl3Tiles,
                                       .params = trellis_p,
                                       .ne = {kWidth, kHidden, kExperts, 1}},
        llmp::execution::OperandFormat{.operand = 1,
                                       .encoding = Encoding::kExl3Trellis,
                                       .layout = fmt::Layout::kExl3Tiles,
                                       .params = trellis_p,
                                       .ne = {kWidth, kHidden, kExperts, 1}},
        llmp::execution::OperandFormat{.operand = 2,
                                       .encoding = Encoding::kExl3Trellis,
                                       .layout = fmt::Layout::kExl3Tiles,
                                       .params = trellis_p,
                                       .ne = {kHidden, kWidth, kExperts, 1}},
        llmp::execution::OperandFormat{.operand = 3,
                                       .encoding = Encoding::kF16,
                                       .layout = fmt::Layout::kDense,
                                       .ne = {kWidth, rows, 1, 1}},
        llmp::execution::OperandFormat{.operand = 4,
                                       .encoding = Encoding::kI32,
                                       .layout = fmt::Layout::kDense,
                                       .ne = {kTopK, rows, 1, 1}},
        llmp::execution::OperandFormat{.operand = 5,
                                       .encoding = Encoding::kF32,
                                       .layout = fmt::Layout::kDense,
                                       .ne = {kTopK, rows, 1, 1}},
        llmp::execution::OperandFormat{.operand = llmp::execution::kOutputOperand,
                                       .encoding = Encoding::kF32,
                                       .layout = fmt::Layout::kDense,
                                       .ne = {kWidth, rows, 1, 1}},
    };
    llmp::execution::CapabilityQuery q{};
    q.op = llmp::ir::Fused(llmp::ir::FusedKind::kRoutedExperts);
    q.arch = static_cast<std::uint32_t>(packed_cap->arch);
    q.features = llmp::execution::FeaturesForArch(q.arch);
    q.rows = rows;
    q.n = kWidth;
    q.operands = ops;
    q.params = raw;
    std::vector<std::string> names;
    for (const auto id : llmp::execution::Candidates(*reg, q)) {
      names.push_back(reg->at(id).name);
    }
    return names;
  };

  {
    const auto names = query_names(1, 10.0F);
    EXPECT_TRUE(std::ranges::contains(names, "exl3.device.moe.coop"));
    EXPECT_FALSE(std::ranges::contains(names, "exl3.device.moe.fused"));
  }
  {
    const auto names = query_names(16, 10.0F);
    EXPECT_TRUE(std::ranges::contains(names, "exl3.device.moe.coop"));
    EXPECT_FALSE(std::ranges::contains(names, "exl3.device.moe.fused"));
  }
  {
    const auto names = query_names(32, 10.0F);
    EXPECT_TRUE(std::ranges::contains(names, "exl3.device.moe.coop"));
    EXPECT_FALSE(std::ranges::contains(names, "exl3.device.moe.fused"));
  }
  {
    const auto names = query_names(33, 10.0F);
    EXPECT_FALSE(std::ranges::contains(names, "exl3.device.moe.coop"));
    EXPECT_TRUE(std::ranges::contains(names, "exl3.device.moe.fused"));
  }
  {
    EXPECT_TRUE(query_names(1, 0.0F).empty());
    EXPECT_TRUE(query_names(33, 0.0F).empty());
  }
}

TEST(Exl3SelectedTest, HeavyMoeSwiGluClampValidationAndExecution) {
  // 1. heavy::Check validates act_limit for act = 6 (and act = 3, act = 0).
  {
    constexpr int kExperts = 10;
    constexpr int kWidth = 512;
    constexpr int kHidden = 256;
    constexpr int kTopK = 8;
    constexpr int kTokens = 16;
    constexpr int kHeavyRows = 4;
    const int batch = ex::heavy::BatchExperts(kExperts, kWidth, kHidden, 0);
    const auto layout = ex::heavy::ScratchLayout(kExperts, kTopK * kTokens, kWidth, kHidden, batch);
    ex::heavy::Operands h{};
    h.experts = kExperts;
    h.width = kWidth;
    h.hidden = kHidden;
    h.used = kTopK;
    h.tokens = kTokens;
    h.act = 6;
    h.act_limit = 10.0F;
    h.rows = kHeavyRows;
    h.batch = batch;
    h.count = 4096;
    h.slot_base = 8192;
    h.token_sorted = 12288;
    h.weight_sorted = 16384;
    h.tables = 20480;
    h.x_half = 24576;
    h.slots = 28672;
    h.scratch = 65536;
    h.scratch_bytes = layout.total;
    int dummy_kernel = 0;
    h.reconstruct_gu = &dummy_kernel;
    h.reconstruct_d = &dummy_kernel;

    EXPECT_TRUE(ex::heavy::Check(h).empty()) << ex::heavy::Check(h);
    for (const float bad : {0.0F, -2.0F, std::numeric_limits<float>::quiet_NaN(),
                            std::numeric_limits<float>::infinity()}) {
      auto bad_h = h;
      bad_h.act_limit = bad;
      EXPECT_NE(ex::heavy::Check(bad_h).find("activation limit"), std::string::npos)
          << "act=6 limit=" << bad;
    }
    {
      auto bad_oai = h;
      bad_oai.act = 3;
      bad_oai.act_limit = std::numeric_limits<float>::quiet_NaN();
      EXPECT_NE(ex::heavy::Check(bad_oai).find("activation limit"), std::string::npos);
    }
    {
      auto bad_silu = h;
      bad_silu.act = 0;
      bad_silu.act_limit = 10.0F;
      EXPECT_NE(ex::heavy::Check(bad_silu).find("activation limit"), std::string::npos);
    }
  }

  // 2. End-to-end execution of heavy_moe.cu ActGlu for kSwiGluClamp (act = 6,
  //    limit = 10.0) on 2.5-bpw mul1 weights vs pure-fused MoeFused.
  auto gemv_cap = ex::QueryGemvCapacity(0);
  ASSERT_TRUE(gemv_cap.has_value()) << gemv_cap.error();
  auto packed_cap = ex::QueryPackedCapacity(0);
  ASSERT_TRUE(packed_cap.has_value()) << packed_cap.error();
  auto source = ex::SelectedSource(ex::FrozenCache::k40G, *gemv_cap, *packed_cap, /*generic=*/true);
  ASSERT_TRUE(source.has_value()) << source.error();
  const auto declarations = (*source)->Implementations();
  const auto implementation = std::ranges::find(declarations, "exl3.device.moe.fused",
                                                &llmp::execution::Implementation::name);
  ASSERT_NE(implementation, declarations.end());

  constexpr int kExperts = 10;
  constexpr int kTopK = 8;
  constexpr int kTokens = 33;
  constexpr int kWidth = 512;
  constexpr int kHidden = 256;
  constexpr float kLimit = 10.0F;

  auto arena = Checked(kg::TensorArena::Create(32));
  auto make_trellis = [&](int k, int n) {
    kg::SelectedOperand op;
    op.desc.format = {.encoding = Encoding::kExl3Trellis,
                      .params = {.k_bits = 2, .codebook = fmt::Codebook::kMul1, .half_bit = true},
                      .layout = fmt::Layout::kExl3Tiles,
                      .shape = ir::ShapeOf({static_cast<unsigned>(k), static_cast<unsigned>(n),
                                            static_cast<unsigned>(kExperts)})};
    const auto extents = fmt::PartsOf(op.desc.format);
    for (const auto& extent : extents->parts()) {
      auto* tensor = ggml_new_tensor_1d(arena.context(), GGML_TYPE_I8,
                                        static_cast<std::int64_t>(extent.readable));
      op.parts.push_back({extent.role, kg::Ref(tensor)});
    }
    op.tensor = op.parts[0].tensor;
    return op;
  };
  auto make_dense = [&](int d0, int d1, Encoding enc, ggml_type gtype) {
    kg::SelectedOperand op;
    op.desc.format =
        ir::Dense(enc, ir::ShapeOf({static_cast<unsigned>(d0), static_cast<unsigned>(d1)}));
    op.desc.nb = ir::NaturalStrides(op.desc.format);
    op.tensor = kg::Ref(ggml_new_tensor_2d(arena.context(), gtype, d0, d1));
    return op;
  };

  std::array<kg::SelectedOperand, 6> inputs{
      make_trellis(kWidth, kHidden),
      make_trellis(kWidth, kHidden),
      make_trellis(kHidden, kWidth),
      make_dense(kWidth, kTokens, Encoding::kF16, GGML_TYPE_F16),
      make_dense(kTopK, kTokens, Encoding::kI32, GGML_TYPE_I32),
      make_dense(kTopK, kTokens, Encoding::kF32, GGML_TYPE_F32),
  };
  kg::SelectedOperand output = make_dense(kWidth, kTokens, Encoding::kF32, GGML_TYPE_F32);
  ir::Node node{};
  node.key = ir::Fused(ir::FusedKind::kRoutedExperts);
  node.nsrc = 6;
  node.nout = 1;
  ir::MoeExpertsParams params{};
  params.hidden = kHidden;
  params.glu = ir::GluParams{.kind = ir::GluKind::kSwiGluClamp, .limit = kLimit};
  node.SetParams(params);

  auto free_dev = [](void* p) { EXPECT_EQ(cudaFree(p), cudaSuccess); };
  std::vector<std::unique_ptr<void, decltype(free_dev)>> allocations;
  const auto alloc = [&](std::uint64_t bytes) -> void* {
    void* p = nullptr;
    EXPECT_EQ(cudaMalloc(&p, std::max<std::uint64_t>(bytes, 16)), cudaSuccess);
    EXPECT_EQ(cudaMemset(p, 0, std::max<std::uint64_t>(bytes, 16)), cudaSuccess);
    AwaitLegacySetup();
    allocations.emplace_back(p, free_dev);
    return p;
  };

  // Fill deterministic non-zero trellis/suh/svh parts so outputs exercise clamping.
  std::uint64_t rng = 0x51a7beef12345678ULL;
  const auto next_u64 = [&]() {
    rng ^= rng >> 12;
    rng ^= rng << 25;
    rng ^= rng >> 27;
    return rng * 0x2545F4914F6CDD1DULL;
  };
  for (std::size_t wi = 0; wi < 3; ++wi) {
    const int k_dim = wi == 2 ? kHidden : kWidth;
    for (auto& part : inputs[wi].parts) {
      const std::size_t nbytes = ggml_nbytes(kg::TensorOf(part.tensor));
      void* dev = alloc(nbytes);
      kg::TensorOf(part.tensor)->data = dev;
      std::vector<std::uint16_t> host(nbytes / 2U);
      if (part.role == fmt::PartRole::kCodes) {
        for (auto& w : host) w = static_cast<std::uint16_t>(next_u64());
      } else if (part.role == fmt::PartRole::kInputSigns ||
                 part.role == fmt::PartRole::kOutputSigns) {
        const float mag = part.role == fmt::PartRole::kInputSigns
                              ? (1.0F / std::sqrt(static_cast<float>(k_dim)))
                              : 1.0F;
        for (auto& s : host) {
          const float v = (next_u64() & 1ULL) != 0ULL ? mag : -mag;
          s = ggml_fp32_to_fp16(v);
        }
      }
      ASSERT_EQ(cudaMemcpy(dev, host.data(), nbytes, cudaMemcpyHostToDevice), cudaSuccess);
    }
  }
  {
    std::vector<ggml_fp16_t> x_host(static_cast<std::size_t>(kTokens * kWidth));
    for (auto& v : x_host) {
      const float f = (static_cast<float>(next_u64() & 0xffffULL) / 32768.0F - 1.0F) * 40.0F;
      v = ggml_fp32_to_fp16(f);
    }
    void* x_dev = alloc(x_host.size() * sizeof(ggml_fp16_t));
    ASSERT_EQ(cudaMemcpy(x_dev, x_host.data(), x_host.size() * sizeof(ggml_fp16_t),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    kg::TensorOf(inputs[3].tensor)->data = x_dev;
  }
  {
    std::vector<std::int32_t> ids(static_cast<std::size_t>(kTokens * kTopK));
    std::vector<float> rw(static_cast<std::size_t>(kTokens * kTopK));
    for (int t = 0; t < kTokens; ++t) {
      for (int k = 0; k < kTopK; ++k) {
        ids[static_cast<std::size_t>(t * kTopK + k)] = (t + k) % kExperts;
        rw[static_cast<std::size_t>(t * kTopK + k)] = 0.05F + 0.01F * static_cast<float>(k);
      }
    }
    void* ids_dev = alloc(ids.size() * sizeof(std::int32_t));
    void* rw_dev = alloc(rw.size() * sizeof(float));
    ASSERT_EQ(
        cudaMemcpy(ids_dev, ids.data(), ids.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice),
        cudaSuccess);
    ASSERT_EQ(cudaMemcpy(rw_dev, rw.data(), rw.size() * sizeof(float), cudaMemcpyHostToDevice),
              cudaSuccess);
    kg::TensorOf(inputs[4].tensor)->data = ids_dev;
    kg::TensorOf(inputs[5].tensor)->data = rw_dev;
  }

  auto execution = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Checked(execution->CreateStream());
  const auto submission = Checked(execution->Submission(stream));
  const std::uint64_t persist_bytes = (*source)->persistent_bytes();
  void* persist_dev = alloc(persist_bytes);
  auto launch = (*source)->Launch(
      0, *execution, stream,
      {.base = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(persist_dev)),
       .bytes = persist_bytes});
  ASSERT_TRUE(launch);

  struct HeavyOverrideGuard {
    ~HeavyOverrideGuard() { ex::SetHeavyExpertRowsOverride(-1); }
  } guard;

  const auto run_with_heavy_rows = [&](int heavy_rows) -> std::vector<float> {
    ex::SetHeavyExpertRowsOverride(heavy_rows);
    void* out_dev = alloc(static_cast<std::uint64_t>(kTokens * kWidth) * sizeof(float));
    kg::TensorOf(output.tensor)->data = out_dev;
    auto call = (*source)->Lower(*implementation, node, inputs, output);
    EXPECT_TRUE(call) << llmp::test_support::Failed(call)->detail;
    if (!call) return {};
    if (heavy_rows == 0) EXPECT_EQ((*call)->launches(), 7U);
    const auto needed = (*call)->scratch_bytes();
    void* scratch_dev = alloc(needed);
    auto bound = (*call)->Bind(
        *implementation, **launch,
        {.base = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(scratch_dev)),
         .bytes = needed});
    EXPECT_TRUE(bound) << llmp::test_support::Failed(bound)->detail;
    if (!bound) return {};
    const auto ran = (*bound)->Run(submission);
    EXPECT_TRUE(ran) << ran.error().detail;
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<float> host(static_cast<std::size_t>(kTokens * kWidth));
    EXPECT_EQ(cudaMemcpy(host.data(), out_dev, host.size() * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);
    return host;
  };

  const auto pure_fused = run_with_heavy_rows(0);
  const auto heavy_tier = run_with_heavy_rows(4);
  ASSERT_EQ(pure_fused.size(), static_cast<std::size_t>(kTokens * kWidth));
  ASSERT_EQ(heavy_tier.size(), pure_fused.size());

  double sum_sq_err = 0.0;
  double sum_sq_ref = 0.0;
  for (std::size_t i = 0; i < pure_fused.size(); ++i) {
    const double d = static_cast<double>(heavy_tier[i]) - static_cast<double>(pure_fused[i]);
    sum_sq_err += d * d;
    sum_sq_ref += static_cast<double>(pure_fused[i]) * static_cast<double>(pure_fused[i]);
  }
  EXPECT_GT(sum_sq_ref, 1.0);
  EXPECT_LT(sum_sq_err / std::max(sum_sq_ref, 1e-12), 1e-3);
}

TEST(Exl3SelectedTest, MoeFusedIsCapturableWithoutHeavyAndReplaysAt36Tokens) {
  const auto hardware = llmp::providers::QueryDeviceFacts(0);
  ASSERT_TRUE(hardware);
  if (hardware->architecture < 800)
    GTEST_SKIP() << "requires Ampere or newer GPU for EXL3 PromptMoE";
  const auto gemv_cap = ex::QueryGemvCapacity(0);
  const auto packed_cap = ex::QueryPackedCapacity(0);
  ASSERT_TRUE(gemv_cap.has_value()) << gemv_cap.error();
  ASSERT_TRUE(packed_cap.has_value()) << packed_cap.error();
  auto source = ex::SelectedSource(ex::FrozenCache::k40G, *gemv_cap, *packed_cap, /*generic=*/true);
  ASSERT_TRUE(source.has_value()) << source.error();
  const auto declarations = (*source)->Implementations();
  const auto implementation = std::ranges::find(declarations, "exl3.device.moe.fused",
                                                &llmp::execution::Implementation::name);
  ASSERT_NE(implementation, declarations.end());

  constexpr int kExperts = 10;
  constexpr int kTopK = 8;
  constexpr int kTokens = 36;
  constexpr int kWidth = 512;
  constexpr int kHidden = 256;
  constexpr float kLimit = 10.0F;

  auto arena = Checked(kg::TensorArena::Create(32));
  auto make_trellis = [&](int k, int n) {
    kg::SelectedOperand op;
    op.desc.format = {.encoding = Encoding::kExl3Trellis,
                      .params = {.k_bits = 2, .codebook = fmt::Codebook::kMul1, .half_bit = true},
                      .layout = fmt::Layout::kExl3Tiles,
                      .shape = ir::ShapeOf({static_cast<unsigned>(k), static_cast<unsigned>(n),
                                            static_cast<unsigned>(kExperts)})};
    const auto extents = fmt::PartsOf(op.desc.format);
    for (const auto& extent : extents->parts()) {
      auto* tensor = ggml_new_tensor_1d(arena.context(), GGML_TYPE_I8,
                                        static_cast<std::int64_t>(extent.readable));
      op.parts.push_back({extent.role, kg::Ref(tensor)});
    }
    op.tensor = op.parts[0].tensor;
    return op;
  };
  auto make_dense = [&](int d0, int d1, Encoding enc, ggml_type gtype) {
    kg::SelectedOperand op;
    op.desc.format =
        ir::Dense(enc, ir::ShapeOf({static_cast<unsigned>(d0), static_cast<unsigned>(d1)}));
    op.desc.nb = ir::NaturalStrides(op.desc.format);
    op.tensor = kg::Ref(ggml_new_tensor_2d(arena.context(), gtype, d0, d1));
    return op;
  };

  std::array<kg::SelectedOperand, 6> inputs{
      make_trellis(kWidth, kHidden),
      make_trellis(kWidth, kHidden),
      make_trellis(kHidden, kWidth),
      make_dense(kWidth, kTokens, Encoding::kF16, GGML_TYPE_F16),
      make_dense(kTopK, kTokens, Encoding::kI32, GGML_TYPE_I32),
      make_dense(kTopK, kTokens, Encoding::kF32, GGML_TYPE_F32),
  };
  kg::SelectedOperand output = make_dense(kWidth, kTokens, Encoding::kF32, GGML_TYPE_F32);
  ir::Node node{};
  node.key = ir::Fused(ir::FusedKind::kRoutedExperts);
  node.nsrc = 6;
  node.nout = 1;
  ir::MoeExpertsParams params{};
  params.hidden = kHidden;
  params.glu = ir::GluParams{.kind = ir::GluKind::kSwiGluClamp, .limit = kLimit};
  node.SetParams(params);

  auto free_dev = [](void* p) { EXPECT_EQ(cudaFree(p), cudaSuccess); };
  std::vector<std::unique_ptr<void, decltype(free_dev)>> allocations;
  const auto alloc = [&](std::uint64_t bytes) -> void* {
    void* p = nullptr;
    EXPECT_EQ(cudaMalloc(&p, std::max<std::uint64_t>(bytes, 16)), cudaSuccess);
    EXPECT_EQ(cudaMemset(p, 0, std::max<std::uint64_t>(bytes, 16)), cudaSuccess);
    AwaitLegacySetup();
    allocations.emplace_back(p, free_dev);
    return p;
  };

  std::uint64_t rng = 0x9e3779b97f4a7c15ULL;
  const auto next_u64 = [&]() {
    rng ^= rng >> 12;
    rng ^= rng << 25;
    rng ^= rng >> 27;
    return rng * 0x2545F4914F6CDD1DULL;
  };
  for (std::size_t wi = 0; wi < 3; ++wi) {
    const int k_dim = wi == 2 ? kHidden : kWidth;
    for (auto& part : inputs[wi].parts) {
      const std::size_t nbytes = ggml_nbytes(kg::TensorOf(part.tensor));
      void* dev = alloc(nbytes);
      kg::TensorOf(part.tensor)->data = dev;
      std::vector<std::uint16_t> host(nbytes / 2U);
      if (part.role == fmt::PartRole::kCodes) {
        for (auto& w : host) w = static_cast<std::uint16_t>(next_u64());
      } else if (part.role == fmt::PartRole::kInputSigns ||
                 part.role == fmt::PartRole::kOutputSigns) {
        const float mag = part.role == fmt::PartRole::kInputSigns
                              ? (1.0F / std::sqrt(static_cast<float>(k_dim)))
                              : 1.0F;
        for (auto& s : host) {
          const float v = (next_u64() & 1ULL) != 0ULL ? mag : -mag;
          s = ggml_fp32_to_fp16(v);
        }
      }
      ASSERT_EQ(cudaMemcpy(dev, host.data(), nbytes, cudaMemcpyHostToDevice), cudaSuccess);
    }
  }
  {
    std::vector<ggml_fp16_t> x_host(static_cast<std::size_t>(kTokens * kWidth));
    for (auto& v : x_host) {
      const float f = (static_cast<float>(next_u64() & 0xffffULL) / 32768.0F - 1.0F) * 20.0F;
      v = ggml_fp32_to_fp16(f);
    }
    void* x_dev = alloc(x_host.size() * sizeof(ggml_fp16_t));
    ASSERT_EQ(cudaMemcpy(x_dev, x_host.data(), x_host.size() * sizeof(ggml_fp16_t),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    kg::TensorOf(inputs[3].tensor)->data = x_dev;
  }
  {
    std::vector<std::int32_t> ids(static_cast<std::size_t>(kTokens * kTopK));
    std::vector<float> rw(static_cast<std::size_t>(kTokens * kTopK));
    for (int t = 0; t < kTokens; ++t) {
      for (int k = 0; k < kTopK; ++k) {
        ids[static_cast<std::size_t>(t * kTopK + k)] = (t + k) % kExperts;
        rw[static_cast<std::size_t>(t * kTopK + k)] = 0.05F + 0.01F * static_cast<float>(k);
      }
    }
    void* ids_dev = alloc(ids.size() * sizeof(std::int32_t));
    void* rw_dev = alloc(rw.size() * sizeof(float));
    ASSERT_EQ(
        cudaMemcpy(ids_dev, ids.data(), ids.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice),
        cudaSuccess);
    ASSERT_EQ(cudaMemcpy(rw_dev, rw.data(), rw.size() * sizeof(float), cudaMemcpyHostToDevice),
              cudaSuccess);
    kg::TensorOf(inputs[4].tensor)->data = ids_dev;
    kg::TensorOf(inputs[5].tensor)->data = rw_dev;
  }

  auto execution = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Checked(execution->CreateStream());
  const auto submission = Checked(execution->Submission(stream));
  const auto cuda_stream = static_cast<cudaStream_t>(submission.handle);
  const std::uint64_t persist_bytes = (*source)->persistent_bytes();
  void* persist_dev = alloc(persist_bytes);
  auto launch = (*source)->Launch(
      0, *execution, stream,
      {.base = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(persist_dev)),
       .bytes = persist_bytes});
  ASSERT_TRUE(launch);

  struct HeavyOverrideGuard {
    ~HeavyOverrideGuard() { ex::SetHeavyExpertRowsOverride(-1); }
  } guard;

  const std::size_t out_bytes = static_cast<std::size_t>(kTokens * kWidth) * sizeof(float);
  void* out_dev = alloc(out_bytes);
  kg::TensorOf(output.tensor)->data = out_dev;

  // Bind pure PromptMoE first so Runtime initializes its launch context.
  ex::SetHeavyExpertRowsOverride(0);
  auto call = (*source)->Lower(*implementation, node, inputs, output);
  ASSERT_TRUE(call) << llmp::test_support::Failed(call)->detail;

  const auto needed = (*call)->scratch_bytes();
  void* scratch_dev = alloc(needed);
  auto bound = (*call)->Bind(
      *implementation, **launch,
      {.base = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(scratch_dev)),
       .bytes = needed});
  ASSERT_TRUE(bound) << llmp::test_support::Failed(bound)->detail;
  EXPECT_TRUE((*call)->capturable(**launch));

  // Heavy-tier mode must remain uncapturable even after launch initialization.
  {
    ex::SetHeavyExpertRowsOverride(4);
    auto heavy_call = (*source)->Lower(*implementation, node, inputs, output);
    ASSERT_TRUE(heavy_call) << llmp::test_support::Failed(heavy_call)->detail;
    EXPECT_FALSE((*heavy_call)->capturable(**launch));
  }

  // First run executes eagerly (lazily zeroing locks), then capture and replay.
  ASSERT_TRUE((*bound)->Run(submission));
  ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
  std::vector<float> eager(static_cast<std::size_t>(kTokens * kWidth));
  ASSERT_EQ(cudaMemcpy(eager.data(), out_dev, out_bytes, cudaMemcpyDeviceToHost), cudaSuccess);

  cudaGraph_t graph = nullptr;
  ASSERT_EQ(cudaStreamBeginCapture(cuda_stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
  auto cap_run = (*bound)->Run(submission);
  ASSERT_EQ(cudaStreamEndCapture(cuda_stream, &graph), cudaSuccess);
  ASSERT_TRUE(cap_run) << cap_run.error().detail;

  cudaGraphExec_t exec = nullptr;
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
  for (int replay = 0; replay < 2; ++replay) {
    ASSERT_EQ(cudaMemsetAsync(out_dev, 0x7F, out_bytes, cuda_stream), cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(scratch_dev, 0x5A, needed, cuda_stream), cudaSuccess);
    ASSERT_EQ(cudaGraphLaunch(exec, cuda_stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
    std::vector<float> replayed(eager.size());
    ASSERT_EQ(cudaMemcpy(replayed.data(), out_dev, out_bytes, cudaMemcpyDeviceToHost), cudaSuccess);
    double sum_sq_err = 0.0;
    double sum_sq_ref = 0.0;
    for (std::size_t i = 0; i < replayed.size(); ++i) {
      ASSERT_TRUE(std::isfinite(replayed[i]));
      const double d = static_cast<double>(replayed[i]) - static_cast<double>(eager[i]);
      sum_sq_err += d * d;
      sum_sq_ref += static_cast<double>(eager[i]) * static_cast<double>(eager[i]);
    }
    EXPECT_GT(sum_sq_ref, 1.0);
    EXPECT_LT(std::sqrt(sum_sq_err / std::max(sum_sq_ref, 1e-12)), 1e-4);
  }
  EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
  EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
}

TEST(Exl3SelectedTest, Mxfp8DenseAndMoeFusedEndToEndParity) {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
    GTEST_SKIP() << "no CUDA device";
  }
  const auto facts = llmp::providers::QueryDeviceFacts(0);
  ASSERT_TRUE(facts);
  const std::uint32_t arch = facts->architecture / 10U;
  const std::uint32_t features = llmp::execution::FeaturesForArch(arch);
  if ((features & (llmp::execution::kHwFp8 | llmp::execution::kBlockScaledMma)) !=
      (llmp::execution::kHwFp8 | llmp::execution::kBlockScaledMma)) {
    GTEST_SKIP() << "device lacks HW FP8 + block-scaled MMA";
  }
  if (!ex::CompiledForDevice(arch)) {
    GTEST_SKIP() << "EXL3 kernels not compiled for this device";
  }
  auto source = ex::DeviceSelectedSource(0);
  ASSERT_TRUE(source) << source.error();
  namespace pl = llmp::planner;
  auto declarations = (*source)->Implementations();
  for (auto& impl : kg::Implementations()) declarations.push_back(std::move(impl));
  const auto registry = Checked(llmp::execution::Registry::Create(std::move(declarations)));
  const pl::DeviceFacts device{.device_class = std::format("sm_{}", arch), .arch = arch};

  auto free_dev = [](void* p) { EXPECT_EQ(cudaFree(p), cudaSuccess); };
  std::vector<std::unique_ptr<void, decltype(free_dev)>> allocations;
  const auto alloc = [&](std::uint64_t bytes) -> void* {
    void* p = nullptr;
    EXPECT_EQ(cudaMalloc(&p, std::max<std::uint64_t>(bytes, 256)), cudaSuccess);
    EXPECT_EQ(cudaMemset(p, 0, std::max<std::uint64_t>(bytes, 256)), cudaSuccess);
    AwaitLegacySetup();
    allocations.emplace_back(p, free_dev);
    return p;
  };
  const auto cosine = [](const std::vector<float>& a, const std::vector<float>& b) {
    EXPECT_EQ(a.size(), b.size());
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
      EXPECT_TRUE(std::isfinite(a[i]));
      EXPECT_TRUE(std::isfinite(b[i]));
      dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
      na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
      nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return (na == 0.0 || nb == 0.0) ? 0.0 : dot / (std::sqrt(na) * std::sqrt(nb));
  };

  auto execution = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Checked(execution->CreateStream());
  const auto submission = Checked(execution->Submission(stream));
  const auto cuda_stream = static_cast<cudaStream_t>(submission.handle);
  const std::uint64_t persist_bytes = (*source)->persistent_bytes();
  void* persist_dev = alloc(persist_bytes);
  auto launch = (*source)->Launch(
      0, *execution, stream,
      {.base = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(persist_dev)),
       .bytes = persist_bytes});
  ASSERT_TRUE(launch);

  std::uint64_t rng = 0x517cc1b727220a95ULL;
  const auto next_u64 = [&]() {
    rng ^= rng >> 12;
    rng ^= rng << 25;
    rng ^= rng >> 27;
    return rng * 0x2545F4914F6CDD1DULL;
  };

  pl::Policy with_mxfp8;
  with_mxfp8.numerical_candidates.push_back(ir::NumericalChange::kMxfp8ProductInput);

  // Part 1: Dense EXL3 linear (m = 128, k = 512, n = 512, mul1 K=4).
  {
    constexpr int kM = 128;
    constexpr int kK = 512;
    constexpr int kN = 512;
    const auto build_dense = [&](int m) {
      ir::Builder b;
      fmt::TensorFormat w_fmt{
          .encoding = Encoding::kExl3Trellis,
          .params = {.k_bits = 4, .codebook = fmt::Codebook::kMul1},
          .layout = fmt::Layout::kExl3Tiles,
          .shape = ir::ShapeOf({static_cast<unsigned>(kK), static_cast<unsigned>(kN)})};
      const auto w = b.Weight(w_fmt, ir::WeightRef{.component = 1, .role = 0});
      const auto x = b.Input(ir::Dense(
          Encoding::kF32, ir::ShapeOf({static_cast<unsigned>(kK), static_cast<unsigned>(m)})));
      const auto y = b.MatMul(w, x);
      b.Output(y);
      return Checked(std::move(b).Finish());
    };

    // m = 64 (< 128) must fall back to F16 even with candidate_numerics.
    {
      const auto small_plan = pl::Plan(build_dense(64), registry, device, with_mxfp8);
      ASSERT_TRUE(small_plan) << small_plan.error().detail;
      for (const auto& step : small_plan->steps) {
        if (!step.nodes.empty() &&
            small_plan->graph.node(step.nodes.front()).key == ir::Primitive(ir::Op::kMatMul)) {
          EXPECT_FALSE(registry.at(step.implementation).name.contains(".mxfp8"));
        }
      }
    }

    const auto f16_plan = pl::Plan(build_dense(kM), registry, device, pl::Policy{});
    ASSERT_TRUE(f16_plan) << f16_plan.error().detail;
    const auto mxfp8_plan = pl::Plan(build_dense(kM), registry, device, with_mxfp8);
    ASSERT_TRUE(mxfp8_plan) << mxfp8_plan.error().detail;

    const auto find_matmul_step = [](const pl::StepPlan& p) -> std::size_t {
      for (std::size_t i = 0; i < p.steps.size(); ++i) {
        if (!p.steps[i].nodes.empty() &&
            p.graph.node(p.steps[i].nodes.front()).key == ir::Primitive(ir::Op::kMatMul)) {
          return i;
        }
      }
      return p.steps.size();
    };
    const std::size_t f16_step = find_matmul_step(*f16_plan);
    const std::size_t mxfp8_step = find_matmul_step(*mxfp8_plan);
    ASSERT_LT(f16_step, f16_plan->steps.size());
    ASSERT_LT(mxfp8_step, mxfp8_plan->steps.size());
    const auto& f16_impl = registry.at(f16_plan->steps[f16_step].implementation);
    const auto& mxfp8_impl = registry.at(mxfp8_plan->steps[mxfp8_step].implementation);
    const auto& f16_node = f16_plan->graph.node(f16_plan->steps[f16_step].nodes.front());
    const auto& mxfp8_node = mxfp8_plan->graph.node(mxfp8_plan->steps[mxfp8_step].nodes.front());
    EXPECT_FALSE(f16_impl.name.contains(".mxfp8"));
    EXPECT_EQ(mxfp8_impl.name, "exl3.device.linear.mxfp8.f32_input");
    EXPECT_EQ(mxfp8_node.Params<ir::ProductParams>().arithmetic, ir::ProductArithmetic::kMxfp8F32);

    // Lower, bind, and execute both F16 baseline and MXFP8 candidate on GPU.
    auto arena = Checked(kg::TensorArena::Create(16));
    kg::SelectedOperand w_op;
    w_op.desc.format = {
        .encoding = Encoding::kExl3Trellis,
        .params = {.k_bits = 4, .codebook = fmt::Codebook::kMul1},
        .layout = fmt::Layout::kExl3Tiles,
        .shape = ir::ShapeOf({static_cast<unsigned>(kK), static_cast<unsigned>(kN)})};
    const auto extents = fmt::PartsOf(w_op.desc.format);
    for (const auto& extent : extents->parts()) {
      auto* t = ggml_new_tensor_1d(arena.context(), GGML_TYPE_I8,
                                   static_cast<std::int64_t>(extent.readable));
      void* dev = alloc(extent.readable);
      t->data = dev;
      std::vector<std::uint16_t> host(extent.readable / 2U);
      if (extent.role == fmt::PartRole::kCodes) {
        for (auto& v : host) v = static_cast<std::uint16_t>(next_u64());
      } else {
        const float mag = extent.role == fmt::PartRole::kInputSigns
                              ? (1.0F / std::sqrt(static_cast<float>(kK)))
                              : 1.0F;
        for (auto& v : host) {
          v = ggml_fp32_to_fp16((next_u64() & 1ULL) != 0ULL ? mag : -mag);
        }
      }
      ASSERT_EQ(cudaMemcpy(dev, host.data(), extent.readable, cudaMemcpyHostToDevice), cudaSuccess);
      w_op.parts.push_back({extent.role, kg::Ref(t)});
    }
    w_op.tensor = w_op.parts[0].tensor;

    std::vector<float> x_f32_host(static_cast<std::size_t>(kM * kK));
    std::vector<ggml_fp16_t> x_f16_host(static_cast<std::size_t>(kM * kK));
    for (std::size_t i = 0; i < x_f32_host.size(); ++i) {
      x_f32_host[i] = (static_cast<float>(next_u64() & 0xffffULL) / 32768.0F - 1.0F) * 2.0F;
      x_f16_host[i] = ggml_fp32_to_fp16(x_f32_host[i]);
    }
    void* x_f32_dev = alloc(x_f32_host.size() * sizeof(float));
    void* x_f16_dev = alloc(x_f16_host.size() * sizeof(ggml_fp16_t));
    ASSERT_EQ(cudaMemcpy(x_f32_dev, x_f32_host.data(), x_f32_host.size() * sizeof(float),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(x_f16_dev, x_f16_host.data(), x_f16_host.size() * sizeof(ggml_fp16_t),
                         cudaMemcpyHostToDevice),
              cudaSuccess);

    const auto make_dense_op = [&](int d0, int d1, Encoding enc, ggml_type gtype, void* dev) {
      kg::SelectedOperand op;
      op.desc.format =
          ir::Dense(enc, ir::ShapeOf({static_cast<unsigned>(d0), static_cast<unsigned>(d1)}));
      op.desc.nb = ir::NaturalStrides(op.desc.format);
      auto* t = ggml_new_tensor_2d(arena.context(), gtype, d0, d1);
      t->data = dev;
      op.tensor = kg::Ref(t);
      return op;
    };
    const auto run_dense = [&](const llmp::execution::Implementation& impl, const ir::Node& node,
                               bool x_is_f32) -> std::vector<float> {
      void* y_dev = alloc(static_cast<std::uint64_t>(kM * kN) * sizeof(float));
      std::array<kg::SelectedOperand, 2> ins{
          w_op,
          x_is_f32 ? make_dense_op(kK, kM, Encoding::kF32, GGML_TYPE_F32, x_f32_dev)
                   : make_dense_op(kK, kM, Encoding::kF16, GGML_TYPE_F16, x_f16_dev),
      };
      kg::SelectedOperand out_op = make_dense_op(kN, kM, Encoding::kF32, GGML_TYPE_F32, y_dev);
      auto call =
          (*source)->Lower(impl, node, ins, std::span<const kg::SelectedOperand>(&out_op, 1));
      EXPECT_TRUE(call) << llmp::test_support::Failed(call)->detail;
      const std::uint64_t sb = (*call)->scratch_bytes();
      void* s_dev = alloc(sb);
      auto bound = (*call)->Bind(
          impl, **launch,
          {.base = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(s_dev)),
           .bytes = sb});
      EXPECT_TRUE(bound) << llmp::test_support::Failed(bound)->detail;
      auto ran = (*bound)->Run(submission);
      EXPECT_TRUE(ran) << llmp::test_support::Failed(ran)->detail;
      EXPECT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
      std::vector<float> host(static_cast<std::size_t>(kM * kN));
      EXPECT_EQ(cudaMemcpy(host.data(), y_dev, host.size() * sizeof(float), cudaMemcpyDeviceToHost),
                cudaSuccess);
      return host;
    };

    const bool f16_takes_f32 = f16_impl.name.ends_with(".f32_input");
    const std::vector<float> ref_y = run_dense(f16_impl, f16_node, f16_takes_f32);
    const std::vector<float> mxfp8_y = run_dense(mxfp8_impl, mxfp8_node, true);
    EXPECT_GE(cosine(ref_y, mxfp8_y), 0.995);
  }

  // Part 2: Fused MoE EXL3 (m = 128, experts = 8, topk = 4, W = 512, F = 256, mul1 K=4).
  {
    constexpr int kTokens = 128;
    constexpr int kExperts = 8;
    constexpr int kTopK = 4;
    constexpr int kWidth = 512;
    constexpr int kHidden = 256;
    const auto build_moe = [&]() {
      ir::Builder b;
      fmt::TensorFormat gu_fmt{
          .encoding = Encoding::kExl3Trellis,
          .params = {.k_bits = 4, .codebook = fmt::Codebook::kMul1},
          .layout = fmt::Layout::kExl3Tiles,
          .shape = ir::ShapeOf({static_cast<unsigned>(kWidth), static_cast<unsigned>(kHidden),
                                static_cast<unsigned>(kExperts)})};
      fmt::TensorFormat d_fmt = gu_fmt;
      d_fmt.shape = ir::ShapeOf({static_cast<unsigned>(kHidden), static_cast<unsigned>(kWidth),
                                 static_cast<unsigned>(kExperts)});
      const auto wg =
          b.Weight(gu_fmt, ir::WeightRef{.component = 2, .role = 0, .expert_array = true});
      const auto wu =
          b.Weight(gu_fmt, ir::WeightRef{.component = 2, .role = 1, .expert_array = true});
      const auto wd =
          b.Weight(d_fmt, ir::WeightRef{.component = 2, .role = 2, .expert_array = true});
      const auto x = b.Input(
          ir::Dense(Encoding::kF16,
                    ir::ShapeOf({static_cast<unsigned>(kWidth), static_cast<unsigned>(kTokens)})));
      const auto ids = b.Input(
          ir::Dense(Encoding::kI32,
                    ir::ShapeOf({static_cast<unsigned>(kTopK), static_cast<unsigned>(kTokens)})));
      const auto rw = b.Input(
          ir::Dense(Encoding::kF32,
                    ir::ShapeOf({static_cast<unsigned>(kTopK), static_cast<unsigned>(kTokens)})));
      const auto x3 = b.Reshape(
          x, ir::ShapeOf({static_cast<unsigned>(kWidth), 1U, static_cast<unsigned>(kTokens)}));
      const auto g = b.MatMulId(wg, x3, ids);
      const auto u = b.MatMulId(wu, x3, ids);
      const auto act = b.Glu(g, u, ir::GluParams{.kind = ir::GluKind::kSwiGlu});
      const auto d = b.MatMulId(wd, act, ids);
      const auto y = b.ExpertReduce(d, rw, ids, {});
      b.Output(y);
      return Checked(std::move(b).Finish());
    };

    const auto f16_plan = pl::Plan(build_moe(), registry, device, pl::Policy{});
    ASSERT_TRUE(f16_plan) << f16_plan.error().detail;
    const auto fp8_plan = pl::Plan(build_moe(), registry, device, with_mxfp8);
    ASSERT_TRUE(fp8_plan) << fp8_plan.error().detail;

    const auto find_moe_step = [](const pl::StepPlan& p) -> std::size_t {
      for (std::size_t i = 0; i < p.steps.size(); ++i) {
        if (!p.steps[i].nodes.empty() && p.graph.node(p.steps[i].nodes.front()).key ==
                                             ir::Fused(ir::FusedKind::kRoutedExperts)) {
          return i;
        }
      }
      return p.steps.size();
    };
    const std::size_t f16_step = find_moe_step(*f16_plan);
    const std::size_t fp8_step = find_moe_step(*fp8_plan);
    ASSERT_LT(f16_step, f16_plan->steps.size());
    ASSERT_LT(fp8_step, fp8_plan->steps.size());
    const auto& f16_impl = registry.at(f16_plan->steps[f16_step].implementation);
    const auto& fp8_impl = registry.at(fp8_plan->steps[fp8_step].implementation);
    const auto& f16_node = f16_plan->graph.node(f16_plan->steps[f16_step].nodes.front());
    const auto& fp8_node = fp8_plan->graph.node(fp8_plan->steps[fp8_step].nodes.front());
    EXPECT_EQ(f16_impl.name, "exl3.device.moe.fused");
    EXPECT_EQ(fp8_impl.name, "exl3.device.moe.fused");
    EXPECT_EQ(f16_node.Params<ir::MoeExpertsParams>().glu.arithmetic,
              ir::ProductArithmetic::kImplementation);
    EXPECT_EQ(fp8_node.Params<ir::MoeExpertsParams>().glu.arithmetic,
              ir::ProductArithmetic::kMxfp8F32);

    auto arena = Checked(kg::TensorArena::Create(32));
    const auto make_trellis = [&](int k_dim, int n_dim) {
      kg::SelectedOperand op;
      op.desc.format = {
          .encoding = Encoding::kExl3Trellis,
          .params = {.k_bits = 4, .codebook = fmt::Codebook::kMul1},
          .layout = fmt::Layout::kExl3Tiles,
          .shape = ir::ShapeOf({static_cast<unsigned>(k_dim), static_cast<unsigned>(n_dim),
                                static_cast<unsigned>(kExperts)})};
      const auto extents = fmt::PartsOf(op.desc.format);
      for (const auto& extent : extents->parts()) {
        auto* t = ggml_new_tensor_1d(arena.context(), GGML_TYPE_I8,
                                     static_cast<std::int64_t>(extent.readable));
        void* dev = alloc(extent.readable);
        t->data = dev;
        std::vector<std::uint16_t> host(extent.readable / 2U);
        if (extent.role == fmt::PartRole::kCodes) {
          for (auto& v : host) v = static_cast<std::uint16_t>(next_u64());
        } else {
          const float mag = extent.role == fmt::PartRole::kInputSigns
                                ? (1.0F / std::sqrt(static_cast<float>(k_dim)))
                                : 1.0F;
          for (auto& v : host) {
            v = ggml_fp32_to_fp16((next_u64() & 1ULL) != 0ULL ? mag : -mag);
          }
        }
        EXPECT_EQ(cudaMemcpy(dev, host.data(), extent.readable, cudaMemcpyHostToDevice),
                  cudaSuccess);
        op.parts.push_back({extent.role, kg::Ref(t)});
      }
      op.tensor = op.parts[0].tensor;
      return op;
    };
    const auto make_dense_op = [&](int d0, int d1, Encoding enc, ggml_type gtype, void* dev) {
      kg::SelectedOperand op;
      op.desc.format =
          ir::Dense(enc, ir::ShapeOf({static_cast<unsigned>(d0), static_cast<unsigned>(d1)}));
      op.desc.nb = ir::NaturalStrides(op.desc.format);
      auto* t = ggml_new_tensor_2d(arena.context(), gtype, d0, d1);
      t->data = dev;
      op.tensor = kg::Ref(t);
      return op;
    };

    std::vector<ggml_fp16_t> x_host(static_cast<std::size_t>(kTokens * kWidth));
    for (auto& v : x_host) {
      v = ggml_fp32_to_fp16((static_cast<float>(next_u64() & 0xffffULL) / 32768.0F - 1.0F) * 2.0F);
    }
    void* x_dev = alloc(x_host.size() * sizeof(ggml_fp16_t));
    ASSERT_EQ(cudaMemcpy(x_dev, x_host.data(), x_host.size() * sizeof(ggml_fp16_t),
                         cudaMemcpyHostToDevice),
              cudaSuccess);

    std::vector<std::int32_t> ids_host(static_cast<std::size_t>(kTokens * kTopK));
    std::vector<float> rw_host(static_cast<std::size_t>(kTokens * kTopK));
    for (int t = 0; t < kTokens; ++t) {
      for (int u = 0; u < kTopK; ++u) {
        ids_host[static_cast<std::size_t>((t * kTopK) + u)] = (t + u) % kExperts;
        rw_host[static_cast<std::size_t>((t * kTopK) + u)] = 0.25F;
      }
    }
    void* ids_dev = alloc(ids_host.size() * sizeof(std::int32_t));
    void* rw_dev = alloc(rw_host.size() * sizeof(float));
    ASSERT_EQ(cudaMemcpy(ids_dev, ids_host.data(), ids_host.size() * sizeof(std::int32_t),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(rw_dev, rw_host.data(), rw_host.size() * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess);

    std::array<kg::SelectedOperand, 6> ins{
        make_trellis(kWidth, kHidden),
        make_trellis(kWidth, kHidden),
        make_trellis(kHidden, kWidth),
        make_dense_op(kWidth, kTokens, Encoding::kF16, GGML_TYPE_F16, x_dev),
        make_dense_op(kTopK, kTokens, Encoding::kI32, GGML_TYPE_I32, ids_dev),
        make_dense_op(kTopK, kTokens, Encoding::kF32, GGML_TYPE_F32, rw_dev),
    };

    const auto run_moe = [&](const llmp::execution::Implementation& impl,
                             const ir::Node& node) -> std::vector<float> {
      void* y_dev = alloc(static_cast<std::uint64_t>(kTokens * kWidth) * sizeof(float));
      kg::SelectedOperand out_op =
          make_dense_op(kWidth, kTokens, Encoding::kF32, GGML_TYPE_F32, y_dev);
      auto call =
          (*source)->Lower(impl, node, ins, std::span<const kg::SelectedOperand>(&out_op, 1));
      EXPECT_TRUE(call) << llmp::test_support::Failed(call)->detail;
      const std::uint64_t sb = (*call)->scratch_bytes();
      void* s_dev = alloc(sb);
      auto bound = (*call)->Bind(
          impl, **launch,
          {.base = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(s_dev)),
           .bytes = sb});
      EXPECT_TRUE(bound) << llmp::test_support::Failed(bound)->detail;
      auto ran = (*bound)->Run(submission);
      EXPECT_TRUE(ran) << llmp::test_support::Failed(ran)->detail;
      EXPECT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
      std::vector<float> host(static_cast<std::size_t>(kTokens * kWidth));
      EXPECT_EQ(cudaMemcpy(host.data(), y_dev, host.size() * sizeof(float), cudaMemcpyDeviceToHost),
                cudaSuccess);
      return host;
    };

    const std::vector<float> ref_y = run_moe(f16_impl, f16_node);
    const std::vector<float> fp8_y = run_moe(fp8_impl, fp8_node);
    EXPECT_GE(cosine(ref_y, fp8_y), 0.995);
  }
}

TEST(Exl3SelectedTest, Mxfp8DenseSiblingSharingParity) {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
    GTEST_SKIP() << "no CUDA device";
  }
  const auto facts = llmp::providers::QueryDeviceFacts(0);
  ASSERT_TRUE(facts);
  const std::uint32_t arch = facts->architecture / 10U;
  const std::uint32_t features = llmp::execution::FeaturesForArch(arch);
  if ((features & (llmp::execution::kHwFp8 | llmp::execution::kBlockScaledMma)) !=
      (llmp::execution::kHwFp8 | llmp::execution::kBlockScaledMma)) {
    GTEST_SKIP() << "device lacks HW FP8 + block-scaled MMA";
  }
  if (!ex::CompiledForDevice(arch)) {
    GTEST_SKIP() << "EXL3 kernels not compiled for this device";
  }
  auto source = ex::DeviceSelectedSource(0);
  ASSERT_TRUE(source) << source.error();
  namespace pl = llmp::planner;
  auto declarations = (*source)->Implementations();
  for (auto& impl : kg::Implementations()) declarations.push_back(std::move(impl));
  const auto registry = Checked(llmp::execution::Registry::Create(std::move(declarations)));
  const pl::DeviceFacts device{.device_class = std::format("sm_{}", arch), .arch = arch};

  auto free_dev = [](void* p) { EXPECT_EQ(cudaFree(p), cudaSuccess); };
  std::vector<std::unique_ptr<void, decltype(free_dev)>> allocations;
  const auto alloc = [&](std::uint64_t bytes) -> void* {
    void* p = nullptr;
    EXPECT_EQ(cudaMalloc(&p, std::max<std::uint64_t>(bytes, 256)), cudaSuccess);
    EXPECT_EQ(cudaMemset(p, 0, std::max<std::uint64_t>(bytes, 256)), cudaSuccess);
    AwaitLegacySetup();
    allocations.emplace_back(p, free_dev);
    return p;
  };

  auto execution = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Checked(execution->CreateStream());
  const auto submission = Checked(execution->Submission(stream));
  const auto cuda_stream = static_cast<cudaStream_t>(submission.handle);
  const std::uint64_t persist_bytes = (*source)->persistent_bytes();
  void* persist_dev = alloc(persist_bytes);
  auto launch = (*source)->Launch(
      0, *execution, stream,
      {.base = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(persist_dev)),
       .bytes = persist_bytes});
  ASSERT_TRUE(launch);

  constexpr int kM = 128;
  constexpr int kK = 512;
  constexpr std::array<int, 3> kNs{512, 256, 384};
  ir::Builder b;
  const auto x = b.Input(ir::Dense(
      Encoding::kF32, ir::ShapeOf({static_cast<unsigned>(kK), static_cast<unsigned>(kM)})));
  for (std::size_t i = 0; i < kNs.size(); ++i) {
    fmt::TensorFormat wf{
        .encoding = Encoding::kExl3Trellis,
        .params = {.k_bits = 4, .codebook = fmt::Codebook::kMul1},
        .layout = fmt::Layout::kExl3Tiles,
        .shape = ir::ShapeOf({static_cast<unsigned>(kK), static_cast<unsigned>(kNs[i])})};
    const auto w =
        b.Weight(wf, ir::WeightRef{.component = 1, .role = static_cast<std::uint16_t>(i)});
    b.Output(b.MatMul(w, x));
  }
  auto graph = Checked(std::move(b).Finish());

  pl::Policy with_mxfp8;
  with_mxfp8.numerical_candidates.push_back(ir::NumericalChange::kMxfp8ProductInput);
  const auto sib_plan = pl::Plan(std::move(graph), registry, device, with_mxfp8);
  ASSERT_TRUE(sib_plan) << sib_plan.error().detail;

  std::size_t sib_step = sib_plan->steps.size();
  for (std::size_t i = 0; i < sib_plan->steps.size(); ++i) {
    if (!sib_plan->steps[i].nodes.empty() &&
        sib_plan->graph.node(sib_plan->steps[i].nodes.front()).key ==
            ir::Fused(ir::FusedKind::kPreparedProducts)) {
      sib_step = i;
      break;
    }
  }
  ASSERT_LT(sib_step, sib_plan->steps.size());
  const auto& sib_impl = registry.at(sib_plan->steps[sib_step].implementation);
  const auto& sib_node = sib_plan->graph.node(sib_plan->steps[sib_step].nodes.front());
  EXPECT_EQ(sib_impl.name, "exl3.device.sibling3_linear.mxfp8");

  // Also find the standalone single-linear MXFP8 impl to compare bit-exact outputs.
  const auto source_impls = (*source)->Implementations();
  const auto single_it = std::ranges::find(source_impls, "exl3.device.linear.mxfp8.f32_input",
                                           &llmp::execution::Implementation::name);
  ASSERT_NE(single_it, source_impls.end());
  const auto& single_impl = *single_it;

  std::uint64_t rng = 0x9e3779b97f4a7c15ULL;
  const auto next_u64 = [&]() {
    rng ^= rng >> 12;
    rng ^= rng << 25;
    rng ^= rng >> 27;
    return rng * 0x2545F4914F6CDD1DULL;
  };

  auto arena = Checked(kg::TensorArena::Create(32));
  std::array<kg::SelectedOperand, 3> w_ops{};
  void* w1_trellis_dev = nullptr;
  for (std::size_t i = 0; i < kNs.size(); ++i) {
    w_ops[i].desc.format = {
        .encoding = Encoding::kExl3Trellis,
        .params = {.k_bits = 4, .codebook = fmt::Codebook::kMul1},
        .layout = fmt::Layout::kExl3Tiles,
        .shape = ir::ShapeOf({static_cast<unsigned>(kK), static_cast<unsigned>(kNs[i])})};
    const auto extents = fmt::PartsOf(w_ops[i].desc.format);
    for (const auto& extent : extents->parts()) {
      auto* t = ggml_new_tensor_1d(arena.context(), GGML_TYPE_I8,
                                   static_cast<std::int64_t>(extent.readable));
      void* dev = alloc(extent.readable);
      if (i == 1U && extent.role == fmt::PartRole::kCodes) w1_trellis_dev = dev;
      t->data = dev;
      std::vector<std::uint16_t> host(extent.readable / 2U);
      if (extent.role == fmt::PartRole::kCodes) {
        for (auto& v : host) v = static_cast<std::uint16_t>(next_u64());
      } else {
        const float mag = extent.role == fmt::PartRole::kInputSigns
                              ? (1.0F / std::sqrt(static_cast<float>(kK)))
                              : 1.0F;
        for (auto& v : host) {
          v = ggml_fp32_to_fp16((next_u64() & 1ULL) != 0ULL ? mag : -mag);
        }
      }
      ASSERT_EQ(cudaMemcpy(dev, host.data(), extent.readable, cudaMemcpyHostToDevice), cudaSuccess);
      w_ops[i].parts.push_back({extent.role, kg::Ref(t)});
    }
    w_ops[i].tensor = w_ops[i].parts[0].tensor;
  }

  std::vector<float> x_host(static_cast<std::size_t>(kM * kK));
  for (float& v : x_host) {
    v = (static_cast<float>(next_u64() & 0xffffU) / 32768.0F) - 1.0F;
  }
  void* x_dev = alloc(x_host.size() * sizeof(float));
  ASSERT_EQ(cudaMemcpy(x_dev, x_host.data(), x_host.size() * sizeof(float), cudaMemcpyHostToDevice),
            cudaSuccess);
  const auto make_dense = [&](int ne0, int ne1, void* dev) {
    auto* t = ggml_new_tensor_2d(arena.context(), GGML_TYPE_F32, ne0, ne1);
    t->data = dev;
    kg::SelectedOperand op;
    op.desc.format = ir::Dense(
        Encoding::kF32, ir::ShapeOf({static_cast<unsigned>(ne0), static_cast<unsigned>(ne1)}));
    op.desc.nb = ir::NaturalStrides(op.desc.format);
    op.tensor = kg::Ref(t);
    return op;
  };
  kg::SelectedOperand x_op = make_dense(kK, kM, x_dev);

  // Run fused 3-sibling MXFP8 call.
  std::array<void*, 3> sib_y_devs{};
  std::array<kg::SelectedOperand, 3> sib_outs{};
  for (std::size_t i = 0; i < kNs.size(); ++i) {
    sib_y_devs[i] = alloc(static_cast<std::uint64_t>(kM * kNs[i]) * sizeof(float));
    sib_outs[i] = make_dense(kNs[i], kM, sib_y_devs[i]);
  }
  const std::array<kg::SelectedOperand, 4> sib_ins{w_ops[0], w_ops[1], w_ops[2], x_op};
  auto sib_call = (*source)->Lower(sib_impl, sib_node, sib_ins, sib_outs);
  ASSERT_TRUE(sib_call) << llmp::test_support::Failed(sib_call)->detail;
  const std::uint64_t sib_sb = (*sib_call)->scratch_bytes();
  void* sib_s_dev = alloc(sib_sb);
  auto sib_bound = (*sib_call)->Bind(
      sib_impl, **launch,
      {.base = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(sib_s_dev)),
       .bytes = sib_sb});
  ASSERT_TRUE(sib_bound) << llmp::test_support::Failed(sib_bound)->detail;
  auto sib_ran = (*sib_bound)->Run(submission);
  ASSERT_TRUE(sib_ran) << llmp::test_support::Failed(sib_ran)->detail;
  ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);

  // Run 3 standalone single-linear MXFP8 calls and compare bit-exact outputs.
  std::uint64_t standalone_launches = 0;
  for (std::size_t i = 0; i < kNs.size(); ++i) {
    ir::Node single_node{};
    single_node.key = ir::Primitive(ir::Op::kMatMul);
    single_node.nsrc = 2;
    single_node.nout = 1;
    ir::ProductParams pp{};
    pp.arithmetic = ir::ProductArithmetic::kMxfp8F32;
    single_node.params = ir::ToBytes(pp);

    void* ref_y_dev = alloc(static_cast<std::uint64_t>(kM * kNs[i]) * sizeof(float));
    kg::SelectedOperand ref_out = make_dense(kNs[i], kM, ref_y_dev);
    const std::array<kg::SelectedOperand, 2> ins{w_ops[i], x_op};
    auto single_call = (*source)->Lower(single_impl, single_node, ins,
                                        std::span<const kg::SelectedOperand>(&ref_out, 1));
    ASSERT_TRUE(single_call) << llmp::test_support::Failed(single_call)->detail;
    standalone_launches += (*single_call)->launches();
    const std::uint64_t sb = (*single_call)->scratch_bytes();
    void* s_dev = alloc(sb);
    auto single_bound =
        (*single_call)
            ->Bind(single_impl, **launch,
                   {.base = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(s_dev)),
                    .bytes = sb});
    ASSERT_TRUE(single_bound) << llmp::test_support::Failed(single_bound)->detail;
    auto ran = (*single_bound)->Run(submission);
    ASSERT_TRUE(ran) << llmp::test_support::Failed(ran)->detail;
    ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);

    std::vector<float> sib_host(static_cast<std::size_t>(kM * kNs[i]));
    std::vector<float> ref_host(static_cast<std::size_t>(kM * kNs[i]));
    ASSERT_EQ(cudaMemcpy(sib_host.data(), sib_y_devs[i], sib_host.size() * sizeof(float),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(ref_host.data(), ref_y_dev, ref_host.size() * sizeof(float),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(sib_host, ref_host) << "sibling " << i << " output diverged from standalone MXFP8";
  }
  EXPECT_LT((*sib_call)->launches(), standalone_launches);

  // Negative checks: Bind must reject cross-sibling aliasing (y0 == y1, y1 == x, y0 == w1).
  {
    // 1. Aliased sibling outputs: y1 points to y0's device buffer.
    auto aliased_outs = sib_outs;
    aliased_outs[1] = make_dense(kNs[1], kM, sib_y_devs[0]);
    auto bad_call = (*source)->Lower(sib_impl, sib_node, sib_ins, aliased_outs);
    ASSERT_TRUE(bad_call) << llmp::test_support::Failed(bad_call)->detail;
    auto bad_bound = (*bad_call)->Bind(
        sib_impl, **launch,
        {.base = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(sib_s_dev)),
         .bytes = sib_sb});
    EXPECT_FALSE(bad_bound.has_value());

    // 2. Sibling i > 0 output overlapping input x (where x_already_quantized == true).
    auto x_overlap_outs = sib_outs;
    x_overlap_outs[1] = make_dense(kNs[1], kM, x_dev);
    auto bad_x_call = (*source)->Lower(sib_impl, sib_node, sib_ins, x_overlap_outs);
    ASSERT_TRUE(bad_x_call) << llmp::test_support::Failed(bad_x_call)->detail;
    auto bad_x_bound =
        (*bad_x_call)
            ->Bind(sib_impl, **launch,
                   {.base = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(sib_s_dev)),
                    .bytes = sib_sb});
    EXPECT_FALSE(bad_x_bound.has_value());

    // 3. Sibling 0 output overlapping sibling 1's weight buffer.
    auto w_overlap_outs = sib_outs;
    w_overlap_outs[0] = make_dense(kNs[0], kM, w1_trellis_dev);
    auto bad_w_call = (*source)->Lower(sib_impl, sib_node, sib_ins, w_overlap_outs);
    ASSERT_TRUE(bad_w_call) << llmp::test_support::Failed(bad_w_call)->detail;
    auto bad_w_bound =
        (*bad_w_call)
            ->Bind(sib_impl, **launch,
                   {.base = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(sib_s_dev)),
                    .bytes = sib_sb});
    EXPECT_FALSE(bad_w_bound.has_value());
  }
}

TEST(Exl3SelectedTest, Sibling2AcceptsDense12288AtM1UnderPdlOnly) {
  namespace execution = llmp::execution;
  namespace fmt = llmp::format;
  ex::PackedCapacity capacity{.arch = 121, .sms = 48};
  for (auto* table : {&capacity.gemm, &capacity.multi})
    for (auto& output : *table)
      for (auto& rate : output) rate.fill(capacity.sms);
  const auto source = ex::SelectedSource(ex::FrozenCache::k40G, {}, capacity, /*generic=*/true);
  ASSERT_TRUE(source) << (source ? "" : source.error());
  auto registry = execution::Registry::Create((*source)->Implementations());
  ASSERT_TRUE(registry);

  const auto has_sibling2 = [&](std::uint64_t rows, std::uint64_t n, std::uint32_t features) {
    fmt::EncodingParams wp{};
    wp.k_bits = 5;
    wp.codebook = fmt::Codebook::kMul1;
    std::array<execution::OperandFormat, 5> operands{{
        {.operand = 0,
         .encoding = fmt::Encoding::kExl3Trellis,
         .layout = fmt::Layout::kExl3Tiles,
         .params = wp,
         .ne = {4096, n, 1, 1}},
        {.operand = 1,
         .encoding = fmt::Encoding::kExl3Trellis,
         .layout = fmt::Layout::kExl3Tiles,
         .params = wp,
         .ne = {4096, n, 1, 1}},
        {.operand = 2,
         .encoding = fmt::Encoding::kF16,
         .layout = fmt::Layout::kDense,
         .ne = {4096, rows, 1, 1}},
        {.operand = execution::kOutputOperand,
         .encoding = fmt::Encoding::kF16,
         .layout = fmt::Layout::kDense,
         .ne = {n, rows, 1, 1}},
        {.operand = static_cast<std::uint8_t>(execution::kOutputOperand + 1),
         .encoding = fmt::Encoding::kF16,
         .layout = fmt::Layout::kDense,
         .ne = {n, rows, 1, 1}},
    }};
    ir::ProductParams params{};
    execution::CapabilityQuery q{.op = ir::Fused(ir::FusedKind::kPreparedProducts),
                                 .operands = operands,
                                 .rows = rows,
                                 .k = 4096,
                                 .n = n,
                                 .arch = 121,
                                 .features = features,
                                 .params = std::as_bytes(std::span(&params, 1))};
    const auto candidates = execution::Candidates(*registry, q);
    return std::ranges::any_of(candidates, [&](std::size_t idx) {
      return registry->at(idx).name == "exl3.device.sibling2_linear.mgemm";
    });
  };

  const std::uint32_t with_pdl = execution::kF16Mma | execution::kPdl;
  const std::uint32_t without_pdl = execution::kF16Mma;
  // M=1 with PDL accepts 4096x12288 dense FFN gate+up sibling fusion.
  EXPECT_TRUE(has_sibling2(1, 12288, with_pdl));
  // Without PDL or at M>1 or wider than 12288, 2-sibling fusion stays gated at min_n <= 4096.
  EXPECT_FALSE(has_sibling2(1, 12288, without_pdl));
  EXPECT_FALSE(has_sibling2(2, 12288, with_pdl));
  EXPECT_FALSE(has_sibling2(1, 16384, with_pdl));
  // Mid/small pairs (min_n <= 4096) remain accepted with or without PDL.
  EXPECT_TRUE(has_sibling2(1, 4096, without_pdl));
  EXPECT_TRUE(has_sibling2(2, 4096, with_pdl));
}

TEST(Exl3SelectedTest, MoeFusedAccumulateOutCapabilityAndParity) {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
    GTEST_SKIP() << "no CUDA device";
  }
  const auto facts = llmp::providers::QueryDeviceFacts(0);
  ASSERT_TRUE(facts);
  const std::uint32_t arch = facts->architecture / 10U;
  if (!ex::CompiledForDevice(arch)) {
    GTEST_SKIP() << "EXL3 kernels not compiled for this device";
  }
  auto source = ex::DeviceSelectedSource(0);
  ASSERT_TRUE(source) << source.error();
  const auto registry = Checked(llmp::execution::Registry::Create((*source)->Implementations()));

  constexpr int kWidth = 256;
  constexpr int kHidden = 128;
  constexpr int kExperts = 4;
  constexpr int kTopK = 2;
  constexpr int kTokens = 160;

  // 1. Capability check: exl3.device.moe.coop rejects operand 10 (y_init),
  //    while exl3.device.moe.fused accepts it.
  {
    ir::MoeExpertsParams params{};
    params.glu = ir::GluParams{.kind = ir::GluKind::kSwiGlu};
    params.hidden = kHidden;
    fmt::EncodingParams w_params{};
    w_params.k_bits = 4;
    w_params.codebook = fmt::Codebook::kMul1;
    const auto make_operands = [&](std::uint64_t rows) {
      return std::vector<llmp::execution::OperandFormat>{
          {.operand = 0,
           .encoding = Encoding::kExl3Trellis,
           .layout = fmt::Layout::kExl3Tiles,
           .params = w_params,
           .ne = {kWidth, kHidden, kExperts, 1}},
          {.operand = 1,
           .encoding = Encoding::kExl3Trellis,
           .layout = fmt::Layout::kExl3Tiles,
           .params = w_params,
           .ne = {kWidth, kHidden, kExperts, 1}},
          {.operand = 2,
           .encoding = Encoding::kExl3Trellis,
           .layout = fmt::Layout::kExl3Tiles,
           .params = w_params,
           .ne = {kHidden, kWidth, kExperts, 1}},
          {.operand = 3,
           .encoding = Encoding::kF16,
           .layout = fmt::Layout::kDense,
           .ne = {kWidth, rows, 1, 1}},
          {.operand = 4,
           .encoding = Encoding::kI32,
           .layout = fmt::Layout::kDense,
           .ne = {kTopK, rows, 1, 1}},
          {.operand = 5,
           .encoding = Encoding::kF32,
           .layout = fmt::Layout::kDense,
           .ne = {kTopK, rows, 1, 1}},
          {.operand = 10,
           .encoding = Encoding::kF32,
           .layout = fmt::Layout::kDense,
           .ne = {kWidth, rows, 1, 1}},
          {.operand = llmp::execution::kOutputOperand,
           .encoding = Encoding::kF32,
           .layout = fmt::Layout::kDense,
           .ne = {kWidth, rows, 1, 1}},
      };
    };
    const auto has_impl = [&](std::uint64_t rows, std::string_view name) {
      const auto ops = make_operands(rows);
      const llmp::execution::CapabilityQuery q{.op = ir::Fused(ir::FusedKind::kRoutedExperts),
                                               .operands = ops,
                                               .rows = rows,
                                               .k = kWidth,
                                               .n = kWidth,
                                               .arch = arch,
                                               .features = llmp::execution::FeaturesForArch(arch),
                                               .params = std::as_bytes(std::span(&params, 1))};
      const auto cands = llmp::execution::Candidates(registry, q);
      return std::ranges::any_of(cands,
                                 [&](std::size_t idx) { return registry.at(idx).name == name; });
    };
    EXPECT_FALSE(has_impl(4, "exl3.device.moe.coop"));
    EXPECT_TRUE(has_impl(kTokens, "exl3.device.moe.fused"));
  }

  // 2. End-to-end SelectedSource parity for 11-source aliased kRoutedExperts
  //    vs 6-source kRoutedExperts + y_init.
  auto free_dev = [](void* p) { EXPECT_EQ(cudaFree(p), cudaSuccess); };
  std::vector<std::unique_ptr<void, decltype(free_dev)>> allocations;
  const auto alloc = [&](std::uint64_t bytes) -> void* {
    void* p = nullptr;
    EXPECT_EQ(cudaMalloc(&p, std::max<std::uint64_t>(bytes, 256)), cudaSuccess);
    EXPECT_EQ(cudaMemset(p, 0, std::max<std::uint64_t>(bytes, 256)), cudaSuccess);
    AwaitLegacySetup();
    allocations.emplace_back(p, free_dev);
    return p;
  };
  auto execution = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Checked(execution->CreateStream());
  const auto submission = Checked(execution->Submission(stream));
  const auto cuda_stream = static_cast<cudaStream_t>(submission.handle);
  const std::uint64_t persist_bytes = (*source)->persistent_bytes();
  void* persist_dev = alloc(persist_bytes);
  auto launch = (*source)->Launch(
      0, *execution, stream,
      {.base = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(persist_dev)),
       .bytes = persist_bytes});
  ASSERT_TRUE(launch) << llmp::test_support::Failed(launch)->detail;

  std::uint64_t rng = 0x123456789abcdef0ULL;
  const auto next_u64 = [&]() {
    rng ^= rng >> 12U;
    rng ^= rng << 25U;
    rng ^= rng >> 27U;
    return rng * 2685821657736338717ULL;
  };

  auto arena = Checked(kg::TensorArena::Create(32));
  const auto make_trellis = [&](int k_dim, int n_dim) {
    kg::SelectedOperand op;
    op.desc.format = {
        .encoding = Encoding::kExl3Trellis,
        .params = {.k_bits = 4, .codebook = fmt::Codebook::kMul1},
        .layout = fmt::Layout::kExl3Tiles,
        .shape = ir::ShapeOf({static_cast<unsigned>(k_dim), static_cast<unsigned>(n_dim),
                              static_cast<unsigned>(kExperts)})};
    const auto extents = fmt::PartsOf(op.desc.format);
    for (const auto& extent : extents->parts()) {
      auto* t = ggml_new_tensor_1d(arena.context(), GGML_TYPE_I8,
                                   static_cast<std::int64_t>(extent.readable));
      void* dev = alloc(extent.readable);
      t->data = dev;
      std::vector<std::uint16_t> host(extent.readable / 2U);
      if (extent.role == fmt::PartRole::kCodes) {
        for (auto& v : host) v = static_cast<std::uint16_t>(next_u64());
      } else {
        const float mag = extent.role == fmt::PartRole::kInputSigns
                              ? (1.0F / std::sqrt(static_cast<float>(k_dim)))
                              : 1.0F;
        for (auto& v : host) {
          v = ggml_fp32_to_fp16((next_u64() & 1ULL) != 0ULL ? mag : -mag);
        }
      }
      EXPECT_EQ(cudaMemcpy(dev, host.data(), extent.readable, cudaMemcpyHostToDevice), cudaSuccess);
      op.parts.push_back({extent.role, kg::Ref(t)});
    }
    op.tensor = op.parts[0].tensor;
    return op;
  };
  const auto make_dense_op = [&](int d0, int d1, Encoding enc, ggml_type gtype, void* dev) {
    kg::SelectedOperand op;
    op.desc.format =
        ir::Dense(enc, ir::ShapeOf({static_cast<unsigned>(d0), static_cast<unsigned>(d1)}));
    op.desc.nb = ir::NaturalStrides(op.desc.format);
    auto* t = ggml_new_tensor_2d(arena.context(), gtype, d0, d1);
    t->data = dev;
    op.tensor = kg::Ref(t);
    return op;
  };

  const auto wg_op = make_trellis(kWidth, kHidden);
  const auto wu_op = make_trellis(kWidth, kHidden);
  const auto wd_op = make_trellis(kHidden, kWidth);

  std::vector<std::uint16_t> x_host(static_cast<std::size_t>(kTokens) * kWidth);
  for (auto& v : x_host) {
    v = ggml_fp32_to_fp16((static_cast<float>(next_u64() % 1000U) / 1000.0F) - 0.5F);
  }
  void* x_dev = alloc(x_host.size() * sizeof(std::uint16_t));
  ASSERT_EQ(cudaMemcpy(x_dev, x_host.data(), x_host.size() * sizeof(std::uint16_t),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  std::vector<std::int32_t> ids_host(static_cast<std::size_t>(kTokens) * kTopK);
  std::vector<float> rw_host(static_cast<std::size_t>(kTokens) * kTopK);
  for (int t = 0; t < kTokens; ++t) {
    for (int k = 0; k < kTopK; ++k) {
      const std::size_t idx = (static_cast<std::size_t>(t) * kTopK) + static_cast<std::size_t>(k);
      ids_host[idx] = (t + k) % kExperts;
      rw_host[idx] = 0.25F + (0.25F * static_cast<float>(k));
    }
  }
  void* ids_dev = alloc(ids_host.size() * sizeof(std::int32_t));
  void* rw_dev = alloc(rw_host.size() * sizeof(float));
  ASSERT_EQ(cudaMemcpy(ids_dev, ids_host.data(), ids_host.size() * sizeof(std::int32_t),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(rw_dev, rw_host.data(), rw_host.size() * sizeof(float), cudaMemcpyHostToDevice),
      cudaSuccess);

  const std::size_t out_elems = static_cast<std::size_t>(kTokens) * kWidth;
  std::vector<float> y_init_host(out_elems);
  for (std::size_t i = 0; i < out_elems; ++i) {
    y_init_host[i] = (static_cast<float>(next_u64() % 2000U) / 500.0F) - 2.0F;
  }
  void* y_ref_dev = alloc(out_elems * sizeof(float));
  void* y_acc_dev = alloc(out_elems * sizeof(float));
  ASSERT_EQ(
      cudaMemcpy(y_acc_dev, y_init_host.data(), out_elems * sizeof(float), cudaMemcpyHostToDevice),
      cudaSuccess);
  AwaitLegacySetup();

  const auto x_op = make_dense_op(kWidth, kTokens, Encoding::kF16, GGML_TYPE_F16, x_dev);
  const auto ids_op = make_dense_op(kTopK, kTokens, Encoding::kI32, GGML_TYPE_I32, ids_dev);
  const auto rw_op = make_dense_op(kTopK, kTokens, Encoding::kF32, GGML_TYPE_F32, rw_dev);
  const auto y_ref_op = make_dense_op(kWidth, kTokens, Encoding::kF32, GGML_TYPE_F32, y_ref_dev);
  const auto y_acc_op = make_dense_op(kWidth, kTokens, Encoding::kF32, GGML_TYPE_F32, y_acc_dev);

  const llmp::execution::Implementation* fused_impl = nullptr;
  for (std::size_t i = 0; i < registry.size(); ++i) {
    if (registry.at(i).name == "exl3.device.moe.fused") {
      fused_impl = &registry.at(i);
      break;
    }
  }
  ASSERT_NE(fused_impl, nullptr);

  const auto run_call = [&](std::span<const kg::SelectedOperand> ins,
                            const kg::SelectedOperand& out_op) {
    ir::Node node;
    node.key = ir::Fused(ir::FusedKind::kRoutedExperts);
    node.nsrc = static_cast<std::uint8_t>(ins.size());
    node.nout = 1;
    ir::MoeExpertsParams p{};
    p.glu = ir::GluParams{.kind = ir::GluKind::kSwiGlu};
    p.hidden = kHidden;
    node.params = ir::ToBytes(p);
    const std::array<kg::SelectedOperand, 1> outs{out_op};
    auto call = (*source)->Lower(*fused_impl, node, ins, outs);
    ASSERT_TRUE(call) << llmp::test_support::Failed(call)->detail;
    const std::uint64_t sb = (*call)->scratch_bytes();
    void* scratch_dev = sb > 0 ? alloc(sb) : nullptr;
    auto bound = (*call)->Bind(
        *fused_impl, **launch,
        {.base = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(scratch_dev)),
         .bytes = sb});
    ASSERT_TRUE(bound) << llmp::test_support::Failed(bound)->detail;
    auto ran = (*bound)->Run(submission);
    ASSERT_TRUE(ran) << llmp::test_support::Failed(ran)->detail;
    ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
  };

  const std::array<kg::SelectedOperand, 6> ins_ref{wg_op, wu_op, wd_op, x_op, ids_op, rw_op};
  run_call(ins_ref, y_ref_op);

  const kg::SelectedOperand empty_op{};
  const std::array<kg::SelectedOperand, 11> ins_acc{
      wg_op, wu_op, wd_op, x_op, ids_op, rw_op, empty_op, empty_op, empty_op, empty_op, y_acc_op};
  run_call(ins_acc, y_acc_op);

  std::vector<float> routed_host(out_elems);
  std::vector<float> acc_host(out_elems);
  ASSERT_EQ(
      cudaMemcpy(routed_host.data(), y_ref_dev, out_elems * sizeof(float), cudaMemcpyDeviceToHost),
      cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(acc_host.data(), y_acc_dev, out_elems * sizeof(float), cudaMemcpyDeviceToHost),
      cudaSuccess);

  float max_err = 0.0F;
  for (std::size_t i = 0; i < out_elems; ++i) {
    ASSERT_TRUE(std::isfinite(acc_host[i]));
    max_err = std::max(max_err, std::fabs(acc_host[i] - (y_init_host[i] + routed_host[i])));
  }
  EXPECT_LE(max_err, 1e-4F) << "max_err=" << max_err;
}

TEST(Exl3SelectedTest, Mxfp8PrequantizedDirectProducerParity) {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
    GTEST_SKIP() << "no CUDA device available";
  }
  cudaDeviceProp prop{};
  ASSERT_EQ(cudaGetDeviceProperties(&prop, 0), cudaSuccess);
  const auto arch = static_cast<std::uint32_t>((prop.major * 10) + prop.minor);
  if (!ex::DenseMxfp8Supported(llmp::execution::FeaturesForArch(arch))) {
    GTEST_SKIP() << "device lacks HW FP8 / block-scaled MMA for MXFP8";
  }

  auto execution = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream_id = Checked(execution->CreateStream());
  const auto submission = Checked(execution->Submission(stream_id));
  auto* const cuda_stream = static_cast<cudaStream_t>(submission.handle);

  auto source = ex::DeviceSelectedSource(0);
  ASSERT_TRUE(source) << source.error();
  const auto source_impls = (*source)->Implementations();
  const auto find_impl = [&](std::string_view name) -> const llmp::execution::Implementation* {
    const auto it = std::ranges::find(source_impls, name, &llmp::execution::Implementation::name);
    return it == source_impls.end() ? nullptr : &*it;
  };
  const auto* lin_impl = find_impl("exl3.device.linear.mxfp8.f32_input");
  const auto* sib2_impl = find_impl("exl3.device.sibling2_linear.mxfp8");
  ASSERT_NE(lin_impl, nullptr);
  ASSERT_NE(sib2_impl, nullptr);

  auto free_dev = [](void* p) { (void)cudaFree(p); };
  std::vector<std::unique_ptr<void, decltype(free_dev)>> allocations;
  const auto alloc = [&](std::uint64_t bytes) -> void* {
    void* p = nullptr;
    EXPECT_EQ(cudaMalloc(&p, std::max<std::uint64_t>(bytes, 256U)), cudaSuccess);
    AwaitLegacySetup();  // the uploads before it have landed
    allocations.emplace_back(p, free_dev);
    return p;
  };

  const std::uint64_t persist_bytes = (*source)->persistent_bytes();
  void* persist_dev = persist_bytes > 0 ? alloc(persist_bytes) : nullptr;
  auto exl3_launch = (*source)->Launch(
      0, *execution, stream_id,
      {.base = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(persist_dev)),
       .bytes = persist_bytes});
  if (!exl3_launch) {
    FAIL() << exl3_launch.error().detail;
    return;
  }
  auto& exl3_ctx = **exl3_launch;

  constexpr std::uint64_t kGgmlWs = 8ULL << 20;
  void* ggml_ws_dev = alloc(kGgmlWs);
  auto ggml_launch = kg::LaunchContext::Create(
      0, *execution, stream_id,
      {.base = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(ggml_ws_dev)),
       .size = llmp::base::Bytes(kGgmlWs)});
  if (!ggml_launch) {
    FAIL() << ggml_launch.error().detail;
    return;
  }
  auto& ggml_ctx = **ggml_launch;

  std::uint64_t rng = 0x51a7b3d9e2f104c5ULL;
  const auto next_u64 = [&]() {
    rng ^= rng >> 12;
    rng ^= rng << 25;
    rng ^= rng >> 27;
    return rng * 2685821657736338717ULL;
  };
  const auto next_f32 = [&](float scale) {
    return ((static_cast<float>(next_u64() & 0xffffULL) / 32768.0F) - 1.0F) * scale;
  };

  constexpr int kM = 128;
  constexpr int kK = 512;
  constexpr int kN = 256;
  auto arena = Checked(kg::TensorArena::Create(128));

  const auto make_weight = [&]() {
    kg::SelectedOperand w_op;
    w_op.desc.format = {
        .encoding = Encoding::kExl3Trellis,
        .params = {.k_bits = 4, .codebook = fmt::Codebook::kMul1},
        .layout = fmt::Layout::kExl3Tiles,
        .shape = ir::ShapeOf({static_cast<unsigned>(kK), static_cast<unsigned>(kN)})};
    const auto extents = fmt::PartsOf(w_op.desc.format);
    for (const auto& extent : extents->parts()) {
      auto* t = ggml_new_tensor_1d(arena.context(), GGML_TYPE_I8,
                                   static_cast<std::int64_t>(extent.readable));
      void* dev = alloc(extent.readable);
      t->data = dev;
      std::vector<std::uint16_t> host(extent.readable / 2U);
      if (extent.role == fmt::PartRole::kCodes) {
        for (auto& v : host) v = static_cast<std::uint16_t>(next_u64());
      } else {
        const float mag = extent.role == fmt::PartRole::kInputSigns
                              ? (1.0F / std::sqrt(static_cast<float>(kK)))
                              : 1.0F;
        for (auto& v : host) {
          v = ggml_fp32_to_fp16((next_u64() & 1ULL) != 0ULL ? mag : -mag);
        }
      }
      EXPECT_EQ(cudaMemcpy(dev, host.data(), extent.readable, cudaMemcpyHostToDevice), cudaSuccess);
      w_op.parts.push_back({extent.role, kg::Ref(t)});
    }
    w_op.tensor = w_op.parts[0].tensor;
    return w_op;
  };

  const auto w0 = make_weight();
  const auto w1 = make_weight();

  const auto make_dense_f32_op = [&](int d0, int d1, void* dev) {
    kg::SelectedOperand op;
    op.desc.format = ir::Dense(Encoding::kF32,
                               ir::ShapeOf({static_cast<unsigned>(d0), static_cast<unsigned>(d1)}));
    op.desc.nb = ir::NaturalStrides(op.desc.format);
    auto* t = ggml_new_tensor_2d(arena.context(), GGML_TYPE_F32, d0, d1);
    t->data = dev;
    op.tensor = kg::Ref(t);
    return op;
  };
  const auto make_prequant_op = [&](int d0, int d1, ggml_tensor* i8_tensor) {
    kg::SelectedOperand op;
    op.desc.format = ir::Dense(Encoding::kF32,
                               ir::ShapeOf({static_cast<unsigned>(d0), static_cast<unsigned>(d1)}));
    op.desc.nb = ir::NaturalStrides(op.desc.format);
    op.tensor = kg::Ref(i8_tensor);
    return op;
  };

  ir::Node lin_node;
  lin_node.key = ir::Primitive(ir::Op::kMatMul);
  lin_node.nsrc = 2;
  lin_node.nout = 1;
  lin_node.params = ir::ToBytes(ir::ProductParams{.arithmetic = ir::ProductArithmetic::kMxfp8F32});

  ir::Node sib2_node;
  sib2_node.key = ir::Fused(ir::FusedKind::kPreparedProducts);
  sib2_node.nsrc = 3;
  sib2_node.nout = 2;
  sib2_node.params = ir::ToBytes(ir::ProductParams{.arithmetic = ir::ProductArithmetic::kMxfp8F32});

  const auto run_lin = [&](const kg::SelectedOperand& x_op, std::uint64_t* out_scratch = nullptr,
                           std::uint64_t* out_launches = nullptr) -> std::vector<float> {
    void* y_dev = alloc(static_cast<std::uint64_t>(kM * kN) * sizeof(float));
    const std::array<kg::SelectedOperand, 2> ins{w0, x_op};
    const kg::SelectedOperand out_op = make_dense_f32_op(kN, kM, y_dev);
    auto call = (*source)->Lower(*lin_impl, lin_node, ins, std::span(&out_op, 1));
    EXPECT_TRUE(call) << llmp::test_support::Failed(call)->detail;
    const std::uint64_t sb = (*call)->scratch_bytes();
    if (out_scratch != nullptr) *out_scratch = sb;
    if (out_launches != nullptr) *out_launches = (*call)->launches();
    void* s_dev = alloc(sb);
    auto bound = (*call)->Bind(
        *lin_impl, exl3_ctx,
        {.base = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(s_dev)), .bytes = sb});
    EXPECT_TRUE(bound) << llmp::test_support::Failed(bound)->detail;
    auto ran = (*bound)->Run(submission);
    EXPECT_TRUE(ran) << llmp::test_support::Failed(ran)->detail;
    EXPECT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
    std::vector<float> host(static_cast<std::size_t>(kM * kN));
    EXPECT_EQ(cudaMemcpy(host.data(), y_dev, host.size() * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);
    return host;
  };

  const auto run_sib2 = [&](const kg::SelectedOperand& x_op, std::uint64_t* out_scratch = nullptr,
                            std::uint64_t* out_launches =
                                nullptr) -> std::pair<std::vector<float>, std::vector<float>> {
    void* y0_dev = alloc(static_cast<std::uint64_t>(kM * kN) * sizeof(float));
    void* y1_dev = alloc(static_cast<std::uint64_t>(kM * kN) * sizeof(float));
    const std::array<kg::SelectedOperand, 3> ins{w0, w1, x_op};
    const std::array<kg::SelectedOperand, 2> outs{make_dense_f32_op(kN, kM, y0_dev),
                                                  make_dense_f32_op(kN, kM, y1_dev)};
    auto call = (*source)->Lower(*sib2_impl, sib2_node, ins, outs);
    EXPECT_TRUE(call) << llmp::test_support::Failed(call)->detail;
    const std::uint64_t sb = (*call)->scratch_bytes();
    if (out_scratch != nullptr) *out_scratch = sb;
    if (out_launches != nullptr) *out_launches = (*call)->launches();
    void* s_dev = alloc(sb);
    auto bound = (*call)->Bind(
        *sib2_impl, exl3_ctx,
        {.base = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(s_dev)), .bytes = sb});
    EXPECT_TRUE(bound) << llmp::test_support::Failed(bound)->detail;
    auto ran = (*bound)->Run(submission);
    EXPECT_TRUE(ran) << llmp::test_support::Failed(ran)->detail;
    EXPECT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
    std::vector<float> h0(static_cast<std::size_t>(kM * kN));
    std::vector<float> h1(static_cast<std::size_t>(kM * kN));
    EXPECT_EQ(cudaMemcpy(h0.data(), y0_dev, h0.size() * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(cudaMemcpy(h1.data(), y1_dev, h1.size() * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);
    return {std::move(h0), std::move(h1)};
  };

  const auto max_abs_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
    EXPECT_EQ(a.size(), b.size());
    float m = 0.0F;
    for (std::size_t i = 0; i < a.size(); ++i) {
      EXPECT_TRUE(std::isfinite(a[i]));
      EXPECT_TRUE(std::isfinite(b[i]));
      m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
  };

  // Part 1: GdnNormGate direct MXFP8 (GGML_TYPE_I8) -> exl3.device.linear.mxfp8.f32_input.
  {
    constexpr int kD = 128;
    constexpr int kHeads = kK / kD;
    std::vector<float> o_h(static_cast<std::size_t>(kK * kM));
    std::vector<float> w_h(kD);
    std::vector<float> z_h(static_cast<std::size_t>(kK * kM));
    for (float& v : o_h) v = next_f32(1.5F);
    for (float& v : w_h) v = 0.5F + std::fabs(next_f32(0.5F));
    for (float& v : z_h) v = next_f32(1.5F);

    auto* o_t = ggml_new_tensor_3d(arena.context(), GGML_TYPE_F32, kD, kHeads, kM);
    auto* w_t = ggml_new_tensor_1d(arena.context(), GGML_TYPE_F32, kD);
    auto* z_t = ggml_new_tensor_2d(arena.context(), GGML_TYPE_F32, kK, kM);
    o_t->data = alloc(ggml_nbytes(o_t));
    w_t->data = alloc(ggml_nbytes(w_t));
    z_t->data = alloc(ggml_nbytes(z_t));
    ASSERT_EQ(cudaMemcpy(o_t->data, o_h.data(), ggml_nbytes(o_t), cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(w_t->data, w_h.data(), ggml_nbytes(w_t), cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(z_t->data, z_h.data(), ggml_nbytes(z_t), cudaMemcpyHostToDevice),
              cudaSuccess);

    auto* ng_f32 = kg::GdnNormGate(arena.context(), o_t, w_t, z_t, 1e-5F, GGML_TYPE_F32, 0);
    auto* ng_i8 = kg::GdnNormGate(arena.context(), o_t, w_t, z_t, 1e-5F, GGML_TYPE_I8, 0);
    ng_f32->data = alloc(ggml_nbytes(ng_f32));
    ng_i8->data = alloc(ggml_nbytes(ng_i8));
    ASSERT_TRUE(kg::RunGdnNormGate(ggml_ctx, ng_f32));
    ASSERT_TRUE(kg::RunGdnNormGate(ggml_ctx, ng_i8));
    ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);

    std::uint64_t sb_f32 = 0;
    std::uint64_t sb_i8 = 0;
    std::uint64_t l_f32 = 0;
    std::uint64_t l_i8 = 0;
    const auto y_f32 = run_lin(make_dense_f32_op(kK, kM, ng_f32->data), &sb_f32, &l_f32);
    const auto y_i8 = run_lin(make_prequant_op(kK, kM, ng_i8), &sb_i8, &l_i8);
    EXPECT_LT(sb_i8, sb_f32);
    EXPECT_EQ(l_i8 + 1U, l_f32);
    EXPECT_LE(max_abs_diff(y_f32, y_i8), 1e-4F);
  }

  // Part 2: SinkhornCorridor (mxfp8_normed = 1U MXFP8-only & 2U Dual F32+MXFP8) ->
  // exl3.device.linear.mxfp8.f32_input & exl3.device.sibling2_linear.mxfp8.
  {
    constexpr std::uint32_t kHc = 4;
    constexpr int kMix = 24;
    std::vector<float> x_h(static_cast<std::size_t>(kK * kHc * kM));
    std::vector<float> fn_h(static_cast<std::size_t>(kK * kHc * kMix));
    std::vector<float> scale_h = {0.25F, 0.25F, 0.25F};
    std::vector<float> base_h(kMix);
    std::vector<float> norm_h(kK);
    for (float& v : x_h) v = next_f32(1.0F);
    for (float& v : fn_h) v = next_f32(0.05F);
    for (float& v : base_h) v = next_f32(0.1F);
    for (float& v : norm_h) v = 0.5F + std::fabs(next_f32(0.5F));

    auto* x_t = ggml_new_tensor_3d(arena.context(), GGML_TYPE_F32, kK, kHc, kM);
    auto* fn_t =
        ggml_new_tensor_2d(arena.context(), GGML_TYPE_F32,
                           static_cast<std::int64_t>(kK) * static_cast<std::int64_t>(kHc), kMix);
    auto* sc_t = ggml_new_tensor_1d(arena.context(), GGML_TYPE_F32, 3);
    auto* ba_t = ggml_new_tensor_1d(arena.context(), GGML_TYPE_F32, kMix);
    auto* no_t = ggml_new_tensor_1d(arena.context(), GGML_TYPE_F32, kK);
    for (auto* t : {x_t, fn_t, sc_t, ba_t, no_t}) t->data = alloc(ggml_nbytes(t));
    ASSERT_EQ(cudaMemcpy(x_t->data, x_h.data(), ggml_nbytes(x_t), cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(fn_t->data, fn_h.data(), ggml_nbytes(fn_t), cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(sc_t->data, scale_h.data(), ggml_nbytes(sc_t), cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(ba_t->data, base_h.data(), ggml_nbytes(ba_t), cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(no_t->data, norm_h.data(), ggml_nbytes(no_t), cudaMemcpyHostToDevice),
              cudaSuccess);

    const auto run_corridor = [&](std::uint32_t mxfp8_mode) {
      const kg::SinkhornCorridorParams cp{.rms_eps = 1e-5F,
                                          .hc_eps = 1e-6F,
                                          .streams = kHc,
                                          .iterations = 10,
                                          .has_post = 0,
                                          .f16_normed = 0,
                                          .bf16_h_out = 0,
                                          .mxfp8_normed = mxfp8_mode};
      auto* blob =
          kg::SinkhornCorridorInitCompact(arena.context(), x_t, fn_t, sc_t, ba_t, no_t, cp);
      EXPECT_NE(blob, nullptr);
      blob->data = alloc(ggml_nbytes(blob));
      EXPECT_TRUE(kg::RunSinkhornCorridor(ggml_ctx, blob));
      EXPECT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
      return blob;
    };

    auto* blob_f32 = run_corridor(0U);
    auto* blob_mxfp8 = run_corridor(1U);
    auto* blob_dual = run_corridor(2U);

    const auto lay_f32 = kg::SinkhornCorridorShape(kK, kHc, kM, false, false, false, false, 0U);
    const auto lay_mxfp8 = kg::SinkhornCorridorShape(kK, kHc, kM, false, false, false, false, 1U);
    const auto lay_dual = kg::SinkhornCorridorShape(kK, kHc, kM, false, false, false, false, 2U);
    if (!lay_f32 || !lay_mxfp8 || !lay_dual) {
      FAIL() << "SinkhornCorridorShape returned nullopt";
      return;
    }
    const auto& lf32 = *lay_f32;
    const auto& lmxfp8 = *lay_mxfp8;
    const auto& ldual = *lay_dual;

    const std::uint64_t mxfp8_bytes = ex::DenseMxfp8InputScratchBytes(kM, kK);
    const auto make_i8_view = [&](ggml_tensor* blob, std::uint64_t off) {
      auto* v =
          ggml_new_tensor_1d(arena.context(), GGML_TYPE_I8, static_cast<std::int64_t>(mxfp8_bytes));
      v->data = static_cast<std::byte*>(blob->data) + off;
      return v;
    };

    void* f32_normed_ptr = static_cast<std::byte*>(blob_f32->data) + lf32.normed_off;
    void* dual_f32_normed_ptr = static_cast<std::byte*>(blob_dual->data) + ldual.normed_off;
    auto* mxfp8_only_view = make_i8_view(blob_mxfp8, lmxfp8.normed_mxfp8_off);
    auto* dual_mxfp8_view = make_i8_view(blob_dual, ldual.normed_mxfp8_off);

    // Verify Dual mode's F32 normed matches F32-only baseline.
    std::vector<float> f32_norm(static_cast<std::size_t>(kK * kM));
    std::vector<float> dual_norm(static_cast<std::size_t>(kK * kM));
    ASSERT_EQ(cudaMemcpy(f32_norm.data(), f32_normed_ptr, f32_norm.size() * sizeof(float),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(dual_norm.data(), dual_f32_normed_ptr, dual_norm.size() * sizeof(float),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_LE(max_abs_diff(f32_norm, dual_norm), 1e-4F);

    // Linear MXFP8 parity (MXFP8-only and Dual).
    const auto y_ref = run_lin(make_dense_f32_op(kK, kM, f32_normed_ptr));
    const auto y_mxfp8 = run_lin(make_prequant_op(kK, kM, mxfp8_only_view));
    const auto y_dual = run_lin(make_prequant_op(kK, kM, dual_mxfp8_view));
    EXPECT_LE(max_abs_diff(y_ref, y_mxfp8), 1e-4F);
    EXPECT_LE(max_abs_diff(y_ref, y_dual), 1e-4F);

    // Sibling2 MXFP8 parity + scratch/launch reduction.
    std::uint64_t sib_sb_f32 = 0;
    std::uint64_t sib_sb_i8 = 0;
    std::uint64_t sib_l_f32 = 0;
    std::uint64_t sib_l_i8 = 0;
    const auto [s0_ref, s1_ref] =
        run_sib2(make_dense_f32_op(kK, kM, f32_normed_ptr), &sib_sb_f32, &sib_l_f32);
    const auto [s0_i8, s1_i8] =
        run_sib2(make_prequant_op(kK, kM, mxfp8_only_view), &sib_sb_i8, &sib_l_i8);
    EXPECT_LT(sib_sb_i8, sib_sb_f32);
    EXPECT_EQ(sib_l_i8 + 1U, sib_l_f32);
    EXPECT_LE(max_abs_diff(s0_ref, s0_i8), 1e-4F);
    EXPECT_LE(max_abs_diff(s1_ref, s1_i8), 1e-4F);
  }
}

TEST(Exl3SelectedTest, PrefetchSpansCoversDenseKindsAndSkipsHugeLmHeadAndMoeCoop) {
  auto packed = ex::QueryPackedCapacity(0);
  auto gemv = ex::QueryGemvCapacity(0);
  ASSERT_TRUE(packed) << packed.error();
  ASSERT_TRUE(gemv) << gemv.error();
  auto created = ex::SelectedSource(ex::FrozenCache::k40G, *gemv, *packed, true);
  ASSERT_TRUE(created) << created.error();
  const auto source = *created;
  const auto declarations = source->Implementations();

  auto execution = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Checked(execution->CreateStream());
  DeviceBuffers buffers;
  const auto persistent = source->persistent_bytes();
  const auto locks = buffers.Take(persistent, 0xFF);
  auto launch = source->Launch(0, *execution, stream, {.base = locks, .bytes = persistent});
  ASSERT_TRUE(launch) << launch.error().detail;

  const auto find_impl = [&](std::string_view name) {
    const auto it = std::ranges::find(declarations, name, &llmp::execution::Implementation::name);
    EXPECT_NE(it, declarations.end()) << name;
    return it;
  };

  // Helper to assign non-overlapping 256-byte-aligned fake device addresses
  // (Bind validates alignment and range non-overlap without dereferencing GPU memory).
  std::uint64_t next_addr = 0x1'0000'0000ULL;
  const auto place = [&](std::uint64_t bytes) {
    const std::uint64_t addr = next_addr;
    const std::uint64_t step =
        ((std::max<std::uint64_t>(bytes, 256ULL) + 255ULL) / 256ULL) * 256ULL;
    next_addr += step + 256ULL;
    return addr;
  };
  const auto assign_parts = [&](auto& prod) {
    for (auto& part : prod.inputs[0].parts) {
      auto* t = kg::TensorOf(part.tensor);
      t->data = reinterpret_cast<void*>(place(static_cast<std::uint64_t>(ggml_nbytes(t))));
    }
    auto* x = kg::TensorOf(prod.inputs[1].tensor);
    x->data = reinterpret_cast<void*>(place(static_cast<std::uint64_t>(ggml_nbytes(x))));
    auto* y = kg::TensorOf(prod.output.tensor);
    y->data = reinterpret_cast<void*>(place(static_cast<std::uint64_t>(ggml_nbytes(y))));
  };

  constexpr std::uint64_t kBudget12M = 12ULL << 20;
  constexpr std::uint64_t kCap4M = 4ULL << 20;

  // 1. Kind::kGemv (m = 1, 896 x 896 @ 4-bit = 401,408 B).
  {
    auto arena = Checked(kg::TensorArena::Create(32));
    auto p = Make(arena.context(), 1, 896, 896, Encoding::kF32, 4);
    assign_parts(p);
    const auto impl = find_impl("exl3.device.linear.gemv");
    auto call = source->Lower(*impl, p.node, p.inputs, p.output);
    ASSERT_TRUE(call) << llmp::test_support::Failed(call)->detail;
    const std::uint64_t scratch = place((*call)->scratch_bytes());
    auto bound =
        (*call)->Bind(*impl, **launch, {.base = scratch, .bytes = (*call)->scratch_bytes()});
    ASSERT_TRUE(bound) << llmp::test_support::Failed(bound)->detail;

    std::array<llmp::kernels::SelectedPrefetchSpan, 4> spans{};
    EXPECT_EQ((*bound)->PrefetchSpans(16, kBudget12M, spans), 1U);
    EXPECT_EQ(spans[0].data, kg::TensorOf(p.inputs[0].parts[0].tensor)->data);
    EXPECT_EQ(spans[0].bytes, 401'408U);
    EXPECT_EQ((*bound)->PrefetchSpans(0, kBudget12M, spans), 0U);
  }

  // 2. Kind::kGemm: 12 MiB dense linear (4096 x 6144 @ 4-bit, <= 64 MiB) uses full max_weight_bytes
  // without a hardcoded 4 MiB cap, and clamps cleanly when max_weight_bytes is smaller.
  {
    auto arena = Checked(kg::TensorArena::Create(32));
    auto p = Make(arena.context(), 4, 4096, 6144, Encoding::kF32, 4);
    assign_parts(p);
    const auto impl = find_impl("exl3.device.linear.gemm");
    auto call = source->Lower(*impl, p.node, p.inputs, p.output);
    ASSERT_TRUE(call) << llmp::test_support::Failed(call)->detail;
    const std::uint64_t scratch = place((*call)->scratch_bytes());
    auto bound =
        (*call)->Bind(*impl, **launch, {.base = scratch, .bytes = (*call)->scratch_bytes()});
    ASSERT_TRUE(bound) << llmp::test_support::Failed(bound)->detail;

    std::array<llmp::kernels::SelectedPrefetchSpan, 4> spans{};
    EXPECT_EQ((*bound)->PrefetchSpans(16, kBudget12M, spans), 1U);
    EXPECT_EQ(spans[0].data, kg::TensorOf(p.inputs[0].parts[0].tensor)->data);
    EXPECT_EQ(spans[0].bytes, kBudget12M);
    // Respects smaller max_weight_bytes cap.
    EXPECT_EQ((*bound)->PrefetchSpans(16, kCap4M, spans), 1U);
    EXPECT_EQ(spans[0].data, kg::TensorOf(p.inputs[0].parts[0].tensor)->data);
    EXPECT_EQ(spans[0].bytes, kCap4M);
    // Respects max_batch_rows (m = 4 > 3).
    EXPECT_EQ((*bound)->PrefetchSpans(3, kBudget12M, spans), 0U);
  }

  // 3. Kind::kGemm huge vocab lm_head (4096 x 65536 @ 4-bit = 128 MiB > 64 MiB) is skipped.
  {
    auto arena = Checked(kg::TensorArena::Create(32));
    auto p = Make(arena.context(), 1, 4096, 65536, Encoding::kF32, 4);
    assign_parts(p);
    const auto impl = find_impl("exl3.device.linear.gemm");
    auto call = source->Lower(*impl, p.node, p.inputs, p.output);
    ASSERT_TRUE(call) << llmp::test_support::Failed(call)->detail;
    const std::uint64_t scratch = place((*call)->scratch_bytes());
    auto bound =
        (*call)->Bind(*impl, **launch, {.base = scratch, .bytes = (*call)->scratch_bytes()});
    ASSERT_TRUE(bound) << llmp::test_support::Failed(bound)->detail;

    std::array<llmp::kernels::SelectedPrefetchSpan, 4> spans{};
    EXPECT_EQ((*bound)->PrefetchSpans(16, kBudget12M, spans), 0U);
  }

  // 4. Kind::kMulti (2 x 896 x 896 @ 4-bit).
  {
    auto arena = Checked(kg::TensorArena::Create(64));
    auto a1 = Make(arena.context(), 2, 896, 896, Encoding::kF32, 4);
    auto a2 = Make(arena.context(), 2, 896, 896, Encoding::kF32, 4);
    assign_parts(a1);
    assign_parts(a2);
    const std::uint64_t one_out = 2ULL * 896ULL * 4ULL;
    const std::uint64_t out_base = place(2 * one_out);
    kg::TensorOf(a1.output.tensor)->data = reinterpret_cast<void*>(out_base);
    kg::TensorOf(a2.output.tensor)->data = reinterpret_cast<void*>(out_base + one_out);
    ir::Node node;
    node.key = ir::Fused(ir::FusedKind::kPreparedProducts);
    node.nsrc = 3;
    node.nout = 2;
    const std::array ins{a1.inputs[0], a2.inputs[0], a1.inputs[1]};
    const std::array outs{a1.output, a2.output};
    const auto impl = find_impl("exl3.device.multi_linear.mgemm");
    auto call = source->Lower(*impl, node, ins, outs);
    ASSERT_TRUE(call) << llmp::test_support::Failed(call)->detail;
    const std::uint64_t scratch = place((*call)->scratch_bytes());
    auto bound =
        (*call)->Bind(*impl, **launch, {.base = scratch, .bytes = (*call)->scratch_bytes()});
    ASSERT_TRUE(bound) << llmp::test_support::Failed(bound)->detail;

    std::array<llmp::kernels::SelectedPrefetchSpan, 4> spans{};
    EXPECT_EQ((*bound)->PrefetchSpans(16, kBudget12M, spans), 2U);
    EXPECT_EQ(spans[0].data, kg::TensorOf(a1.inputs[0].parts[0].tensor)->data);
    EXPECT_EQ(spans[0].bytes, 401'408U);
    EXPECT_EQ(spans[1].data, kg::TensorOf(a2.inputs[0].parts[0].tensor)->data);
    EXPECT_EQ(spans[1].bytes, 401'408U);
    // Clamps cumulative spans to max_weight_bytes.
    EXPECT_EQ((*bound)->PrefetchSpans(16, 500'000U, spans), 2U);
    EXPECT_EQ(spans[0].bytes, 401'408U);
    EXPECT_EQ(spans[1].bytes, 500'000U - 401'408U);
  }

  // 5. Kind::kSibling (3 x 896 x {896, 128, 128} @ 4-bit).
  {
    auto arena = Checked(kg::TensorArena::Create(96));
    auto q = Make(arena.context(), 4, 896, 896, Encoding::kF32, 4);
    auto k = Make(arena.context(), 4, 896, 128, Encoding::kF32, 4);
    auto v = Make(arena.context(), 4, 896, 128, Encoding::kF32, 4);
    assign_parts(q);
    assign_parts(k);
    assign_parts(v);
    ir::Node node;
    node.key = ir::Fused(ir::FusedKind::kPreparedProducts);
    node.nsrc = 4;
    node.nout = 3;
    const std::array ins{q.inputs[0], k.inputs[0], v.inputs[0], q.inputs[1]};
    const std::array outs{q.output, k.output, v.output};
    const auto impl = find_impl("exl3.device.sibling3_linear.mgemm");
    auto call = source->Lower(*impl, node, ins, outs);
    ASSERT_TRUE(call) << llmp::test_support::Failed(call)->detail;
    const std::uint64_t scratch = place((*call)->scratch_bytes());
    auto bound =
        (*call)->Bind(*impl, **launch, {.base = scratch, .bytes = (*call)->scratch_bytes()});
    ASSERT_TRUE(bound) << llmp::test_support::Failed(bound)->detail;

    std::array<llmp::kernels::SelectedPrefetchSpan, 4> spans{};
    EXPECT_EQ((*bound)->PrefetchSpans(16, kBudget12M, spans), 3U);
    EXPECT_EQ(spans[0].data, kg::TensorOf(q.inputs[0].parts[0].tensor)->data);
    EXPECT_EQ(spans[0].bytes, 401'408U);
    EXPECT_EQ(spans[1].data, kg::TensorOf(k.inputs[0].parts[0].tensor)->data);
    EXPECT_EQ(spans[1].bytes, 57'344U);
    EXPECT_EQ(spans[2].data, kg::TensorOf(v.inputs[0].parts[0].tensor)->data);
    EXPECT_EQ(spans[2].bytes, 57'344U);
  }

  // 6. Kind::kCoop (exl3.device.moe.coop) returns 0 spans.
  {
    auto arena = Checked(kg::TensorArena::Create(64));
    constexpr int kWidth = 256, kHidden = 256, kExperts = 4, kTopK = 2, kTokens = 1;
    const auto make_trellis = [&](int k_dim, int n_dim) {
      kg::SelectedOperand op;
      op.desc.format = {
          .encoding = Encoding::kExl3Trellis,
          .params = {.k_bits = 4, .codebook = fmt::Codebook::kMul1},
          .layout = fmt::Layout::kExl3Tiles,
          .shape = ir::ShapeOf({static_cast<unsigned>(k_dim), static_cast<unsigned>(n_dim),
                                static_cast<unsigned>(kExperts)})};
      const auto extents = fmt::PartsOf(op.desc.format);
      for (const auto& extent : extents->parts()) {
        auto* t = ggml_new_tensor_1d(arena.context(), GGML_TYPE_I8,
                                     static_cast<std::int64_t>(extent.readable));
        t->data = reinterpret_cast<void*>(place(extent.readable));
        op.parts.push_back({extent.role, kg::Ref(t)});
      }
      op.tensor = op.parts[0].tensor;
      return op;
    };
    const auto make_dense = [&](int d0, int d1, Encoding enc, ggml_type gtype) {
      kg::SelectedOperand op;
      op.desc.format =
          ir::Dense(enc, ir::ShapeOf({static_cast<unsigned>(d0), static_cast<unsigned>(d1)}));
      op.desc.nb = ir::NaturalStrides(op.desc.format);
      auto* t = ggml_new_tensor_2d(arena.context(), gtype, d0, d1);
      t->data = reinterpret_cast<void*>(place(static_cast<std::uint64_t>(ggml_nbytes(t))));
      op.tensor = kg::Ref(t);
      return op;
    };
    const auto wg = make_trellis(kWidth, kHidden);
    const auto wu = make_trellis(kWidth, kHidden);
    const auto wd = make_trellis(kHidden, kWidth);
    const auto x_op = make_dense(kWidth, kTokens, Encoding::kF16, GGML_TYPE_F16);
    const auto ids_op = make_dense(kTopK, kTokens, Encoding::kI32, GGML_TYPE_I32);
    const auto rw_op = make_dense(kTopK, kTokens, Encoding::kF32, GGML_TYPE_F32);
    const auto y_op = make_dense(kWidth, kTokens, Encoding::kF32, GGML_TYPE_F32);
    ir::Node node;
    node.key = ir::Fused(ir::FusedKind::kRoutedExperts);
    node.nsrc = 6;
    node.nout = 1;
    ir::MoeExpertsParams mp{};
    mp.hidden = kHidden;
    mp.glu = ir::GluParams{.kind = ir::GluKind::kSwiGlu};
    node.params = ir::ToBytes(mp);
    const std::array ins{wg, wu, wd, x_op, ids_op, rw_op};
    const std::array outs{y_op};
    const auto impl = find_impl("exl3.device.moe.coop");
    auto call = source->Lower(*impl, node, ins, outs);
    ASSERT_TRUE(call) << llmp::test_support::Failed(call)->detail;
    const std::uint64_t scratch = place((*call)->scratch_bytes());
    auto bound =
        (*call)->Bind(*impl, **launch, {.base = scratch, .bytes = (*call)->scratch_bytes()});
    ASSERT_TRUE(bound) << llmp::test_support::Failed(bound)->detail;

    std::array<llmp::kernels::SelectedPrefetchSpan, 4> spans{};
    EXPECT_EQ((*bound)->PrefetchSpans(16, kBudget12M, spans), 0U);
  }
}

TEST(Exl3SelectedTest, CompiledImageGuardsFp8PromptMoeAndDenseMxfp8) {
  // Narrow sm_86 build (SASS + forward-compatible compute_86 PTX) can run
  // general EXL3 kernels on sm_89/sm_121, but must NOT claim an sm_89+ image
  // for FP8 PromptMoE kernels whose bodies are compiled out below sm_89.
  EXPECT_TRUE(ex::CompiledArchitecturesSatisfy("86-real,86-virtual", 121U, 0U));
  EXPECT_TRUE(ex::CompiledArchitecturesSatisfy("86-real,86-virtual", 89U, 0U));
  EXPECT_FALSE(ex::CompiledArchitecturesSatisfy("86-real,86-virtual", 121U, 89U));
  EXPECT_FALSE(ex::CompiledArchitecturesSatisfy("86-real,86-virtual", 89U, 89U));

  // 80-real + 90-virtual has no sm_89+ image on sm_89, but does on sm_90/121.
  EXPECT_FALSE(ex::CompiledArchitecturesSatisfy("80-real,90-virtual", 89U, 89U));
  EXPECT_TRUE(ex::CompiledArchitecturesSatisfy("80-real,90-virtual", 90U, 89U));
  EXPECT_TRUE(ex::CompiledArchitecturesSatisfy("80-real,90-virtual", 121U, 89U));

  // Explicit 89-real satisfies sm_89; arch-specific `a` suffix matches exact only.
  EXPECT_TRUE(ex::CompiledArchitecturesSatisfy("80-real,89-real,90-virtual", 89U, 89U));
  EXPECT_TRUE(ex::CompiledArchitecturesSatisfy("120a-real", 120U, 89U));
  EXPECT_FALSE(ex::CompiledArchitecturesSatisfy("120a-real", 121U, 89U));
  EXPECT_TRUE(ex::CompiledArchitecturesSatisfy("121a-real", 121U, 89U));
  EXPECT_FALSE(ex::CompiledArchitecturesSatisfy("121a-real", 100U, 89U));

  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
    GTEST_SKIP() << "no CUDA device";
  }
  const auto facts = llmp::providers::QueryDeviceFacts(0);
  ASSERT_TRUE(facts);
  const std::uint32_t arch = facts->architecture / 10U;
  if (!ex::CompiledForDevice(arch)) {
    GTEST_SKIP() << "EXL3 kernels not compiled for this device";
  }

  auto source = ex::DeviceSelectedSource(0);
  ASSERT_TRUE(source) << source.error();
  const auto impls = (*source)->Implementations();
  const auto find_impl = [&](std::string_view name) -> const llmp::execution::Implementation* {
    const auto it = std::ranges::find(impls, name, &llmp::execution::Implementation::name);
    return it == impls.end() ? nullptr : &*it;
  };

  // Dense EXL3 MXFP8 (single, GLU, sibling) must reject capabilities without
  // kHwFp8 | kBlockScaledMma, and DenseMxfp8Supported(features, 100U) must
  // reject an arch (sm_100) that has those features but no compiled SM120/121
  // CUTLASS kernel image.
  EXPECT_FALSE(ex::DenseMxfp8Supported(llmp::execution::FeaturesForArch(100U), 100U));
  const auto* dense_mxfp8 = find_impl("exl3.device.linear.mxfp8");
  const auto* glu_mxfp8 = find_impl("exl3.device.glu_linear.mxfp8");
  const auto* sib2_mxfp8 = find_impl("exl3.device.sibling2_linear.mxfp8");
  if (dense_mxfp8 != nullptr && dense_mxfp8->capability && dense_mxfp8->capability->accepts) {
    const llmp::ir::ProductParams pp{.arithmetic = llmp::ir::ProductArithmetic::kMxfp8F32};
    const auto pp_bytes = llmp::ir::ToBytes(pp);
    llmp::execution::OperandFormat w{};
    w.operand = 0;
    w.encoding = llmp::format::Encoding::kExl3Trellis;
    w.layout = llmp::format::Layout::kExl3Tiles;
    w.params.k_bits = 4;
    w.params.codebook = llmp::format::Codebook::kMul1;
    w.ne = {256, 256, 1, 1};
    llmp::execution::OperandFormat x{};
    x.operand = 1;
    x.encoding = llmp::format::Encoding::kF16;
    x.layout = llmp::format::Layout::kDense;
    x.ne = {256, 128, 1, 1};
    const std::array ops{w, x};
    llmp::execution::CapabilityQuery q{
        .op = llmp::ir::Primitive(llmp::ir::Op::kMatMul),
        .operands = ops,
        .rows = 128U,
        .k = 256U,
        .n = 256U,
        .arch = 86U,
        .features = llmp::execution::FeaturesForArch(86U),
        .params = pp_bytes,
    };
    EXPECT_FALSE(dense_mxfp8->capability->accepts(q));
    q.arch = 100U;
    q.features = llmp::execution::FeaturesForArch(100U);
    EXPECT_FALSE(dense_mxfp8->capability->accepts(q));
  }
  if (glu_mxfp8 != nullptr && glu_mxfp8->capability && glu_mxfp8->capability->accepts) {
    const llmp::ir::GluParams gp{.kind = llmp::ir::GluKind::kSwiGlu};
    const auto gp_bytes = llmp::ir::ToBytes(gp);
    llmp::execution::OperandFormat w{};
    w.operand = 0;
    w.encoding = llmp::format::Encoding::kExl3Trellis;
    w.layout = llmp::format::Layout::kExl3Tiles;
    w.params.k_bits = 4;
    w.params.codebook = llmp::format::Codebook::kMul1;
    w.ne = {256, 256, 1, 1};
    llmp::execution::OperandFormat gate{};
    gate.operand = 1;
    gate.encoding = llmp::format::Encoding::kF16;
    gate.layout = llmp::format::Layout::kDense;
    gate.ne = {256, 128, 1, 1};
    llmp::execution::OperandFormat up = gate;
    up.operand = 2;
    const std::array ops{w, gate, up};
    llmp::execution::CapabilityQuery q{
        .op = llmp::ir::Fused(llmp::ir::FusedKind::kGluMatMul),
        .operands = ops,
        .rows = 128U,
        .k = 256U,
        .n = 256U,
        .arch = 86U,
        .features = llmp::execution::FeaturesForArch(86U),
        .params = gp_bytes,
    };
    EXPECT_FALSE(glu_mxfp8->capability->accepts(q));
    q.arch = 100U;
    q.features = llmp::execution::FeaturesForArch(100U);
    EXPECT_FALSE(glu_mxfp8->capability->accepts(q));
  }
  if (sib2_mxfp8 != nullptr && sib2_mxfp8->capability && sib2_mxfp8->capability->accepts) {
    const llmp::ir::ProductParams pp{.arithmetic = llmp::ir::ProductArithmetic::kMxfp8F32};
    const auto pp_bytes = llmp::ir::ToBytes(pp);
    llmp::execution::OperandFormat w0{};
    w0.operand = 0;
    w0.encoding = llmp::format::Encoding::kExl3Trellis;
    w0.layout = llmp::format::Layout::kExl3Tiles;
    w0.params.k_bits = 4;
    w0.params.codebook = llmp::format::Codebook::kMul1;
    w0.ne = {256, 256, 1, 1};
    llmp::execution::OperandFormat w1 = w0;
    w1.operand = 1;
    llmp::execution::OperandFormat x{};
    x.operand = 2;
    x.encoding = llmp::format::Encoding::kF16;
    x.layout = llmp::format::Layout::kDense;
    x.ne = {256, 128, 1, 1};
    const std::array ops{w0, w1, x};
    llmp::execution::CapabilityQuery q{
        .op = llmp::ir::Fused(llmp::ir::FusedKind::kPreparedProducts),
        .operands = ops,
        .rows = 128U,
        .k = 256U,
        .n = 256U,
        .arch = 86U,
        .features = llmp::execution::FeaturesForArch(86U),
        .params = pp_bytes,
    };
    EXPECT_FALSE(sib2_mxfp8->capability->accepts(q));
    q.arch = 100U;
    q.features = llmp::execution::FeaturesForArch(100U);
    EXPECT_FALSE(sib2_mxfp8->capability->accepts(q));
  }

  // On the active device, LaunchContext's FP8 PromptMoE compiled-image flag
  // must match Fp8PromptMoeCompiledForDevice(arch).
  auto exec = llmp::providers::cuda::OpenDeviceExecution(0);
  ASSERT_TRUE(exec) << exec.error().detail;
  auto stream_id = (*exec)->CreateStream();
  ASSERT_TRUE(stream_id) << stream_id.error().detail;
  void* locks = nullptr;
  ASSERT_EQ(cudaMalloc(&locks, ex::kLockBytes), cudaSuccess);
  auto launch = ex::LaunchContext::Create(
      0, **exec, *stream_id, static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(locks)));
  ASSERT_TRUE(launch) << launch.error().detail;
  EXPECT_EQ((*launch)->fp8_prompt_moe_compiled(), ex::Fp8PromptMoeCompiledForDevice(arch));
  EXPECT_EQ(cudaFree(locks), cudaSuccess);
}

}  // namespace
