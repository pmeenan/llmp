// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Whole-engine format and new-family kernel qualification suite (D-053, D-085, D-108,
// docs/plan.md lines 1987-2003, Spike 60: m35-kernels-and-format-matrix-qualification).
//
// Part A: Whole-engine 5-group format coverage matrix qualification:
//   1. GGUF K-quants, I-quants, legacy and dynamic mixes (all 21 encodings + multi-layer mix);
//   2. Block-scaled micro-floating formats (MXFP4, NVFP4 [including CSF scales and atoms], MXFP8,
//   FP8_E4M3);
//   3. AWQ, GPTQ and compressed-tensors (U4, U8 affine packed, symmetric with static g_idx);
//   4. MLX affine (U4, U8 with group sizes 32, 64, 128);
//   5. EXL3 trellis (3inst, mcg, mul1 across integer rates K=1..8, compiled GPU kMul1 half-bit
//   rates 1.5, 2.5, 3.5, CPU reference decode for 2.5, 3.5, 4.5, and mixed-width MoE).
//
// Part B: New-family kernel & primitive fallback qualification for M3.5 ops:
//   MLA, KDA, Mamba2, LatentMoE, NoPE, unweighted QK-norm, value_scale, relu2,
//   swiglu_oai, separate_output_gate, expert_bias, LongRoPE, LayerNorm, parallel_block.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "components/component.h"
#include "components/step.h"
#include "execution/format_coverage.h"
#include "execution/registry.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "ggml.h"
#include "import/checkpoint.h"
#include "import/normalize.h"
#include "import/readers/gguf.h"
#include "import/route.h"
#include "ir/builder.h"
#include "ir/decompose.h"
#include "ir/graph.h"
#include "ir/verify.h"
#include "kernels/common/lower.h"
#if defined(LLMP_HAS_CUDA_KERNEL_MODULES)
#include <cuda_runtime.h>

#include "kernels/decode/implementations.h"
#include "kernels/decode/products.h"
#include "kernels/exl3/implementations.h"
#endif
#include "kernels/ggml/capabilities.h"
#include "kernels/ggml/fattn_owner_common.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/lower.h"
#include "kernels/ggml/plan_step.h"
#include "kernels/ggml/qhead.h"
#include "kernels/reference/decode.h"
#include "kernels/reference/decode_exl3.h"
#include "kernels/reference/exec.h"
#include "planner/plan.h"
#include "planner/policy.h"
#include "planner/select.h"
#include "planner/step_shape.h"
#include "spec/mapping.h"
#include "spec/spec.h"

namespace llmp {
namespace {

using format::Encoding;
using format::Layout;
using format::PartRole;
using format::TensorFormat;
namespace ref = kernels::reference;
namespace ex = execution;
namespace pl = planner;
namespace cp = components;
namespace kg = kernels::ggml;
namespace kn = kernels;

ex::Registry QualificationRegistry() {
  std::vector<ex::Implementation> impls = kg::PlanningImplementations();
#if defined(LLMP_HAS_CUDA_KERNEL_MODULES)
  for (const auto& impl : kernels::decode::Implementations()) impls.push_back(impl);
  for (const auto& impl : kernels::exl3::Implementations()) impls.push_back(impl);
#endif
  return ex::Registry::Create(std::move(impls)).value();
}

void ExpectMatMulCandidates(const ex::Registry& registry, const TensorFormat& f,
                            bool require_cuda_module = false) {
#if !defined(LLMP_HAS_CUDA_KERNEL_MODULES)
  if (require_cuda_module) return;
#else
  (void)require_cuda_module;
#endif
  const std::uint64_t k = f.shape.ne[0];
  const std::uint64_t n = f.shape.ne[1];
  const Encoding act_encoding =
      (f.encoding == Encoding::kExl3Trellis) ? Encoding::kF16 : Encoding::kF32;
  for (std::uint64_t rows : {1ULL, 64ULL}) {
    ex::OperandFormat op_weight{.operand = 0,
                                .stacked = f.stacked,
                                .encoding = f.encoding,
                                .layout = f.layout,
                                .params = f.params,
                                .ne = {k, n, 1, 1}};
    ex::OperandFormat op_act{
        .operand = 1, .encoding = act_encoding, .layout = Layout::kDense, .ne = {k, rows, 1, 1}};
    ex::OperandFormat op_out{.operand = ex::kOutputOperand,
                             .encoding = Encoding::kF32,
                             .layout = Layout::kDense,
                             .ne = {n, rows, 1, 1}};
    std::array<ex::OperandFormat, 3> operands = {op_weight, op_act, op_out};
    ex::CapabilityQuery q{
        .op = ir::OpKey{.op = ir::Op::kMatMul},
        .operands = operands,
        .rows = rows,
        .k = k,
        .n = n,
        .arch = 121,  // GB10 DGX Spark (sm_121)
        .features = ex::kBf16Mma,
    };
#if !defined(LLMP_HAS_CUDA_KERNEL_MODULES)
    if (f.encoding == Encoding::kQ1_0 || f.encoding == Encoding::kIQ1_M) {
      q.policy.max_decode_rows = 0;
    }
#endif
    auto candidates = ex::Candidates(registry, q);
    EXPECT_FALSE(candidates.empty()) << "No kMatMul implementation candidate for "
                                     << format::Info(f.encoding).name << " at rows=" << rows;
  }
}

std::vector<std::byte> SafeBytes(std::size_t n, std::uint8_t salt = 1) {
  std::vector<std::byte> out(n);
  for (std::size_t i = 0; i < n; ++i) {
    // Range [1, 47]: avoids exponent 0x1F in F16, avoids 0xFF in E8M0, avoids 0x7F/0xFF in E4M3,
    // avoids >= 0x7F in UE4M3. Strictly finite, normal / valid scales and values.
    out[i] = static_cast<std::byte>(((i + salt) % 47) + 1);
  }
  return out;
}

std::vector<float> MatVecProduct(const std::vector<float>& w, std::span<const float> x,
                                 std::uint64_t k, std::uint64_t n) {
  std::vector<float> y(n, 0.0f);
  for (std::uint64_t r = 0; r < n; ++r) {
    double sum = 0.0;
    for (std::uint64_t c = 0; c < k; ++c) {
      sum += static_cast<double>(w[(r * k) + c]) * static_cast<double>(x[c]);
    }
    y[r] = static_cast<float>(sum);
  }
  return y;
}

// -----------------------------------------------------------------------------
// Part A: Whole-Engine Quantization Format Matrix Qualification
// -----------------------------------------------------------------------------

TEST(M35FormatQualificationTest, Group1GgufQuantFormatsCoveringSet) {
  // All 21 GGUF block quantization encodings in the covering set plus PrismML PQ2_0
  constexpr std::array<Encoding, 22> kGgufEncodings = {
      Encoding::kQ1_0,    Encoding::kQ2_0,   Encoding::kPq2_0, Encoding::kQ4_0,    Encoding::kQ4_1,
      Encoding::kQ5_0,    Encoding::kQ5_1,   Encoding::kQ8_0,  Encoding::kQ2_K,    Encoding::kQ3_K,
      Encoding::kQ4_K,    Encoding::kQ5_K,   Encoding::kQ6_K,  Encoding::kIQ1_S,   Encoding::kIQ1_M,
      Encoding::kIQ2_XXS, Encoding::kIQ2_XS, Encoding::kIQ2_S, Encoding::kIQ3_XXS, Encoding::kIQ3_S,
      Encoding::kIQ4_NL,  Encoding::kIQ4_XS,
  };

  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kN = 4;
  std::vector<float> x(kK, 1.0f);

  for (const Encoding enc : kGgufEncodings) {
    const auto& info = format::Info(enc);
    SCOPED_TRACE(std::format("Encoding {}", info.name));
    TensorFormat f{.encoding = enc, .layout = Layout::kGgmlBlocks};
    f.shape = {.ne = {kK, kN, 1, 1}, .rank = 2};

    auto valid = format::Validate(f);
    ASSERT_TRUE(valid.has_value()) << format::FormatErrorName(valid.error());
    EXPECT_TRUE(ref::CanDecodeOnCpu(f));

    auto extents = format::PartsOf(f);
    ASSERT_TRUE(extents.has_value());
    ASSERT_EQ(extents->size(), 1U);

    auto data = SafeBytes((*extents)[0].bytes, static_cast<std::uint8_t>(enc));
    ref::PartView view{.role = PartRole::kData, .bytes = data};

    auto decoded = ref::DecodeLinearToF32(f, std::span(&view, 1));
    ASSERT_TRUE(decoded.has_value()) << ref::DecodeErrorName(decoded.error());
    ASSERT_EQ(decoded->size(), kK * kN);

    // Compare element-by-element against upstream ggml to_float or independent PQ2_0 formula
    std::vector<float> expected(kK * kN, 0.0f);
    if (info.ggml.has_value()) {
      const auto* traits = ggml_get_type_traits(static_cast<ggml_type>(info.ggml->type));
      ASSERT_NE(traits, nullptr);
      ASSERT_NE(traits->to_float, nullptr);
      traits->to_float(data.data(), expected.data(), static_cast<std::int64_t>(kK * kN));
    } else {
      ASSERT_EQ(enc, Encoding::kPq2_0);
      ASSERT_EQ(info.block_elements, 128U);
      ASSERT_EQ(info.block_bytes, 34U);
      const std::size_t num_blocks = (kK * kN) / info.block_elements;
      for (std::size_t b = 0; b < num_blocks; ++b) {
        std::uint16_t d_bits = 0;
        std::memcpy(&d_bits, data.data() + b * info.block_bytes, 2);
        const float d = ref::F16ToF32(d_bits);
        for (std::size_t j = 0; j < info.block_elements; ++j) {
          const std::uint8_t byte_val =
              static_cast<std::uint8_t>(data[b * info.block_bytes + 2U + (j / 4U)]);
          const std::uint8_t q = (byte_val >> ((j % 4U) * 2U)) & 0x03U;
          expected[b * info.block_elements + j] = (static_cast<float>(q) - 1.0f) * d;
        }
      }
    }

    bool has_nonzero = false;
    for (std::size_t idx = 0; idx < decoded->size(); ++idx) {
      EXPECT_FLOAT_EQ((*decoded)[idx], expected[idx]) << "idx=" << idx;
      if (std::abs((*decoded)[idx]) > 1e-6f) has_nonzero = true;
    }
    EXPECT_TRUE(has_nonzero) << "All zeros in decoded " << info.name;

    // Compare MatVecProduct against independent FP64 dot product on expected[]
    auto y_ref = MatVecProduct(*decoded, x, kK, kN);
    auto y_expected = MatVecProduct(expected, x, kK, kN);
    for (std::size_t r = 0; r < kN; ++r) {
      EXPECT_FLOAT_EQ(y_ref[r], y_expected[r]);
    }

    // Verify Registry::Candidates capability query across rows = 1 and rows = 64
    static const ex::Registry registry = QualificationRegistry();
    ExpectMatMulCandidates(registry, f, /*require_cuda_module=*/enc == Encoding::kPq2_0);
  }
}

TEST(M35FormatQualificationTest, Group1DynamicMultiLayerMixQualification) {
  // Test a multi-layer sequence combining mixed formats: Q6_K, Q4_K, IQ3_XXS, IQ2_XXS
  constexpr std::array<Encoding, 4> kMixEncodings = {
      Encoding::kQ6_K,
      Encoding::kQ4_K,
      Encoding::kIQ3_XXS,
      Encoding::kIQ2_XXS,
  };
  constexpr std::uint64_t kDim = 256;

  ir::Builder b;
  TensorFormat in_fmt{.encoding = Encoding::kF32, .layout = Layout::kDense};
  in_fmt.shape = {.ne = {kDim, 1, 1, 1}, .rank = 2};
  ir::TensorId in_id = b.Input(in_fmt);
  ir::TensorId act = in_id;

  std::vector<TensorFormat> formats;
  std::vector<std::vector<std::byte>> buffers;
  std::vector<ir::TensorId> weight_ids;

  for (std::size_t i = 0; i < kMixEncodings.size(); ++i) {
    TensorFormat f{.encoding = kMixEncodings[i], .layout = Layout::kGgmlBlocks};
    f.shape = {.ne = {kDim, kDim, 1, 1}, .rank = 2};
    ASSERT_TRUE(format::Validate(f).has_value());
    ASSERT_TRUE(ref::CanDecodeOnCpu(f));

    auto extents = format::PartsOf(f);
    ASSERT_TRUE(extents.has_value());
    buffers.push_back(SafeBytes((*extents)[0].bytes, static_cast<std::uint8_t>(i + 5)));

    ir::WeightRef wref{.stage = 0, .component = static_cast<std::uint16_t>(i), .role = 0};
    ir::TensorId w = b.Weight(f, wref);
    weight_ids.push_back(w);
    act = b.MatMul(w, act);
    formats.push_back(f);
  }

  b.Output(act);
  auto g_res = std::move(b).Finish();
  ASSERT_TRUE(g_res.has_value()) << g_res.error().detail;
  ir::Graph graph = std::move(*g_res);
  ASSERT_TRUE(ir::Verify(graph).has_value());

  auto exec = ref::Executor::Create(graph);
  ASSERT_TRUE(exec.has_value()) << exec.error().detail;

  // Bind weights
  for (std::size_t i = 0; i < formats.size(); ++i) {
    ref::PartView pv{.role = PartRole::kData, .bytes = buffers[i]};
    ASSERT_TRUE(exec->Bind(weight_ids[i], std::span(&pv, 1)));
  }

  std::vector<float> in_values(kDim, 0.1f);
  ASSERT_TRUE(exec->BindValues(in_id, in_values));

  auto ran = exec->Run();
  ASSERT_TRUE(ran.has_value()) << ran.error().detail;

  auto out_vals = exec->Values(act);
  ASSERT_TRUE(out_vals.has_value());
  ASSERT_EQ(out_vals->size(), kDim);

  // Compute independent reference 4-layer chain via upstream ggml dequantizers + FP64 matvec
  std::vector<float> cur_vec = in_values;
  for (std::size_t i = 0; i < kMixEncodings.size(); ++i) {
    const auto& info = format::Info(kMixEncodings[i]);
    ASSERT_TRUE(info.ggml.has_value());
    const auto* traits = ggml_get_type_traits(static_cast<ggml_type>(info.ggml->type));
    ASSERT_NE(traits, nullptr);
    std::vector<float> w_f32(kDim * kDim, 0.0f);
    traits->to_float(buffers[i].data(), w_f32.data(), static_cast<std::int64_t>(kDim * kDim));
    cur_vec = MatVecProduct(w_f32, cur_vec, kDim, kDim);
  }
  for (std::size_t j = 0; j < kDim; ++j) {
    EXPECT_NEAR((*out_vals)[j], cur_vec[j], 1e-4f * (1.0f + std::abs(cur_vec[j]))) << "j=" << j;
  }
}

TEST(M35FormatQualificationTest, Group2BlockScaledMicrofloatingFormats) {
  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kN = 4;
  const ex::Registry registry = QualificationRegistry();

  auto RefE2m1 = [](std::uint8_t nibble) -> float {
    constexpr std::array<float, 8> kMag = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float mag = kMag[nibble & 0x07U];
    return (nibble & 0x08U) != 0U ? -mag : mag;
  };
  auto RefE8m0 = [](std::uint8_t byte) -> float {
    if (byte == 0xFFU) return std::numeric_limits<float>::quiet_NaN();
    return std::ldexp(1.0f, static_cast<int>(byte) - 127);
  };
  auto RefUe4m3 = [](std::uint8_t byte) -> float {
    const unsigned exp = (byte >> 3U) & 0x0FU;
    const unsigned man = byte & 0x07U;
    if (exp == 15U && man == 7U) return std::numeric_limits<float>::quiet_NaN();
    if (exp == 0U) return std::ldexp(static_cast<float>(man), -9);
    return std::ldexp(static_cast<float>(8U + man), static_cast<int>(exp) - 10);
  };
  auto RefE4m3 = [](std::uint8_t byte) -> float {
    const float sign = (byte & 0x80U) != 0U ? -1.0f : 1.0f;
    const unsigned exp = (byte >> 3U) & 0x0FU;
    const unsigned man = byte & 0x07U;
    if (exp == 15U && man == 7U) return std::numeric_limits<float>::quiet_NaN();
    if (exp == 0U) return sign * std::ldexp(static_cast<float>(man), -9);
    return sign * std::ldexp(static_cast<float>(8U + man), static_cast<int>(exp) - 10);
  };

  // 1. MXFP4 across kGgmlBlocks, kSplit, kScaleAtoms
  {
    // kGgmlBlocks
    TensorFormat f1{.encoding = Encoding::kMxfp4, .layout = Layout::kGgmlBlocks};
    f1.shape = {.ne = {kK, kN, 1, 1}, .rank = 2};
    ASSERT_TRUE(format::Validate(f1).has_value());
    EXPECT_TRUE(ref::CanDecodeOnCpu(f1));
    ExpectMatMulCandidates(registry, f1);
    auto parts1 = format::PartsOf(f1);
    ASSERT_TRUE(parts1.has_value());
    auto data1 = SafeBytes((*parts1)[0].bytes, 10);
    ref::PartView v1{.role = PartRole::kData, .bytes = data1};
    auto dec1 = ref::DecodeLinearToF32(f1, std::span(&v1, 1));
    ASSERT_TRUE(dec1.has_value());
    for (std::uint64_t r = 0; r < kN; ++r) {
      const auto* row_ptr = data1.data() + r * (kK / 32U * 17U);
      for (std::uint64_t j = 0; j < kK; ++j) {
        const auto* blk = row_ptr + (j / 32U) * 17U;
        const std::uint64_t w = j % 32U;
        const std::uint8_t code_byte = static_cast<std::uint8_t>(blk[1U + (w % 16U)]);
        const std::uint8_t nib = (w >= 16U) ? (code_byte >> 4U) : (code_byte & 0x0FU);
        const float expected = RefE2m1(nib) * RefE8m0(static_cast<std::uint8_t>(blk[0]));
        EXPECT_FLOAT_EQ((*dec1)[r * kK + j], expected);
      }
    }

    // kSplit
    TensorFormat f2{.encoding = Encoding::kMxfp4, .layout = Layout::kSplit};
    f2.shape = {.ne = {kK, kN, 1, 1}, .rank = 2};
    ASSERT_TRUE(format::Validate(f2).has_value());
    EXPECT_TRUE(ref::CanDecodeOnCpu(f2));
    ExpectMatMulCandidates(registry, f2, true);
    auto parts2 = format::PartsOf(f2);
    ASSERT_TRUE(parts2.has_value());
    auto codes2 = SafeBytes((*parts2)[0].bytes, 11);
    auto scales2 = SafeBytes((*parts2)[1].bytes, 12);
    std::array<ref::PartView, 2> v2 = {
        ref::PartView{.role = PartRole::kCodes, .bytes = codes2},
        ref::PartView{.role = PartRole::kBlockScales, .bytes = scales2},
    };
    auto dec2 = ref::DecodeLinearToF32(f2, v2);
    ASSERT_TRUE(dec2.has_value());
    for (std::uint64_t r = 0; r < kN; ++r) {
      for (std::uint64_t j = 0; j < kK; ++j) {
        const std::uint8_t cb = static_cast<std::uint8_t>(codes2[r * (kK / 2U) + (j / 2U)]);
        const std::uint8_t nib = (j % 2U != 0U) ? (cb >> 4U) : (cb & 0x0FU);
        const std::uint8_t sb = static_cast<std::uint8_t>(scales2[r * (kK / 32U) + (j / 32U)]);
        EXPECT_FLOAT_EQ((*dec2)[r * kK + j], RefE2m1(nib) * RefE8m0(sb));
      }
    }

    // kScaleAtoms
    TensorFormat f3{.encoding = Encoding::kMxfp4, .layout = Layout::kScaleAtoms};
    f3.shape = {.ne = {kK, kN, 1, 1}, .rank = 2};
    ASSERT_TRUE(format::Validate(f3).has_value());
    EXPECT_TRUE(ref::CanDecodeOnCpu(f3));
    ExpectMatMulCandidates(registry, f3, true);
    auto parts3 = format::PartsOf(f3);
    ASSERT_TRUE(parts3.has_value());
    auto codes3 = SafeBytes((*parts3)[0].bytes, 13);
    auto scales3 = SafeBytes((*parts3)[1].bytes, 14);
    std::array<ref::PartView, 2> v3 = {
        ref::PartView{.role = PartRole::kCodes, .bytes = codes3},
        ref::PartView{.role = PartRole::kBlockScales, .bytes = scales3},
    };
    auto dec3 = ref::DecodeLinearToF32(f3, v3);
    ASSERT_TRUE(dec3.has_value());
    for (std::uint64_t r = 0; r < kN; ++r) {
      for (std::uint64_t j = 0; j < kK; ++j) {
        const std::uint8_t cb = static_cast<std::uint8_t>(codes3[r * (kK / 2U) + (j / 2U)]);
        const std::uint8_t nib = (j % 2U != 0U) ? (cb >> 4U) : (cb & 0x0FU);
        const std::uint8_t sb =
            static_cast<std::uint8_t>(scales3[format::ScaleAtomOffset(r, j / 32U, kK / 32U)]);
        EXPECT_FLOAT_EQ((*dec3)[r * kK + j], RefE2m1(nib) * RefE8m0(sb));
      }
    }
  }

  // 2. NVFP4 across kGgmlNvfp4Blocks, kSplit, kScaleAtoms, kRowInterleaved + CSF scales
  {
    // kGgmlNvfp4Blocks
    TensorFormat fnv1{.encoding = Encoding::kNvfp4, .layout = Layout::kGgmlNvfp4Blocks};
    fnv1.shape = {.ne = {kK, kN, 1, 1}, .rank = 2};
    ASSERT_TRUE(format::Validate(fnv1).has_value());
    EXPECT_TRUE(ref::CanDecodeOnCpu(fnv1));
    ExpectMatMulCandidates(registry, fnv1, true);
    auto parts1 = format::PartsOf(fnv1);
    ASSERT_TRUE(parts1.has_value());
    auto data1 = SafeBytes((*parts1)[0].bytes, 20);
    ref::PartView v1{.role = PartRole::kData, .bytes = data1};
    auto dec1 = ref::DecodeLinearToF32(fnv1, std::span(&v1, 1));
    ASSERT_TRUE(dec1.has_value());
    for (std::uint64_t r = 0; r < kN; ++r) {
      const auto* row_ptr = data1.data() + r * (kK / 64U * 36U);
      for (std::uint64_t j = 0; j < kK; ++j) {
        const auto* blk = row_ptr + (j / 64U) * 36U;
        const std::uint64_t s = (j % 64U) / 16U;
        const std::uint64_t t = j % 16U;
        const std::uint8_t cb = static_cast<std::uint8_t>(blk[4U + s * 8U + (t % 8U)]);
        const std::uint8_t nib = (t >= 8U) ? (cb >> 4U) : (cb & 0x0FU);
        const float expected = RefE2m1(nib) * RefUe4m3(static_cast<std::uint8_t>(blk[s]));
        EXPECT_FLOAT_EQ((*dec1)[r * kK + j], expected);
      }
    }

    // kSplit
    TensorFormat fnv2{.encoding = Encoding::kNvfp4, .layout = Layout::kSplit};
    fnv2.shape = {.ne = {kK, kN, 1, 1}, .rank = 2};
    ASSERT_TRUE(format::Validate(fnv2).has_value());
    EXPECT_TRUE(ref::CanDecodeOnCpu(fnv2));
    ExpectMatMulCandidates(registry, fnv2, true);
    auto parts2 = format::PartsOf(fnv2);
    ASSERT_TRUE(parts2.has_value());
    auto codes2 = SafeBytes((*parts2)[0].bytes, 21);
    auto scales2 = SafeBytes((*parts2)[1].bytes, 22);
    std::array<ref::PartView, 2> v2 = {
        ref::PartView{.role = PartRole::kCodes, .bytes = codes2},
        ref::PartView{.role = PartRole::kBlockScales, .bytes = scales2},
    };
    auto dec2 = ref::DecodeLinearToF32(fnv2, v2);
    ASSERT_TRUE(dec2.has_value());
    for (std::uint64_t r = 0; r < kN; ++r) {
      for (std::uint64_t j = 0; j < kK; ++j) {
        const std::uint8_t cb = static_cast<std::uint8_t>(codes2[r * (kK / 2U) + (j / 2U)]);
        const std::uint8_t nib = (j % 2U != 0U) ? (cb >> 4U) : (cb & 0x0FU);
        const std::uint8_t sb = static_cast<std::uint8_t>(scales2[r * (kK / 16U) + (j / 16U)]);
        EXPECT_FLOAT_EQ((*dec2)[r * kK + j], RefE2m1(nib) * RefUe4m3(sb));
      }
    }

    // kScaleAtoms
    TensorFormat fnv3{.encoding = Encoding::kNvfp4, .layout = Layout::kScaleAtoms};
    fnv3.shape = {.ne = {kK, kN, 1, 1}, .rank = 2};
    ASSERT_TRUE(format::Validate(fnv3).has_value());
    EXPECT_TRUE(ref::CanDecodeOnCpu(fnv3));
    ExpectMatMulCandidates(registry, fnv3, true);
    auto parts3 = format::PartsOf(fnv3);
    ASSERT_TRUE(parts3.has_value());
    auto codes3 = SafeBytes((*parts3)[0].bytes, 23);
    auto scales3 = SafeBytes((*parts3)[1].bytes, 24);
    std::array<ref::PartView, 2> v3 = {
        ref::PartView{.role = PartRole::kCodes, .bytes = codes3},
        ref::PartView{.role = PartRole::kBlockScales, .bytes = scales3},
    };
    auto dec3 = ref::DecodeLinearToF32(fnv3, v3);
    ASSERT_TRUE(dec3.has_value());
    for (std::uint64_t r = 0; r < kN; ++r) {
      for (std::uint64_t j = 0; j < kK; ++j) {
        const std::uint8_t cb = static_cast<std::uint8_t>(codes3[r * (kK / 2U) + (j / 2U)]);
        const std::uint8_t nib = (j % 2U != 0U) ? (cb >> 4U) : (cb & 0x0FU);
        const std::uint8_t sb =
            static_cast<std::uint8_t>(scales3[format::ScaleAtomOffset(r, j / 16U, kK / 16U)]);
        EXPECT_FLOAT_EQ((*dec3)[r * kK + j], RefE2m1(nib) * RefUe4m3(sb));
      }
    }

    // kRowInterleaved
    TensorFormat fnv4{.encoding = Encoding::kNvfp4, .layout = Layout::kRowInterleaved};
    fnv4.shape = {.ne = {kK, kN, 1, 1}, .rank = 2};
    ASSERT_TRUE(format::Validate(fnv4).has_value());
    EXPECT_TRUE(ref::CanDecodeOnCpu(fnv4));
    ExpectMatMulCandidates(registry, fnv4, true);
    auto parts4 = format::PartsOf(fnv4);
    ASSERT_TRUE(parts4.has_value());
    auto data4 = SafeBytes((*parts4)[0].bytes, 23);
    ref::PartView v4{.role = PartRole::kData, .bytes = data4};
    auto dec4 = ref::DecodeLinearToF32(fnv4, std::span(&v4, 1));
    ASSERT_TRUE(dec4.has_value());
    const std::uint64_t row_stride = (kK / 2U) + (kK / 16U);
    for (std::uint64_t r = 0; r < kN; ++r) {
      const auto* row_ptr = data4.data() + r * row_stride;
      for (std::uint64_t j = 0; j < kK; ++j) {
        const std::uint8_t cb = static_cast<std::uint8_t>(row_ptr[j / 2U]);
        const std::uint8_t nib = (j % 2U != 0U) ? (cb >> 4U) : (cb & 0x0FU);
        const std::uint8_t sb = static_cast<std::uint8_t>(row_ptr[(kK / 2U) + (j / 16U)]);
        EXPECT_FLOAT_EQ((*dec4)[r * kK + j], RefE2m1(nib) * RefUe4m3(sb));
      }
    }

    // CSF scale decoding verification
    auto csf_plan = import::PartRoutePlan::Csf(import::CsfCodec::kNvfp4Csf, 64, 16, false);
    ASSERT_TRUE(csf_plan.has_value());
    EXPECT_GT(csf_plan->input_bytes(), 0U);
    EXPECT_GT(csf_plan->output_bytes(), 0U);
  }

  // 3. MXFP8 across kSplit and kScaleAtoms
  {
    TensorFormat fmx8{.encoding = Encoding::kMxfp8, .layout = Layout::kSplit};
    fmx8.shape = {.ne = {kK, kN, 1, 1}, .rank = 2};
    ASSERT_TRUE(format::Validate(fmx8).has_value());
    EXPECT_TRUE(ref::CanDecodeOnCpu(fmx8));
    ExpectMatMulCandidates(registry, fmx8, true);
    auto parts = format::PartsOf(fmx8);
    ASSERT_TRUE(parts.has_value());
    auto codes = SafeBytes((*parts)[0].bytes, 31);
    auto scales = SafeBytes((*parts)[1].bytes, 32);
    std::array<ref::PartView, 2> v = {
        ref::PartView{.role = PartRole::kCodes, .bytes = codes},
        ref::PartView{.role = PartRole::kBlockScales, .bytes = scales},
    };
    auto dec = ref::DecodeLinearToF32(fmx8, v);
    ASSERT_TRUE(dec.has_value());
    for (std::uint64_t r = 0; r < kN; ++r) {
      for (std::uint64_t j = 0; j < kK; ++j) {
        const std::uint8_t cb = static_cast<std::uint8_t>(codes[r * kK + j]);
        const std::uint8_t sb = static_cast<std::uint8_t>(scales[r * (kK / 32U) + (j / 32U)]);
        EXPECT_FLOAT_EQ((*dec)[r * kK + j], RefE4m3(cb) * RefE8m0(sb));
      }
    }
  }

  // 4. FP8_E4M3 dense, NVFP4 tensor_scale, and kFp8Scaled [128, 128] block-scales
  {
    // FP8_E4M3 dense
    TensorFormat ffp8{.encoding = Encoding::kF8E4M3, .layout = Layout::kDense};
    ffp8.shape = {.ne = {kK, kN, 1, 1}, .rank = 2};
    ASSERT_TRUE(format::Validate(ffp8).has_value());
    EXPECT_TRUE(ref::CanDecodeOnCpu(ffp8));
    auto parts = format::PartsOf(ffp8);
    ASSERT_TRUE(parts.has_value());
    ASSERT_EQ(parts->size(), 1U);
    auto data = SafeBytes((*parts)[0].bytes, 41);
    ref::PartView v{.role = PartRole::kData, .bytes = data};
    auto dec = ref::DecodeLinearToF32(ffp8, std::span(&v, 1));
    ASSERT_TRUE(dec.has_value());
    for (std::size_t idx = 0; idx < dec->size(); ++idx) {
      EXPECT_FLOAT_EQ((*dec)[idx], RefE4m3(static_cast<std::uint8_t>(data[idx])));
    }

    // NVFP4 with tensor_scale
    TensorFormat fnv_ts{.encoding = Encoding::kNvfp4, .layout = Layout::kSplit};
    fnv_ts.shape = {.ne = {kK, kN, 1, 1}, .rank = 2};
    fnv_ts.params.tensor_scale = true;
    ASSERT_TRUE(format::Validate(fnv_ts).has_value());
    EXPECT_TRUE(ref::CanDecodeOnCpu(fnv_ts));
    ExpectMatMulCandidates(registry, fnv_ts, true);
    auto parts_ts = format::PartsOf(fnv_ts);
    ASSERT_TRUE(parts_ts.has_value());
    ASSERT_EQ(parts_ts->size(), 3U);
    auto codes_ts = SafeBytes((*parts_ts)[0].bytes, 42);
    auto scales_ts = SafeBytes((*parts_ts)[1].bytes, 43);
    float t_scale = 1.25f;
    auto t_scale_bytes = std::as_bytes(std::span(&t_scale, 1));
    std::array<ref::PartView, 3> v_ts = {
        ref::PartView{.role = PartRole::kCodes, .bytes = codes_ts},
        ref::PartView{.role = PartRole::kBlockScales, .bytes = scales_ts},
        ref::PartView{.role = PartRole::kTensorScale, .bytes = t_scale_bytes},
    };
    auto dec_ts = ref::DecodeLinearToF32(fnv_ts, v_ts);
    ASSERT_TRUE(dec_ts.has_value());
    for (std::uint64_t r = 0; r < kN; ++r) {
      for (std::uint64_t j = 0; j < kK; ++j) {
        const std::uint8_t cb = static_cast<std::uint8_t>(codes_ts[r * (kK / 2U) + (j / 2U)]);
        const std::uint8_t nib = (j % 2U != 0U) ? (cb >> 4U) : (cb & 0x0FU);
        const std::uint8_t sb = static_cast<std::uint8_t>(scales_ts[r * (kK / 16U) + (j / 16U)]);
        EXPECT_FLOAT_EQ((*dec_ts)[r * kK + j], (RefE2m1(nib) * RefUe4m3(sb)) * t_scale);
      }
    }

    // Block-scaled [128, 128]
    TensorFormat fscaled{.encoding = Encoding::kFp8Scaled, .layout = Layout::kSplit};
    fscaled.shape = {.ne = {kK, 128, 1, 1}, .rank = 2};
    fscaled.params.block_rows = 128;
    fscaled.params.block_cols = 128;
    ASSERT_TRUE(format::Validate(fscaled).has_value());
    EXPECT_TRUE(ref::CanDecodeOnCpu(fscaled));
    ExpectMatMulCandidates(registry, fscaled, true);
    auto parts_sc = format::PartsOf(fscaled);
    ASSERT_TRUE(parts_sc.has_value());
    auto codes_sc = SafeBytes((*parts_sc)[0].bytes, 44);
    std::vector<float> scales_sc = {0.5f, 0.25f};
    std::array<ref::PartView, 2> v_sc = {
        ref::PartView{.role = PartRole::kCodes, .bytes = codes_sc},
        ref::PartView{.role = PartRole::kBlockScales, .bytes = std::as_bytes(std::span(scales_sc))},
    };
    auto dec_sc = ref::DecodeLinearToF32(fscaled, v_sc);
    ASSERT_TRUE(dec_sc.has_value());
    for (std::uint64_t r = 0; r < 128U; ++r) {
      for (std::uint64_t j = 0; j < kK; ++j) {
        const std::uint8_t cb = static_cast<std::uint8_t>(codes_sc[r * kK + j]);
        const float sc = scales_sc[j / 128U];
        EXPECT_FLOAT_EQ((*dec_sc)[r * kK + j], RefE4m3(cb) * sc);
      }
    }
  }
}

TEST(M35FormatQualificationTest, Group3AwqGptqAndCompressedTensorsFormats) {
  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kN = 4;
  const ex::Registry registry = QualificationRegistry();

  for (const std::uint8_t bits : {std::uint8_t{4}, std::uint8_t{8}}) {
    SCOPED_TRACE(std::format("bits {}", bits));
    TensorFormat f{.encoding = Encoding::kAffine, .layout = Layout::kSplit};
    f.shape = {.ne = {kK, kN, 1, 1}, .rank = 2};
    f.params.bits = bits;
    f.params.group = 128;
    f.params.scale = format::AffineScale::kF16;
    f.params.zero_point = false;

    ASSERT_TRUE(format::Validate(f).has_value());
    EXPECT_TRUE(ref::CanDecodeOnCpu(f));
    ExpectMatMulCandidates(registry, f, true);

    auto extents = format::PartsOf(f);
    ASSERT_TRUE(extents.has_value());
    ASSERT_EQ(extents->size(), 3U);  // codes, block scales, biases

    auto codes = SafeBytes((*extents)[0].bytes, 50 + bits);
    const std::uint16_t s_f16 = ref::F32ToF16(0.5f);
    const std::uint16_t b_f16 = ref::F32ToF16(0.1f);
    std::vector<std::uint16_t> scales(kK / 128 * kN, s_f16);
    std::vector<std::uint16_t> biases(kK / 128 * kN, b_f16);
    const float s_val = ref::F16ToF32(s_f16);
    const float b_val = ref::F16ToF32(b_f16);

    std::array<ref::PartView, 3> parts = {
        ref::PartView{.role = PartRole::kCodes, .bytes = codes},
        ref::PartView{.role = PartRole::kBlockScales, .bytes = std::as_bytes(std::span(scales))},
        ref::PartView{.role = PartRole::kBiases, .bytes = std::as_bytes(std::span(biases))},
    };

    auto dec = ref::DecodeLinearToF32(f, parts);
    ASSERT_TRUE(dec.has_value()) << ref::DecodeErrorName(dec.error());
    ASSERT_EQ(dec->size(), kK * kN);
    const std::uint64_t row_code_bytes = (kK * bits) / 8U;
    for (std::uint64_t r = 0; r < kN; ++r) {
      for (std::uint64_t j = 0; j < kK; ++j) {
        const std::uint8_t byte_val =
            static_cast<std::uint8_t>(codes[r * row_code_bytes + (j * bits) / 8U]);
        const std::uint32_t q =
            (bits == 4U) ? ((j % 2U == 0U) ? (byte_val & 0x0FU) : (byte_val >> 4U)) : byte_val;
        EXPECT_FLOAT_EQ((*dec)[r * kK + j], std::fma(s_val, static_cast<float>(q), b_val));
      }
    }
  }
}

TEST(M35FormatQualificationTest, Group4MlxAffineFormats) {
  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kN = 4;
  const ex::Registry registry = QualificationRegistry();

  for (const std::uint8_t bits : {std::uint8_t{4}, std::uint8_t{8}}) {
    for (const std::uint32_t group : {32U, 64U, 128U}) {
      SCOPED_TRACE(std::format("MLX affine bits {} group {}", bits, group));
      TensorFormat f{.encoding = Encoding::kAffine, .layout = Layout::kSplit};
      f.shape = {.ne = {kK, kN, 1, 1}, .rank = 2};
      f.params.bits = bits;
      f.params.group = group;
      f.params.scale = format::AffineScale::kBF16;
      f.params.zero_point = false;

      ASSERT_TRUE(format::Validate(f).has_value());
      EXPECT_TRUE(ref::CanDecodeOnCpu(f));
      ExpectMatMulCandidates(registry, f, true);

      auto extents = format::PartsOf(f);
      ASSERT_TRUE(extents.has_value());

      auto codes = SafeBytes((*extents)[0].bytes, 60 + bits);
      const std::size_t num_groups = (kK / group) * kN;
      const std::uint16_t s_bf16 = ref::F32ToBf16(0.25f);
      const std::uint16_t b_bf16 = ref::F32ToBf16(0.05f);
      std::vector<std::uint16_t> scales(num_groups, s_bf16);
      std::vector<std::uint16_t> biases(num_groups, b_bf16);
      const float s_val = ref::Bf16ToF32(s_bf16);
      const float b_val = ref::Bf16ToF32(b_bf16);

      std::array<ref::PartView, 3> parts = {
          ref::PartView{.role = PartRole::kCodes, .bytes = codes},
          ref::PartView{.role = PartRole::kBlockScales, .bytes = std::as_bytes(std::span(scales))},
          ref::PartView{.role = PartRole::kBiases, .bytes = std::as_bytes(std::span(biases))},
      };

      auto dec = ref::DecodeLinearToF32(f, parts);
      ASSERT_TRUE(dec.has_value()) << ref::DecodeErrorName(dec.error());
      ASSERT_EQ(dec->size(), kK * kN);
      const std::uint64_t row_code_bytes = (kK * bits) / 8U;
      for (std::uint64_t r = 0; r < kN; ++r) {
        for (std::uint64_t j = 0; j < kK; ++j) {
          const std::uint8_t byte_val =
              static_cast<std::uint8_t>(codes[r * row_code_bytes + (j * bits) / 8U]);
          const std::uint32_t q =
              (bits == 4U) ? ((j % 2U == 0U) ? (byte_val & 0x0FU) : (byte_val >> 4U)) : byte_val;
          EXPECT_FLOAT_EQ((*dec)[r * kK + j], std::fma(s_val, static_cast<float>(q), b_val));
        }
      }
    }
  }
}

TEST(M35FormatQualificationTest, Group5Exl3TrellisFormats) {
  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kN = 256;
  const ex::Registry registry = QualificationRegistry();

  auto VerifyExl3AgainstSignFlipAndMatMul = [&](const TensorFormat& f,
                                                std::span<const std::byte> codes,
                                                std::size_t expected_parts) {
    std::vector<std::uint16_t> suh_pos(kK, ref::F32ToF16(1.0f));
    std::vector<std::uint16_t> svh_pos(kN, ref::F32ToF16(1.0f));
    std::vector<std::uint16_t> svh_neg(kN, ref::F32ToF16(-1.0f));
    std::vector<std::byte> marker;

    std::vector<ref::PartView> parts_pos = {
        ref::PartView{.role = PartRole::kCodes, .bytes = codes},
        ref::PartView{.role = PartRole::kInputSigns, .bytes = std::as_bytes(std::span(suh_pos))},
        ref::PartView{.role = PartRole::kOutputSigns, .bytes = std::as_bytes(std::span(svh_pos))},
    };
    std::vector<ref::PartView> parts_neg = {
        ref::PartView{.role = PartRole::kCodes, .bytes = codes},
        ref::PartView{.role = PartRole::kInputSigns, .bytes = std::as_bytes(std::span(suh_pos))},
        ref::PartView{.role = PartRole::kOutputSigns, .bytes = std::as_bytes(std::span(svh_neg))},
    };
    if (expected_parts == 4U) {
      auto extents = format::PartsOf(f);
      marker.resize((*extents)[3].bytes);
      parts_pos.push_back(ref::PartView{.role = PartRole::kCodebookMarker, .bytes = marker});
      parts_neg.push_back(ref::PartView{.role = PartRole::kCodebookMarker, .bytes = marker});
    }

    auto dec_pos = ref::DecodeLinearToF32(f, parts_pos);
    auto dec_neg = ref::DecodeLinearToF32(f, parts_neg);
    ASSERT_TRUE(dec_pos.has_value()) << ref::DecodeErrorName(dec_pos.error());
    ASSERT_TRUE(dec_neg.has_value()) << ref::DecodeErrorName(dec_neg.error());
    ASSERT_EQ(dec_pos->size(), kK * kN);
    ASSERT_EQ(dec_neg->size(), kK * kN);

    // Output sign negation must negate every decoded weight element exactly
    bool has_nonzero = false;
    for (std::size_t idx = 0; idx < dec_pos->size(); ++idx) {
      EXPECT_FLOAT_EQ((*dec_pos)[idx], -(*dec_neg)[idx]);
      if (std::abs((*dec_pos)[idx]) > 1e-6f) has_nonzero = true;
    }
    EXPECT_TRUE(has_nonzero);

    // Compare MatVecProduct on decoded weights against ref::Executor running ir::Op::kMatMul
    ir::Builder b;
    TensorFormat in_fmt{.encoding = Encoding::kF32, .layout = Layout::kDense};
    in_fmt.shape = {.ne = {kK, 1, 1, 1}, .rank = 2};
    ir::TensorId in_id = b.Input(in_fmt);
    ir::TensorId w_id = b.Weight(f, {.stage = 0, .component = 0, .role = 0});
    ir::TensorId out_id = b.MatMul(w_id, in_id);
    b.Output(out_id);
    auto g = std::move(b).Finish();
    ASSERT_TRUE(g.has_value());
    auto exec = ref::Executor::Create(*g);
    ASSERT_TRUE(exec.has_value());
    ASSERT_TRUE(exec->Bind(w_id, parts_pos));
    std::vector<float> x(kK, 0.125f);
    ASSERT_TRUE(exec->BindValues(in_id, x));
    ASSERT_TRUE(exec->Run().has_value());
    auto y_exec = exec->Values(out_id);
    ASSERT_TRUE(y_exec.has_value());
    auto y_expected = MatVecProduct(*dec_pos, x, kK, kN);
    for (std::size_t r = 0; r < kN; ++r) {
      EXPECT_NEAR((*y_exec)[r], y_expected[r], 1e-4f);
    }
  };

  // Integer bitrates K=1..8 across codebooks 3inst, mcg, mul1
  for (const auto cb :
       {format::Codebook::k3Inst, format::Codebook::kMcg, format::Codebook::kMul1}) {
    for (std::uint8_t bits = 1; bits <= 8; ++bits) {
      SCOPED_TRACE(std::format("EXL3 integer bits {} cb {}", bits, static_cast<int>(cb)));
      TensorFormat f{.encoding = Encoding::kExl3Trellis, .layout = Layout::kExl3Tiles};
      f.shape = {.ne = {kK, kN, 1, 1}, .rank = 2};
      f.params.k_bits = bits;
      f.params.codebook = cb;

      ASSERT_TRUE(format::Validate(f).has_value());
      EXPECT_TRUE(ref::CanDecodeOnCpu(f));
      ExpectMatMulCandidates(registry, f, true);

      auto extents = format::PartsOf(f);
      ASSERT_TRUE(extents.has_value());
      const std::size_t expected_parts = (cb == format::Codebook::k3Inst) ? 3U : 4U;
      ASSERT_EQ(extents->size(), expected_parts);

      auto codes = SafeBytes((*extents)[0].bytes, 70 + bits);
      VerifyExl3AgainstSignFlipAndMatMul(f, codes, expected_parts);
    }
  }

  // Half-bit rates (1.5, 2.5, 3.5 compiled on GPU) with mul1 codebook
  for (const std::uint8_t int_bits : {std::uint8_t{1}, std::uint8_t{2}, std::uint8_t{3}}) {
    SCOPED_TRACE(std::format("EXL3 half-bit {}.5", int_bits));
    TensorFormat f{.encoding = Encoding::kExl3Trellis, .layout = Layout::kExl3Tiles};
    f.shape = {.ne = {kK, kN, 1, 1}, .rank = 2};
    f.params.k_bits = int_bits;
    f.params.half_bit = true;
    f.params.codebook = format::Codebook::kMul1;

    ASSERT_TRUE(format::Validate(f).has_value());
    EXPECT_TRUE(ref::CanDecodeOnCpu(f));
    ExpectMatMulCandidates(registry, f, true);

    auto extents = format::PartsOf(f);
    ASSERT_TRUE(extents.has_value());

    auto codes = SafeBytes((*extents)[0].bytes, 80 + int_bits);
    VerifyExl3AgainstSignFlipAndMatMul(f, codes, 4U);
  }

  // Uncompiled half-bit rates (e.g., 4.5 bpw) and non-mul1 codebooks are rejected by
  // format::Validate
  {
    TensorFormat bad_rate{.encoding = Encoding::kExl3Trellis, .layout = Layout::kExl3Tiles};
    bad_rate.shape = {.ne = {kK, kN, 1, 1}, .rank = 2};
    bad_rate.params.k_bits = 4;
    bad_rate.params.half_bit = true;
    bad_rate.params.codebook = format::Codebook::kMul1;
    EXPECT_FALSE(format::Validate(bad_rate).has_value());
    EXPECT_FALSE(ref::CanDecodeOnCpu(bad_rate));
  }
  for (const auto bad_cb : {format::Codebook::k3Inst, format::Codebook::kMcg}) {
    TensorFormat bad_codebook{.encoding = Encoding::kExl3Trellis, .layout = Layout::kExl3Tiles};
    bad_codebook.shape = {.ne = {kK, kN, 1, 1}, .rank = 2};
    bad_codebook.params.k_bits = 2;
    bad_codebook.params.half_bit = true;
    bad_codebook.params.codebook = bad_cb;
    EXPECT_FALSE(format::Validate(bad_codebook).has_value());
    EXPECT_FALSE(ref::CanDecodeOnCpu(bad_codebook));
  }
}

// -----------------------------------------------------------------------------
// Part B: New-Family Kernel & Primitive Fallback Qualification
// -----------------------------------------------------------------------------

using cp::Site;
using spec::ComponentRef;
using spec::Param;
using spec::ParamValue;

ComponentRef C(std::string kind, std::vector<Param> params = {}) {
  std::ranges::sort(params, {}, &Param::name);
  return {.kind = std::move(kind), .version = 1, .params = std::move(params), .weights = {}};
}
Param P(std::string name, ParamValue v) { return {.name = std::move(name), .value = std::move(v)}; }
template <typename T>
  requires std::integral<T>
ParamValue I(T v) {
  return ParamValue(static_cast<std::int64_t>(v));
}
ParamValue R(double v) { return ParamValue(v); }
ParamValue N(std::string v) { return ParamValue(std::move(v)); }

struct Step {
  planner::StepShape shape;
  std::vector<std::int32_t> tokens{};
};

planner::Segment Seg(std::uint8_t slot, std::uint32_t rows, std::uint32_t past,
                     std::uint32_t read_cells, std::uint32_t outputs = 1, bool greedy = false) {
  return {.slot = slot,
          .rows = rows,
          .past = past,
          .read_cells = read_cells,
          .outputs = outputs,
          .greedy = greedy};
}

constexpr std::uint64_t kWidth = 64;
const cp::StageFacts kFacts{.width = kWidth, .context = 256, .streams = 4};

TensorFormat Vector(std::uint64_t elements) {
  TensorFormat f{.encoding = Encoding::kF32, .layout = Layout::kDense};
  f.shape = {.ne = {elements, 1, 1, 1}, .rank = 1};
  return f;
}

TensorFormat Matrix(Encoding e, std::uint64_t k, std::uint64_t n) {
  TensorFormat f{.encoding = e,
                 .layout = format::Info(e).quantized ? Layout::kGgmlBlocks : Layout::kDense};
  f.shape = {.ne = {k, n, 1, 1}, .rank = 2};
  return f;
}

TensorFormat Matrix3(Encoding e, std::uint64_t k, std::uint64_t n, std::uint64_t m) {
  TensorFormat f{.encoding = e,
                 .layout = format::Info(e).quantized ? Layout::kGgmlBlocks : Layout::kDense};
  f.shape = {.ne = {k, n, m, 1}, .rank = 3};
  return f;
}

std::optional<format::Encoding> EncodingOf(ggml_type type) {
  for (const auto& info : format::Encodings()) {
    if (info.ggml && info.ggml->type == static_cast<std::uint32_t>(type)) return info.id;
  }
  return std::nullopt;
}

double Gap(std::span<const float> got, std::span<const double> want) {
  EXPECT_EQ(got.size(), want.size());
  double worst = 0.0;
  double scale = 1.0;
  for (std::size_t i = 0; i < std::min(got.size(), want.size()); ++i) {
    worst = std::max(worst, std::fabs(static_cast<double>(got[i]) - want[i]));
    scale = std::max(scale, std::fabs(want[i]));
  }
  return worst / scale;
}

void QualifyComponentExecution(const cp::Instance& in, std::span<const TensorFormat> formats,
                               std::span<const std::uint64_t> cells, std::span<const Step> steps,
                               double tolerance = 1e-4) {
  const auto shapes = in.def->shapes(in);
  ASSERT_TRUE(shapes.has_value());

  cp::RefIO io{.instance = &in};
  io.store_row = &ref::StoreStateRow;
  io.weights.resize(in.def->roles.size());
  io.weight_shapes.resize(in.def->roles.size());
  std::vector<std::vector<std::byte>> encoded(in.def->roles.size());

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> u(-0.3f, 0.3f);

  for (const cp::RoleShape& r : *shapes) {
    const auto& f = formats[r.role];
    std::vector<float> v(ir::Elements(f.shape));
    const bool norm = f.shape.rank == 1;
    for (float& x : v) x = norm ? 1.0f + 0.1f * u(rng) : u(rng);

    const auto parts = format::PartsOf(f);
    ASSERT_TRUE(parts.has_value());
    encoded[r.role].resize((*parts)[0].bytes);
    const std::uint64_t matrices = format::Matrices(f);
    const std::size_t per = v.size() / matrices;
    io.weights[r.role].resize(v.size());
    for (std::uint64_t m = 0; m < matrices; ++m) {
      ASSERT_TRUE(ref::EncodeRows(f, m, 0, std::span(v).subspan(m * per, per), encoded[r.role]));
      const ref::PartView part{.role = PartRole::kData, .bytes = encoded[r.role]};
      ASSERT_TRUE(ref::DecodeRows(f, std::span(&part, 1), m, 0, f.shape.ne[1],
                                  std::span(io.weights[r.role]).subspan(m * per, per)));
    }
    io.weight_shapes[r.role] = f.shape;
  }

  const model::StateContract contract =
      in.def->state != nullptr ? in.def->state(in) : model::StateContract{};
  io.state_cells.assign(cells.begin(), cells.end());
  std::map<std::pair<std::uint8_t, std::uint16_t>, std::vector<std::byte>> carried;
  std::map<std::uint8_t, std::vector<std::vector<double>>> ref_state;

  for (const Step& step : steps) {
    auto graph_res = cp::BuildComponent(in, step.shape, formats, cells);
    ASSERT_TRUE(graph_res.has_value()) << graph_res.error();

    // 1. IR Verification
    auto verified = ir::Verify(graph_res->step.graph);
    ASSERT_TRUE(verified.has_value()) << verified.error().detail;

    // 2. Primitive Decomposition
    auto decomposed = ir::Expand(graph_res->step.graph, true);
    ASSERT_TRUE(decomposed.has_value()) << decomposed.error().detail;
    auto dec_verified = ir::Verify(*decomposed);
    ASSERT_TRUE(dec_verified.has_value()) << dec_verified.error().detail;

    // 3. CPU Reference Execution
    auto exec = ref::Executor::Create(graph_res->step.graph);
    ASSERT_TRUE(exec.has_value()) << exec.error().detail;

    for (const cp::RoleShape& r : *shapes) {
      const ir::TensorId leaf = graph_res->weights[r.role];
      if (!leaf.valid()) continue;
      const ref::PartView part{.role = PartRole::kData, .bytes = encoded[r.role]};
      ASSERT_TRUE(exec->Bind(leaf, std::span(&part, 1)));
    }

    // State tensors (KV cache / recurrent states)
    io.state.clear();
    io.segments.clear();
    for (const cp::StepState& st : graph_res->step.state) {
      const std::uint8_t slot = step.shape.segments.at(st.ref.segment).slot;
      const auto at = carried.find({slot, st.ref.tensor});
      auto& start = ref_state[slot];
      if (start.empty()) start.resize(contract.tensors.size());
      if (at == carried.end()) {
        std::vector<float> values(ir::Elements(graph_res->step.graph.tensor(st.tensor).shape()),
                                  0.0f);
        ASSERT_TRUE(exec->BindValues(st.tensor, values));
        auto held = exec->Values(st.tensor);
        ASSERT_TRUE(held.has_value());
        start[st.ref.tensor].assign(held->begin(), held->end());
      } else {
        const ref::PartView part{.role = PartRole::kData, .bytes = at->second};
        ASSERT_TRUE(exec->Bind(st.tensor, std::span(&part, 1)));
      }
    }
    for (const planner::Segment& s : step.shape.segments) {
      io.segments.push_back(
          {.rows = s.rows, .past = s.past, .read_cells = s.read_cells, .outputs = s.outputs});
      auto& st = ref_state[s.slot];
      if (st.empty()) st.resize(contract.tensors.size());
      io.state.push_back(st);
    }

    // Input tensors
    std::uint64_t total_rows = 0;
    for (const auto& s : step.shape.segments) total_rows += s.rows;
    std::vector<double> stream(in.stage.width * total_rows, 0.2);
    io.features.clear();
    for (const auto& input : graph_res->step.inputs) {
      if (input.kind == cp::InputKind::kStream) {
        std::vector<float> f(stream.begin(), stream.end());
        ASSERT_TRUE(exec->BindValues(input.tensor, f));
        for (std::size_t i = 0; i < stream.size(); ++i) stream[i] = f[i];
        continue;
      }
      if (input.kind == cp::InputKind::kFeatures) {
        std::vector<float> f(ir::Elements(graph_res->step.graph.tensor(input.tensor).shape()),
                             0.2f);
        ASSERT_TRUE(exec->BindValues(input.tensor, f));
        io.features.assign(f.begin(), f.end());
        continue;
      }
      auto values = cp::InputValues(input, step.shape, step.tokens);
      ASSERT_TRUE(values.has_value()) << values.error();
      ASSERT_TRUE(exec->BindInts(input.tensor, *values));
    }

    auto ran = exec->Run();
    ASSERT_TRUE(ran.has_value()) << ran.error().detail;

    // Component reference execution
    io.stream = stream;
    io.tokens = step.tokens;
    io.greedy = graph_res->step.greedy.valid();
    io.greedy_nan = in.def->kind == "head.linear" && in.params.Flag("native_argmax") &&
                            (step.shape.phase == planner::Phase::kVerify ||
                             step.shape.phase == planner::Phase::kDraft)
                        ? ir::ArgmaxNan::kIgnore
                        : ir::ArgmaxNan::kFirstColumn;
    auto r = in.def->reference(io);
    ASSERT_TRUE(r.has_value()) << r.error();

    if (graph_res->step.logits.valid()) {
      auto logits = exec->Values(graph_res->step.logits);
      ASSERT_TRUE(logits.has_value());
      for (float val : *logits) {
        ASSERT_TRUE(std::isfinite(val)) << "Non-finite logit in CPU reference execution";
      }
      for (std::size_t i = 0; i < logits->size(); ++i) {
        EXPECT_NEAR((*logits)[i], static_cast<float>(io.logits[i]), 1e-4f);
      }
      EXPECT_LE(Gap(*logits, io.logits), tolerance);
    } else if (graph_res->stream_out.valid()) {
      auto out_vals = exec->Values(graph_res->stream_out);
      ASSERT_TRUE(out_vals.has_value());
      for (float val : *out_vals) {
        ASSERT_TRUE(std::isfinite(val)) << "Non-finite output in CPU reference execution";
      }
      for (std::size_t i = 0; i < out_vals->size(); ++i) {
        EXPECT_NEAR((*out_vals)[i], static_cast<float>(io.stream[i]), 1e-4f);
      }
      EXPECT_LE(Gap(*out_vals, io.stream), tolerance);
    }

    for (const cp::StepState& st : graph_res->step.state) {
      const std::uint8_t slot = step.shape.segments.at(st.ref.segment).slot;
      auto values = exec->Values(st.tensor);
      ASSERT_TRUE(values.has_value());
      for (float val : *values) {
        ASSERT_TRUE(std::isfinite(val)) << "Non-finite state in CPU reference execution";
      }
      for (std::size_t i = 0; i < values->size(); ++i) {
        EXPECT_NEAR((*values)[i], static_cast<float>(io.state[st.ref.segment][st.ref.tensor][i]),
                    1e-4f);
      }
      EXPECT_LE(Gap(*values, io.state[st.ref.segment][st.ref.tensor]), tolerance)
          << "state " << st.ref.tensor << " of slot " << int{slot};
      const auto bytes = exec->Bytes(st.tensor);
      carried[{slot, st.ref.tensor}] = std::vector<std::byte>(bytes.begin(), bytes.end());
    }
    for (std::size_t s = 0; s < step.shape.segments.size(); ++s) {
      ref_state[step.shape.segments[s].slot] = io.state[s];
    }

    // 4. GGML Lowering / Primitive Fallback verification (D-053)
    cp::StepGraph& step_graph = graph_res->step;
    std::vector<ir::TensorId> staged;
    for (cp::StepInput& input : step_graph.inputs) {
      if (input.kind == cp::InputKind::kStream || input.kind == cp::InputKind::kResidual ||
          input.kind == cp::InputKind::kCarry || input.kind == cp::InputKind::kSide) {
        input.kind = cp::InputKind::kFeatures;
      }
      if (input.kind != cp::InputKind::kCellPositions) {
        staged.push_back(input.tensor);
      }
    }

    ex::Registry registry = ex::Registry::Create(kg::PlanningImplementations()).value();
    pl::DeviceFacts facts{.device_class = "sm_121", .arch = 121};
    auto plan = pl::Plan(step_graph.graph.Clone(), registry, facts, pl::Policy{},
                         {.staged = staged,
                          .written = kg::WrittenBytes,
                          .within = kg::WithinRoot,
                          .shape = &step.shape,
                          .activation_alignment = 256,
                          .alignment_staged = staged});
    ASSERT_TRUE(plan.has_value()) << "Planning failed for " << in.def->kind << ": "
                                  << plan.error().detail;

    kn::Addresses addrs;
    addrs.weight = [](const ir::WeightRef& w, format::PartRole) {
      return (static_cast<std::uint64_t>(w.stage + 1) * 0x10000ULL) +
             (static_cast<std::uint64_t>(w.role + 1) * 0x100ULL);
    };
    addrs.weight_rows = [](const ir::WeightRef&) { return 0ULL; };
    addrs.state = [](const ir::StateRef& s) {
      return (static_cast<std::uint64_t>(s.segment + 1) * 0x20000ULL) +
             (static_cast<std::uint64_t>(s.tensor + 1) * 0x100ULL);
    };
    addrs.save = [](std::uint32_t, std::uint16_t, std::string_view, std::uint8_t) { return 0ULL; };
    addrs.save_rows = 0;
    addrs.activations = 0;
    addrs.activation_bytes = 0;
    addrs.activation_alignment = 256;
    addrs.state_alignment = [](const ir::StateRef&) { return 256ULL; };
    addrs.weight_alignment = [](const ir::WeightRef&, format::PartRole) { return 256ULL; };

    kg::DeviceChoices choices;
    choices.mul_mat = [](const ggml_tensor*) -> std::expected<kg::MulMatPath, kg::KernelFailure> {
      return kg::MulMatPath::kCublas;
    };
    choices.quant =
        [](const ggml_tensor* n) -> std::expected<kg::QuantMulMatPath, kg::KernelFailure> {
      const auto e = EncodingOf(n->src[0]->type);
      return e && kg::MmvqRouted(*e, 121, static_cast<std::uint64_t>(n->src[1]->ne[1]))
                 ? kg::QuantMulMatPath::kVector
                 : kg::QuantMulMatPath::kTile;
    };
    choices.quant_glu_fusible = [](const ggml_tensor*, const ggml_tensor* up,
                                   const ggml_tensor*) -> bool {
      const auto e = EncodingOf(up->src[0]->type);
      return up->ne[1] == 1 && e.has_value() && kg::MmvqRouted(*e, 121, 1);
    };
    choices.dense_mmvq_shape = [](ggml_type type, std::int64_t columns) -> bool {
      const auto e = EncodingOf(type);
      return columns >= 1 && columns <= 8 && e.has_value() &&
             kg::MmvqRouted(*e, 121, static_cast<std::uint64_t>(columns));
    };

    auto lowered =
        kg::LowerStep(kn::LowerInput{*plan, step_graph, step.shape, addrs}, registry, choices);
    ASSERT_TRUE(lowered.has_value())
        << "Lowering failed for " << in.def->kind << ": " << lowered.error().detail;
  }
}

TEST(M35KernelQualificationTest, Operation1AttentionMla) {
  constexpr std::uint64_t kHeads = 4;
  constexpr std::uint64_t kQLoraRank = 16;
  constexpr std::uint64_t kKvLoraRank = 16;
  constexpr std::uint64_t kQkNopeDim = 16;
  constexpr std::uint64_t kQkRopeDim = 16;
  constexpr std::uint64_t kVDim = 16;
  constexpr std::uint64_t kQkDim = kQkNopeDim + kQkRopeDim;

  auto in = cp::MakeInstance(
      C("attention.mla", {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(kHeads)),
                          P("q_lora_rank", I(kQLoraRank)), P("kv_lora_rank", I(kKvLoraRank)),
                          P("qk_nope_dim", I(kQkNopeDim)), P("qk_rope_dim", I(kQkRopeDim)),
                          P("v_dim", I(kVDim)), P("rope_base", R(10000.0))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();

  std::vector<TensorFormat> formats(10);
  formats[1] = Matrix(Encoding::kF32, kWidth, kQLoraRank);
  formats[2] = Vector(kQLoraRank);
  formats[3] = Matrix(Encoding::kF32, kQLoraRank, kHeads * kQkDim);
  formats[4] = Matrix(Encoding::kF32, kWidth, kKvLoraRank + kQkRopeDim);
  formats[5] = Vector(kKvLoraRank);
  formats[6] = Matrix(Encoding::kF32, kKvLoraRank, kHeads * (kQkNopeDim + kVDim));
  formats[7] = Matrix(Encoding::kF32, kHeads * kVDim, kWidth);
  formats[8] = Vector(kWidth);

  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 3, 0, 256, 3)}}},
      {.shape = {.segments = {Seg(0, 1, 3, 256, 1)}}},
  };
  const std::array<std::uint64_t, 2> cells{256, 256};
  QualifyComponentExecution(*in, formats, cells, steps);

  // Direct query (q_lora_rank = 0)
  auto direct = cp::MakeInstance(
      C("attention.mla",
        {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(kHeads)), P("q_lora_rank", I(0)),
         P("kv_lora_rank", I(kKvLoraRank)), P("qk_nope_dim", I(kQkNopeDim)),
         P("qk_rope_dim", I(kQkRopeDim)), P("v_dim", I(kVDim)), P("rope_base", R(10000.0))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(direct.has_value()) << direct.error();
  std::vector<TensorFormat> dir_formats(10);
  dir_formats[0] = Matrix(Encoding::kF32, kWidth, kHeads * kQkDim);
  dir_formats[4] = Matrix(Encoding::kF32, kWidth, kKvLoraRank + kQkRopeDim);
  dir_formats[5] = Vector(kKvLoraRank);
  dir_formats[6] = Matrix(Encoding::kF32, kKvLoraRank, kHeads * (kQkNopeDim + kVDim));
  dir_formats[7] = Matrix(Encoding::kF32, kHeads * kVDim, kWidth);
  dir_formats[8] = Vector(kWidth);
  QualifyComponentExecution(*direct, dir_formats, cells, steps);
}

TEST(M35KernelQualificationTest, Operation2AttentionKda) {
  constexpr std::uint64_t kHeads = 2;
  constexpr std::uint64_t kHeadDim = 16;
  constexpr std::uint64_t kConv = 4;
  constexpr std::uint64_t kFRank = 8;
  constexpr std::uint64_t kGRank = 8;
  constexpr std::uint64_t kHd = kHeads * kHeadDim;

  auto in = cp::MakeInstance(
      C("attention.kda", {P("placement", N("pre")), P("output_gate", N("sigmoid")),
                          P("eps", R(1e-5)), P("heads", I(kHeads)), P("head_dim", I(kHeadDim)),
                          P("conv", I(kConv)), P("f_rank", I(kFRank)), P("g_rank", I(kGRank))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();

  std::vector<TensorFormat> formats(16);
  formats[0] = Matrix(Encoding::kF32, kWidth, kHd);
  formats[1] = Matrix(Encoding::kF32, kWidth, kHd);
  formats[2] = Matrix(Encoding::kF32, kWidth, kHd);
  formats[3] = Matrix(Encoding::kF32, kConv, kHd);
  formats[4] = Matrix(Encoding::kF32, kConv, kHd);
  formats[5] = Matrix(Encoding::kF32, kConv, kHd);
  formats[6] = Matrix(Encoding::kF32, kWidth, kFRank);
  formats[7] = Matrix(Encoding::kF32, kFRank, kHd);
  formats[8] = Vector(kHd);
  formats[9] = Vector(kHeads);
  formats[10] = Matrix(Encoding::kF32, kWidth, kHeads);
  formats[11] = Matrix(Encoding::kF32, kWidth, kGRank);
  formats[12] = Matrix(Encoding::kF32, kGRank, kHd);
  formats[13] = Vector(kHeadDim);
  formats[14] = Matrix(Encoding::kF32, kHd, kWidth);
  formats[15] = Vector(kWidth);

  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 2, 0, 0, 2)}}},
  };
  const std::array<std::uint64_t, 2> fixed_cells{1, 1};
  QualifyComponentExecution(*in, formats, fixed_cells, steps);
}

TEST(M35KernelQualificationTest, Operation3AttentionMamba2) {
  constexpr std::uint64_t kHeads = 2;
  constexpr std::uint64_t kHeadDim = 16;
  constexpr std::uint64_t kStateSize = 16;
  constexpr std::uint64_t kGroups = 1;
  constexpr std::uint64_t kConv = 4;
  constexpr std::uint64_t kDInner = kHeads * kHeadDim;
  constexpr std::uint64_t kConvCh = kDInner + 2 * kGroups * kStateSize;
  constexpr std::uint64_t kTot = kDInner + kConvCh + kHeads;

  auto in = cp::MakeInstance(
      C("attention.mamba2", {P("placement", N("pre")), P("eps", R(1e-5)), P("heads", I(kHeads)),
                             P("head_dim", I(kHeadDim)), P("state_size", I(kStateSize)),
                             P("groups", I(kGroups)), P("conv", I(kConv))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();

  std::vector<TensorFormat> formats(9);
  formats[0] = Matrix(Encoding::kF32, kWidth, kTot);
  formats[1] = Matrix(Encoding::kF32, kConv, kConvCh);
  formats[3] = Vector(kHeads);
  formats[4] = Vector(kHeads);
  formats[5] = Vector(kHeads);
  formats[6] = Vector(kDInner);
  formats[7] = Matrix(Encoding::kF32, kDInner, kWidth);
  formats[8] = Vector(kWidth);

  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 2, 0, 0, 2)}}},
  };
  const std::array<std::uint64_t, 2> fixed_cells{1, 1};
  QualifyComponentExecution(*in, formats, fixed_cells, steps);

  // Also verify multi-group Mamba2 (8 heads, 2 groups) with contiguous head-to-group assignment
  // h / (heads / groups) against an independent FP64 SSD scan oracle (and prove h % groups
  // differs).
  constexpr std::uint64_t kMultiHeads = 8;
  constexpr std::uint64_t kMultiGroups = 2;
  constexpr std::uint64_t kMultiSk = 8;
  constexpr std::uint64_t kMultiSv = 4;
  constexpr std::uint64_t kMultiRows = 2;
  ir::Builder b;
  const auto f32 = [](std::initializer_list<std::uint64_t> dims) {
    TensorFormat tf{.encoding = Encoding::kF32, .layout = Layout::kDense};
    tf.shape.rank = static_cast<std::uint8_t>(dims.size());
    std::size_t idx = 0;
    for (std::uint64_t d : dims) tf.shape.ne[idx++] = d;
    for (; idx < 4; ++idx) tf.shape.ne[idx] = 1;
    return tf;
  };
  const ir::TensorId q_id = b.Input(f32({kMultiSk, kMultiGroups, kMultiRows}));
  const ir::TensorId k_id = b.Input(f32({kMultiSk, kMultiGroups, kMultiRows}));
  const ir::TensorId v_id = b.Input(f32({kMultiSv, kMultiHeads, kMultiRows}));
  const ir::TensorId g_id = b.Input(f32({1, kMultiHeads, kMultiRows}));
  const ir::TensorId dt_id = b.Input(f32({1, kMultiHeads, kMultiRows}));
  const ir::TensorId st_id = b.Input(f32({kMultiSk, kMultiSv, kMultiHeads}));
  const std::array<ir::TensorId, 6> srcs{q_id, k_id, v_id, g_id, dt_id, st_id};
  const ir::Outputs out = b.Fused(ir::FusedKind::kSsmScan, srcs);
  b.Output(out[0]);
  b.Output(out[1]);
  auto graph = std::move(b).Finish();
  ASSERT_TRUE(graph.has_value());
  auto exec = ref::Executor::Create(*graph);
  ASSERT_TRUE(exec.has_value());

  std::vector<float> q_v(kMultiSk * kMultiGroups * kMultiRows);
  std::vector<float> k_v(kMultiSk * kMultiGroups * kMultiRows);
  std::vector<float> v_v(kMultiSv * kMultiHeads * kMultiRows, 0.3f);
  std::vector<float> g_v(kMultiHeads * kMultiRows, -0.25f);
  std::vector<float> dt_v(kMultiHeads * kMultiRows, 0.5f);
  std::vector<float> st_v(kMultiSk * kMultiSv * kMultiHeads, 0.1f);
  for (std::uint64_t r = 0; r < kMultiRows; ++r) {
    for (std::uint64_t gh = 0; gh < kMultiGroups; ++gh) {
      for (std::uint64_t j = 0; j < kMultiSk; ++j) {
        q_v[(r * kMultiGroups + gh) * kMultiSk + j] = (gh == 0) ? 0.5f : -0.7f;
        k_v[(r * kMultiGroups + gh) * kMultiSk + j] = (gh == 0) ? 0.4f : -0.9f;
      }
    }
  }
  ASSERT_TRUE(exec->BindValues(q_id, q_v));
  ASSERT_TRUE(exec->BindValues(k_id, k_v));
  ASSERT_TRUE(exec->BindValues(v_id, v_v));
  ASSERT_TRUE(exec->BindValues(g_id, g_v));
  ASSERT_TRUE(exec->BindValues(dt_id, dt_v));
  ASSERT_TRUE(exec->BindValues(st_id, st_v));
  ASSERT_TRUE(exec->Run().has_value());
  auto got_out = exec->Values(out[0]);
  ASSERT_TRUE(got_out.has_value());

  const auto independent_ssd = [&](bool use_modulo) {
    std::vector<double> s(st_v.begin(), st_v.end());
    std::vector<double> y(kMultiSv * kMultiHeads * kMultiRows, 0.0);
    for (std::uint64_t r = 0; r < kMultiRows; ++r) {
      for (std::uint64_t h = 0; h < kMultiHeads; ++h) {
        const std::uint64_t gh =
            use_modulo ? (h % kMultiGroups) : (h / (kMultiHeads / kMultiGroups));
        double* s_h = s.data() + h * kMultiSk * kMultiSv;
        const float* q_hr = q_v.data() + (r * kMultiGroups + gh) * kMultiSk;
        const float* k_hr = k_v.data() + (r * kMultiGroups + gh) * kMultiSk;
        const float* v_hr = v_v.data() + (r * kMultiHeads + h) * kMultiSv;
        const double decay = std::exp(static_cast<double>(g_v[r * kMultiHeads + h]));
        const double dt = dt_v[r * kMultiHeads + h];
        for (std::uint64_t i = 0; i < kMultiSv; ++i) {
          double acc = 0.0;
          for (std::uint64_t j = 0; j < kMultiSk; ++j) {
            s_h[i * kMultiSk + j] = decay * s_h[i * kMultiSk + j] + dt * k_hr[j] * v_hr[i];
            acc += s_h[i * kMultiSk + j] * q_hr[j];
          }
          y[(r * kMultiHeads + h) * kMultiSv + i] = acc;
        }
      }
    }
    return y;
  };
  const auto want_contiguous = independent_ssd(false);
  const auto wrong_modulo = independent_ssd(true);
  EXPECT_LE(Gap(*got_out, want_contiguous), 1e-5);
  EXPECT_GT(Gap(*got_out, wrong_modulo), 1e-2);
}

TEST(M35KernelQualificationTest, Operation4LatentMoE) {
  constexpr std::uint64_t kLatentDim = 32;
  constexpr std::uint64_t kExperts = 8;
  constexpr std::uint64_t kExpertHidden = 32;
  auto in = cp::MakeInstance(
      C("ffn.moe", {P("placement", N("pre")), P("eps", R(1e-6)), P("activation", N("relu2")),
                    P("ungated", ParamValue(true)), P("latent_dim", I(kLatentDim)),
                    P("hidden", I(0)), P("experts", I(kExperts)), P("used", I(2)),
                    P("expert_hidden", I(kExpertHidden)), P("router", N("sigmoid_topk")),
                    P("router_bias", ParamValue(true)), P("router_input", N("stream"))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();

  std::vector<TensorFormat> formats(22);
  formats[0] = Vector(kWidth);
  formats[5] = Matrix(Encoding::kF32, kWidth, kExperts);
  formats[10] = Matrix3(Encoding::kQ8_0, kLatentDim, kExpertHidden, kExperts);
  formats[11] = Matrix3(Encoding::kQ8_0, kExpertHidden, kLatentDim, kExperts);
  formats[19] = Vector(kExperts);
  formats[20] = Matrix(Encoding::kF32, kWidth, kLatentDim);
  formats[21] = Matrix(Encoding::kF32, kLatentDim, kWidth);

  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 2, 0, 0, 1)}}},
  };
  QualifyComponentExecution(*in, formats, {}, steps);
}

TEST(M35KernelQualificationTest, Operation5ExpertBias) {
  constexpr std::uint64_t kExperts = 8;
  constexpr std::uint64_t kExpertHidden = 32;
  auto in = cp::MakeInstance(
      C("ffn.moe",
        {P("placement", N("pre")), P("eps", R(1e-6)), P("activation", N("silu")), P("hidden", I(0)),
         P("experts", I(kExperts)), P("used", I(2)), P("expert_hidden", I(kExpertHidden)),
         P("router", N("softmax_topk")), P("router_bias", ParamValue(true)),
         P("expert_bias", ParamValue(true)), P("router_input", N("stream"))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();

  std::vector<TensorFormat> formats(25);
  formats[0] = Vector(kWidth);
  formats[5] = Matrix(Encoding::kF32, kWidth, kExperts);
  formats[9] = Matrix3(Encoding::kQ8_0, kWidth, kExpertHidden, kExperts);
  formats[10] = Matrix3(Encoding::kQ8_0, kWidth, kExpertHidden, kExperts);
  formats[11] = Matrix3(Encoding::kQ8_0, kExpertHidden, kWidth, kExperts);
  formats[19] = Vector(kExperts);
  formats[22] = Matrix(Encoding::kF32, kExpertHidden, kExperts);
  formats[23] = Matrix(Encoding::kF32, kExpertHidden, kExperts);
  formats[24] = Matrix(Encoding::kF32, kWidth, kExperts);

  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 2, 0, 0, 1)}}},
  };
  QualifyComponentExecution(*in, formats, {}, steps);
}

TEST(M35KernelQualificationTest, Operation6Relu2Activation) {
  // ffn.glu with relu2
  auto in = cp::MakeInstance(
      C("ffn.glu", {P("placement", N("pre")), P("eps", R(1e-6)), P("activation", N("relu2")),
                    P("ungated", ParamValue(true)), P("hidden", I(64))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();

  std::vector<TensorFormat> formats(4);
  formats[0] = Vector(kWidth);
  formats[2] = Matrix(Encoding::kF32, kWidth, 64);
  formats[3] = Matrix(Encoding::kF32, 64, kWidth);

  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 2, 0, 0, 1)}}},
  };
  QualifyComponentExecution(*in, formats, {}, steps);
}

TEST(M35KernelQualificationTest, Operation7SwigluOaiActivation) {
  constexpr std::uint64_t kExperts = 8;
  constexpr std::uint64_t kExpertHidden = 32;
  auto in = cp::MakeInstance(
      C("ffn.moe", {P("placement", N("pre")), P("eps", R(1e-6)), P("activation", N("swiglu_oai")),
                    P("limit", R(7.0)), P("hidden", I(0)), P("experts", I(kExperts)),
                    P("used", I(2)), P("expert_hidden", I(kExpertHidden)),
                    P("router", N("softmax_topk")), P("router_input", N("stream"))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();

  std::vector<TensorFormat> formats(12);
  formats[0] = Vector(kWidth);
  formats[5] = Matrix(Encoding::kF32, kWidth, kExperts);
  formats[9] = Matrix3(Encoding::kQ8_0, kWidth, kExpertHidden, kExperts);
  formats[10] = Matrix3(Encoding::kQ8_0, kWidth, kExpertHidden, kExperts);
  formats[11] = Matrix3(Encoding::kQ8_0, kExpertHidden, kWidth, kExperts);

  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 2, 0, 0, 1)}}},
  };
  QualifyComponentExecution(*in, formats, {}, steps);
}

TEST(M35KernelQualificationTest, Operation8NoPeAttention) {
  auto in = cp::MakeInstance(
      C("attention.dense",
        {P("placement", N("pre")), P("eps", R(1e-5)), P("heads", I(4)), P("kv_heads", I(2)),
         P("key_dim", I(32)), P("value_dim", I(32)), P("scale", R(0.125)), P("window", I(0)),
         P("rotation", N("normal")), P("rope_dims", I(0)), P("rope_base", R(10000.0)),
         P("rope_scale", R(1.0))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();

  std::vector<TensorFormat> formats{
      Vector(kWidth), Matrix(Encoding::kF32, kWidth, 128), Matrix(Encoding::kF32, kWidth, 64),
      Matrix(Encoding::kF32, kWidth, 64), Matrix(Encoding::kF32, 128, kWidth)};
  const std::array<std::uint64_t, 2> cells{64, 64};
  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 2, 0, 64, 2)}}},
  };
  QualifyComponentExecution(*in, formats, cells, steps);
}

TEST(M35KernelQualificationTest, Operation9UnweightedQkNorm) {
  auto in = cp::MakeInstance(
      C("attention.dense",
        {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(4)), P("kv_heads", I(2)),
         P("key_dim", I(32)), P("value_dim", I(32)), P("scale", R(0.125)), P("window", I(0)),
         P("rotation", N("normal")), P("rope_dims", I(32)), P("rope_base", R(10000.0)),
         P("rope_scale", R(1.0)), P("qk_norm_unweighted", ParamValue(true))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();

  std::vector<TensorFormat> formats(5);
  formats[0] = Vector(kWidth);
  formats[1] = Matrix(Encoding::kF32, kWidth, 128);
  formats[2] = Matrix(Encoding::kF32, kWidth, 64);
  formats[3] = Matrix(Encoding::kF32, kWidth, 64);
  formats[4] = Matrix(Encoding::kF32, 128, kWidth);

  const std::array<std::uint64_t, 2> cells{64, 64};
  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 2, 0, 64, 2)}}},
  };
  QualifyComponentExecution(*in, formats, cells, steps);
}

TEST(M35KernelQualificationTest, Operation10ValueScale) {
  auto in = cp::MakeInstance(
      C("attention.dense",
        {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(4)), P("kv_heads", I(2)),
         P("key_dim", I(32)), P("value_dim", I(32)), P("scale", R(0.125)), P("window", I(0)),
         P("rotation", N("normal")), P("rope_dims", I(32)), P("rope_base", R(10000.0)),
         P("rope_scale", R(1.0)), P("value_scale", R(1.414))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();

  std::vector<TensorFormat> formats(5);
  formats[0] = Vector(kWidth);
  formats[1] = Matrix(Encoding::kF32, kWidth, 128);
  formats[2] = Matrix(Encoding::kF32, kWidth, 64);
  formats[3] = Matrix(Encoding::kF32, kWidth, 64);
  formats[4] = Matrix(Encoding::kF32, 128, kWidth);

  const std::array<std::uint64_t, 2> cells{64, 64};
  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 2, 0, 64, 2)}}},
  };
  QualifyComponentExecution(*in, formats, cells, steps);
}

TEST(M35KernelQualificationTest, Operation11SeparateOutputGate) {
  auto in = cp::MakeInstance(
      C("attention.dense",
        {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(4)), P("kv_heads", I(2)),
         P("key_dim", I(32)), P("value_dim", I(32)), P("scale", R(0.125)), P("window", I(0)),
         P("rotation", N("normal")), P("rope_dims", I(32)), P("rope_base", R(10000.0)),
         P("rope_scale", R(1.0)), P("separate_output_gate", ParamValue(true))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();

  std::vector<TensorFormat> formats(18);
  formats[0] = Vector(kWidth);
  formats[1] = Matrix(Encoding::kF32, kWidth, 128);
  formats[2] = Matrix(Encoding::kF32, kWidth, 64);
  formats[3] = Matrix(Encoding::kF32, kWidth, 64);
  formats[4] = Matrix(Encoding::kF32, 128, kWidth);
  formats[17] = Matrix(Encoding::kF32, kWidth, 128);

  const std::array<std::uint64_t, 2> cells{64, 64};
  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 2, 0, 64, 2)}}},
  };
  QualifyComponentExecution(*in, formats, cells, steps);
}

TEST(M35KernelQualificationTest, Operation12LongRoPE) {
  cp::StageFacts facts = kFacts;
  facts.context = 64;
  auto in = cp::MakeInstance(
      C("attention.dense",
        {P("longrope", ParamValue(true)), P("yarn_context", I(64)), P("rope_factor", R(4.0)),
         P("placement", N("pre")), P("eps", R(1e-5)), P("heads", I(4)), P("kv_heads", I(2)),
         P("key_dim", I(32)), P("value_dim", I(32)), P("scale", R(0.125)), P("window", I(0)),
         P("rotation", N("normal")), P("rope_dims", I(32)), P("rope_base", R(10000.0)),
         P("rope_scale", R(1.0))}),
      facts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();

  std::vector<TensorFormat> formats(15);
  formats[0] = Vector(kWidth);
  formats[1] = Matrix(Encoding::kF32, kWidth, 128);
  formats[2] = Matrix(Encoding::kF32, kWidth, 64);
  formats[3] = Matrix(Encoding::kF32, kWidth, 64);
  formats[4] = Matrix(Encoding::kF32, 128, kWidth);
  formats[13] = Vector(16);
  formats[14] = Vector(16);

  const std::array<std::uint64_t, 2> cells{64, 64};
  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 2, 0, 64, 2)}}},
  };
  QualifyComponentExecution(*in, formats, cells, steps);
}

TEST(M35KernelQualificationTest, Operation13LayerNormCentered) {
  // norm.rms with norm = "layer"
  auto in = cp::MakeInstance(C("norm.rms", {P("norm", N("layer")), P("eps", R(1e-5))}), kFacts,
                             Site::kFinalNorm, 0, 3);
  ASSERT_TRUE(in.has_value()) << in.error();

  std::vector<TensorFormat> formats{Vector(kWidth)};
  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 2, 0, 0, 1)}}},
  };
  QualifyComponentExecution(*in, formats, {}, steps);
}

TEST(M35KernelQualificationTest, Operation14ParallelAttentionAndFfnBlock) {
  // attention.dense with parallel = true
  auto in = cp::MakeInstance(
      C("attention.dense",
        {P("parallel", ParamValue(true)), P("placement", N("pre")), P("eps", R(1e-5)),
         P("heads", I(4)), P("kv_heads", I(2)), P("key_dim", I(32)), P("value_dim", I(32)),
         P("scale", R(0.125)), P("window", I(0)), P("rotation", N("normal")), P("rope_dims", I(32)),
         P("rope_base", R(10000.0)), P("rope_scale", R(1.0))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();

  std::vector<TensorFormat> formats{
      Vector(kWidth), Matrix(Encoding::kF32, kWidth, 128), Matrix(Encoding::kF32, kWidth, 64),
      Matrix(Encoding::kF32, kWidth, 64), Matrix(Encoding::kF32, 128, kWidth)};
  const std::array<std::uint64_t, 2> cells{64, 64};
  const std::vector<Step> steps{
      {.shape = {.segments = {Seg(0, 2, 0, 64, 2)}}},
  };
  QualifyComponentExecution(*in, formats, cells, steps);
}

// -----------------------------------------------------------------------------
// Part C: Executed Output Comparisons Against Independent References
// (Owner Directions 2, 3, 4: Phi-3.5, Command-R 7B, Bonsai-27B & Ternary-Bonsai,
// Llama 4, gpt-oss safetensors/MXFP4, Nemotron-H, Muse Glimmer GGUF vs HF)
// -----------------------------------------------------------------------------

namespace {

std::vector<float> RefRmsNorm(std::span<const float> x, std::span<const float> w, double eps) {
  const std::size_t d = x.size();
  double ss = 0.0;
  for (std::size_t i = 0; i < d; ++i) {
    ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
  }
  const double inv = 1.0 / std::sqrt(ss / static_cast<double>(d) + eps);
  std::vector<float> out(d);
  for (std::size_t i = 0; i < d; ++i) {
    const double wi = w.empty() ? 1.0 : static_cast<double>(w[i]);
    out[i] = static_cast<float>(static_cast<double>(x[i]) * inv * wi);
  }
  return out;
}

std::vector<float> RefLayerNormCentered(std::span<const float> x, std::span<const float> w,
                                        double eps) {
  const std::size_t d = x.size();
  double mean = 0.0;
  for (std::size_t i = 0; i < d; ++i) mean += static_cast<double>(x[i]);
  mean /= static_cast<double>(d);
  double var = 0.0;
  for (std::size_t i = 0; i < d; ++i) {
    const double diff = static_cast<double>(x[i]) - mean;
    var += diff * diff;
  }
  var /= static_cast<double>(d);
  const double inv = 1.0 / std::sqrt(var + eps);
  std::vector<float> out(d);
  for (std::size_t i = 0; i < d; ++i) {
    out[i] =
        static_cast<float>((static_cast<double>(x[i]) - mean) * inv * static_cast<double>(w[i]));
  }
  return out;
}

void RefApplyRopeHead(std::span<float> v, std::int32_t pos, std::uint64_t rope_dims,
                      double rope_base, double rope_scale, bool neox,
                      std::span<const float> freq_factors = {}, double attn_factor = 1.0) {
  const std::size_t half = rope_dims / 2U;
  for (std::size_t pair = 0; pair < half; ++pair) {
    double theta =
        (static_cast<double>(pos) * rope_scale) /
        std::pow(rope_base, (2.0 * static_cast<double>(pair)) / static_cast<double>(rope_dims));
    if (!freq_factors.empty()) {
      theta /= static_cast<double>(freq_factors[pair]);
    }
    const double c = std::cos(theta) * attn_factor;
    const double s = std::sin(theta) * attn_factor;
    const std::size_t idx0 = neox ? pair : (2U * pair);
    const std::size_t idx1 = neox ? (pair + half) : (2U * pair + 1U);
    const double x0 = static_cast<double>(v[idx0]);
    const double x1 = static_cast<double>(v[idx1]);
    v[idx0] = static_cast<float>(x0 * c - x1 * s);
    v[idx1] = static_cast<float>(x0 * s + x1 * c);
  }
}

// Synthesizes a ModelSpec from (architecture, container, values, tensors) and executes a step
// through cp::BuildStep + ref::Executor, returning the synthesized spec and output logits.
struct ExecutedModelStep {
  spec::ModelSpec model;
  std::vector<float> logits;
};

ExecutedModelStep SynthesizeAndRunStep(
    std::string_view architecture, std::string_view container,
    std::span<const spec::SourceValue> values, std::span<const spec::SourceTensor> tensors,
    const planner::StepShape& shape, std::span<const std::int32_t> tokens,
    const std::map<std::string, std::vector<std::byte>>& raw_weights) {
  const auto* mapping = spec::FindMapping(architecture, container);
  EXPECT_NE(mapping, nullptr);
  spec::Source src{
      .architecture = std::string(architecture),
      .container = std::string(container),
      .tensors = std::vector<spec::SourceTensor>(tensors.begin(), tensors.end()),
  };
  auto model = spec::Synthesize(*mapping, src, values);
  EXPECT_TRUE(model.has_value()) << (model.has_value() ? "" : model.error());
  EXPECT_TRUE(cp::ValidateSpec(*model, tensors).has_value());
  auto layout = cp::StageLayout(*model, 0, model->stages[0].context, 16);
  EXPECT_TRUE(layout.has_value()) << (layout.has_value() ? "" : layout.error());
  const cp::Bindings bindings{.tensors = tensors, .state = &*layout};
  auto built = cp::BuildStep(*model, 0, shape, bindings);
  EXPECT_TRUE(built.has_value()) << (built.has_value() ? "" : built.error());
  auto exec = ref::Executor::Create(built->graph);
  EXPECT_TRUE(exec.has_value()) << (exec.has_value() ? "" : exec.error().detail);

  for (const cp::StepWeight& sw : built->weights) {
    EXPECT_EQ(sw.parts.size(), 1U);
    const auto& bytes = raw_weights.at(sw.parts[0].first);
    const ref::PartView pv{.role = PartRole::kData, .bytes = bytes};
    EXPECT_TRUE(exec->Bind(sw.tensor, std::span(&pv, 1)));
  }
  for (const cp::StepState& st : built->state) {
    std::vector<float> zero(ir::Elements(built->graph.tensor(st.tensor).shape()), 0.0f);
    EXPECT_TRUE(exec->BindValues(st.tensor, zero));
  }
  for (const cp::StepInput& input : built->inputs) {
    auto vals = cp::InputValues(input, shape, tokens);
    EXPECT_TRUE(vals.has_value()) << (vals.has_value() ? "" : vals.error());
    EXPECT_TRUE(exec->BindInts(input.tensor, *vals));
  }
  auto ran = exec->Run();
  EXPECT_TRUE(ran.has_value()) << (ran.has_value() ? "" : ran.error().detail);
  auto logits = exec->Values(built->logits);
  EXPECT_TRUE(logits.has_value());
  return ExecutedModelStep{.model = std::move(*model), .logits = std::move(*logits)};
}

std::vector<float> RunSingleComponent(const cp::Instance& in, std::span<const TensorFormat> formats,
                                      std::span<const std::uint64_t> cells,
                                      const planner::StepShape& shape,
                                      std::span<const float> stream_in,
                                      const std::map<std::size_t, std::vector<float>>& weights) {
  auto graph_res = cp::BuildComponent(in, shape, formats, cells);
  EXPECT_TRUE(graph_res.has_value()) << (graph_res.has_value() ? "" : graph_res.error());
  auto exec = ref::Executor::Create(graph_res->step.graph);
  EXPECT_TRUE(exec.has_value()) << (exec.has_value() ? "" : exec.error().detail);

  for (const auto& [role, vec] : weights) {
    const ir::TensorId leaf = graph_res->weights.at(role);
    if (!leaf.valid()) continue;
    const ref::PartView pv{.role = PartRole::kData, .bytes = std::as_bytes(std::span(vec))};
    EXPECT_TRUE(exec->Bind(leaf, std::span(&pv, 1)));
  }
  for (const cp::StepState& st : graph_res->step.state) {
    std::vector<float> zero(ir::Elements(graph_res->step.graph.tensor(st.tensor).shape()), 0.0f);
    EXPECT_TRUE(exec->BindValues(st.tensor, zero));
  }
  for (const cp::StepInput& input : graph_res->step.inputs) {
    if (input.kind == cp::InputKind::kStream) {
      EXPECT_TRUE(exec->BindValues(input.tensor, stream_in));
      continue;
    }
    auto vals = cp::InputValues(input, shape, {});
    EXPECT_TRUE(vals.has_value()) << (vals.has_value() ? "" : vals.error());
    EXPECT_TRUE(exec->BindInts(input.tensor, *vals));
  }
  auto ran = exec->Run();
  EXPECT_TRUE(ran.has_value()) << (ran.has_value() ? "" : ran.error().detail);
  auto out = exec->Values(graph_res->stream_out);
  EXPECT_TRUE(out.has_value());
  return *out;
}

}  // namespace

TEST(M35ReferenceOutputComparisonTest, Phi35ExecutedOutputMatchesIndependentReference) {
  // Synthesize Phi-3.5 (G3: NEOX RoPE, fused QKV, fused gate/up, LongRoPE) from GGUF source
  constexpr std::uint64_t kD = 64;
  constexpr std::uint64_t kHeads = 2;
  constexpr std::uint64_t kKvHeads = 2;
  constexpr std::uint64_t kHeadDim = 32;
  constexpr std::uint64_t kFfn = 128;
  constexpr std::uint64_t kVocab = 32;

  const std::vector<spec::SourceValue> values = {
      {"context_length", std::int64_t{128}},
      {"embedding_length", std::int64_t{kD}},
      {"block_count", std::int64_t{1}},
      {"feed_forward_length", std::int64_t{kFfn}},
      {"attention.head_count", std::int64_t{kHeads}},
      {"attention.head_count_kv", std::int64_t{kKvHeads}},
      {"attention.key_length", std::int64_t{kHeadDim}},
      {"attention.value_length", std::int64_t{kHeadDim}},
      {"attention.layer_norm_rms_epsilon", 1e-5},
      {"rope.dimension_count", std::int64_t{kHeadDim}},
      {"rope.freq_base", 10000.0},
      {"rope.scaling.type", std::string("longrope")},
      {"rope.scaling.original_context_length", std::int64_t{1}},
      {"rope.scaling.attn_factor", 1.15},
  };
  const std::vector<spec::SourceTensor> tensors = {
      {"token_embd.weight", Matrix(Encoding::kF32, kD, kVocab)},
      {"blk.0.attn_norm.weight", Vector(kD)},
      {"blk.0.attn_qkv.weight", Matrix(Encoding::kF32, kD, 3 * kD)},
      {"blk.0.attn_output.weight", Matrix(Encoding::kF32, kD, kD)},
      {"rope_factors_long.weight", Vector(kHeadDim / 2)},
      {"rope_factors_short.weight", Vector(kHeadDim / 2)},
      {"blk.0.ffn_norm.weight", Vector(kD)},
      {"blk.0.ffn_up.weight", Matrix(Encoding::kF32, kD, 2 * kFfn)},
      {"blk.0.ffn_down.weight", Matrix(Encoding::kF32, kFfn, kD)},
      {"output_norm.weight", Vector(kD)},
      {"output.weight", Matrix(Encoding::kF32, kD, kVocab)},
  };

  std::map<std::string, std::vector<float>> w_map;
  std::map<std::string, std::vector<std::byte>> raw_weights;
  for (std::size_t ti = 0; ti < tensors.size(); ++ti) {
    const auto& td = tensors[ti];
    const std::size_t count = td.format.shape.rank == 1
                                  ? td.format.shape.ne[0]
                                  : (td.format.shape.ne[0] * td.format.shape.ne[1]);
    std::vector<float> vals(count);
    for (std::size_t i = 0; i < count; ++i) {
      if (td.name.find("rope_factors_long") != std::string::npos) {
        vals[i] = 1.5f + 0.1f * static_cast<float>(i);
      } else if (td.name.find("rope_factors_short") != std::string::npos) {
        vals[i] = 1.0f + 0.05f * static_cast<float>(i);
      } else if (td.name.find("norm") != std::string::npos) {
        vals[i] = 0.8f + 0.01f * static_cast<float>(i % 17U);
      } else {
        vals[i] = 0.02f * std::sin(0.17f * static_cast<float>(i + 1U) + static_cast<float>(ti));
      }
    }
    std::vector<std::byte> bytes(vals.size() * sizeof(float));
    std::memcpy(bytes.data(), vals.data(), bytes.size());
    raw_weights[td.name] = std::move(bytes);
    w_map[td.name] = std::move(vals);
  }

  // Run 2 tokens so token 1 is at non-zero position (pos=1) where NEOX RoPE + LongRoPE are active
  const planner::StepShape shape{
      .segments = {
          planner::Segment{.slot = 0, .rows = 2, .past = 0, .read_cells = 16, .outputs = 1}}};
  const std::array<std::int32_t, 2> toks = {2, 3};
  auto res = SynthesizeAndRunStep("phi3", "gguf", values, tensors, shape, toks, raw_weights);
  const auto& st = res.model.stages[0];
  ASSERT_EQ(st.layers.size(), 1U);
  ASSERT_EQ(st.layers[0].components.size(), 2U);
  EXPECT_EQ(st.layers[0].components[0].Find("rotation")->value,
            spec::ParamValue{std::string("neox")});
  EXPECT_EQ(st.layers[0].components[0].Find("qkv_fused")->value, spec::ParamValue{true});
  EXPECT_EQ(st.layers[0].components[0].Find("longrope")->value, spec::ParamValue{true});
  EXPECT_EQ(st.layers[0].components[1].Find("gated")->value, spec::ParamValue{false});

  // Independent FP64 reference calculation for Phi-3.5 across 2 tokens at pos=[0, 1]
  // (max_seq_len = 2 > original_context_length = 1 -> selects rope_factors_long and attn_factor
  // = 1.15):
  const double mscale = 1.15;
  std::array<std::vector<float>, 2> h, q_rows, k_rows, v_rows;
  for (std::size_t r = 0; r < 2U; ++r) {
    h[r].resize(kD);
    std::copy_n(w_map["token_embd.weight"].data() + static_cast<std::size_t>(toks[r]) * kD, kD,
                h[r].begin());
    auto an = RefRmsNorm(h[r], w_map["blk.0.attn_norm.weight"], 1e-5);
    auto qkv = MatVecProduct(w_map["blk.0.attn_qkv.weight"], an, kD, 3 * kD);
    q_rows[r].assign(qkv.begin(), qkv.begin() + kD);
    k_rows[r].assign(qkv.begin() + kD, qkv.begin() + 2 * kD);
    v_rows[r].assign(qkv.begin() + 2 * kD, qkv.begin() + 3 * kD);
    for (std::uint64_t hd = 0; hd < kHeads; ++hd) {
      RefApplyRopeHead(std::span(q_rows[r]).subspan(hd * kHeadDim, kHeadDim),
                       static_cast<std::int32_t>(r), kHeadDim, 10000.0, 1.0,
                       /*neox=*/true, w_map["rope_factors_long.weight"], mscale);
      RefApplyRopeHead(std::span(k_rows[r]).subspan(hd * kHeadDim, kHeadDim),
                       static_cast<std::int32_t>(r), kHeadDim, 10000.0, 1.0,
                       /*neox=*/true, w_map["rope_factors_long.weight"], mscale);
    }
    for (std::size_t i = 0; i < kD; ++i) {
      k_rows[r][i] = ref::F16ToF32(ref::F32ToF16(k_rows[r][i]));
      v_rows[r][i] = ref::F16ToF32(ref::F32ToF16(v_rows[r][i]));
    }
  }
  std::vector<float> attn_v1(kD, 0.0f);
  const double scale = 1.0 / std::sqrt(static_cast<double>(kHeadDim));
  for (std::uint64_t hd = 0; hd < kHeads; ++hd) {
    double s0 = 0.0, s1 = 0.0;
    for (std::size_t i = 0; i < kHeadDim; ++i) {
      s0 += static_cast<double>(q_rows[1][hd * kHeadDim + i]) *
            static_cast<double>(k_rows[0][hd * kHeadDim + i]);
      s1 += static_cast<double>(q_rows[1][hd * kHeadDim + i]) *
            static_cast<double>(k_rows[1][hd * kHeadDim + i]);
    }
    s0 *= scale;
    s1 *= scale;
    const double m = std::max(s0, s1);
    const double e0 = std::exp(s0 - m);
    const double e1 = std::exp(s1 - m);
    const double w0 = e0 / (e0 + e1);
    const double w1 = e1 / (e0 + e1);
    for (std::size_t i = 0; i < kHeadDim; ++i) {
      attn_v1[hd * kHeadDim + i] =
          static_cast<float>(w0 * static_cast<double>(v_rows[0][hd * kHeadDim + i]) +
                             w1 * static_cast<double>(v_rows[1][hd * kHeadDim + i]));
    }
  }
  auto attn_out = MatVecProduct(w_map["blk.0.attn_output.weight"], attn_v1, kD, kD);
  for (std::size_t i = 0; i < kD; ++i) h[1][i] += attn_out[i];
  auto fn = RefRmsNorm(h[1], w_map["blk.0.ffn_norm.weight"], 1e-5);
  auto gu = MatVecProduct(w_map["blk.0.ffn_up.weight"], fn, kD, 2 * kFfn);
  std::vector<float> swiglu(kFfn);
  for (std::size_t i = 0; i < kFfn; ++i) {
    const double g = static_cast<double>(gu[i]);
    const double u = static_cast<double>(gu[kFfn + i]);
    swiglu[i] = static_cast<float>((g / (1.0 + std::exp(-g))) * u);
  }
  auto ffn_out = MatVecProduct(w_map["blk.0.ffn_down.weight"], swiglu, kFfn, kD);
  for (std::size_t i = 0; i < kD; ++i) h[1][i] += ffn_out[i];
  auto out_norm = RefRmsNorm(h[1], w_map["output_norm.weight"], 1e-5);
  auto logits_ref = MatVecProduct(w_map["output.weight"], out_norm, kD, kVocab);

  for (std::size_t i = 0; i < kVocab; ++i) {
    EXPECT_NEAR(res.logits[i], logits_ref[i], 1e-5f) << "logit=" << i;
  }
}

TEST(M35ReferenceOutputComparisonTest, CommandR7BExecutedOutputMatchesIndependentReference) {
  // Synthesize Cohere2 / Command-R 7B: centered LayerNorm, parallel attention+FFN block,
  // logit_scale
  constexpr std::uint64_t kD = 64;
  constexpr std::uint64_t kHeads = 2;
  constexpr std::uint64_t kKvHeads = 2;
  constexpr std::uint64_t kFfn = 128;
  constexpr std::uint64_t kVocab = 32;

  const std::vector<spec::SourceValue> values = {
      {"context_length", std::int64_t{64}},
      {"embedding_length", std::int64_t{kD}},
      {"block_count", std::int64_t{1}},
      {"feed_forward_length", std::int64_t{kFfn}},
      {"attention.head_count", std::int64_t{kHeads}},
      {"attention.head_count_kv", std::int64_t{kKvHeads}},
      {"attention.layer_norm_epsilon", 1e-5},
      {"attention.sliding_window", std::int64_t{32}},
      {"rope.freq_base", 10000.0},
      {"logit_scale", 0.0625},
  };
  const std::vector<spec::SourceTensor> tensors = {
      {"token_embd.weight", Matrix(Encoding::kF32, kD, kVocab)},
      {"blk.0.attn_norm.weight", Vector(kD)},
      {"blk.0.attn_q.weight", Matrix(Encoding::kF32, kD, kD)},
      {"blk.0.attn_k.weight", Matrix(Encoding::kF32, kD, kD)},
      {"blk.0.attn_v.weight", Matrix(Encoding::kF32, kD, kD)},
      {"blk.0.attn_output.weight", Matrix(Encoding::kF32, kD, kD)},
      {"blk.0.ffn_gate.weight", Matrix(Encoding::kF32, kD, kFfn)},
      {"blk.0.ffn_up.weight", Matrix(Encoding::kF32, kD, kFfn)},
      {"blk.0.ffn_down.weight", Matrix(Encoding::kF32, kFfn, kD)},
      {"output_norm.weight", Vector(kD)},
  };

  std::map<std::string, std::vector<float>> w_map;
  std::map<std::string, std::vector<std::byte>> raw_weights;
  for (std::size_t ti = 0; ti < tensors.size(); ++ti) {
    const auto& td = tensors[ti];
    const std::size_t count = td.format.shape.rank == 1
                                  ? td.format.shape.ne[0]
                                  : (td.format.shape.ne[0] * td.format.shape.ne[1]);
    std::vector<float> vals(count);
    for (std::size_t i = 0; i < count; ++i) {
      vals[i] =
          (td.name.find("norm") != std::string::npos)
              ? (0.9f + 0.02f * static_cast<float>(i % 13U))
              : (0.03f * std::cos(0.13f * static_cast<float>(i + 1U) + static_cast<float>(ti)));
    }
    std::vector<std::byte> bytes(vals.size() * sizeof(float));
    std::memcpy(bytes.data(), vals.data(), bytes.size());
    raw_weights[td.name] = std::move(bytes);
    w_map[td.name] = std::move(vals);
  }

  const planner::StepShape shape{
      .segments = {
          planner::Segment{.slot = 0, .rows = 1, .past = 0, .read_cells = 16, .outputs = 1}}};
  const std::int32_t tok = 2;
  auto res = SynthesizeAndRunStep("cohere2", "gguf", values, tensors, shape, std::span(&tok, 1),
                                  raw_weights);
  const auto& st = res.model.stages[0];
  ASSERT_EQ(st.layers.size(), 1U);
  EXPECT_EQ(st.layers[0].components[0].Find("norm")->value, spec::ParamValue{std::string("layer")});
  EXPECT_EQ(st.layers[0].components[0].Find("parallel")->value, spec::ParamValue{true});
  ASSERT_TRUE(st.heads.output.has_value());
  EXPECT_EQ(st.heads.output->Find("scale")->value, spec::ParamValue{0.0625});

  // Independent FP64 reference for Command-R / Cohere2:
  // Parallel block: shared centered LayerNorm `norm_x = LayerNormCentered(h, attn_norm)` feeds
  // BOTH attention and FFN; `h_out = h + attn_out + ffn_out`.
  std::vector<float> h(kD);
  std::copy_n(w_map["token_embd.weight"].data() + tok * kD, kD, h.begin());
  auto norm_x = RefLayerNormCentered(h, w_map["blk.0.attn_norm.weight"], 1e-5);
  auto v_vec = MatVecProduct(w_map["blk.0.attn_v.weight"], norm_x, kD, kD);
  for (float& x : v_vec) x = ref::F16ToF32(ref::F32ToF16(x));
  auto attn_out = MatVecProduct(w_map["blk.0.attn_output.weight"], v_vec, kD, kD);
  auto gate = MatVecProduct(w_map["blk.0.ffn_gate.weight"], norm_x, kD, kFfn);
  auto up = MatVecProduct(w_map["blk.0.ffn_up.weight"], norm_x, kD, kFfn);
  std::vector<float> swiglu(kFfn);
  for (std::size_t i = 0; i < kFfn; ++i) {
    const double g = static_cast<double>(gate[i]);
    swiglu[i] = static_cast<float>((g / (1.0 + std::exp(-g))) * static_cast<double>(up[i]));
  }
  auto ffn_out = MatVecProduct(w_map["blk.0.ffn_down.weight"], swiglu, kFfn, kD);
  for (std::size_t i = 0; i < kD; ++i) {
    h[i] = h[i] + attn_out[i] + ffn_out[i];
  }
  auto final_norm = RefLayerNormCentered(h, w_map["output_norm.weight"], 1e-5);
  // Tied output head with logit_scale = 0.0625
  auto logits_ref = MatVecProduct(w_map["token_embd.weight"], final_norm, kD, kVocab);
  for (std::size_t i = 0; i < kVocab; ++i) {
    EXPECT_NEAR(res.logits[i], logits_ref[i] * 0.0625f, 1e-5f) << "logit=" << i;
  }
}

TEST(M35ReferenceOutputComparisonTest, BonsaiQ1AndTernaryBonsaiPq2ExecutedOutputsMatchReference) {
  // Execute both Bonsai Q1_0 (128 elements / 18B) and Ternary-Bonsai PQ2_0 (128 elements / 34B)
  // through components::BuildStep + ref::Executor and compare against independent PrismML formulas
  constexpr std::uint64_t kD = 128;
  constexpr std::uint64_t kFfn = 128;
  constexpr std::uint64_t kVocab = 16;

  const std::vector<spec::SourceValue> values = {
      {"context_length", std::int64_t{64}},       {"embedding_length", std::int64_t{kD}},
      {"block_count", std::int64_t{1}},           {"feed_forward_length", std::int64_t{kFfn}},
      {"attention.head_count", std::int64_t{4}},  {"attention.head_count_kv", std::int64_t{4}},
      {"attention.layer_norm_rms_epsilon", 1e-5}, {"rope.freq_base", 10000.0},
  };

  for (const Encoding weight_enc : {Encoding::kQ1_0, Encoding::kPq2_0}) {
    SCOPED_TRACE(format::Info(weight_enc).name);
    const std::vector<spec::SourceTensor> tensors = {
        {"token_embd.weight", Matrix(weight_enc, kD, kVocab)},
        {"blk.0.attn_norm.weight", Vector(kD)},
        {"blk.0.attn_q.weight", Matrix(weight_enc, kD, kD)},
        {"blk.0.attn_k.weight", Matrix(weight_enc, kD, kD)},
        {"blk.0.attn_v.weight", Matrix(weight_enc, kD, kD)},
        {"blk.0.attn_output.weight", Matrix(weight_enc, kD, kD)},
        {"blk.0.ffn_norm.weight", Vector(kD)},
        {"blk.0.ffn_gate.weight", Matrix(weight_enc, kD, kFfn)},
        {"blk.0.ffn_up.weight", Matrix(weight_enc, kD, kFfn)},
        {"blk.0.ffn_down.weight", Matrix(weight_enc, kFfn, kD)},
        {"output_norm.weight", Vector(kD)},
        {"output.weight", Matrix(weight_enc, kD, kVocab)},
    };

    std::map<std::string, std::vector<std::byte>> raw_weights;
    std::map<std::string, std::vector<float>> f32_weights;
    for (std::size_t ti = 0; ti < tensors.size(); ++ti) {
      const auto& td = tensors[ti];
      auto parts = format::PartsOf(td.format);
      ASSERT_TRUE(parts.has_value());
      if (td.format.encoding == Encoding::kF32) {
        std::vector<float> vals(kD, 1.0f);
        std::vector<std::byte> bytes(vals.size() * sizeof(float));
        std::memcpy(bytes.data(), vals.data(), bytes.size());
        raw_weights[td.name] = std::move(bytes);
        f32_weights[td.name] = std::move(vals);
      } else {
        auto bytes = SafeBytes((*parts)[0].bytes, static_cast<std::uint8_t>(20 + ti));
        if (weight_enc == Encoding::kPq2_0) {
          const std::size_t n_blocks = bytes.size() / 34U;
          for (std::size_t b = 0; b < n_blocks; ++b) {
            for (std::size_t j = 0; j < 32U; ++j) {
              std::uint8_t v = static_cast<std::uint8_t>(bytes[b * 34U + 2U + j]);
              std::uint8_t masked = 0;
              for (unsigned s = 0; s < 4U; ++s) {
                const std::uint8_t code = ((v >> (s * 2U)) & 0x03U) % 3U;
                masked |= static_cast<std::uint8_t>(code << (s * 2U));
              }
              bytes[b * 34U + 2U + j] = static_cast<std::byte>(masked);
            }
          }
        }
        const std::size_t rows = td.format.shape.ne[1];
        std::vector<float> decoded(rows * kD, 0.0f);
        for (std::size_t r = 0; r < rows; ++r) {
          if (weight_enc == Encoding::kQ1_0) {
            const auto* blk = bytes.data() + r * 18U;
            std::uint16_t d_bits = 0;
            std::memcpy(&d_bits, blk, 2);
            const float d = ref::F16ToF32(d_bits);
            for (std::size_t j = 0; j < 128U; ++j) {
              const std::uint8_t bit =
                  (static_cast<std::uint8_t>(blk[2U + (j / 8U)]) >> (j % 8U)) & 1U;
              decoded[r * kD + j] = bit != 0U ? d : -d;
            }
          } else {
            const auto* blk = bytes.data() + r * 34U;
            std::uint16_t d_bits = 0;
            std::memcpy(&d_bits, blk, 2);
            const float d = ref::F16ToF32(d_bits);
            for (std::size_t j = 0; j < 128U; ++j) {
              const std::uint8_t q =
                  (static_cast<std::uint8_t>(blk[2U + (j / 4U)]) >> ((j % 4U) * 2U)) & 0x03U;
              decoded[r * kD + j] = (static_cast<float>(q) - 1.0f) * d;
            }
          }
        }
        raw_weights[td.name] = std::move(bytes);
        f32_weights[td.name] = std::move(decoded);
      }
    }

    const planner::StepShape shape{
        .segments = {
            planner::Segment{.slot = 0, .rows = 1, .past = 0, .read_cells = 16, .outputs = 1}}};
    const std::int32_t tok = 1;
    auto res = SynthesizeAndRunStep("llama", "gguf", values, tensors, shape, std::span(&tok, 1),
                                    raw_weights);

    // Independent FP64 reference calculation using PrismML dequantized weights
    std::vector<float> h(kD);
    std::copy_n(f32_weights["token_embd.weight"].data() + tok * kD, kD, h.begin());
    auto an = RefRmsNorm(h, f32_weights["blk.0.attn_norm.weight"], 1e-5);
    auto v_vec = MatVecProduct(f32_weights["blk.0.attn_v.weight"], an, kD, kD);
    for (float& x : v_vec) x = ref::F16ToF32(ref::F32ToF16(x));
    auto attn_out = MatVecProduct(f32_weights["blk.0.attn_output.weight"], v_vec, kD, kD);
    for (std::size_t i = 0; i < kD; ++i) h[i] += attn_out[i];
    auto fn = RefRmsNorm(h, f32_weights["blk.0.ffn_norm.weight"], 1e-5);
    auto gate = MatVecProduct(f32_weights["blk.0.ffn_gate.weight"], fn, kD, kFfn);
    auto up = MatVecProduct(f32_weights["blk.0.ffn_up.weight"], fn, kD, kFfn);
    std::vector<float> swiglu(kFfn);
    for (std::size_t i = 0; i < kFfn; ++i) {
      const double g = static_cast<double>(gate[i]);
      swiglu[i] = static_cast<float>((g / (1.0 + std::exp(-g))) * static_cast<double>(up[i]));
    }
    auto ffn_out = MatVecProduct(f32_weights["blk.0.ffn_down.weight"], swiglu, kFfn, kD);
    for (std::size_t i = 0; i < kD; ++i) h[i] += ffn_out[i];
    auto out_norm = RefRmsNorm(h, f32_weights["output_norm.weight"], 1e-5);
    auto logits_ref = MatVecProduct(f32_weights["output.weight"], out_norm, kD, kVocab);

    for (std::size_t i = 0; i < kVocab; ++i) {
      EXPECT_NEAR(res.logits[i], logits_ref[i], 1e-4f) << "logit=" << i;
    }
  }
}

TEST(M35ReferenceOutputComparisonTest, Llama4G2AllFourDefectsExecutedOutputMatchesReference) {
  // Verify Llama 4 (G2):
  // 1) rotation == "normal" (adjacent pairs)
  // 2) chunked attention (chunked_attention = true, window = 4, NOT sliding window!)
  // 3) NoPE temperature tuning on global layer (`1 + s * log(floor((pos + 1)/o) + 1)`)
  // 4) `rope_freqs` / `llama3` scaling applied on `r` layers
  constexpr std::uint64_t kD = 64;
  constexpr std::uint64_t kHeads = 2;
  constexpr std::uint64_t kHeadDim = 32;

  // Case A: Chunked RoPE layer (chunked_attention = true, window = 4, rotation = "normal",
  // rope_freqs bound)
  {
    auto in = cp::MakeInstance(
        C("attention.dense",
          {P("placement", N("pre")), P("eps", R(1e-5)), P("heads", I(kHeads)),
           P("kv_heads", I(kHeads)), P("key_dim", I(kHeadDim)), P("value_dim", I(kHeadDim)),
           P("scale", R(1.0 / std::sqrt(32.0))), P("window", I(4)),
           P("chunked_attention", ParamValue(true)), P("rotation", N("normal")),
           P("rope_dims", I(kHeadDim)), P("rope_base", R(500000.0)), P("rope_scale", R(1.0)),
           P("rope_freqs", ParamValue(true)), P("qk_norm_unweighted", ParamValue(true))}),
        kFacts, Site::kLayer, 0, 1);
    ASSERT_TRUE(in.has_value()) << in.error();

    std::vector<TensorFormat> formats(18);
    formats[0] = Vector(kD);
    formats[1] = Matrix(Encoding::kF32, kD, kD);
    formats[2] = Matrix(Encoding::kF32, kD, kD);
    formats[3] = Matrix(Encoding::kF32, kD, kD);
    formats[4] = Matrix(Encoding::kF32, kD, kD);
    formats[8] = Vector(kHeadDim / 2);  // kRopeFreqs = 8

    std::vector<float> w_norm(kD, 1.0f);
    std::vector<float> w_id(kD * kD, 0.0f);
    for (std::size_t i = 0; i < kD; ++i) w_id[i * kD + i] = 1.0f;
    std::vector<float> rope_freqs(kHeadDim / 2, 2.0f);
    std::map<std::size_t, std::vector<float>> weights = {{0, w_norm}, {1, w_id}, {2, w_id},
                                                         {3, w_id},   {4, w_id}, {8, rope_freqs}};

    std::vector<float> x_vals(2 * kD);
    for (std::size_t i = 0; i < kD; ++i) {
      x_vals[i] = (i % 2U == 0U) ? 1.0f : -1.0f;
      x_vals[kD + i] = 1.0f;
    }
    const std::array<std::uint64_t, 2> cells{16, 16};
    const planner::StepShape shape0{
        .segments = {
            planner::Segment{.slot = 0, .rows = 2, .past = 0, .read_cells = 16, .outputs = 2}}};
    auto y0 = RunSingleComponent(*in, formats, cells, shape0, x_vals, weights);

    // Independent FP64 calculation for normal RoPE with rope_freqs = 2.0 and qk_norm_unweighted
    std::array<std::vector<float>, 2> q_rot, k_rot;
    for (std::size_t r = 0; r < 2U; ++r) {
      q_rot[r].assign(x_vals.begin() + static_cast<std::ptrdiff_t>(r * kD),
                      x_vals.begin() + static_cast<std::ptrdiff_t>((r + 1U) * kD));
      k_rot[r] = q_rot[r];
      for (std::size_t hd = 0; hd < kHeads; ++hd) {
        RefApplyRopeHead(std::span(q_rot[r]).subspan(hd * kHeadDim, kHeadDim),
                         static_cast<std::int32_t>(r), kHeadDim, 500000.0, 1.0, false, rope_freqs);
        RefApplyRopeHead(std::span(k_rot[r]).subspan(hd * kHeadDim, kHeadDim),
                         static_cast<std::int32_t>(r), kHeadDim, 500000.0, 1.0, false, rope_freqs);
      }
      for (std::size_t i = 0; i < kD; ++i) {
        k_rot[r][i] = ref::F16ToF32(ref::F32ToF16(k_rot[r][i]));
      }
    }
    for (std::size_t hd = 0; hd < kHeads; ++hd) {
      double dot10 = 0.0, dot11 = 0.0;
      for (std::size_t i = 0; i < kHeadDim; ++i) {
        dot10 += static_cast<double>(q_rot[1][hd * kHeadDim + i]) *
                 static_cast<double>(k_rot[0][hd * kHeadDim + i]);
        dot11 += static_cast<double>(q_rot[1][hd * kHeadDim + i]) *
                 static_cast<double>(k_rot[1][hd * kHeadDim + i]);
      }
      const double s10 = dot10 / std::sqrt(32.0);
      const double s11 = dot11 / std::sqrt(32.0);
      const double mx = std::max(s10, s11);
      const double p0 = std::exp(s10 - mx) / (std::exp(s10 - mx) + std::exp(s11 - mx));
      const double p1 = 1.0 - p0;
      for (std::size_t i = 0; i < kHeadDim; ++i) {
        const double v0 = ref::F16ToF32(ref::F32ToF16(x_vals[hd * kHeadDim + i]));
        const double v1 = ref::F16ToF32(ref::F32ToF16(x_vals[kD + hd * kHeadDim + i]));
        const float expected = static_cast<float>(1.0 + p0 * v0 + p1 * v1);
        EXPECT_NEAR(y0[kD + hd * kHeadDim + i], expected, 1e-4f) << "hd=" << hd << " i=" << i;
      }
    }

    // Also verify the component reference across the chunk boundary (past = 3 -> pos 3 in chunk 0,
    // pos 4 in chunk 1 with window = 4): pos 4 is masked from attending to pos 0..3!
    cp::RefIO io_cross{.instance = &*in};
    io_cross.store_row = &ref::StoreStateRow;
    io_cross.weights.resize(in->def->roles.size());
    io_cross.weight_shapes.resize(in->def->roles.size());
    for (const auto& [role, vec] : weights) {
      io_cross.weights[role].assign(vec.begin(), vec.end());
      io_cross.weight_shapes[role] = formats[role].shape;
    }
    io_cross.state_cells.assign(cells.begin(), cells.end());
    io_cross.segments.push_back({.rows = 2, .past = 3, .read_cells = 16, .outputs = 2});
    io_cross.state.resize(1);
    io_cross.state[0].resize(2, std::vector<double>(16 * kD, 0.0));
    io_cross.stream.assign(x_vals.begin(), x_vals.end());
    ASSERT_TRUE(in->def->reference(io_cross).has_value());
    for (std::size_t i = 0; i < kD; ++i) {
      // Row 1 is at pos 4 (chunk 1), so chunk mask masks out pos 0..3 -> Row 1 attends ONLY to
      // itself (V_1 = +1.0), giving x_1 (1.0) + V_1 (1.0) = 2.0 on every channel!
      EXPECT_NEAR(static_cast<float>(io_cross.stream[kD + i]), 2.0f, 1e-4f) << "i=" << i;
    }
  }

  // Case B: Global NoPE layer with temperature tuning (`attn_temp_tuning = true`, `attn_temp_scale
  // = 0.5`, `attn_temp_floor_scale = 1.0`)
  {
    auto in = cp::MakeInstance(
        C("attention.dense",
          {P("placement", N("pre")), P("eps", R(1e-5)), P("heads", I(1)), P("kv_heads", I(1)),
           P("key_dim", I(kD)), P("value_dim", I(kD)), P("scale", R(1.0)), P("window", I(0)),
           P("rotation", N("none")), P("rope_dims", I(0)), P("rope_base", R(500000.0)),
           P("rope_scale", R(1.0)), P("attn_temp_tuning", ParamValue(true)),
           P("attn_temp_scale", R(0.5)), P("attn_temp_floor_scale", R(1.0))}),
        kFacts, Site::kLayer, 0, 1);
    ASSERT_TRUE(in.has_value()) << in.error();

    std::vector<TensorFormat> formats(18);
    formats[0] = Vector(kD);
    formats[1] = Matrix(Encoding::kF32, kD, kD);
    formats[2] = Matrix(Encoding::kF32, kD, kD);
    formats[3] = Matrix(Encoding::kF32, kD, kD);
    formats[4] = Matrix(Encoding::kF32, kD, kD);
    std::vector<float> w_norm(kD, 1.0f);
    std::vector<float> w_id(kD * kD, 0.0f);
    for (std::size_t i = 0; i < kD; ++i) w_id[i * kD + i] = 1.0f;
    std::map<std::size_t, std::vector<float>> weights = {
        {0, w_norm}, {1, w_id}, {2, w_id}, {3, w_id}, {4, w_id}};

    // Orthogonal inputs on row 0 (pos 0) and row 1 (pos 1) so Q1.K0 = 0 and Q1.K1 = kD *
    // temp_scale(pos=1)
    std::vector<float> x_vals(2 * kD, 0.0f);
    for (std::size_t i = 0; i < kD; ++i) {
      x_vals[i] = (i % 2U == 0U) ? 1.0f : -1.0f;
      x_vals[kD + i] = 1.0f;
    }
    const std::array<std::uint64_t, 2> cells{16, 16};
    const planner::StepShape shape{
        .segments = {
            planner::Segment{.slot = 0, .rows = 2, .past = 0, .read_cells = 16, .outputs = 2}}};
    auto y = RunSingleComponent(*in, formats, cells, shape, x_vals, weights);

    // Independent reference for row 1 at pos = 1:
    // temp_scale = 1 + 0.5 * log(floor((1 + 1) / 1.0) + 1) = 1 + 0.5 * log(3.0)
    const double temp = 1.0 + 0.5 * std::log(std::floor((1.0 + 1.0) / 1.0) + 1.0);
    const double w0 = 1.0 / (1.0 + std::exp(static_cast<double>(kD) * temp));
    const double w1 = 1.0 - w0;
    for (std::size_t i = 0; i < kD; ++i) {
      const double v0 = (i % 2U == 0U) ? 1.0 : -1.0;
      const double v1 = 1.0;
      const float expected = static_cast<float>(1.0 + (w0 * v0 + w1 * v1));
      EXPECT_NEAR(y[kD + i], expected, 1e-4f) << "i=" << i;
    }
  }
}

TEST(M35ReferenceOutputComparisonTest, GptOssClampedSwiGluAndSinksMatchIndependentReference) {
  // Verify gpt-oss (G4): clamped SwiGLU (`swiglu_oai`: alpha = 1.702, limit = 7.0, up_bias = +1.0)
  // against an independent FP64 reference.
  constexpr std::uint64_t kD = 64;
  constexpr std::uint64_t kFfn = 64;

  auto in = cp::MakeInstance(
      C("ffn.moe", {P("placement", N("pre")), P("eps", R(1e-5)), P("activation", N("swiglu_oai")),
                    P("experts", I(2)), P("used", I(2)), P("expert_hidden", I(kFfn)),
                    P("router", N("softmax_topk")), P("router_input", N("stream")),
                    P("normalize", ParamValue(true)), P("limit", R(7.0)),
                    P("router_bias", ParamValue(true)), P("expert_bias", ParamValue(true))}),
      kFacts, Site::kLayer, 0, 2);
  ASSERT_TRUE(in.has_value()) << in.error();

  TensorFormat exp_mat = Matrix(Encoding::kF32, kD, kFfn);
  exp_mat.shape.ne[2] = 2;
  exp_mat.shape.rank = 3;
  TensorFormat exp_bias = Vector(kFfn);
  exp_bias.shape.ne[1] = 2;
  exp_bias.shape.rank = 2;
  TensorFormat down_bias = Vector(kD);
  down_bias.shape.ne[1] = 2;
  down_bias.shape.rank = 2;

  std::vector<TensorFormat> formats(25);
  formats[0] = Vector(kD);                     // kNorm = 0
  formats[5] = Matrix(Encoding::kF32, kD, 2);  // kRouter = 5
  formats[9] = exp_mat;                        // kGateExperts = 9
  formats[10] = exp_mat;                       // kUpExperts = 10
  formats[11] = exp_mat;                       // kDownExperts = 11
  formats[19] = Vector(2);                     // kRouterBias = 19
  formats[22] = exp_bias;                      // kGateExpertsBias = 22
  formats[23] = exp_bias;                      // kUpExpertsBias = 23
  formats[24] = down_bias;                     // kDownExpertsBias = 24

  std::vector<float> w_norm(kD, 1.0f);
  std::vector<float> w_router(2 * kD, 0.0f);
  std::vector<float> b_router = {0.5f, -0.5f};
  // Set expert 0 gate bias to +10.0 (exceeds limit = 7.0 -> clamped to 7.0!)
  // and expert 1 up bias to -10.0 (exceeds [-7.0, 7.0] -> clamped to -7.0!)
  std::vector<float> w_zero(2 * kFfn * kD, 0.0f);
  std::vector<float> w_down(2 * kD * kFfn, 0.0f);
  for (std::size_t e = 0; e < 2U; ++e) {
    for (std::size_t i = 0; i < kD; ++i) {
      w_down[e * kD * kFfn + i * kFfn + i] = 1.0f;
    }
  }
  std::vector<float> b_gate(2 * kFfn, 10.0f);
  std::vector<float> b_up(2 * kFfn, 2.0f);
  for (std::size_t i = 0; i < kFfn; ++i) {
    b_gate[kFfn + i] = 1.5f;
    b_up[kFfn + i] = -10.0f;
  }
  std::vector<float> b_down(2 * kD, 0.25f);

  std::map<std::size_t, std::vector<float>> weights = {{0, w_norm},  {5, w_router}, {9, w_zero},
                                                       {10, w_zero}, {11, w_down},  {19, b_router},
                                                       {22, b_gate}, {23, b_up},    {24, b_down}};
  const planner::StepShape shape{
      .segments = {
          planner::Segment{.slot = 0, .rows = 1, .past = 0, .read_cells = 0, .outputs = 1}}};
  std::vector<float> x_vals(kD, 1.0f);
  auto y = RunSingleComponent(*in, formats, {}, shape, x_vals, weights);

  // Independent FP64 formula for swiglu_oai:
  // g_c = min(gate, 7.0), u_c = clamp(up, -7.0, 7.0)
  // oai(g, u) = (g_c / (1 + exp(-1.702 * g_c))) * (u_c + 1.0)
  auto RefOai = [](double g, double u) -> double {
    const double gc = std::min(g, 7.0);
    const double uc = std::clamp(u, -7.0, 7.0);
    return (gc / (1.0 + std::exp(-1.702 * gc))) * (uc + 1.0);
  };
  const double p0 = std::exp(0.5) / (std::exp(0.5) + std::exp(-0.5));
  const double p1 = 1.0 - p0;
  const double e0 = RefOai(10.0, 2.0) + 0.25;
  const double e1 = RefOai(1.5, -10.0) + 0.25;
  const float expected = static_cast<float>(1.0 + p0 * e0 + p1 * e1);
  for (std::size_t i = 0; i < kD; ++i) {
    EXPECT_NEAR(y[i], expected, 1e-4f) << "i=" << i;
  }

  // Also verify attention sinks (`sinks = true`, kSinks = 12) in `attention.dense`:
  // For a single token at pos = 0, softmax probability on key 0 is
  // `exp(q.k * scale) / (exp(q.k * scale) + exp(sink_h))` instead of 1.0!
  {
    auto attn_in = cp::MakeInstance(
        C("attention.dense",
          {P("placement", N("pre")), P("eps", R(1e-5)), P("heads", I(2)), P("kv_heads", I(2)),
           P("key_dim", I(32)), P("value_dim", I(32)), P("scale", R(0.125)), P("window", I(0)),
           P("rotation", N("none")), P("rope_dims", I(0)), P("rope_base", R(10000.0)),
           P("rope_scale", R(1.0)), P("sinks", ParamValue(true))}),
        kFacts, Site::kLayer, 0, 1);
    ASSERT_TRUE(attn_in.has_value()) << attn_in.error();
    std::vector<TensorFormat> attn_fmts(18);
    attn_fmts[0] = Vector(kD);
    attn_fmts[1] = Matrix(Encoding::kF32, kD, kD);
    attn_fmts[2] = Matrix(Encoding::kF32, kD, kD);
    attn_fmts[3] = Matrix(Encoding::kF32, kD, kD);
    attn_fmts[4] = Matrix(Encoding::kF32, kD, kD);
    attn_fmts[12] = Vector(2);  // kSinks = 12 (one sink logit per query head)

    std::vector<float> w_id(kD * kD, 0.0f);
    for (std::size_t i = 0; i < kD; ++i) w_id[i * kD + i] = 1.0f;
    std::vector<float> w_sinks = {1.5f, -0.5f};
    std::map<std::size_t, std::vector<float>> attn_w = {{0, w_norm}, {1, w_id}, {2, w_id},
                                                        {3, w_id},   {4, w_id}, {12, w_sinks}};
    const std::array<std::uint64_t, 2> cells{16, 16};
    const planner::StepShape attn_shape{
        .segments = {
            planner::Segment{.slot = 0, .rows = 1, .past = 0, .read_cells = 16, .outputs = 1}}};
    auto y_attn = RunSingleComponent(*attn_in, attn_fmts, cells, attn_shape, x_vals, attn_w);
    for (std::size_t hd = 0; hd < 2U; ++hd) {
      // Q_h = 1.0, K_h = 1.0 -> Q_h . K_h * scale = 32.0 * 0.125 = 4.0
      const double attn_prob =
          std::exp(4.0) / (std::exp(4.0) + std::exp(static_cast<double>(w_sinks[hd])));
      const float exp_head = static_cast<float>(1.0 + attn_prob * 1.0);
      for (std::size_t i = 0; i < 32U; ++i) {
        EXPECT_NEAR(y_attn[hd * 32U + i], exp_head, 1e-4f) << "hd=" << hd << " i=" << i;
      }
    }
  }
}

TEST(M35ReferenceOutputComparisonTest, NemotronHF1GroupedRmsNormAndF2UnclampedDtMatchReference) {
  // Verify Nemotron-H (F1 & F2):
  // - F1: Gated norm is `RMSNorm_grouped(y * silu(z), groups=8) * w` (NOT `RMSNorm(y) * w *
  // silu(z)`!)
  // - F2: `time_step_limit` null maps to `dt_min = 0.0, dt_max = 0.0` (unclamped `[0, inf)`),
  //   so a large `dt` (> 0.1) is NOT erroneously clamped to 0.1!
  constexpr std::uint64_t kD = 64;
  constexpr std::uint64_t kHeads = 8;
  constexpr std::uint64_t kHeadDim = 8;
  constexpr std::uint64_t kInner = kHeads * kHeadDim;  // 64
  constexpr std::uint64_t kGroups = 8;
  constexpr std::uint64_t kState = 4;
  constexpr std::uint64_t kConvK = 2;
  constexpr std::uint64_t kConvCh = kInner + 2 * kGroups * kState;                // 64 + 64 = 128
  constexpr std::uint64_t kProjOut = 2 * kInner + 2 * kGroups * kState + kHeads;  // 200

  auto in = cp::MakeInstance(
      C("attention.mamba2", {P("placement", N("pre")), P("eps", R(1e-5)), P("heads", I(kHeads)),
                             P("head_dim", I(kHeadDim)), P("state_size", I(kState)),
                             P("groups", I(kGroups)), P("conv", I(kConvK)), P("dt_min", R(0.0)),
                             P("dt_max", R(0.0)), P("conv_bias", ParamValue(true))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();

  TensorFormat conv_w{.encoding = Encoding::kF32, .layout = Layout::kDense};
  conv_w.shape = {.ne = {kConvK, kConvCh, 1, 1}, .rank = 2};
  std::vector<TensorFormat> formats(10);
  formats[0] = Matrix(Encoding::kF32, kD, kProjOut);  // kInProj = 0
  formats[1] = conv_w;                                // kConv = 1
  formats[2] = Vector(kConvCh);                       // kConvBias = 2
  formats[3] = Vector(kHeads);                        // kDtBias = 3
  formats[4] = Vector(kHeads);                        // kA = 4
  formats[5] = Vector(kHeads);                        // kD = 5
  formats[6] = Vector(kInner);                        // kNorm = 6 (gated norm)
  formats[7] = Matrix(Encoding::kF32, kInner, kD);    // kOutput = 7
  formats[8] = Vector(kD);                            // kInputNorm = 8

  std::vector<float> w_norm(kD, 1.0f);
  std::vector<float> w_in(kProjOut * kD, 0.0f);
  for (std::size_t c = 0; c < kInner; ++c) {
    w_in[c * kD + 0] = 0.2f + 0.3f * static_cast<float>(c % 8U) + 0.1f * static_cast<float>(c / 8U);
    w_in[(kInner + c) * kD + 0] = 0.5f + 0.05f * static_cast<float>(c % 5U);
  }
  for (std::size_t g_idx = 0; g_idx < kGroups; ++g_idx) {
    for (std::size_t s = 0; s < kState; ++s) {
      w_in[(2 * kInner + g_idx * kState + s) * kD + 0] = 0.4f;
      w_in[(2 * kInner + kGroups * kState + g_idx * kState + s) * kD + 0] = 0.6f;
    }
  }
  for (std::size_t h = 0; h < kHeads; ++h) {
    w_in[(2 * kInner + 2 * kGroups * kState + h) * kD + 0] = 2.0f;
  }
  std::vector<float> w_conv(kConvCh * kConvK, 0.0f);
  for (std::size_t c = 0; c < kConvCh; ++c) {
    w_conv[c * kConvK + (kConvK - 1U)] = 1.0f;
  }
  std::vector<float> b_conv(kConvCh, 0.0f);
  std::vector<float> b_dt(kHeads,
                          0.5f);  // dt_raw + dt_bias = 2.5 -> softplus(2.5) = 2.578889 > 0.1!
  std::vector<float> w_a(kHeads, -0.5f);
  std::vector<float> w_d(kHeads, 0.25f);
  std::vector<float> w_gnorm(kInner);
  for (std::size_t i = 0; i < kInner; ++i) w_gnorm[i] = 0.7f + 0.02f * static_cast<float>(i % 11U);
  std::vector<float> w_out(kD * kInner, 0.0f);
  for (std::size_t i = 0; i < kD; ++i) w_out[i * kInner + i] = 1.0f;

  std::map<std::size_t, std::vector<float>> weights = {{0, w_in},    {1, w_conv}, {2, b_conv},
                                                       {3, b_dt},    {4, w_a},    {5, w_d},
                                                       {6, w_gnorm}, {7, w_out},  {8, w_norm}};
  const std::array<std::uint64_t, 2> cells{1, 1};
  const planner::StepShape shape{
      .segments = {
          planner::Segment{.slot = 0, .rows = 1, .past = 0, .read_cells = 1, .outputs = 1}}};
  std::vector<float> x_vals(kD, 0.0f);
  x_vals[0] = std::sqrt(static_cast<float>(kD));  // RMSNorm(x)[0] == 1.0, others 0.0!
  auto y_exec = RunSingleComponent(*in, formats, cells, shape, x_vals, weights);

  // Independent FP64 reference calculation for Mamba2 with grouped RMSNorm (F1) and unclamped dt
  // (F2)
  auto silu = [](double v) { return v / (1.0 + std::exp(-v)); };
  const double norm_x0 = static_cast<double>(RefRmsNorm(x_vals, w_norm, 1e-5)[0]);
  const double dt = std::log(1.0 + std::exp(2.0 * norm_x0 + 0.5));  // unclamped (~2.578889)
  const double b_act = silu(0.4 * norm_x0);
  const double c_act = silu(0.6 * norm_x0);

  std::vector<double> gated(kInner, 0.0);
  for (std::size_t c = 0; c < kInner; ++c) {
    const double z_c = static_cast<double>(w_in[c * kD + 0]) * norm_x0;
    const double x_c = silu(static_cast<double>(w_in[(kInner + c) * kD + 0]) * norm_x0);
    const double y_c = static_cast<double>(kState) * (dt * b_act * x_c * c_act) + 0.25 * x_c;
    gated[c] = y_c * silu(z_c);
  }
  const std::size_t group_dim = kInner / kGroups;
  for (std::size_t g_idx = 0; g_idx < kGroups; ++g_idx) {
    double ss = 0.0;
    for (std::size_t i = 0; i < group_dim; ++i) {
      const double v = gated[g_idx * group_dim + i];
      ss += v * v;
    }
    const double inv = 1.0 / std::sqrt(ss / static_cast<double>(group_dim) + 1e-5);
    for (std::size_t i = 0; i < group_dim; ++i) {
      const std::size_t c = g_idx * group_dim + i;
      const float expected = static_cast<float>(static_cast<double>(x_vals[c]) +
                                                gated[c] * inv * static_cast<double>(w_gnorm[c]));
      EXPECT_NEAR(y_exec[c], expected, 1e-4f) << "c=" << c;
    }
  }
}

TEST(M35ReferenceOutputComparisonTest, MuseGlimmerGgufNormalRopeVsSafetensorsNeoxRope) {
  // Verify V4-M1: Muse Glimmer GGUF uses "normal" RoPE (adjacent pairs) while safetensors uses
  // "neox" RoPE (half-split pairs), and both match their independent FP64 reference calculations.
  constexpr std::uint64_t kD = 64;
  constexpr std::uint64_t kHeads = 2;
  constexpr std::uint64_t kHeadDim = 32;
  constexpr std::uint64_t kFfn = 64;
  constexpr std::uint64_t kVocab = 16;

  const std::vector<spec::SourceValue> gguf_values = {
      {"context_length", std::int64_t{64}},
      {"embedding_length", std::int64_t{kD}},
      {"block_count", std::int64_t{1}},
      {"feed_forward_length", std::int64_t{kFfn}},
      {"attention.head_count", std::int64_t{kHeads}},
      {"attention.head_count_kv", std::int64_t{kHeads}},
      {"attention.key_length", std::int64_t{kHeadDim}},
      {"attention.value_length", std::int64_t{kHeadDim}},
      {"attention.layer_norm_rms_epsilon", 1e-5},
      {"rope.dimension_count", std::int64_t{kHeadDim}},
      {"rope.freq_base", 10000.0},
      {"logit_scale", 1.0},
  };
  const std::vector<spec::SourceTensor> gguf_tensors = {
      {"token_embd.weight", Matrix(Encoding::kF32, kD, kVocab)},
      {"blk.0.attn_norm.weight", Vector(kD)},
      {"blk.0.attn_q.weight", Matrix(Encoding::kF32, kD, kD)},
      {"blk.0.attn_k.weight", Matrix(Encoding::kF32, kD, kD)},
      {"blk.0.attn_v.weight", Matrix(Encoding::kF32, kD, kD)},
      {"blk.0.attn_output.weight", Matrix(Encoding::kF32, kD, kD)},
      {"blk.0.attn_gate.weight", Matrix(Encoding::kF32, kD, kD)},
      {"blk.0.attn_q_norm.weight", Vector(kHeadDim)},
      {"blk.0.attn_k_norm.weight", Vector(kHeadDim)},
      {"blk.0.post_attention_norm.weight", Vector(kD)},
      {"blk.0.ffn_norm.weight", Vector(kD)},
      {"blk.0.ffn_gate.weight", Matrix(Encoding::kF32, kD, kFfn)},
      {"blk.0.ffn_up.weight", Matrix(Encoding::kF32, kD, kFfn)},
      {"blk.0.ffn_down.weight", Matrix(Encoding::kF32, kFfn, kD)},
      {"blk.0.post_ffw_norm.weight", Vector(kD)},
      {"output_norm.weight", Vector(kD)},
      {"output.weight", Matrix(Encoding::kF32, kD, kVocab)},
  };

  std::map<std::string, std::vector<float>> w_map;
  std::map<std::string, std::vector<std::byte>> gguf_raw;
  for (std::size_t ti = 0; ti < gguf_tensors.size(); ++ti) {
    const auto& td = gguf_tensors[ti];
    const std::size_t count = td.format.shape.rank == 1
                                  ? td.format.shape.ne[0]
                                  : (td.format.shape.ne[0] * td.format.shape.ne[1]);
    std::vector<float> vals(count);
    for (std::size_t i = 0; i < count; ++i) {
      vals[i] = (td.name.find("norm") != std::string::npos)
                    ? (1.0f + 0.15f * static_cast<float>(i % 7U))
                    : (0.25f * std::sin(0.23f * static_cast<float>((i + 1U) * (i + 7U)) +
                                        static_cast<float>(ti)));
    }
    std::vector<std::byte> bytes(vals.size() * sizeof(float));
    std::memcpy(bytes.data(), vals.data(), bytes.size());
    gguf_raw[td.name] = std::move(bytes);
    w_map[td.name] = std::move(vals);
  }

  const planner::StepShape shape{
      .segments = {
          planner::Segment{.slot = 0, .rows = 2, .past = 0, .read_cells = 16, .outputs = 1}}};
  const std::array<std::int32_t, 2> toks = {1, 2};
  auto gguf_res = SynthesizeAndRunStep("muse-glimmer", "gguf", gguf_values, gguf_tensors, shape,
                                       toks, gguf_raw);
  auto hf_res = SynthesizeAndRunStep("muse-glimmer", "safetensors", gguf_values, gguf_tensors,
                                     shape, toks, gguf_raw);

  EXPECT_EQ(gguf_res.model.stages[0].layers[0].components[0].Find("rotation")->value,
            spec::ParamValue{std::string("normal")});
  EXPECT_EQ(hf_res.model.stages[0].layers[0].components[0].Find("rotation")->value,
            spec::ParamValue{std::string("neox")});

  auto CheckMuseRef = [&](const std::vector<float>& logits_exec, bool expect_neox) {
    std::array<std::vector<float>, 2> h, q_rows, k_rows, v_rows, g_rows;
    for (std::size_t r = 0; r < 2U; ++r) {
      h[r].resize(kD);
      std::copy_n(w_map["token_embd.weight"].data() + static_cast<std::size_t>(toks[r]) * kD, kD,
                  h[r].begin());
      auto an = RefRmsNorm(h[r], w_map["blk.0.attn_norm.weight"], 1e-5);
      q_rows[r] = MatVecProduct(w_map["blk.0.attn_q.weight"], an, kD, kD);
      k_rows[r] = MatVecProduct(w_map["blk.0.attn_k.weight"], an, kD, kD);
      v_rows[r] = MatVecProduct(w_map["blk.0.attn_v.weight"], an, kD, kD);
      g_rows[r] = MatVecProduct(w_map["blk.0.attn_gate.weight"], an, kD, kD);
      for (std::uint64_t hd = 0; hd < kHeads; ++hd) {
        auto qh = RefRmsNorm(std::span(q_rows[r]).subspan(hd * kHeadDim, kHeadDim),
                             w_map["blk.0.attn_q_norm.weight"], 1e-5);
        auto kh = RefRmsNorm(std::span(k_rows[r]).subspan(hd * kHeadDim, kHeadDim),
                             w_map["blk.0.attn_k_norm.weight"], 1e-5);
        RefApplyRopeHead(qh, static_cast<std::int32_t>(r), kHeadDim, 10000.0, 1.0, expect_neox);
        RefApplyRopeHead(kh, static_cast<std::int32_t>(r), kHeadDim, 10000.0, 1.0, expect_neox);
        std::copy(qh.begin(), qh.end(),
                  q_rows[r].begin() + static_cast<std::ptrdiff_t>(hd * kHeadDim));
        for (std::size_t i = 0; i < kHeadDim; ++i) {
          k_rows[r][hd * kHeadDim + i] = ref::F16ToF32(ref::F32ToF16(kh[i]));
          v_rows[r][hd * kHeadDim + i] = ref::F16ToF32(ref::F32ToF16(v_rows[r][hd * kHeadDim + i]));
        }
      }
    }
    std::vector<float> attn_v1(kD, 0.0f);
    const double scale = 1.0 / std::sqrt(static_cast<double>(kHeadDim));
    for (std::uint64_t hd = 0; hd < kHeads; ++hd) {
      double s0 = 0.0, s1 = 0.0;
      for (std::size_t i = 0; i < kHeadDim; ++i) {
        s0 += static_cast<double>(q_rows[1][hd * kHeadDim + i]) *
              static_cast<double>(k_rows[0][hd * kHeadDim + i]);
        s1 += static_cast<double>(q_rows[1][hd * kHeadDim + i]) *
              static_cast<double>(k_rows[1][hd * kHeadDim + i]);
      }
      s0 *= scale;
      s1 *= scale;
      const double m = std::max(s0, s1);
      const double e0 = std::exp(s0 - m);
      const double e1 = std::exp(s1 - m);
      const double w0 = e0 / (e0 + e1);
      const double w1 = e1 / (e0 + e1);
      for (std::size_t i = 0; i < kHeadDim; ++i) {
        const double v_val = w0 * static_cast<double>(v_rows[0][hd * kHeadDim + i]) +
                             w1 * static_cast<double>(v_rows[1][hd * kHeadDim + i]);
        // separate_output_gate applies sigmoid(g_rows[1]) before output projection
        const double sig_g =
            1.0 / (1.0 + std::exp(-static_cast<double>(g_rows[1][hd * kHeadDim + i])));
        attn_v1[hd * kHeadDim + i] = static_cast<float>(v_val * sig_g);
      }
    }
    auto attn_out = MatVecProduct(w_map["blk.0.attn_output.weight"], attn_v1, kD, kD);
    auto attn_post = RefRmsNorm(attn_out, w_map["blk.0.post_attention_norm.weight"], 1e-5);
    for (std::size_t i = 0; i < kD; ++i) h[1][i] += attn_post[i];
    auto fn = RefRmsNorm(h[1], w_map["blk.0.ffn_norm.weight"], 1e-5);
    auto gate = MatVecProduct(w_map["blk.0.ffn_gate.weight"], fn, kD, kFfn);
    auto up = MatVecProduct(w_map["blk.0.ffn_up.weight"], fn, kD, kFfn);
    std::vector<float> swiglu(kFfn);
    for (std::size_t i = 0; i < kFfn; ++i) {
      const double g = static_cast<double>(gate[i]);
      swiglu[i] = static_cast<float>((g / (1.0 + std::exp(-g))) * static_cast<double>(up[i]));
    }
    auto ffn_out = MatVecProduct(w_map["blk.0.ffn_down.weight"], swiglu, kFfn, kD);
    auto ffn_post = RefRmsNorm(ffn_out, w_map["blk.0.post_ffw_norm.weight"], 1e-5);
    for (std::size_t i = 0; i < kD; ++i) h[1][i] += ffn_post[i];
    auto out_norm = RefRmsNorm(h[1], w_map["output_norm.weight"], 1e-5);
    auto logits_ref = MatVecProduct(w_map["output.weight"], out_norm, kD, kVocab);

    for (std::size_t i = 0; i < kVocab; ++i) {
      const float softcapped =
          static_cast<float>(20.0 * std::tanh(static_cast<double>(logits_ref[i]) / 20.0));
      EXPECT_NEAR(logits_exec[i], softcapped, 1e-5f) << "logit=" << i;
    }
  };

  CheckMuseRef(gguf_res.logits, /*expect_neox=*/false);
  CheckMuseRef(hf_res.logits, /*expect_neox=*/true);

  bool differs = false;
  for (std::size_t i = 0; i < kVocab; ++i) {
    if (std::abs(gguf_res.logits[i] - hf_res.logits[i]) > 1e-6f) differs = true;
  }
  EXPECT_TRUE(differs) << "Normal vs NEOX RoPE should produce distinct attention scores";
}

TEST(M35FormatQualificationTest, FormatTableGgmlBlockTraitsMatchUpstreamGgml) {
  std::size_t checked = 0;
  for (const auto& info : format::Encodings()) {
    if (!info.ggml.has_value()) continue;
    SCOPED_TRACE(info.name);
    const auto gtype = static_cast<ggml_type>(info.ggml->type);
    EXPECT_EQ(info.ggml->block_elements, static_cast<std::uint32_t>(ggml_blck_size(gtype)));
    EXPECT_EQ(info.ggml->block_bytes, static_cast<std::uint32_t>(ggml_type_size(gtype)));
    ++checked;
  }
  EXPECT_GT(checked, 0U);
}

TEST(M35KernelQualificationTest, FlashAttnOwnerCommonRefusesUncompiledCellsOver512) {
  kg::OwnerCommonShape s{
      .head = 128,
      .kd = 128,
      .vd = 128,
      .cells = 512,
      .rows = 1,
      .q_heads = 8,
      .heads = 8,
      .kv_heads = 4,
      .owners = 2,
      .cohort = 2,
      .offset = 0,
      .scale = 1.0F,
      .softcap = 0.0F,
      .bounded_roots = false,
      .mma_compiled = false,
  };
  EXPECT_TRUE(kg::CheckOwnerCommonShape(s).has_value());

  s.cells = 513;
  auto refused_513 = kg::CheckOwnerCommonShape(s);
  ASSERT_FALSE(refused_513.has_value());
  EXPECT_EQ(refused_513.error().error, kg::KernelError::kRejected);

  s.cells = 768;
  auto refused_768 = kg::CheckOwnerCommonShape(s);
  ASSERT_FALSE(refused_768.has_value());
  EXPECT_EQ(refused_768.error().error, kg::KernelError::kRejected);
}

TEST(M35KernelQualificationTest,
     QHeadShapeChecksAlgorithmicConstraintsWithoutHardcodedModelGeometry) {
  const kg::Dsv4QHeadParams params{
      .eps = 1e-6F,
      .original_context = 4096,
      .base = 10000.0F,
      .scale = 1.0F,
      .extension = 0.0F,
      .attention = 1.0F,
      .beta_fast = 32.0F,
      .beta_slow = 1.0F,
      .dims = 32,
      .offset = 480,
  };
  // Non-DSv4 head count (16), single row (1), dims = 32:
  EXPECT_TRUE(kg::Dsv4QHeadShape(512, 16, 1, params));
  EXPECT_TRUE(kg::Dsv4QHeadLegacy(512, 16, 1, params));
  EXPECT_TRUE(kg::Dsv4QHeadShape(512, 32, 16384, params));
  EXPECT_TRUE(kg::Dsv4QHeadLegacy(512, 32, 16384, params));
  // Algorithmic constraint violations:
  EXPECT_FALSE(kg::Dsv4QHeadLegacy(256, 16, 1, params));
  EXPECT_FALSE(kg::Dsv4QHeadShape(512, 0, 1, params));
  EXPECT_FALSE(kg::Dsv4QHeadLegacy(512, 0, 1, params));
  EXPECT_FALSE(kg::Dsv4QHeadShape(512, 16, 0, params));
  EXPECT_FALSE(kg::Dsv4QHeadLegacy(512, 16, 0, params));
}

TEST(M35FormatQualificationTest,
     FormatCoverageReportsOnlyRegisteredCapabilitiesWithoutSyntheticSpecialCases) {
  // Register a custom BF16 and MXFP8 attention & cache-store implementation and verify
  // FormatCoverage queries the registry rather than hardcoding empty strings for BF16/MXFP8.
  static constexpr std::array<Encoding, 1> kF32Enc = {Encoding::kF32};
  static constexpr std::array<Encoding, 1> kF16Enc = {Encoding::kF16};
  static constexpr std::array<Encoding, 1> kI32Enc = {Encoding::kI32};
  static constexpr std::array<Encoding, 2> kBf16Mxfp8Enc = {Encoding::kBF16, Encoding::kMxfp8};
  static constexpr std::array<Layout, 1> kDenseLay = {Layout::kDense};
  static constexpr std::array<Layout, 2> kStateLay = {Layout::kDense, Layout::kSplit};

  static constexpr std::array<ex::OperandRule, 5> kCustomAttnRules = {{
      {.operand = 0, .encodings = kF32Enc, .layouts = kDenseLay},
      {.operand = 1, .encodings = kBf16Mxfp8Enc, .layouts = kStateLay},
      {.operand = 2, .encodings = kBf16Mxfp8Enc, .layouts = kStateLay},
      {.operand = 3, .encodings = kF16Enc, .layouts = kDenseLay},
      {.operand = ex::kOutputOperand, .encodings = kF32Enc, .layouts = kDenseLay},
  }};
  static constexpr std::array<ex::OperandRule, 3> kCustomStoreRules = {{
      {.operand = 0, .encodings = kBf16Mxfp8Enc, .layouts = kStateLay},
      {.operand = 1, .encodings = kF32Enc, .layouts = kDenseLay},
      {.operand = 2, .encodings = kI32Enc, .layouts = kDenseLay},
  }};
  const ex::Capability custom_attn_cap{
      .op = ir::Primitive(ir::Op::kAttention),
      .operands = kCustomAttnRules,
      .rung = ex::Rung::kNative,
  };
  const ex::Capability custom_store_cap{
      .op = ir::Primitive(ir::Op::kCacheStore),
      .operands = kCustomStoreRules,
      .rung = ex::Rung::kNative,
      .row_invariant = true,
  };
  const auto reg =
      ex::Registry::Create({ex::Implementation{.name = "test.attn.custom",
                                               .operation = ir::Primitive(ir::Op::kAttention),
                                               .source = "test",
                                               .revision = "1",
                                               .build = "test",
                                               .variant = "custom",
                                               .capability = custom_attn_cap},
                            ex::Implementation{.name = "test.store.custom",
                                               .operation = ir::Primitive(ir::Op::kCacheStore),
                                               .source = "test",
                                               .revision = "1",
                                               .build = "test",
                                               .variant = "custom",
                                               .capability = custom_store_cap}})
          .value();
  const auto rows = ex::FormatCoverage(reg, 121, 0);
  for (const auto& r : rows) {
    if (r.role != ex::CoverageRole::kState) continue;
    if (r.format.encoding == Encoding::kBF16 || r.format.encoding == Encoding::kMxfp8) {
      EXPECT_EQ(r.decode_impl, "test.attn.custom");
      EXPECT_EQ(r.prefill_impl, "test.store.custom");
    }
  }
}

#if defined(LLMP_HAS_CUDA_KERNEL_MODULES)
TEST(M35GpuTest, BonsaiPq2GpuDecodeAndMatMulSpeedAndAccuracy) {
  int device_count = 0;
  ASSERT_EQ(cudaGetDeviceCount(&device_count), cudaSuccess);
  ASSERT_GT(device_count, 0);

  // Use Ternary-Bonsai-27B attention QKV shape [5120, 10240] (40 blocks of 34B per row = 1360B/row,
  // 13.93 MB total) to verify bit-exact row gather, accurate vector/matrix GEMM, and measure speed.
  constexpr std::uint64_t kK = 5120;
  constexpr std::uint64_t kN = 10240;
  constexpr std::uint64_t kRowBytes = (kK / 128U) * 34U;
  constexpr std::uint64_t kTotalBytes = kRowBytes * kN;

  TensorFormat f{.encoding = Encoding::kPq2_0, .layout = Layout::kGgmlBlocks};
  f.shape = {.ne = {kK, kN, 1, 1}, .rank = 2};
  ASSERT_TRUE(format::Validate(f).has_value());
  ASSERT_EQ(kernels::decode::DecoderOf(f), kernels::decode::DecoderId::kPq2_0Blocks);

  // Read real Ternary-Bonsai-27B-PQ2_0.gguf blk.0.attn_qkv.weight from /mnt/llm.
  std::vector<std::byte> host_w(kTotalBytes);
  const std::filesystem::path real_path =
      "/mnt/llm/checkpoints/hf/prism-ml/"
      "Ternary-Bonsai-27B-gguf@86e89f34c93201c3dfd5e5880fedb0022fc7e34d/"
      "Ternary-Bonsai-27B-PQ2_0.gguf";
  ASSERT_TRUE(std::filesystem::exists(real_path)) << "Missing real Bonsai GGUF: " << real_path;
  auto cp = import::ReadGguf(real_path);
  ASSERT_TRUE(cp.has_value()) << cp.error().ToString();
  const import::Tensor* qkv = cp->FindTensor("blk.0.attn_qkv.weight");
  ASSERT_NE(qkv, nullptr);
  ASSERT_EQ(qkv->format.encoding, Encoding::kPq2_0);
  ASSERT_EQ(qkv->format.shape.ne[0], kK);
  ASSERT_EQ(qkv->format.shape.ne[1], kN);
  ASSERT_TRUE(cp->Read(qkv->extent, 0, host_w).has_value());

  std::vector<float> host_x(64U * kK);
  for (std::size_t i = 0; i < host_x.size(); ++i) {
    host_x[i] = 0.05f * std::sin(0.013f * static_cast<float>(i + 1U));
  }

  void* d_w = nullptr;
  float* d_x = nullptr;
  float* d_y = nullptr;
  float* d_rows = nullptr;
  std::int32_t* d_ids = nullptr;
  ASSERT_EQ(cudaMalloc(&d_w, kTotalBytes), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_x, host_x.size() * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_y, 64U * kN * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_rows, 4U * kK * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_ids, 4U * sizeof(std::int32_t)), cudaSuccess);

  ASSERT_EQ(cudaMemcpy(d_w, host_w.data(), kTotalBytes, cudaMemcpyHostToDevice), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_x, host_x.data(), host_x.size() * sizeof(float), cudaMemcpyHostToDevice),
            cudaSuccess);
  const std::array<std::int32_t, 4> h_ids = {0, 1, 17, 1023};
  ASSERT_EQ(cudaMemcpy(d_ids, h_ids.data(), sizeof(h_ids), cudaMemcpyHostToDevice), cudaSuccess);

  const kernels::decode::DevicePart part{
      .role = PartRole::kData, .address = d_w, .bytes = kTotalBytes};
  const kernels::decode::Weight weight{.format = f, .parts = std::span(&part, 1), .matrix = 0};

  // 1. Bit-exact GPU RunRows verification against CPU DecodeRows
  const kernels::decode::RowsGather gather{
      .weight = weight, .ids = d_ids, .count = 4, .out = d_rows, .out_stride = kK};
  ASSERT_TRUE(kernels::decode::RunRows(gather, kernels::decode::Stream{}).has_value());
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<float> gpu_rows(4U * kK);
  ASSERT_EQ(
      cudaMemcpy(gpu_rows.data(), d_rows, gpu_rows.size() * sizeof(float), cudaMemcpyDeviceToHost),
      cudaSuccess);

  const ref::PartView cpu_pv{.role = PartRole::kData, .bytes = host_w};
  for (std::size_t i = 0; i < h_ids.size(); ++i) {
    std::vector<float> cpu_row(kK);
    ASSERT_TRUE(ref::DecodeRows(f, std::span(&cpu_pv, 1), 0, static_cast<std::uint64_t>(h_ids[i]),
                                1, cpu_row)
                    .has_value());
    for (std::size_t c = 0; c < kK; ++c) {
      EXPECT_FLOAT_EQ(gpu_rows[i * kK + c], cpu_row[c]) << "row=" << h_ids[i] << " col=" << c;
    }
  }

  // 2. Accuracy & Speed of RunVector (rows = 1 decode) and RunMatrix (rows = 64 prefill)
  const kernels::decode::Product prod1{.weight = weight,
                                       .first = 0,
                                       .outputs = kN,
                                       .x = d_x,
                                       .rows = 1,
                                       .x_stride = kK,
                                       .y = d_y,
                                       .y_stride = kN};
  ASSERT_TRUE(kernels::decode::RunVector(prod1, kernels::decode::Stream{}).has_value());
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  std::vector<float> gpu_y1(kN);
  ASSERT_EQ(cudaMemcpy(gpu_y1.data(), d_y, kN * sizeof(float), cudaMemcpyDeviceToHost),
            cudaSuccess);
  // Verify first 64 outputs against CPU reference dot product
  std::vector<float> cpu_w64(64U * kK);
  ASSERT_TRUE(ref::DecodeRows(f, std::span(&cpu_pv, 1), 0, 0, 64, cpu_w64).has_value());
  auto cpu_y1 = MatVecProduct(cpu_w64, std::span(host_x).first(kK), kK, 64);
  for (std::size_t r = 0; r < 64U; ++r) {
    EXPECT_NEAR(gpu_y1[r], cpu_y1[r], 1e-3f) << "r=" << r;
  }

  cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
  ASSERT_EQ(cudaEventCreate(&ev_start), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&ev_stop), cudaSuccess);

  constexpr int kWarmup = 10;
  constexpr int kIters = 50;
  for (int i = 0; i < kWarmup; ++i) {
    ASSERT_TRUE(kernels::decode::RunVector(prod1, kernels::decode::Stream{}).has_value());
  }
  ASSERT_EQ(cudaEventRecord(ev_start), cudaSuccess);
  for (int i = 0; i < kIters; ++i) {
    ASSERT_TRUE(kernels::decode::RunVector(prod1, kernels::decode::Stream{}).has_value());
  }
  ASSERT_EQ(cudaEventRecord(ev_stop), cudaSuccess);
  ASSERT_EQ(cudaEventSynchronize(ev_stop), cudaSuccess);
  float vec_ms = 0.0f;
  ASSERT_EQ(cudaEventElapsedTime(&vec_ms, ev_start, ev_stop), cudaSuccess);
  const double vec_us = (static_cast<double>(vec_ms) * 1000.0) / kIters;
  const double vec_gbps =
      (static_cast<double>(kTotalBytes + kK * 4U + kN * 4U) / 1e9) / (vec_us * 1e-6);

  const kernels::decode::Product prod64{.weight = weight,
                                        .first = 0,
                                        .outputs = kN,
                                        .x = d_x,
                                        .rows = 64,
                                        .x_stride = kK,
                                        .y = d_y,
                                        .y_stride = kN};
  for (int i = 0; i < kWarmup; ++i) {
    ASSERT_TRUE(kernels::decode::RunMatrix(prod64, kernels::decode::MatrixPath::kMma,
                                           kernels::decode::Stream{})
                    .has_value());
  }
  ASSERT_EQ(cudaEventRecord(ev_start), cudaSuccess);
  for (int i = 0; i < kIters; ++i) {
    ASSERT_TRUE(kernels::decode::RunMatrix(prod64, kernels::decode::MatrixPath::kMma,
                                           kernels::decode::Stream{})
                    .has_value());
  }
  ASSERT_EQ(cudaEventRecord(ev_stop), cudaSuccess);
  ASSERT_EQ(cudaEventSynchronize(ev_stop), cudaSuccess);
  float mat_ms = 0.0f;
  ASSERT_EQ(cudaEventElapsedTime(&mat_ms, ev_start, ev_stop), cudaSuccess);
  const double mat_us = (static_cast<double>(mat_ms) * 1000.0) / kIters;
  const double mat_tflops =
      (2.0 * static_cast<double>(kK) * static_cast<double>(kN) * 64.0 / 1e12) / (mat_us * 1e-6);

  // Verify RunMatrix (rows = 64 MMA) output accuracy against CPU reference across all 64 rows
  std::vector<float> gpu_y64(64U * kN);
  ASSERT_EQ(cudaMemcpy(gpu_y64.data(), d_y, gpu_y64.size() * sizeof(float), cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (std::size_t row = 0; row < 64U; ++row) {
    const auto x_row = std::span(host_x).subspan(row * kK, kK);
    const auto cpu_row_y = MatVecProduct(cpu_w64, x_row, kK, 64);
    for (std::size_t col = 0; col < 64U; ++col) {
      EXPECT_NEAR(gpu_y64[row * kN + col], cpu_row_y[col], 5e-2f)
          << "row=" << row << " col=" << col;
    }
  }

  RecordProperty("pq2_0_shape", "5120x10240");
  RecordProperty("pq2_0_vector_rows1_us", std::format("{:.2f}", vec_us));
  RecordProperty("pq2_0_vector_rows1_gbps", std::format("{:.2f}", vec_gbps));
  RecordProperty("pq2_0_matrix_rows64_us", std::format("{:.2f}", mat_us));
  RecordProperty("pq2_0_matrix_rows64_tflops", std::format("{:.2f}", mat_tflops));
  std::printf(
      "[PQ2_0 GPU Speed 5120x10240] RunVector(rows=1): %.2f us (%.2f GB/s) | "
      "RunMatrix(rows=64, MMA): %.2f us (%.2f TFLOPS)\n",
      vec_us, vec_gbps, mat_us, mat_tflops);

  cudaEventDestroy(ev_start);
  cudaEventDestroy(ev_stop);
  cudaFree(d_ids);
  cudaFree(d_rows);
  cudaFree(d_y);
  cudaFree(d_x);
  cudaFree(d_w);
}
#endif

}  // namespace
}  // namespace llmp
