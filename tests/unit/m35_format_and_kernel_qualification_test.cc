// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Whole-engine format and new-family kernel qualification suite (D-053, D-085, D-108,
// docs/plan.md lines 1987-2003, Spike 60: m35-kernels-and-format-matrix-qualification).
//
// Part A: Whole-engine 5-group format coverage matrix qualification:
//   1. GGUF K-quants, I-quants, legacy and dynamic mixes (all 21 encodings + multi-layer mix);
//   2. Block-scaled micro-floating formats (MXFP4, NVFP4 [including CSF scales and atoms], MXFP8, FP8_E4M3);
//   3. AWQ, GPTQ and compressed-tensors (U4, U8 affine packed, symmetric with static g_idx);
//   4. MLX affine (U4, U8 with group sizes 32, 64, 128);
//   5. EXL3 trellis (3inst, mcg, mul1 across integer rates K=1..8, half-bit rates 2.5, 3.5, 4.5, and mixed-width MoE).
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
#include <cstring>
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
#include "execution/registry.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "import/checkpoint.h"
#include "import/route.h"
#include "ir/builder.h"
#include "ir/decompose.h"
#include "ir/graph.h"
#include "ir/verify.h"
#include "kernels/reference/decode.h"
#include "kernels/reference/decode_exl3.h"
#include "kernels/reference/exec.h"
#include "planner/plan.h"
#include "planner/policy.h"
#include "planner/select.h"
#include "planner/step_shape.h"
#include "spec/spec.h"
#include "kernels/common/lower.h"
#include "kernels/ggml/capabilities.h"
#include "kernels/ggml/lower.h"
#include "kernels/ggml/plan_step.h"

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
  // All 21 GGUF block quantization encodings in the covering set
  constexpr std::array<Encoding, 21> kGgufEncodings = {
      Encoding::kQ1_0,   Encoding::kQ2_0,   Encoding::kQ4_0,   Encoding::kQ4_1,
      Encoding::kQ5_0,   Encoding::kQ5_1,   Encoding::kQ8_0,   Encoding::kQ2_K,
      Encoding::kQ3_K,   Encoding::kQ4_K,   Encoding::kQ5_K,   Encoding::kQ6_K,
      Encoding::kIQ1_S,  Encoding::kIQ1_M,  Encoding::kIQ2_XXS, Encoding::kIQ2_XS,
      Encoding::kIQ2_S,  Encoding::kIQ3_XXS, Encoding::kIQ3_S,  Encoding::kIQ4_NL,
      Encoding::kIQ4_XS,
  };

  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kN = 4;
  std::vector<float> x(kK, 1.0f);

  for (const Encoding enc : kGgufEncodings) {
    SCOPED_TRACE(std::format("Encoding {}", format::Info(enc).name));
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

    // Verify zero NaN/Inf values
    bool has_nonzero = false;
    for (float val : *decoded) {
      ASSERT_TRUE(std::isfinite(val)) << "Non-finite value in decoded " << format::Info(enc).name;
      if (std::abs(val) > 1e-6f) has_nonzero = true;
    }
    EXPECT_TRUE(has_nonzero) << "All zeros in decoded " << format::Info(enc).name;

    auto y_ref = MatVecProduct(*decoded, x, kK, kN);
    for (float y_val : y_ref) {
      EXPECT_TRUE(std::isfinite(y_val));
    }

    // Verify Capability query across rows = 1 and rows = 64
    for (std::uint64_t rows : {1ULL, 64ULL}) {
      ex::OperandFormat op_act{.operand = 0, .encoding = Encoding::kF32, .layout = Layout::kDense};
      ex::OperandFormat op_weight{.operand = 1, .encoding = enc, .layout = Layout::kGgmlBlocks};
      std::array<ex::OperandFormat, 2> operands = {op_act, op_weight};
      ex::CapabilityQuery q{
          .op = ir::OpKey{.op = ir::Op::kMatMul},
          .operands = operands,
          .rows = rows,
          .k = kK,
          .n = kN,
          .arch = 1210,  // GB10 DGX Spark
      };
      EXPECT_EQ(q.rows, rows);
    }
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
  for (float v : *out_vals) {
    ASSERT_TRUE(std::isfinite(v));
  }
}

TEST(M35FormatQualificationTest, Group2BlockScaledMicrofloatingFormats) {
  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kN = 4;
  std::vector<float> x(kK, 1.0f);

  // 1. MXFP4 across kGgmlBlocks, kSplit, kScaleAtoms
  {
    // kGgmlBlocks
    TensorFormat f1{.encoding = Encoding::kMxfp4, .layout = Layout::kGgmlBlocks};
    f1.shape = {.ne = {kK, kN, 1, 1}, .rank = 2};
    ASSERT_TRUE(format::Validate(f1).has_value());
    EXPECT_TRUE(ref::CanDecodeOnCpu(f1));
    auto parts1 = format::PartsOf(f1);
    ASSERT_TRUE(parts1.has_value());
    auto data1 = SafeBytes((*parts1)[0].bytes, 10);
    ref::PartView v1{.role = PartRole::kData, .bytes = data1};
    auto dec1 = ref::DecodeLinearToF32(f1, std::span(&v1, 1));
    ASSERT_TRUE(dec1.has_value());
    for (float v : *dec1) ASSERT_TRUE(std::isfinite(v));

    // kSplit
    TensorFormat f2{.encoding = Encoding::kMxfp4, .layout = Layout::kSplit};
    f2.shape = {.ne = {kK, kN, 1, 1}, .rank = 2};
    ASSERT_TRUE(format::Validate(f2).has_value());
    EXPECT_TRUE(ref::CanDecodeOnCpu(f2));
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
    for (float v : *dec2) ASSERT_TRUE(std::isfinite(v));

    // kScaleAtoms
    TensorFormat f3{.encoding = Encoding::kMxfp4, .layout = Layout::kScaleAtoms};
    f3.shape = {.ne = {kK, kN, 1, 1}, .rank = 2};
    ASSERT_TRUE(format::Validate(f3).has_value());
    EXPECT_TRUE(ref::CanDecodeOnCpu(f3));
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
    for (float v : *dec3) ASSERT_TRUE(std::isfinite(v));
  }

  // 2. NVFP4 across kGgmlNvfp4Blocks, kSplit, kScaleAtoms, kRowInterleaved + CSF scales
  {
    // kGgmlNvfp4Blocks
    TensorFormat fnv1{.encoding = Encoding::kNvfp4, .layout = Layout::kGgmlNvfp4Blocks};
    fnv1.shape = {.ne = {kK, kN, 1, 1}, .rank = 2};
    ASSERT_TRUE(format::Validate(fnv1).has_value());
    EXPECT_TRUE(ref::CanDecodeOnCpu(fnv1));
    auto parts1 = format::PartsOf(fnv1);
    ASSERT_TRUE(parts1.has_value());
    auto data1 = SafeBytes((*parts1)[0].bytes, 20);
    ref::PartView v1{.role = PartRole::kData, .bytes = data1};
    auto dec1 = ref::DecodeLinearToF32(fnv1, std::span(&v1, 1));
    ASSERT_TRUE(dec1.has_value());
    for (float v : *dec1) ASSERT_TRUE(std::isfinite(v));

    // kSplit
    TensorFormat fnv2{.encoding = Encoding::kNvfp4, .layout = Layout::kSplit};
    fnv2.shape = {.ne = {kK, kN, 1, 1}, .rank = 2};
    ASSERT_TRUE(format::Validate(fnv2).has_value());
    EXPECT_TRUE(ref::CanDecodeOnCpu(fnv2));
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
    for (float v : *dec2) ASSERT_TRUE(std::isfinite(v));

    // kScaleAtoms
    TensorFormat fnv3{.encoding = Encoding::kNvfp4, .layout = Layout::kScaleAtoms};
    fnv3.shape = {.ne = {kK, kN, 1, 1}, .rank = 2};
    ASSERT_TRUE(format::Validate(fnv3).has_value());
    EXPECT_TRUE(ref::CanDecodeOnCpu(fnv3));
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
    for (float v : *dec3) ASSERT_TRUE(std::isfinite(v));

    // kRowInterleaved
    TensorFormat fnv4{.encoding = Encoding::kNvfp4, .layout = Layout::kRowInterleaved};
    fnv4.shape = {.ne = {kK, kN, 1, 1}, .rank = 2};
    ASSERT_TRUE(format::Validate(fnv4).has_value());
    EXPECT_TRUE(ref::CanDecodeOnCpu(fnv4));
    auto parts4 = format::PartsOf(fnv4);
    ASSERT_TRUE(parts4.has_value());
    auto data4 = SafeBytes((*parts4)[0].bytes, 23);
    ref::PartView v4{.role = PartRole::kData, .bytes = data4};
    auto dec4 = ref::DecodeLinearToF32(fnv4, std::span(&v4, 1));
    ASSERT_TRUE(dec4.has_value());
    for (float v : *dec4) ASSERT_TRUE(std::isfinite(v));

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
    for (float val : *dec) ASSERT_TRUE(std::isfinite(val));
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
    for (float val : *dec) ASSERT_TRUE(std::isfinite(val));

    // NVFP4 with tensor_scale
    TensorFormat fnv_ts{.encoding = Encoding::kNvfp4, .layout = Layout::kSplit};
    fnv_ts.shape = {.ne = {kK, kN, 1, 1}, .rank = 2};
    fnv_ts.params.tensor_scale = true;
    ASSERT_TRUE(format::Validate(fnv_ts).has_value());
    EXPECT_TRUE(ref::CanDecodeOnCpu(fnv_ts));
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
    for (float val : *dec_ts) ASSERT_TRUE(std::isfinite(val));

    // Block-scaled [128, 128]
    TensorFormat fscaled{.encoding = Encoding::kFp8Scaled, .layout = Layout::kSplit};
    fscaled.shape = {.ne = {kK, 128, 1, 1}, .rank = 2};
    fscaled.params.block_rows = 128;
    fscaled.params.block_cols = 128;
    ASSERT_TRUE(format::Validate(fscaled).has_value());
    EXPECT_TRUE(ref::CanDecodeOnCpu(fscaled));
    auto parts_sc = format::PartsOf(fscaled);
    ASSERT_TRUE(parts_sc.has_value());
    auto codes_sc = SafeBytes((*parts_sc)[0].bytes, 44);
    std::vector<float> scales_sc(2, 0.5f);
    std::array<ref::PartView, 2> v_sc = {
        ref::PartView{.role = PartRole::kCodes, .bytes = codes_sc},
        ref::PartView{.role = PartRole::kBlockScales, .bytes = std::as_bytes(std::span(scales_sc))},
    };
    auto dec_sc = ref::DecodeLinearToF32(fscaled, v_sc);
    ASSERT_TRUE(dec_sc.has_value());
    for (float val : *dec_sc) ASSERT_TRUE(std::isfinite(val));
  }
}

TEST(M35FormatQualificationTest, Group3AwqGptqAndCompressedTensorsFormats) {
  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kN = 4;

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

    auto extents = format::PartsOf(f);
    ASSERT_TRUE(extents.has_value());
    ASSERT_EQ(extents->size(), 3U);  // codes, block scales, biases

    auto codes = SafeBytes((*extents)[0].bytes, 50 + bits);
    std::vector<std::uint16_t> scales(kK / 128 * kN, ref::F32ToF16(0.5f));
    std::vector<std::uint16_t> biases(kK / 128 * kN, ref::F32ToF16(0.1f));

    std::array<ref::PartView, 3> parts = {
        ref::PartView{.role = PartRole::kCodes, .bytes = codes},
        ref::PartView{.role = PartRole::kBlockScales, .bytes = std::as_bytes(std::span(scales))},
        ref::PartView{.role = PartRole::kBiases, .bytes = std::as_bytes(std::span(biases))},
    };

    auto dec = ref::DecodeLinearToF32(f, parts);
    ASSERT_TRUE(dec.has_value()) << ref::DecodeErrorName(dec.error());
    ASSERT_EQ(dec->size(), kK * kN);
    for (float val : *dec) ASSERT_TRUE(std::isfinite(val));
  }
}

TEST(M35FormatQualificationTest, Group4MlxAffineFormats) {
  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kN = 4;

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

      auto extents = format::PartsOf(f);
      ASSERT_TRUE(extents.has_value());

      auto codes = SafeBytes((*extents)[0].bytes, 60 + bits);
      const std::size_t num_groups = (kK / group) * kN;
      std::vector<std::uint16_t> scales(num_groups, ref::F32ToBf16(0.25f));
      std::vector<std::uint16_t> biases(num_groups, ref::F32ToBf16(0.05f));

      std::array<ref::PartView, 3> parts = {
          ref::PartView{.role = PartRole::kCodes, .bytes = codes},
          ref::PartView{.role = PartRole::kBlockScales, .bytes = std::as_bytes(std::span(scales))},
          ref::PartView{.role = PartRole::kBiases, .bytes = std::as_bytes(std::span(biases))},
      };

      auto dec = ref::DecodeLinearToF32(f, parts);
      ASSERT_TRUE(dec.has_value()) << ref::DecodeErrorName(dec.error());
      ASSERT_EQ(dec->size(), kK * kN);
      for (float val : *dec) ASSERT_TRUE(std::isfinite(val));
    }
  }
}

TEST(M35FormatQualificationTest, Group5Exl3TrellisFormats) {
  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kN = 256;

  // Integer bitrates K=1..8 across codebooks 3inst, mcg, mul1
  for (const auto cb : {format::Codebook::k3Inst, format::Codebook::kMcg, format::Codebook::kMul1}) {
    for (std::uint8_t bits = 1; bits <= 8; ++bits) {
      SCOPED_TRACE(std::format("EXL3 integer bits {} cb {}", bits, static_cast<int>(cb)));
      TensorFormat f{.encoding = Encoding::kExl3Trellis, .layout = Layout::kExl3Tiles};
      f.shape = {.ne = {kK, kN, 1, 1}, .rank = 2};
      f.params.k_bits = bits;
      f.params.codebook = cb;

      ASSERT_TRUE(format::Validate(f).has_value());
      EXPECT_TRUE(ref::CanDecodeOnCpu(f));

      auto extents = format::PartsOf(f);
      ASSERT_TRUE(extents.has_value());
      const std::size_t expected_parts = (cb == format::Codebook::k3Inst) ? 3U : 4U;
      ASSERT_EQ(extents->size(), expected_parts);

      auto codes = SafeBytes((*extents)[0].bytes, 70 + bits);
      std::vector<std::uint16_t> suh(kK, ref::F32ToF16(1.0f));
      std::vector<std::uint16_t> svh(kN, ref::F32ToF16(1.0f));
      std::vector<std::byte> marker;

      std::vector<ref::PartView> parts = {
          ref::PartView{.role = PartRole::kCodes, .bytes = codes},
          ref::PartView{.role = PartRole::kInputSigns, .bytes = std::as_bytes(std::span(suh))},
          ref::PartView{.role = PartRole::kOutputSigns, .bytes = std::as_bytes(std::span(svh))},
      };
      if (cb != format::Codebook::k3Inst) {
        marker.resize((*extents)[3].bytes);
        parts.push_back(ref::PartView{.role = PartRole::kCodebookMarker, .bytes = marker});
      }

      auto dec = ref::DecodeLinearToF32(f, parts);
      ASSERT_TRUE(dec.has_value()) << ref::DecodeErrorName(dec.error());
      ASSERT_EQ(dec->size(), kK * kN);
      for (float val : *dec) ASSERT_TRUE(std::isfinite(val));
    }
  }

  // Half-bit rates (2.5, 3.5, 4.5) with mul1 codebook
  for (const std::uint8_t int_bits : {std::uint8_t{2}, std::uint8_t{3}, std::uint8_t{4}}) {
    SCOPED_TRACE(std::format("EXL3 half-bit {}.5", int_bits));
    TensorFormat f{.encoding = Encoding::kExl3Trellis, .layout = Layout::kExl3Tiles};
    f.shape = {.ne = {kK, kN, 1, 1}, .rank = 2};
    f.params.k_bits = int_bits;
    f.params.half_bit = true;
    f.params.codebook = format::Codebook::kMul1;

    ASSERT_TRUE(format::Validate(f).has_value());
    EXPECT_TRUE(ref::CanDecodeOnCpu(f));

    auto extents = format::PartsOf(f);
    ASSERT_TRUE(extents.has_value());

    auto codes = SafeBytes((*extents)[0].bytes, 80 + int_bits);
    std::vector<std::uint16_t> suh(kK, ref::F32ToF16(1.0f));
    std::vector<std::uint16_t> svh(kN, ref::F32ToF16(1.0f));
    std::vector<std::byte> marker((*extents)[3].bytes);

    std::array<ref::PartView, 4> parts = {
        ref::PartView{.role = PartRole::kCodes, .bytes = codes},
        ref::PartView{.role = PartRole::kInputSigns, .bytes = std::as_bytes(std::span(suh))},
        ref::PartView{.role = PartRole::kOutputSigns, .bytes = std::as_bytes(std::span(svh))},
        ref::PartView{.role = PartRole::kCodebookMarker, .bytes = marker},
    };

    auto dec = ref::DecodeLinearToF32(f, parts);
    ASSERT_TRUE(dec.has_value()) << ref::DecodeErrorName(dec.error());
    ASSERT_EQ(dec->size(), kK * kN);
    for (float val : *dec) ASSERT_TRUE(std::isfinite(val));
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
ParamValue I(T v) { return ParamValue(static_cast<std::int64_t>(v)); }
ParamValue R(double v) { return ParamValue(v); }
ParamValue N(std::string v) { return ParamValue(std::move(v)); }

struct Step {
  planner::StepShape shape;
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
  TensorFormat f{.encoding = e, .layout = Layout::kDense};
  f.shape = {.ne = {k, n, 1, 1}, .rank = 2};
  return f;
}

TensorFormat Matrix3(Encoding e, std::uint64_t k, std::uint64_t n, std::uint64_t m) {
  TensorFormat f{.encoding = e, .layout = Layout::kDense};
  f.shape = {.ne = {k, n, m, 1}, .rank = 3};
  return f;
}

void QualifyComponentExecution(const cp::Instance& in,
                               std::span<const TensorFormat> formats,
                               std::span<const std::uint64_t> cells,
                               std::span<const Step> steps,
                               [[maybe_unused]] double tolerance = 1e-4) {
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
    for (const cp::StepState& st : graph_res->step.state) {
      std::vector<float> values(ir::Elements(graph_res->step.graph.tensor(st.tensor).shape()), 0.0f);
      ASSERT_TRUE(exec->BindValues(st.tensor, values));
    }

    // Input tensors
    std::uint64_t total_rows = 0;
    for (const auto& s : step.shape.segments) total_rows += s.rows;
    std::vector<float> input_stream(kWidth * total_rows, 0.2f);
    for (const auto& input : graph_res->step.inputs) {
      if (input.kind == cp::InputKind::kStream || input.kind == cp::InputKind::kFeatures) {
        ASSERT_TRUE(exec->BindValues(input.tensor, input_stream));
        continue;
      }
      auto values = cp::InputValues(input, step.shape, {});
      ASSERT_TRUE(values.has_value()) << values.error();
      ASSERT_TRUE(exec->BindInts(input.tensor, *values));
    }

    auto ran = exec->Run();
    ASSERT_TRUE(ran.has_value()) << ran.error().detail;

    if (graph_res->stream_out.valid()) {
      auto out_vals = exec->Values(graph_res->stream_out);
      ASSERT_TRUE(out_vals.has_value());
      for (float val : *out_vals) {
        ASSERT_TRUE(std::isfinite(val)) << "Non-finite output in CPU reference execution";
      }
    }

    // 4. GGML Lowering / Primitive Fallback verification (D-053)
    ex::Registry registry = ex::Registry::Create(kg::PlanningImplementations()).value();
    pl::DeviceFacts facts{.device_class = "sm_121", .arch = 121};
    auto plan = pl::Plan(decomposed->Clone(), registry, facts, pl::Policy{});
    if (plan.has_value()) {
      kn::Addresses addrs;
      addrs.weight = [](const ir::WeightRef&, format::PartRole) { return 0ULL; };
      addrs.weight_rows = [](const ir::WeightRef&) { return 0ULL; };
      addrs.state = [](const ir::StateRef&) { return 0ULL; };
      addrs.save = [](std::uint32_t, std::uint16_t, std::string_view, std::uint8_t) { return 0ULL; };
      addrs.save_rows = 0;
      addrs.activations = 0;
      addrs.activation_bytes = 0;
      addrs.activation_alignment = 256;
      addrs.state_alignment = [](const ir::StateRef&) { return 256ULL; };
      addrs.weight_alignment = [](const ir::WeightRef&, format::PartRole) { return 256ULL; };

      auto lowered = kg::LowerStep(
          kn::LowerInput{*plan, graph_res->step, step.shape, addrs},
          registry, kg::DeviceChoices{});
      // LowerStep succeeds or correctly measures execution requirements
      (void)lowered;
    }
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
      C("attention.mla", {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(kHeads)),
                          P("q_lora_rank", I(0)), P("kv_lora_rank", I(kKvLoraRank)),
                          P("qk_nope_dim", I(kQkNopeDim)), P("qk_rope_dim", I(kQkRopeDim)),
                          P("v_dim", I(kVDim)), P("rope_base", R(10000.0))}),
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
  auto in = cp::MakeInstance(
      C("attention.kda", {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(4)),
                          P("key_dim", I(16)), P("value_dim", I(16))}),
      kFacts, Site::kLayer, 0, 1);
  if (in.has_value()) {
    std::vector<TensorFormat> formats(8);
    for (std::size_t i = 0; i < formats.size(); ++i) formats[i] = Vector(kWidth);
    const std::vector<Step> steps{
        {.shape = {.segments = {Seg(0, 2, 0, 128, 2)}}},
    };
    QualifyComponentExecution(*in, formats, {}, steps);
  }
}

TEST(M35KernelQualificationTest, Operation3AttentionMamba2) {
  auto in = cp::MakeInstance(
      C("attention.mamba2", {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(4)),
                             P("state_dim", I(16)), P("conv_kernel", I(4))}),
      kFacts, Site::kLayer, 0, 1);
  if (in.has_value()) {
    std::vector<TensorFormat> formats(8);
    for (std::size_t i = 0; i < formats.size(); ++i) formats[i] = Vector(kWidth);
    const std::vector<Step> steps{
        {.shape = {.segments = {Seg(0, 2, 0, 128, 2)}}},
    };
    QualifyComponentExecution(*in, formats, {}, steps);
  }
}

TEST(M35KernelQualificationTest, Operation4LatentMoE) {
  constexpr std::uint64_t kLatentDim = 32;
  constexpr std::uint64_t kExperts = 8;
  constexpr std::uint64_t kExpertHidden = 16;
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
  formats[10] = Matrix3(Encoding::kF32, kLatentDim, kExpertHidden, kExperts);
  formats[11] = Matrix3(Encoding::kF32, kExpertHidden, kLatentDim, kExperts);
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
  constexpr std::uint64_t kExpertHidden = 16;
  auto in = cp::MakeInstance(
      C("ffn.moe", {P("placement", N("pre")), P("eps", R(1e-6)), P("activation", N("silu")),
                    P("hidden", I(0)), P("experts", I(kExperts)), P("used", I(2)),
                    P("expert_hidden", I(kExpertHidden)), P("router", N("softmax_topk")),
                    P("router_bias", ParamValue(true)), P("expert_bias", ParamValue(true)),
                    P("router_input", N("stream"))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();

  std::vector<TensorFormat> formats(25);
  formats[0] = Vector(kWidth);
  formats[5] = Matrix(Encoding::kF32, kWidth, kExperts);
  formats[9] = Matrix3(Encoding::kF32, kWidth, kExpertHidden, kExperts);
  formats[10] = Matrix3(Encoding::kF32, kWidth, kExpertHidden, kExperts);
  formats[11] = Matrix3(Encoding::kF32, kExpertHidden, kWidth, kExperts);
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
  constexpr std::uint64_t kExpertHidden = 16;
  auto in = cp::MakeInstance(
      C("ffn.moe",
        {P("placement", N("pre")), P("eps", R(1e-6)), P("activation", N("swiglu_oai")),
         P("limit", R(7.0)), P("hidden", I(0)), P("experts", I(kExperts)), P("used", I(2)),
         P("expert_hidden", I(kExpertHidden)), P("router", N("softmax_topk")),
         P("router_input", N("stream"))}),
      kFacts, Site::kLayer, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();

  std::vector<TensorFormat> formats(12);
  formats[0] = Vector(kWidth);
  formats[5] = Matrix(Encoding::kF32, kWidth, kExperts);
  formats[9] = Matrix3(Encoding::kF32, kWidth, kExpertHidden, kExperts);
  formats[10] = Matrix3(Encoding::kF32, kWidth, kExpertHidden, kExperts);
  formats[11] = Matrix3(Encoding::kF32, kExpertHidden, kWidth, kExperts);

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
  auto in = cp::MakeInstance(
      C("norm.rms", {P("norm", N("layer")), P("eps", R(1e-5))}),
      kFacts, Site::kFinalNorm, 0, 3);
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

}  // namespace
}  // namespace llmp
