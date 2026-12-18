// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Format decode checks and new-family component checks for M3.5 (D-053, D-085, D-108).
//
// What each suite is evidence of (see docs/model-support.md; nothing here is a model's
// qualification, which needs the Q-gate against an independent engine on real weights):
//
//   M35FormatQualificationTest
//     Group1: every GGML-block encoding's CPU decoder against ggml's OWN to_float
//       (upstream code linked from the pinned source) on full-range random blocks (finite scales);
//       Q1_0/Q2_0 are PrismML types that the pinned ggml also carries; PQ2_0 is not in ggml and is
//       checked here against a same-author formula (real tensors against PrismML's fork in
//       M35RealWeightsTest).
//     Group2: MXFP4 / NVFP4 GGML-block layouts against ggml's to_float, and every layout against
//     the
//       OCP MX / NVFP4 spec formulas written in the test (same author, so a spec reading check).
//     Group3/Group4: the affine decoder against the affine formula written in the test (same
//       author; real AWQ/MLX/compressed-tensors tensors are compared in M35RealWeightsTest).
//     Group5: EXL3 decode internal consistency only (sign-flip symmetry; executor matmul against
//       our own decode); real tensors against ExLlamaV3 are in M35RealWeightsTest.
//   M35RealWeightsTest (label `models`): archived tensors decoded by our CPU decoder (and, for
//       safetensors affine formats, the import's AffineUnpack route) against upstream decoders:
//       ggml's to_float for GGUF; goldens from ExLlamaV3, AutoAWQ, MLX, compressed-tensors,
//       GPTQModel (act-order GPTQ and compressed-tensors) and PrismML's llama.cpp fork
//       (tools/reference/*_decode_golden.py).
//   M35KernelInternalConsistencyTest: component graphs run on the CPU reference executor against
//       the same component's scalar reference, then planned and lowered. Internal consistency of
//       one author's two implementations; not an independent reference.
//   M35SyntheticFp64ConsistencyTest: synthetic-weight model steps against FP64 formulas written
//       in the test by the same author (see Part C).
//   M35KernelConstraintTest: shape-predicate unit checks.
//   M35GpuTest (labels gpu, models): the PQ2_0 GPU kernels against our CPU decoder on a real
//       Ternary-Bonsai tensor.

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
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <utility>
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
#include "import/reader.h"
#include "import/readers/exl3.h"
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
#include "base/json.h"
#include "base/sha256.h"
#include "checked.h"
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
#include "support/golden.h"

using llmp::test_support::Checked;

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
  return Checked(ex::Registry::Create(std::move(impls)));
}

// Candidate checks that need the CUDA kernel modules are counted when this build lacks them, and
// the test then ends as SKIPPED (visible with -V), never silently passing (RE-053).
std::size_t g_candidate_checks_unavailable = 0;

void SkipIfCandidateChecksUnavailable() {
  const std::size_t n = std::exchange(g_candidate_checks_unavailable, 0);
  if (n != 0) {
    GTEST_SKIP() << n << " matmul-candidate checks need the CUDA kernel modules, absent from this "
                 << "build; the decode checks above ran";
  }
}

void ExpectMatMulCandidates(const ex::Registry& registry, const TensorFormat& f,
                            bool require_cuda_module = false) {
#if !defined(LLMP_HAS_CUDA_KERNEL_MODULES)
  if (require_cuda_module) {
    ++g_candidate_checks_unavailable;
    return;
  }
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
        .features = ex::FeaturesForArch(121),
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

// Full-range random bytes (every bit pattern of a code field), seeded.
std::vector<std::byte> RandomBytes(std::size_t n, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<std::byte> out(n);
  for (auto& b : out) b = static_cast<std::byte>(rng() & 0xFFU);
  return out;
}

// Full-range random bytes with the NaN encodings of E4M3 (S.1111.111) replaced.
std::vector<std::byte> RandomE4m3Bytes(std::size_t n, std::uint32_t seed) {
  auto out = RandomBytes(n, seed);
  for (auto& b : out) {
    if ((static_cast<std::uint8_t>(b) & 0x7FU) == 0x7FU) b = static_cast<std::byte>(0x3F);
  }
  return out;
}

// Random block-scale bytes that are never a NaN encoding and keep decoded values finite: E8M0
// exponents 2^-27..2^27, or UE4M3 bytes 1..126 (never 0x7F).
std::vector<std::byte> RandomScaleBytes(std::size_t n, std::uint32_t seed, bool e8m0) {
  std::mt19937 rng(seed);
  std::vector<std::byte> out(n);
  for (auto& b : out) {
    std::uint8_t v = static_cast<std::uint8_t>(1U + (rng() % 126U));  // exponent well inside range
    if (e8m0) v = static_cast<std::uint8_t>(100U + (rng() % 55U));    // 2^-27 .. 2^27
    b = static_cast<std::byte>(v);
  }
  return out;
}

// Full-range random GGML blocks whose upstream ggml decode is finite and small: each block is
// redrawn until ggml's own to_float gives only finite values below 1e6.
std::vector<std::byte> RandomGgmlBlocks(const format::EncodingInfo& info, std::size_t blocks,
                                        std::uint32_t seed) {
  const auto* traits = ggml_get_type_traits(static_cast<ggml_type>(info.ggml->type));
  std::vector<std::byte> out(blocks * info.ggml->block_bytes);
  std::vector<float> scratch(info.ggml->block_elements);
  std::mt19937 rng(seed);
  for (std::size_t b = 0; b < blocks; ++b) {
    std::byte* block = out.data() + b * info.ggml->block_bytes;
    for (int attempt = 0; attempt < 100000; ++attempt) {
      for (std::uint32_t i = 0; i < info.ggml->block_bytes; ++i) {
        block[i] = static_cast<std::byte>(rng() & 0xFFU);
      }
      traits->to_float(block, scratch.data(), static_cast<std::int64_t>(scratch.size()));
      bool ok = true;
      for (float v : scratch) ok = ok && std::isfinite(v) && std::fabs(v) < 1e6F;
      if (ok) break;
      EXPECT_LT(attempt, 99999) << "no finite block found for " << info.name;
    }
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

    // GGML encodings: full-range random blocks, redrawn until upstream ggml's decode is finite.
    // PQ2_0 (not in ggml): every byte value is valid, so full-range random bytes.
    auto data = info.ggml.has_value()
                    ? RandomGgmlBlocks(info, (*extents)[0].bytes / info.ggml->block_bytes,
                                       100U + static_cast<std::uint32_t>(enc))
                    : RandomBytes((*extents)[0].bytes, 100U + static_cast<std::uint32_t>(enc));
    if (!info.ggml.has_value()) {
      // PQ2_0: a finite F16 scale at the head of each 34-byte block.
      for (std::size_t blk = 0; blk < data.size() / 34U; ++blk) {
        const std::uint16_t d = ref::F32ToF16(0.01F + 0.25F * static_cast<float>(blk % 16U));
        std::memcpy(data.data() + blk * 34U, &d, 2);
      }
    }
    ref::PartView view{.role = PartRole::kData, .bytes = data};

    auto decoded = ref::DecodeLinearToF32(f, std::span(&view, 1));
    ASSERT_TRUE(decoded.has_value()) << ref::DecodeErrorName(decoded.error());
    ASSERT_EQ(decoded->size(), kK * kN);

    // Compare element-by-element against upstream ggml's own to_float. PQ2_0 is not in ggml: it is
    // compared with a same-author formula from the PrismML layout here; real tensors are compared
    // with PrismML's fork in M35RealWeightsTest.Pq2DecodeMatchesPrismFork.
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

    // Compare MatVecProduct against an FP64 dot product on expected[]
    auto y_ref = MatVecProduct(*decoded, x, kK, kN);
    auto y_expected = MatVecProduct(expected, x, kK, kN);
    for (std::size_t r = 0; r < kN; ++r) {
      EXPECT_FLOAT_EQ(y_ref[r], y_expected[r]);
    }

    // Verify Registry::Candidates capability query across rows = 1 and rows = 64
    static const ex::Registry registry = QualificationRegistry();
    ExpectMatMulCandidates(registry, f, /*require_cuda_module=*/enc == Encoding::kPq2_0);
  }
  SkipIfCandidateChecksUnavailable();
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

  // Reference 4-layer chain: upstream ggml dequantizers + FP64 matvec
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

TEST(M35FormatQualificationTest, Group2BlockScaledFormatsMatchGgmlAndSpecFormulas) {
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
    // Full-range codes; each block's E8M0 scale byte (offset 0 of 17) is never the NaN encoding.
    auto data1 = RandomBytes((*parts1)[0].bytes, 10);
    {
      const auto scales = RandomScaleBytes(data1.size() / 17U, 15, /*e8m0=*/true);
      for (std::size_t b = 0; b < scales.size(); ++b) data1[b * 17U] = scales[b];
    }
    ref::PartView v1{.role = PartRole::kData, .bytes = data1};
    auto dec1 = ref::DecodeLinearToF32(f1, std::span(&v1, 1));
    ASSERT_TRUE(dec1.has_value());
    {
      // Upstream: ggml's own MXFP4 dequantizer on the same bytes.
      const auto* traits = ggml_get_type_traits(static_cast<ggml_type>(39));  // GGML_TYPE_MXFP4
      ASSERT_NE(traits, nullptr);
      ASSERT_NE(traits->to_float, nullptr);
      std::vector<float> upstream(kK * kN);
      traits->to_float(data1.data(), upstream.data(), static_cast<std::int64_t>(kK * kN));
      for (std::size_t i = 0; i < upstream.size(); ++i) {
        EXPECT_FLOAT_EQ((*dec1)[i], upstream[i]) << "MXFP4 vs ggml, idx=" << i;
      }
    }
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
    auto codes2 = RandomBytes((*parts2)[0].bytes, 11);
    auto scales2 = RandomScaleBytes((*parts2)[1].bytes, 12, true);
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
    auto codes3 = RandomBytes((*parts3)[0].bytes, 13);
    auto scales3 = RandomScaleBytes((*parts3)[1].bytes, 14, true);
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
    // Full-range codes; each 36-byte block's four UE4M3 scales (offsets 0..3) are never NaN.
    auto data1 = RandomBytes((*parts1)[0].bytes, 20);
    {
      const auto scales = RandomScaleBytes((data1.size() / 36U) * 4U, 25, /*e8m0=*/false);
      for (std::size_t b = 0; b < data1.size() / 36U; ++b) {
        for (std::size_t k = 0; k < 4U; ++k) data1[b * 36U + k] = scales[b * 4U + k];
      }
    }
    ref::PartView v1{.role = PartRole::kData, .bytes = data1};
    auto dec1 = ref::DecodeLinearToF32(fnv1, std::span(&v1, 1));
    ASSERT_TRUE(dec1.has_value());
    {
      // Upstream: ggml's own NVFP4 dequantizer on the same bytes.
      const auto* traits = ggml_get_type_traits(static_cast<ggml_type>(40));  // GGML_TYPE_NVFP4
      ASSERT_NE(traits, nullptr);
      ASSERT_NE(traits->to_float, nullptr);
      std::vector<float> upstream(kK * kN);
      traits->to_float(data1.data(), upstream.data(), static_cast<std::int64_t>(kK * kN));
      for (std::size_t i = 0; i < upstream.size(); ++i) {
        EXPECT_FLOAT_EQ((*dec1)[i], upstream[i]) << "NVFP4 vs ggml, idx=" << i;
      }
    }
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
    auto codes2 = RandomBytes((*parts2)[0].bytes, 21);
    auto scales2 = RandomScaleBytes((*parts2)[1].bytes, 22, false);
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
    auto codes3 = RandomBytes((*parts3)[0].bytes, 23);
    auto scales3 = RandomScaleBytes((*parts3)[1].bytes, 24, false);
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
    auto data4 = RandomBytes((*parts4)[0].bytes, 26);
    {
      // Row layout: K/2 code bytes, then K/16 UE4M3 scale bytes (never NaN).
      const std::size_t stride = (kK / 2U) + (kK / 16U);
      const auto scales = RandomScaleBytes(kN * (kK / 16U), 27, /*e8m0=*/false);
      for (std::size_t row = 0; row < kN; ++row) {
        for (std::size_t k = 0; k < kK / 16U; ++k) {
          data4[row * stride + (kK / 2U) + k] = scales[row * (kK / 16U) + k];
        }
      }
    }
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
    auto codes = RandomE4m3Bytes((*parts)[0].bytes, 31);
    auto scales = RandomScaleBytes((*parts)[1].bytes, 32, true);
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
    auto data = RandomE4m3Bytes((*parts)[0].bytes, 41);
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
    auto codes_ts = RandomBytes((*parts_ts)[0].bytes, 42);
    auto scales_ts = RandomScaleBytes((*parts_ts)[1].bytes, 43, false);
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
    auto codes_sc = RandomE4m3Bytes((*parts_sc)[0].bytes, 44);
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
  SkipIfCandidateChecksUnavailable();
}

TEST(M35FormatQualificationTest, Group3AffineSplitDecodeMatchesAffineFormula) {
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

    auto codes = RandomBytes((*extents)[0].bytes, 50U + bits);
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
  SkipIfCandidateChecksUnavailable();
}

TEST(M35FormatQualificationTest, Group4MlxAffineDecodeMatchesAffineFormula) {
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

      auto codes = RandomBytes((*extents)[0].bytes, 60U + bits);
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
  SkipIfCandidateChecksUnavailable();
}

TEST(M35FormatQualificationTest, Group5Exl3TrellisDecodeInternalConsistency) {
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

      auto codes = RandomBytes((*extents)[0].bytes, 70U + bits);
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

    auto codes = RandomBytes((*extents)[0].bytes, 80U + int_bits);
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
  SkipIfCandidateChecksUnavailable();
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

    ex::Registry registry = Checked(ex::Registry::Create(kg::PlanningImplementations()));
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

TEST(M35KernelInternalConsistencyTest, Operation1AttentionMla) {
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

TEST(M35KernelInternalConsistencyTest, Operation2AttentionKda) {
  constexpr std::uint64_t kHeads = 2;
  constexpr std::uint64_t kHeadDim = 16;
  constexpr std::uint64_t kConv = 4;
  constexpr std::uint64_t kFRank = 8;
  constexpr std::uint64_t kGRank = 8;
  constexpr std::uint64_t kHd = kHeads * kHeadDim;

  const std::array<std::string, 1> folded_a{"ssm.a_neg_exp"};
  cp::StageFacts folded_facts = kFacts;
  folded_facts.folds = folded_a;
  auto in = cp::MakeInstance(
      C("attention.kda", {P("placement", N("pre")), P("output_gate", N("sigmoid")),
                          P("eps", R(1e-5)), P("heads", I(kHeads)), P("head_dim", I(kHeadDim)),
                          P("conv", I(kConv)), P("f_rank", I(kFRank)), P("g_rank", I(kGRank))}),
      folded_facts, Site::kLayer, 0, 1);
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

TEST(M35KernelInternalConsistencyTest, Operation3AttentionMamba2) {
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
  // h / (heads / groups) against an FP64 SSD scan written in this test (same author) (and prove h %
  // groups differs).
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
  const ir::Outputs out = b.Fused(ir::FusedKind::kSsmScan, srcs, ir::SsmScanParams{});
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

  const auto fp64_ssd = [&](bool use_modulo) {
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
  const auto want_contiguous = fp64_ssd(false);
  const auto wrong_modulo = fp64_ssd(true);
  EXPECT_LE(Gap(*got_out, want_contiguous), 1e-5);
  EXPECT_GT(Gap(*got_out, wrong_modulo), 1e-2);
}

TEST(M35KernelInternalConsistencyTest, Operation4LatentMoE) {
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

TEST(M35KernelInternalConsistencyTest, Operation5ExpertBias) {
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

TEST(M35KernelInternalConsistencyTest, Operation6Relu2Activation) {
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

TEST(M35KernelInternalConsistencyTest, Operation7SwigluOaiActivation) {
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

TEST(M35KernelInternalConsistencyTest, Operation8NoPeAttention) {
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

TEST(M35KernelInternalConsistencyTest, Operation9UnweightedQkNorm) {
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

TEST(M35KernelInternalConsistencyTest, Operation10ValueScale) {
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

TEST(M35KernelInternalConsistencyTest, Operation11SeparateOutputGate) {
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

TEST(M35KernelInternalConsistencyTest, Operation12LongRoPE) {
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

TEST(M35KernelInternalConsistencyTest, Operation13LayerNormCentered) {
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

TEST(M35KernelInternalConsistencyTest, Operation14ParallelAttentionAndFfnBlock) {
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
// Part C: Synthetic-weight model steps against same-author FP64 formulas
// (Phi-3.5, Command-R 7B, Bonsai Q1_0/PQ2_0, Llama 4, gpt-oss, Nemotron-H, Muse Glimmer).
// These execute the synthesized spec through components::BuildStep and the CPU reference
// executor on small synthetic weights and compare with a formula the same author wrote in the
// test. They check the mappings' parameter choices and the graph's wiring against the author's
// reading of each architecture. They are NOT comparisons with an independent reference
// (llama.cpp, HF, upstream decoder) on real weights, and no docs/model-support.md row may cite
// them as such; the Q-gate's logit dumps (tools/reference/logits.py) are that evidence.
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

TEST(M35SyntheticFp64ConsistencyTest, Phi35StepMatchesSameAuthorFp64Formula) {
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

  // Same-author FP64 formula (not an independent reference) for Phi-3.5 across 2 tokens at pos=[0,
  // 1] (max_seq_len = 2 > original_context_length = 1 -> selects rope_factors_long and attn_factor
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

TEST(M35SyntheticFp64ConsistencyTest, CommandR7BStepMatchesSameAuthorFp64Formula) {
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

  // Same-author FP64 formula for Command-R / Cohere2:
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

TEST(M35SyntheticFp64ConsistencyTest, BonsaiQ1AndPq2StepMatchesSameAuthorFp64Formula) {
  // Execute both Bonsai Q1_0 (128 elements / 18B) and Ternary-Bonsai PQ2_0 (128 elements / 34B)
  // through components::BuildStep + ref::Executor and compare against the same-author reading of
  // the PrismML formulas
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

    // Same-author FP64 formula (not an independent reference) using PrismML dequantized weights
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

TEST(M35SyntheticFp64ConsistencyTest, Llama4G2DefectsMatchSameAuthorFp64Formulas) {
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

    // Same-author FP64 calculation (not an independent reference) for normal RoPE with rope_freqs
    // = 2.0 and qk_norm_unweighted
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

    // Same-author formula for row 1 at pos = 1:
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

TEST(M35SyntheticFp64ConsistencyTest, GptOssSwigluOaiAndSinksMatchSameAuthorFp64Formulas) {
  // Verify gpt-oss (G4): clamped SwiGLU (`swiglu_oai`: alpha = 1.702, limit = 7.0, up_bias = +1.0)
  // against a same-author FP64 formula.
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

  // Same-author FP64 formula (not an independent reference) for swiglu_oai:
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

TEST(M35SyntheticFp64ConsistencyTest,
     NemotronHGroupedRmsNormAndUnclampedDtMatchSameAuthorFp64Formula) {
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

  // Same-author FP64 formula (not an independent reference) for Mamba2 with grouped RMSNorm (F1)
  // and unclamped dt (F2)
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

TEST(M35SyntheticFp64ConsistencyTest,
     MuseGlimmerGgufNormalRopeVsSafetensorsNeoxRopeMatchSameAuthorFp64Formula) {
  // Verify V4-M1: Muse Glimmer GGUF uses "normal" RoPE (adjacent pairs) while safetensors uses
  // "neox" RoPE (half-split pairs), and both match same-author FP64 formulas.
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
  // The transformers form (the dialect's own): queries and keys are normed without a weight (their
  // tensors do not exist), the query scale folds into the score scale, and the block norms are
  // stored as 1 + w (the flag, with the weights as the checkpoint has them).
  constexpr double kQkScale = 3.87;
  std::vector<spec::SourceValue> hf_values = gguf_values;
  hf_values.push_back({"qk_scale_factor", kQkScale});
  hf_values.push_back({"model_type", std::string("muse_glimmer_text")});
  hf_values.push_back({"hidden_activation", std::string("silu")});
  hf_values.push_back({"rope.scaling.type", std::string("default")});
  hf_values.push_back({"post_norm_eps", 1e-8});
  // The safetensors form states its layer schedule (the single layer is sliding).
  hf_values.push_back({"layer_types", std::vector<std::int64_t>{1}});  // 1: sliding_attention
  std::vector<spec::SourceTensor> hf_tensors;
  for (const auto& t : gguf_tensors)
    if (t.name.find("attn_q_norm") == std::string::npos &&
        t.name.find("attn_k_norm") == std::string::npos)
      hf_tensors.push_back(t);
  auto hf_res = SynthesizeAndRunStep("muse-glimmer", "safetensors", hf_values, hf_tensors, shape,
                                     toks, gguf_raw);

  EXPECT_EQ(gguf_res.model.stages[0].layers[0].components[0].Find("rotation")->value,
            spec::ParamValue{std::string("normal")});
  EXPECT_EQ(hf_res.model.stages[0].layers[0].components[0].Find("rotation")->value,
            spec::ParamValue{std::string("neox")});

  auto CheckMuseRef = [&](const std::vector<float>& logits_exec, bool expect_neox, bool hf) {
    // The block norms of the transformers form are 1 + w; the final norm and the GGUF's are w.
    const auto block_norm = [&](const std::string& name) {
      std::vector<float> w = w_map[name];
      if (hf)
        for (float& x : w) x += 1.0F;
      return w;
    };
    const std::vector<float> unit(kHeadDim, 1.0F);
    std::array<std::vector<float>, 2> h, q_rows, k_rows, v_rows, g_rows;
    for (std::size_t r = 0; r < 2U; ++r) {
      h[r].resize(kD);
      std::copy_n(w_map["token_embd.weight"].data() + static_cast<std::size_t>(toks[r]) * kD, kD,
                  h[r].begin());
      // The embedding rows are RMS-normed without a weight (llama.cpp's embd_norm).
      h[r] = RefRmsNorm(h[r], std::vector<float>(kD, 1.0F), 1e-5);
      auto an = RefRmsNorm(h[r], block_norm("blk.0.attn_norm.weight"), 1e-5);
      q_rows[r] = MatVecProduct(w_map["blk.0.attn_q.weight"], an, kD, kD);
      k_rows[r] = MatVecProduct(w_map["blk.0.attn_k.weight"], an, kD, kD);
      v_rows[r] = MatVecProduct(w_map["blk.0.attn_v.weight"], an, kD, kD);
      g_rows[r] = MatVecProduct(w_map["blk.0.attn_gate.weight"], an, kD, kD);
      for (std::uint64_t hd = 0; hd < kHeads; ++hd) {
        auto qh = RefRmsNorm(std::span(q_rows[r]).subspan(hd * kHeadDim, kHeadDim),
                             hf ? unit : w_map["blk.0.attn_q_norm.weight"], 1e-5);
        auto kh = RefRmsNorm(std::span(k_rows[r]).subspan(hd * kHeadDim, kHeadDim),
                             hf ? unit : w_map["blk.0.attn_k_norm.weight"], 1e-5);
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
    const double scale = (hf ? kQkScale : 1.0) / std::sqrt(static_cast<double>(kHeadDim));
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
    auto attn_post = RefRmsNorm(attn_out, block_norm("blk.0.post_attention_norm.weight"), 1e-8);
    for (std::size_t i = 0; i < kD; ++i) h[1][i] += attn_post[i];
    auto fn = RefRmsNorm(h[1], block_norm("blk.0.ffn_norm.weight"), 1e-5);
    auto gate = MatVecProduct(w_map["blk.0.ffn_gate.weight"], fn, kD, kFfn);
    auto up = MatVecProduct(w_map["blk.0.ffn_up.weight"], fn, kD, kFfn);
    std::vector<float> swiglu(kFfn);
    for (std::size_t i = 0; i < kFfn; ++i) {
      const double g = static_cast<double>(gate[i]);
      swiglu[i] = static_cast<float>((g / (1.0 + std::exp(-g))) * static_cast<double>(up[i]));
    }
    auto ffn_out = MatVecProduct(w_map["blk.0.ffn_down.weight"], swiglu, kFfn, kD);
    auto ffn_post = RefRmsNorm(ffn_out, block_norm("blk.0.post_ffw_norm.weight"), 1e-8);
    for (std::size_t i = 0; i < kD; ++i) h[1][i] += ffn_post[i];
    auto out_norm = RefRmsNorm(h[1], w_map["output_norm.weight"], 1e-5);
    auto logits_ref = MatVecProduct(w_map["output.weight"], out_norm, kD, kVocab);

    for (std::size_t i = 0; i < kVocab; ++i) {
      const float softcapped =
          static_cast<float>(20.0 * std::tanh(static_cast<double>(logits_ref[i]) / 20.0));
      EXPECT_NEAR(logits_exec[i], softcapped, 1e-5f) << "logit=" << i;
    }
  };

  CheckMuseRef(gguf_res.logits, /*expect_neox=*/false, /*hf=*/false);
  CheckMuseRef(hf_res.logits, /*expect_neox=*/true, /*hf=*/true);

  bool differs = false;
  for (std::size_t i = 0; i < kVocab; ++i) {
    if (std::abs(gguf_res.logits[i] - hf_res.logits[i]) > 1e-6f) differs = true;
  }
  EXPECT_TRUE(differs) << "Normal vs NEOX RoPE should produce distinct attention scores";

  // Verify NormFold: with norm.plus_one applied at import, Muse folds only the 4 block norms
  // (excluding final_norm, which explicitly opts out with norm_zero_centered = false), validates
  // the selective fold receipt, eliminates all per-step 1 + w Scale nodes, and preserves logits.
  const auto count_plus_one_nodes = [](const ir::Graph& g) {
    std::size_t n = 0;
    for (const ir::Node& node : g.nodes()) {
      if (node.key == ir::Primitive(ir::Op::kScale)) {
        const auto p = node.Params<ir::ScaleParams>();
        if (p.scale == 1.0F && p.bias == 1.0F) ++n;
      }
    }
    return n;
  };
  const auto* muse_mapping = spec::FindMapping("muse-glimmer", "safetensors");
  ASSERT_NE(muse_mapping, nullptr);
  // Unfolded Muse graph still emits 4 per-step 1 + w nodes (block norms only).
  {
    auto unfolded_layout = cp::StageLayout(hf_res.model, 0, hf_res.model.stages[0].context, 16);
    ASSERT_TRUE(unfolded_layout) << unfolded_layout.error();
    const cp::Bindings bindings{.tensors = hf_tensors, .state = &*unfolded_layout};
    auto unfolded_step = cp::BuildStep(hf_res.model, 0, shape, bindings);
    ASSERT_TRUE(unfolded_step) << unfolded_step.error();
    EXPECT_EQ(count_plus_one_nodes(unfolded_step->graph), 4U);
  }
  // Folded Muse graph drops all per-step 1 + w nodes and matches unfolded logits.
  {
    spec::Source folded_src{
        .architecture = "muse-glimmer",
        .container = "safetensors",
        .tensors = hf_tensors,
        .folds = {"norm.plus_one"},
    };
    auto folded_model = spec::Synthesize(*muse_mapping, folded_src, hf_values);
    ASSERT_TRUE(folded_model) << folded_model.error();
    ASSERT_TRUE(cp::ValidateSpec(*folded_model, hf_tensors));
    EXPECT_EQ(folded_model->stages[0].folds, std::vector<std::string>{"norm.plus_one"});
    EXPECT_EQ(folded_model->stages[0].layers[0].components[0].Find("norm_zero_centered"), nullptr);
    EXPECT_EQ(folded_model->stages[0].layers[0].components[1].Find("norm_zero_centered"), nullptr);
    ASSERT_NE(folded_model->stages[0].heads.final_norm->Find("norm_zero_centered"), nullptr);
    EXPECT_FALSE(std::get<bool>(
        folded_model->stages[0].heads.final_norm->Find("norm_zero_centered")->value));

    auto fold_names = cp::FoldTensors(*folded_model, 0, "norm.plus_one");
    ASSERT_TRUE(fold_names) << fold_names.error();
    EXPECT_EQ(*fold_names, (std::vector<std::string>{
                               "blk.0.attn_norm.weight", "blk.0.ffn_norm.weight",
                               "blk.0.post_attention_norm.weight", "blk.0.post_ffw_norm.weight"}));
    folded_src.preprocessing = {
        spec::FoldReceipt{.name = "norm.plus_one", .tensors = *fold_names, .source = false}};
    EXPECT_TRUE(cp::ValidateFoldReceipts(*folded_model, 0, folded_src));

    // Tampered receipt including the opted-out final norm is rejected.
    auto bad_src = folded_src;
    bad_src.preprocessing[0].tensors.push_back("output_norm.weight");
    std::ranges::sort(bad_src.preprocessing[0].tensors);
    EXPECT_FALSE(cp::ValidateFoldReceipts(*folded_model, 0, bad_src));

    auto folded_layout = cp::StageLayout(*folded_model, 0, folded_model->stages[0].context, 16);
    ASSERT_TRUE(folded_layout) << folded_layout.error();
    const cp::Bindings bindings{.tensors = hf_tensors, .state = &*folded_layout};
    auto folded_step = cp::BuildStep(*folded_model, 0, shape, bindings);
    ASSERT_TRUE(folded_step) << folded_step.error();
    EXPECT_EQ(count_plus_one_nodes(folded_step->graph), 0U);

    // Pre-fold 1 + w into the 4 block norms only; output_norm.weight stays untouched.
    auto folded_raw = gguf_raw;
    for (const std::string& name : *fold_names) {
      std::vector<float> vals = w_map.at(name);
      for (float& v : vals) v += 1.0F;
      std::vector<std::byte> bytes(vals.size() * sizeof(float));
      std::memcpy(bytes.data(), vals.data(), bytes.size());
      folded_raw[name] = std::move(bytes);
    }
    auto exec = ref::Executor::Create(folded_step->graph);
    ASSERT_TRUE(exec) << exec.error().detail;
    for (const cp::StepWeight& sw : folded_step->weights) {
      ASSERT_EQ(sw.parts.size(), 1U);
      const auto& bytes = folded_raw.at(sw.parts[0].first);
      const ref::PartView pv{.role = PartRole::kData, .bytes = bytes};
      ASSERT_TRUE(exec->Bind(sw.tensor, std::span(&pv, 1)));
    }
    for (const cp::StepState& st : folded_step->state) {
      std::vector<float> zero(ir::Elements(folded_step->graph.tensor(st.tensor).shape()), 0.0F);
      ASSERT_TRUE(exec->BindValues(st.tensor, zero));
    }
    for (const cp::StepInput& input : folded_step->inputs) {
      auto vals = cp::InputValues(input, shape, toks);
      ASSERT_TRUE(vals) << vals.error();
      ASSERT_TRUE(exec->BindInts(input.tensor, *vals));
    }
    ASSERT_TRUE(exec->Run());
    auto folded_logits = exec->Values(folded_step->logits);
    ASSERT_TRUE(folded_logits);
    ASSERT_EQ(folded_logits->size(), hf_res.logits.size());
    for (std::size_t i = 0; i < kVocab; ++i) {
      EXPECT_NEAR((*folded_logits)[i], hf_res.logits[i], 1e-6F) << "logit=" << i;
    }
  }
}

// Real archived GGUF tensors decoded by our CPU decoder and by ggml's own to_float (label
// `models`: needs the model archive, and fails, never skips, without it). For every GGML encoding
// some archived GGUF holds, the first tensor of that encoding contributes a window of rows from
// the middle of the tensor. Encodings no archived GGUF holds (Q5_0, Q8_1, Q8_K, IQ1_S, IQ1_M,
// NVFP4, TQ1_0, and upstream's Q2_0: the archived Ternary-Bonsai "Q2_0" file stores PQ2_0 blocks
// under type 42, which ggml cannot decode) have only the synthetic full-range comparison with ggml
// in Group1/Group2.
TEST(M35RealWeightsTest, ArchivedGgufTensorsDecodeLikeUpstreamGgml) {
  const std::filesystem::path root = "/mnt/llm/checkpoints/hf";
  constexpr std::array<std::string_view, 12> kFiles = {
      "google/gemma-4-E2B-it-qat-q4_0-gguf@675cff42a74c774d6cb76f76d8eacb49b48c9b93/"
      "gemma-4-E2B_q4_0-it.gguf",
      "unsloth/gemma-4-E2B-it-GGUF@0314792d7f1f7e229411f620751375812bb9faf2/"
      "gemma-4-E2B-it-Q4_K_M.gguf",
      "unsloth/gemma-4-E2B-it-GGUF@0314792d7f1f7e229411f620751375812bb9faf2/"
      "gemma-4-E2B-it-Q8_0.gguf",
      "unsloth/gemma-4-E2B-it-qat-GGUF@66a399f68ddd113b06dff02fca9523e55465d11d/"
      "gemma-4-E2B-it-qat-UD-Q2_K_XL.gguf",
      "unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48e663fd284577b04978a94ffccb261841/"
      "gemma-4-26B-A4B-it-MXFP4_MOE.gguf",
      "unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48e663fd284577b04978a94ffccb261841/"
      "gemma-4-26B-A4B-it-UD-IQ2_M.gguf",
      "unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48e663fd284577b04978a94ffccb261841/"
      "gemma-4-26B-A4B-it-UD-IQ4_XS.gguf",
      "unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48e663fd284577b04978a94ffccb261841/"
      "gemma-4-26B-A4B-it-UD-Q3_K_XL.gguf",
      "unsloth/gemma-4-31B-it-GGUF@c1ac76e99d5513b141e8adde7288b85c3f9c32ec/"
      "gemma-4-31B-it-UD-IQ2_XXS.gguf",
      "unsloth/DeepSeek-V4-Flash-0731-GGUF@fbbb5b93fb787c21338159b0af3318bb3f4d9768/UD-Q2_K_XL/"
      "DeepSeek-V4-Flash-0731-UD-Q2_K_XL-00001-of-00003.gguf",
      "prism-ml/Bonsai-27B-gguf@f10afb355f104535e3e3e98cf7ab7795c72bd292/Bonsai-27B-Q1_0.gguf",
      "prism-ml/Bonsai-27B-gguf@f10afb355f104535e3e3e98cf7ab7795c72bd292/"
      "Bonsai-27B-dspark-Q4_1.gguf",
  };
  constexpr std::array<Encoding, 19> kRequired = {
      Encoding::kQ4_0,   Encoding::kQ4_1,  Encoding::kQ5_1,    Encoding::kQ8_0,  Encoding::kQ2_K,
      Encoding::kQ3_K,   Encoding::kQ4_K,  Encoding::kQ5_K,    Encoding::kQ6_K,  Encoding::kIQ2_XXS,
      Encoding::kIQ2_XS, Encoding::kIQ2_S, Encoding::kIQ3_XXS, Encoding::kIQ3_S, Encoding::kIQ4_NL,
      Encoding::kIQ4_XS, Encoding::kTQ2_0, Encoding::kMxfp4,   Encoding::kQ1_0,
  };
  constexpr std::uint64_t kWindowRows = 16;

  std::map<Encoding, std::string> covered;
  for (const std::string_view rel : kFiles) {
    const std::filesystem::path path = root / rel;
    ASSERT_TRUE(std::filesystem::exists(path)) << "missing archived GGUF: " << path;
    auto cp = import::ReadGguf(path);
    ASSERT_TRUE(cp.has_value()) << path << ": " << cp.error().ToString();
    for (const import::Tensor& t : cp->tensors) {
      const Encoding enc = t.format.encoding;
      const auto& info = format::Info(enc);
      if (!info.quantized || !info.ggml.has_value() || covered.contains(enc)) continue;
      SCOPED_TRACE(std::format("{} {} {}", info.name, rel, t.name));
      const std::uint64_t ne0 = t.format.shape.ne[0];
      const std::uint64_t rows_total = t.format.shape.ne[1];
      ASSERT_EQ(ne0 % info.ggml->block_elements, 0U);
      const std::uint64_t rows = std::min(kWindowRows, rows_total);
      const std::uint64_t first_row = (rows_total - rows) / 2U;
      const std::uint64_t row_bytes = ne0 / info.ggml->block_elements * info.ggml->block_bytes;

      TensorFormat sub = t.format;
      sub.shape = {.ne = {ne0, rows, 1, 1}, .rank = 2};
      ASSERT_TRUE(format::Validate(sub).has_value());
      std::vector<std::byte> bytes(rows * row_bytes);
      ASSERT_TRUE(cp->Read(t.extent, first_row * row_bytes, bytes).has_value());

      const ref::PartView view{.role = PartRole::kData, .bytes = bytes};
      auto decoded = ref::DecodeLinearToF32(sub, std::span(&view, 1));
      ASSERT_TRUE(decoded.has_value()) << ref::DecodeErrorName(decoded.error());
      ASSERT_EQ(decoded->size(), ne0 * rows);
      const auto* traits = ggml_get_type_traits(static_cast<ggml_type>(info.ggml->type));
      ASSERT_NE(traits, nullptr);
      ASSERT_NE(traits->to_float, nullptr);
      std::vector<float> upstream(ne0 * rows);
      traits->to_float(bytes.data(), upstream.data(), static_cast<std::int64_t>(upstream.size()));

      std::size_t mismatches = 0;
      bool nonzero = false;
      for (std::size_t i = 0; i < upstream.size(); ++i) {
        const auto a = ::testing::internal::FloatingPoint<float>((*decoded)[i]);
        const auto b = ::testing::internal::FloatingPoint<float>(upstream[i]);
        if (!a.AlmostEquals(b)) {
          if (++mismatches <= 5) {
            ADD_FAILURE() << "idx " << i << ": ours " << (*decoded)[i] << ", ggml " << upstream[i];
          }
        }
        nonzero = nonzero || upstream[i] != 0.0F;
      }
      EXPECT_EQ(mismatches, 0U);
      EXPECT_TRUE(nonzero) << "all-zero window decodes nothing";
      covered.emplace(enc, std::format("{} / {}", rel, t.name));
    }
  }
  for (const Encoding enc : kRequired) {
    EXPECT_TRUE(covered.contains(enc))
        << "no archived GGUF tensor of " << format::Info(enc).name << " was compared";
  }
  for (const auto& [enc, where] : covered) {
    RecordProperty(std::string("real_") + std::string(format::Info(enc).name), where);
  }
}

// ---- Comparisons with goldens from independent upstream decoders (tools/reference/) ----------

namespace golden = test_support::golden;

struct DecodeBounds {
  double max_abs_over_rms = 0.0;
  double rms_over_rms = 0.0;
};

// The bounds registered before the generator ran: <experiment>/golden/bounds.json, key `case`
// (or "per_case"). They are data; no test edits them.
DecodeBounds LoadDecodeBounds(std::string_view experiment) {
  const auto path = golden::DefaultPaths().experiments / experiment / "golden" / "bounds.json";
  std::ifstream in(path, std::ios::binary);
  std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  EXPECT_FALSE(text.empty()) << path;
  auto doc = base::json::Parse(text);
  EXPECT_TRUE(doc.has_value()) << path;
  DecodeBounds b;
  if (!doc.has_value()) return b;
  const auto per = doc->root().find("per_case");
  EXPECT_TRUE(per.has_value());
  if (!per.has_value()) return b;
  b.max_abs_over_rms = per->find("max_abs_diff_over_rms_ref").value().float64().value();
  b.rms_over_rms = per->find("rms_diff_over_rms_ref").value().float64().value();
  return b;
}

// Max |ours - ref| and the rms of the difference, each over the rms of the reference.
// F16 values as four hex digits each (tools/reference/decode_golden_json.py), widened exactly.
std::vector<float> DecodeF16Hex(std::string_view hex) {
  std::vector<float> out;
  out.reserve(hex.size() / 4U);
  for (std::size_t i = 0; i + 4U <= hex.size(); i += 4U) {
    std::uint32_t word = 0;
    for (std::size_t k = 0; k < 4U; ++k) {
      const char c = hex[i + k];
      word = (word << 4U) | static_cast<std::uint32_t>(c <= '9' ? c - '0' : c - 'a' + 10);
    }
    out.push_back(ref::F16ToF32(static_cast<std::uint16_t>(word)));
  }
  return out;
}

// Bit-equality with upstream's exact F32 output: the golden keeps its SHA-256, its element count
// and sampled values (positions drawn by the seeded rule the generator records), so a mismatch
// reports where our decode differs without the golden storing the rows.
void ExpectEqualsHashedGolden(std::span<const float> ours, base::json::Value item,
                              std::string_view what) {
  const auto count = static_cast<std::size_t>(item.find("count").value().int64().value());
  ASSERT_EQ(ours.size(), count) << what;
  base::Sha256 h;
  h.Update(std::as_bytes(ours));
  const std::string hex = base::ToHex(h.Finish());
  const std::string_view want = item.find("sha256").value().string();
  if (hex != want) {
    const auto samples = item.find("samples").value();
    std::size_t shown = 0;
    for (std::size_t k = 0; k < samples.size() && shown < 5; ++k) {
      const auto i = static_cast<std::size_t>(samples.at(k).find("i").value().int64().value());
      const auto v = static_cast<float>(samples.at(k).find("v").value().float64().value());
      if (ours[i] != v) {
        ADD_FAILURE() << what << ": sample " << i << " ours " << ours[i] << ", upstream " << v;
        ++shown;
      }
    }
  }
  EXPECT_EQ(hex, want) << what << ": SHA-256 of the decoded F32 bytes";
  std::printf("[compare] %-16.*s bit-equal %s (%zu values)\n", static_cast<int>(what.size()),
              what.data(), hex == want ? "yes" : "NO", count);
}

void ExpectWithinDecodeBounds(std::span<const float> ours, std::span<const float> ref,
                              const DecodeBounds& bounds, std::string_view what) {
  ASSERT_EQ(ours.size(), ref.size()) << what;
  ASSERT_FALSE(ref.empty());
  double ss_ref = 0.0, ss_diff = 0.0, max_diff = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    ASSERT_TRUE(std::isfinite(ours[i])) << what << " idx " << i;
    const double d = static_cast<double>(ours[i]) - static_cast<double>(ref[i]);
    ss_ref += static_cast<double>(ref[i]) * ref[i];
    ss_diff += d * d;
    max_diff = std::max(max_diff, std::fabs(d));
  }
  const double rms_ref = std::sqrt(ss_ref / static_cast<double>(ref.size()));
  const double rms_diff = std::sqrt(ss_diff / static_cast<double>(ref.size()));
  ASSERT_GT(rms_ref, 0.0) << what << ": all-zero reference";
  ::testing::Test::RecordProperty(
      std::string("cmp_") + std::string(what),
      std::format("max/rms {:.3e} rms/rms {:.3e}", max_diff / rms_ref, rms_diff / rms_ref));
  std::printf("[compare] %-16.*s max/rms %.3e rms/rms %.3e (bounds %.1e / %.1e)\n",
              static_cast<int>(what.size()), what.data(), max_diff / rms_ref, rms_diff / rms_ref,
              bounds.max_abs_over_rms, bounds.rms_over_rms);
  EXPECT_LE(max_diff / rms_ref, bounds.max_abs_over_rms) << what;
  EXPECT_LE(rms_diff / rms_ref, bounds.rms_over_rms) << what;
}

// 16 output features of one real EXL3 linear per (codebook, K) the archive holds, decoded by
// our CPU decoder and compared with ExLlamaV3's own reconstruction (LinearEXL3.get_weight_tensor
// in the pinned exl3 image; tools/reference/exl3_decode_golden.py). Label `models`.
TEST(M35RealWeightsTest, Exl3DecodeMatchesExllamav3ReconstructionOnRealTensors) {
  constexpr std::string_view kExperiment = "m35-c9-exl3-decode";
  auto gold = golden::LoadJson(kExperiment, "exl3_decode.json");
  ASSERT_TRUE(gold.has_value()) << gold.error();
  const DecodeBounds bounds = LoadDecodeBounds(kExperiment);
  const auto cases = gold->root().find("cases").value();
  ASSERT_EQ(cases.size(), 12U);
  const std::filesystem::path hf = golden::DefaultPaths().archive / "hf";
  std::map<std::string, import::Checkpoint> opened;
  for (std::size_t c = 0; c < cases.size(); ++c) {
    const auto item = cases.at(c);
    const std::string name(item.find("name").value().string());
    SCOPED_TRACE(name);
    const std::string repo(item.find("repo").value().string());
    const std::string tensor(item.find("tensor").value().string());
    const auto first = static_cast<std::uint64_t>(item.find("first_row").value().int64().value());
    const auto rows = static_cast<std::uint64_t>(item.find("rows").value().int64().value());
    if (!opened.contains(repo)) {
      auto cp = import::ReadExl3(hf / repo);
      ASSERT_TRUE(cp.has_value()) << repo << ": " << cp.error().ToString();
      opened.emplace(repo, std::move(*cp));
    }
    const import::Checkpoint& cp = opened.at(repo);
    std::vector<std::vector<std::byte>> storage;
    std::vector<ref::PartView> parts;
    std::optional<TensorFormat> fmt;
    for (const import::Tensor& t : cp.tensors) {
      if (!t.name.starts_with(tensor + ".") ||
          t.name.find('.', tensor.size() + 1) != std::string::npos)
        continue;
      if (t.format.encoding != Encoding::kExl3Trellis) continue;
      fmt = t.format;
      storage.emplace_back(t.extent.bytes);
      ASSERT_TRUE(cp.Read(t.extent, 0, storage.back()).has_value()) << t.name;
      parts.push_back({.role = t.part, .bytes = storage.back()});
    }
    ASSERT_TRUE(fmt.has_value()) << "no EXL3 parts for " << tensor;
    ASSERT_EQ(static_cast<std::string>(item.find("codebook").value().string()),
              fmt->params.codebook == format::Codebook::kMcg    ? "mcg"
              : fmt->params.codebook == format::Codebook::kMul1 ? "mul1"
                                                                : "3inst");
    const auto want = DecodeF16Hex(item.find("f16_hex").value().string());
    ASSERT_EQ(want.size(), rows * fmt->shape.ne[0]);
    std::vector<float> got(rows * fmt->shape.ne[0]);
    auto ok = ref::DecodeRows(*fmt, parts, 0, first, rows, got);
    ASSERT_TRUE(ok.has_value()) << ref::DecodeErrorName(ok.error());
    ExpectWithinDecodeBounds(got, want, bounds, name);
  }
}

namespace {
// Runs an AffineUnpack route over a source extent's bytes (the import's own transform).
std::vector<std::byte> RunAffineRoute(const import::PartRoutePlan& plan,
                                      std::span<const std::byte> input) {
  std::vector<std::byte> output(static_cast<std::size_t>(plan.output_bytes()));
  std::vector<std::byte> ws(static_cast<std::size_t>(plan.workspace_bytes()));
  auto run = plan.Start(ws);
  EXPECT_TRUE(run.has_value());
  if (!run.has_value()) return output;
  const import::PartSink sink =
      [&](std::uint64_t at, std::span<const std::byte> part) -> std::expected<void, import::Error> {
    std::memcpy(output.data() + at, part.data(), part.size());
    return {};
  };
  EXPECT_TRUE(run->Consume(0, input, sink).has_value());
  EXPECT_TRUE(run->Finish().has_value());
  return output;
}

// Every case of an affine golden: the module's parts read from the archive, the import's own
// AffineUnpack route where the reader attached one, then DecodeRows, against the golden rows.
void CompareAffineGolden(std::string_view experiment, std::string_view file,
                         std::size_t expected_cases) {
  auto gold = golden::LoadJson(experiment, file);
  ASSERT_TRUE(gold.has_value()) << gold.error();
  const auto cases = gold->root().find("cases").value();
  ASSERT_EQ(cases.size(), expected_cases);
  const std::filesystem::path hf = golden::DefaultPaths().archive / "hf";
  std::map<std::string, import::Checkpoint> opened;
  for (std::size_t c = 0; c < cases.size(); ++c) {
    const auto item = cases.at(c);
    const std::string name(item.find("name").value().string());
    SCOPED_TRACE(name);
    const std::string repo(item.find("repo").value().string());
    const std::string module(item.find("module").value().string());
    const auto first = static_cast<std::uint64_t>(item.find("first_row").value().int64().value());
    const auto rows = static_cast<std::uint64_t>(item.find("rows").value().int64().value());
    if (!opened.contains(repo)) {
      auto cp = import::ReadCheckpoint(hf / repo);
      ASSERT_TRUE(cp.has_value()) << repo << ": " << cp.error().ToString();
      opened.emplace(repo, std::move(*cp));
    }
    const import::Checkpoint& cp = opened.at(repo);
    std::vector<std::vector<std::byte>> storage;
    std::vector<ref::PartView> parts;
    std::optional<TensorFormat> fmt;
    for (const import::Tensor& t : cp.tensors) {
      if (!t.name.starts_with(module + ".") ||
          t.name.find('.', module.size() + 1) != std::string::npos) {
        continue;
      }
      if (t.format.encoding != Encoding::kAffine) continue;
      fmt = t.format;
      std::vector<std::byte> source(t.extent.bytes);
      ASSERT_TRUE(cp.Read(t.extent, 0, source).has_value()) << t.name;
      if (t.affine_pack.has_value()) {
        auto plan = import::PartRoutePlan::AffineUnpack(*t.affine_pack);
        ASSERT_TRUE(plan.has_value()) << t.name << ": " << plan.error().ToString();
        ASSERT_EQ(plan->input_bytes(), source.size()) << t.name;
        storage.push_back(RunAffineRoute(*plan, source));
      } else {
        storage.push_back(std::move(source));
      }
      parts.push_back({.role = t.part, .bytes = storage.back()});
    }
    ASSERT_TRUE(fmt.has_value()) << "no affine parts for " << module;
    ASSERT_EQ(fmt->params.bits, item.find("bits").value().int64().value());
    ASSERT_EQ(fmt->params.group, item.find("group").value().int64().value());
    std::vector<float> got(rows * fmt->shape.ne[0]);
    auto ok = ref::DecodeRows(*fmt, parts, 0, first, rows, got);
    ASSERT_TRUE(ok.has_value()) << ref::DecodeErrorName(ok.error());
    ExpectEqualsHashedGolden(got, item, name);
  }
}
}  // namespace

// Real AWQ and MLX modules: our import route plus CPU decode against AutoAWQ's dequantize_gemm and
// mlx.core.dequantize (pinned quant image; tools/reference/quant_decode_golden.py). Label `models`.
TEST(M35RealWeightsTest, AwqAndMlxAffineDecodeMatchUpstreamDequantizers) {
  CompareAffineGolden("m35-c9-affine-decode", "affine_decode.json", 4U);
}

// Real compressed-tensors pack-quantized modules (Gemma 4 QAT W4A16, symmetric int4, group 32,
// actorder null): our import route plus CPU decode against compressed-tensors'
// PackedQuantizationCompressor.decompress (pinned quant image;
// tools/reference/ct_decode_golden.py). The act-order checkpoints are compared in the next test.
// Label `models`.
TEST(M35RealWeightsTest, CompressedTensorsPackQuantizedDecodeMatchesUpstream) {
  CompareAffineGolden("m35-c9-ct-decode", "ct_decode.json", 3U);
}

// Real act-order modules (format::Layout::kPermutedSplit): the archived GPTQ checkpoint (shuyuej
// Llama 3.3 70B, desc_act = true) and compressed-tensors checkpoint (RedHatAI Llama 3.3 70B W4A16,
// actorder = group), whose g_idx is not static group order. Our import route (the permuted codes
// and the input order from g_idx) plus CPU decode against GPTQModel's
// TorchLinear.dequantize_weight (pinned quant image; tools/reference/actorder_decode_golden.py),
// bit-equal. Label `models`.
TEST(M35RealWeightsTest, ActOrderGptqAndCompressedTensorsDecodeMatchesGptqModel) {
  CompareAffineGolden("m35-f11b-actorder-decode", "actorder_decode.json", 6U);
}

// PQ2_0 rows of real Ternary-Bonsai-27B tensors: our CPU decoder against PrismML's llama.cpp fork's
// own gguf reader and type traits (pinned prism image; tools/reference/pq2_decode_golden.py).
// The archived Ternary-Bonsai-27B-Q2_0.gguf stores PQ2_0 blocks under GGUF type 42 (the fork's and
// upstream's Q2_0 is a different layout), so it has no upstream decode and is not compared.
TEST(M35RealWeightsTest, Pq2DecodeMatchesPrismFork) {
  constexpr std::string_view kExperiment = "m35-c9-pq2-decode";
  auto gold = golden::LoadJson(kExperiment, "pq2_decode.json");
  ASSERT_TRUE(gold.has_value()) << gold.error();
  const auto cases = gold->root().find("cases").value();
  ASSERT_EQ(cases.size(), 5U);
  const std::filesystem::path hf = golden::DefaultPaths().archive / "hf";
  for (std::size_t c = 0; c < cases.size(); ++c) {
    const auto item = cases.at(c);
    const std::string name(item.find("name").value().string());
    SCOPED_TRACE(name);
    ASSERT_EQ(item.find("type").value().int64().value(), 142);
    const std::filesystem::path path = hf / std::string(item.find("repo").value().string()) /
                                       std::string(item.find("file").value().string());
    auto cp = import::ReadGguf(path);
    ASSERT_TRUE(cp.has_value()) << cp.error().ToString();
    const import::Tensor* t = cp->FindTensor(item.find("tensor").value().string());
    ASSERT_NE(t, nullptr);
    ASSERT_EQ(t->format.encoding, Encoding::kPq2_0);
    const auto first = static_cast<std::uint64_t>(item.find("first_row").value().int64().value());
    const auto rows = static_cast<std::uint64_t>(item.find("rows").value().int64().value());
    const std::uint64_t ne0 = t->format.shape.ne[0];
    const std::uint64_t row_bytes = ne0 / 128U * 34U;
    TensorFormat sub = t->format;
    sub.shape = {.ne = {ne0, rows, 1, 1}, .rank = 2};
    std::vector<std::byte> bytes(rows * row_bytes);
    ASSERT_TRUE(cp->Read(t->extent, first * row_bytes, bytes).has_value());
    const ref::PartView view{.role = PartRole::kData, .bytes = bytes};
    auto got = ref::DecodeLinearToF32(sub, std::span(&view, 1));
    ASSERT_TRUE(got.has_value()) << ref::DecodeErrorName(got.error());
    ExpectEqualsHashedGolden(*got, item, name);
  }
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

TEST(M35KernelConstraintTest, FlashAttnOwnerCommonRefusesUncompiledCellsOver512) {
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

TEST(M35KernelConstraintTest, QHeadShapeChecksAlgorithmicConstraintsWithoutHardcodedModelGeometry) {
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
  const auto reg = Checked(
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
                                               .capability = custom_store_cap}}));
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
// The GPU kernels against OUR CPU decoder on a real Ternary-Bonsai tensor (PQ2_0 is not in ggml,
// so there is no upstream decoder: an internal GPU-versus-CPU consistency check on real weights).
// The speed it prints has no comparator and is not a claim. Label `models` (reads the archive).
TEST(M35GpuTest, BonsaiPq2GpuKernelsMatchCpuDecodeOnRealWeights) {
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

// Real act-order modules (format::Layout::kPermutedSplit, D-133) on the device: the import's
// routes give the four parts, the permuted decoder's row gather (RunRows, which writes each
// stored value at its source column) is bit-equal to GPTQModel's dequantization (the F11b
// goldens), and its vector and matrix products (the input gathered by the order, then
// affine.split) over those rows agree with F64 sums of the golden-equal CPU rows (an internal
// check: same-author arithmetic,
// F32 accumulation; bound max |diff| <= 1e-4 of the outputs' RMS, written before the first run).
// Label `models` (reads the archive).
TEST(M35GpuTest, ActOrderDeviceDecodeMatchesGptqModelOnRealWeights) {
  int device_count = 0;
  ASSERT_EQ(cudaGetDeviceCount(&device_count), cudaSuccess);
  ASSERT_GT(device_count, 0);
  auto gold = golden::LoadJson("m35-f11b-actorder-decode", "actorder_decode.json");
  ASSERT_TRUE(gold.has_value()) << gold.error();
  const auto cases = gold->root().find("cases").value();
  ASSERT_EQ(cases.size(), 6U);
  const std::filesystem::path hf = golden::DefaultPaths().archive / "hf";
  std::map<std::string, import::Checkpoint> opened;
  const auto device = [](std::span<const std::byte> host) {
    void* p = nullptr;
    EXPECT_EQ(cudaMalloc(&p, std::max<std::size_t>(host.size(), 16)), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(p, host.data(), host.size(), cudaMemcpyHostToDevice), cudaSuccess);
    return std::unique_ptr<void, void (*)(void*)>(p, [](void* q) { (void)cudaFree(q); });
  };
  for (std::size_t ci = 0; ci < cases.size(); ++ci) {
    const auto item = cases.at(ci);
    const std::string name(item.find("name").value().string());
    SCOPED_TRACE(name);
    const std::string repo(item.find("repo").value().string());
    const std::string module(item.find("module").value().string());
    const auto first = static_cast<std::uint64_t>(item.find("first_row").value().int64().value());
    const auto rows = static_cast<std::uint64_t>(item.find("rows").value().int64().value());
    if (!opened.contains(repo)) {
      auto cp = import::ReadCheckpoint(hf / repo);
      ASSERT_TRUE(cp.has_value()) << repo << ": " << cp.error().ToString();
      opened.emplace(repo, std::move(*cp));
    }
    const import::Checkpoint& cp = opened.at(repo);
    std::vector<std::vector<std::byte>> storage;
    std::vector<ref::PartView> views;
    std::optional<TensorFormat> fmt;
    for (const import::Tensor& t : cp.tensors) {
      if (!t.name.starts_with(module + ".") ||
          t.name.find('.', module.size() + 1) != std::string::npos ||
          t.format.encoding != Encoding::kAffine)
        continue;
      fmt = t.format;
      std::vector<std::byte> source(t.extent.bytes);
      ASSERT_TRUE(cp.Read(t.extent, 0, source).has_value()) << t.name;
      if (t.affine_pack.has_value()) {  // stored as read otherwise (row-packed scales)
        auto plan = import::PartRoutePlan::AffineUnpack(*t.affine_pack);
        ASSERT_TRUE(plan.has_value()) << t.name << ": " << plan.error().ToString();
        storage.push_back(RunAffineRoute(*plan, source));
      } else {
        storage.push_back(std::move(source));
      }
      views.push_back({.role = t.part, .bytes = storage.back()});
    }
    ASSERT_TRUE(fmt.has_value());
    ASSERT_EQ(fmt->layout, Layout::kPermutedSplit);
    ASSERT_EQ(kernels::decode::DecoderOf(*fmt), kernels::decode::DecoderId::kAffinePermuted);
    const std::uint64_t k = fmt->shape.ne[0];
    std::vector<std::unique_ptr<void, void (*)(void*)>> held;
    std::vector<kernels::decode::DevicePart> parts;
    for (const auto& v : views) {
      held.push_back(device(v.bytes));
      parts.push_back({.role = v.role, .address = held.back().get(), .bytes = v.bytes.size()});
    }
    const kernels::decode::Weight w{.format = *fmt, .parts = parts};
    // 1. The row gather, bit-equal to GPTQModel.
    std::vector<std::int32_t> ids(rows);
    for (std::uint64_t r = 0; r < rows; ++r) ids[r] = static_cast<std::int32_t>(first + r);
    const auto d_ids = device(std::as_bytes(std::span(ids)));
    std::vector<float> gathered(rows * k);
    const auto d_rows = device(std::as_bytes(std::span(gathered)));
    ASSERT_TRUE(kernels::decode::RunRows({.weight = w,
                                          .ids = static_cast<const std::int32_t*>(d_ids.get()),
                                          .count = rows,
                                          .out = static_cast<float*>(d_rows.get()),
                                          .out_stride = k},
                                         kernels::decode::Stream{})
                    .has_value());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(gathered.data(), d_rows.get(), gathered.size() * 4, cudaMemcpyDeviceToHost),
        cudaSuccess);
    ExpectEqualsHashedGolden(gathered, item, name);
    // 2. Vector (4 rows) and matrix (64 rows) products of the window's outputs.
    for (const std::uint64_t tokens : {std::uint64_t{4}, std::uint64_t{64}}) {
      std::mt19937 rng(static_cast<std::uint32_t>(ci * 7 + tokens));
      std::normal_distribution<float> dist(0.0f, 1.0f);
      std::vector<float> x(tokens * k);
      for (float& v : x) v = dist(rng);
      const auto d_x = device(std::as_bytes(std::span(x)));
      std::vector<float> y(tokens * rows);
      const auto d_y = device(std::as_bytes(std::span(y)));
      // The product gathers its input by the order into this scratch first (D-133).
      std::vector<float> gather(kernels::decode::PermutedProductScratch(k, tokens) / 4);
      const auto d_gather = device(std::as_bytes(std::span(gather)));
      const kernels::decode::Product p{.weight = w,
                                       .first = first,
                                       .outputs = rows,
                                       .x = static_cast<const float*>(d_x.get()),
                                       .rows = tokens,
                                       .x_stride = k,
                                       .y = static_cast<float*>(d_y.get()),
                                       .y_stride = rows,
                                       .scratch = d_gather.get(),
                                       .scratch_bytes = gather.size() * 4};
      const auto ran = tokens <= 16
                           ? kernels::decode::RunVector(p, kernels::decode::Stream{})
                           : kernels::decode::RunMatrix(p, kernels::decode::MatrixPath::kFma,
                                                        kernels::decode::Stream{});
      ASSERT_TRUE(ran.has_value()) << ran.error();
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(y.data(), d_y.get(), y.size() * 4, cudaMemcpyDeviceToHost), cudaSuccess);
      double ss = 0.0, worst = 0.0;
      std::vector<double> want(y.size());
      for (std::uint64_t t = 0; t < tokens; ++t)
        for (std::uint64_t j = 0; j < rows; ++j) {
          double sum = 0.0;
          for (std::uint64_t i = 0; i < k; ++i)
            sum += static_cast<double>(gathered[j * k + i]) * x[t * k + i];
          want[t * rows + j] = sum;
          ss += sum * sum;
        }
      const double rms = std::sqrt(ss / static_cast<double>(want.size()));
      for (std::size_t i = 0; i < y.size(); ++i) {
        ASSERT_TRUE(std::isfinite(y[i]) && std::isfinite(want[i]))
            << name << " tokens " << tokens << " non-finite at i=" << i;
        worst = std::max(worst, std::fabs(static_cast<double>(y[i]) - want[i]));
      }
      ASSERT_TRUE(std::isfinite(worst) && std::isfinite(rms) && rms > 0.0)
          << name << " tokens " << tokens;
      std::printf("[compare] %-16s %s rows %2zu max/rms %.3e (bound 1e-4)\n", name.c_str(),
                  tokens <= 16 ? "vector" : "matrix", static_cast<std::size_t>(tokens),
                  worst / rms);
      EXPECT_LE(worst / rms, 1e-4) << name << " tokens " << tokens;
    }
  }
}
#endif

}  // namespace
}  // namespace llmp
