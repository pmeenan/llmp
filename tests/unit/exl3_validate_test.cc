// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The EXL3 launchers' host checks (src/kernels/exl3/validate.h) and
// upstream's GEMV choice (upstream_gemv.h), in every profile: what each
// launch refuses before anything is queued, the co-resident bound on
// cooperative grids (launch_contract.h), upstream's path thresholds and
// slices, and exl3_gemv_cfg's heuristic on the fixtures' shapes. No device
// is touched; addresses are never dereferenced.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "execution/registry.h"
#include "expected_error.h"
#include "kernels/exl3/packed_tuning.h"
#include "kernels/exl3/reconstruction_tuning.h"
#include "kernels/exl3/upstream_gemv.h"
#include "kernels/exl3/validate.h"

namespace {

namespace exl3 = llmp::kernels::exl3;
using exl3::Output;
using llmp::test_support::Failed;
using llmp::test_support::FailedCode;

constexpr std::uint64_t kMiB = 1ULL << 20;

// A q_proj-shaped linear at 4 bits, its tensors 1 MiB apart.
exl3::Weights Q() {
  return {.trellis = 1 * kMiB,
          .suh = 2 * kMiB,
          .svh = 3 * kMiB,
          .k = 896,
          .n = 896,
          .bits = 4,
          .codebook = llmp::format::Codebook::kMcg};
}

exl3::LinearOperands Packed(int m, Output output = Output::kF16) {
  return {
      .weights = Q(), .x = 4 * kMiB, .a_had = 5 * kMiB, .y = 6 * kMiB, .output = output, .m = m};
}

constexpr std::uint64_t kLocks = 16 * kMiB;
constexpr int kCoresident = 48;

TEST(Exl3ValidateTest, FrozenPackedTuningPreservesRecordedShapeAndGrid) {
  const auto decode = exl3::FrozenGemmPlan(llmp::format::Codebook::kMcg, exl3::FrozenCache::k40G,
                                           121, 48, 1, 896, 896, 4, Output::kF16);
  const auto prefill = exl3::FrozenGemmPlan(llmp::format::Codebook::kMcg, exl3::FrozenCache::k40G,
                                            121, 48, 144, 896, 896, 4, Output::kF16);
  ASSERT_TRUE(decode.has_value()) << decode.error();
  ASSERT_TRUE(prefill.has_value()) << prefill.error();
  EXPECT_EQ(decode->shape, 2);
  EXPECT_EQ(decode->blocks, 20);
  EXPECT_EQ(prefill->shape, 2);
  EXPECT_EQ(prefill->blocks, 14);
  const auto gate40 =
      exl3::FrozenMultiGemmPlan(llmp::format::Codebook::kMcg, exl3::FrozenCache::k40G, 121, 48, 1,
                                896, 4864, 4, Output::kF32);
  const auto gate45 =
      exl3::FrozenMultiGemmPlan(llmp::format::Codebook::kMcg, exl3::FrozenCache::k45G, 121, 48, 1,
                                896, 4864, 4, Output::kF32);
  ASSERT_TRUE(gate40.has_value()) << gate40.error();
  ASSERT_TRUE(gate45.has_value()) << gate45.error();
  EXPECT_EQ(gate40->shape, 3);
  EXPECT_EQ(gate40->blocks, 24);
  EXPECT_EQ(gate40->concurrency, 2);
  EXPECT_EQ(gate45->shape, 3);
  EXPECT_EQ(gate45->blocks, 22);
  EXPECT_EQ(gate45->concurrency, 2);
  // P3's frozen row-eight records extend P0 without changing its keys.
  const auto eight = exl3::FrozenGemmPlan(llmp::format::Codebook::kMcg, exl3::FrozenCache::k40G,
                                          121, 48, 8, 896, 896, 4, Output::kF16);
  const auto paired_eight =
      exl3::FrozenMultiGemmPlan(llmp::format::Codebook::kMcg, exl3::FrozenCache::k40O, 121, 48, 8,
                                896, 4864, 4, Output::kF32);
  ASSERT_TRUE(eight.has_value()) << eight.error();
  ASSERT_TRUE(paired_eight.has_value()) << paired_eight.error();
  EXPECT_EQ(eight->shape, 2);
  EXPECT_EQ(eight->blocks, 22);
  EXPECT_EQ(paired_eight->shape, 2);
  EXPECT_EQ(paired_eight->blocks, 24);
  EXPECT_EQ(paired_eight->concurrency, 2);
}

TEST(Exl3ValidateTest, FrozenPackedTuningRefusesUnrecordedProblemsAndDevices) {
  using exl3::FrozenCache;
  // Devices without the measured capabilities: no block-scaled MMA (sm_89),
  // or another SM count (an sm_120 part with 170). A device with both
  // (block-scaled MMA, 48 SMs) inherits the records, whatever its number.
  EXPECT_FALSE(exl3::FrozenGemmPlan(llmp::format::Codebook::kMcg, FrozenCache::k40G, 89, 48, 1, 896,
                                    896, 4, Output::kF16));
  EXPECT_FALSE(exl3::FrozenGemmPlan(llmp::format::Codebook::kMcg, FrozenCache::k40G, 120, 170, 1,
                                    896, 896, 4, Output::kF16));
  const auto inherited = exl3::FrozenGemmPlan(llmp::format::Codebook::kMcg, FrozenCache::k40G, 120,
                                              48, 1, 896, 896, 4, Output::kF16);
  const auto measured = exl3::FrozenGemmPlan(llmp::format::Codebook::kMcg, FrozenCache::k40G, 121,
                                             48, 1, 896, 896, 4, Output::kF16);
  ASSERT_TRUE(inherited.has_value());
  ASSERT_TRUE(measured.has_value());
  EXPECT_EQ(inherited->shape, measured->shape);
  EXPECT_EQ(inherited->blocks, measured->blocks);
  EXPECT_FALSE(exl3::FrozenGemmPlan(llmp::format::Codebook::kMcg, FrozenCache::k40G, 121, 47, 1,
                                    896, 896, 4, Output::kF16));
  EXPECT_FALSE(exl3::FrozenGemmPlan(llmp::format::Codebook::kMcg, FrozenCache::k40G, 121, 48, 145,
                                    896, 896, 4, Output::kF16));
  EXPECT_FALSE(exl3::FrozenGemmPlan(llmp::format::Codebook::kMcg, FrozenCache::k40G, 121, 48, 1,
                                    896, 4864, 4, Output::kF32));
  EXPECT_FALSE(exl3::FrozenGemmPlan(llmp::format::Codebook::kMcg, FrozenCache::k45G, 121, 48, 1,
                                    896, 896, 4, Output::kF16));
  EXPECT_FALSE(exl3::FrozenGemmPlan(llmp::format::Codebook::kMcg, FrozenCache::k40G, 121, 48, 1,
                                    1024, 896, 4, Output::kF16));
  // The recorded half head is a different typed problem from F32 output.
  EXPECT_TRUE(exl3::FrozenGemmPlan(llmp::format::Codebook::kMcg, FrozenCache::k40G, 121, 48, 144,
                                   896, 151936, 8, Output::kF16));
  EXPECT_FALSE(exl3::FrozenGemmPlan(llmp::format::Codebook::kMcg, FrozenCache::k40G, 121, 48, 144,
                                    896, 151936, 8, Output::kF32));
}

TEST(Exl3ValidateTest, WeightsNeedACompiledRateAndAlignedTensors) {
  EXPECT_TRUE(exl3::CheckWeights(Q()).has_value());
  EXPECT_EQ(exl3::TrellisBytes(Q()), 896ULL / 16 * 896 / 16 * 16 * 4 * 2);
  for (const auto cb : {llmp::format::Codebook::kMcg, llmp::format::Codebook::k3Inst,
                        llmp::format::Codebook::kMul1}) {
    for (const int bits : exl3::kCompiledRates) {
      EXPECT_TRUE(exl3::RateCompiled(cb, bits));
    }
  }
  for (const int bits : {0, 9}) {
    exl3::Weights w = Q();
    w.bits = bits;
    EXPECT_FALSE(exl3::CheckWeights(w).has_value()) << bits;
  }
  exl3::Weights w = Q();
  w.k = 896 + 16;  // a multiple of 16, not of 128
  EXPECT_FALSE(exl3::CheckWeights(w).has_value());
  w = Q();
  w.n = 0;
  EXPECT_FALSE(exl3::CheckWeights(w).has_value());
  w = Q();
  w.n = exl3::kMaxDimension + 128;
  EXPECT_FALSE(exl3::CheckWeights(w).has_value());
  w = Q();
  w.trellis += 8;  // 8-byte aligned: the kernels copy 16-byte vectors
  EXPECT_FALSE(exl3::CheckWeights(w).has_value());
  w = Q();
  w.suh += 4;
  EXPECT_FALSE(exl3::CheckWeights(w).has_value());
  w = Q();
  w.svh = 0;
  EXPECT_FALSE(exl3::CheckWeights(w).has_value());
  w = Q();
  w.svh += 8;  // 8-byte aligned: sm_80+ reconstruct_had loads 16-byte uint4 vectors
  EXPECT_FALSE(exl3::CheckWeights(w).has_value());
  w = Q();
  w.suh += 8;  // 8 bytes is suh's minimum
  EXPECT_TRUE(exl3::CheckWeights(w).has_value());
}

TEST(Exl3ValidateTest, GemmPlansMustFitTheShapeAndBeCoresident) {
  const exl3::LinearOperands o = Packed(16);
  EXPECT_TRUE(exl3::CheckGemm(o, {.shape = 2, .blocks = 14}, kCoresident, kLocks).has_value());
  // Shape 3's 256-column tiles do not divide 896 columns.
  EXPECT_FALSE(exl3::CheckGemm(o, {.shape = 3, .blocks = 14}, kCoresident, kLocks).has_value());
  EXPECT_FALSE(exl3::CheckGemm(o, {.shape = 0, .blocks = 14}, kCoresident, kLocks).has_value());
  // Shapes 5 to 7 (32/48/64-row tiles, 32 x 128) divide it; past the table is refused.
  EXPECT_TRUE(exl3::CheckGemm(o, {.shape = 5, .blocks = 14}, kCoresident, kLocks).has_value());
  EXPECT_TRUE(exl3::CheckGemm(o, {.shape = 7, .blocks = 14}, kCoresident, kLocks).has_value());
  EXPECT_FALSE(exl3::CheckGemm(o, {.shape = exl3::kShapes + 1, .blocks = 14}, kCoresident, kLocks)
                   .has_value());
  EXPECT_FALSE(exl3::CheckGemm(o, {.shape = 2, .blocks = 0}, kCoresident, kLocks).has_value());
  // A grid that does not fit on the device at once would hang or trap.
  EXPECT_FALSE(exl3::CheckGemm(o, {.shape = 2, .blocks = 49}, kCoresident, kLocks).has_value());
  EXPECT_TRUE(exl3::CheckGemm(o, {.shape = 2, .blocks = 48}, kCoresident, kLocks).has_value());
  // More blocks than split-K slices: k/v at shape 2 has 896/32 * 128/128.
  exl3::LinearOperands kv = o;
  kv.weights.n = 128;
  EXPECT_TRUE(exl3::CheckGemm(kv, {.shape = 2, .blocks = 28}, kCoresident, kLocks).has_value());
  EXPECT_FALSE(exl3::CheckGemm(kv, {.shape = 2, .blocks = 29}, kCoresident, kLocks).has_value());
}

// The default packed plan (packed_tuning.h): without row_tiles it uses the
// 16-row shapes only and is the same plan at every row count (the
// row-invariant declarations, D-092); with row_tiles it takes the fewest
// passes past 16 rows, on the 32/48/64-row shapes 5 to 7.
TEST(Exl3ValidateTest, DefaultPlansTakeRowTilesOnlyWhenAsked) {
  exl3::PackedCapacity capacity{.arch = 121, .sms = 48};
  for (auto& output : capacity.gemm)
    for (auto& rate : output) rate.fill(48);
  capacity.multi = capacity.gemm;
  const auto plan = [&](int rows, bool row_tiles) {
    const auto p = exl3::DefaultGemmPlan(llmp::format::Codebook::kMcg, capacity, rows, 896, 4864, 4,
                                         exl3::Output::kF32, false, false, row_tiles);
    EXPECT_TRUE(p.has_value()) << rows;
    return p.value_or(exl3::GemmPlan{});
  };
  const auto solo = plan(1, false);
  EXPECT_LE(exl3::kTileM.at(static_cast<std::size_t>(solo.shape)), 16);
  for (const int rows : {2, 16, 17, 33, 64, 144, 1024}) {
    const auto p = plan(rows, false);
    EXPECT_EQ(p.shape, solo.shape) << rows;
    EXPECT_EQ(p.blocks, solo.blocks) << rows;
  }
  for (const int rows : {1, 8, 16}) {
    EXPECT_EQ(plan(rows, true).shape, solo.shape) << rows;
  }
  // One pass where a tile covers the rows: 17 to 32 rows on shape 5, 33 to
  // 48 on 6, 49 to 64 on 7. At equal passes and work the lower shape wins:
  // 144 rows take three passes on shapes 6 and 7 alike.
  EXPECT_EQ(plan(17, true).shape, 5);
  EXPECT_EQ(plan(32, true).shape, 5);
  EXPECT_EQ(plan(40, true).shape, 6);
  EXPECT_EQ(plan(64, true).shape, 7);
  EXPECT_EQ(plan(144, true).shape, 6);
  const auto multi = exl3::DefaultMultiGemmPlan(llmp::format::Codebook::kMcg, capacity, 64, 896,
                                                4864, 4, exl3::Output::kF32, false, true);
  ASSERT_TRUE(multi.has_value());
  EXPECT_EQ(multi->shape, 7);
  const auto multi_solo = exl3::DefaultMultiGemmPlan(llmp::format::Codebook::kMcg, capacity, 64,
                                                     896, 4864, 4, exl3::Output::kF32);
  ASSERT_TRUE(multi_solo.has_value());
  EXPECT_LE(exl3::kTileM.at(static_cast<std::size_t>(multi_solo->shape)), 16);
  // At rows = 4 (C4, which misses the {1, 2, 8, 16} frozen autotune buckets),
  // DefaultMultiGemmPlan splits 48 co-resident blocks across concurrency = 2
  // (24 blocks/matrix) whenever slices >= resident / 2.
  const auto multi_c4 = exl3::DefaultMultiGemmPlan(llmp::format::Codebook::kMcg, capacity, 4, 896,
                                                   4864, 4, exl3::Output::kF32);
  ASSERT_TRUE(multi_c4.has_value());
  EXPECT_EQ(multi_c4->shape, 3);
  EXPECT_EQ(multi_c4->blocks, 24);
  EXPECT_EQ(multi_c4->concurrency, 2);

  // On Blackwell (arch >= 120), Shapes 8 (32x16x128) and 9 (64x16x128) win
  // prefill (row_tiles=true) when they achieve 2 CTAs/SM (96 co-resident
  // blocks), while row_tiles=false and arch < 120 keep Shapes 1..7.
  exl3::PackedCapacity cap2 = capacity;
  for (auto& output : cap2.gemm) {
    for (auto& rate : output) {
      rate[7] = 96;
      rate[8] = 96;
    }
  }
  const auto p32 = exl3::DefaultGemmPlan(llmp::format::Codebook::kMul1, cap2, 32, 5376, 5376, 2,
                                         exl3::Output::kF16, false, true, true);
  ASSERT_TRUE(p32.has_value());
  EXPECT_EQ(p32->shape, 8);
  EXPECT_EQ(p32->blocks, 96);
  const auto p64 = exl3::DefaultGemmPlan(llmp::format::Codebook::kMul1, cap2, 64, 5376, 5376, 2,
                                         exl3::Output::kF16, false, true, true);
  ASSERT_TRUE(p64.has_value());
  EXPECT_EQ(p64->shape, 9);
  EXPECT_EQ(p64->blocks, 96);
  const auto p512 = exl3::DefaultGemmPlan(llmp::format::Codebook::kMul1, cap2, 512, 5376, 5376, 2,
                                          exl3::Output::kF16, false, true, true);
  ASSERT_TRUE(p512.has_value());
  EXPECT_EQ(p512->shape, 9);
  EXPECT_EQ(p512->blocks, 96);
  const auto p16 = exl3::DefaultGemmPlan(llmp::format::Codebook::kMul1, cap2, 16, 5376, 5376, 2,
                                         exl3::Output::kF16, false, true, true);
  ASSERT_TRUE(p16.has_value());
  EXPECT_LE(exl3::kTileM.at(static_cast<std::size_t>(p16->shape)), 16);
  exl3::PackedCapacity cap2_sm86 = cap2;
  cap2_sm86.arch = 86;
  const auto p512_sm86 = exl3::DefaultGemmPlan(llmp::format::Codebook::kMul1, cap2_sm86, 512, 5376,
                                               5376, 2, exl3::Output::kF16, false, true, true);
  ASSERT_TRUE(p512_sm86.has_value());
  EXPECT_EQ(p512_sm86->shape, 9);
  EXPECT_EQ(p512_sm86->blocks, 96);
  const auto p96_sm86 = exl3::DefaultGemmPlan(llmp::format::Codebook::kMul1, cap2_sm86, 96, 5376,
                                              5376, 2, exl3::Output::kF16, false, true, true);
  ASSERT_TRUE(p96_sm86.has_value());
  EXPECT_EQ(p96_sm86->shape, 6);
  const auto p512_sm86_narrow =
      exl3::DefaultGemmPlan(llmp::format::Codebook::kMul1, cap2_sm86, 512, 896, 4864, 2,
                            exl3::Output::kF16, false, true, true);
  ASSERT_TRUE(p512_sm86_narrow.has_value());
  EXPECT_EQ(p512_sm86_narrow->shape, 7);
  const auto p16_sm86 = exl3::DefaultGemmPlan(llmp::format::Codebook::kMul1, cap2_sm86, 16, 5376,
                                              5376, 2, exl3::Output::kF16, false, true, true);
  ASSERT_TRUE(p16_sm86.has_value());
  EXPECT_LE(exl3::kTileM.at(static_cast<std::size_t>(p16_sm86->shape)), 16);
  exl3::PackedCapacity cap2_sm80 = cap2;
  cap2_sm80.arch = 80;
  const auto p512_sm80 = exl3::DefaultGemmPlan(llmp::format::Codebook::kMul1, cap2_sm80, 512, 5376,
                                               5376, 2, exl3::Output::kF16, false, true, true);
  ASSERT_TRUE(p512_sm80.has_value());
  EXPECT_EQ(p512_sm80->shape, 9);
}

// The 16-row tile of a single product (D2f-1c, X3K2): the largest tile with
// at least 16 column tiles, the wider one on a tie; else the most column
// tiles, the larger tile on a tie. The multi-GEMM takes the same tile.
TEST(Exl3ValidateTest, DefaultPlanTakesTheLargestTileWithSixteenColumnTiles) {
  exl3::PackedCapacity capacity{.arch = 121, .sms = 48};
  for (auto& output : capacity.gemm)
    for (auto& rate : output) rate.fill(48);
  capacity.multi = capacity.gemm;
  const auto shape = [&](int k, int n, bool row_tiles = false, int rows = 1, int bits = 4,
                         bool half_bit = false) {
    const auto p = exl3::DefaultGemmPlan(llmp::format::Codebook::kMul1, capacity, rows, k, n, bits,
                                         exl3::Output::kF32, false, half_bit, row_tiles);
    EXPECT_TRUE(p.has_value()) << k << " " << n;
    return p ? p->shape : 0;
  };
  EXPECT_EQ(shape(6656, 4096), 3);                // 16x32x256 (16 columns) over 16x16x512 (8)
  EXPECT_EQ(shape(6656, 19968), 4);               // 4 bpw wide tie (n >= 12,288): 16x16x512
  EXPECT_EQ(shape(6656, 19968, false, 1, 5), 3);  // 5 bpw keeps more columns
  EXPECT_EQ(shape(19968, 6656), 3);
  // At 2-4 bpw the wider tile on the tie, where it keeps 24 column tiles.
  EXPECT_EQ(shape(6656, 19968, false, 1, 3), 4);
  EXPECT_EQ(shape(5120, 12288, false, 1, 2), 4);  // 24 column tiles of 512
  EXPECT_EQ(shape(5120, 12288, false, 16, 2), 4);
  EXPECT_EQ(shape(5120, 10240, false, 1, 3), 4);  // 3 bpw mul1 large decode: 16x16x512
  EXPECT_EQ(shape(5120, 8192, false, 1, 2), 3);
  EXPECT_EQ(shape(19968, 6656, false, 1, 3), 4);        // 3 bpw mul1 large decode: 16x16x512
  EXPECT_EQ(shape(5120, 6144, false, 1, 3), 3);         // mid-size 3 bpw mul1 keeps shape 3
  EXPECT_EQ(shape(5120, 12288, false, 1, 2, true), 4);  // 2.5 bpw wide tie: 16x16x512
  EXPECT_EQ(shape(5376, 262144, false, 1, 6), 4);       // 6 bpw wide vocab head: 16x16x512
  EXPECT_EQ(shape(5376, 21504, false, 1, 6), 3);        // 6 bpw mid-width keeps shape 3
  EXPECT_EQ(shape(6656, 202112), 2);                    // n not a multiple of 256
  EXPECT_EQ(shape(2816, 2048), 2);                      // 16x32x256 has 8 column tiles only
  EXPECT_EQ(shape(6656, 256), 2);                       // two column tiles at most: the larger tile
  EXPECT_EQ(shape(6656, 4096, true, 16), 3);
  EXPECT_EQ(shape(6656, 4096, false, 144), 3);
  EXPECT_EQ(shape(6656, 4096, true, 32), 5);
  const auto plan = exl3::DefaultGemmPlan(llmp::format::Codebook::kMul1, capacity, 1, 6656, 4096, 4,
                                          exl3::Output::kF32);
  ASSERT_TRUE(plan.has_value());
  EXPECT_EQ(plan->blocks, 48);
  const auto multi = exl3::DefaultMultiGemmPlan(llmp::format::Codebook::kMul1, capacity, 1, 6656,
                                                4096, 4, exl3::Output::kF32);
  ASSERT_TRUE(multi.has_value());
  EXPECT_EQ(multi->shape, 3);
  // Ampere (sm_86) shares the sm_80+ 16-row tile selection (measured on RTX 3080 Ti).
  exl3::PackedCapacity sm86 = capacity;
  sm86.arch = 86;
  const auto other = exl3::DefaultGemmPlan(llmp::format::Codebook::kMul1, sm86, 1, 6656, 4096, 4,
                                           exl3::Output::kF32);
  ASSERT_TRUE(other.has_value());
  EXPECT_EQ(other->shape, 3);
}

// The GB10 declines upstream's narrow GEMV past one co-resident wave and its
// wide GEMV at 2 bpw from k 5,120 (X3K2); other devices keep upstream's plans.
TEST(Exl3ValidateTest, DeviceDeclinesGemvWhereTheGb10MeasuredTheGemmFaster) {
  const exl3::GemvPlan narrow_one_wave{.config = 0, .blocks = 32};
  const exl3::GemvPlan narrow_waves{.config = 0, .blocks = 48};
  const exl3::GemvPlan wide{.config = 1, .blocks = 96};
  EXPECT_FALSE(exl3::DeviceDeclinesGemv(121, 4, 1, 5120, 1024, narrow_one_wave));
  EXPECT_FALSE(exl3::DeviceDeclinesGemv(121, 2, 1, 6656, 256, {.config = 0, .blocks = 8}));
  EXPECT_FALSE(exl3::DeviceDeclinesGemv(121, 4, 1, 1536, 1536, narrow_waves));  // 48 of 48
  EXPECT_TRUE(exl3::DeviceDeclinesGemv(121, 2, 1, 17408, 5120, narrow_waves));
  EXPECT_TRUE(exl3::DeviceDeclinesGemv(121, 4, 1, 896, 4864, narrow_waves));
  EXPECT_TRUE(exl3::DeviceDeclinesGemv(121, 4, 1, 4864, 896, {.config = 0, .blocks = 28}));
  EXPECT_FALSE(exl3::DeviceDeclinesGemv(121, 4, 1, 6656, 256, {.config = 0, .blocks = 8}));
  EXPECT_FALSE(exl3::DeviceDeclinesGemv(121, 4, 1, 896, 896, {.config = 0, .blocks = 28}));
  EXPECT_FALSE(exl3::DeviceDeclinesGemv(121, 4, 2, 896, 896, {.config = 0, .blocks = 28}));
  EXPECT_FALSE(exl3::DeviceDeclinesGemv(121, 4, 4, 896, 896, {.config = 0, .blocks = 28}));
  EXPECT_TRUE(exl3::DeviceDeclinesGemv(121, 4, 4, 4096, 896, {.config = 0, .blocks = 28}));
  EXPECT_FALSE(exl3::DeviceDeclinesGemv(86, 4, 4, 4096, 896, {.config = 0, .blocks = 28}));
  EXPECT_FALSE(exl3::DeviceDeclinesGemv(121, 4, 1, 896, 128, {.config = 0, .blocks = 4}));
  EXPECT_FALSE(exl3::DeviceDeclinesGemv(121, 4, 4, 896, 128, {.config = 0, .blocks = 4}));
  EXPECT_TRUE(exl3::DeviceDeclinesGemv(121, 2, 1, 5120, 17408, wide));
  EXPECT_FALSE(exl3::DeviceDeclinesGemv(121, 2, 1, 4096, 17408, wide));  // below the screened k
  EXPECT_FALSE(exl3::DeviceDeclinesGemv(121, 4, 1, 896, 151936, wide));
  EXPECT_TRUE(exl3::DeviceDeclinesGemv(121, 4, 1, 4096, 12288, wide));
  EXPECT_FALSE(exl3::DeviceDeclinesGemv(121, 4, 1, 4096, 8192, wide));
  EXPECT_FALSE(exl3::DeviceDeclinesGemv(121, 3, 1, 5120, 17408, wide));
  EXPECT_FALSE(exl3::DeviceDeclinesGemv(86, 2, 1, 17408, 5120, narrow_waves));
  EXPECT_FALSE(exl3::DeviceDeclinesGemv(90, 2, 1, 5120, 17408, wide));
  EXPECT_TRUE(exl3::DeviceDeclinesGemv(120, 2, 1, 5120, 17408, wide));

  // DeviceGemvPlan on GB10 admits single-wave wide GEMV (config 1) for 2/4 bpw
  // decode projections where n % 512 != 0 (so shape 4 cannot run).
  const auto down4 =
      exl3::DeviceGemvPlan(121, llmp::format::Codebook::kMul1, 4, 21504, 5376, 4, 48, 96);
  ASSERT_TRUE(down4.has_value());
  EXPECT_EQ(down4->config, 1);
  EXPECT_EQ(down4->blocks, 84);
  const auto down2 =
      exl3::DeviceGemvPlan(121, llmp::format::Codebook::kMul1, 1, 21504, 5376, 2, 48, 96);
  ASSERT_TRUE(down2.has_value());
  EXPECT_EQ(down2->config, 1);
  EXPECT_EQ(down2->blocks, 84);
  // 3 bpw keeps GEMM; 4 bpw mul1 large decode (5120..10240) takes wide GEMV; 2 bpw with n % 512 ==
  // 0 keeps GEMM; other arch keeps upstream.
  EXPECT_FALSE(exl3::DeviceGemvPlan(121, llmp::format::Codebook::kMul1, 4, 21504, 5376, 3, 48, 96)
                   .has_value());
  const auto down4_5120 =
      exl3::DeviceGemvPlan(121, llmp::format::Codebook::kMul1, 4, 21504, 5120, 4, 48, 96);
  ASSERT_TRUE(down4_5120.has_value());
  EXPECT_EQ(down4_5120->config, 1);
  EXPECT_EQ(down4_5120->blocks, 80);
  EXPECT_FALSE(exl3::DeviceGemvPlan(121, llmp::format::Codebook::kMul1, 4, 21504, 5120, 2, 48, 96)
                   .has_value());
  EXPECT_FALSE(exl3::DeviceGemvPlan(86, llmp::format::Codebook::kMul1, 4, 21504, 5376, 4, 48, 96)
                   .has_value());

  // Half-bit mul1 (1.5/2.5/3.5 bpw) on GB10 uses 0-SMEM wide GEMV for large widths (n >= 4096),
  // leaving smaller attention widths (n < 4096) for fused SiblingGemm.
  EXPECT_FALSE(exl3::DeviceGemvPlan(121, llmp::format::Codebook::kMul1, 1, 2816, 2816, 2, 96, 144,
                                    /*half_bit=*/true)
                   .has_value());
  const auto half_wide = exl3::DeviceGemvPlan(121, llmp::format::Codebook::kMul1, 1, 5376, 21504, 2,
                                              96, 144, /*half_bit=*/true);
  ASSERT_TRUE(half_wide.has_value());
  EXPECT_EQ(half_wide->config, 1);
  EXPECT_EQ(half_wide->blocks, 144);
  // 2/3 bpw M=1..2 decode with k in (4096, 16384] routes to wide GEMV on GB10.
  const auto low_k8k =
      exl3::DeviceGemvPlan(121, llmp::format::Codebook::kMul1, 1, 5120, 10240, 3, 48, 96);
  ASSERT_TRUE(low_k8k.has_value());
  EXPECT_EQ(low_k8k->config, 1);
  EXPECT_EQ(low_k8k->blocks, 96);
}

TEST(Exl3ValidateTest, GemmOperandsMustBeAlignedAndDisjoint) {
  const exl3::GemmPlan plan{.shape = 2, .blocks = 14};
  exl3::LinearOperands o = Packed(16, Output::kF32);
  EXPECT_TRUE(exl3::CheckGemm(o, plan, kCoresident, kLocks).has_value());
  o.y += 8;  // an F32 output is transformed in 16-byte vectors
  EXPECT_FALSE(exl3::CheckGemm(o, plan, kCoresident, kLocks).has_value());
  o = Packed(16);
  o.y += 8;  // an F16 output needs 8
  EXPECT_TRUE(exl3::CheckGemm(o, plan, kCoresident, kLocks).has_value());
  o = Packed(16);
  o.x += 4;
  EXPECT_FALSE(exl3::CheckGemm(o, plan, kCoresident, kLocks).has_value());
  o = Packed(16);
  o.a_had += 8;
  EXPECT_FALSE(exl3::CheckGemm(o, plan, kCoresident, kLocks).has_value());
  // The scratch over the input, the output over the weights, either over the
  // lock slots.
  o = Packed(16);
  o.a_had = o.x + 64;
  EXPECT_FALSE(exl3::CheckGemm(o, plan, kCoresident, kLocks).has_value());
  o = Packed(16);
  o.y = o.weights.trellis;
  EXPECT_FALSE(exl3::CheckGemm(o, plan, kCoresident, kLocks).has_value());
  o = Packed(16);
  o.y = kLocks + 1024;
  EXPECT_FALSE(exl3::CheckGemm(o, plan, kCoresident, kLocks).has_value());
  o = Packed(16);
  EXPECT_FALSE(exl3::CheckGemm(o, plan, kCoresident, 0).has_value());
  o = Packed(0);
  EXPECT_FALSE(exl3::CheckGemm(o, plan, kCoresident, kLocks).has_value());
  o = Packed(exl3::kMaxRows + 1);
  EXPECT_FALSE(exl3::CheckGemm(o, plan, kCoresident, kLocks).has_value());
  EXPECT_EQ(exl3::ScratchBytes(Packed(16)), 16ULL * 896 * 2);
}

TEST(Exl3ValidateTest, TheGemvTakesCompiledRatesUpToEightRows) {
  const exl3::GemvPlan plan{.config = 0, .blocks = 28};
  EXPECT_TRUE(exl3::CheckGemv(Packed(1), plan, 96, kLocks).has_value());
  EXPECT_TRUE(exl3::CheckGemv(Packed(8), plan, 96, kLocks).has_value());
  EXPECT_FALSE(exl3::CheckGemv(Packed(9), plan, 96, kLocks).has_value());
  exl3::LinearOperands o = Packed(1);
  for (const int bits : exl3::kGemvRates) {
    o.weights.bits = bits;
    EXPECT_TRUE(exl3::CheckGemv(o, plan, 96, kLocks));
  }
  o.weights.bits = 5;
  EXPECT_FALSE(exl3::CheckGemv(o, plan, 96, kLocks).has_value());
  EXPECT_FALSE(exl3::CheckGemv(Packed(1), {.config = 2, .blocks = 28}, 96, kLocks).has_value());
  // One block per 32 columns (narrow) or 64 (wide), at most.
  EXPECT_FALSE(exl3::CheckGemv(Packed(1), {.config = 0, .blocks = 29}, 96, kLocks).has_value());
  EXPECT_TRUE(exl3::CheckGemv(Packed(1), {.config = 1, .blocks = 14}, 96, kLocks).has_value());
  EXPECT_FALSE(exl3::CheckGemv(Packed(1), {.config = 1, .blocks = 15}, 96, kLocks).has_value());
  EXPECT_FALSE(exl3::CheckGemv(Packed(1), plan, 27, kLocks).has_value());
  EXPECT_EQ(exl3::GemvThreads(0), 512);
  EXPECT_EQ(exl3::GemvThreads(1), 256);
}

exl3::MultiLinearOperands GateUp(int m) {
  exl3::Weights gate{.trellis = 1 * kMiB,
                     .suh = 7 * kMiB,
                     .svh = 8 * kMiB,
                     .k = 896,
                     .n = 4864,
                     .bits = 4,
                     .codebook = llmp::format::Codebook::kMcg};
  exl3::Weights up = gate;
  up.trellis = 9 * kMiB;
  up.suh = 10 * kMiB;
  up.svh = (10 * kMiB) + 4096;
  return {.first = gate,
          .second = up,
          // Apart from up's trellis (9 MiB and 2 MiB on), which a table
          // must not overlap.
          .trellis_table = 15 * kMiB,
          .suh_table = (15 * kMiB) + 16,
          .svh_table = (15 * kMiB) + 32,
          .written = exl3::MultiGemmTables(gate, up),
          .x = 12 * kMiB,
          .a_had = 13 * kMiB,
          .y = 14 * kMiB,
          .output = Output::kF32,
          .m = m};
}

TEST(Exl3ValidateTest, MultiGemmPlansBoundTheWholeGrid) {
  const exl3::MultiGemmPlan plan{.shape = 3, .blocks = 24, .concurrency = 2};
  EXPECT_TRUE(exl3::CheckMultiGemm(GateUp(1), plan, kCoresident, kLocks).has_value());
  // 24 × 2 blocks must all be co-resident.
  EXPECT_FALSE(exl3::CheckMultiGemm(GateUp(1), plan, 47, kLocks).has_value());
  EXPECT_FALSE(exl3::CheckMultiGemm(GateUp(1), {.shape = 3, .blocks = 24, .concurrency = 3},
                                    kCoresident, kLocks)
                   .has_value());
  EXPECT_FALSE(exl3::CheckMultiGemm(GateUp(1), {.shape = 3, .blocks = 24, .concurrency = 0},
                                    kCoresident, kLocks)
                   .has_value());
  exl3::MultiLinearOperands o = GateUp(1);
  o.second.bits = 5;
  EXPECT_FALSE(exl3::CheckMultiGemm(o, plan, kCoresident, kLocks).has_value());
  o = GateUp(1);
  o.second.n = 896;
  EXPECT_FALSE(exl3::CheckMultiGemm(o, plan, kCoresident, kLocks).has_value());
  o = GateUp(1);
  o.suh_table += 4;
  EXPECT_FALSE(exl3::CheckMultiGemm(o, plan, kCoresident, kLocks).has_value());
  o = GateUp(1);
  o.y = o.trellis_table;
  EXPECT_FALSE(exl3::CheckMultiGemm(o, plan, kCoresident, kLocks).has_value());
  // The tables are written before the launch: apart from each other, the
  // input and both weights.
  o = GateUp(1);
  o.svh_table = o.suh_table + 8;
  EXPECT_FALSE(exl3::CheckMultiGemm(o, plan, kCoresident, kLocks).has_value());
  o = GateUp(1);
  o.trellis_table = o.x;
  EXPECT_FALSE(exl3::CheckMultiGemm(o, plan, kCoresident, kLocks).has_value());
  o = GateUp(1);
  o.suh_table = o.second.trellis + 1024;
  EXPECT_FALSE(exl3::CheckMultiGemm(o, plan, kCoresident, kLocks).has_value());
  // Two slabs of transformed input.
  EXPECT_EQ(exl3::ScratchBytes(GateUp(8)), 2ULL * 8 * 896 * 2);
}

// BP-P5: the kernel follows the addresses in its device tables, which no
// host check reads. A linear that moves after its tables were written, with
// its operands updated and its tables not, is refused before launch.
TEST(Exl3ValidateTest, MultiGemmRefusesTablesWrittenForOtherTensors) {
  const exl3::MultiGemmPlan plan{.shape = 3, .blocks = 24, .concurrency = 2};
  const exl3::MultiLinearOperands o = GateUp(1);
  EXPECT_EQ(o.written, (std::array<std::uint64_t, 6>{o.first.trellis, o.second.trellis, o.first.suh,
                                                     o.second.suh, o.first.svh, o.second.svh}));
  ASSERT_TRUE(exl3::CheckMultiGemm(o, plan, kCoresident, kLocks).has_value());
  for (std::size_t moved = 0; moved < 6; ++moved) {
    exl3::MultiLinearOperands relocated = o;
    exl3::Weights& w = moved % 2 == 0 ? relocated.first : relocated.second;
    std::uint64_t& address = [&]() -> std::uint64_t& {
      if (moved < 2) {
        return w.trellis;
      }
      return moved < 4 ? w.suh : w.svh;
    }();
    address += 20 * kMiB;
    EXPECT_EQ(FailedCode(exl3::CheckMultiGemm(relocated, plan, kCoresident, kLocks)),
              exl3::KernelError::kRejected)
        << moved;
    relocated.written = exl3::MultiGemmTables(relocated.first, relocated.second);
    EXPECT_TRUE(exl3::CheckMultiGemm(relocated, plan, kCoresident, kLocks).has_value()) << moved;
  }
  // Nor may the record name the linears in the other order.
  exl3::MultiLinearOperands swapped = o;
  swapped.written = exl3::MultiGemmTables(o.second, o.first);
  EXPECT_FALSE(exl3::CheckMultiGemm(swapped, plan, kCoresident, kLocks).has_value());
}

TEST(Exl3ValidateTest, ReconstructionTakesWholeColumnBlocks) {
  const exl3::ReconstructOperands whole{
      .weights = Q(), .w = 20 * kMiB, .column = 0, .columns = 896, .fused = false};
  EXPECT_TRUE(exl3::CheckReconstruct(whole).has_value());
  exl3::ReconstructOperands o = whole;
  o.column = 128;
  o.columns = 768;
  EXPECT_TRUE(exl3::CheckReconstruct(o).has_value());
  o.columns = 896;  // past the matrix
  EXPECT_FALSE(exl3::CheckReconstruct(o).has_value());
  o = whole;
  o.column = 64;
  o.columns = 128;
  EXPECT_FALSE(exl3::CheckReconstruct(o).has_value());
  o = whole;
  o.columns = 0;
  EXPECT_FALSE(exl3::CheckReconstruct(o).has_value());
  o = whole;
  o.w += 8;
  o.fused = true;
  EXPECT_FALSE(exl3::CheckReconstruct(o).has_value());
  o = whole;
  o.w = Q().trellis;
  EXPECT_FALSE(exl3::CheckReconstruct(o).has_value());
}

TEST(Exl3ValidateTest, HadamardsRunInPlaceOrDisjoint) {
  exl3::HadamardOperands o{.x = 20 * kMiB,
                           .y = 20 * kMiB,
                           .scale = 1 * kMiB,
                           .rows = 145,
                           .columns = 896,
                           .type = Output::kF32,
                           .input_scale = false};
  EXPECT_TRUE(exl3::CheckHadamard(o).has_value());
  o.y = o.x + 256;  // a partial overlap
  EXPECT_FALSE(exl3::CheckHadamard(o).has_value());
  o.y = 30 * kMiB;
  EXPECT_TRUE(exl3::CheckHadamard(o).has_value());
  o.y += 8;  // F32 rows go in 16-byte vectors
  EXPECT_FALSE(exl3::CheckHadamard(o).has_value());
  o.y = 30 * kMiB;
  o.input_scale = true;  // compiled for F16 only
  EXPECT_FALSE(exl3::CheckHadamard(o).has_value());
  o.type = Output::kF16;
  EXPECT_TRUE(exl3::CheckHadamard(o).has_value());
  o.columns = 900;
  EXPECT_FALSE(exl3::CheckHadamard(o).has_value());
}

TEST(Exl3ValidateTest, BiasAddsInPlaceOrDisjoint) {
  exl3::BiasOperands o{.x = 20 * kMiB, .bias = 1 * kMiB, .y = 20 * kMiB, .rows = 8, .columns = 128};
  EXPECT_TRUE(exl3::CheckBias(o).has_value());
  o.y = o.x + 2;
  EXPECT_FALSE(exl3::CheckBias(o).has_value());
  o.y = o.x;
  o.bias = o.x + 64;
  EXPECT_FALSE(exl3::CheckBias(o).has_value());
  o.bias = kMiB + 1;
  EXPECT_FALSE(exl3::CheckBias(o).has_value());
  // The packed path's bias must survive its product: apart from a_had and
  // the lock area, which the product writes.
  const exl3::LinearOperands packed = Packed(16);
  EXPECT_TRUE(exl3::CheckBiasApart(packed, 7 * kMiB, kLocks).has_value());
  EXPECT_FALSE(exl3::CheckBiasApart(packed, packed.a_had + 64, kLocks).has_value());
  EXPECT_FALSE(exl3::CheckBiasApart(packed, kLocks + 1024, kLocks).has_value());
}

TEST(Exl3ValidateTest, ReconstructionGemmsWriteColumnsOfAWiderOutput) {
  // lm_head's second slice: 32,768 columns of 151,936.
  exl3::ReconGemmOperands o{.w = 100 * kMiB,
                            .x = 200 * kMiB,
                            .y = (300 * kMiB) + (32768ULL * 2),
                            .m = 145,
                            .k = 896,
                            .n = 32768,
                            .ldc = 151936,
                            .output = Output::kF16};
  EXPECT_TRUE(exl3::CheckReconGemm(o).has_value());
  o.ldc = 32767;
  EXPECT_FALSE(exl3::CheckReconGemm(o).has_value());
  o.ldc = 151936;
  o.x += 8;  // the pinned algorithms assume 16-byte operands
  EXPECT_FALSE(exl3::CheckReconGemm(o).has_value());
  o.x = 200 * kMiB;
  o.w = o.y + 1024;
  EXPECT_FALSE(exl3::CheckReconGemm(o).has_value());
  // Leading dimensions that leave later rows off 16 bytes.
  o.w = 100 * kMiB;
  o.k = 900;
  EXPECT_FALSE(exl3::CheckReconGemm(o).has_value());
  o.k = 896;
  o.ldc = 151940;
  EXPECT_FALSE(exl3::CheckReconGemm(o).has_value());
  o.ldc = 151936;
  EXPECT_TRUE(exl3::CheckReconGemm(o).has_value());
  // A workspace needs its address and size, 256-byte alignment and no overlap.
  o.workspace = 500 * kMiB;
  EXPECT_FALSE(exl3::CheckReconGemm(o).has_value());
  o.workspace_bytes = exl3::kReconWorkspaceBytes;
  EXPECT_TRUE(exl3::CheckReconGemm(o).has_value());
  o.workspace += 16;
  EXPECT_FALSE(exl3::CheckReconGemm(o).has_value());
  o.workspace = o.w + 256;
  EXPECT_FALSE(exl3::CheckReconGemm(o).has_value());
}

TEST(Exl3ValidateTest, ReconstructionScratchOverlapsNothingItFeeds) {
  const exl3::ReconstructedOperands o{.weights = Q(),
                                      .x = 20 * kMiB,
                                      .xh = 30 * kMiB,
                                      .w = 40 * kMiB,
                                      .y = 50 * kMiB,
                                      .output = Output::kF32,
                                      .m = 145,
                                      .bias = 0};
  EXPECT_TRUE(exl3::CheckReconstructedScratch(o, false).has_value());
  exl3::ReconstructedOperands bad = o;
  bad.w = bad.xh + 1024;  // the weights would overwrite the transformed input
  EXPECT_FALSE(exl3::CheckReconstructedScratch(bad, false).has_value());
  bad = o;
  bad.w = bad.x;  // or, fused, the input the GEMM reads
  EXPECT_FALSE(exl3::CheckReconstructedScratch(bad, true).has_value());
  bad = o;
  bad.xh = bad.y;
  EXPECT_FALSE(exl3::CheckReconstructedScratch(bad, false).has_value());
  // Fused, xh is unused and may be anything.
  bad = o;
  bad.xh = bad.x;
  EXPECT_FALSE(exl3::CheckReconstructedScratch(bad, false).has_value());
  EXPECT_TRUE(exl3::CheckReconstructedScratch(bad, true).has_value());
  // Nothing written may hold the weights, which every slice reads, or the
  // bias, read last.
  bad = o;
  bad.y = bad.weights.trellis;
  EXPECT_FALSE(exl3::CheckReconstructedScratch(bad, false).has_value());
  bad = o;
  bad.xh = bad.weights.svh;
  EXPECT_FALSE(exl3::CheckReconstructedScratch(bad, false).has_value());
  bad = o;
  bad.bias = bad.w + 256;
  EXPECT_FALSE(exl3::CheckReconstructedScratch(bad, true).has_value());
  bad = o;
  bad.bias = 60 * kMiB;
  EXPECT_TRUE(exl3::CheckReconstructedScratch(bad, false).has_value());
  // The cuBLASLt workspace (D2f-1) is scratch too: apart from all of them.
  bad = o;
  bad.workspace = 200 * kMiB;
  EXPECT_TRUE(exl3::CheckReconstructedScratch(bad, false).has_value());
  for (const std::uint64_t inside : {o.x, o.xh, o.w, o.y}) {
    bad.workspace = inside + 256;
    EXPECT_FALSE(exl3::CheckReconstructedScratch(bad, false).has_value()) << inside;
  }
  bad.workspace = o.w - exl3::kReconWorkspaceBytes + 256;  // its tail reaches into w
  EXPECT_FALSE(exl3::CheckReconstructedScratch(bad, false).has_value());
}

TEST(Exl3ValidateTest, UpstreamPathsAndSlices) {
  EXPECT_EQ(exl3::UpstreamPath(1), exl3::LinearPath::kPacked);
  EXPECT_EQ(exl3::UpstreamPath(144), exl3::LinearPath::kPacked);
  EXPECT_EQ(exl3::UpstreamPath(145), exl3::LinearPath::kReconstruct);
  EXPECT_EQ(exl3::UpstreamPath(1023), exl3::LinearPath::kReconstruct);
  EXPECT_EQ(exl3::UpstreamPath(1024), exl3::LinearPath::kReconstructFused);
  EXPECT_EQ(exl3::ReconstructSlices(896), (std::vector<int>{896}));
  EXPECT_EQ(exl3::ReconstructSlices(32768), (std::vector<int>{32768}));
  EXPECT_EQ(exl3::ReconstructSlices(151936), (std::vector<int>{32768, 32768, 32768, 32768, 20864}));
  exl3::Weights head = Q();
  head.n = 151936;
  EXPECT_EQ(exl3::ReconstructScratchBytes(head), 896ULL * 32768 * 2);
  EXPECT_EQ(exl3::ReconstructScratchBytes(Q()), 896ULL * 896 * 2);
}

// The fused decode MoE's tile and launch choices come from the central
// probe's capabilities (MoeCoopChoicesFor over execution::FeaturesForArch),
// not upstream's architecture class. Every architecture the GPU-agnostic
// build targets, plus untested and hypothetical later ones, keeps the tile
// rule upstream's CC_BLACKWELL class gave it; PDL follows the capability, so
// GB10 and the sm_86 parts launch as before and only Hopper-class parts
// (PDL, no FP4 MMA) gain it.
TEST(Exl3ValidateTest, MoeCoopChoicesFollowQueriedCapabilities) {
  for (const std::uint32_t arch :
       {75U, 80U, 86U, 87U, 89U, 90U, 100U, 103U, 110U, 120U, 121U, 122U, 130U, 150U}) {
    const auto choices = exl3::MoeCoopChoicesFor(llmp::execution::FeaturesForArch(arch));
    const bool upstream_blackwell =
        exl3::UpstreamCcClass(llmp::execution::FeaturesForArch(arch)) == exl3::CcClass::kBlackwell;
    EXPECT_EQ(choices.narrow_short_k, upstream_blackwell) << "sm_" << arch;
    EXPECT_EQ(choices.pdl, arch >= 90U) << "sm_" << arch;
    if (arch < 90U || arch >= 100U) EXPECT_EQ(choices.pdl, upstream_blackwell) << "sm_" << arch;
  }
  // The two development devices exactly: GB10 (sm_121) narrow at short K with
  // PDL; the RTX 3080 Ti (sm_86) wide tiles without PDL.
  EXPECT_EQ(exl3::MoeCoopChoicesFor(llmp::execution::FeaturesForArch(121)),
            (exl3::MoeCoopChoices{.narrow_short_k = true, .pdl = true}));
  EXPECT_EQ(exl3::MoeCoopChoicesFor(llmp::execution::FeaturesForArch(86)),
            (exl3::MoeCoopChoices{.narrow_short_k = false, .pdl = false}));
  // A device reporting no features (an unknown provider) takes neither.
  EXPECT_EQ(exl3::MoeCoopChoicesFor(0U), exl3::MoeCoopChoices{});
}

TEST(Exl3ValidateTest, UpstreamGemvChoiceOnTheFixturesShapes) {
  const auto cc_class = [](std::uint32_t arch) {
    return exl3::UpstreamCcClass(llmp::execution::FeaturesForArch(arch));
  };
  EXPECT_EQ(cc_class(121), exl3::CcClass::kBlackwell);
  EXPECT_EQ(cc_class(90), exl3::CcClass::kHopper);
  EXPECT_EQ(cc_class(89), exl3::CcClass::kAda);
  EXPECT_EQ(cc_class(86), exl3::CcClass::kAmpere);
  EXPECT_EQ(cc_class(75), exl3::CcClass::kOld);
  EXPECT_EQ(exl3::UpstreamCcClass(0U), exl3::CcClass::kOld);  // an unknown provider's device
  // The queried features give every NVIDIA device the class upstream's
  // DevCtx::get_cc gives it from its major and minor version.
  const auto get_cc = [](int major, int minor) {
    if (major >= 10) return exl3::CcClass::kBlackwell;
    if (major >= 9) return exl3::CcClass::kHopper;
    if (major >= 8 && minor >= 9) return exl3::CcClass::kAda;
    if (major >= 8) return exl3::CcClass::kAmpere;
    return exl3::CcClass::kOld;
  };
  for (int major = 5; major <= 15; ++major) {
    for (int minor = 0; minor <= 9; ++minor) {
      EXPECT_EQ(cc_class(static_cast<std::uint32_t>((major * 10) + minor)), get_cc(major, minor))
          << "sm_" << major << minor;
    }
  }
  const auto bw = exl3::CcClass::kBlackwell;
  constexpr int kMcg = exl3::kCodebookMcg;
  // Qwen2.5-0.5B at 4 bits on 48 SMs with two narrow blocks per SM: every
  // projection fits one wave of narrow blocks.
  for (const auto& [k, n, blocks] : {std::tuple{896, 896, 28}, std::tuple{896, 128, 4},
                                     std::tuple{4864, 896, 28}, std::tuple{896, 4864, 96}}) {
    const auto plan = exl3::UpstreamGemvPlan(bw, 1, k, n, 4, kMcg, 96, 48);
    EXPECT_TRUE(plan.has_value()) << k << " × " << n;
    const exl3::GemvPlan chosen = plan.value_or(exl3::GemvPlan{.config = -1, .blocks = 0});
    EXPECT_EQ(chosen.config, 0);
    EXPECT_EQ(chosen.blocks, blocks);
  }
  // Other rates, more than eight rows, or no codebook at 4 bits: the GEMM.
  EXPECT_FALSE(exl3::UpstreamGemvPlan(bw, 1, 896, 896, 5, kMcg, 96, 48).has_value());
  EXPECT_FALSE(exl3::UpstreamGemvPlan(bw, 1, 896, 151936, 8, kMcg, 96, 48).has_value());
  EXPECT_FALSE(exl3::UpstreamGemvPlan(bw, 9, 896, 896, 4, kMcg, 96, 48).has_value());
  EXPECT_TRUE(exl3::UpstreamGemvPlan(bw, 8, 896, 896, 4, 0, 96, 48).has_value());
  EXPECT_FALSE(exl3::UpstreamGemvPlan(bw, 8, 896, 896, 3, 0, 96, 48).has_value());
  // exl3_gemv_cfg's other branches: past one wave, small k stays narrow;
  // large n with k up to 4,096 goes wide; big k and n keep the GEMM.
  EXPECT_EQ(exl3::UpstreamGemvConfig(bw, 1, 2048, 8192, 4, kMcg, 16), 0);
  EXPECT_EQ(exl3::UpstreamGemvConfig(bw, 1, 4096, 16384, 4, kMcg, 16), 1);
  EXPECT_EQ(exl3::UpstreamGemvConfig(bw, 1, 8192, 16384, 4, kMcg, 16), -1);
  EXPECT_EQ(exl3::UpstreamGemvConfig(bw, 1, 8192, 16384, 2, kMcg, 16), 1);
  EXPECT_EQ(exl3::UpstreamGemvConfig(bw, 1, 8192, 16384, 3, kMcg, 16), -1);
  EXPECT_EQ(exl3::UpstreamGemvConfig(exl3::CcClass::kAda, 1, 8192, 16384, 3, kMcg, 16), 1);
  EXPECT_EQ(exl3::UpstreamGemvConfig(exl3::CcClass::kAmpere, 1, 5120, 10240, 4, kMcg, 16), 1);
  EXPECT_EQ(exl3::UpstreamGemvConfig(bw, 1, 5120, 10240, 4, kMcg, 16), -1);
  // The wide grid is bounded by the wide kernel's co-resident blocks.
  const exl3::GemvPlan wide = exl3::UpstreamGemvPlan(bw, 1, 4096, 16384, 4, kMcg, 16, 40)
                                  .value_or(exl3::GemvPlan{.config = -1, .blocks = 0});
  EXPECT_EQ(wide.config, 1);
  EXPECT_EQ(wide.blocks, 40);
}

}  // namespace

namespace {
TEST(Exl3ReconstructionTuning, CompleteMatricesUseOnlyApprovedSlicesAndOutputTypes) {
  namespace exl3 = llmp::kernels::exl3;
  for (const int rows : {145, 1023, 1024}) {
    const auto head = exl3::ReconstructionAlgorithms(llmp::format::Codebook::kMcg, 121, 48, rows,
                                                     896, 151936, exl3::Output::kF16);
    ASSERT_TRUE(head.has_value()) << head.error();
    ASSERT_EQ(head->size(), 5U);
    for (std::size_t i = 0; i < head->size(); ++i) {
      EXPECT_EQ((*head)[i].m, rows);
      EXPECT_EQ((*head)[i].k, 896);
      EXPECT_EQ((*head)[i].n, i == 4 ? 20864 : 32768);
      EXPECT_EQ((*head)[i].ldc, 151936);
      EXPECT_EQ((*head)[i].output, exl3::Output::kF16);
    }
    EXPECT_FALSE(exl3::ReconstructionAlgorithms(llmp::format::Codebook::kMcg, 121, 48, rows, 896,
                                                151936, exl3::Output::kF32));
    // A pinned slice is not a pinned standalone matrix of that width.
    EXPECT_FALSE(exl3::ReconstructionAlgorithms(llmp::format::Codebook::kMcg, 121, 48, rows, 896,
                                                32768, exl3::Output::kF16));
    EXPECT_FALSE(exl3::ReconstructionAlgorithms(llmp::format::Codebook::kMcg, 121, 48, rows, 896,
                                                20864, exl3::Output::kF16));
    EXPECT_TRUE(exl3::ReconstructionAlgorithms(llmp::format::Codebook::kMcg, 121, 48, rows, 896,
                                               128, exl3::Output::kF16));
    EXPECT_FALSE(exl3::ReconstructionAlgorithms(llmp::format::Codebook::kMcg, 121, 48, rows, 896,
                                                128, exl3::Output::kF32));
    EXPECT_TRUE(exl3::ReconstructionAlgorithms(llmp::format::Codebook::kMcg, 121, 48, rows, 896,
                                               4864, exl3::Output::kF32));
    EXPECT_FALSE(exl3::ReconstructionAlgorithms(llmp::format::Codebook::kMcg, 121, 48, rows, 896,
                                                4864, exl3::Output::kF16));
  }
  EXPECT_FALSE(exl3::ReconstructionAlgorithms(llmp::format::Codebook::kMcg, 86, 48, 145, 896, 896,
                                              exl3::Output::kF32));
  EXPECT_FALSE(exl3::ReconstructionAlgorithms(llmp::format::Codebook::kMcg, 121, 48, 144, 896, 896,
                                              exl3::Output::kF32));
  EXPECT_FALSE(exl3::ReconstructionAlgorithms(llmp::format::Codebook::kMcg, 121, 48, 146, 896, 896,
                                              exl3::Output::kF32));
  EXPECT_FALSE(exl3::ReconstructionAlgorithms(llmp::format::Codebook::kMcg, 121, 48, 1025, 896, 896,
                                              exl3::Output::kF32));
  EXPECT_FALSE(exl3::ReconstructionAlgorithms(llmp::format::Codebook::kMcg, 121, 48, 145, 0, 896,
                                              exl3::Output::kF32));
  const auto pin = exl3::ReconstructionAlgorithms(llmp::format::Codebook::kMcg, 121, 48, 145, 896,
                                                  896, exl3::Output::kF32);
  ASSERT_TRUE(pin.has_value());
  EXPECT_EQ(pin->front().config, (std::array<std::uint64_t, 9>{67, 316, 1, 0, 0, 66, 35, 0, 0}));
}

// The frozen EXL3 tunings key on capabilities, not an architecture: upstream's
// Blackwell class from the queried features (block-scaled MMA) and the SM
// count the records were sized for. GB10 takes them and the RTX 3080 Ti
// (sm_86, 80 SMs) does not, as before; an untested device with the same
// capabilities inherits them, and one without falls to the generic default.
TEST(Exl3ReconstructionTuning, MeasuredTuningsFollowQueriedCapabilities) {
  namespace exl3 = llmp::kernels::exl3;
  EXPECT_TRUE(exl3::MeasuredTuningDevice(121, 48));    // GB10
  EXPECT_FALSE(exl3::MeasuredTuningDevice(86, 80));    // RTX 3080 Ti
  EXPECT_FALSE(exl3::MeasuredTuningDevice(89, 80));    // RTX 4080 SUPER
  EXPECT_FALSE(exl3::MeasuredTuningDevice(86, 48));    // no block-scaled MMA
  EXPECT_FALSE(exl3::MeasuredTuningDevice(90, 48));    // Hopper class
  EXPECT_FALSE(exl3::MeasuredTuningDevice(120, 170));  // another SM count
  EXPECT_TRUE(exl3::MeasuredTuningDevice(120, 48));    // same capabilities
  EXPECT_TRUE(exl3::MeasuredTuningDevice(130, 48));    // a later device
  EXPECT_TRUE(exl3::ReconstructionTuning(120, 170).empty());
  EXPECT_EQ(exl3::ReconstructionTuning(120, 48), exl3::ReconstructionTuning(121, 48));
  EXPECT_FALSE(exl3::ReconstructionAlgorithms(llmp::format::Codebook::kMcg, 121, 84, 145, 896, 896,
                                              exl3::Output::kF32));
  EXPECT_TRUE(
      exl3::ReconstructionPins(llmp::format::Codebook::kMcg, 145, 896, 896, exl3::Output::kF32));
}

TEST(Exl3ReconstructionTuning, PlannerFactsAreCompleteTypedAndOnTheApprovedPath) {
  namespace exl3 = llmp::kernels::exl3;
  const auto facts = exl3::ReconstructionTuning(121, 48);
  EXPECT_EQ(facts.size(), 18U);
  EXPECT_TRUE(exl3::ReconstructionTuning(86, 48).empty());
  for (const auto& fact : facts) {
    ASSERT_TRUE(fact.output_encoding.has_value());
    EXPECT_EQ(fact.implementation,
              fact.rows == 1024 ? "exl3.linear.reconstruct_fused" : "exl3.linear.reconstruct");
    EXPECT_TRUE(exl3::ReconstructionAlgorithms(
        llmp::format::Codebook::kMcg, 121, 48, static_cast<int>(fact.rows),
        static_cast<int>(fact.k), static_cast<int>(fact.n),
        *fact.output_encoding == llmp::format::Encoding::kF16 ? exl3::Output::kF16
                                                              : exl3::Output::kF32));
  }
}

TEST(Exl3ValidateTest, HalfBitWeightsAreRejectedFromIntegerRatePackedKernels) {
  // 1. Variant equality includes half_bit
  const exl3::Variant v_false{4, llmp::format::Codebook::kMcg, false};
  const exl3::Variant v_true{4, llmp::format::Codebook::kMcg, true};
  EXPECT_NE(v_false, v_true);
  EXPECT_EQ(v_true, v_true);

  // 2. RateCompiled and GemvRateCompiled admit fractional rates {1.5, 2.5, 3.5} for
  // Codebook::kMul1 (bits in {1, 2, 3} with half_bit == true) and reject all other
  // half_bit combinations.
  for (const auto cb : {llmp::format::Codebook::kMcg, llmp::format::Codebook::k3Inst,
                        llmp::format::Codebook::kMul1}) {
    for (const int bits : exl3::kCompiledRates) {
      if (cb == llmp::format::Codebook::kMul1 && bits >= 1 && bits <= 3) {
        EXPECT_TRUE(exl3::RateCompiled(cb, bits, true));
        EXPECT_TRUE(exl3::GemvRateCompiled(cb, bits, true));
      } else {
        EXPECT_FALSE(exl3::RateCompiled(cb, bits, true));
        EXPECT_FALSE(exl3::GemvRateCompiled(cb, bits, true));
      }
    }
  }

  // 3. TrellisBytes includes 16 bytes per tile when half_bit == true
  exl3::Weights w = Q();
  EXPECT_EQ(exl3::TrellisBytes(w),
            (896ULL / 16) * (896ULL / 16) * (32ULL * static_cast<std::uint64_t>(w.bits)));
  w.half_bit = true;
  EXPECT_EQ(exl3::TrellisBytes(w),
            (896ULL / 16) * (896ULL / 16) * (32ULL * static_cast<std::uint64_t>(w.bits) + 16ULL));

  // 4. CheckWeights accepts half_bit weights for Codebook::kMul1 with bits in {1, 2, 3} and
  // rejects bits >= 4 or non-kMul1 with half_bit == true.
  EXPECT_FALSE(exl3::CheckWeights(w).has_value());  // w.bits == 4 with half_bit == true
  w.bits = 8;
  EXPECT_FALSE(exl3::CheckWeights(w).has_value());
  for (const int frac_bits : {1, 2, 3}) {
    exl3::Weights wf = Q();
    wf.codebook = llmp::format::Codebook::kMul1;
    wf.bits = frac_bits;
    wf.half_bit = true;
    EXPECT_TRUE(exl3::CheckWeights(wf).has_value());
  }

  // 5. Gemv accepts compiled fractional rate 2.5 kMul1 and rejects uncompiled fractional rates
  exl3::LinearOperands o_gemv = Packed(1);
  o_gemv.weights.codebook = llmp::format::Codebook::kMul1;
  o_gemv.weights.bits = 2;
  o_gemv.weights.half_bit = true;
  const exl3::GemvPlan gemv_plan{.config = 0, .blocks = 28};
  EXPECT_TRUE(exl3::CheckGemv(o_gemv, gemv_plan, 96, kLocks).has_value());
  o_gemv.weights.bits = 4;
  EXPECT_FALSE(exl3::CheckGemv(o_gemv, gemv_plan, 96, kLocks).has_value());
  o_gemv.weights.bits = 2;
  o_gemv.weights.codebook = llmp::format::Codebook::kMcg;
  EXPECT_FALSE(exl3::CheckGemv(o_gemv, gemv_plan, 96, kLocks).has_value());

  // 6. Gemm accepts compiled fractional rate 2.5 kMul1 and rejects uncompiled fractional rates
  exl3::LinearOperands o_gemm = Packed(16);
  o_gemm.weights.codebook = llmp::format::Codebook::kMul1;
  o_gemm.weights.bits = 2;
  o_gemm.weights.half_bit = true;
  const exl3::GemmPlan gemm_plan{.shape = 2, .blocks = 14};
  EXPECT_TRUE(exl3::CheckGemm(o_gemm, gemm_plan, kCoresident, kLocks).has_value());
  o_gemm.weights.bits = 4;
  EXPECT_FALSE(exl3::CheckGemm(o_gemm, gemm_plan, kCoresident, kLocks).has_value());

  // 7. MultiGemm rejects half_bit mismatches and accepts matching compiled fractional rates
  const exl3::MultiGemmPlan multi_plan{.shape = 3, .blocks = 24, .concurrency = 2};
  exl3::MultiLinearOperands o_multi = GateUp(1);
  o_multi.first.codebook = llmp::format::Codebook::kMul1;
  o_multi.first.bits = 2;
  o_multi.first.half_bit = true;
  o_multi.second.codebook = llmp::format::Codebook::kMul1;
  o_multi.second.bits = 2;
  o_multi.second.half_bit = false;
  EXPECT_FALSE(exl3::CheckMultiGemm(o_multi, multi_plan, kCoresident, kLocks).has_value());
  o_multi.second.half_bit = true;
  EXPECT_TRUE(exl3::CheckMultiGemm(o_multi, multi_plan, kCoresident, kLocks).has_value());
}

// A routed weight read from an expert slab: each expert's trellis, suh and
// svh side by side at one pitch (Gemma 4 26B-A4B's EXL3 experts). Their
// spans interleave, but no two experts' parts overlap; a part moved into
// its neighbour's range does.
TEST(Exl3ValidateTest, RoutedPartsInterleavedAtOnePitchAreDisjoint) {
  exl3::Weights w = Q();
  w.k = w.n = 1024;                                        // every tile shape divides it
  const std::uint64_t trellis = 1024ULL * 1024ULL / 2ULL;  // 4 bits a weight
  const std::uint64_t pitch = trellis + (2ULL * 2048ULL);
  const std::uint64_t base = 64 * kMiB;
  w.trellis = base;
  w.suh = base + trellis;
  w.svh = base + trellis + 2048;
  exl3::RoutedLinearOperands o{.weights = w,
                               .trellis_pitch = pitch,
                               .suh_pitch = pitch,
                               .svh_pitch = pitch,
                               .experts = 4,
                               .ids = 4 * kMiB,
                               .used = 2,
                               .tokens = 1,
                               .x = 5 * kMiB,
                               .x_lanes = 1,
                               .trellis_table = 8 * kMiB,
                               .suh_table = 9 * kMiB,
                               .svh_table = 10 * kMiB,
                               .a_had = 6 * kMiB,
                               .y = 7 * kMiB};
  const exl3::MultiGemmPlan plan{.shape = 3, .blocks = 24, .concurrency = 2};
  const auto ok = exl3::CheckRoutedGemm(o, plan, kCoresident, kLocks);
  ASSERT_TRUE(ok.has_value()) << Failed(ok).value_or(exl3::KernelFailure{}).detail;
  // suh shifted 16 bytes back runs into the trellis it follows.
  auto into = o;
  into.weights.suh -= 16;
  const auto overlapped = exl3::CheckRoutedGemm(into, plan, kCoresident, kLocks);
  const auto into_detail = Failed(overlapped).value_or(exl3::KernelFailure{}).detail;
  EXPECT_NE(into_detail.find("overlaps"), std::string::npos) << into_detail;
  // svh past the pitch's end runs into the next expert's trellis.
  auto past = o;
  past.weights.svh += 16;
  const auto wrapped = exl3::CheckRoutedGemm(past, plan, kCoresident, kLocks);
  const auto past_detail = Failed(wrapped).value_or(exl3::KernelFailure{}).detail;
  EXPECT_NE(past_detail.find("overlaps"), std::string::npos) << past_detail;
  // Separate arrays that share a pitch (suh and svh, both 2 KiB a expert,
  // packed back to back in their own allocations) do not interleave: their
  // spans decide, whatever their bases are modulo the pitch.
  auto separate = o;
  separate.suh_pitch = separate.svh_pitch = 2048;
  separate.weights.suh = 96 * kMiB;
  separate.weights.svh = 97 * kMiB;
  const auto apart = exl3::CheckRoutedGemm(separate, plan, kCoresident, kLocks);
  EXPECT_TRUE(apart.has_value()) << Failed(apart).value_or(exl3::KernelFailure{}).detail;
}

// Gemma 4 26B-A4B's routed experts (W 2816, F 768, top-8 of 128 at 4 bits)
// in one slab a expert: gate, up and down's trellis, suh and svh at one
// pitch. The fused MoE's operands pass; a part run into its neighbour, an
// expert span that overflows, and scratch or y over an operand are refused.
TEST(Exl3ValidateTest, MoeCoopPartsSpansAndScratchAreChecked) {
  constexpr std::uint64_t kW = 2816, kF = 768, kE = 128;
  const std::uint64_t trellis = kW * kF / 2;  // 4 bits a weight
  // gate: trellis, suh [W], svh [F]; up the same; down: trellis, suh [F], svh [W].
  std::array<std::uint64_t, 9> offsets{};
  std::array<std::uint64_t, 9> sizes{trellis, 2 * kW,  2 * kF, trellis, 2 * kW,
                                     2 * kF,  trellis, 2 * kF, 2 * kW};
  std::uint64_t at = 0;
  for (std::size_t i = 0; i < offsets.size(); ++i) {
    offsets[i] = at;
    at += sizes[i];
  }
  const std::uint64_t pitch = (at + 255) / 256 * 256;
  const std::uint64_t base = 1ULL << 32;
  exl3::MoeCoopOperands o;
  for (std::size_t j = 0; j < 3; ++j) {
    o.trellis[j] = base + offsets[3 * j];
    o.suh[j] = base + offsets[3 * j + 1];
    o.svh[j] = base + offsets[3 * j + 2];
    o.trellis_pitch[j] = o.suh_pitch[j] = o.svh_pitch[j] = pitch;
  }
  o.experts = static_cast<int>(kE);
  o.codebook = llmp::format::Codebook::kMcg;
  o.bits_gu = o.bits_d = 4;
  o.width = static_cast<int>(kW);
  o.hidden = static_cast<int>(kF);
  o.used = 8;
  o.tokens = 8;
  o.x = 4 * kMiB;
  o.x_is_f32 = true;
  o.ids = 5 * kMiB;
  o.ids_stride = 32;
  o.weights = 6 * kMiB;
  o.weights_stride = 32;
  o.scale = 7 * kMiB;
  o.y = 8 * kMiB;
  std::uint64_t scratch = 16 * kMiB;
  for (auto* piece : {&o.tables, &o.sel, &o.rw, &o.x_half, &o.had_g, &o.had_u, &o.gu_g, &o.gu_u,
                      &o.act_out, &o.d_out, &o.ctr}) {
    *piece = scratch;
    scratch += 1 * kMiB;
  }
  o.ctr_bytes = 4096;
  o.slots_max = 64;
  const auto ok = exl3::CheckMoeCoop(o);
  ASSERT_TRUE(ok.has_value()) << Failed(ok).value_or(exl3::KernelFailure{}).detail;
  const auto refused = [](const exl3::MoeCoopOperands& bad, std::string_view what) {
    const auto checked = exl3::CheckMoeCoop(bad);
    ASSERT_FALSE(checked.has_value()) << "accepted: " << what;
    const auto detail = Failed(checked).value_or(exl3::KernelFailure{}).detail;
    EXPECT_NE(detail.find(what), std::string::npos) << detail;
  };
  // The up trellis 16 bytes back runs into the gate svh before it.
  auto into = o;
  into.trellis[1] -= 16;
  refused(into, "overlaps");
  // The down svh past the pitch's end runs into the next expert's gate trellis.
  auto past = o;
  past.svh[2] += pitch - offsets[8] - sizes[8] + 16;
  refused(past, "overlaps");
  // A pitch of 2^58 overflows the 128-expert span.
  auto huge = o;
  huge.trellis_pitch[0] = 1ULL << 58;
  refused(huge, "overflows");
  // A span just under 2^64 from a base of 2^32 wraps the address space.
  auto wraps = o;
  wraps.trellis_pitch[0] = ((~0ULL - (1ULL << 31) - trellis) / 127) & ~15ULL;
  refused(wraps, "wraps");
  // Scratch over the input, over an expert weight, and y over the weights.
  auto over_x = o;
  over_x.gu_u = o.x;
  refused(over_x, "overlaps x");
  auto over_weight = o;
  over_weight.d_out = base + pitch * 3;
  refused(over_weight, "overlaps the gate trellis");
  auto y_over = o;
  y_over.y = o.weights;
  refused(y_over, "overlaps the routing weights");
  // Two scratch pieces over one another.
  auto shared = o;
  shared.had_u = o.had_g + 64;
  refused(shared, "had_g overlaps had_u");
  // No counters.
  auto no_counters = o;
  no_counters.ctr_bytes = 0;
  refused(no_counters, "counters");
  // Upstream's launch refuses widths and expert widths not in 128-wide blocks.
  auto narrow = o;
  narrow.hidden = 704;
  refused(narrow, "multiples of 128");
  auto odd_width = o;
  odd_width.width = 2816 + 64;
  refused(odd_width, "multiples of 128");
  // kSwiGluClamp (act = 6) requires a positive finite limit; SiLU (act = 0) rejects a limit.
  auto clamp_ok = o;
  clamp_ok.act = 6;
  clamp_ok.act_limit = 10.0F;
  const auto clamp_checked = exl3::CheckMoeCoop(clamp_ok);
  EXPECT_TRUE(clamp_checked.has_value())
      << Failed(clamp_checked).value_or(exl3::KernelFailure{}).detail;
  auto clamp_zero = clamp_ok;
  clamp_zero.act_limit = 0.0F;
  refused(clamp_zero, "activation limit");
  auto clamp_neg = clamp_ok;
  clamp_neg.act_limit = -2.0F;
  refused(clamp_neg, "activation limit");
  auto clamp_nan = clamp_ok;
  clamp_nan.act_limit = std::numeric_limits<float>::quiet_NaN();
  refused(clamp_nan, "activation limit");
  auto clamp_inf = clamp_ok;
  clamp_inf.act_limit = std::numeric_limits<float>::infinity();
  refused(clamp_inf, "activation limit");
  auto silu_with_limit = o;
  silu_with_limit.act = 0;
  silu_with_limit.act_limit = 10.0F;
  refused(silu_with_limit, "activation limit");
}

// The routed pair bound is the int-indexed rows × k and rows × n of the
// products, not a count cap: 16,777,215 pairs of 128-wide linears fit, one
// more pair, or a width that carries pairs × k or pairs × n past INT32_MAX,
// is refused before anything is queued.
TEST(Exl3ValidateTest, RoutedPairsAtTheBoundAreAcceptedAndPastItRefused) {
  constexpr std::uint64_t kTiB = 1ULL << 40;
  auto routed = [](int k, int n, int tokens) {
    exl3::Weights w = Q();
    w.k = k;
    w.n = n;
    w.trellis = 1 * kTiB;
    w.suh = 2 * kTiB;
    w.svh = 3 * kTiB;
    return exl3::RoutedLinearOperands{.weights = w,
                                      .experts = 1,
                                      .ids = 4 * kTiB,
                                      .ids_stride = sizeof(std::int32_t),
                                      .used = 1,
                                      .tokens = tokens,
                                      .x = 5 * kTiB,
                                      .x_lanes = 1,
                                      .x_prepared = 11 * kTiB,
                                      .trellis_table = 6 * kTiB,
                                      .suh_table = 7 * kTiB,
                                      .svh_table = 8 * kTiB,
                                      .a_had = 9 * kTiB,
                                      .y = 10 * kTiB};
  };
  const exl3::MultiGemmPlan plan{.shape = 1, .blocks = 8, .concurrency = 2};
  ASSERT_EQ(exl3::kMaxRoutedPairs, 16777215);
  const auto at =
      exl3::CheckRoutedGemm(routed(128, 128, exl3::kMaxRoutedPairs), plan, kCoresident, kLocks);
  EXPECT_TRUE(at.has_value()) << Failed(at).value_or(exl3::KernelFailure{}).detail;
  const auto past =
      exl3::CheckRoutedGemm(routed(128, 128, exl3::kMaxRoutedPairs + 1), plan, kCoresident, kLocks);
  EXPECT_NE(Failed(past).value_or(exl3::KernelFailure{}).detail.find("at most"), std::string::npos);
  // 8,388,608 pairs of 256: pairs × k is 2^31, past INT32_MAX.
  const auto past_k = exl3::CheckRoutedGemm(routed(256, 128, 8388608), plan, kCoresident, kLocks);
  EXPECT_NE(Failed(past_k).value_or(exl3::KernelFailure{}).detail.find("overflow"),
            std::string::npos);
  const auto past_n = exl3::CheckRoutedGemm(routed(128, 256, 8388608), plan, kCoresident, kLocks);
  EXPECT_NE(Failed(past_n).value_or(exl3::KernelFailure{}).detail.find("overflow"),
            std::string::npos);
  // One pair fewer than 2^31 / 256 passes the same shape.
  const auto under = exl3::CheckRoutedGemm(routed(256, 128, 8388607), plan, kCoresident, kLocks);
  EXPECT_TRUE(under.has_value()) << Failed(under).value_or(exl3::KernelFailure{}).detail;
}

TEST(Exl3ValidateTest, SiblingPlanCoversRepresentativeQkvAndGateUpShapes) {
  exl3::PackedCapacity capacity{.arch = 121, .sms = 48};
  for (auto& output : capacity.gemm)
    for (auto& rate : output) rate.fill(48);
  capacity.multi = capacity.gemm;

  // Gemma 4 31B sliding QKV: 8192 + 2048 + 2048 -> 6 balanced slices of 2048, 8 blocks/slice.
  const std::array<int, 3> g31_qkv{8192, 2048, 2048};
  const auto p_g31 = exl3::DefaultSiblingPlan(llmp::format::Codebook::k3Inst, capacity, 4, 5376,
                                              g31_qkv, 3, Output::kF32);
  ASSERT_TRUE(p_g31.has_value()) << p_g31.error();
  EXPECT_EQ(p_g31->shape, 4);
  EXPECT_EQ(p_g31->slices, 6);
  EXPECT_EQ(p_g31->blocks, 8);
  EXPECT_EQ(p_g31->slice_count[0], 4);
  EXPECT_EQ(p_g31->slice_count[1], 1);
  EXPECT_EQ(p_g31->slice_count[2], 1);

  // MiMo SWA QKV: 8192 + 1024 + 1024 -> 10 balanced slices of 1024, 4 blocks/slice.
  const std::array<int, 3> mimo_swa{8192, 1024, 1024};
  const auto p_mimo = exl3::DefaultSiblingPlan(llmp::format::Codebook::k3Inst, capacity, 4, 4096,
                                               mimo_swa, 3, Output::kF32);
  ASSERT_TRUE(p_mimo.has_value()) << p_mimo.error();
  EXPECT_EQ(p_mimo->slices, 10);
  EXPECT_EQ(p_mimo->blocks, 4);

  // Shared MLP gate+up: 2176 + 2176 -> 2 slices, 24 blocks per slice (48 blocks).
  const std::array<int, 2> shared_mlp{2176, 2176};
  const auto p_mlp = exl3::DefaultSiblingPlan(llmp::format::Codebook::kMcg, capacity, 4, 2816,
                                              shared_mlp, 3, Output::kF32);
  ASSERT_TRUE(p_mlp.has_value()) << p_mlp.error();
  // Sibling fusion lifts to M = 32 (C4 parallel block verify) and rejects M = 33.
  const auto p_mlp32 = exl3::DefaultSiblingPlan(llmp::format::Codebook::kMul1, capacity, 32, 4096,
                                                mimo_swa, 5, Output::kF16);
  ASSERT_TRUE(p_mlp32.has_value()) << p_mlp32.error();
  const auto p_mlp33 = exl3::DefaultSiblingPlan(llmp::format::Codebook::kMul1, capacity, 33, 4096,
                                                mimo_swa, 5, Output::kF16);
  EXPECT_FALSE(p_mlp33.has_value());
  EXPECT_EQ(p_mlp->slices, 2);
  EXPECT_EQ(p_mlp->blocks, 24);

  // Narrow 8-bit shared expert pair (512 + 512): Shape 2 (4 col tiles) beats
  // Shape 4 (1 col tile with 24-way split-K lock serialization).
  const std::array<int, 2> shexp_512{512, 512};
  const auto p_shexp = exl3::DefaultSiblingPlan(llmp::format::Codebook::kMul1, capacity, 1, 2048,
                                                shexp_512, 8, Output::kF32);
  ASSERT_TRUE(p_shexp.has_value()) << p_shexp.error();
  EXPECT_EQ(p_shexp->shape, 2);
  EXPECT_EQ(p_shexp->slices, 2);
  EXPECT_EQ(p_shexp->blocks, 24);

  // Unequal 8-bit GDN gate+qkv (4096 + 8192 -> 3 slices of 4096, 16 blocks/slice):
  // Shape 3 (16 col tiles = 1 block/col, zero split-K) beats Shape 4 (8 col tiles).
  const std::array<int, 2> gdn_gqkv{4096, 8192};
  const auto p_gdn = exl3::DefaultSiblingPlan(llmp::format::Codebook::kMul1, capacity, 1, 2048,
                                              gdn_gqkv, 8, Output::kF32);
  ASSERT_TRUE(p_gdn.has_value()) << p_gdn.error();
  EXPECT_EQ(p_gdn->shape, 3);
  EXPECT_EQ(p_gdn->slices, 3);
  EXPECT_EQ(p_gdn->blocks, 16);

  // Wide 5-bit vocab head (n >= 65536) selects Shape 4 on area tie.
  const auto p_lmhead = exl3::DefaultGemmPlan(llmp::format::Codebook::kMul1, capacity, 1, 2048,
                                              248320, 5, Output::kF16);
  ASSERT_TRUE(p_lmhead.has_value()) << p_lmhead.error();
  EXPECT_EQ(p_lmhead->shape, 4);
  EXPECT_EQ(p_lmhead->blocks, 48);

  // Narrow 8-bit decode GEMMs on kHwFp4 cap split-K blocks per column tile when col_tiles < 16.
  const auto p_narrow = exl3::DefaultGemmPlan(llmp::format::Codebook::kMul1, capacity, 1, 4096,
                                              2048, 8, Output::kF32);
  ASSERT_TRUE(p_narrow.has_value()) << p_narrow.error();
  EXPECT_EQ(p_narrow->shape, 2);
  EXPECT_EQ(p_narrow->blocks, 48);
  const auto p_tiny =
      exl3::DefaultGemmPlan(llmp::format::Codebook::kMul1, capacity, 1, 2048, 512, 8, Output::kF32);
  ASSERT_TRUE(p_tiny.has_value()) << p_tiny.error();
  EXPECT_EQ(p_tiny->shape, 2);
  EXPECT_EQ(p_tiny->blocks, 16);
}

TEST(Exl3ValidateTest, CheckSiblingGemmValidatesOperandsAndRejectsInvalid) {
  exl3::PackedCapacity capacity{.arch = 121, .sms = 48};
  for (auto& output : capacity.gemm)
    for (auto& rate : output) rate.fill(48);
  capacity.multi = capacity.gemm;

  auto make_sibling = []() {
    exl3::SiblingLinearOperands o{};
    o.count = 3;
    o.x = 10 * kMiB;
    o.a_had = 11 * kMiB;
    o.tables = 12 * kMiB;
    o.output = Output::kF32;
    o.m = 4;
    const std::array<int, 3> ns{8192, 2048, 2048};
    for (std::size_t i = 0; i < 3; ++i) {
      o.weights[i] = exl3::Weights{.trellis = (20ULL + (i * 10ULL)) * kMiB,
                                   .suh = (21ULL + (i * 10ULL)) * kMiB,
                                   .svh = (22ULL + (i * 10ULL)) * kMiB,
                                   .k = 5376,
                                   .n = ns[i],
                                   .bits = 3,
                                   .codebook = llmp::format::Codebook::k3Inst};
      o.y[i] = (60ULL + (i * 10ULL)) * kMiB;
    }
    return o;
  };
  const auto o = make_sibling();
  const std::array<int, 3> ns{8192, 2048, 2048};
  const auto plan = exl3::DefaultSiblingPlan(llmp::format::Codebook::k3Inst, capacity, 4, 5376, ns,
                                             3, Output::kF32);
  ASSERT_TRUE(plan.has_value());
  EXPECT_TRUE(exl3::CheckSiblingGemm(o, *plan, kCoresident, kLocks).has_value());

  // Mismatched k between siblings is refused.
  auto bad_k = o;
  bad_k.weights[1].k = 4096;
  EXPECT_FALSE(exl3::CheckSiblingGemm(bad_k, *plan, kCoresident, kLocks).has_value());

  // Overlapping outputs are refused.
  auto bad_y = o;
  bad_y.y[2] = bad_y.y[1];
  EXPECT_FALSE(exl3::CheckSiblingGemm(bad_y, *plan, kCoresident, kLocks).has_value());

  // Unaligned tables buffer is refused.
  auto bad_tables = o;
  bad_tables.tables += 4;
  EXPECT_FALSE(exl3::CheckSiblingGemm(bad_tables, *plan, kCoresident, kLocks).has_value());
}

TEST(Exl3ValidateTest, DefaultMultiGemmPlanMatchesCappedTile16Concurrency) {
  exl3::PackedCapacity capacity{.arch = 121, .sms = 48};
  for (auto& output : capacity.gemm)
    for (auto& rate : output) rate.fill(96);
  capacity.multi = capacity.gemm;
  // With k=1024, n=128 on shape 2 (tile 16x32x128): slices = 32, which lies in
  // [sms / 2, counts / 2) = [24, 48). DefaultGemmPlan caps 16-row decode tiles
  // at 1 CTA/SM (max_resident = 48) and picks concurrency = 2, blocks = 24;
  // DefaultMultiGemmPlan must agree on concurrency = 2.
  const auto p = exl3::DefaultMultiGemmPlan(llmp::format::Codebook::kMcg, capacity, 1, 1024, 128, 4,
                                            exl3::Output::kF16, false, false);
  ASSERT_TRUE(p.has_value()) << p.error();
  EXPECT_EQ(exl3::kTileM.at(static_cast<std::size_t>(p->shape)), 16);
  EXPECT_EQ(p->concurrency, 2);
  EXPECT_EQ(p->blocks, 24);
}

TEST(Exl3ValidateTest, MoeFusedPromptScratchValidatesCompletenessAndCap) {
  exl3::MoeFusedOperands o{};
  o.codebook = llmp::format::Codebook::kMul1;
  o.bits_gu = 2;
  o.half_gu = true;
  o.bits_d = 2;
  o.half_d = true;
  o.experts = 8;
  o.used = 4;
  o.tokens = 64;
  o.width = 512;
  o.hidden = 256;
  o.groups = 1;
  o.rows_max = exl3::kMoeFusedRows;
  const auto w = static_cast<std::uint64_t>(o.width);
  const auto f = static_cast<std::uint64_t>(o.hidden);
  const auto e = static_cast<std::uint64_t>(o.experts);
  const auto t = static_cast<std::uint64_t>(o.tokens);
  const auto u = static_cast<std::uint64_t>(o.used);
  std::uint64_t cursor = 1ULL << 30;
  auto take = [&](std::uint64_t bytes) {
    const auto p = cursor;
    cursor += ((bytes + 255ULL) / 256ULL) * 256ULL;
    return p;
  };
  for (int i = 0; i < 3; ++i) {
    const std::uint64_t k = i < 2 ? w : f;
    const std::uint64_t n = i < 2 ? f : w;
    o.trellis_pitch[i] = k * n;
    o.trellis[i] = take(e * o.trellis_pitch[i]);
    o.suh_pitch[i] = k * 2ULL;
    o.suh[i] = take(e * o.suh_pitch[i]);
    o.svh_pitch[i] = n * 2ULL;
    o.svh[i] = take(e * o.svh_pitch[i]);
  }
  o.x = take(t * w * 2ULL);
  o.ids_stride = u * 4ULL;
  o.ids = take(t * o.ids_stride);
  o.weights_stride = u * 4ULL;
  o.weights = take(t * o.weights_stride);
  o.y = take(t * w * 4ULL);
  const std::uint64_t a = u * t;
  const std::uint64_t temp =
      static_cast<std::uint64_t>(o.groups) * static_cast<std::uint64_t>(o.rows_max);
  o.tables = take(9ULL * e * 8ULL);
  o.count = take((e + 1ULL) * 8ULL);
  o.slot_base = take(e * 8ULL);
  o.token_sorted = take(a * 8ULL);
  o.weight_sorted = take(a * 2ULL);
  o.slot_of = take(a * 4ULL);
  o.state_g = take(temp * w * 2ULL);
  o.state_u = take(temp * w * 2ULL);
  o.interm_g = take(temp * f * 2ULL);
  o.interm_u = take(temp * f * 2ULL);
  o.slots = take(a * w * 2ULL);

  EXPECT_TRUE(exl3::CheckMoeFused(o, kLocks).has_value());

  auto partial = o;
  partial.prompt_xgu = take(a * 2ULL * w * 2ULL);
  EXPECT_FALSE(exl3::CheckMoeFused(partial, kLocks).has_value());

  auto complete = partial;
  complete.prompt_item_cap = exl3::MoeFusedPromptItemCap(o.tokens, o.used, o.experts);
  complete.prompt_xd = take(a * f * 2ULL);
  complete.prompt_items = take(static_cast<std::uint64_t>(complete.prompt_item_cap) * 16ULL);
  complete.prompt_waves = take(kMiB);
  complete.prompt_counts = take(kMiB);
  EXPECT_TRUE(exl3::CheckMoeFused(complete, kLocks).has_value());

  auto small_cap = complete;
  small_cap.prompt_item_cap = 1;
  EXPECT_FALSE(exl3::CheckMoeFused(small_cap, kLocks).has_value());

  // PromptMoE with heavy_rows == 0 requires neither legacy temp buffers nor slots.
  auto no_legacy = complete;
  no_legacy.state_g = 0;
  no_legacy.state_u = 0;
  no_legacy.interm_g = 0;
  no_legacy.interm_u = 0;
  no_legacy.slots = 0;
  EXPECT_TRUE(exl3::CheckMoeFused(no_legacy, kLocks).has_value());

  // With heavy_rows > 0, slots must stay allocated while state_g/u and interm_g/u stay omitted.
  auto heavy_no_slots = no_legacy;
  heavy_no_slots.heavy_rows = 4;
  EXPECT_FALSE(exl3::CheckMoeFused(heavy_no_slots, kLocks).has_value());
  auto heavy_with_slots = heavy_no_slots;
  heavy_with_slots.slots = complete.slots;
  EXPECT_TRUE(exl3::CheckMoeFused(heavy_with_slots, kLocks).has_value());

  // Without prompt scratch, fallback path must keep all legacy temp buffers and slots.
  auto fallback_missing_state = o;
  fallback_missing_state.state_g = 0;
  EXPECT_FALSE(exl3::CheckMoeFused(fallback_missing_state, kLocks).has_value());
  auto fallback_missing_slots = o;
  fallback_missing_slots.slots = 0;
  EXPECT_FALSE(exl3::CheckMoeFused(fallback_missing_slots, kLocks).has_value());
}
}  // namespace
