// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The locked ExLlamaV3 kernels link into llmpalooza's build (every CUDA
// profile, no GPU; docs/backend-proof.md, P1 and P3): upstream's
// compilation units for the mcg codebook at K = 2, 3, 4, 5, 6 and 8 each define
// their GEMM and multi-GEMM tables, for FP16 and FP32 outputs, with a
// kernel for each of tile shapes 1 to 4; llmpalooza's instance unit
// (llmp_exl3_kernels.h) finds them and defines the GEMV, reconstruction,
// Hadamard and bias-add instances the native linear launches, and nothing
// else; and the host checks' constants (validate.h) are the headers'.
// exl3_kernels_test.cc loads them on a GB10.

#include "exl3_tables.h"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <set>
#include <string>

#include "kernels/exl3/validate.h"
#include "llmp_exl3_kernels.h"
#include "quant/exl3_devctx.cuh"

namespace {

using llmp::tests::exl3::AllKernels;
using llmp::tests::exl3::kRates;
using llmp::tests::exl3::kShapes;
using llmp::tests::exl3::RateTables;

TEST(Exl3KernelTablesTest, EveryRateHasAKernelPerShape) {
  static_assert(kShapes == 9);
  for (const RateTables& rate : kRates) {
    SCOPED_TRACE("K=" + std::to_string(rate.bits));
    EXPECT_EQ(rate.gemm_fp16[0], nullptr);
    EXPECT_EQ(rate.gemm_fp32[0], nullptr);
    EXPECT_EQ(rate.mgemm_fp16[0], nullptr);
    EXPECT_EQ(rate.mgemm_fp32[0], nullptr);
    for (int shape = 1; shape <= kShapes; ++shape) {
      SCOPED_TRACE("shape " + std::to_string(shape));
      EXPECT_NE(rate.gemm_fp16[shape], nullptr);
      EXPECT_NE(rate.gemm_fp32[shape], nullptr);
      EXPECT_NE(rate.mgemm_fp16[shape], nullptr);
      EXPECT_NE(rate.mgemm_fp32[shape], nullptr);
    }
  }
  // Compiled rates x 9 shapes x {GEMM, multi-GEMM} x {FP16, FP32}, all distinct.
  EXPECT_EQ(AllKernels().size(), kRates.size() * 36U);
}

TEST(Exl3KernelTablesTest, TheLookupsFindTheTablesAndTheInstances) {
  namespace k = llmp_exl3;
  for (const RateTables& rate : kRates) {
    for (int shape = 1; shape <= kShapes; ++shape) {
      EXPECT_EQ(k::GemmKernel(rate.codebook, rate.bits, shape, false, rate.half_bit),
                reinterpret_cast<const void*>(rate.gemm_fp16[shape]));
      EXPECT_EQ(k::GemmKernel(rate.codebook, rate.bits, shape, true, rate.half_bit),
                reinterpret_cast<const void*>(rate.gemm_fp32[shape]));
      EXPECT_EQ(k::MultiGemmKernel(rate.codebook, rate.bits, shape, false, rate.half_bit),
                reinterpret_cast<const void*>(rate.mgemm_fp16[shape]));
      EXPECT_EQ(k::MultiGemmKernel(rate.codebook, rate.bits, shape, true, rate.half_bit),
                reinterpret_cast<const void*>(rate.mgemm_fp32[shape]));
    }
    EXPECT_EQ(k::GemmKernel(rate.codebook, rate.bits, 0, false, rate.half_bit), nullptr);
    EXPECT_EQ(k::GemmKernel(rate.codebook, rate.bits, kShapes + 1, false, rate.half_bit), nullptr);
    EXPECT_NE(k::ReconstructKernel(rate.codebook, rate.bits, rate.half_bit), nullptr);
    EXPECT_NE(k::ReconstructHadKernel(rate.codebook, rate.bits, rate.half_bit), nullptr);
    EXPECT_NE(k::ReconstructKernel(rate.codebook, rate.bits, rate.half_bit),
              k::ReconstructHadKernel(rate.codebook, rate.bits, rate.half_bit));
  }
  for (const int bits : {4, 5, 6, 7, 8}) {
    EXPECT_EQ(k::GemmKernel(2, bits, 2, false, true), nullptr);
    EXPECT_EQ(k::ReconstructKernel(2, bits, true), nullptr);
    EXPECT_EQ(k::ReconstructHadKernel(2, bits, true), nullptr);
  }
  for (const int cb : {0, 1}) {
    for (const int bits : {1, 2, 3}) {
      EXPECT_EQ(k::GemmKernel(cb, bits, 2, false, true), nullptr);
      EXPECT_EQ(k::ReconstructKernel(cb, bits, true), nullptr);
    }
  }
  for (const int bits : {0, 9}) {
    EXPECT_EQ(k::GemmKernel(1, bits, 2, false), nullptr);
    EXPECT_EQ(k::ReconstructKernel(1, bits), nullptr);
    EXPECT_EQ(k::ReconstructHadKernel(1, bits), nullptr);
  }
  // The GEMV: every compiled (codebook, bits, half_bit) variant across both
  // outputs, both row modes, and both configurations is non-null and distinct;
  // every uncompiled (codebook, bits, half_bit) returns nullptr.
  std::set<const void*> gemv;
  for (const auto codebook : {llmp::format::Codebook::kMcg, llmp::format::Codebook::k3Inst,
                              llmp::format::Codebook::kMul1}) {
    const int upstream_cb = llmp::kernels::exl3::UpstreamCodebook(codebook);
    for (int bits = 1; bits <= 8; ++bits) {
      for (const bool half_bit : {false, true}) {
        const bool compiled = llmp::kernels::exl3::GemvRateCompiled(codebook, bits, half_bit);
        for (const bool fp32 : {false, true}) {
          for (int mmode = 0; mmode < 2; ++mmode) {
            for (int cfg = 0; cfg < 2; ++cfg) {
              const void* kernel = k::GemvKernel(upstream_cb, bits, fp32, mmode, cfg, half_bit);
              if (compiled) {
                EXPECT_NE(kernel, nullptr)
                    << "cb=" << upstream_cb << " bits=" << bits << " half_bit=" << half_bit;
                EXPECT_TRUE(gemv.insert(kernel).second)
                    << "duplicate GEMV kernel for cb=" << upstream_cb << " bits=" << bits
                    << " half_bit=" << half_bit;
              } else {
                EXPECT_EQ(kernel, nullptr)
                    << "cb=" << upstream_cb << " bits=" << bits << " half_bit=" << half_bit;
              }
            }
          }
        }
      }
    }
  }
  EXPECT_EQ(gemv.size(), llmp::kernels::exl3::kGemvVariants.size() * 8U);
  EXPECT_FALSE(gemv.contains(nullptr));
  for (const int bits : {1, 2, 3, 5, 6, 7, 8})
    EXPECT_EQ(k::GemvKernel(0, bits, false, 0, 0), nullptr);
  for (const int bits : {1, 5, 6, 7, 8}) EXPECT_EQ(k::GemvKernel(1, bits, false, 0, 0), nullptr);
  for (const int bits : {0, 9}) EXPECT_EQ(k::GemmKernel(0, bits, 2, false), nullptr);
  for (const int cb : {-1, 3, 99}) {
    EXPECT_EQ(k::GemmKernel(cb, 4, 2, false), nullptr);
    EXPECT_EQ(k::GemvKernel(cb, 4, false, 0, 0), nullptr);
    EXPECT_EQ(k::ReconstructKernel(cb, 4), nullptr);
  }
  // Pre-M4 E4 added mul1 1-bit (bits=1, cb=2, half_bit=false) to kGemvVariants.
  EXPECT_NE(k::GemvKernel(2, 1, false, 0, 0), nullptr);
  for (const int bits : {5, 6, 7, 8}) EXPECT_EQ(k::GemvKernel(2, bits, false, 0, 0), nullptr);
  for (const int bits : {0, 9}) EXPECT_EQ(k::GemmKernel(2, bits, 2, false), nullptr);
  EXPECT_EQ(k::GemvKernel(1, 4, false, 2, 0), nullptr);
  // The three Hadamard variants the linear launches, and no other.
  EXPECT_NE(k::HadamardKernel(false, true, false), nullptr);
  EXPECT_NE(k::HadamardKernel(false, false, true), nullptr);
  EXPECT_NE(k::HadamardKernel(true, false, true), nullptr);
  EXPECT_EQ(k::HadamardKernel(true, true, false), nullptr);
  EXPECT_EQ(k::HadamardKernel(false, false, false), nullptr);
  EXPECT_EQ(k::HadamardKernel(false, true, true), nullptr);
  EXPECT_NE(k::AddKernelHhh(), nullptr);
}

TEST(Exl3KernelTablesTest, TheHostChecksUseTheHeadersConstants) {
  namespace e = llmp::kernels::exl3;
  EXPECT_EQ(e::kShapes, EXL3_GEMM_NUM_SHAPES);
  constexpr std::array<int, 10> kTileM{EXL3_GEMM_TILESIZE_M};
  constexpr std::array<int, 10> kTileK{EXL3_GEMM_TILESIZE_K};
  constexpr std::array<int, 10> kTileN{EXL3_GEMM_TILESIZE_N};
  constexpr std::array<int, 10> kBlockDim{EXL3_GEMM_BLOCKDIM};
  EXPECT_EQ(e::kTileM, kTileM);
  EXPECT_EQ(e::kTileK, kTileK);
  EXPECT_EQ(e::kTileN, kTileN);
  EXPECT_EQ(e::kBlockDim, kBlockDim);
  EXPECT_EQ(e::kGemmSharedMemory, llmp_exl3::GemmSharedMemory());
  for (int shape = 1; shape <= kShapes; ++shape) {
    for (int bits = 1; bits <= 8; ++bits) {
      const int gemm_smem = llmp_exl3::GemmShapeSharedMemory(shape, bits, false, true);
      const int mgemm_smem = llmp_exl3::GemmShapeSharedMemory(shape, bits, false, false);
      EXPECT_GT(gemm_smem, 0);
      EXPECT_LE(gemm_smem, e::kGemmSharedMemory);
      EXPECT_GT(mgemm_smem, 0);
      EXPECT_LE(mgemm_smem, gemm_smem);
    }
  }
  EXPECT_EQ(llmp_exl3::GemmShapeSharedMemory(0, 4, false, true), 0);
  EXPECT_EQ(llmp_exl3::GemmShapeSharedMemory(kShapes + 1, 4, false, true), 0);
  EXPECT_EQ(e::kGemvMaxRows, llmp_exl3::GemvMaxRows());
  EXPECT_EQ(e::kLockBytes, (EXL3_SLOT_OFFSET + EXL3_SLOT_FLOATS) * sizeof(int));
}

}  // namespace
