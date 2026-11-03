// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The tables of EXL3 GEMM kernels that the locked ExLlamaV3 compilation
// units define (comp_units/exl3_comp_unit_<K>_cb<CB>.cu), for the tests.

#ifndef LLMP_TESTS_UNIT_EXL3_TABLES_H_
#define LLMP_TESTS_UNIT_EXL3_TABLES_H_

#include <cuda_fp16.h>

#include <array>
#include <cstdint>
#include <set>

#include "kernels/exl3/launch_contract.h"
#include "quant/exl3_kernel_map.cuh"

// Retained tables for all three codebooks: 0 (3inst), 1 (mcg), and 2 (mul1).
EXL3_KERNEL_EXTERNS_CB(1, 0)
EXL3_KERNEL_EXTERNS_CB(2, 0)
EXL3_KERNEL_EXTERNS_CB(3, 0)
EXL3_KERNEL_EXTERNS_CB(4, 0)
EXL3_KERNEL_EXTERNS_CB(5, 0)
EXL3_KERNEL_EXTERNS_CB(6, 0)
EXL3_KERNEL_EXTERNS_CB(7, 0)
EXL3_KERNEL_EXTERNS_CB(8, 0)
EXL3_KERNEL_EXTERNS_CB(1, 1)
EXL3_KERNEL_EXTERNS_CB(2, 1)
EXL3_KERNEL_EXTERNS_CB(3, 1)
EXL3_KERNEL_EXTERNS_CB(4, 1)
EXL3_KERNEL_EXTERNS_CB(5, 1)
EXL3_KERNEL_EXTERNS_CB(6, 1)
EXL3_KERNEL_EXTERNS_CB(7, 1)
EXL3_KERNEL_EXTERNS_CB(8, 1)
EXL3_KERNEL_EXTERNS_CB(1, 2)
EXL3_KERNEL_EXTERNS_CB(2, 2)
EXL3_KERNEL_EXTERNS_CB(3, 2)
EXL3_KERNEL_EXTERNS_CB(4, 2)
EXL3_KERNEL_EXTERNS_CB(5, 2)
EXL3_KERNEL_EXTERNS_CB(6, 2)
EXL3_KERNEL_EXTERNS_CB(7, 2)
EXL3_KERNEL_EXTERNS_CB(8, 2)
EXL3_KERNEL_EXTERNS_H(1)
EXL3_KERNEL_EXTERNS_H(2)
EXL3_KERNEL_EXTERNS_H(3)

namespace llmp::tests::exl3 {

// One codebook/rate variant's tables, indexed by tile shape;
// index 0 is upstream's unused slot.
struct RateTables {
  int bits;
  int codebook;
  fp_exl3_gemm_kernel* gemm_fp16;
  fp_exl3_gemm_kernel* gemm_fp32;
  fp_exl3_mgemm_kernel* mgemm_fp16;
  fp_exl3_mgemm_kernel* mgemm_fp32;
  bool half_bit = false;
};

inline const std::array<RateTables, 27> kRates{{
    {1, 1, tfp_exl3_gemm_kernel_fp16_b1_cb1, tfp_exl3_gemm_kernel_fp32_b1_cb1,
     tfp_exl3_mgemm_kernel_fp16_b1_cb1, tfp_exl3_mgemm_kernel_fp32_b1_cb1},
    {2, 1, tfp_exl3_gemm_kernel_fp16_b2_cb1, tfp_exl3_gemm_kernel_fp32_b2_cb1,
     tfp_exl3_mgemm_kernel_fp16_b2_cb1, tfp_exl3_mgemm_kernel_fp32_b2_cb1},
    {3, 1, tfp_exl3_gemm_kernel_fp16_b3_cb1, tfp_exl3_gemm_kernel_fp32_b3_cb1,
     tfp_exl3_mgemm_kernel_fp16_b3_cb1, tfp_exl3_mgemm_kernel_fp32_b3_cb1},
    {4, 1, tfp_exl3_gemm_kernel_fp16_b4_cb1, tfp_exl3_gemm_kernel_fp32_b4_cb1,
     tfp_exl3_mgemm_kernel_fp16_b4_cb1, tfp_exl3_mgemm_kernel_fp32_b4_cb1},
    {5, 1, tfp_exl3_gemm_kernel_fp16_b5_cb1, tfp_exl3_gemm_kernel_fp32_b5_cb1,
     tfp_exl3_mgemm_kernel_fp16_b5_cb1, tfp_exl3_mgemm_kernel_fp32_b5_cb1},
    {6, 1, tfp_exl3_gemm_kernel_fp16_b6_cb1, tfp_exl3_gemm_kernel_fp32_b6_cb1,
     tfp_exl3_mgemm_kernel_fp16_b6_cb1, tfp_exl3_mgemm_kernel_fp32_b6_cb1},
    {7, 1, tfp_exl3_gemm_kernel_fp16_b7_cb1, tfp_exl3_gemm_kernel_fp32_b7_cb1,
     tfp_exl3_mgemm_kernel_fp16_b7_cb1, tfp_exl3_mgemm_kernel_fp32_b7_cb1},
    {8, 1, tfp_exl3_gemm_kernel_fp16_b8_cb1, tfp_exl3_gemm_kernel_fp32_b8_cb1,
     tfp_exl3_mgemm_kernel_fp16_b8_cb1, tfp_exl3_mgemm_kernel_fp32_b8_cb1},
    {1, 0, tfp_exl3_gemm_kernel_fp16_b1_cb0, tfp_exl3_gemm_kernel_fp32_b1_cb0,
     tfp_exl3_mgemm_kernel_fp16_b1_cb0, tfp_exl3_mgemm_kernel_fp32_b1_cb0},
    {2, 0, tfp_exl3_gemm_kernel_fp16_b2_cb0, tfp_exl3_gemm_kernel_fp32_b2_cb0,
     tfp_exl3_mgemm_kernel_fp16_b2_cb0, tfp_exl3_mgemm_kernel_fp32_b2_cb0},
    {3, 0, tfp_exl3_gemm_kernel_fp16_b3_cb0, tfp_exl3_gemm_kernel_fp32_b3_cb0,
     tfp_exl3_mgemm_kernel_fp16_b3_cb0, tfp_exl3_mgemm_kernel_fp32_b3_cb0},
    {4, 0, tfp_exl3_gemm_kernel_fp16_b4_cb0, tfp_exl3_gemm_kernel_fp32_b4_cb0,
     tfp_exl3_mgemm_kernel_fp16_b4_cb0, tfp_exl3_mgemm_kernel_fp32_b4_cb0},
    {5, 0, tfp_exl3_gemm_kernel_fp16_b5_cb0, tfp_exl3_gemm_kernel_fp32_b5_cb0,
     tfp_exl3_mgemm_kernel_fp16_b5_cb0, tfp_exl3_mgemm_kernel_fp32_b5_cb0},
    {6, 0, tfp_exl3_gemm_kernel_fp16_b6_cb0, tfp_exl3_gemm_kernel_fp32_b6_cb0,
     tfp_exl3_mgemm_kernel_fp16_b6_cb0, tfp_exl3_mgemm_kernel_fp32_b6_cb0},
    {7, 0, tfp_exl3_gemm_kernel_fp16_b7_cb0, tfp_exl3_gemm_kernel_fp32_b7_cb0,
     tfp_exl3_mgemm_kernel_fp16_b7_cb0, tfp_exl3_mgemm_kernel_fp32_b7_cb0},
    {8, 0, tfp_exl3_gemm_kernel_fp16_b8_cb0, tfp_exl3_gemm_kernel_fp32_b8_cb0,
     tfp_exl3_mgemm_kernel_fp16_b8_cb0, tfp_exl3_mgemm_kernel_fp32_b8_cb0},
    {1, 2, tfp_exl3_gemm_kernel_fp16_b1_cb2, tfp_exl3_gemm_kernel_fp32_b1_cb2,
     tfp_exl3_mgemm_kernel_fp16_b1_cb2, tfp_exl3_mgemm_kernel_fp32_b1_cb2},
    {2, 2, tfp_exl3_gemm_kernel_fp16_b2_cb2, tfp_exl3_gemm_kernel_fp32_b2_cb2,
     tfp_exl3_mgemm_kernel_fp16_b2_cb2, tfp_exl3_mgemm_kernel_fp32_b2_cb2},
    {3, 2, tfp_exl3_gemm_kernel_fp16_b3_cb2, tfp_exl3_gemm_kernel_fp32_b3_cb2,
     tfp_exl3_mgemm_kernel_fp16_b3_cb2, tfp_exl3_mgemm_kernel_fp32_b3_cb2},
    {4, 2, tfp_exl3_gemm_kernel_fp16_b4_cb2, tfp_exl3_gemm_kernel_fp32_b4_cb2,
     tfp_exl3_mgemm_kernel_fp16_b4_cb2, tfp_exl3_mgemm_kernel_fp32_b4_cb2},
    {5, 2, tfp_exl3_gemm_kernel_fp16_b5_cb2, tfp_exl3_gemm_kernel_fp32_b5_cb2,
     tfp_exl3_mgemm_kernel_fp16_b5_cb2, tfp_exl3_mgemm_kernel_fp32_b5_cb2},
    {6, 2, tfp_exl3_gemm_kernel_fp16_b6_cb2, tfp_exl3_gemm_kernel_fp32_b6_cb2,
     tfp_exl3_mgemm_kernel_fp16_b6_cb2, tfp_exl3_mgemm_kernel_fp32_b6_cb2},
    {7, 2, tfp_exl3_gemm_kernel_fp16_b7_cb2, tfp_exl3_gemm_kernel_fp32_b7_cb2,
     tfp_exl3_mgemm_kernel_fp16_b7_cb2, tfp_exl3_mgemm_kernel_fp32_b7_cb2},
    {8, 2, tfp_exl3_gemm_kernel_fp16_b8_cb2, tfp_exl3_gemm_kernel_fp32_b8_cb2,
     tfp_exl3_mgemm_kernel_fp16_b8_cb2, tfp_exl3_mgemm_kernel_fp32_b8_cb2},
    {1, 2, tfp_exl3_gemm_kernel_fp16_h1, tfp_exl3_gemm_kernel_fp32_h1,
     tfp_exl3_mgemm_kernel_fp16_h1, tfp_exl3_mgemm_kernel_fp32_h1, true},
    {2, 2, tfp_exl3_gemm_kernel_fp16_h2, tfp_exl3_gemm_kernel_fp32_h2,
     tfp_exl3_mgemm_kernel_fp16_h2, tfp_exl3_mgemm_kernel_fp32_h2, true},
    {3, 2, tfp_exl3_gemm_kernel_fp16_h3, tfp_exl3_gemm_kernel_fp32_h3,
     tfp_exl3_mgemm_kernel_fp16_h3, tfp_exl3_mgemm_kernel_fp32_h3, true},
}};

constexpr int kShapes = EXL3_GEMM_NUM_SHAPES;

// Every kernel in the tables, as the runtime identifies it: its host stub.
inline std::set<const void*> AllKernels() {
  std::set<const void*> kernels;
  for (const RateTables& rate : kRates) {
    for (int shape = 1; shape <= kShapes; ++shape) {
      kernels.insert(reinterpret_cast<const void*>(rate.gemm_fp16[shape]));
      kernels.insert(reinterpret_cast<const void*>(rate.gemm_fp32[shape]));
      kernels.insert(reinterpret_cast<const void*>(rate.mgemm_fp16[shape]));
      kernels.insert(reinterpret_cast<const void*>(rate.mgemm_fp32[shape]));
    }
  }
  return kernels;
}

}  // namespace llmp::tests::exl3

#endif  // LLMP_TESTS_UNIT_EXL3_TABLES_H_
