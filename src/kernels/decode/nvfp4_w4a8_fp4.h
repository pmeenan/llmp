// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The declared-W4A4 input of the NVFP4 integer products (nvfp4_w4a8.h,
// W4A8Input::kFp4): a translation unit of its own because it builds with
// GGML's device flags (-use_fast_math), so its codes and scales are the
// bits llmp.nvfp4.gemm.cutlass's quantization writes.
#ifndef LLMP_KERNELS_DECODE_NVFP4_W4A8_FP4_H_
#define LLMP_KERNELS_DECODE_NVFP4_W4A8_FP4_H_

#include <cstdint>

#include "kernels/decode/launch.h"

namespace llmp::kernels::decode {

// Quantizes `rows` F32 rows of K `k` (a multiple of 16; row t at x + t ·
// x_stride, 16-byte aligned) as the GEMM's QuantizeDenseRows does, holding
// each E2M1 code as int8 2 · value (xq: rows · k bytes), each block's UE4M3
// scale as its F32 E4M3 value (xs: rows · k / 16) and a row factor of the
// row scale / 4 (xf: rows; undoing the activation's and the weight's
// 2 · value): x ≈ xq / 2 · xs · 4 · xf, the GEMM's dequantized value.
Status QuantizeNvfp4W4A8Fp4(const float* x, std::uint64_t x_stride, std::uint64_t k,
                            std::uint64_t rows, std::int8_t* xq, float* xs, float* xf,
                            std::uint64_t* row_unsafe, Stream stream);

}  // namespace llmp::kernels::decode

#endif  // LLMP_KERNELS_DECODE_NVFP4_W4A8_FP4_H_
