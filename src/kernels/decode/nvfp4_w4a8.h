// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// NVFP4 decode products over integer activations (XM8c, slice of plan item
// XM8): y[t, j] = s(j) Σ_k W[first + j, k] x[t, k] for 1 to 16 input rows,
// with each 16-value block of an input row quantized once to eight-bit
// integers and the weight's E2M1 codes read as integers (2 · value is an
// integer in [-12, 12]), so each block's sum is four dp4a instructions, then
// scaled in F32 by the weight block's UE4M3 scale times the input block's
// scale. Two input encodings:
//
//   kInt8  each block's 16 values rounded to int8 under a scale of
//          max |x| / 127 (F32): lossy in the activations only; a
//          mode no setting selects (D-108; the XM8c README).
//   kFp4   the declared-W4A4 arithmetic (llmp.nvfp4.gemm.cutlass's
//          QuantizeDenseRows): the row's scale max |x| / (6 · 448), each
//          block's UE4M3 scale and E2M1 codes chosen as the GEMM's
//          quantization chooses them, the codes held as 2 · value in int8.
//          Each block's term (the dp4a sum times both block scales) is
//          exact in F32, as the GEMM's MMA products are; the products
//          differ from the GEMM's only in the order the F32 block terms
//          are summed (exact to the declared quantization, not bit for bit
//          the GEMM's accumulation). The quantization builds with GGML's
//          flags (nvfp4_w4a8_fp4.h); for checkpoints declaring FP4 inputs.
//
// Every row's arithmetic is the same at any row count (row-invariant). The
// weight is NVFP4 split or scale atoms, K a multiple of 64; the atoms form
// takes whole 128-row atoms (first and outputs multiples of 128).
#ifndef LLMP_KERNELS_DECODE_NVFP4_W4A8_H_
#define LLMP_KERNELS_DECODE_NVFP4_W4A8_H_

#include <cstdint>

#include "kernels/decode/products.h"

namespace llmp::kernels::decode {

// W4A8Input (launch.h): the input encoding.

// The scratch a product of `rows` input rows of K `k` takes: the quantized
// rows (rows · k bytes), their block scales (rows · k / 16 F32) and a
// factor a row (rows F32), each region 256-byte aligned.
std::uint64_t Nvfp4W4A8Scratch(std::uint64_t k, std::uint64_t rows);

// Whether a weight can take these products (NVFP4 split or scale atoms,
// K a multiple of 64; atoms only over whole 128-row atoms of first and
// outputs): the same checks RunNvfp4W4A8 makes before a launch.
bool Nvfp4W4A8Fits(const format::TensorFormat& format, std::uint64_t first, std::uint64_t outputs);

// The product (1 to 16 rows) with its input quantized into p.scratch
// (Nvfp4W4A8Scratch bytes) first. A GLU's two products may share one
// quantization: `quantized` true reads p.scratch as a previous call over
// the same x, rows and K left it.
Status RunNvfp4W4A8(const Product& p, W4A8Input input, Stream stream, bool quantized = false);

// The fused GLU form: out = glu(s_g · gate, s_u · up) over one quantized
// input (p.gate's and p.up's formats both NVFP4, the same layout),
// scratch as RunNvfp4W4A8's.
Status RunNvfp4W4A8Glu(const GluProduct& p, W4A8Input input, void* scratch,
                       std::uint64_t scratch_bytes, Stream stream);

}  // namespace llmp::kernels::decode

#endif  // LLMP_KERNELS_DECODE_NVFP4_W4A8_H_
