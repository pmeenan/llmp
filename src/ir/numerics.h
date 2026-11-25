// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_IR_NUMERICS_H_
#define LLMP_IR_NUMERICS_H_

#include <cstdint>
#include <string_view>

namespace llmp::ir {

// Arithmetic changes whose same-quality evidence is distinct from structural
// fusion or sharing an incumbent's already mandatory conversion. The names
// describe rounding/reduction boundaries, not matchers or model families.
enum class NumericalChange : std::uint8_t {
  kBf16SwiGluIntermediates,
  kBf16ProductInputAndResult,
  kBf16AttentionIntermediates,
  kBf16ResidualCarry,
  kBf16HyperConnectionIntermediates,
  kMxfp8ProductInput,
  kQ8VectorReduction,
  kNvfp4ExpertIntermediates,
  kBlock32I16ProductInput,
  kTf32ProductInput,  // a float product's multiplicands rounded to TF32 (G5)
  // F32 attention whose K and V are rounded to F16 for a flash kernel (VEncFA)
  kF16AttentionOperands,
  // F32 attention whose Q, K, V and softmax probabilities P run in F16 with F32
  // accumulation in a Tensor Core flash kernel (D-126, speech pipelines).
  kF16AttentionIntermediates,
  // Exact-erf GELU replaced by tanh-approximate GELU (enabling fused cuBLASLt
  // CUBLASLT_EPILOGUE_GELU_BIAS into F16, D-126, speech pipelines).
  kGeluTanhApprox,
  // 4-bit bias-mode BF16 affine vector decode with single-part BF16 input
  // rounding instead of 2-part F16 prescale (F12-MLX-SPEED).
  kBf16VectorProductInput,
  // Decode-shaped EXL3 trellis gate/up product result narrowed from F32 to F16
  // before F16-output GLU (Track 2 EXL3 decode).
  kF16ProductResult,
  // F32 attention whose Q, K, V and softmax probabilities P are rounded to TF32
  // for Tensor Core m16n8k8 MMA with F32 accumulation and F32 online softmax
  // (D-126, vision/audio encoder pipelines).
  kTf32Attention,
};
std::string_view NumericalChangeName(NumericalChange change);

}  // namespace llmp::ir

#endif  // LLMP_IR_NUMERICS_H_
