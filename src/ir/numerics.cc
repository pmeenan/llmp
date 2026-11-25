// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "ir/numerics.h"

namespace llmp::ir {

std::string_view NumericalChangeName(NumericalChange change) {
  switch (change) {
    case NumericalChange::kBf16SwiGluIntermediates:
      return "bf16_swiglu_intermediates";
    case NumericalChange::kBf16ProductInputAndResult:
      return "bf16_product_input_and_result";
    case NumericalChange::kBf16AttentionIntermediates:
      return "bf16_attention_intermediates";
    case NumericalChange::kBf16ResidualCarry:
      return "bf16_residual_carry";
    case NumericalChange::kBf16HyperConnectionIntermediates:
      return "bf16_hyper_connection_intermediates";
    case NumericalChange::kMxfp8ProductInput:
      return "mxfp8_product_input";
    case NumericalChange::kQ8VectorReduction:
      return "q8_vector_reduction";
    case NumericalChange::kBlock32I16ProductInput:
      return "block32_i16_product_input";
    case NumericalChange::kNvfp4ExpertIntermediates:
      return "nvfp4_expert_intermediates";
    case NumericalChange::kTf32ProductInput:
      return "tf32_product_input";
    case NumericalChange::kF16AttentionOperands:
      return "f16_attention_operands";
    case NumericalChange::kF16AttentionIntermediates:
      return "f16_attention_intermediates";
    case NumericalChange::kGeluTanhApprox:
      return "gelu_tanh_approx";
    case NumericalChange::kBf16VectorProductInput:
      return "bf16_vector_product_input";
    case NumericalChange::kF16ProductResult:
      return "f16_product_result";
    case NumericalChange::kTf32Attention:
      return "tf32_attention";
  }
  return {};
}

}  // namespace llmp::ir
