// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_KERNELS_GGML_NORM_FUSED_H_
#define LLMP_KERNELS_GGML_NORM_FUSED_H_

#include <expected>
#include <string_view>

#include "kernels/ggml/tensors.h"

namespace llmp::kernels::ggml {
class LaunchContext;
inline constexpr std::string_view kGemmaNormRopeName = "ggml.rms_norm_mul_rope.fused";
inline constexpr std::string_view kGemmaNormAddName = "ggml.rms_norm_mul_add.fused";

// The norm/product intermediates must be nonviews and are not written.
// Actual inputs cannot depend on either elided tensor. A planner must preserve
// every external reader/keep of those tensors by selecting primitives.
// F32 full even-width NEOX or residual addition, within launcher int/grid
// bounds; scratch0. Width is not a checkpoint whitelist.
// The caller funds/protects operands through completion and every replay.
// Finite payloads and positive frequency-factor values are caller obligations.
std::expected<void, KernelFailure> CheckGemmaNormRope(const ggml_tensor* norm,
                                                      const ggml_tensor* mul,
                                                      const ggml_tensor* rope);
std::expected<void, KernelFailure> CheckGemmaNormAdd(const ggml_tensor* norm,
                                                     const ggml_tensor* mul,
                                                     const ggml_tensor* add);
// The checked residual GET_ROWS may execute before the norm/product/add call.
// It remains a separate paid producer, and must not overwrite actual norm
// inputs or read either elided intermediate.
std::expected<void, KernelFailure> CheckGemmaNormAddGather(const ggml_tensor* norm,
                                                           const ggml_tensor* mul,
                                                           const ggml_tensor* gather,
                                                           const ggml_tensor* add);
// A row-invariant plan's norm/RoPE (D-092's exact verify, joined owners;
// the lowering marks its RMSNorm, op_params[1]): RunGemmaNormRope launches
// any token count in the one-token configuration (ggml patch 0032), whose
// block size and so reduction order the token count otherwise chooses.
void SetNormRopeOneToken(ggml_tensor* norm);
bool NormRopeOneToken(const ggml_tensor* norm);
std::expected<void, KernelFailure> RunGemmaNormRope(LaunchContext& launch, ggml_tensor* norm,
                                                    ggml_tensor* mul, ggml_tensor* rope);
std::expected<void, KernelFailure> RunGemmaNormAdd(LaunchContext& launch, ggml_tensor* norm,
                                                   ggml_tensor* mul, ggml_tensor* add);
// Extended AddLayerNormAffine overloads with optional 1D LayerScale multiply
// before the residual add and/or optional BF16 output conversion.
bool AddLayerNormAffinePairs(const ggml_tensor* res_add, const ggml_tensor* norm,
                             const ggml_tensor* mul, const ggml_tensor* add,
                             const ggml_tensor* scale_mul, const ggml_tensor* bf16_out);
std::expected<void, KernelFailure> CheckAddLayerNormAffine(
    const ggml_tensor* res_add, const ggml_tensor* norm, const ggml_tensor* mul,
    const ggml_tensor* add, const ggml_tensor* scale_mul, const ggml_tensor* bf16_out);
std::expected<void, KernelFailure> RunAddLayerNormAffine(LaunchContext& launch,
                                                         ggml_tensor* res_add, ggml_tensor* norm,
                                                         ggml_tensor* mul, ggml_tensor* add,
                                                         ggml_tensor* scale_mul,
                                                         ggml_tensor* bf16_out);
}  // namespace llmp::kernels::ggml
#endif  // LLMP_KERNELS_GGML_NORM_FUSED_H_
