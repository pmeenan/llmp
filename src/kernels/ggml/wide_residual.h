// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// CUDA kernels for multi-stream wide residuals (Mistral 5 / NemoChonk
// `wide_residual.py`) and tanh-clamped squared ReLU activations.
// All kernels operate on general `streams >= 1` and `width >= 1` with no
// hardcoded model dimensions or SKU/architecture checks.

#ifndef LLMP_KERNELS_GGML_WIDE_RESIDUAL_H_
#define LLMP_KERNELS_GGML_WIDE_RESIDUAL_H_

#include <cuda_runtime.h>

#include <cstdint>

namespace llmp::kernels::ggml {

// Single-pass wide residual read + RMSNorm, with optional simultaneous
// pre-mixer shortcut read from the same residual tensor R.
//   alpha_s = BF16(sigmoid(F32(read_logit[s])))   (independent sigmoids)
//   m       = BF16(sum_s F32(alpha_s) * F32(R[s]))
//   out     = RMSNorm(m, norm_w, eps)
// Shapes:
//   residual:            F32 [width, streams, rows] (contiguous)
//   read_logit:          F32 [streams]
//   norm_w:              F32 [width]
//   out:                 F32 [width, rows]
//   shortcut_read_logit: optional F32 [streams] (nullptr disables shortcut)
//   shortcut_norm_w:     optional F32 [width]
//   shortcut_out:        optional F32 [width, rows]
cudaError_t LaunchWideReadNorm(const float* residual, const float* read_logit, const float* norm_w,
                               float* out, const float* shortcut_read_logit,
                               const float* shortcut_norm_w, float* shortcut_out,
                               std::uint32_t width, std::uint32_t streams, std::uint32_t rows,
                               float eps, cudaStream_t stream);

// Wide residual write:
//   w_s   = 2 * sigmoid(F32(write_logit[s]))
//   rho_s = 1 - max_forget * sigmoid(-F32(retention_logit[s]))
//   out[s] = BF16(rho_s * F32(R[s]) + w_s * F32(u))
// Supports in-place update (`out == residual`).
cudaError_t LaunchWideWrite(const float* residual, const float* block_out, const float* write_logit,
                            const float* retention_logit, float* out, std::uint32_t width,
                            std::uint32_t streams, std::uint32_t rows, float max_forget,
                            cudaStream_t stream);

// Tanh-clamped squared ReLU activation:
//   if clamp_scale > 0: y = max(0, BF16(clamp_scale * tanh(x / clamp_scale)))^2
//   else:               y = max(0, x)^2
cudaError_t LaunchClampedRelu2(const float* in, float* out, std::uint64_t count, float clamp_scale,
                               cudaStream_t stream);

}  // namespace llmp::kernels::ggml

#endif  // LLMP_KERNELS_GGML_WIDE_RESIDUAL_H_
