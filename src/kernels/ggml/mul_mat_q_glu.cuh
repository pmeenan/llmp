// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Experimental (docs/experiments/ds4-prefill-stages): the IQ2 compact pair's up
// product with the routed SwiGLU-clamp in its write-back. CUDA only;
// included after GGML's mmq.cuh.

#ifndef LLMP_KERNELS_GGML_MUL_MAT_Q_GLU_CUH_
#define LLMP_KERNELS_GGML_MUL_MAT_Q_GLU_CUH_

#include "mmq.cuh"

namespace llmp::kernels::ggml {

// The occupancy-two J64 compact Q8_1-activation pair product of `args`
// (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, Q2_K, Q3_K, Q4_K), whose write-back
// stores glu_op(gate[k], product[k], limit) at args.dst[k]; `gate` has the
// destination's layout and is fully written before this launch. With `q8`,
// the activation is instead written as the down product's Q8_1 MMQ input at
// each sorted column (`q8_layout`: 0 = D2S6, 1 = D4, 2 = DS4).
cudaError_t LaunchIq2PairGluUp(ggml_backend_cuda_context& ctx, const mmq_args& args,
                               const float* gate, ggml_glu_op glu_op, float limit, void* q8,
                               int q8_layout, cudaStream_t stream,
                               bool allow_q2k_int8_mma = true);

// The occupancy-two J64 compact IQ2_XXS product of `args`, whose write-back
// applies relu2(x) = max(x, 0)^2 and quantizes directly into `q8` as the
// downstream expert product's D4 Q8_1 MMQ input at each sorted column
// (args.ncols_y columns per 128-value block).
cudaError_t LaunchIq2CompactRelu2Q8(ggml_backend_cuda_context& ctx, const mmq_args& args, void* q8,
                                    cudaStream_t stream);

// The occupancy-two J64 compact MXFP4 (GGML_PREC_F8 / MXFP8 activations) up
// product of `args`, whose write-back stores glu_op(gate[k], product[k], limit)
// at args.dst[k]; with `mxfp8`, the activation is instead quantized directly
// into `mxfp8` as the downstream MXFP4 expert product's MXFP8 (block_q8_1_mmq)
// input at each sorted column.
cudaError_t LaunchMxfp4PairGluUp(ggml_backend_cuda_context& ctx, const mmq_args& args,
                                 const float* gate, ggml_glu_op glu_op, float limit, void* mxfp8,
                                 cudaStream_t stream);

}  // namespace llmp::kernels::ggml

#endif  // LLMP_KERNELS_GGML_MUL_MAT_Q_GLU_CUH_
