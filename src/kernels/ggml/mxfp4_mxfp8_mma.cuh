// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Blackwell sm_121a pipelined async-copy block-scaled MXFP4 x MXFP8
// (E2M1 x E4M3, UE8M0 per-32 scales) GEMM for dense, batched-head and
// routed-MoE products, plus fused GLU / GLU->MXFP8 epilogues. Reads GGML's
// on-disk block_mxfp4 weights and block_q8_1_mmq MXFP8 activations directly
// without repacking.

#ifndef LLMP_KERNELS_GGML_MXFP4_MXFP8_MMA_CUH_
#define LLMP_KERNELS_GGML_MXFP4_MXFP8_MMA_CUH_

#include <cuda_runtime.h>

#include "mmq.cuh"

namespace llmp::kernels::ggml {

// Returns true when LaunchMxfp4Mxfp8Mma can run `args` on `device_cc`.
bool CanUseMxfp4Mxfp8Mma(int device_cc, const mmq_args& args);

// Launches the pipelined Blackwell MXFP4 x MXFP8 MMA kernel for dense,
// batched or routed-MoE products (with optional residual add).
cudaError_t LaunchMxfp4Mxfp8Mma(const mmq_args& args, cudaStream_t stream);

// Launches the pipelined Blackwell MXFP4 x MXFP8 MMA kernel with fused
// SwiGLU / SwiGLU-clamp epilogue and optional MXFP8 prequantized write-back
// (replacement for LaunchMxfp4PairGluUp on Blackwell).
cudaError_t LaunchMxfp4Mxfp8MmaGlu(const mmq_args& args, const float* gate, ggml_glu_op glu_op,
                                   float limit, void* mxfp8, cudaStream_t stream);

// Launches the pipelined Blackwell MXFP4 x MXFP8 routed-MoE MMA kernel with
// fused ungated Relu2 / ClampedRelu2 epilogue and MXFP8 prequantized write-back.
cudaError_t LaunchMxfp4Mxfp8MmaRelu2Q8(const mmq_args& args, float clamp_scale, void* mxfp8,
                                       cudaStream_t stream);

}  // namespace llmp::kernels::ggml

#endif  // LLMP_KERNELS_GGML_MXFP4_MXFP8_MMA_CUH_
