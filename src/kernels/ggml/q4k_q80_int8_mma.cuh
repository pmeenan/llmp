// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Blackwell sm_121a 2-CTA/SM cp.async-pipelined INT8 (m16n8k32.s8.s8.s32) MMA
// GEMM for GGUF Q4_K and Q8_0 weights with GGML's block_q8_1_mmq activations.
// Supports dense, batched-head, residual-add, fused gate+up GLU (with optional
// Q8_1_MMQ write-back), and routed-MoE products without repacking weights.

#ifndef LLMP_KERNELS_GGML_Q4K_Q80_INT8_MMA_CUH_
#define LLMP_KERNELS_GGML_Q4K_Q80_INT8_MMA_CUH_

#include <cuda_runtime.h>

#include "mmq.cuh"

namespace llmp::kernels::ggml {

// Returns true when LaunchQ4KQ80Int8Mma can run `args` on `device_cc` and
// `args` is in a measured profitable regime.
bool CanUseQ4KQ80Int8Mma(int device_cc, const mmq_args& args);

// Launches the pipelined Blackwell INT8 MMA kernel for Q4_K or Q8_0.
cudaError_t LaunchQ4KQ80Int8Mma(const mmq_args& args, cudaStream_t stream);

}  // namespace llmp::kernels::ggml

#endif  // LLMP_KERNELS_GGML_Q4K_Q80_INT8_MMA_CUH_
