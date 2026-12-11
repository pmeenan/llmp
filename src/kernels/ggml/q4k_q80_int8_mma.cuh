// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// sm_80+ cp.async-pipelined INT8 (m16n8k32 / m16n8k16 s8.s8.s32) MMA GEMM
// for GGUF Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0,
// IQ4_NL, and IQ4_XS weights with GGML's block_q8_1_mmq activations. Supports
// dense, batched-head, residual-add, fused gate+up GLU (with optional Q8_1_MMQ
// write-back), and routed-MoE products (including pair-GLU up+SwiGLU+Q8_1_MMQ)
// without repacking weights.

#ifndef LLMP_KERNELS_GGML_Q4K_Q80_INT8_MMA_CUH_
#define LLMP_KERNELS_GGML_Q4K_Q80_INT8_MMA_CUH_

#include <cuda_runtime.h>

#include <cstddef>

#include "mmq.cuh"

namespace llmp::kernels::ggml {

// Minimum opt-in shared memory per block required by the 128x128 INT8 MMA
// kernels (largest instantiation is 96 KiB + 512 B for MoE IDs).
inline constexpr std::size_t kInt8MmaMinSmemBytes = (96U * 1024U) + 512U;

// Returns true when LaunchQ4KQ80Int8Mma can run `args` on `device_cc` and
// `args` is in a measured profitable regime.
bool CanUseQ4KQ80Int8Mma(int device_cc, const mmq_args& args, bool dst_bf16 = false);

// Launches the pipelined INT8 MMA kernel for Q4_0, Q4_1, Q5_0, Q5_1, Q2_K,
// Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, IQ4_NL, or IQ4_XS. When `dst_bf16` is true (routed-MoE down),
// `args.dst` points to a BF16 buffer with element strides. When `dst_used > 0`
// on a routed-MoE launch (`args.ids_dst != nullptr`) whose token stride
// `args.stride_channel_dst` exceeds `dst_used * args.nrows_dst`, each flat
// `token * dst_used + slot` index is mapped to its strided token offset.
cudaError_t LaunchQ4KQ80Int8Mma(const mmq_args& args, cudaStream_t stream, bool dst_bf16 = false,
                                int dst_used = 0);

// Launches the routed-MoE pair-GLU up kernel: computes `up`, reads precomputed
// F32 `gate`, applies `glu_op(gate, up, limit)`, and writes either F32 `dst`
// or compact `q8_dst` (`mmq_q8_1_ds_layout` D4/DS4/D2S6).
cudaError_t LaunchQ4KQ80Int8MmaPairGluUp(const mmq_args& args, const float* gate,
                                         ggml_glu_op glu_op, float limit, void* q8_dst,
                                         int q8_dst_layout, cudaStream_t stream);

}  // namespace llmp::kernels::ggml

#endif  // LLMP_KERNELS_GGML_Q4K_Q80_INT8_MMA_CUH_
