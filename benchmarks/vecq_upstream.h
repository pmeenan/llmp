// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// GGML's ordinary MMVQ and SwiGLU for vecq_bench (vecq_upstream.cu). CUDA
// builds only.
#ifndef LLMP_BENCHMARKS_VECQ_UPSTREAM_H_
#define LLMP_BENCHMARKS_VECQ_UPSTREAM_H_

#include <cuda_runtime.h>

#include "ggml.h"

namespace llmp::benchmarks::vecq {
// W [k, n] of `type`, `q8` the columns' Q8_1 rows (each padded to 512
// values), dst F32 [n, columns]; 1..8 columns. False if refused.
bool UpstreamMmvq(ggml_type type, const void* w, const void* q8, float* dst, int k, int n,
                  int columns, cudaStream_t stream);
// GGML's SwiGLU of two F32 [n, columns] products into dst (the kernel a
// GLU's decomposition adds after its two products). False if refused.
bool UpstreamSwiGlu(const float* gate, const float* up, float* dst, int n, int columns,
                    cudaStream_t stream);
// GGML's routed MMVQ (mul_mat_vec_q / mul_mat_vec_q_moe) over F32 activations,
// with optional fused gate, biases, and GLU (glu_op < 0 for none).
bool UpstreamMmvqMoe(ggml_type type, const void* w, const void* gate, const float* w_bias,
                     const float* g_bias, int glu_op, float glu_limit, const float* x_f32,
                     const int* ids, float* dst, int k, int n, int experts, int used, int tokens,
                     bool per_slot, cudaStream_t stream);
// GGML's routed MMQ (ggml_cuda_mul_mat_q) over F32 activations (Q8_1 packing).
bool UpstreamMmqMoe(ggml_type type, const void* w, const float* x_f32, const int* ids, float* dst,
                    int k, int n, int experts, int used, int tokens, bool per_slot,
                    cudaStream_t stream);
// GGML's Q8_1 activation quantization (what llmp.q8_1 launches before llmp.vecq).
bool UpstreamQuantizeQ8(const float* x_f32, void* q8_dst, int k, int rows, cudaStream_t stream);
}  // namespace llmp::benchmarks::vecq

#endif  // LLMP_BENCHMARKS_VECQ_UPSTREAM_H_
