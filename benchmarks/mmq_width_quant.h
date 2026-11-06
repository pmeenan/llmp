// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda_runtime.h>

#include "ggml.h"

namespace llmp::benchmarks::mmq_width {

// GGML's MMQ activation quantization (Q8_1 MMQ layout) of a contiguous
// F32 [k, columns] input into q8, as ggml_cuda_mul_mat_q runs it.
void QuantizeQ8(ggml_type weights, const float* x, void* q8, long k, long columns,
                cudaStream_t stream);

}  // namespace llmp::benchmarks::mmq_width
