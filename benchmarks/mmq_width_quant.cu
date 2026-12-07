// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// GGML's activation quantization for MMQ alone (quantize.cu), for
// mmq_width_bench's split of a product's time: the pass MulMatQ runs
// before its tile kernel, on the same operands.
#include "common.cuh"
#include "mmq_width_quant.h"
#include "quantize.cuh"

namespace llmp::benchmarks::mmq_width {

void QuantizeQ8(ggml_type weights, const float* x, void* q8, long k, long columns,
                cudaStream_t stream) {
  const long padded = GGML_PAD(k, MATRIX_ROW_PADDING);
  quantize_mmq_q8_1_cuda(x, GGML_TYPE_F32, nullptr, q8, weights, k, k, k * columns, k * columns,
                         padded, columns, 1, 1, stream);
}

}  // namespace llmp::benchmarks::mmq_width
