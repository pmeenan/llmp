// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Shared device/host helpers for the split llmp_ops*.cu translation units.

#ifndef LLMP_KERNELS_GGML_LLMP_OPS_COMMON_CUH_
#define LLMP_KERNELS_GGML_LLMP_OPS_COMMON_CUH_

#include "ggml.h"

namespace llmp::kernels::ggml {

static __device__ __forceinline__ float WarpSum32(float v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, mask);
  }
  return v;
}

inline bool IsStaticWeightTensor(const ggml_tensor* t) {
  return t != nullptr && t->op == GGML_OP_NONE && t->view_src == nullptr &&
         (t->flags & GGML_TENSOR_FLAG_INPUT) == 0;
}

}  // namespace llmp::kernels::ggml

#endif  // LLMP_KERNELS_GGML_LLMP_OPS_COMMON_CUH_
