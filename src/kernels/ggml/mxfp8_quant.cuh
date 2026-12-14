// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Forwarding header: the shared MXFP8 device quantization helpers live under
// kernels/device/ so both the GGML and EXL3 kernel modules can use them.

#ifndef LLMP_KERNELS_GGML_MXFP8_QUANT_CUH_
#define LLMP_KERNELS_GGML_MXFP8_QUANT_CUH_

#include "kernels/device/mxfp8_quant.cuh"

namespace llmp::kernels::ggml::mxfp8 {
using namespace llmp::kernels::device::mxfp8;
}  // namespace llmp::kernels::ggml::mxfp8

#endif  // LLMP_KERNELS_GGML_MXFP8_QUANT_CUH_
