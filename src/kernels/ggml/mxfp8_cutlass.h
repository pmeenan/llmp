// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Forwarding header: the shared CUTLASS MXFP8 product layer lives under
// kernels/device/ so both the GGML and EXL3 kernel modules can use it.

#ifndef LLMP_KERNELS_GGML_MXFP8_CUTLASS_H_
#define LLMP_KERNELS_GGML_MXFP8_CUTLASS_H_

#include "kernels/device/mxfp8_cutlass.h"

namespace llmp::kernels::ggml::mxfp8 {
using namespace llmp::kernels::device::mxfp8;
}  // namespace llmp::kernels::ggml::mxfp8

#endif  // LLMP_KERNELS_GGML_MXFP8_CUTLASS_H_
