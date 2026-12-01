// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Warp-grouped split-KV absorbed MLA decode kernel for D=576/512 and D=320/256
// (R = 1..4, H_kv = 1, V a view of K's first D_v columns). Loads each F16 latent
// cell once per CTA via double-buffered cp.async and dots all active query heads
// in registers with zero head padding and clean PDL ordering.

#ifndef LLMP_KERNELS_GGML_FATTN_MLA_DECODE_H_
#define LLMP_KERNELS_GGML_FATTN_MLA_DECODE_H_

#include <expected>

#include "ggml.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/ops_ext.h"

namespace llmp::kernels::ggml {

// True when `node` is an absorbed MLA decode shape (R in 1..4, D=576/512 or
// D=320/256, H_kv=1, F16 K with V as K's prefix view, F16 mask) handled by
// the warp-grouped split-KV decode kernel.
bool SupportsMlaSplitKvDecode(const ggml_tensor* node);

std::expected<FlashAttnMmaPlan, KernelFailure> PlanFlashAttnMlaDecode(const LaunchContext& launch,
                                                                      const ggml_tensor* node);

std::expected<void, KernelFailure> FlashAttnMlaDecode(LaunchContext& launch, ggml_tensor* node);

}  // namespace llmp::kernels::ggml

#endif  // LLMP_KERNELS_GGML_FATTN_MLA_DECODE_H_
