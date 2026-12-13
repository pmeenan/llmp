// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Warp-grouped split-KV absorbed MLA kernel for D=576/512, D=320/256 (R = 1..4)
// and NoPE D=512/512 (R >= 1, H_kv = 1, V a view of K's first D_v columns).
// Loads each F16 or split-precision FP8 latent cell once per CTA via
// double-buffered cp.async, skips all-masked 16-cell tiles before issuing
// cp.async, and dots all active query heads in registers with zero head padding
// and clean PDL ordering.

#ifndef LLMP_KERNELS_GGML_FATTN_MLA_DECODE_H_
#define LLMP_KERNELS_GGML_FATTN_MLA_DECODE_H_

#include <expected>

#include "ggml.h"
#include "kernels/ggml/fattn_owner.h"
#include "kernels/ggml/ops_ext.h"

namespace llmp::kernels::ggml {

inline constexpr const char* kFlashAttnOwnersMlaName = "llmp.flash_attn.owner_roots.mla_decode";

// True when `node` is an absorbed MLA shape (D=576/512 or D=320/256 with R in
// 1..4, or NoPE D=512/512 with R in 1..65535; H_kv=1, F16 K with V as K's
// prefix view, F16 mask) handled by the warp-grouped split-KV MMA kernel.
bool SupportsMlaSplitKvDecode(const ggml_tensor* node);

std::expected<FlashAttnMmaPlan, KernelFailure> PlanFlashAttnMlaDecode(const LaunchContext& launch,
                                                                      const ggml_tensor* node);

std::expected<void, KernelFailure> FlashAttnMlaDecode(LaunchContext& launch, ggml_tensor* node);

// Multi-owner absorbed MLA decode (ir FusedKind::kOwnerAttention,
// LlmpOp::kFlashAttnOwners): 1..4 owners, R in 1..4 rows/owner, D=576/512,
// D=512/512, or D=320/256, H_kv=1, F16 K with V as K's prefix view, F16 mask,
// softcap == 0, no sinks. Uses the exact same per-owner split count and
// arithmetic as single-owner FlashAttnMlaDecode (bit-exact to per-segment
// execution).
std::expected<FlashAttnOwners, KernelFailure> FlashAttnOwnersMlaFromNode(ggml_tensor* node);
std::expected<void, KernelFailure> CheckFlashAttnOwnersMlaNode(const ggml_tensor* node);
std::expected<FlashAttnMmaPlan, KernelFailure> PlanFlashAttnOwnersMla(const LaunchContext& launch,
                                                                      const ggml_tensor* node);
std::expected<void, KernelFailure> FlashAttnOwnersMla(LaunchContext& launch, ggml_tensor* node);

}  // namespace llmp::kernels::ggml

#endif  // LLMP_KERNELS_GGML_FATTN_MLA_DECODE_H_
