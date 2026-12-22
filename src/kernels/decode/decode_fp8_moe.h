// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Block-FP8 (Fp8ScaledSplit) MoE grouped decode GEMV (plain & fused GLU) and
// native kHwFp8 Tensor-Core (m16n8k32.row.col.f32.e4m3.e4m3.f32) grouped
// prefill GEMM (plain & fused GLU).

#ifndef LLMP_KERNELS_DECODE_DECODE_FP8_MOE_H_
#define LLMP_KERNELS_DECODE_DECODE_FP8_MOE_H_

#include <cstdint>

#include "kernels/decode/launch.h"

namespace llmp::kernels::decode {

// Transient scratch bytes required by LaunchFp8GroupedW8A8 /
// LaunchFp8GroupedGluW8A8 for per-row per-128-group E4M3 activation
// quantization (a_q [x_rows, k] + a_sc [x_rows, ceil(k / 128)]).
// Returns 0 if k is not a positive multiple of 64 or x_rows == 0.
// (Block-128 weights additionally enforce k % 128 == 0 in Fp8MmaOperandFits;
// per-tensor weights accept any 64-aligned K, handling the odd 64-elem tail.)
constexpr std::uint64_t Fp8GroupedW8A8ScratchBytes(std::uint64_t x_rows, std::uint64_t k) {
  if (x_rows == 0 || k == 0 || (k & 63U) != 0U) return 0U;
  const std::uint64_t q_bytes = ((x_rows * k) + 255ULL) & ~255ULL;
  const std::uint64_t sc_bytes =
      ((x_rows * ((k + 127ULL) >> 7U) * sizeof(float)) + 255ULL) & ~255ULL;
  return q_bytes + sc_bytes;
}

// Packed payload bytes written into the live intermediate F32 activation buffer
// by fp8_sorted_out: a_q [pairs, k] + a_sc [pairs, k/128] + pair_out [pairs].
// Preserving pair_out inside the live activation buffer allows a downstream
// fp8_sorted_in consumer to recover the exact sorted-row -> output-slot mapping
// even if an intervening op invalidates/clobbers route scratch and forces
// RouteKernel to re-run (whose atomicAdd scatter order is non-deterministic).
constexpr std::uint64_t Fp8SortedPayloadBytes(std::uint64_t pairs, std::uint64_t k) {
  const std::uint64_t base = Fp8GroupedW8A8ScratchBytes(pairs, k);
  if (base == 0U) return 0U;
  return base + (pairs * sizeof(std::int32_t));
}

// Grouped MoE product (Template::kGrouped) for Fp8ScaledSplit:
// - Decode (1..8 tokens via by_rows / force_vector): streaming warp-level GEMV.
// - Prefill (tile_rows == 64, a.fp8_w8a8): native kHwFp8 m16n8k32 W8A8 grouped
//   GEMM (supporting F32/BF16 SMEM-staged coalesced output and pre-quantized
//   contiguous expert-sorted input via a.fp8_sorted_in).
// - Fallback: generic LaunchGrouped<Fp8ScaledSplit> (BF16 MMA pipe / tiles).
Status LaunchFp8ScaledGrouped(const Args& a, Stream stream);

// Fused Gate+Up+GLU MoE product (Template::kGroupedGlu) for Fp8ScaledSplit:
// - Decode (1..8 tokens via by_rows / force_vector): streaming warp-level fused
//   Gate+Up+GLU GEMV.
// - Prefill (tile_rows == 64, a.fp8_w8a8): native kHwFp8 m16n8k32 W8A8 fused
//   Gate+Up+GLU grouped GEMM (with optional inline 128-col E4M3 quantization
//   in contiguous expert-sorted order via a.fp8_sorted_out).
// - Fallback: generic LaunchGroupedGlu<Fp8ScaledSplit> (BF16 MMA pipe).
Status LaunchFp8ScaledGroupedGlu(const Args& a, Stream stream);

// Fused down + weighted combine (Template::kGroupedCombine) for Fp8ScaledSplit:
// - Initializes F32 y [outputs, y_rows] with optional shared * sigmoid(gate) or
//   zero, then runs native kHwFp8 W8A8 grouped GEMM with SMEM-staged coalesced
//   red.global.add.f32 weighted scatter-add.
Status LaunchFp8ScaledGroupedCombine(const Args& a, Stream stream);

}  // namespace llmp::kernels::decode

#endif  // LLMP_KERNELS_DECODE_DECODE_FP8_MOE_H_
