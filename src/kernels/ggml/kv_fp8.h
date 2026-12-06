// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Opt-in FP8 (OCP E4M3, D-108 / W6) KV cache kernels:
//   llmp.flash_attn_ext.vec_fp8   {flash_attn_ext}  FlashAttnVecFp8
//       Direct FP8 E4M3 KV decode attention with split-K parallelism across
//       KV cells for D in {64, 128, 256, 512}, optional positive logit
//       softcap, and optional F32 sinks.
//   llmp.set_rows.fp8             {set_rows}        SetRowsFp8
//       F32 rows quantized to OCP E4M3 (saturated finite, __NV_E4M3) and
//       stored at I32 or I64 row indices. Zero scratch.
//   llmp.kv_decode.fp8_f16        {cpy}             KvDecodeFp8F16
//       Contiguous OCP E4M3 tensor decoded to packed F16 for multi-row
//       Tensor-Core prefill attention. Zero scratch.

#ifndef LLMP_KERNELS_GGML_KV_FP8_H_
#define LLMP_KERNELS_GGML_KV_FP8_H_

#include <array>
#include <cstdint>
#include <expected>
#include <string_view>

#include "ggml.h"
#include "kernels/ggml/ops.h"

namespace llmp::kernels::ggml {

class LaunchContext;

inline constexpr std::string_view kFlashAttnVecFp8Name = "llmp.flash_attn_ext.vec_fp8";
inline constexpr std::string_view kFlashAttnMlaFp8Name = "llmp.flash_attn_ext.mla_fp8";
inline constexpr std::string_view kSetRowsFp8Name = "llmp.set_rows.fp8";
inline constexpr std::string_view kKvDecodeFp8F16Name = "llmp.kv_decode.fp8_f16";
inline constexpr std::string_view kMlaKvDecodeFp8F16Name = "llmp.mla.kv_decode_fp8_f16";

// 16B-aligned split-precision FP8 latent MLA cell stride:
//   [0, kv_lora):                    c_kv as OCP E4M3 (per-128-ch F32 scale)
//   [kv_lora, kv_lora + 2*rope):     k_rope as exact IEEE F16
//   [+2*rope, +4*(kv_lora/128)):     per-128-ch F32 scales for c_kv
// Rounded up to a multiple of 16 bytes for cp.async.cg alignment
// (656 B for D=576/512; 400 B for D=320/256; 528 B for NoPE 512; 272 B for NoPE 256).
constexpr std::uint64_t MlaFp8CellBytes(std::uint64_t kv_lora, std::uint64_t rope) {
  const std::uint64_t blocks = kv_lora / 128;
  const std::uint64_t raw = kv_lora + (2 * rope) + (4 * blocks);
  return (raw + 15) / 16 * 16;
}

// Explicit GGML op_params tag marking a flash_attn_ext or cpy node whose
// source is split-precision MLA FP8 state (format::EncodingParams::mla_fp8_split).
// Slot 10 is unused by both GGML_OP_FLASH_ATTN_EXT (0..9) and GGML_OP_CPY.
inline constexpr int kMlaFp8SplitParam = 10;
inline void SetMlaFp8Split(ggml_tensor* node) {
  if (node != nullptr) {
    node->op_params[kMlaFp8SplitParam] = 1;
  }
}
inline bool IsMlaFp8Split(const ggml_tensor* node) {
  return node != nullptr && node->op_params[kMlaFp8SplitParam] == 1;
}

struct FlashAttnFp8Plan {
  std::uint32_t splits = 1;
  std::uint64_t pool_bytes = 0;
};

std::expected<void, KernelFailure> CheckFlashAttnVecFp8(const ggml_tensor* node);
std::expected<FlashAttnFp8Plan, KernelFailure> DescribeFlashAttnVecFp8(const LaunchContext& launch,
                                                                       const ggml_tensor* node);
std::expected<FlashAttnPlan, KernelFailure> PlanFlashAttnVecFp8(const LaunchContext& launch,
                                                                const ggml_tensor* node);
std::expected<void, KernelFailure> FlashAttnVecFp8(LaunchContext& launch, ggml_tensor* node);

std::expected<void, KernelFailure> CheckFlashAttnMlaFp8(const ggml_tensor* node);
std::expected<FlashAttnPlan, KernelFailure> PlanFlashAttnMlaFp8(const LaunchContext& launch,
                                                                const ggml_tensor* node);
std::expected<void, KernelFailure> FlashAttnMlaFp8(LaunchContext& launch, ggml_tensor* node);

std::expected<void, KernelFailure> CheckSetRowsFp8(const ggml_tensor* node);
std::expected<void, KernelFailure> SetRowsFp8(LaunchContext& launch, ggml_tensor* node);

bool Fp8KvDecodeStridesValid(std::array<std::uint64_t, 4> ne, std::array<std::uint64_t, 4> nb);

std::expected<void, KernelFailure> CheckKvDecodeFp8F16(const ggml_tensor* node);
std::expected<void, KernelFailure> KvDecodeFp8F16(LaunchContext& launch, ggml_tensor* node);

std::expected<void, KernelFailure> CheckMlaKvDecodeFp8F16(const ggml_tensor* node);
std::expected<void, KernelFailure> MlaKvDecodeFp8F16(LaunchContext& launch, ggml_tensor* node);

}  // namespace llmp::kernels::ggml

#endif  // LLMP_KERNELS_GGML_KV_FP8_H_
