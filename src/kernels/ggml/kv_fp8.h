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

#include <cstdint>
#include <expected>
#include <string_view>

#include "ggml.h"
#include "kernels/ggml/ops.h"

namespace llmp::kernels::ggml {

class LaunchContext;

inline constexpr std::string_view kFlashAttnVecFp8Name = "llmp.flash_attn_ext.vec_fp8";
inline constexpr std::string_view kSetRowsFp8Name = "llmp.set_rows.fp8";
inline constexpr std::string_view kKvDecodeFp8F16Name = "llmp.kv_decode.fp8_f16";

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

std::expected<void, KernelFailure> CheckSetRowsFp8(const ggml_tensor* node);
std::expected<void, KernelFailure> SetRowsFp8(LaunchContext& launch, ggml_tensor* node);

std::expected<void, KernelFailure> CheckKvDecodeFp8F16(const ggml_tensor* node);
std::expected<void, KernelFailure> KvDecodeFp8F16(LaunchContext& launch, ggml_tensor* node);

}  // namespace llmp::kernels::ggml

#endif  // LLMP_KERNELS_GGML_KV_FP8_H_
