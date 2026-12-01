// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#ifndef LLMP_KERNELS_GGML_ATTENTION_F32_H_
#define LLMP_KERNELS_GGML_ATTENTION_F32_H_
#include <cstdint>
#include <expected>
#include <string_view>

#include "ggml.h"
#include "kernels/ggml/tensors.h"
namespace llmp::kernels::ggml {
class LaunchContext;
inline constexpr std::string_view kAttentionF32 = "ggml.flash_attn_ext.f32_mma_d128";
inline constexpr std::string_view kAttentionF32D64 = "llmp.flash_attn.f32_d64";
inline constexpr std::string_view kAttentionF16KvD64 = "llmp.flash_attn.f16kv_d64";
inline constexpr std::string_view kAttentionTf32 = "llmp.flash_attn.tf32";
struct AttentionF32Plan {
  std::uint64_t cells = 0, rows = 0, kv_bytes = 0, mask_bytes = 0, packing_bytes = 0;
  // Three fills, three conversions, mask scan, attention and possible fixup.
  static constexpr std::uint64_t kLaunchBound = 9;
};
std::expected<AttentionF32Plan, KernelFailure> CheckAttentionF32(const ggml_tensor* node);
std::expected<std::uint64_t, KernelFailure> PlanAttentionF32(const LaunchContext& launch,
                                                             const ggml_tensor* node);
std::expected<void, KernelFailure> AttentionF32(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> CheckAttentionF32D64(const ggml_tensor* node);
std::expected<std::uint64_t, KernelFailure> PlanAttentionF32D64(const LaunchContext& launch,
                                                                const ggml_tensor* node);
std::expected<void, KernelFailure> AttentionF32D64(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> CheckAttentionF16KvD64(const ggml_tensor* node);
std::expected<std::uint64_t, KernelFailure> PlanAttentionF16KvD64(const LaunchContext& launch,
                                                                  const ggml_tensor* node);
std::expected<void, KernelFailure> AttentionF16KvD64(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> CheckAttentionTf32(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckAttentionTf32(const ggml_tensor* node,
                                                      const ggml_tensor* bf16_out);
std::expected<void, KernelFailure> AttentionTf32(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> AttentionTf32(LaunchContext& launch, ggml_tensor* node,
                                                 ggml_tensor* bf16_out);
// llmp_ops.h AttentionMaskPack's and QkAttention's launchers.
std::expected<void, KernelFailure> RunAttentionMaskPack(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RunQkAttention(LaunchContext& launch, ggml_tensor* node);
}  // namespace llmp::kernels::ggml
#endif
