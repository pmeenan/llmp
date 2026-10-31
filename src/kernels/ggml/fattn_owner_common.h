// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_KERNELS_GGML_FATTN_OWNER_COMMON_H_
#define LLMP_KERNELS_GGML_FATTN_OWNER_COMMON_H_

#include <cstdint>
#include <expected>

#include "kernels/ggml/fattn_owner.h"

namespace llmp::kernels::ggml {
inline constexpr const char* kFlashAttnOwnersCommonName = "llmp.flash_attn.owner_roots.mma_common";
// Compiled tile coverage, not model head/slot policy. The ten-source carrier
// holds at most four roots; wider logical cohorts retain their existing recipe.
struct OwnerCommonShape {
  std::uint64_t head = 0, rows = 0, heads = 0, kv_heads = 0, cells = 0, owners = 0;
  float softcap = 0;
};
std::expected<void, KernelFailure> CheckOwnerCommonShape(const OwnerCommonShape& shape);
std::expected<void, KernelFailure> CheckFlashAttnOwnersCommon(const FlashAttnOwners& inputs);
std::expected<FlashAttnOwners, KernelFailure> FlashAttnOwnersCommonFromNode(ggml_tensor* node);
struct OwnerCommonPlan {
  int columns = 0, query_tiles = 0, kv_tiles = 0, gqa = 0, tiles = 0, blocks = 0;
  int threads = 0, blocks_per_sm = 0;
  std::uint64_t shared_bytes = 0, scratch = 0;
};
std::expected<OwnerCommonPlan, KernelFailure> PlanFlashAttnOwnersCommon(
    const LaunchContext& launch, const FlashAttnOwners& inputs);
std::expected<void, KernelFailure> FlashAttnOwnerRootsCommon(LaunchContext& launch,
                                                             const FlashAttnOwners& inputs);
}  // namespace llmp::kernels::ggml
#endif  // LLMP_KERNELS_GGML_FATTN_OWNER_COMMON_H_
