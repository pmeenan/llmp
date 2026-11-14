// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_KERNELS_GGML_FATTN_OWNER_COMMON_H_
#define LLMP_KERNELS_GGML_FATTN_OWNER_COMMON_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <expected>

#include "kernels/ggml/fattn_owner.h"

namespace llmp::kernels::ggml {
inline constexpr const char* kFlashAttnOwnersCommonName = "llmp.flash_attn.owner_roots.mma_common";
// Compiled tile coverage, not model head/slot policy. The carrier (ten sources, eleven with sinks)
// holds at most four roots; wider logical cohorts retain their existing recipe.
struct OwnerCommonShape {
  std::int64_t head = 0;  // alias of kd for existing callers
  std::int64_t kd = 0;
  std::int64_t vd = 0;
  std::int64_t cells = 0;
  std::int64_t batch = 256;
  std::int64_t rows = 0;
  std::int64_t q_heads = 0;
  std::int64_t heads = 0;  // alias of q_heads for existing callers
  std::int64_t kv_heads = 0;
  std::int64_t owners = 0;
  std::int64_t cohort = 0;
  std::int64_t offset = 0;
  float scale = 1.0F;
  float softcap = 0.0F;
  bool bounded_roots = false;
  bool mma_compiled = false;
  std::array<std::int64_t, 4> kv_cells{};
};

inline bool OwnerCohortCarrierValid(std::int64_t cohort, std::int64_t owners, std::int64_t offset) {
  if (cohort < 1 || cohort > 255 || owners < 1 || owners > 4 || offset < 0 || offset >= cohort) {
    return false;
  }
  if (offset % 4 != 0 || offset + owners > cohort) {
    return false;
  }
  if (offset == 0 && cohort == owners) {
    return true;
  }
  if (cohort >= 2 && owners == std::min<std::int64_t>(4, cohort - offset)) {
    return true;
  }
  return false;
}

inline bool OwnerHeadDimValid(std::int64_t d) { return d > 0 && (d % 8 == 0) && d <= 512; }

inline bool OwnerCommonHeadSupported(std::int64_t kd, std::int64_t vd) {
  return OwnerHeadDimValid(kd) && OwnerHeadDimValid(vd);
}

inline bool OwnerCommonMmaCompiled(std::int64_t kd, std::int64_t vd, std::int64_t cells,
                                   float softcap = 0.0F) {
  if (kd != vd || cells <= 0 || (cells % 256 != 0)) return false;
  switch (kd) {
    case 64:
    case 80:
    case 96:
    case 112:
    case 128:
    case 192:
    case 256:
    case 512:
      break;
    default:
      return false;
  }
  if (!std::isfinite(softcap) || softcap < 0.0F) return false;
  if (softcap != 0.0F && kd != 128 && kd != 256 && kd != 512) return false;
  return true;
}

std::expected<void, KernelFailure> CheckOwnerCommonShape(const OwnerCommonShape& shape);
std::expected<void, KernelFailure> CheckFlashAttnOwnersCommon(const FlashAttnOwners& inputs);
std::expected<FlashAttnOwners, KernelFailure> FlashAttnOwnersCommonFromNode(ggml_tensor* node);
std::expected<void, KernelFailure> CheckFlashAttnOwnersCommonNode(const ggml_tensor* node);

struct OwnerCommonPlan {
  int columns = 0, query_tiles = 0, kv_tiles = 0, gqa = 0, tiles = 0, blocks = 0;
  int group = 1;  // query heads a tile (8: head size 128 decode at a ratio of a multiple of 8)
  int threads = 0, blocks_per_sm = 0;
  std::uint64_t shared_bytes = 0, scratch = 0;
};
std::expected<OwnerCommonPlan, KernelFailure> PlanFlashAttnOwnersCommon(
    const LaunchContext& launch, const FlashAttnOwners& inputs);
std::expected<void, KernelFailure> FlashAttnOwnerRootsCommon(LaunchContext& launch,
                                                             const FlashAttnOwners& inputs);
}  // namespace llmp::kernels::ggml
#endif  // LLMP_KERNELS_GGML_FATTN_OWNER_COMMON_H_
