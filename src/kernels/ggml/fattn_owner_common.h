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
#include "kernels/ggml/ops.h"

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
  if (cells <= 0 || (cells % 256 != 0)) return false;
  if (!std::isfinite(softcap) || softcap < 0.0F) return false;
  if (kd == 192 && vd == 128) return softcap == 0.0F;
  if (kd != vd) return false;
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
  return softcap == 0.0F || kd == 128 || kd == 256 || kd == 512;
}

// Group-16 decode tile (Columns = 1, Group = 16) for asymmetric DKQ=192,
// DV=128 at GQA ratios divisible by 16 (e.g., 64 Q / 4 KV).
inline bool OwnerCommonGrouped16Decode(std::int64_t kd, std::int64_t vd, std::int64_t rows,
                                       std::int64_t q_heads, std::int64_t kv_heads, float softcap) {
  if (kd != 192 || vd != 128 || rows != 1 || softcap != 0.0F || kv_heads <= 0 ||
      q_heads % kv_heads != 0)
    return false;
  return (q_heads / kv_heads) % 16 == 0;
}

// The decode tile of eight query heads of one KV head (no softcap): the owner
// MMA's grouped form, which reads each KV head's cells once for its eight heads.
// Head size 64 uses one row. Head size 128 covers 1..16 rows at a GQA ratio
// divisible by eight. Head size 512 at
// a multiple of 8 and head size 256 at any ratio above 4 (not a multiple of 8,
// e.g. Qwen3.8-27B's 24 over 4) for 1..8 rows per owner (matching solo decode
// and multi-row speculative verify on Gemma 4 12B/26B-A4B/31B and Qwen3.8-27B).
// Sinks need whole groups (OwnerCommonGroupedWhole).
inline int OwnerCommonGrouped8Columns(std::int64_t rows) {
  if (rows <= 1) return 1;
  if (rows <= 2) return 2;
  if (rows <= 4) return 4;
  return 8;
}
inline bool OwnerCommonGroupedDecode(std::int64_t kd, std::int64_t vd, std::int64_t rows,
                                     std::int64_t q_heads, std::int64_t kv_heads, float softcap) {
  if (rows < 1 || rows > (kd == 128 ? 16 : 8) || softcap != 0.0F || kv_heads <= 0 ||
      q_heads % kv_heads != 0)
    return false;
  const std::int64_t ratio = q_heads / kv_heads;
  if (kd == 192 && vd == 128) return rows == 1 && ratio % 8 == 0 && ratio % 16 != 0;
  if (vd != kd) return false;
  // Head size 256 at a multiple of 8 keeps its 1-row path (Gemma 4 E2B's 8 over
  // 1 group-one tile; DeepSeek-V4 MQA 64 over 1 uses OwnerMqaSplitK at 1 row),
  // while multi-row verify (rows = 2..8) uses Group = 8 to avoid 8x KV rereads.
  // Head size 512 at a multiple of 8 (Gemma 4 12B/26B-A4B/31B global layers)
  // and head size 256 at GQA 5..7 (Qwen3.8-27B) support 1..8 rows per owner.
  if ((kd == 128 && ratio % 8 == 0) || (rows == 1 && kd == 64 && ratio > 4)) return true;
  return (kd == 512 && ratio % 8 == 0) || (kd == 256 && ratio > 4 && (ratio % 8 != 0 || rows >= 2));
}
// Multi-row MQA Split-K (D = 512, kv_heads = 1, q_heads = 64, rows = 1..4,
// no softcap, optional sinks): allows multi-row speculative verify with sinks
// in FlashAttnOwnerRootsCommon and single-owner FlashAttnMma.
inline bool OwnerCommonMqaMultiRowEligible(std::int64_t kd, std::int64_t vd, std::int64_t rows,
                                           std::int64_t q_heads, std::int64_t kv_heads,
                                           float softcap) {
  return kd == 512 && vd == 512 && rows >= 1 && rows <= 4 && q_heads == 64 && kv_heads == 1 &&
         softcap == 0.0F;
}

// Whether the grouped tile's groups are whole (its sinks are read from each
// group's first head, RE-030).
inline bool OwnerCommonGroupedWhole(std::int64_t q_heads, std::int64_t kv_heads) {
  return kv_heads > 0 && q_heads % kv_heads == 0 && (q_heads / kv_heads) % 8 == 0;
}

// Group-4 tile (Group = 4; Columns = 2 for rows <= 2, Columns = 4 for rows <= 4,
// Columns = 8 for rows <= 8) for head sizes 256 and 512 at GQA ratio 4 (no
// softcap): reads each KV head's cells once for its four query heads instead of
// four times over in the group-one tile (matching fattn_mma_group4.cu's
// DECL_FATTN_MMA_F16_CASE(D, D, C, 4)).
inline int OwnerCommonGrouped4Columns(std::int64_t rows) {
  if (rows <= 2) return 2;
  if (rows <= 4) return 4;
  return 8;
}
inline bool OwnerCommonGrouped4Decode(std::int64_t kd, std::int64_t vd, std::int64_t rows,
                                      std::int64_t q_heads, std::int64_t kv_heads, float softcap) {
  if (vd != kd || rows < 1 || rows > 8 || softcap != 0.0F || kv_heads <= 0 ||
      q_heads % kv_heads != 0)
    return false;
  const std::int64_t ratio = q_heads / kv_heads;
  return (kd == 256 || kd == 512) && ratio == 4;
}

// Group-2 tile (Group = 2; Columns = 4 for rows <= 4, Columns = 8 for rows <= 8)
// for head sizes 256 and 512 at GQA ratio 2 and 1..8 rows per owner (no softcap):
// reads each KV head's cells once for its two query heads instead of twice over
// in the group-one tile (e.g. Gemma 4 26B-A4B and 31B sliding layers during
// multi-owner 1-row draft/decode fallback and multi-row speculative verify).
inline int OwnerCommonGrouped2Columns(std::int64_t rows) { return rows <= 4 ? 4 : 8; }
inline bool OwnerCommonGrouped2Decode(std::int64_t kd, std::int64_t vd, std::int64_t rows,
                                      std::int64_t q_heads, std::int64_t kv_heads, float softcap) {
  if (vd != kd || rows < 1 || rows > 8 || softcap != 0.0F || kv_heads <= 0 ||
      q_heads % kv_heads != 0)
    return false;
  const std::int64_t ratio = q_heads / kv_heads;
  return (kd == 256 || kd == 512) && ratio == 2;
}

// Where owner attention with a score scale other than 1 pays (slice AttnSeg,
// docs/experiments/m35-attnseg): the dense decoders' decode joins every
// request's attention into owner-root nodes only on the grouped MMA tile and
// while the widest owner's read (the joined mask's cells) is at most 4,096.
// Measured against each request's own attention on the GB10 (Llama 3.3 70B,
// D128 64 over 8): 2.96x to 4.02x at 1,152 cells, 1.11x at 4,096; at 8,192
// and 32,768 cells (where each request's own attention is already the
// grouped tensor-core kernel) and with one owner at 8,192 among short ones,
// 1.00x to 1.02x, below the 1.05x a speed-only path must win by. One query
// head a column (GQA 4, 7) and the runtime kernel lose (0.25x to 0.61x on
// the RTX 3080 Ti), so those keep their per-request attention; the grouped
// tile at head size 64 has no scaled adopter measured and keeps it too. Scale-1
// adopters (Gemma's, gpt-oss's and Muse's owners) keep their own selections.
// Where a decode step's owners keep their own attention at any score scale
// (F7d, docs/experiments/m35-f7d-llama4-nvfp4-batched): at head size 128 and
// one row an owner, a GQA ratio the grouped tile cannot take runs the
// group-one tile, which reads each K/V cell once per query head. Against
// each request's own attention on the GB10 (Llama 4 Scout's 40 query heads
// over 8, two and four owners, 1,280 to 8,192 cells; two runs of
// llmp_owner_attention_corridor_bench, job f7d-oa) the joined node was 1.6x
// to 4.9x slower, ranges disjoint, as AttnSeg measured for GQA 4 (D128 32
// over 8: 0.26x to 0.48x) and GQA 7 (28 over 4). Only that measured span of
// ratios, 4 to 7 (6 lies between measured ratios; each extra query head
// rereads the cells), refuses: ratios 2 and 3 (Gemma 3 27B's 32 over 16),
// ratios past 8, other head sizes and softcapped scores are not measured and
// keep their one-row selections. For multiple rows the measured loss is limited
// to the 16-row D128 drafter with four query heads per KV head.
inline constexpr std::int64_t kOwnerGroupOneLosesMinRatio = 4;
inline constexpr std::int64_t kOwnerGroupOneLosesMaxRatio = 7;
inline bool OwnerCommonGroupOneDecodeLoses(std::int64_t kd, std::int64_t vd, std::int64_t rows,
                                           std::int64_t q_heads, std::int64_t kv_heads,
                                           float softcap) {
  if (kd != 128 || vd != kd || rows < 1 || softcap != 0.0F || kv_heads <= 0 ||
      q_heads % kv_heads != 0)
    return false;
  const std::int64_t ratio = q_heads / kv_heads;
  if (rows > 1) return rows == 16 && ratio == 4;
  return ratio >= kOwnerGroupOneLosesMinRatio && ratio <= kOwnerGroupOneLosesMaxRatio;
}
inline bool OwnerCommonD64SplitKDecode(std::int64_t kd, std::int64_t vd, std::int64_t rows,
                                       std::int64_t q_heads, std::int64_t kv_heads, float softcap) {
  if (kd != 64 || vd != 64 || rows != 1 || softcap != 0.0F || kv_heads <= 0 ||
      q_heads % kv_heads != 0)
    return false;
  const std::int64_t ratio = q_heads / kv_heads;
  return (ratio % 2) == 0;
}
inline constexpr std::int64_t kOwnerScaledMaxCells = 4096;
inline bool OwnerCommonScaledPays(std::int64_t kd, std::int64_t vd, std::int64_t rows,
                                  std::int64_t q_heads, std::int64_t kv_heads, float softcap,
                                  bool mma_compiled, std::int64_t cells, std::int64_t cohort,
                                  bool has_sinks = false) {
  // OwnerAttentionMatch chunks any cohort >= 2 into groups of up to 4 owners
  // (OwnerCohortCarrierValid enforces the uint8_t cohort <= 255 parameter bound);
  // kOwnerScaledMaxCells (4,096) is the measured crossover where solo grouped
  // MMA catches up at 8,192 cells.
  const bool head = kd == 128 || kd == 64 || kd == 256 || (kd == 192 && vd == 128);
  return mma_compiled && rows == 1 && head && cells > 0 && cells <= kOwnerScaledMaxCells &&
         cohort >= 2 &&
         (OwnerCommonGroupedDecode(kd, vd, rows, q_heads, kv_heads, softcap) ||
          OwnerCommonGrouped16Decode(kd, vd, rows, q_heads, kv_heads, softcap) ||
          (!has_sinks && OwnerCommonD64SplitKDecode(kd, vd, rows, q_heads, kv_heads, softcap)));
}

// Whether a 1-row decode mask may carry exact height 1 (instead of 32-row
// padded): safe whenever the dispatched pre-pass and attention kernel read
// only row 0 (columns == 1), such as QSA layers (exact_masks = true).
inline bool OwnerCommonExactDecodeMaskSupported(std::int64_t kd, std::int64_t vd, std::int64_t rows,
                                                std::int64_t q_heads, std::int64_t kv_heads,
                                                float softcap, bool has_sinks) {
  if (rows != 1 || kv_heads <= 0 || q_heads <= 0 || q_heads % kv_heads != 0) return false;
  if (OwnerCommonGroupedDecode(kd, vd, rows, q_heads, kv_heads, softcap) ||
      OwnerCommonGrouped16Decode(kd, vd, rows, q_heads, kv_heads, softcap)) {
    return true;
  }
  if (has_sinks) return false;
  const std::int64_t ratio = q_heads / kv_heads;
  if (kd == 64 && vd == 64 && softcap == 0.0F && (ratio % 2) == 0) {
    return true;
  }
  if (kd == 128 && vd == 128 && softcap == 0.0F && (ratio == 2 || ratio == 4 || ratio == 8)) {
    return true;
  }
  if ((kd == 256 || kd == 512) && vd == kd &&
      (softcap == 0.0F || (softcap >= 1.0F && softcap <= 1e6F)) &&
      (ratio == 2 || ratio == 4 || (kd == 256 && (ratio == 6 || ratio == 12)) ||
       (kd == 512 && ratio == 8))) {
    return true;
  }
  return false;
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
// Single-owner D=256 GQA=2 Split-K FlashDecoding dispatch sharing the exact
// kernel and per-owner split count with OwnerD256SplitKGroup (C1..C4 parity).
bool SupportsSingleD256Gqa2SplitK(const ggml_tensor* node);
std::expected<FlashAttnPlan, KernelFailure> PlanFlashAttnSingleD256Gqa2SplitK(
    const LaunchContext& launch, const ggml_tensor* node);
std::expected<void, KernelFailure> FlashAttnSingleD256Gqa2SplitK(LaunchContext& launch,
                                                                 ggml_tensor* node);
std::optional<ScopedKey> FlashAttnSingleD256Gqa2SplitKScoped(const LaunchContext& launch,
                                                             const ggml_tensor* node);

// Single-owner D=512 GQA=8 Split-K FlashDecoding dispatch sharing the exact
// kernel with OwnerD256SplitKGroup (Group=8, 8 warps/block, cooperative SMEM).
bool SupportsOwnerD512Gqa8SplitK(const FlashAttnOwners& inputs);
bool SupportsSingleD512Gqa8SplitK(const ggml_tensor* node);
std::expected<FlashAttnPlan, KernelFailure> PlanFlashAttnSingleD512Gqa8SplitK(
    const LaunchContext& launch, const ggml_tensor* node);
std::expected<void, KernelFailure> FlashAttnSingleD512Gqa8SplitK(LaunchContext& launch,
                                                                 ggml_tensor* node);
std::optional<ScopedKey> FlashAttnSingleD512Gqa8SplitKScoped(const LaunchContext& launch,
                                                             const ggml_tensor* node);

// Single-owner MQA (kv_heads == 1, ratio == 64, D = 256/512, optional sinks
// and K == V single-stage SMEM reuse) Split-K FlashDecoding dispatch.
bool SupportsSingleMqaSplitK(const ggml_tensor* node);
std::expected<FlashAttnPlan, KernelFailure> PlanFlashAttnSingleMqaSplitK(
    const LaunchContext& launch, const ggml_tensor* node);
std::expected<void, KernelFailure> FlashAttnSingleMqaSplitK(LaunchContext& launch,
                                                            ggml_tensor* node);
std::optional<ScopedKey> FlashAttnSingleMqaSplitKScoped(const LaunchContext& launch,
                                                        const ggml_tensor* node);

// Single-owner multi-row verify (ne[1] in 2..8, D=256/512) dispatch sharing the
// exact kernel, tile shape, and per-owner Stream-K split count with
// FlashAttnOwnerRootsCommon (C1..C4 verify parity).
bool SupportsSingleOwnerCommonVerify(const ggml_tensor* node);
std::expected<OwnerCommonPlan, KernelFailure> PlanFlashAttnSingleOwnerCommonVerify(
    const LaunchContext& launch, const ggml_tensor* node);
std::expected<void, KernelFailure> FlashAttnSingleOwnerCommonVerify(LaunchContext& launch,
                                                                    ggml_tensor* node);
std::optional<ScopedKey> FlashAttnSingleOwnerCommonVerifyScoped(const LaunchContext& launch,
                                                                const ggml_tensor* node);
}  // namespace llmp::kernels::ggml
#endif  // LLMP_KERNELS_GGML_FATTN_OWNER_COMMON_H_
