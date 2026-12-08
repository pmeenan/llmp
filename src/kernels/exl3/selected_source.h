// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#ifndef LLMP_KERNELS_EXL3_SELECTED_SOURCE_H_
#define LLMP_KERNELS_EXL3_SELECTED_SOURCE_H_
#include <array>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <string>

#include "kernels/common/selected_operation.h"
#include "kernels/exl3/packed_tuning.h"
namespace llmp::kernels::exl3 {
// Occupancy for kGemvVariants, output F16/F32, row case one/multiple, narrow/wide.
// Queried without allocating payloads or submitting work. It is rechecked
// when the source launch is made; declarations include every rate's facts.
struct GemvCapacity {
  std::array<std::array<std::array<std::array<int, 2>, 2>, 2>, kGemvVariants.size()> blocks{};
  std::uint32_t arch = 121;
  int sms = 48;
  bool operator==(const GemvCapacity&) const = default;
};
std::expected<GemvCapacity, std::string> QueryGemvCapacity(int device);

// The approved frozen G/O profile's selected-operation adapter. It builds
// no model graph and owns no runner: shared IR lowering supplies each exact
// selected product/bias, physical parts, and global activation placement.
// Packed tuning is the authenticated cache, never a new autotuning run.
std::expected<std::shared_ptr<const kernels::SelectedSource>, std::string> SelectedSource(
    FrozenCache cache, std::optional<GemvCapacity> capacity = {},
    std::optional<PackedCapacity> defaults = {}, bool generic = false);
// All existing frozen pin sets plus one distinct occupancy-derived packed source.
// No model identity selects a profile; capabilities prove each physical problem.
std::expected<std::shared_ptr<const kernels::SelectedSource>, std::string> DeviceSelectedSource(
    int device);

// Where the grouped routed MoE product (exl3.device.moe.matmul_id.grouped,
// slice D2f-2b) takes Op::kMatMulId from the per-pair product: from
// kGroupedMinRows tokens (above the fused decode MoE's 8) and from
// kGroupedPairsPerExpert routed pairs an expert on average. The grouped
// product reconstructs every expert's weights once a step, so its cost grows
// with the expert count while the per-pair product's grows with the pairs;
// the ratio is their measured crossover on Gemma 4 26B-A4B (128 experts, 8 a
// token, both EXL3 rates): 0.85-0.87x at 32 tokens (2 pairs an expert),
// 1.56-1.62x at 64 (4) and 8.8-9.1x at 512 (32)
// (docs/experiments/m35-d2f2b-moe-prefill/).
inline constexpr std::uint64_t kGroupedMinRows = 9;
inline constexpr std::uint64_t kGroupedPairsPerExpert = 4;
// The heavy-expert tier of the fused prefill MoE (exl3.device.moe.fused,
// heavy_moe.h; slice D2f-2e): an expert routed more than this many rows in a
// call is reconstructed to F16 and multiplied by a grouped GEMM, the others
// stay on the fused kernel, as ExLlamaV3's caller splits them at its
// fused_rows. One bound for each codebook (HeavyExpertRows keys on the codebook, not on
// the fused kernel's tile shape: 3INST shares MCG's shape but is unmeasured, so 0), measured on the
// GB10 (docs/experiments/m35-d2f2e/; prefill at 512, 2,048 and 8,192 tokens over bounds of 32 to
// 1,024 rows): MCG, whose fused kernel runs every expert in 16-row tiles, gains most at 192-256
// rows (Gemma 4 26B-A4B 4.10 bpw 1.04-1.22x); mul1, with 32- and 64-row tiles, gains at no bound
// (Mistral Small 4 2.03 bpw 0.54-0.99x), so its tier is off. 0 keeps every expert fused.
// MCG now instantiates 32- and 64-row fused tiles alongside mul1 (patch 0016),
// shifting its heavy-tier crossover from 256 to 512 rows (measured on GB10:
// Gemma 4 26B-A4B 2.54/4.10 bpw +6-9% prefill over 256).
// When one reconstructed expert's F16 [gate, up] slab (`4 * width * hidden` bytes)
// fits within half the device's L2 cache, reconstructing once and running CUTLASS
// grouped GEMMs beats repeated 64-row software trellis dequantization passes above
// `kMoeHeavyRowsL2Fit` rows for BOTH MCG and mul1. When the slab exceeds half of L2
// (e.g. Mistral Small 4 H=4096, I=2048 -> 32 MiB > 12 MiB on GB10), fall back to
// the larger-slab codebook thresholds.
inline constexpr int kMoeHeavyRowsL2Fit = 128;
inline constexpr int kMoeHeavyRowsMcg = 512;
inline constexpr int kMoeHeavyRowsMul1 = 0;  // large-slab mul1 and 3INST: off
constexpr int HeavyExpertRowsForShape(format::Codebook codebook, int width, int hidden,
                                      std::uint64_t l2_bytes) {
  if (codebook != format::Codebook::kMcg && codebook != format::Codebook::kMul1) return 0;
  if (l2_bytes > 0 && width > 0 && hidden > 0) {
    const std::uint64_t slab =
        4ULL * static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(hidden);
    if (slab * 2ULL <= l2_bytes) return kMoeHeavyRowsL2Fit;
  }
  if (codebook == format::Codebook::kMcg) return kMoeHeavyRowsMcg;
  if (codebook == format::Codebook::kMul1) return kMoeHeavyRowsMul1;
  return 0;
}
// Overrides all bounds for the calls lowered after it (tests and
// LLMP_DIAGNOSTIC_EXL3_MOE_HEAVY_ROWS): -1 the policy, 0 no heavy tier.
void SetHeavyExpertRowsOverride(int rows);
constexpr bool GroupedRouted(std::uint64_t tokens, std::uint64_t used, std::uint64_t experts) {
  return tokens >= kGroupedMinRows && tokens * used >= kGroupedPairsPerExpert * experts;
}
}  // namespace llmp::kernels::exl3
#endif  // LLMP_KERNELS_EXL3_SELECTED_SOURCE_H_
