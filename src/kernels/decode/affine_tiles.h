// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// When an affine product's vector templates take the tensor-core form
// (VectorPath::kAuto and kAutoRows, launch.h): each device's measured table
// (DevThresh, docs/experiments/m35-devthresh/README.md). Host-only and
// vendor-free, so the CPU tests check the rule the launcher applies.

#ifndef LLMP_KERNELS_DECODE_AFFINE_TILES_H_
#define LLMP_KERNELS_DECODE_AFFINE_TILES_H_

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <limits>

namespace llmp::kernels::decode {

// One form's measured thresholds on one architecture: the product's codes
// (N K / 2 bytes, twice for a GLU) an SM from which the tiles ran at least
// 1.05 times the F32 kernel's speed, or faster in all 3 passes, at each
// measured row count (1, 2, 4, 8 and 16). Each value is the smallest
// measured passing size above that row's largest failing one, so no
// unmeasured size between them takes the tiles; kAffineTilesNever where no
// measured size passed. The form is a chunk's groups (1 for groups of 128,
// 2 for 64, 4 for 32), whether the weight is MLX's offset form (BF16 biases,
// no zero points; AWQ and GPTQ measured with zero points) and the kind: a
// plain product, a GLU of one shared input, or an act-order GLU of two
// gathered inputs (D-133). Since F11-2d one kernel (F16 tiles, the input
// prepared once) serves F16 and BF16 models alike: a form's value is the
// larger of its AWQ (F16 model) and GPTQ (BF16 model) measurements.
inline constexpr std::uint32_t kAffineTilesNever = std::numeric_limits<std::uint32_t>::max();
inline constexpr std::array<std::uint32_t, 5> kAffineTilesRows{1, 2, 4, 8, 16};
enum class AffineTilesKind : std::uint8_t { kPlain, kGlu, kGlu2 };
struct AffineTilesData {
  int arch;  // major * 10 + minor
  std::uint32_t groups;
  bool offset;
  AffineTilesKind kind;
  std::array<std::uint32_t, 5> kib_per_sm;  // at kAffineTilesRows
  // F11-2d: from which size the tiles' input prepared once for the product
  // (decode_affine.cu's AffinePrepareKernel and its ring or global read) ran
  // faster than each block preparing its own in all 3 passes or at least
  // 1.05 times as fast (the same rule, the same cells); below it, and where
  // it is kAffineTilesNever, each block prepares its own (the same values).
  std::array<std::uint32_t, 5> prepared_kib_per_sm;
};
inline constexpr std::array kAffineTilesData{
    // sm_121 (GB10, 48 SMs; F11-2d, 3 passes: m35-f11-2d/README.md).
    AffineTilesData{
        121,
        1,
        false,
        AffineTilesKind::kGlu,
        {kAffineTilesNever, 85, 85, 85, 85},
        {kAffineTilesNever, kAffineTilesNever, kAffineTilesNever, kAffineTilesNever, 85}},
    AffineTilesData{
        121,
        1,
        false,
        AffineTilesKind::kGlu2,
        {kAffineTilesNever, 85, 85, 85, 85},
        {kAffineTilesNever, kAffineTilesNever, kAffineTilesNever, kAffineTilesNever, 85}},
    AffineTilesData{121,
                    1,
                    false,
                    AffineTilesKind::kPlain,
                    {682, 85, 85, 5, 5},
                    {kAffineTilesNever, 2389, 682, 5, 5}},
    AffineTilesData{121,
                    2,
                    true,
                    AffineTilesKind::kGlu,
                    {kAffineTilesNever, kAffineTilesNever, 85, 85, 85},
                    {128, 128, 85, 85, 85}},
    AffineTilesData{121,
                    2,
                    true,
                    AffineTilesKind::kPlain,
                    {682, 85, 42, 5, 5},
                    {kAffineTilesNever, kAffineTilesNever, 682, 5, 5}},
    AffineTilesData{121,
                    4,
                    true,
                    AffineTilesKind::kGlu,
                    {kAffineTilesNever, kAffineTilesNever, 85, 85, 85},
                    {85, 1813, 85, 85, 85}},
    AffineTilesData{121,
                    4,
                    true,
                    AffineTilesKind::kPlain,
                    {682, 682, 85, 32, 5},
                    {kAffineTilesNever, 2389, 170, 426, 5}},
    // sm_121 (GB10, 48 SMs), groups of 32, zero points (offset = false; F16e-E4B-CT-SPEED,
    // 3 passes of llmp_decode_templates --case affine_decode --only ct32).
    AffineTilesData{121,
                    4,
                    false,
                    AffineTilesKind::kGlu,
                    {kAffineTilesNever, 533, 85, 85, 85},
                    {kAffineTilesNever, kAffineTilesNever, 4778, kAffineTilesNever,
                     kAffineTilesNever}},
    AffineTilesData{121,
                    4,
                    false,
                    AffineTilesKind::kPlain,
                    {682, 682, 21, 21, 32},
                    {kAffineTilesNever, kAffineTilesNever, 682, kAffineTilesNever,
                     kAffineTilesNever}},
    // sm_86 (RTX 3080 Ti, 80 SMs; F11-2d, 3 passes, one format a pass).
    AffineTilesData{
        86, 1, false, AffineTilesKind::kGlu, {1088, 51, 51, 51, 51}, {51, 51, 51, 51, 51}},
    AffineTilesData{
        86, 1, false, AffineTilesKind::kGlu2, {1088, 51, 51, 51, 51}, {51, 51, 51, 51, 51}},
    AffineTilesData{86,
                    1,
                    false,
                    AffineTilesKind::kPlain,
                    {409, 19, 38, 192, 3},
                    {1433, 12, 1433, kAffineTilesNever, 3}},
    AffineTilesData{
        86, 2, true, AffineTilesKind::kGlu, {2867, 51, 51, 51, 51}, {1088, 1088, 51, 51, 51}},
    AffineTilesData{86, 2, true, AffineTilesKind::kPlain, {409, 102, 6, 6, 3}, {32, 6, 3, 3, 3}},
    AffineTilesData{86,
                    4,
                    true,
                    AffineTilesKind::kGlu,
                    {kAffineTilesNever, 76, 51, 51, 51},
                    {1088, 1088, 51, 51, 51}},
    AffineTilesData{86,
                    4,
                    true,
                    AffineTilesKind::kPlain,
                    {409, 409, 102, 192, 6},
                    {1433, 544, 6, kAffineTilesNever, 3}},
    // sm_86 (RTX 3080 Ti, 80 SMs), groups of 32, zero points (offset = false; F16e-E4B-CT-SPEED,
    // 3 passes of llmp_decode_templates --case affine_decode --only ct32 / ct32.ao).
    AffineTilesData{86,
                    4,
                    false,
                    AffineTilesKind::kGlu,
                    {kAffineTilesNever, 76, 51, 51, 51},
                    {kAffineTilesNever, kAffineTilesNever, 320, 51, 51}},
    AffineTilesData{86,
                    4,
                    false,
                    AffineTilesKind::kGlu2,
                    {kAffineTilesNever, 2867, 51, 51, 51},
                    {1088, 320, 51, 51, 51}},
    AffineTilesData{86,
                    4,
                    false,
                    AffineTilesKind::kPlain,
                    {409, 256, 160, 160, 25},
                    {1433, 32, 3, kAffineTilesNever, 3}},
};

// Long-K plain products (k >= min_k, matching templates.cuh's kPipelinedVectorK = 8192):
// where the F32 pipelined VectorKernel loses to tensor-core tiles at every measured
// K >= 8192 shape from 85 KiB/SM (1.23x-1.52x at 1 row, 1.63x-1.89x at 2 rows,
// 2.17x-2.43x at 4 rows on sm_121 for groups = 4, offset = false), even below the
// short-K crossover set by wide-N/short-K shapes.
struct AffineTilesLongKData {
  int arch;
  std::uint32_t groups;
  bool offset;
  AffineTilesKind kind;
  std::uint64_t min_k;
  std::array<std::uint32_t, 5> kib_per_sm;
};
inline constexpr std::array kAffineTilesLongKData{
    AffineTilesLongKData{
        121, 4, false, AffineTilesKind::kPlain, 8192, {85, 85, 21, 21, 32}},
};

// The threshold (KiB an SM) a product of `rows` rows takes. By rows
// (kAutoRows, a declaration that is not row-invariant): the larger of the
// measured row counts around `rows` (3 takes 2's and 4's), so both
// neighbours passed. Row-blind (kAuto, every D-092 verify plan's): the
// largest at any row, so the weight's kernel is the same at every batch
// (F11-2b's rule).
constexpr std::uint32_t AffineTilesKiBPerSm(const std::array<std::uint32_t, 5>& kib_per_sm,
                                            std::uint32_t rows, bool by_rows) {
  if (!by_rows) return std::ranges::max(kib_per_sm);
  if (rows < 1 || rows > kAffineTilesRows.back()) return kAffineTilesNever;
  const auto at = [&](std::uint32_t r) {
    return kib_per_sm[static_cast<std::size_t>(std::countr_zero(r))];
  };
  return std::max(at(std::bit_floor(rows)), at(std::bit_ceil(rows)));
}
constexpr std::uint32_t AffineTilesKiBPerSm(const AffineTilesData& d, std::uint32_t rows,
                                            bool by_rows) {
  return AffineTilesKiBPerSm(d.kib_per_sm, rows, by_rows);
}

// A one-row step takes the same path under either rule: a D-092 verify plan
// (row-blind, k rows) then computes each row as the one-row decode it
// checks (by rows) does.
constexpr bool AffineTilesOneRowAgrees() {
  return std::ranges::all_of(kAffineTilesData, [](const AffineTilesData& d) {
           return AffineTilesKiBPerSm(d, 1, true) == AffineTilesKiBPerSm(d, 1, false);
         }) &&
         std::ranges::all_of(kAffineTilesLongKData, [](const AffineTilesLongKData& d) {
           return AffineTilesKiBPerSm(d.kib_per_sm, 1, true) ==
                  AffineTilesKiBPerSm(d.kib_per_sm, 1, false);
         });
}
static_assert(AffineTilesOneRowAgrees());

// Whether a product of `codes` bytes takes the tiles on a device of `arch`
// with `sms` SMs; a device, form or kind without a table keeps the F32
// kernel.
constexpr bool AffineTilesRule(int arch, int sms, std::uint32_t groups, bool offset,
                               AffineTilesKind kind, std::uint64_t codes, std::uint32_t rows,
                               bool by_rows, std::uint64_t k = 0) {
  if (sms < 1) return false;
  if (k != 0) {
    for (const AffineTilesLongKData& d : kAffineTilesLongKData) {
      if (d.arch != arch || d.groups != groups || d.offset != offset || d.kind != kind ||
          k < d.min_k)
        continue;
      const std::uint32_t kib = AffineTilesKiBPerSm(d.kib_per_sm, rows, by_rows);
      return kib != kAffineTilesNever &&
             codes >= std::uint64_t{kib} * 1024U * static_cast<std::uint64_t>(sms);
    }
  }
  for (const AffineTilesData& d : kAffineTilesData) {
    if (d.arch != arch || d.groups != groups || d.offset != offset || d.kind != kind) continue;
    const std::uint32_t kib = AffineTilesKiBPerSm(d, rows, by_rows);
    return kib != kAffineTilesNever &&
           codes >= std::uint64_t{kib} * 1024U * static_cast<std::uint64_t>(sms);
  }
  return false;
}

// XM8b: the input form measured at every row count 1-8 (not by the row pair's
// neighbours) for the groups-1 forms (AWQ, GPTQ, act-order GPTQ) on sm_121,
// where the end-to-end A/B (Llama 3.3 70B AWQ and GPTQ, 8 slots) covered rows
// up to 8. Other forms (MLX's groups 2 and 4), other devices (sm_86: no
// end-to-end A/B) and rows 9-15 keep kAffineTilesData's values, by the
// neighbouring rows' larger.
struct AffinePreparedRowsData {
  int arch;
  std::uint32_t groups;
  bool offset;
  AffineTilesKind kind;
  std::array<std::uint32_t, 8> prepared_kib_per_sm;  // rows 1 to 8
};
inline constexpr std::array kAffinePreparedRowsData{
    AffinePreparedRowsData{121,
                           1,
                           false,
                           AffineTilesKind::kGlu,
                           {kAffineTilesNever, kAffineTilesNever, kAffineTilesNever,
                            kAffineTilesNever, kAffineTilesNever, kAffineTilesNever, 85, 85}},
    AffinePreparedRowsData{
        121,
        1,
        false,
        AffineTilesKind::kGlu2,
        {kAffineTilesNever, kAffineTilesNever, kAffineTilesNever, 85, 85, 85, 85, 85}},
    AffinePreparedRowsData{121,
                           1,
                           false,
                           AffineTilesKind::kPlain,
                           {kAffineTilesNever, 2389, 2389, 682, 2389, 5, 5, 5}},
};

// Whether a tensor-core product of `codes` bytes and `rows` rows prepares its
// input once (F11-2d): by the measured rows around `rows`, as the by-rows
// rule (the input form never changes a value, so the row-blind rule does
// not apply), or by the row count's own measurement at 1-8 rows where
// kAffinePreparedRowsData has one; a device, form or kind without a table
// prepares in each block.
constexpr bool AffinePreparedRule(int arch, int sms, std::uint32_t groups, bool offset,
                                  AffineTilesKind kind, std::uint64_t codes, std::uint32_t rows) {
  if (sms < 1 || rows < 1 || rows > kAffineTilesRows.back()) return false;
  const auto prepared = [&](std::uint32_t kib) {
    return kib != kAffineTilesNever &&
           codes >= std::uint64_t{kib} * 1024U * static_cast<std::uint64_t>(sms);
  };
  if (rows <= 8U) {
    for (const AffinePreparedRowsData& d : kAffinePreparedRowsData) {
      if (d.arch == arch && d.groups == groups && d.offset == offset && d.kind == kind)
        return prepared(d.prepared_kib_per_sm[rows - 1U]);
    }
  }
  for (const AffineTilesData& d : kAffineTilesData) {
    if (d.arch != arch || d.groups != groups || d.offset != offset || d.kind != kind) continue;
    const auto at = [&](std::uint32_t r) {
      return d.prepared_kib_per_sm[static_cast<std::size_t>(std::countr_zero(r))];
    };
    return prepared(std::max(at(std::bit_floor(rows)), at(std::bit_ceil(rows))));
  }
  return false;
}

// XM8b: whether a plain tensor-core product past one n-tile (five or more
// rows: ten or more input columns) runs 32 output rows a warp (two m-tiles
// sharing each input fragment; one block an SM) instead of 16. Each value is
// the smallest K measured faster by at least 1.05 (disjoint ranges) at every
// row count 5-8 above the largest K measured not faster
// (docs/experiments/m35-xm8b/README.md): its prepared input outgrows what the
// 16-row form keeps near the SM, so every warp re-reads it from L2.
// kAffineTilesNever: never (GLUs, MLX groups of 32, and devices without a
// measurement).
struct AffineWideData {
  int arch;
  std::uint32_t groups;
  bool offset;
  std::uint32_t min_k;
};
inline constexpr std::array kAffineWideData{
    // sm_121 (GB10): Llama 3.3 70B down_proj (K 28672) wins at rows 5-8 in AWQ, GPTQ,
    // act-order GPTQ (groups 1) and MLX g64 (groups 2); K 2560-17408 lose
    // (Llama q_proj K 8192, Qwen3.8-27B down_proj K 17408: within 1.05 or slower).
    AffineWideData{121, 1, false, 28672},
    AffineWideData{121, 2, true, 28672},
    // sm_86 (RTX 3080 Ti): none; 32 rows lose at 6-8 rows at K 8192-28672 in every form.
};
constexpr bool AffineWideRule(int arch, int sms, std::uint32_t groups, bool offset,
                              AffineTilesKind kind, std::uint64_t k, std::uint32_t rows) {
  if (sms < 1 || kind != AffineTilesKind::kPlain || rows < 5 || rows > 8) return false;
  for (const AffineWideData& d : kAffineWideData) {
    if (d.arch == arch && d.groups == groups && d.offset == offset) return k >= d.min_k;
  }
  return false;
}

}  // namespace llmp::kernels::decode

#endif  // LLMP_KERNELS_DECODE_AFFINE_TILES_H_
