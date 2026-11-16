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
};

// The threshold (KiB an SM) a product of `rows` rows takes. By rows
// (kAutoRows, a declaration that is not row-invariant): the larger of the
// measured row counts around `rows` (3 takes 2's and 4's), so both
// neighbours passed. Row-blind (kAuto, every D-092 verify plan's): the
// largest at any row, so the weight's kernel is the same at every batch
// (F11-2b's rule).
constexpr std::uint32_t AffineTilesKiBPerSm(const AffineTilesData& d, std::uint32_t rows,
                                            bool by_rows) {
  if (!by_rows) return std::ranges::max(d.kib_per_sm);
  if (rows < 1 || rows > kAffineTilesRows.back()) return kAffineTilesNever;
  const auto at = [&](std::uint32_t r) {
    return d.kib_per_sm[static_cast<std::size_t>(std::countr_zero(r))];
  };
  return std::max(at(std::bit_floor(rows)), at(std::bit_ceil(rows)));
}

// A one-row step takes the same path under either rule: a D-092 verify plan
// (row-blind, k rows) then computes each row as the one-row decode it
// checks (by rows) does.
constexpr bool AffineTilesOneRowAgrees() {
  return std::ranges::all_of(kAffineTilesData, [](const AffineTilesData& d) {
    return AffineTilesKiBPerSm(d, 1, true) == AffineTilesKiBPerSm(d, 1, false);
  });
}
static_assert(AffineTilesOneRowAgrees());

// Whether a product of `codes` bytes takes the tiles on a device of `arch`
// with `sms` SMs; a device, form or kind without a table keeps the F32
// kernel.
constexpr bool AffineTilesRule(int arch, int sms, std::uint32_t groups, bool offset,
                               AffineTilesKind kind, std::uint64_t codes, std::uint32_t rows,
                               bool by_rows) {
  if (sms < 1) return false;
  for (const AffineTilesData& d : kAffineTilesData) {
    if (d.arch != arch || d.groups != groups || d.offset != offset || d.kind != kind) continue;
    const std::uint32_t kib = AffineTilesKiBPerSm(d, rows, by_rows);
    return kib != kAffineTilesNever &&
           codes >= std::uint64_t{kib} * 1024U * static_cast<std::uint64_t>(sms);
  }
  return false;
}

// Whether a tensor-core product of `codes` bytes and `rows` rows prepares its
// input once (F11-2d): by the measured rows around `rows`, as the by-rows
// rule (the input form never changes a value, so the row-blind rule does
// not apply); a device, form or kind without a table prepares in each block.
constexpr bool AffinePreparedRule(int arch, int sms, std::uint32_t groups, bool offset,
                                  AffineTilesKind kind, std::uint64_t codes, std::uint32_t rows) {
  if (sms < 1 || rows < 1 || rows > kAffineTilesRows.back()) return false;
  for (const AffineTilesData& d : kAffineTilesData) {
    if (d.arch != arch || d.groups != groups || d.offset != offset || d.kind != kind) continue;
    const auto at = [&](std::uint32_t r) {
      return d.prepared_kib_per_sm[static_cast<std::size_t>(std::countr_zero(r))];
    };
    const std::uint32_t kib = std::max(at(std::bit_floor(rows)), at(std::bit_ceil(rows)));
    return kib != kAffineTilesNever &&
           codes >= std::uint64_t{kib} * 1024U * static_cast<std::uint64_t>(sms);
  }
  return false;
}

}  // namespace llmp::kernels::decode

#endif  // LLMP_KERNELS_DECODE_AFFINE_TILES_H_
