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
// measured size passed. The form is the tiles' element (F16 for a checkpoint
// that computes in F16, BF16 otherwise), a chunk's groups (1 for groups of
// 128, 2 for 64, 4 for 32), whether the weight is MLX's offset form (BF16
// biases, no zero points; AWQ and GPTQ measured with zero points) and the
// kind (a plain product or a GLU of one shared input; an act-order GLU's two
// gathered inputs were not measured and keep F32).
inline constexpr std::uint32_t kAffineTilesNever = std::numeric_limits<std::uint32_t>::max();
inline constexpr std::array<std::uint32_t, 5> kAffineTilesRows{1, 2, 4, 8, 16};
struct AffineTilesData {
  int arch;  // major * 10 + minor
  bool f16;
  std::uint32_t groups;
  bool offset;
  bool glu;
  std::array<std::uint32_t, 5> kib_per_sm;  // at kAffineTilesRows
};
inline constexpr std::array kAffineTilesData{
    // sm_121 (GB10, 48 SMs). At one row the plain products pay from Llama
    // 3.3 70B's q_proj (32 MiB, 682 KiB an SM: 1.27 to 4.2 times the F32
    // kernel; Qwen3.8 27B's q_proj, 30 MiB, 640 KiB, tied). The GB10 values
    // are over 6 passes (DevThresh's table run and its confirmation, which
    // also counts its by-rows arm): the confirmation raised MLX's groups of
    // 64 at 1, 2 and 4 rows and groups of 32 at 2 and 8. GLUs tie or lose
    // at one row at every measured size (Llama 3.3 70B's gate/up, 224 MiB:
    // 0.90 to 0.99), both kernels bound by the same weight bytes; from 2
    // rows (groups of 128), 4 (64) or 8 (32) they pay from the smallest
    // measured GLU (4 MiB, 85 KiB an SM).
    AffineTilesData{121, true, 1, false, false, {682, 85, 10, 32, 5}},
    AffineTilesData{121, false, 1, false, false, {682, 85, 5, 5, 5}},
    AffineTilesData{121, false, 2, true, false, {682, 426, 85, 5, 5}},
    AffineTilesData{121, false, 4, true, false, {682, 682, 85, 32, 5}},
    AffineTilesData{121, true, 1, false, true, {kAffineTilesNever, 85, 85, 85, 85}},
    AffineTilesData{121, false, 1, false, true, {kAffineTilesNever, 85, 85, 85, 85}},
    AffineTilesData{121, false, 2, true, true, {kAffineTilesNever, kAffineTilesNever, 85, 85, 85}},
    AffineTilesData{121,
                    false,
                    4,
                    true,
                    true,
                    {kAffineTilesNever, kAffineTilesNever, kAffineTilesNever, 85, 85}},
    // sm_86 (RTX 3080 Ti, 80 SMs). At one row the plain products pay from
    // Llama 3.3 70B's q_proj (32 MiB, 409 KiB an SM: 1.35 to 5.5; Qwen3.8
    // 27B's q_proj, 30 MiB, 0.58 to 0.92), BF16 groups of 128 from Qwen3.8
    // Flash's in_proj_qkvz (20 MiB, 256 KiB: 1.20 up; its q_proj, 15 MiB,
    // 1.00). GLUs at one row: F16 from Qwen3.8 27B's gate/up (85 MiB, 1,088
    // KiB: 1.22 up; a 6 MiB GLU, 77 KiB, 0.94), BF16 groups of 128 from the
    // smallest measured (4 MiB, 51 KiB: 1.07 up); groups of 64 and 32 lost
    // at every measured size (0.99 and 0.81 at 2,867 KiB).
    AffineTilesData{86, true, 1, false, false, {409, 38, 25, 19, 19}},
    AffineTilesData{86, false, 1, false, false, {256, 25, 19, 19, 19}},
    AffineTilesData{86, false, 2, true, false, {409, 409, 25, 19, 19}},
    AffineTilesData{86, false, 4, true, false, {409, 409, 102, 19, 19}},
    AffineTilesData{86, true, 1, false, true, {1088, 51, 51, 51, 51}},
    AffineTilesData{86, false, 1, false, true, {51, 51, 51, 51, 51}},
    AffineTilesData{86, false, 2, true, true, {kAffineTilesNever, 51, 51, 51, 51}},
    AffineTilesData{86, false, 4, true, true, {kAffineTilesNever, 76, 51, 51, 51}},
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
constexpr bool AffineTilesRule(int arch, int sms, bool f16, std::uint32_t groups, bool offset,
                               bool glu, std::uint64_t codes, std::uint32_t rows, bool by_rows) {
  if (sms < 1) return false;
  for (const AffineTilesData& d : kAffineTilesData) {
    if (d.arch != arch || d.f16 != f16 || d.groups != groups || d.offset != offset || d.glu != glu)
      continue;
    const std::uint32_t kib = AffineTilesKiBPerSm(d, rows, by_rows);
    return kib != kAffineTilesNever &&
           codes >= std::uint64_t{kib} * 1024U * static_cast<std::uint64_t>(sms);
  }
  return false;
}

}  // namespace llmp::kernels::decode

#endif  // LLMP_KERNELS_DECODE_AFFINE_TILES_H_
