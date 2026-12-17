// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#ifndef LLMP_KERNELS_EXL3_PACKED_TUNING_H_
#define LLMP_KERNELS_EXL3_PACKED_TUNING_H_
#include <array>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>

#include "kernels/exl3/validate.h"
namespace llmp::kernels::exl3 {
// Whether a device takes the frozen EXL3 tunings: the packed records, the
// cuBLASLt reconstruction pins and the planner facts they publish. They were
// measured on a device of upstream's Blackwell class (block-scaled MMA, from
// the central probe's queried features) with kTunedSms SMs, the grid every
// record, split and algorithm was sized for; the records key on both. A device
// with those capabilities inherits them; any other takes the generic default.
inline constexpr int kTunedSms = 48;
bool MeasuredTuningDevice(std::uint32_t arch, int sms);
// Four authenticated upstream caches at the existing reference pins.
// These identify tuning data, not architecture graphs or runtime dispatchers.
enum class FrozenCache : std::uint8_t { k40G, k45G, k40O, k45O };
// Device occupancy facts, without model dimensions: output F16/F32, exact
// kCompiledVariants codebook/rate, and shapes 1..kShapes. Zero means no legal launch for that
// kernel.
struct PackedCapacity {
  std::uint32_t arch = 0;
  int sms = 0;
  std::array<std::array<std::array<int, kShapes>, kCompiledVariants.size()>, 2> gemm{};
  std::array<std::array<std::array<int, kShapes>, kCompiledVariants.size()>, 2> multi{};
  bool operator==(const PackedCapacity&) const = default;
};
// CUDA only: current-device occupancy, no launches or payload allocation.
std::expected<PackedCapacity, std::string> QueryPackedCapacity(int device);
// A conservative cooperative grid from occupancy, shape divisibility and
// the pinned kernel's integer split-K arithmetic. Without row_tiles it uses
// the 16-row shapes 1 to 4 only and does not depend on `rows`, so every row
// computes what a one-row launch computes, bit for bit (the row-invariant
// declarations, D-092). With row_tiles it may take the 32/48/64-row shapes
// 5 to 7 past 16 rows, choosing the fewest passes over the rows times the
// split-K work a pass; the grid, and so each row's summation order, then
// depends on the row count.
std::expected<GemmPlan, std::string> DefaultGemmPlan(format::Codebook codebook,
                                                     const PackedCapacity& capacity, int rows,
                                                     int k, int n, int bits, Output output,
                                                     bool multi = false, bool half_bit = false,
                                                     bool row_tiles = false);
std::expected<MultiGemmPlan, std::string> DefaultMultiGemmPlan(format::Codebook codebook,
                                                               const PackedCapacity& capacity,
                                                               int rows, int k, int n, int bits,
                                                               Output output, bool half_bit = false,
                                                               bool row_tiles = false);
// Generic column-sliced multi-GEMM plan for 2 or 3 sibling decode products
// (rows <= 16) sharing k, codebook and rate, with possibly unequal output
// widths `ns`. Row-independent (16-row tiles only).
std::expected<SiblingPlan, std::string> DefaultSiblingPlan(format::Codebook codebook,
                                                           const PackedCapacity& capacity, int rows,
                                                           int k, std::span<const int> ns, int bits,
                                                           Output output, bool half_bit = false);
// Whether the generic source declines upstream's GEMV plan `plan`
// (exl3_gemv_cfg's configuration, with its blocks) for a product of `k`
// inputs, `n` outputs and `bits` on a device of architecture `arch`, so that
// the packed GEMM at DefaultGemmPlan takes it. Measured on the GB10 (sm_121)
// only (slice X3K2, docs/experiments/m35-x3k2/, 1-8 rows, mcg and mul1):
// - the narrow configuration (32 outputs a block) where its grid spans more
//   than one co-resident wave (plan.blocks < n / 32), or on 4-bit mid-narrow
//   outputs (512 <= n < 1024) when k >= 4096 (all rows) or rows >= 4 with
//   k >= 896 (e.g. 896x896 O-proj at C4, where 28-block narrow GEMV leaves
//   20/48 SMs idle while 48-block shape-2 GEMM fills all 48 SMs);
// - the wide configuration at 2 bpw from k 5,120 (the screened range): the
//   GEMM ran 1.012-1.20x faster at 10,240-21,504 outputs. At 3-4 bpw the wide
//   configuration is kept (896 x 151,936: 1.09x faster than the GEMM).
// Other devices keep upstream's heuristic.
bool DeviceDeclinesGemv(std::uint32_t arch, int bits, int rows, int k, int n, const GemvPlan& plan);
// Device-aware GEMV plan for the generic EXL3 source: keeps upstream's plan
// where DeviceDeclinesGemv allows it, and on GB10 (sm_121) additionally admits
// single-wave wide GEMV (config 1, 64 columns/block, zero split-K locks) for
// 2/4 bpw decode projections whose width is not a multiple of 512 (so shape 4
// 16x16x512 cannot run) and fits cleanly in one co-resident wave.
// When `tuned_prefer_gemv` is set (from a live measured TunedShape winner),
// `false` declines GEMV so GEMM runs, and `true` admits a legal GEMV plan
// without declining it analytically.
std::optional<GemvPlan> DeviceGemvPlan(std::uint32_t arch, format::Codebook codebook, int rows,
                                       int k, int n, int bits, int narrow_coresident,
                                       int wide_coresident, bool half_bit = false,
                                       std::optional<bool> tuned_prefer_gemv = std::nullopt);
std::expected<GemmPlan, std::string> FrozenGemmPlan(format::Codebook codebook, FrozenCache cache,
                                                    std::uint32_t arch, int sms, int rows, int k,
                                                    int n, int bits, Output output,
                                                    bool half_bit = false);
std::expected<MultiGemmPlan, std::string> FrozenMultiGemmPlan(format::Codebook codebook,
                                                              FrozenCache cache, std::uint32_t arch,
                                                              int sms, int rows, int k, int n,
                                                              int bits, Output output,
                                                              bool half_bit = false);
}  // namespace llmp::kernels::exl3
#endif  // LLMP_KERNELS_EXL3_PACKED_TUNING_H_
