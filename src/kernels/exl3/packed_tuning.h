// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#ifndef LLMP_KERNELS_EXL3_PACKED_TUNING_H_
#define LLMP_KERNELS_EXL3_PACKED_TUNING_H_
#include <array>
#include <cstdint>
#include <expected>
#include <string>

#include "kernels/exl3/validate.h"
namespace llmp::kernels::exl3 {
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
