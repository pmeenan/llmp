// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_KERNELS_DECODE_PRODUCT_ROWS_H_
#define LLMP_KERNELS_DECODE_PRODUCT_ROWS_H_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace llmp::kernels::decode {

// F32 rows consumed by the shared vector/matrix templates. Their float4
// loads require a contiguous K axis and aligned live row/batch strides.
// Prove disjoint rows in physical stride order, not logical axis order:
// [K,T,G] may be a view of packed [K,G,T]. Singleton axes consume no space.
// Returns the checked byte span, including holes, without rounding the end
// to a pitch. The binder must separately prove current storage and alignment.
inline std::optional<std::uint64_t> ProductRowsExtent(const std::array<std::uint64_t, 4>& ne,
                                                      const std::array<std::uint64_t, 4>& nb) {
  if (nb[0] != sizeof(float) || std::ranges::contains(ne, std::uint64_t{0})) return std::nullopt;
  std::uint64_t extent = 0;
  if (__builtin_mul_overflow(ne[0], std::uint64_t{sizeof(float)}, &extent)) return std::nullopt;
  std::array<std::size_t, 3> axes{1, 2, 3};
  std::ranges::sort(axes, [&](auto a, auto b) { return nb[a] < nb[b]; });
  for (const auto axis : axes) {
    if (ne[axis] == 1) continue;
    if (nb[axis] % 16 != 0 || nb[axis] < extent) return std::nullopt;
    std::uint64_t step = 0;
    if (__builtin_mul_overflow(ne[axis] - 1, nb[axis], &step) ||
        __builtin_add_overflow(extent, step, &extent))
      return std::nullopt;
  }
  return extent;
}

}  // namespace llmp::kernels::decode

#endif  // LLMP_KERNELS_DECODE_PRODUCT_ROWS_H_
