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

// Whether a backend tensor (`have_ne`, `have_nb`) is the descriptor's
// (`ne`, `nb`): the same dimensions, and the same stride on every live axis.
// A singleton axis addresses nothing, so its stride is free: a one-row view
// may carry its parent's row pitch in the descriptor and the packed pitch in
// the backend (Mistral Small 4's per-head MLA products, M6 F66).
inline bool SameLiveGeometry(const std::array<std::uint64_t, 4>& ne,
                             const std::array<std::uint64_t, 4>& nb,
                             const std::array<std::int64_t, 4>& have_ne,
                             const std::array<std::uint64_t, 4>& have_nb) {
  for (std::size_t d = 0; d < 4; ++d)
    if (have_ne[d] <= 0 || static_cast<std::uint64_t>(have_ne[d]) != ne[d] ||
        (ne[d] != 1 && have_nb[d] != nb[d]))
      return false;
  return true;
}

}  // namespace llmp::kernels::decode

#endif  // LLMP_KERNELS_DECODE_PRODUCT_ROWS_H_
