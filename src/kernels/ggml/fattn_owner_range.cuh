// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// The owner roots' mask pre-pass: for each query tile of each owner, the
// first and last KV granule (the kernel's KV batch, 64 cells for D256 and
// D512 at 8 columns) that any of the tile's mask rows leaves visible. The
// owner kernel starts each tile at the first live granule and stops after
// the last one, so a sliding window's hidden head (the cells before the
// window in its ring) and the padded tail past the step's positions are
// neither read nor scored. GGML's flash_attn_mask_to_KV_max found only the
// tail, at 256-cell granularity (D2f-1e, docs/experiments/m35-d2f1e/).
//
// `range` is the original case's one int a (owner, query tile), at
// [owner * tiles + tile]: the exclusive end in granules in the high 16 bits
// (what GGML's KV_max held in cells) and the inclusive start in granules in
// the low 16 (OwnerRangeEnd, OwnerRangeStart), both unsigned. A tile with no
// visible cell gets end 0 and start `cells / granule`. The plans admit at
// most 65,535 granules (4M cells at 64).
#pragma once

#include <cuda_fp16.h>

#include <cstdint>

#include "common.cuh"

namespace llmp_fattn_owner {

inline constexpr int kOwnerRangeMaxGranules = 65535;

// One warp a block; grid (query tiles, owners). `granule` is a multiple of 2
// that divides `cells`; `s31` and `s33` are the mask's row and owner strides
// in half2 units. The tile's `ncols1` mask rows exist (the mask holds at
// least `ncols1` rows a tile, as GGML's pre-pass assumes). Each lane tests one
// granule of 32 at a time, so a long hidden head costs cells / (32 * granule)
// dependent rounds, not one a granule.
template <int ncols1>
static __global__ void owner_mask_range(const half2* mask_ptr, int* range_ptr, const int cells,
                                        const int granule, const int64_t s31, const int64_t s33) {
  // Parameters unqualified, locals restrict (as GGML's kernels do): NVCC's
  // stub generation rejects restrict-qualified template kernel parameters.
  const half2* GGML_CUDA_RESTRICT mask = mask_ptr;
  int* GGML_CUDA_RESTRICT range = range_ptr;
  ggml_cuda_pdl_sync();
  const int tiles = gridDim.x;
  const int tile = blockIdx.x;
  const int owner = blockIdx.y;
  const int lane = threadIdx.x;
  mask += owner * s33 + int64_t(tile) * ncols1 * s31;
  const int granules = cells / granule;
  // Which of the granules g0 .. g0 + 31 any row leaves visible (lane l tests g0 + l).
  const auto live = [&](int g0) -> unsigned {
    const int g = g0 + lane;
    int any = 0;
    if (g < granules) {
      const int first = g * (granule / 2);
      for (int c = 0; c < granule / 2 && !any; ++c) {
#pragma unroll
        for (int j = 0; j < ncols1; ++j) {
          const float2 m = __half22float2(mask[j * s31 + first + c]);
          any |= !(isinf(m.x) && isinf(m.y));
        }
      }
    }
    return __ballot_sync(0xffffffffU, any);
  };
  int start = granules, end = 0;
  for (int g0 = 0; g0 < granules; g0 += 32) {
    if (const unsigned m = live(g0)) {
      start = g0 + __ffs(m) - 1;
      break;
    }
  }
  if (start < granules) {
    for (int g0 = (granules - 1) / 32 * 32; g0 >= 0; g0 -= 32) {
      if (const unsigned m = live(g0)) {
        end = g0 + 32 - __clz(m);
        break;
      }
    }
  }
  if (lane == 0) range[owner * tiles + tile] = int((unsigned(end) << 16) | unsigned(start));
}

static __device__ __forceinline__ int OwnerRangeEnd(int packed) {
  return int(unsigned(packed) >> 16);
}
static __device__ __forceinline__ int OwnerRangeStart(int packed) { return packed & 0xffff; }

}  // namespace llmp_fattn_owner
