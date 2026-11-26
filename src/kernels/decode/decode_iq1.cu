// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// Packed Q1_0 and IQ1_M under the shared product templates. IQ1_M's
// extraction ports ggml-quants.c:2676-2723 and the nibble table ordering
// from ggml-cuda/dequantize.cuh:385-407 at llama.cpp
// d81235049384534c167caea52b85a694f6103d14 (MIT). The table is included from
// that locked source, never generated or copied into llmpalooza.
// No GGML runtime dispatch or device-memory weight expansion.

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include <array>
#include <atomic>

#include "ggml-common.h"
#include "kernels/decode/decoders.cuh"
#include "kernels/decode/launch.h"
#include "kernels/decode/templates.cuh"

namespace llmp::kernels::decode {
namespace {

static_assert(QK1_0 == kQ1_0Block && sizeof(block_q1_0) == kQ1_0BlockBytes);
static_assert(QK_K == kIq1MBlock && sizeof(block_iq1_m) == kIq1MBlockBytes);
static_assert(QK_K == kTq1_0Block && sizeof(block_tq1_0) == kTq1_0BlockBytes);
static_assert(QK_K == kTq2_0Block && sizeof(block_tq2_0) == kTq2_0BlockBytes);

struct Q1_0Blocks {
  using Mma = __half;
  __device__ static void Load(const Operand& p, std::uint32_t row, std::uint32_t seg, Values& v) {
    const auto* b =
        p.data + row * p.row_bytes + static_cast<std::uint64_t>(seg / 8U) * kQ1_0BlockBytes;
    const float d =
        __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(b))));
    const std::uint32_t bits =
        __ldg(reinterpret_cast<const unsigned short*>(b + 2 + (seg % 8U) * 2U));
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = (bits & (1U << i)) != 0 ? d : -d;
  }
};

struct Iq1MBlocks {
  // Finite decoded values can exceed F16 (d * 15 * 1.125). A float
  // arithmetic trait omits MMA and makes grouped tiles use F32 FMA too.
  using Mma = float;
  __device__ static void Load(const Operand& p, std::uint32_t row, std::uint32_t seg, Values& v) {
    const auto* b =
        p.data + row * p.row_bytes + static_cast<std::uint64_t>(seg / 16U) * kIq1MBlockBytes;
    const auto* sc = reinterpret_cast<const unsigned short*>(b + 48);
    const std::uint32_t scale_bits = (__ldg(sc) >> 12U) | ((__ldg(sc + 1) >> 8U) & 0x00f0U) |
                                     ((__ldg(sc + 2) >> 4U) & 0x0f00U) | (__ldg(sc + 3) & 0xf000U);
    const std::uint32_t sub = seg % 16U;
    const float d =
        __half2float(__ushort_as_half(static_cast<unsigned short>(scale_bits))) *
        static_cast<float>(2U * ((__ldg(sc + sub / 4U) >> (3U * (sub % 4U))) & 7U) + 1U);
    const std::uint32_t high = Byte(b + 32 + sub);
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      const std::uint32_t h = high >> (4 * g);
      const std::uint32_t index = Byte(b + 2 * sub + g) | ((h & 7U) << 8U);
      const std::uint32_t grid = __ldg(iq1s_grid_gpu + index);
      const float delta = (h & 8U) != 0 ? -1.0f - IQ1M_DELTA : -1.0f + IQ1M_DELTA;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const std::uint32_t code = (grid >> (8 * (j % 4) + 4 * (j / 4))) & 15U;
        v[8 * g + j] = d * (static_cast<float>(code) + delta);
      }
    }
  }
};

struct Tq1_0Blocks {
  using Mma = __half;
  __device__ static void Load(const Operand& p, std::uint32_t row, std::uint32_t seg, Values& v) {
    const auto* b =
        p.data + row * p.row_bytes + static_cast<std::uint64_t>(seg / 16U) * kTq1_0BlockBytes;
    const float d =
        __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(b + 52))));
    const std::uint32_t s = seg % 16U;
    const std::uint8_t pow3[5] = {1, 3, 9, 27, 27 * 3};
    if (s < 10U) {
      const std::uint32_t n = s / 2U;
      const auto* qs_seg = b + (s % 2U) * 16U;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const std::uint8_t q = static_cast<std::uint8_t>(Byte(qs_seg + i) * pow3[n]);
        const std::int32_t xi =
            static_cast<std::int32_t>((static_cast<std::uint16_t>(q) * 3U) >> 8U) - 1;
        v[i] = static_cast<float>(xi) * d;
      }
    } else if (s < 15U) {
      const std::uint32_t n = s - 10U;
      const auto* qs_seg = b + 32U;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const std::uint8_t q = static_cast<std::uint8_t>(Byte(qs_seg + i) * pow3[n]);
        const std::int32_t xi =
            static_cast<std::int32_t>((static_cast<std::uint16_t>(q) * 3U) >> 8U) - 1;
        v[i] = static_cast<float>(xi) * d;
      }
    } else {
      const auto* qh = b + 48U;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const std::uint32_t n = static_cast<std::uint32_t>(i / 4);
        const std::uint32_t j = static_cast<std::uint32_t>(i % 4);
        const std::uint8_t q = static_cast<std::uint8_t>(Byte(qh + j) * pow3[n]);
        const std::int32_t xi =
            static_cast<std::int32_t>((static_cast<std::uint16_t>(q) * 3U) >> 8U) - 1;
        v[i] = static_cast<float>(xi) * d;
      }
    }
  }
};

struct Tq2_0Blocks {
  using Mma = __half;
  __device__ static void Load(const Operand& p, std::uint32_t row, std::uint32_t seg, Values& v) {
    const auto* b =
        p.data + row * p.row_bytes + static_cast<std::uint64_t>(seg / 16U) * kTq2_0BlockBytes;
    const float d =
        __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(b + 64))));
    const std::uint32_t s = seg % 16U;
    const std::uint32_t j = (s / 8U) * 32U;
    const std::uint32_t shift = ((s / 2U) % 4U) * 2U;
    const std::uint32_t m_base = (s % 2U) * 16U;
    const auto* qs_seg = b + j + m_base;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const std::uint32_t q = (Byte(qs_seg + i) >> shift) & 3U;
      v[i] = static_cast<float>(static_cast<std::int32_t>(q) - 1) * d;
    }
  }
};

struct Pq2_0Blocks {
  using Mma = __half;
  __device__ static void Load(const Operand& p, std::uint32_t row, std::uint32_t seg, Values& v) {
    const auto* b =
        p.data + row * p.row_bytes + static_cast<std::uint64_t>(seg / 8U) * kPq2_0BlockBytes;
    const float d =
        __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(b))));
    const auto* qs16 = reinterpret_cast<const unsigned short*>(b + 2U + (seg & 7U) * 4U);
    const std::uint32_t packed = static_cast<std::uint32_t>(__ldg(qs16)) |
                                 (static_cast<std::uint32_t>(__ldg(qs16 + 1)) << 16U);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const std::uint32_t q = (packed >> (2 * i)) & 3U;
      v[i] = static_cast<float>(static_cast<std::int32_t>(q) - 1) * d;
    }
  }
};

// Signed pair sum for Q1_0: bits (b0, b1) select (+-x0) + (+-x1) from precomputed
// p = x0 + x1 and m = x0 - x1 with one select and one sign-bit XOR.
__device__ __forceinline__ float Q1Pair(std::uint32_t pair_bits, float p, float m) {
  const float mag = (((pair_bits ^ (pair_bits >> 1U)) & 1U) != 0U) ? m : p;
  return (pair_bits & 1U) != 0U ? mag : -mag;
}

// Low-register multi-output Q1_0 vector product: keeps 16-bit sign masks and F16
// scales packed across `Outs` output rows per warp, sharing each input float4 load
// and pair sums (p01, m01, p23, m23) across all `Outs` rows. Identical per-row
// arithmetic across all Cols and Outs (row-invariant).
template <int Cols, int Outs>
__global__ void __launch_bounds__(kVectorWarps * 32) Q1_0VectorKernel(const Args a) {
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warps = blockDim.x >> 5U;
  const std::uint32_t n0 = ((blockIdx.x * warps) + (threadIdx.x >> 5U)) * Outs;
  if (n0 >= a.outputs) return;
  const std::uint32_t segs = a.w.k / kSegment;
  std::uint32_t row[Outs];
  const std::uint8_t* row_ptr[Outs];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    row[o] = a.first + min(n0 + static_cast<std::uint32_t>(o), a.outputs - 1U);
    row_ptr[o] = a.w.data + static_cast<std::uint64_t>(row[o]) * a.w.row_bytes;
  }
  float acc[Outs][Cols];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
#pragma unroll
    for (int t = 0; t < Cols; ++t) acc[o][t] = 0.0f;
  }
  for (std::uint32_t seg = lane; seg < segs; seg += 32U) {
    const std::uint64_t blk_off = static_cast<std::uint64_t>(seg >> 3U) * kQ1_0BlockBytes;
    const std::uint32_t sub_off = 2U + ((seg & 7U) * 2U);
    float d[Outs];
    std::uint32_t bits[Outs];
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
      const std::uint8_t* b = row_ptr[o] + blk_off;
      d[o] = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(b))));
      bits[o] = __ldg(reinterpret_cast<const unsigned short*>(b + sub_off));
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) {
          const auto* xp = reinterpret_cast<const float4*>(
              a.x + (static_cast<std::uint64_t>(t) * a.x_stride) + (seg * kSegment));
          const float4 xv = __ldg(xp + q);
          const float p01 = xv.x + xv.y;
          const float m01 = xv.x - xv.y;
          const float p23 = xv.z + xv.w;
          const float m23 = xv.z - xv.w;
#pragma unroll
          for (int o = 0; o < Outs; ++o) {
            const std::uint32_t nib = (bits[o] >> (4 * q)) & 0xFU;
            const float s = Q1Pair(nib, p01, m01) + Q1Pair(nib >> 2U, p23, m23);
            acc[o][t] = fmaf(d[o], s, acc[o][t]);
          }
        }
      }
    }
  }
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    const std::uint32_t n = n0 + static_cast<std::uint32_t>(o);
    const float scale = RowScale(a.w, row[o]);
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
        const float s = WarpSum(acc[o][t]);
        if (lane == 0 && n < a.outputs) {
          a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] = s * scale;
        }
      }
    }
  }
}

// Low-register multi-output Q1_0 fused GLU (gate + up sharing input a.x).
template <int Cols, int Outs>
__global__ void __launch_bounds__(kVectorWarps * 32) Q1_0VectorGluKernel(const Args a) {
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warps = blockDim.x >> 5U;
  const std::uint32_t n0 = ((blockIdx.x * warps) + (threadIdx.x >> 5U)) * Outs;
  if (n0 >= a.outputs) return;
  const std::uint32_t segs = a.w.k / kSegment;
  std::uint32_t grow[Outs];
  std::uint32_t urow[Outs];
  const std::uint8_t* gptr[Outs];
  const std::uint8_t* uptr[Outs];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    const std::uint32_t idx = min(n0 + static_cast<std::uint32_t>(o), a.outputs - 1U);
    grow[o] = a.first + idx;
    urow[o] = a.first2 + idx;
    gptr[o] = a.w.data + static_cast<std::uint64_t>(grow[o]) * a.w.row_bytes;
    uptr[o] = a.w2.data + static_cast<std::uint64_t>(urow[o]) * a.w2.row_bytes;
  }
  float g[Outs][Cols];
  float u[Outs][Cols];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      g[o][t] = 0.0f;
      u[o][t] = 0.0f;
    }
  }
  for (std::uint32_t seg = lane; seg < segs; seg += 32U) {
    const std::uint64_t blk_off = static_cast<std::uint64_t>(seg >> 3U) * kQ1_0BlockBytes;
    const std::uint32_t sub_off = 2U + ((seg & 7U) * 2U);
    float dg[Outs];
    float du[Outs];
    std::uint32_t gbits[Outs];
    std::uint32_t ubits[Outs];
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
      const std::uint8_t* gb = gptr[o] + blk_off;
      const std::uint8_t* ub = uptr[o] + blk_off;
      dg[o] = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(gb))));
      gbits[o] = __ldg(reinterpret_cast<const unsigned short*>(gb + sub_off));
      du[o] = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(ub))));
      ubits[o] = __ldg(reinterpret_cast<const unsigned short*>(ub + sub_off));
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) {
          const auto* xp = reinterpret_cast<const float4*>(
              a.x + (static_cast<std::uint64_t>(t) * a.x_stride) + (seg * kSegment));
          const float4 xv = __ldg(xp + q);
          const float p01 = xv.x + xv.y;
          const float m01 = xv.x - xv.y;
          const float p23 = xv.z + xv.w;
          const float m23 = xv.z - xv.w;
#pragma unroll
          for (int o = 0; o < Outs; ++o) {
            const std::uint32_t gnib = (gbits[o] >> (4 * q)) & 0xFU;
            const std::uint32_t unib = (ubits[o] >> (4 * q)) & 0xFU;
            const float gs = Q1Pair(gnib, p01, m01) + Q1Pair(gnib >> 2U, p23, m23);
            const float us = Q1Pair(unib, p01, m01) + Q1Pair(unib >> 2U, p23, m23);
            g[o][t] = fmaf(dg[o], gs, g[o][t]);
            u[o][t] = fmaf(du[o], us, u[o][t]);
          }
        }
      }
    }
  }
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    const std::uint32_t n = n0 + static_cast<std::uint32_t>(o);
    const float gscale = RowScale(a.w, grow[o]);
    const float uscale = RowScale(a.w2, urow[o]);
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
        const float gs = WarpSum(g[o][t]);
        const float us = WarpSum(u[o][t]);
        if (lane == 0 && n < a.outputs) {
          a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] =
              Glu(a.glu, gs * gscale, us * uscale, a.limit);
        }
      }
    }
  }
}

__device__ __forceinline__ void UnpackPq2x4(std::uint32_t byte, float d, float (&w)[4]) {
  w[0] = static_cast<float>(static_cast<std::int32_t>(byte & 3U) - 1) * d;
  w[1] = static_cast<float>(static_cast<std::int32_t>((byte >> 2U) & 3U) - 1) * d;
  w[2] = static_cast<float>(static_cast<std::int32_t>((byte >> 4U) & 3U) - 1) * d;
  w[3] = static_cast<float>(static_cast<std::int32_t>((byte >> 6U) & 3U) - 1) * d;
}

// Low-register multi-output PQ2_0 vector product: loads 32-bit packed 2-bit codes
// via two aligned uint16_t loads, unpacks 4 weights per float4 chunk and reuses both
// unpacked weights across Cols and input float4s across Outs. Bit-identical to
// VectorKernel<Pq2_0Blocks> and row-invariant across all Cols and Outs.
template <int Cols, int Outs>
__global__ void __launch_bounds__(kVectorWarps * 32) Pq2_0VectorKernel(const Args a) {
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warps = blockDim.x >> 5U;
  const std::uint32_t n0 = ((blockIdx.x * warps) + (threadIdx.x >> 5U)) * Outs;
  if (n0 >= a.outputs) return;
  const std::uint32_t segs = a.w.k / kSegment;
  std::uint32_t row[Outs];
  const std::uint8_t* row_ptr[Outs];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    row[o] = a.first + min(n0 + static_cast<std::uint32_t>(o), a.outputs - 1U);
    row_ptr[o] = a.w.data + static_cast<std::uint64_t>(row[o]) * a.w.row_bytes;
  }
  float acc[Outs][Cols];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
#pragma unroll
    for (int t = 0; t < Cols; ++t) acc[o][t] = 0.0f;
  }
  for (std::uint32_t seg = lane; seg < segs; seg += 32U) {
    const std::uint64_t blk_off = static_cast<std::uint64_t>(seg >> 3U) * kPq2_0BlockBytes;
    const std::uint32_t sub_off = 2U + ((seg & 7U) * 4U);
    float d[Outs];
    std::uint32_t packed[Outs];
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
      const std::uint8_t* b = row_ptr[o] + blk_off;
      d[o] = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(b))));
      const auto* qs16 = reinterpret_cast<const unsigned short*>(b + sub_off);
      packed[o] = static_cast<std::uint32_t>(__ldg(qs16)) |
                  (static_cast<std::uint32_t>(__ldg(qs16 + 1)) << 16U);
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      if constexpr (Cols <= 4) {
        float4 xv[Cols];
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          if (static_cast<std::uint32_t>(t) < a.rows) {
            const auto* xp = reinterpret_cast<const float4*>(
                a.x + (static_cast<std::uint64_t>(t) * a.x_stride) + (seg * kSegment));
            xv[t] = __ldg(xp + q);
          }
        }
#pragma unroll
        for (int o = 0; o < Outs; ++o) {
          float w4[4];
          UnpackPq2x4((packed[o] >> (8 * q)) & 0xFFU, d[o], w4);
#pragma unroll
          for (int t = 0; t < Cols; ++t) {
            if (static_cast<std::uint32_t>(t) < a.rows) {
              float s = acc[o][t];
              s = fmaf(w4[0], xv[t].x, s);
              s = fmaf(w4[1], xv[t].y, s);
              s = fmaf(w4[2], xv[t].z, s);
              s = fmaf(w4[3], xv[t].w, s);
              acc[o][t] = s;
            }
          }
        }
      } else {
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          if (static_cast<std::uint32_t>(t) < a.rows) {
            const auto* xp = reinterpret_cast<const float4*>(
                a.x + (static_cast<std::uint64_t>(t) * a.x_stride) + (seg * kSegment));
            const float4 xv = __ldg(xp + q);
#pragma unroll
            for (int o = 0; o < Outs; ++o) {
              float w4[4];
              UnpackPq2x4((packed[o] >> (8 * q)) & 0xFFU, d[o], w4);
              float s = acc[o][t];
              s = fmaf(w4[0], xv.x, s);
              s = fmaf(w4[1], xv.y, s);
              s = fmaf(w4[2], xv.z, s);
              s = fmaf(w4[3], xv.w, s);
              acc[o][t] = s;
            }
          }
        }
      }
    }
  }
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    const std::uint32_t n = n0 + static_cast<std::uint32_t>(o);
    const float scale = RowScale(a.w, row[o]);
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
        const float s = WarpSum(acc[o][t]);
        if (lane == 0 && n < a.outputs) {
          a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] = s * scale;
        }
      }
    }
  }
}

// Low-register multi-output PQ2_0 fused GLU (gate + up sharing input a.x).
template <int Cols, int Outs>
__global__ void __launch_bounds__(kVectorWarps * 32) Pq2_0VectorGluKernel(const Args a) {
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warps = blockDim.x >> 5U;
  const std::uint32_t n0 = ((blockIdx.x * warps) + (threadIdx.x >> 5U)) * Outs;
  if (n0 >= a.outputs) return;
  const std::uint32_t segs = a.w.k / kSegment;
  std::uint32_t grow[Outs];
  std::uint32_t urow[Outs];
  const std::uint8_t* gptr[Outs];
  const std::uint8_t* uptr[Outs];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    const std::uint32_t idx = min(n0 + static_cast<std::uint32_t>(o), a.outputs - 1U);
    grow[o] = a.first + idx;
    urow[o] = a.first2 + idx;
    gptr[o] = a.w.data + static_cast<std::uint64_t>(grow[o]) * a.w.row_bytes;
    uptr[o] = a.w2.data + static_cast<std::uint64_t>(urow[o]) * a.w2.row_bytes;
  }
  float g[Outs][Cols];
  float u[Outs][Cols];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      g[o][t] = 0.0f;
      u[o][t] = 0.0f;
    }
  }
  for (std::uint32_t seg = lane; seg < segs; seg += 32U) {
    const std::uint64_t blk_off = static_cast<std::uint64_t>(seg >> 3U) * kPq2_0BlockBytes;
    const std::uint32_t sub_off = 2U + ((seg & 7U) * 4U);
    float dg[Outs];
    float du[Outs];
    std::uint32_t gpk[Outs];
    std::uint32_t upk[Outs];
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
      const std::uint8_t* gb = gptr[o] + blk_off;
      const std::uint8_t* ub = uptr[o] + blk_off;
      dg[o] = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(gb))));
      const auto* gqs = reinterpret_cast<const unsigned short*>(gb + sub_off);
      gpk[o] = static_cast<std::uint32_t>(__ldg(gqs)) |
               (static_cast<std::uint32_t>(__ldg(gqs + 1)) << 16U);
      du[o] = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(ub))));
      const auto* uqs = reinterpret_cast<const unsigned short*>(ub + sub_off);
      upk[o] = static_cast<std::uint32_t>(__ldg(uqs)) |
               (static_cast<std::uint32_t>(__ldg(uqs + 1)) << 16U);
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      if constexpr (Cols <= 4) {
        float4 xv[Cols];
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          if (static_cast<std::uint32_t>(t) < a.rows) {
            const auto* xp = reinterpret_cast<const float4*>(
                a.x + (static_cast<std::uint64_t>(t) * a.x_stride) + (seg * kSegment));
            xv[t] = __ldg(xp + q);
          }
        }
#pragma unroll
        for (int o = 0; o < Outs; ++o) {
          float wg[4];
          float wu[4];
          UnpackPq2x4((gpk[o] >> (8 * q)) & 0xFFU, dg[o], wg);
          UnpackPq2x4((upk[o] >> (8 * q)) & 0xFFU, du[o], wu);
#pragma unroll
          for (int t = 0; t < Cols; ++t) {
            if (static_cast<std::uint32_t>(t) < a.rows) {
              float sg = g[o][t];
              sg = fmaf(wg[0], xv[t].x, sg);
              sg = fmaf(wg[1], xv[t].y, sg);
              sg = fmaf(wg[2], xv[t].z, sg);
              sg = fmaf(wg[3], xv[t].w, sg);
              g[o][t] = sg;
              float su = u[o][t];
              su = fmaf(wu[0], xv[t].x, su);
              su = fmaf(wu[1], xv[t].y, su);
              su = fmaf(wu[2], xv[t].z, su);
              su = fmaf(wu[3], xv[t].w, su);
              u[o][t] = su;
            }
          }
        }
      } else {
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          if (static_cast<std::uint32_t>(t) < a.rows) {
            const auto* xp = reinterpret_cast<const float4*>(
                a.x + (static_cast<std::uint64_t>(t) * a.x_stride) + (seg * kSegment));
            const float4 xv = __ldg(xp + q);
#pragma unroll
            for (int o = 0; o < Outs; ++o) {
              float wg[4];
              float wu[4];
              UnpackPq2x4((gpk[o] >> (8 * q)) & 0xFFU, dg[o], wg);
              UnpackPq2x4((upk[o] >> (8 * q)) & 0xFFU, du[o], wu);
              float sg = g[o][t];
              sg = fmaf(wg[0], xv.x, sg);
              sg = fmaf(wg[1], xv.y, sg);
              sg = fmaf(wg[2], xv.z, sg);
              sg = fmaf(wg[3], xv.w, sg);
              g[o][t] = sg;
              float su = u[o][t];
              su = fmaf(wu[0], xv.x, su);
              su = fmaf(wu[1], xv.y, su);
              su = fmaf(wu[2], xv.z, su);
              su = fmaf(wu[3], xv.w, su);
              u[o][t] = su;
            }
          }
        }
      }
    }
  }
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    const std::uint32_t n = n0 + static_cast<std::uint32_t>(o);
    const float gscale = RowScale(a.w, grow[o]);
    const float uscale = RowScale(a.w2, urow[o]);
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
        const float gs = WarpSum(g[o][t]);
        const float us = WarpSum(u[o][t]);
        if (lane == 0 && n < a.outputs) {
          a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] =
              Glu(a.glu, gs * gscale, us * uscale, a.limit);
        }
      }
    }
  }
}

template <int Cols, int Outs>
Status LaunchQ1_0VectorForm(const Args& a, Stream stream) {
  const std::uint32_t warps = (Outs >= 8 && a.outputs <= 2048U)   ? 2U
                              : (Outs >= 4 && a.outputs <= 1024U) ? 2U
                                                                  : 4U;
  Q1_0VectorKernel<Cols, Outs>
      <<<Blocks(a.outputs, warps * Outs), warps * 32U, 0, static_cast<cudaStream_t>(stream)>>>(a);
  return Launched("llmp.decode.vector");
}

Status LaunchQ1_0Vector(const Args& a, Stream stream) {
  if (a.rows <= 1) return LaunchQ1_0VectorForm<1, 8>(a, stream);
  if (a.rows <= 2) return LaunchQ1_0VectorForm<2, 8>(a, stream);
  if (a.rows <= 4) return LaunchQ1_0VectorForm<4, 8>(a, stream);
  if (a.rows <= 8) return LaunchQ1_0VectorForm<8, 2>(a, stream);
  return LaunchQ1_0VectorForm<16, 2>(a, stream);
}

template <int Cols, int Outs>
Status LaunchQ1_0VectorGluForm(const Args& a, Stream stream) {
  const std::uint32_t warps = (Outs >= 4 && a.outputs <= 1024U) ? 2U : 4U;
  Q1_0VectorGluKernel<Cols, Outs>
      <<<Blocks(a.outputs, warps * Outs), warps * 32U, 0, static_cast<cudaStream_t>(stream)>>>(a);
  return Launched("llmp.decode.vector_glu");
}

Status LaunchQ1_0VectorGlu(const Args& a, Stream stream) {
  if (a.x2 != nullptr && a.x2 != a.x) return LaunchVectorGlu<Q1_0Blocks, Q1_0Blocks>(a, stream);
  if (a.rows <= 1) return LaunchQ1_0VectorGluForm<1, 4>(a, stream);
  if (a.rows <= 2) return LaunchQ1_0VectorGluForm<2, 4>(a, stream);
  if (a.rows <= 4) return LaunchQ1_0VectorGluForm<4, 4>(a, stream);
  if (a.rows <= 8) return LaunchQ1_0VectorGluForm<8, 2>(a, stream);
  return LaunchQ1_0VectorGluForm<16, 1>(a, stream);
}

template <int Cols, int Outs>
Status LaunchPq2_0VectorForm(const Args& a, Stream stream) {
  const std::uint32_t warps = (Outs >= 8 && a.outputs <= 2048U)   ? 2U
                              : (Outs >= 4 && a.outputs <= 1024U) ? 2U
                                                                  : 4U;
  Pq2_0VectorKernel<Cols, Outs>
      <<<Blocks(a.outputs, warps * Outs), warps * 32U, 0, static_cast<cudaStream_t>(stream)>>>(a);
  return Launched("llmp.decode.vector");
}

Status LaunchPq2_0Vector(const Args& a, Stream stream) {
  if (a.rows <= 1) return LaunchPq2_0VectorForm<1, 8>(a, stream);
  if (a.rows <= 2) return LaunchPq2_0VectorForm<2, 4>(a, stream);
  if (a.rows <= 4) return LaunchPq2_0VectorForm<4, 4>(a, stream);
  if (a.rows <= 8) return LaunchPq2_0VectorForm<8, 2>(a, stream);
  return LaunchPq2_0VectorForm<16, 2>(a, stream);
}

template <int Cols, int Outs>
Status LaunchPq2_0VectorGluForm(const Args& a, Stream stream) {
  const std::uint32_t warps = (Outs >= 4 && a.outputs <= 1024U) ? 2U : 4U;
  Pq2_0VectorGluKernel<Cols, Outs>
      <<<Blocks(a.outputs, warps * Outs), warps * 32U, 0, static_cast<cudaStream_t>(stream)>>>(a);
  return Launched("llmp.decode.vector_glu");
}

Status LaunchPq2_0VectorGlu(const Args& a, Stream stream) {
  if (a.x2 != nullptr && a.x2 != a.x) return LaunchVectorGlu<Pq2_0Blocks, Pq2_0Blocks>(a, stream);
  if (a.rows <= 1) return LaunchPq2_0VectorGluForm<1, 4>(a, stream);
  if (a.rows <= 2) return LaunchPq2_0VectorGluForm<2, 4>(a, stream);
  if (a.rows <= 4) return LaunchPq2_0VectorGluForm<4, 4>(a, stream);
  if (a.rows <= 8) return LaunchPq2_0VectorGluForm<8, 2>(a, stream);
  return LaunchPq2_0VectorGluForm<16, 1>(a, stream);
}

// Two-launch block-32 INT8 activation quantization + dp4a for Q1_0 and PQ2_0 (F9b-SPEED):
// Launch 1 (QuantizeQ8_1Kernel) quantizes all input rows once into caller scratch (`a.prepared`)
// with 100% coalesced loads (1 warp per 32-element chunk). Launch 2 reads the L1/L2-resident
// quantized activations with zero shared memory and zero __syncthreads() barriers, streaming
// weights at full DRAM bandwidth across `Outs` output rows per warp (PDL-overlapped on sm_90+).
inline constexpr std::uint32_t kByteOnes = (1U << 24U) | (1U << 16U) | (1U << 8U) | 1U;
inline constexpr std::uint32_t kPq2Mask = (3U << 24U) | (3U << 16U) | (3U << 8U) | 3U;

constexpr std::uint64_t Align256U64(std::uint64_t b) { return ((b + 255U) / 256U) * 256U; }

__device__ __forceinline__ void Q8PdlSignal() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__device__ __forceinline__ void Q8PdlWait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  asm volatile("" : : : "memory");
}

template <auto Kernel, class... LaunchArgs>
Status LaunchQ8Pdl(dim3 grid, dim3 block, cudaStream_t stream, const char* label,
                   LaunchArgs... args) {
  static std::array<std::atomic<int>, 16> pdl_by_device{};
  int dev = 0;
  bool use_pdl = false;
  if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 &&
      static_cast<std::size_t>(dev) < pdl_by_device.size()) {
    int state = pdl_by_device[static_cast<std::size_t>(dev)].load(std::memory_order_relaxed);
    if (state == 0) {
      cudaFuncAttributes attrs{};
      const cudaError_t err = cudaFuncGetAttributes(&attrs, Kernel);
      if (err != cudaSuccess) {
        return std::unexpected(std::string(label) + ": " + cudaGetErrorString(err));
      }
      state = (attrs.binaryVersion >= 90 && attrs.ptxVersion >= 90) ? 2 : 1;
      pdl_by_device[static_cast<std::size_t>(dev)].store(state, std::memory_order_relaxed);
    }
    use_pdl = state == 2;
  } else {
    cudaFuncAttributes attrs{};
    const cudaError_t err = cudaFuncGetAttributes(&attrs, Kernel);
    if (err != cudaSuccess) {
      return std::unexpected(std::string(label) + ": " + cudaGetErrorString(err));
    }
    use_pdl = attrs.binaryVersion >= 90 && attrs.ptxVersion >= 90;
  }
  cudaError_t err = cudaSuccess;
  if (use_pdl) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = grid;
    config.blockDim = block;
    config.stream = stream;
    config.attrs = &attr;
    config.numAttrs = 1;
    err = cudaLaunchKernelEx(&config, Kernel, args...);
  } else {
    void* params[] = {static_cast<void*>(&args)...};
    err = cudaLaunchKernel(reinterpret_cast<const void*>(Kernel), grid, block, params, 0, stream);
  }
  if (err != cudaSuccess)
    return std::unexpected(std::string(label) + ": " + cudaGetErrorString(err));
  return {};
}

template <bool kQ1BitTransposed>
__global__ void __launch_bounds__(128)
    QuantizeQ8_1Kernel(const float* __restrict__ x, std::uint32_t rows, std::uint64_t x_stride,
                       std::uint32_t k, int* __restrict__ qs_out, void* __restrict__ meta_out) {
  Q8PdlSignal();
  constexpr std::uint32_t kFullMask = ~std::uint32_t{0};
  const std::uint32_t chunks = k >> 5U;
  const std::uint32_t warp_id = (blockIdx.x * (blockDim.x >> 5U)) + (threadIdx.x >> 5U);
  const std::uint32_t total = rows * chunks;
  if (warp_id >= total) return;
  const std::uint32_t t = warp_id / chunks;
  const std::uint32_t c = warp_id % chunks;
  const std::uint32_t lane = threadIdx.x & 31U;
  const float val = __ldg(x + (static_cast<std::uint64_t>(t) * x_stride) + (c * 32U) + lane);
  float amax = fabsf(val);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(kFullMask, amax, off));
  }
  const float d8 = amax * (1.0f / 127.0f);
  const float inv_d8 = amax > 0.0f ? (127.0f / amax) : 0.0f;
  const int qi = __float2int_rn(val * inv_d8);
  const std::uint32_t b0 = static_cast<std::uint8_t>(static_cast<std::int8_t>(qi));
  int* row_qs = qs_out + (static_cast<std::uint64_t>(t) * chunks * 8U) + (c * 8U);
  if constexpr (kQ1BitTransposed) {
    const std::uint32_t b1 = __shfl_down_sync(kFullMask, b0, 8);
    const std::uint32_t b2 = __shfl_down_sync(kFullMask, b0, 16);
    const std::uint32_t b3 = __shfl_down_sync(kFullMask, b0, 24);
    int sum_q = qi;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sum_q += __shfl_xor_sync(kFullMask, sum_q, off);
    }
    if (lane < 8U) {
      row_qs[lane] = static_cast<int>(b0 | (b1 << 8U) | (b2 << 16U) | (b3 << 24U));
    }
    if (lane == 0U) {
      auto* d8_sum = static_cast<uint2*>(meta_out);
      d8_sum[(static_cast<std::uint64_t>(t) * chunks) + c] =
          make_uint2(__float_as_uint(d8), static_cast<std::uint32_t>(sum_q));
    }
  } else {
    // Pack 4-way stride-4 elements per 16-element half: {0,4,8,12}, {1,5,9,13},
    // {2,6,10,14}, {3,7,11,15} so PQ2_0 consumes ((w >> 2k) & 0x03030303u) directly
    // via dp4a and subtracts sum_q once: sum(q*(c-1)) = sum(q*c) - sum(q).
    const std::uint32_t b4 = __shfl_down_sync(kFullMask, b0, 4);
    const std::uint32_t b8 = __shfl_down_sync(kFullMask, b0, 8);
    const std::uint32_t b12 = __shfl_down_sync(kFullMask, b0, 12);
    int sum_q = qi;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sum_q += __shfl_xor_sync(kFullMask, sum_q, off);
    }
    if ((lane & 12U) == 0U) {
      row_qs[((lane >> 4U) << 2U) | (lane & 3U)] =
          static_cast<int>(b0 | (b4 << 8U) | (b8 << 16U) | (b12 << 24U));
    }
    if (lane == 0U) {
      auto* d8_sum = static_cast<uint2*>(meta_out);
      d8_sum[(static_cast<std::uint64_t>(t) * chunks) + c] =
          make_uint2(__float_as_uint(d8), static_cast<std::uint32_t>(sum_q));
    }
  }
}

__device__ __forceinline__ int Q1Dot32(std::uint32_t q, const int4& q0, const int4& q1, int sum_q) {
  int s = 0;
  s = __dp4a(static_cast<int>((q >> 0U) & kByteOnes), q0.x, s);
  s = __dp4a(static_cast<int>((q >> 1U) & kByteOnes), q0.y, s);
  s = __dp4a(static_cast<int>((q >> 2U) & kByteOnes), q0.z, s);
  s = __dp4a(static_cast<int>((q >> 3U) & kByteOnes), q0.w, s);
  s = __dp4a(static_cast<int>((q >> 4U) & kByteOnes), q1.x, s);
  s = __dp4a(static_cast<int>((q >> 5U) & kByteOnes), q1.y, s);
  s = __dp4a(static_cast<int>((q >> 6U) & kByteOnes), q1.z, s);
  s = __dp4a(static_cast<int>((q >> 7U) & kByteOnes), q1.w, s);
  return (2 * s) - sum_q;
}

__device__ __forceinline__ int Pq2Dot32(std::uint32_t wlo, std::uint32_t whi, const int4& q0,
                                        const int4& q1, int sum_q) {
  int sumi = 0;
  sumi = __dp4a(static_cast<int>(wlo & kPq2Mask), q0.x, sumi);
  sumi = __dp4a(static_cast<int>((wlo >> 2U) & kPq2Mask), q0.y, sumi);
  sumi = __dp4a(static_cast<int>((wlo >> 4U) & kPq2Mask), q0.z, sumi);
  sumi = __dp4a(static_cast<int>((wlo >> 6U) & kPq2Mask), q0.w, sumi);
  sumi = __dp4a(static_cast<int>(whi & kPq2Mask), q1.x, sumi);
  sumi = __dp4a(static_cast<int>((whi >> 2U) & kPq2Mask), q1.y, sumi);
  sumi = __dp4a(static_cast<int>((whi >> 4U) & kPq2Mask), q1.z, sumi);
  sumi = __dp4a(static_cast<int>((whi >> 6U) & kPq2Mask), q1.w, sumi);
  return sumi - sum_q;
}

__device__ __forceinline__ void LoadPq2CodesSmem(const std::uint8_t* sb, std::uint32_t q_off,
                                                 std::uint32_t& wlo, std::uint32_t& whi) {
  const auto* qs16 = reinterpret_cast<const std::uint16_t*>(sb + q_off);
  wlo = static_cast<std::uint32_t>(qs16[0]) | (static_cast<std::uint32_t>(qs16[1]) << 16U);
  whi = static_cast<std::uint32_t>(qs16[2]) | (static_cast<std::uint32_t>(qs16[3]) << 16U);
}

// Note: `qs` and `d8_sum_in` / `d8_in` are written by the preceding PDL primary kernel
// (`QuantizeQ8_1Kernel`). They must NOT be `const __restrict__` or read via `__ldg()`, because
// nvcc lowers `const __restrict__` kernel args to `LDG.E.*.CONSTANT` (`ld.global.nc`), which
// ptxas legally hoists above `cudaGridDependencySynchronize()` (`ACQBULK`).
template <int Cols, int Outs>
__global__ void __launch_bounds__(kVectorWarps * 32)
    Q1_0VectorQ8Kernel(const Args a, int4* qs, uint2* d8_sum_in) {
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t wid = threadIdx.x >> 5U;
  const std::uint32_t warps = blockDim.x >> 5U;
  const std::uint32_t n0 = ((blockIdx.x * warps) + wid) * Outs;
  if (n0 >= a.outputs) return;
  const std::uint32_t chunks = a.w.k >> 5U;
  std::uint32_t row[Outs];
  const std::uint8_t* row_ptr[Outs];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    row[o] = a.first + min(n0 + static_cast<std::uint32_t>(o), a.outputs - 1U);
    row_ptr[o] = a.w.data + static_cast<std::uint64_t>(row[o]) * a.w.row_bytes;
  }
  float acc[Outs][Cols];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
#pragma unroll
    for (int t = 0; t < Cols; ++t) acc[o][t] = 0.0f;
  }
  if constexpr (Cols <= 4 && Outs == 1) {
    constexpr std::uint32_t kWarpBytes = 8U * kQ1_0BlockBytes;
    constexpr std::uint32_t kTileBytes = 4U * kWarpBytes;
    __shared__ alignas(16) std::uint8_t smem[4][kTileBytes];
    const bool aligned16 =
        ((reinterpret_cast<std::uintptr_t>(a.w.data) & 15U) == 0U) && ((a.w.row_bytes & 15U) == 0U);
    const std::uint32_t b_off = (lane >> 2U) * kQ1_0BlockBytes;
    const std::uint32_t q_off = b_off + 2U + ((lane & 3U) * 4U);
    std::uint32_t c_base = 0U;
    bool pdl_waited = false;
    if (aligned16) {
      auto* s128 = reinterpret_cast<uint4*>(smem[wid]);
      for (; c_base + 128U <= chunks; c_base += 128U) {
        const auto* p128 = reinterpret_cast<const uint4*>(
            row_ptr[0] + (static_cast<std::uint64_t>(c_base >> 5U) * kWarpBytes));
        const uint4 v0 = __ldg(p128 + lane);
        uint4 v1{};
        if (lane < 4U) v1 = __ldg(p128 + 32U + lane);
        s128[lane] = v0;
        if (lane < 4U) s128[32U + lane] = v1;
        if (!pdl_waited) {
          Q8PdlWait();
          pdl_waited = true;
        }
        __syncwarp();
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const std::uint8_t* sb = smem[wid] + (static_cast<std::uint32_t>(u) * kWarpBytes);
          const float d1 =
              __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(sb + b_off)));
          const auto* qs16 = reinterpret_cast<const unsigned short*>(sb + q_off);
          const std::uint32_t q =
              static_cast<std::uint32_t>(qs16[0]) | (static_cast<std::uint32_t>(qs16[1]) << 16U);
          const std::uint32_t c = c_base + (static_cast<std::uint32_t>(u) * 32U) + lane;
          if constexpr (Cols == 1) {
            const int4 q0 = qs[static_cast<std::uint64_t>(c) * 2U];
            const int4 q1 = qs[(static_cast<std::uint64_t>(c) * 2U) + 1U];
            const uint2 meta = d8_sum_in[c];
            acc[0][0] =
                fmaf(d1 * __uint_as_float(meta.x),
                     static_cast<float>(Q1Dot32(q, q0, q1, static_cast<int>(meta.y))), acc[0][0]);
          } else {
            const int m0 = static_cast<int>((q >> 0U) & kByteOnes);
            const int m1 = static_cast<int>((q >> 1U) & kByteOnes);
            const int m2 = static_cast<int>((q >> 2U) & kByteOnes);
            const int m3 = static_cast<int>((q >> 3U) & kByteOnes);
            const int m4 = static_cast<int>((q >> 4U) & kByteOnes);
            const int m5 = static_cast<int>((q >> 5U) & kByteOnes);
            const int m6 = static_cast<int>((q >> 6U) & kByteOnes);
            const int m7 = static_cast<int>((q >> 7U) & kByteOnes);
#pragma unroll
            for (int t = 0; t < Cols; ++t) {
              if (static_cast<std::uint32_t>(t) < a.rows) {
                const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
                const int4 q0 = qs[tc * 2U];
                const int4 q1 = qs[(tc * 2U) + 1U];
                const uint2 meta = d8_sum_in[tc];
                int s = 0;
                s = __dp4a(m0, q0.x, s);
                s = __dp4a(m1, q0.y, s);
                s = __dp4a(m2, q0.z, s);
                s = __dp4a(m3, q0.w, s);
                s = __dp4a(m4, q1.x, s);
                s = __dp4a(m5, q1.y, s);
                s = __dp4a(m6, q1.z, s);
                s = __dp4a(m7, q1.w, s);
                acc[0][t] = fmaf(d1 * __uint_as_float(meta.x),
                                 static_cast<float>((2 * s) - static_cast<int>(meta.y)), acc[0][t]);
              }
            }
          }
        }
        __syncwarp();
      }
    }
    for (std::uint32_t c = c_base + lane; c < chunks; c += 32U) {
      const std::uint8_t* b = row_ptr[0] + (static_cast<std::uint64_t>(c >> 2U) * kQ1_0BlockBytes);
      const float d1 =
          __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(b))));
      const auto* qs16 = reinterpret_cast<const unsigned short*>(b + 2U + ((c & 3U) * 4U));
      const std::uint32_t q = static_cast<std::uint32_t>(__ldg(qs16)) |
                              (static_cast<std::uint32_t>(__ldg(qs16 + 1)) << 16U);
      if (!pdl_waited) {
        Q8PdlWait();
        pdl_waited = true;
      }
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) {
          const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
          const int4 q0 = qs[tc * 2U];
          const int4 q1 = qs[(tc * 2U) + 1U];
          const uint2 meta = d8_sum_in[tc];
          acc[0][t] =
              fmaf(d1 * __uint_as_float(meta.x),
                   static_cast<float>(Q1Dot32(q, q0, q1, static_cast<int>(meta.y))), acc[0][t]);
        }
      }
    }
  } else {
    for (std::uint32_t c = lane; c < chunks; c += 32U) {
      const std::uint64_t blk_off = static_cast<std::uint64_t>(c >> 2U) * kQ1_0BlockBytes;
      const std::uint32_t sub_off = 2U + ((c & 3U) * 4U);
      float d1[Outs];
      std::uint32_t q[Outs];
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        const std::uint8_t* b = row_ptr[o] + blk_off;
        d1[o] = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(b))));
        const auto* qs16 = reinterpret_cast<const unsigned short*>(b + sub_off);
        q[o] = static_cast<std::uint32_t>(__ldg(qs16)) |
               (static_cast<std::uint32_t>(__ldg(qs16 + 1)) << 16U);
      }
      if (c == lane) Q8PdlWait();
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) {
          const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
          const int4 q0 = qs[tc * 2U];
          const int4 q1 = qs[(tc * 2U) + 1U];
          const uint2 meta = d8_sum_in[tc];
          const float d8 = __uint_as_float(meta.x);
          const int sum_q = static_cast<int>(meta.y);
#pragma unroll
          for (int o = 0; o < Outs; ++o) {
            acc[o][t] =
                fmaf(d1[o] * d8, static_cast<float>(Q1Dot32(q[o], q0, q1, sum_q)), acc[o][t]);
          }
        }
      }
    }
  }
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    const std::uint32_t n = n0 + static_cast<std::uint32_t>(o);
    const float scale = RowScale(a.w, row[o]);
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
        const float s = WarpSum(acc[o][t]);
        if (lane == 0 && n < a.outputs) {
          a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] = s * scale;
        }
      }
    }
  }
}

template <int Cols, int Outs>
__global__ void __launch_bounds__(kVectorWarps * 32)
    Q1_0VectorGluQ8Kernel(const Args a, int4* qs, uint2* d8_sum_in) {
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t wid = threadIdx.x >> 5U;
  const std::uint32_t warps = blockDim.x >> 5U;
  const std::uint32_t n0 = ((blockIdx.x * warps) + wid) * Outs;
  if (n0 >= a.outputs) return;
  const std::uint32_t chunks = a.w.k >> 5U;
  float g[Outs][Cols];
  float u[Outs][Cols];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      g[o][t] = 0.0f;
      u[o][t] = 0.0f;
    }
  }
  if constexpr (Cols <= 4 && Outs == 1) {
    constexpr std::uint32_t kWarpBytes = 8U * kQ1_0BlockBytes;
    constexpr std::uint32_t kTileBytes = 4U * kWarpBytes;
    __shared__ alignas(16) std::uint8_t smem[4][2][kTileBytes];
    const std::uint32_t idx = min(n0, a.outputs - 1U);
    const std::uint8_t* gp = a.w.data + (static_cast<std::uint64_t>(a.first + idx) * a.w.row_bytes);
    const std::uint8_t* up =
        a.w2.data + (static_cast<std::uint64_t>(a.first2 + idx) * a.w2.row_bytes);
    const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(a.w.data) & 15U) == 0U) &&
                           ((a.w.row_bytes & 15U) == 0U) &&
                           ((reinterpret_cast<std::uintptr_t>(a.w2.data) & 15U) == 0U) &&
                           ((a.w2.row_bytes & 15U) == 0U);
    const std::uint32_t b_off = (lane >> 2U) * kQ1_0BlockBytes;
    const std::uint32_t q_off = b_off + 2U + ((lane & 3U) * 4U);
    std::uint32_t c_base = 0U;
    bool pdl_waited = false;
    if (aligned16) {
      auto* gs128 = reinterpret_cast<uint4*>(smem[wid][0]);
      auto* us128 = reinterpret_cast<uint4*>(smem[wid][1]);
      for (; c_base + 128U <= chunks; c_base += 128U) {
        const std::uint64_t off = static_cast<std::uint64_t>(c_base >> 5U) * kWarpBytes;
        const auto* gp128 = reinterpret_cast<const uint4*>(gp + off);
        const auto* up128 = reinterpret_cast<const uint4*>(up + off);
        const uint4 gv0 = __ldg(gp128 + lane);
        const uint4 uv0 = __ldg(up128 + lane);
        uint4 gv1{};
        uint4 uv1{};
        if (lane < 4U) {
          gv1 = __ldg(gp128 + 32U + lane);
          uv1 = __ldg(up128 + 32U + lane);
        }
        gs128[lane] = gv0;
        us128[lane] = uv0;
        if (lane < 4U) {
          gs128[32U + lane] = gv1;
          us128[32U + lane] = uv1;
        }
        if (!pdl_waited) {
          Q8PdlWait();
          pdl_waited = true;
        }
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const std::uint8_t* gb = smem[wid][0] + (static_cast<std::uint32_t>(i) * kWarpBytes);
          const std::uint8_t* ub = smem[wid][1] + (static_cast<std::uint32_t>(i) * kWarpBytes);
          const float dg =
              __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(gb + b_off)));
          const auto* gqs = reinterpret_cast<const unsigned short*>(gb + q_off);
          const std::uint32_t gq =
              static_cast<std::uint32_t>(gqs[0]) | (static_cast<std::uint32_t>(gqs[1]) << 16U);
          const float du =
              __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(ub + b_off)));
          const auto* uqs = reinterpret_cast<const unsigned short*>(ub + q_off);
          const std::uint32_t uq =
              static_cast<std::uint32_t>(uqs[0]) | (static_cast<std::uint32_t>(uqs[1]) << 16U);
          const std::uint32_t c = c_base + (static_cast<std::uint32_t>(i) * 32U) + lane;
#pragma unroll
          for (int t = 0; t < Cols; ++t) {
            if (static_cast<std::uint32_t>(t) < a.rows) {
              const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
              const int4 q0 = qs[tc * 2U];
              const int4 q1 = qs[(tc * 2U) + 1U];
              const uint2 meta = d8_sum_in[tc];
              const float d8 = __uint_as_float(meta.x);
              const int sum_q = static_cast<int>(meta.y);
              g[0][t] = fmaf(dg * d8, static_cast<float>(Q1Dot32(gq, q0, q1, sum_q)), g[0][t]);
              u[0][t] = fmaf(du * d8, static_cast<float>(Q1Dot32(uq, q0, q1, sum_q)), u[0][t]);
            }
          }
        }
        __syncwarp();
      }
    }
    for (std::uint32_t c = c_base + lane; c < chunks; c += 32U) {
      const std::uint64_t blk_off = static_cast<std::uint64_t>(c >> 2U) * kQ1_0BlockBytes;
      const std::uint32_t sub_off = 2U + ((c & 3U) * 4U);
      const std::uint8_t* gb = gp + blk_off;
      const float dg =
          __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(gb))));
      const auto* gqs = reinterpret_cast<const unsigned short*>(gb + sub_off);
      const std::uint32_t gq = static_cast<std::uint32_t>(__ldg(gqs)) |
                               (static_cast<std::uint32_t>(__ldg(gqs + 1)) << 16U);
      const std::uint8_t* ub = up + blk_off;
      const float du =
          __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(ub))));
      const auto* uqs = reinterpret_cast<const unsigned short*>(ub + sub_off);
      const std::uint32_t uq = static_cast<std::uint32_t>(__ldg(uqs)) |
                               (static_cast<std::uint32_t>(__ldg(uqs + 1)) << 16U);
      if (!pdl_waited) {
        Q8PdlWait();
        pdl_waited = true;
      }
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) {
          const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
          const int4 q0 = qs[tc * 2U];
          const int4 q1 = qs[(tc * 2U) + 1U];
          const uint2 meta = d8_sum_in[tc];
          const float d8 = __uint_as_float(meta.x);
          const int sum_q = static_cast<int>(meta.y);
          g[0][t] = fmaf(dg * d8, static_cast<float>(Q1Dot32(gq, q0, q1, sum_q)), g[0][t]);
          u[0][t] = fmaf(du * d8, static_cast<float>(Q1Dot32(uq, q0, q1, sum_q)), u[0][t]);
        }
      }
    }
  } else {
    for (std::uint32_t c = lane; c < chunks; c += 32U) {
      const std::uint64_t blk_off = static_cast<std::uint64_t>(c >> 2U) * kQ1_0BlockBytes;
      const std::uint32_t sub_off = 2U + ((c & 3U) * 4U);
      float dg[Outs];
      float du[Outs];
      std::uint32_t gq[Outs];
      std::uint32_t uq[Outs];
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        const std::uint32_t idx = min(n0 + static_cast<std::uint32_t>(o), a.outputs - 1U);
        const std::uint8_t* gb =
            a.w.data + (static_cast<std::uint64_t>(a.first + idx) * a.w.row_bytes) + blk_off;
        dg[o] = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(gb))));
        const auto* gqs = reinterpret_cast<const unsigned short*>(gb + sub_off);
        gq[o] = static_cast<std::uint32_t>(__ldg(gqs)) |
                (static_cast<std::uint32_t>(__ldg(gqs + 1)) << 16U);
        const std::uint8_t* ub =
            a.w2.data + (static_cast<std::uint64_t>(a.first2 + idx) * a.w2.row_bytes) + blk_off;
        du[o] = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(ub))));
        const auto* uqs = reinterpret_cast<const unsigned short*>(ub + sub_off);
        uq[o] = static_cast<std::uint32_t>(__ldg(uqs)) |
                (static_cast<std::uint32_t>(__ldg(uqs + 1)) << 16U);
      }
      if (c == lane) Q8PdlWait();
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) {
          const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
          const int4 q0 = qs[tc * 2U];
          const int4 q1 = qs[(tc * 2U) + 1U];
          const uint2 meta = d8_sum_in[tc];
          const float d8 = __uint_as_float(meta.x);
          const int sum_q = static_cast<int>(meta.y);
#pragma unroll
          for (int o = 0; o < Outs; ++o) {
            g[o][t] = fmaf(dg[o] * d8, static_cast<float>(Q1Dot32(gq[o], q0, q1, sum_q)), g[o][t]);
            u[o][t] = fmaf(du[o] * d8, static_cast<float>(Q1Dot32(uq[o], q0, q1, sum_q)), u[o][t]);
          }
        }
      }
    }
  }
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    const std::uint32_t n = n0 + static_cast<std::uint32_t>(o);
    const std::uint32_t idx = min(n, a.outputs - 1U);
    const float gscale = RowScale(a.w, a.first + idx);
    const float uscale = RowScale(a.w2, a.first2 + idx);
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
        const float gs = WarpSum(g[o][t]);
        const float us = WarpSum(u[o][t]);
        if (lane == 0 && n < a.outputs) {
          a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] =
              Glu(a.glu, gs * gscale, us * uscale, a.limit);
        }
      }
    }
  }
}

template <int Cols, int Outs>
__global__ void __launch_bounds__(kVectorWarps * 32)
    Pq2_0VectorQ8Kernel(const Args a, int4* qs, uint2* d8_sum_in) {
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t wid = threadIdx.x >> 5U;
  const std::uint32_t warps = blockDim.x >> 5U;
  const std::uint32_t n0 = ((blockIdx.x * warps) + wid) * Outs;
  if (n0 >= a.outputs) return;
  const std::uint32_t chunks = a.w.k >> 5U;
  std::uint32_t row[Outs];
  const std::uint8_t* row_ptr[Outs];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    row[o] = a.first + min(n0 + static_cast<std::uint32_t>(o), a.outputs - 1U);
    row_ptr[o] = a.w.data + static_cast<std::uint64_t>(row[o]) * a.w.row_bytes;
  }
  float acc[Outs][Cols];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
#pragma unroll
    for (int t = 0; t < Cols; ++t) acc[o][t] = 0.0f;
  }
  if constexpr (Cols <= 4 && Outs == 1) {
    constexpr std::uint32_t kWarpBytes = 8U * kPq2_0BlockBytes;
    constexpr std::uint32_t kTileBytes = 2U * kWarpBytes;
    __shared__ alignas(16) std::uint8_t smem[kVectorWarps][kTileBytes];
    const bool aligned16 =
        ((reinterpret_cast<std::uintptr_t>(a.w.data) & 15U) == 0U) && ((a.w.row_bytes & 15U) == 0U);
    const std::uint32_t b_off = (lane >> 2U) * kPq2_0BlockBytes;
    const std::uint32_t q_off = b_off + 2U + ((lane & 3U) * 8U);
    std::uint32_t c_base = 0U;
    bool pdl_waited = false;
    if (aligned16) {
      auto* s128 = reinterpret_cast<uint4*>(smem[wid]);
      for (; c_base + 64U <= chunks; c_base += 64U) {
        const auto* p128 = reinterpret_cast<const uint4*>(
            row_ptr[0] + (static_cast<std::uint64_t>(c_base >> 5U) * kWarpBytes));
        const uint4 v0 = __ldg(p128 + lane);
        uint4 v1{};
        if (lane < 2U) v1 = __ldg(p128 + 32U + lane);
        s128[lane] = v0;
        if (lane < 2U) s128[32U + lane] = v1;
        if (!pdl_waited) {
          Q8PdlWait();
          pdl_waited = true;
        }
        __syncwarp();
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const std::uint8_t* sb = smem[wid] + (static_cast<std::uint32_t>(u) * kWarpBytes);
          const float d2 =
              __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(sb + b_off)));
          std::uint32_t wlo = 0U;
          std::uint32_t whi = 0U;
          LoadPq2CodesSmem(sb, q_off, wlo, whi);
          const std::uint32_t c = c_base + (static_cast<std::uint32_t>(u) * 32U) + lane;
          if constexpr (Cols == 1) {
            const int4 q0 = qs[static_cast<std::uint64_t>(c) * 2U];
            const int4 q1 = qs[(static_cast<std::uint64_t>(c) * 2U) + 1U];
            const uint2 meta = d8_sum_in[c];
            acc[0][0] =
                fmaf(d2 * __uint_as_float(meta.x),
                     static_cast<float>(Pq2Dot32(wlo, whi, q0, q1, static_cast<int>(meta.y))),
                     acc[0][0]);
          } else {
            const int tw0 = static_cast<int>(wlo & kPq2Mask);
            const int tw1 = static_cast<int>((wlo >> 2U) & kPq2Mask);
            const int tw2 = static_cast<int>((wlo >> 4U) & kPq2Mask);
            const int tw3 = static_cast<int>((wlo >> 6U) & kPq2Mask);
            const int tw4 = static_cast<int>(whi & kPq2Mask);
            const int tw5 = static_cast<int>((whi >> 2U) & kPq2Mask);
            const int tw6 = static_cast<int>((whi >> 4U) & kPq2Mask);
            const int tw7 = static_cast<int>((whi >> 6U) & kPq2Mask);
#pragma unroll
            for (int t = 0; t < Cols; ++t) {
              if (static_cast<std::uint32_t>(t) < a.rows) {
                const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
                const int4 q0 = qs[tc * 2U];
                const int4 q1 = qs[(tc * 2U) + 1U];
                const uint2 meta = d8_sum_in[tc];
                int sumi = 0;
                sumi = __dp4a(tw0, q0.x, sumi);
                sumi = __dp4a(tw1, q0.y, sumi);
                sumi = __dp4a(tw2, q0.z, sumi);
                sumi = __dp4a(tw3, q0.w, sumi);
                sumi = __dp4a(tw4, q1.x, sumi);
                sumi = __dp4a(tw5, q1.y, sumi);
                sumi = __dp4a(tw6, q1.z, sumi);
                sumi = __dp4a(tw7, q1.w, sumi);
                acc[0][t] = fmaf(d2 * __uint_as_float(meta.x),
                                 static_cast<float>(sumi - static_cast<int>(meta.y)), acc[0][t]);
              }
            }
          }
        }
        __syncwarp();
      }
      if (c_base + 32U <= chunks) {
        const auto* p128 = reinterpret_cast<const uint4*>(
            row_ptr[0] + (static_cast<std::uint64_t>(c_base >> 5U) * kWarpBytes));
        if (lane < 17U) s128[lane] = __ldg(p128 + lane);
        if (!pdl_waited) {
          Q8PdlWait();
          pdl_waited = true;
        }
        __syncwarp();
        const std::uint8_t* sb = smem[wid];
        const float d2 =
            __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(sb + b_off)));
        std::uint32_t wlo = 0U;
        std::uint32_t whi = 0U;
        LoadPq2CodesSmem(sb, q_off, wlo, whi);
        const std::uint32_t c = c_base + lane;
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          if (static_cast<std::uint32_t>(t) < a.rows) {
            const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
            const int4 q0 = qs[tc * 2U];
            const int4 q1 = qs[(tc * 2U) + 1U];
            const uint2 meta = d8_sum_in[tc];
            acc[0][t] =
                fmaf(d2 * __uint_as_float(meta.x),
                     static_cast<float>(Pq2Dot32(wlo, whi, q0, q1, static_cast<int>(meta.y))),
                     acc[0][t]);
          }
        }
        c_base += 32U;
      }
    }
    for (std::uint32_t c = c_base + lane; c < chunks; c += 32U) {
      const std::uint8_t* b = row_ptr[0] + (static_cast<std::uint64_t>(c >> 2U) * kPq2_0BlockBytes);
      const float d2 =
          __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(b))));
      const auto* qs16 = reinterpret_cast<const std::uint16_t*>(b + 2U + ((c & 3U) * 8U));
      const std::uint32_t wlo = static_cast<std::uint32_t>(__ldg(qs16 + 0)) |
                                (static_cast<std::uint32_t>(__ldg(qs16 + 1)) << 16U);
      const std::uint32_t whi = static_cast<std::uint32_t>(__ldg(qs16 + 2)) |
                                (static_cast<std::uint32_t>(__ldg(qs16 + 3)) << 16U);
      if (!pdl_waited) {
        Q8PdlWait();
        pdl_waited = true;
      }
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) {
          const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
          const int4 q0 = qs[tc * 2U];
          const int4 q1 = qs[(tc * 2U) + 1U];
          const uint2 meta = d8_sum_in[tc];
          acc[0][t] = fmaf(d2 * __uint_as_float(meta.x),
                           static_cast<float>(Pq2Dot32(wlo, whi, q0, q1, static_cast<int>(meta.y))),
                           acc[0][t]);
        }
      }
    }
  } else if constexpr (Cols <= 4) {
    constexpr std::uint32_t kWarpBytes = 8U * kPq2_0BlockBytes;
    __shared__ alignas(16) std::uint8_t smem[4][2U * kWarpBytes];
    const bool aligned16 = ((Outs % 2) == 0) &&
                           ((reinterpret_cast<std::uintptr_t>(a.w.data) & 15U) == 0U) &&
                           ((a.w.row_bytes & 15U) == 0U);
    const std::uint32_t b_off = (lane >> 2U) * kPq2_0BlockBytes;
    const std::uint32_t q_off = b_off + 2U + ((lane & 3U) * 8U);
    std::uint32_t c_base = 0U;
    bool pdl_waited = false;
    if constexpr ((Outs % 2) == 0) {
      if (aligned16) {
        auto* s128 = reinterpret_cast<uint4*>(smem[wid]);
        for (; c_base + 32U <= chunks; c_base += 32U) {
          const std::uint64_t off = static_cast<std::uint64_t>(c_base >> 5U) * kWarpBytes;
          const std::uint32_t c = c_base + lane;
          if (!pdl_waited) {
            Q8PdlWait();
            pdl_waited = true;
          }
          int4 a0[Cols];
          int4 a1[Cols];
          float d8[Cols];
          int sum_q[Cols];
#pragma unroll
          for (int t = 0; t < Cols; ++t) {
            if (static_cast<std::uint32_t>(t) < a.rows) {
              const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
              a0[t] = qs[tc * 2U];
              a1[t] = qs[(tc * 2U) + 1U];
              const uint2 meta = d8_sum_in[tc];
              d8[t] = __uint_as_float(meta.x);
              sum_q[t] = static_cast<int>(meta.y);
            }
          }
#pragma unroll
          for (int p = 0; p < Outs; p += 2) {
            const auto* pa = reinterpret_cast<const uint4*>(row_ptr[p] + off);
            const auto* pb = reinterpret_cast<const uint4*>(row_ptr[p + 1] + off);
            const uint4 v0 = lane < 17U ? __ldg(pa + lane) : __ldg(pb + (lane - 17U));
            uint4 v1{};
            if (lane < 2U) v1 = __ldg(pb + 15U + lane);
            s128[lane] = v0;
            if (lane < 2U) s128[32U + lane] = v1;
            __syncwarp();
#pragma unroll
            for (int k = 0; k < 2; ++k) {
              const int o = p + k;
              const std::uint8_t* sb = smem[wid] + (static_cast<std::uint32_t>(k) * kWarpBytes);
              const float d2 = __half2float(
                  __ushort_as_half(*reinterpret_cast<const unsigned short*>(sb + b_off)));
              std::uint32_t wlo = 0U;
              std::uint32_t whi = 0U;
              LoadPq2CodesSmem(sb, q_off, wlo, whi);
              const int tw0 = static_cast<int>(wlo & kPq2Mask);
              const int tw1 = static_cast<int>((wlo >> 2U) & kPq2Mask);
              const int tw2 = static_cast<int>((wlo >> 4U) & kPq2Mask);
              const int tw3 = static_cast<int>((wlo >> 6U) & kPq2Mask);
              const int tw4 = static_cast<int>(whi & kPq2Mask);
              const int tw5 = static_cast<int>((whi >> 2U) & kPq2Mask);
              const int tw6 = static_cast<int>((whi >> 4U) & kPq2Mask);
              const int tw7 = static_cast<int>((whi >> 6U) & kPq2Mask);
#pragma unroll
              for (int t = 0; t < Cols; ++t) {
                if (static_cast<std::uint32_t>(t) < a.rows) {
                  int sumi = 0;
                  sumi = __dp4a(tw0, a0[t].x, sumi);
                  sumi = __dp4a(tw1, a0[t].y, sumi);
                  sumi = __dp4a(tw2, a0[t].z, sumi);
                  sumi = __dp4a(tw3, a0[t].w, sumi);
                  sumi = __dp4a(tw4, a1[t].x, sumi);
                  sumi = __dp4a(tw5, a1[t].y, sumi);
                  sumi = __dp4a(tw6, a1[t].z, sumi);
                  sumi = __dp4a(tw7, a1[t].w, sumi);
                  acc[o][t] = fmaf(d2 * d8[t], static_cast<float>(sumi - sum_q[t]), acc[o][t]);
                }
              }
            }
            __syncwarp();
          }
        }
      }
    }
    for (std::uint32_t c = c_base + lane; c < chunks; c += 32U) {
      const std::uint64_t blk_off = static_cast<std::uint64_t>(c >> 2U) * kPq2_0BlockBytes;
      const std::uint32_t sub_off = 2U + ((c & 3U) * 8U);
      float d2[Outs];
      std::uint32_t wlo[Outs];
      std::uint32_t whi[Outs];
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        const std::uint8_t* b = row_ptr[o] + blk_off;
        d2[o] = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(b))));
        const auto* qs16 = reinterpret_cast<const std::uint16_t*>(b + sub_off);
        wlo[o] = static_cast<std::uint32_t>(__ldg(qs16 + 0)) |
                 (static_cast<std::uint32_t>(__ldg(qs16 + 1)) << 16U);
        whi[o] = static_cast<std::uint32_t>(__ldg(qs16 + 2)) |
                 (static_cast<std::uint32_t>(__ldg(qs16 + 3)) << 16U);
      }
      if (!pdl_waited) {
        Q8PdlWait();
        pdl_waited = true;
      }
      int4 a0[Cols];
      int4 a1[Cols];
      float d8[Cols];
      int sum_q[Cols];
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) {
          const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
          a0[t] = qs[tc * 2U];
          a1[t] = qs[(tc * 2U) + 1U];
          const uint2 meta = d8_sum_in[tc];
          d8[t] = __uint_as_float(meta.x);
          sum_q[t] = static_cast<int>(meta.y);
        }
      }
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        const int tw0 = static_cast<int>(wlo[o] & kPq2Mask);
        const int tw1 = static_cast<int>((wlo[o] >> 2U) & kPq2Mask);
        const int tw2 = static_cast<int>((wlo[o] >> 4U) & kPq2Mask);
        const int tw3 = static_cast<int>((wlo[o] >> 6U) & kPq2Mask);
        const int tw4 = static_cast<int>(whi[o] & kPq2Mask);
        const int tw5 = static_cast<int>((whi[o] >> 2U) & kPq2Mask);
        const int tw6 = static_cast<int>((whi[o] >> 4U) & kPq2Mask);
        const int tw7 = static_cast<int>((whi[o] >> 6U) & kPq2Mask);
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          if (static_cast<std::uint32_t>(t) < a.rows) {
            int sumi = 0;
            sumi = __dp4a(tw0, a0[t].x, sumi);
            sumi = __dp4a(tw1, a0[t].y, sumi);
            sumi = __dp4a(tw2, a0[t].z, sumi);
            sumi = __dp4a(tw3, a0[t].w, sumi);
            sumi = __dp4a(tw4, a1[t].x, sumi);
            sumi = __dp4a(tw5, a1[t].y, sumi);
            sumi = __dp4a(tw6, a1[t].z, sumi);
            sumi = __dp4a(tw7, a1[t].w, sumi);
            acc[o][t] = fmaf(d2[o] * d8[t], static_cast<float>(sumi - sum_q[t]), acc[o][t]);
          }
        }
      }
    }
  } else {
    for (std::uint32_t c = lane; c < chunks; c += 32U) {
      const std::uint64_t blk_off = static_cast<std::uint64_t>(c >> 2U) * kPq2_0BlockBytes;
      const std::uint32_t sub_off = 2U + ((c & 3U) * 8U);
      float d2[Outs];
      std::uint32_t wlo[Outs];
      std::uint32_t whi[Outs];
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        const std::uint8_t* b = row_ptr[o] + blk_off;
        d2[o] = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(b))));
        const auto* qs16 = reinterpret_cast<const std::uint16_t*>(b + sub_off);
        wlo[o] = static_cast<std::uint32_t>(__ldg(qs16 + 0)) |
                 (static_cast<std::uint32_t>(__ldg(qs16 + 1)) << 16U);
        whi[o] = static_cast<std::uint32_t>(__ldg(qs16 + 2)) |
                 (static_cast<std::uint32_t>(__ldg(qs16 + 3)) << 16U);
      }
      if (c == lane) Q8PdlWait();
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) {
          const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
          const int4 q0 = qs[tc * 2U];
          const int4 q1 = qs[(tc * 2U) + 1U];
          const uint2 meta = d8_sum_in[tc];
          const float d8 = __uint_as_float(meta.x);
          const int sum_q = static_cast<int>(meta.y);
#pragma unroll
          for (int o = 0; o < Outs; ++o) {
            acc[o][t] = fmaf(
                d2[o] * d8, static_cast<float>(Pq2Dot32(wlo[o], whi[o], q0, q1, sum_q)), acc[o][t]);
          }
        }
      }
    }
  }
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    const std::uint32_t n = n0 + static_cast<std::uint32_t>(o);
    const float scale = RowScale(a.w, row[o]);
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
        const float s = WarpSum(acc[o][t]);
        if (lane == 0 && n < a.outputs) {
          a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] = s * scale;
        }
      }
    }
  }
}

template <int Cols, int Outs>
__global__ void __launch_bounds__(kVectorWarps * 32)
    Pq2_0VectorGluQ8Kernel(const Args a, int4* qs, uint2* d8_sum_in) {
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t wid = threadIdx.x >> 5U;
  const std::uint32_t warps = blockDim.x >> 5U;
  const std::uint32_t n0 = ((blockIdx.x * warps) + wid) * Outs;
  if (n0 >= a.outputs) return;
  const std::uint32_t chunks = a.w.k >> 5U;
  float g[Outs][Cols];
  float u[Outs][Cols];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      g[o][t] = 0.0f;
      u[o][t] = 0.0f;
    }
  }
  if constexpr (Cols <= 4 && Outs == 1) {
    constexpr std::uint32_t kWarpBytes = 8U * kPq2_0BlockBytes;
    constexpr std::uint32_t kTileBytes = 2U * kWarpBytes;
    __shared__ alignas(16) std::uint8_t smem[4][2][kTileBytes];
    const std::uint32_t idx = min(n0, a.outputs - 1U);
    const std::uint8_t* gp = a.w.data + (static_cast<std::uint64_t>(a.first + idx) * a.w.row_bytes);
    const std::uint8_t* up =
        a.w2.data + (static_cast<std::uint64_t>(a.first2 + idx) * a.w2.row_bytes);
    const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(a.w.data) & 15U) == 0U) &&
                           ((a.w.row_bytes & 15U) == 0U) &&
                           ((reinterpret_cast<std::uintptr_t>(a.w2.data) & 15U) == 0U) &&
                           ((a.w2.row_bytes & 15U) == 0U);
    const std::uint32_t b_off = (lane >> 2U) * kPq2_0BlockBytes;
    const std::uint32_t q_off = b_off + 2U + ((lane & 3U) * 8U);
    std::uint32_t c_base = 0U;
    bool pdl_waited = false;
    if (aligned16) {
      auto* gs128 = reinterpret_cast<uint4*>(smem[wid][0]);
      auto* us128 = reinterpret_cast<uint4*>(smem[wid][1]);
      for (; c_base + 64U <= chunks; c_base += 64U) {
        const std::uint64_t off = static_cast<std::uint64_t>(c_base >> 5U) * kWarpBytes;
        const auto* gp128 = reinterpret_cast<const uint4*>(gp + off);
        const auto* up128 = reinterpret_cast<const uint4*>(up + off);
        const uint4 gv0 = __ldg(gp128 + lane);
        const uint4 uv0 = __ldg(up128 + lane);
        uint4 tail{};
        if (lane < 4U) {
          tail = (lane < 2U) ? __ldg(gp128 + 32U + lane) : __ldg(up128 + 30U + lane);
        }
        gs128[lane] = gv0;
        us128[lane] = uv0;
        if (lane < 4U) {
          if (lane < 2U) {
            gs128[32U + lane] = tail;
          } else {
            us128[30U + lane] = tail;
          }
        }
        if (!pdl_waited) {
          Q8PdlWait();
          pdl_waited = true;
        }
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const std::uint8_t* gb = smem[wid][0] + (static_cast<std::uint32_t>(i) * kWarpBytes);
          const std::uint8_t* ub = smem[wid][1] + (static_cast<std::uint32_t>(i) * kWarpBytes);
          const float dg =
              __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(gb + b_off)));
          std::uint32_t gwlo = 0U;
          std::uint32_t gwhi = 0U;
          LoadPq2CodesSmem(gb, q_off, gwlo, gwhi);
          const float du =
              __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(ub + b_off)));
          std::uint32_t uwlo = 0U;
          std::uint32_t uwhi = 0U;
          LoadPq2CodesSmem(ub, q_off, uwlo, uwhi);
          const std::uint32_t c = c_base + (static_cast<std::uint32_t>(i) * 32U) + lane;
#pragma unroll
          for (int t = 0; t < Cols; ++t) {
            if (static_cast<std::uint32_t>(t) < a.rows) {
              const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
              const int4 q0 = qs[tc * 2U];
              const int4 q1 = qs[(tc * 2U) + 1U];
              const uint2 meta = d8_sum_in[tc];
              const float d8 = __uint_as_float(meta.x);
              const int sum_q = static_cast<int>(meta.y);
              g[0][t] =
                  fmaf(dg * d8, static_cast<float>(Pq2Dot32(gwlo, gwhi, q0, q1, sum_q)), g[0][t]);
              u[0][t] =
                  fmaf(du * d8, static_cast<float>(Pq2Dot32(uwlo, uwhi, q0, q1, sum_q)), u[0][t]);
            }
          }
        }
        __syncwarp();
      }
      if (c_base + 32U <= chunks) {
        const std::uint64_t off = static_cast<std::uint64_t>(c_base >> 5U) * kWarpBytes;
        const auto* gp128 = reinterpret_cast<const uint4*>(gp + off);
        const auto* up128 = reinterpret_cast<const uint4*>(up + off);
        const uint4 v0 = lane < 17U ? __ldg(gp128 + lane) : __ldg(up128 + (lane - 17U));
        uint4 v1{};
        if (lane < 2U) v1 = __ldg(up128 + 15U + lane);
        if (lane < 17U) {
          gs128[lane] = v0;
        } else {
          us128[lane - 17U] = v0;
        }
        if (lane < 2U) us128[15U + lane] = v1;
        if (!pdl_waited) {
          Q8PdlWait();
          pdl_waited = true;
        }
        __syncwarp();
        const std::uint8_t* gb = smem[wid][0];
        const std::uint8_t* ub = smem[wid][1];
        const float dg =
            __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(gb + b_off)));
        std::uint32_t gwlo = 0U;
        std::uint32_t gwhi = 0U;
        LoadPq2CodesSmem(gb, q_off, gwlo, gwhi);
        const float du =
            __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(ub + b_off)));
        std::uint32_t uwlo = 0U;
        std::uint32_t uwhi = 0U;
        LoadPq2CodesSmem(ub, q_off, uwlo, uwhi);
        const std::uint32_t c = c_base + lane;
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          if (static_cast<std::uint32_t>(t) < a.rows) {
            const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
            const int4 q0 = qs[tc * 2U];
            const int4 q1 = qs[(tc * 2U) + 1U];
            const uint2 meta = d8_sum_in[tc];
            const float d8 = __uint_as_float(meta.x);
            const int sum_q = static_cast<int>(meta.y);
            g[0][t] =
                fmaf(dg * d8, static_cast<float>(Pq2Dot32(gwlo, gwhi, q0, q1, sum_q)), g[0][t]);
            u[0][t] =
                fmaf(du * d8, static_cast<float>(Pq2Dot32(uwlo, uwhi, q0, q1, sum_q)), u[0][t]);
          }
        }
        c_base += 32U;
      }
    }
    for (std::uint32_t c = c_base + lane; c < chunks; c += 32U) {
      const std::uint64_t blk_off = static_cast<std::uint64_t>(c >> 2U) * kPq2_0BlockBytes;
      const std::uint32_t sub_off = 2U + ((c & 3U) * 8U);
      const std::uint8_t* gb = gp + blk_off;
      const float dg =
          __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(gb))));
      const auto* gqs = reinterpret_cast<const std::uint16_t*>(gb + sub_off);
      const std::uint32_t gwlo = static_cast<std::uint32_t>(__ldg(gqs + 0)) |
                                 (static_cast<std::uint32_t>(__ldg(gqs + 1)) << 16U);
      const std::uint32_t gwhi = static_cast<std::uint32_t>(__ldg(gqs + 2)) |
                                 (static_cast<std::uint32_t>(__ldg(gqs + 3)) << 16U);
      const std::uint8_t* ub = up + blk_off;
      const float du =
          __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(ub))));
      const auto* uqs = reinterpret_cast<const std::uint16_t*>(ub + sub_off);
      const std::uint32_t uwlo = static_cast<std::uint32_t>(__ldg(uqs + 0)) |
                                 (static_cast<std::uint32_t>(__ldg(uqs + 1)) << 16U);
      const std::uint32_t uwhi = static_cast<std::uint32_t>(__ldg(uqs + 2)) |
                                 (static_cast<std::uint32_t>(__ldg(uqs + 3)) << 16U);
      if (!pdl_waited) {
        Q8PdlWait();
        pdl_waited = true;
      }
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) {
          const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
          const int4 q0 = qs[tc * 2U];
          const int4 q1 = qs[(tc * 2U) + 1U];
          const uint2 meta = d8_sum_in[tc];
          const float d8 = __uint_as_float(meta.x);
          const int sum_q = static_cast<int>(meta.y);
          g[0][t] = fmaf(dg * d8, static_cast<float>(Pq2Dot32(gwlo, gwhi, q0, q1, sum_q)), g[0][t]);
          u[0][t] = fmaf(du * d8, static_cast<float>(Pq2Dot32(uwlo, uwhi, q0, q1, sum_q)), u[0][t]);
        }
      }
    }
  } else if constexpr (Cols <= 4) {
    constexpr std::uint32_t kWarpBytes = 8U * kPq2_0BlockBytes;
    __shared__ alignas(16) std::uint8_t smem[4][2U * kWarpBytes];
    const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(a.w.data) & 15U) == 0U) &&
                           ((a.w.row_bytes & 15U) == 0U) &&
                           ((reinterpret_cast<std::uintptr_t>(a.w2.data) & 15U) == 0U) &&
                           ((a.w2.row_bytes & 15U) == 0U);
    const std::uint32_t b_off = (lane >> 2U) * kPq2_0BlockBytes;
    const std::uint32_t q_off = b_off + 2U + ((lane & 3U) * 8U);
    std::uint32_t c_base = 0U;
    bool pdl_waited = false;
    if (aligned16) {
      auto* s128 = reinterpret_cast<uint4*>(smem[wid]);
      for (; c_base + 32U <= chunks; c_base += 32U) {
        const std::uint64_t off = static_cast<std::uint64_t>(c_base >> 5U) * kWarpBytes;
        const std::uint32_t c = c_base + lane;
        if (!pdl_waited) {
          Q8PdlWait();
          pdl_waited = true;
        }
        int4 a0[Cols];
        int4 a1[Cols];
        float d8[Cols];
        int sum_q[Cols];
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          if (static_cast<std::uint32_t>(t) < a.rows) {
            const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
            a0[t] = qs[tc * 2U];
            a1[t] = qs[(tc * 2U) + 1U];
            const uint2 meta = d8_sum_in[tc];
            d8[t] = __uint_as_float(meta.x);
            sum_q[t] = static_cast<int>(meta.y);
          }
        }
#pragma unroll
        for (int o = 0; o < Outs; ++o) {
          const std::uint32_t idx = min(n0 + static_cast<std::uint32_t>(o), a.outputs - 1U);
          const auto* gp = reinterpret_cast<const uint4*>(
              a.w.data + (static_cast<std::uint64_t>(a.first + idx) * a.w.row_bytes) + off);
          const auto* up = reinterpret_cast<const uint4*>(
              a.w2.data + (static_cast<std::uint64_t>(a.first2 + idx) * a.w2.row_bytes) + off);
          const uint4 v0 = lane < 17U ? __ldg(gp + lane) : __ldg(up + (lane - 17U));
          uint4 v1{};
          if (lane < 2U) v1 = __ldg(up + 15U + lane);
          s128[lane] = v0;
          if (lane < 2U) s128[32U + lane] = v1;
          __syncwarp();
          const std::uint8_t* gb = smem[wid];
          const std::uint8_t* ub = smem[wid] + kWarpBytes;
          const float dg =
              __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(gb + b_off)));
          std::uint32_t gwlo = 0U;
          std::uint32_t gwhi = 0U;
          LoadPq2CodesSmem(gb, q_off, gwlo, gwhi);
          const float du =
              __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(ub + b_off)));
          std::uint32_t uwlo = 0U;
          std::uint32_t uwhi = 0U;
          LoadPq2CodesSmem(ub, q_off, uwlo, uwhi);
#pragma unroll
          for (int t = 0; t < Cols; ++t) {
            if (static_cast<std::uint32_t>(t) < a.rows) {
              g[o][t] =
                  fmaf(dg * d8[t], static_cast<float>(Pq2Dot32(gwlo, gwhi, a0[t], a1[t], sum_q[t])),
                       g[o][t]);
              u[o][t] =
                  fmaf(du * d8[t], static_cast<float>(Pq2Dot32(uwlo, uwhi, a0[t], a1[t], sum_q[t])),
                       u[o][t]);
            }
          }
          __syncwarp();
        }
      }
    }
    for (std::uint32_t c = c_base + lane; c < chunks; c += 32U) {
      const std::uint64_t blk_off = static_cast<std::uint64_t>(c >> 2U) * kPq2_0BlockBytes;
      const std::uint32_t sub_off = 2U + ((c & 3U) * 8U);
      float dg[Outs];
      float du[Outs];
      std::uint32_t gwlo[Outs];
      std::uint32_t gwhi[Outs];
      std::uint32_t uwlo[Outs];
      std::uint32_t uwhi[Outs];
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        const std::uint32_t idx = min(n0 + static_cast<std::uint32_t>(o), a.outputs - 1U);
        const std::uint8_t* gb =
            a.w.data + (static_cast<std::uint64_t>(a.first + idx) * a.w.row_bytes) + blk_off;
        dg[o] = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(gb))));
        const auto* gqs = reinterpret_cast<const std::uint16_t*>(gb + sub_off);
        gwlo[o] = static_cast<std::uint32_t>(__ldg(gqs + 0)) |
                  (static_cast<std::uint32_t>(__ldg(gqs + 1)) << 16U);
        gwhi[o] = static_cast<std::uint32_t>(__ldg(gqs + 2)) |
                  (static_cast<std::uint32_t>(__ldg(gqs + 3)) << 16U);
        const std::uint8_t* ub =
            a.w2.data + (static_cast<std::uint64_t>(a.first2 + idx) * a.w2.row_bytes) + blk_off;
        du[o] = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(ub))));
        const auto* uqs = reinterpret_cast<const std::uint16_t*>(ub + sub_off);
        uwlo[o] = static_cast<std::uint32_t>(__ldg(uqs + 0)) |
                  (static_cast<std::uint32_t>(__ldg(uqs + 1)) << 16U);
        uwhi[o] = static_cast<std::uint32_t>(__ldg(uqs + 2)) |
                  (static_cast<std::uint32_t>(__ldg(uqs + 3)) << 16U);
      }
      if (!pdl_waited) {
        Q8PdlWait();
        pdl_waited = true;
      }
      int4 a0[Cols];
      int4 a1[Cols];
      float d8[Cols];
      int sum_q[Cols];
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) {
          const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
          a0[t] = qs[tc * 2U];
          a1[t] = qs[(tc * 2U) + 1U];
          const uint2 meta = d8_sum_in[tc];
          d8[t] = __uint_as_float(meta.x);
          sum_q[t] = static_cast<int>(meta.y);
        }
      }
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        const int tg0 = static_cast<int>(gwlo[o] & kPq2Mask);
        const int tg1 = static_cast<int>((gwlo[o] >> 2U) & kPq2Mask);
        const int tg2 = static_cast<int>((gwlo[o] >> 4U) & kPq2Mask);
        const int tg3 = static_cast<int>((gwlo[o] >> 6U) & kPq2Mask);
        const int tg4 = static_cast<int>(gwhi[o] & kPq2Mask);
        const int tg5 = static_cast<int>((gwhi[o] >> 2U) & kPq2Mask);
        const int tg6 = static_cast<int>((gwhi[o] >> 4U) & kPq2Mask);
        const int tg7 = static_cast<int>((gwhi[o] >> 6U) & kPq2Mask);
        const int tu0 = static_cast<int>(uwlo[o] & kPq2Mask);
        const int tu1 = static_cast<int>((uwlo[o] >> 2U) & kPq2Mask);
        const int tu2 = static_cast<int>((uwlo[o] >> 4U) & kPq2Mask);
        const int tu3 = static_cast<int>((uwlo[o] >> 6U) & kPq2Mask);
        const int tu4 = static_cast<int>(uwhi[o] & kPq2Mask);
        const int tu5 = static_cast<int>((uwhi[o] >> 2U) & kPq2Mask);
        const int tu6 = static_cast<int>((uwhi[o] >> 4U) & kPq2Mask);
        const int tu7 = static_cast<int>((uwhi[o] >> 6U) & kPq2Mask);
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          if (static_cast<std::uint32_t>(t) < a.rows) {
            int sg = 0;
            sg = __dp4a(tg0, a0[t].x, sg);
            sg = __dp4a(tg1, a0[t].y, sg);
            sg = __dp4a(tg2, a0[t].z, sg);
            sg = __dp4a(tg3, a0[t].w, sg);
            sg = __dp4a(tg4, a1[t].x, sg);
            sg = __dp4a(tg5, a1[t].y, sg);
            sg = __dp4a(tg6, a1[t].z, sg);
            sg = __dp4a(tg7, a1[t].w, sg);
            int su = 0;
            su = __dp4a(tu0, a0[t].x, su);
            su = __dp4a(tu1, a0[t].y, su);
            su = __dp4a(tu2, a0[t].z, su);
            su = __dp4a(tu3, a0[t].w, su);
            su = __dp4a(tu4, a1[t].x, su);
            su = __dp4a(tu5, a1[t].y, su);
            su = __dp4a(tu6, a1[t].z, su);
            su = __dp4a(tu7, a1[t].w, su);
            g[o][t] = fmaf(dg[o] * d8[t], static_cast<float>(sg - sum_q[t]), g[o][t]);
            u[o][t] = fmaf(du[o] * d8[t], static_cast<float>(su - sum_q[t]), u[o][t]);
          }
        }
      }
    }
  } else {
    for (std::uint32_t c = lane; c < chunks; c += 32U) {
      const std::uint64_t blk_off = static_cast<std::uint64_t>(c >> 2U) * kPq2_0BlockBytes;
      const std::uint32_t sub_off = 2U + ((c & 3U) * 8U);
      float dg[Outs];
      float du[Outs];
      std::uint32_t gwlo[Outs];
      std::uint32_t gwhi[Outs];
      std::uint32_t uwlo[Outs];
      std::uint32_t uwhi[Outs];
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        const std::uint32_t idx = min(n0 + static_cast<std::uint32_t>(o), a.outputs - 1U);
        const std::uint8_t* gb =
            a.w.data + (static_cast<std::uint64_t>(a.first + idx) * a.w.row_bytes) + blk_off;
        dg[o] = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(gb))));
        const auto* gqs = reinterpret_cast<const std::uint16_t*>(gb + sub_off);
        gwlo[o] = static_cast<std::uint32_t>(__ldg(gqs + 0)) |
                  (static_cast<std::uint32_t>(__ldg(gqs + 1)) << 16U);
        gwhi[o] = static_cast<std::uint32_t>(__ldg(gqs + 2)) |
                  (static_cast<std::uint32_t>(__ldg(gqs + 3)) << 16U);
        const std::uint8_t* ub =
            a.w2.data + (static_cast<std::uint64_t>(a.first2 + idx) * a.w2.row_bytes) + blk_off;
        du[o] = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(ub))));
        const auto* uqs = reinterpret_cast<const std::uint16_t*>(ub + sub_off);
        uwlo[o] = static_cast<std::uint32_t>(__ldg(uqs + 0)) |
                  (static_cast<std::uint32_t>(__ldg(uqs + 1)) << 16U);
        uwhi[o] = static_cast<std::uint32_t>(__ldg(uqs + 2)) |
                  (static_cast<std::uint32_t>(__ldg(uqs + 3)) << 16U);
      }
      if (c == lane) Q8PdlWait();
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) {
          const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
          const int4 q0 = qs[tc * 2U];
          const int4 q1 = qs[(tc * 2U) + 1U];
          const uint2 meta = d8_sum_in[tc];
          const float d8 = __uint_as_float(meta.x);
          const int sum_q = static_cast<int>(meta.y);
#pragma unroll
          for (int o = 0; o < Outs; ++o) {
            g[o][t] = fmaf(dg[o] * d8,
                           static_cast<float>(Pq2Dot32(gwlo[o], gwhi[o], q0, q1, sum_q)), g[o][t]);
            u[o][t] = fmaf(du[o] * d8,
                           static_cast<float>(Pq2Dot32(uwlo[o], uwhi[o], q0, q1, sum_q)), u[o][t]);
          }
        }
      }
    }
  }
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    const std::uint32_t n = n0 + static_cast<std::uint32_t>(o);
    const std::uint32_t idx = min(n, a.outputs - 1U);
    const float gscale = RowScale(a.w, a.first + idx);
    const float uscale = RowScale(a.w2, a.first2 + idx);
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
        const float gs = WarpSum(g[o][t]);
        const float us = WarpSum(u[o][t]);
        if (lane == 0 && n < a.outputs) {
          a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] =
              Glu(a.glu, gs * gscale, us * uscale, a.limit);
        }
      }
    }
  }
}

struct Q8ScratchViews {
  int* qs = nullptr;
  void* meta = nullptr;
};

Q8ScratchViews ViewsOfQ8Scratch(const Args& a) {
  auto* base = static_cast<std::byte*>(a.prepared);
  const std::uint64_t qs_bytes = Align256U64(static_cast<std::uint64_t>(a.rows) * a.w.k);
  return {.qs = reinterpret_cast<int*>(base), .meta = base + qs_bytes};
}

template <bool kQ1BitTransposed>
Status LaunchQuantizeQ8_1(const Args& a, const Q8ScratchViews& v, cudaStream_t s) {
  const std::uint32_t total_warps = a.rows * (a.w.k >> 5U);
  const std::uint32_t warps = total_warps <= 256U ? 2U : 4U;
  QuantizeQ8_1Kernel<kQ1BitTransposed><<<Blocks(total_warps, warps), warps * 32U, 0, s>>>(
      a.x, a.rows, a.x_stride, a.w.k, v.qs, v.meta);
  return Launched("llmp.decode.quantize_q8_1");
}

// Single-row (rows == 1) 4-warp-per-row split-K Q1_0 vector product:
// loads up to 256 chunks (64 blocks = 1152 bytes = 72 uint4s) per iteration in
// one coalesced uint4 burst with zero scalar tail for all K % 1024 == 0 and
// 4x higher SM warp occupancy on narrow outputs (e.g. N <= 128).
__global__ void __launch_bounds__(128)
    Q1_0VectorQ8RowKernel(const Args a, int4* qs, uint2* d8_sum_in) {
  const std::uint32_t n = blockIdx.x;
  if (n >= a.outputs) return;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wid = tid >> 5U;
  const std::uint32_t row = a.first + n;
  const std::uint8_t* row_ptr = a.w.data + (static_cast<std::uint64_t>(row) * a.w.row_bytes);
  const std::uint32_t chunks = a.w.k >> 5U;
  constexpr std::uint32_t kWarpBytes = 8U * kQ1_0BlockBytes;
  constexpr std::uint32_t kTileBytes = 8U * kWarpBytes;  // 256 chunks = 1152 bytes = 72 uint4s
  __shared__ alignas(16) std::uint8_t smem[kTileBytes];
  __shared__ float red[4];
  const bool aligned16 =
      ((reinterpret_cast<std::uintptr_t>(a.w.data) & 15U) == 0U) && ((a.w.row_bytes & 15U) == 0U);
  float acc = 0.0f;
  std::uint32_t c_base = 0U;
  bool pdl_waited = false;
  if (aligned16) {
    auto* s128 = reinterpret_cast<uint4*>(smem);
    while (c_base + 32U <= chunks) {
      const std::uint32_t rem_full = (chunks - c_base) & ~31U;
      const std::uint32_t tile_chunks = rem_full < 256U ? rem_full : 256U;
      const std::uint32_t n_u4 = (tile_chunks >> 5U) * 9U;
      const auto* p128 = reinterpret_cast<const uint4*>(
          row_ptr + (static_cast<std::uint64_t>(c_base >> 5U) * kWarpBytes));
      if (tid < n_u4) s128[tid] = __ldg(p128 + tid);
      if (!pdl_waited) {
        Q8PdlWait();
        pdl_waited = true;
      }
      __syncthreads();
#pragma unroll
      for (std::uint32_t step = 0U; step < 256U; step += 128U) {
        const std::uint32_t local_c = step + tid;
        if (local_c < tile_chunks) {
          const std::uint32_t b_off = (local_c >> 2U) * kQ1_0BlockBytes;
          const std::uint32_t q_off = b_off + 2U + ((local_c & 3U) * 4U);
          const float d1 = __half2float(
              __ushort_as_half(*reinterpret_cast<const unsigned short*>(smem + b_off)));
          const auto* qs16 = reinterpret_cast<const unsigned short*>(smem + q_off);
          const std::uint32_t q =
              static_cast<std::uint32_t>(qs16[0]) | (static_cast<std::uint32_t>(qs16[1]) << 16U);
          const std::uint32_t c = c_base + local_c;
          const int4 q0 = qs[static_cast<std::uint64_t>(c) * 2U];
          const int4 q1 = qs[(static_cast<std::uint64_t>(c) * 2U) + 1U];
          const uint2 meta = d8_sum_in[c];
          acc = fmaf(d1 * __uint_as_float(meta.x),
                     static_cast<float>(Q1Dot32(q, q0, q1, static_cast<int>(meta.y))), acc);
        }
      }
      c_base += tile_chunks;
      if (c_base + 32U <= chunks) __syncthreads();
    }
  }
  for (std::uint32_t c = c_base + tid; c < chunks; c += 128U) {
    const std::uint8_t* b = row_ptr + (static_cast<std::uint64_t>(c >> 2U) * kQ1_0BlockBytes);
    const float d1 =
        __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(b))));
    const auto* qs16 = reinterpret_cast<const unsigned short*>(b + 2U + ((c & 3U) * 4U));
    const std::uint32_t q = static_cast<std::uint32_t>(__ldg(qs16)) |
                            (static_cast<std::uint32_t>(__ldg(qs16 + 1)) << 16U);
    if (!pdl_waited) {
      Q8PdlWait();
      pdl_waited = true;
    }
    const int4 q0 = qs[static_cast<std::uint64_t>(c) * 2U];
    const int4 q1 = qs[(static_cast<std::uint64_t>(c) * 2U) + 1U];
    const uint2 meta = d8_sum_in[c];
    acc = fmaf(d1 * __uint_as_float(meta.x),
               static_cast<float>(Q1Dot32(q, q0, q1, static_cast<int>(meta.y))), acc);
  }
  acc = WarpSum(acc);
  if (lane == 0U) red[wid] = acc;
  __syncthreads();
  if (wid == 0U) {
    float total = lane < 4U ? red[lane] : 0.0f;
    total += __shfl_xor_sync(~0U, total, 2);
    total += __shfl_xor_sync(~0U, total, 1);
    if (lane == 0U) {
      a.y[n] = total * RowScale(a.w, row);
    }
  }
}

// Single-row (rows == 1) 4-warp-per-row split-K Q1_0 fused GLU product.
__global__ void __launch_bounds__(128)
    Q1_0VectorGluQ8RowKernel(const Args a, int4* qs, uint2* d8_sum_in) {
  const std::uint32_t n = blockIdx.x;
  if (n >= a.outputs) return;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wid = tid >> 5U;
  const std::uint32_t grow = a.first + n;
  const std::uint32_t urow = a.first2 + n;
  const std::uint8_t* gp = a.w.data + (static_cast<std::uint64_t>(grow) * a.w.row_bytes);
  const std::uint8_t* up = a.w2.data + (static_cast<std::uint64_t>(urow) * a.w2.row_bytes);
  const std::uint32_t chunks = a.w.k >> 5U;
  constexpr std::uint32_t kWarpBytes = 8U * kQ1_0BlockBytes;
  constexpr std::uint32_t kTileBytes = 8U * kWarpBytes;
  __shared__ alignas(16) std::uint8_t smem[2][kTileBytes];
  __shared__ float red_g[4];
  __shared__ float red_u[4];
  const bool aligned16 =
      ((reinterpret_cast<std::uintptr_t>(a.w.data) & 15U) == 0U) && ((a.w.row_bytes & 15U) == 0U) &&
      ((reinterpret_cast<std::uintptr_t>(a.w2.data) & 15U) == 0U) && ((a.w2.row_bytes & 15U) == 0U);
  float g = 0.0f;
  float u = 0.0f;
  std::uint32_t c_base = 0U;
  bool pdl_waited = false;
  if (aligned16) {
    auto* gs128 = reinterpret_cast<uint4*>(smem[0]);
    auto* us128 = reinterpret_cast<uint4*>(smem[1]);
    while (c_base + 32U <= chunks) {
      const std::uint32_t rem_full = (chunks - c_base) & ~31U;
      const std::uint32_t tile_chunks = rem_full < 256U ? rem_full : 256U;
      const std::uint32_t n_u4 = (tile_chunks >> 5U) * 9U;
      const std::uint64_t off = static_cast<std::uint64_t>(c_base >> 5U) * kWarpBytes;
      const auto* gp128 = reinterpret_cast<const uint4*>(gp + off);
      const auto* up128 = reinterpret_cast<const uint4*>(up + off);
      if (tid < n_u4) {
        gs128[tid] = __ldg(gp128 + tid);
        us128[tid] = __ldg(up128 + tid);
      }
      if (!pdl_waited) {
        Q8PdlWait();
        pdl_waited = true;
      }
      __syncthreads();
#pragma unroll
      for (std::uint32_t step = 0U; step < 256U; step += 128U) {
        const std::uint32_t local_c = step + tid;
        if (local_c < tile_chunks) {
          const std::uint32_t b_off = (local_c >> 2U) * kQ1_0BlockBytes;
          const std::uint32_t q_off = b_off + 2U + ((local_c & 3U) * 4U);
          const float dg = __half2float(
              __ushort_as_half(*reinterpret_cast<const unsigned short*>(smem[0] + b_off)));
          const auto* gqs = reinterpret_cast<const unsigned short*>(smem[0] + q_off);
          const std::uint32_t gq =
              static_cast<std::uint32_t>(gqs[0]) | (static_cast<std::uint32_t>(gqs[1]) << 16U);
          const float du = __half2float(
              __ushort_as_half(*reinterpret_cast<const unsigned short*>(smem[1] + b_off)));
          const auto* uqs = reinterpret_cast<const unsigned short*>(smem[1] + q_off);
          const std::uint32_t uq =
              static_cast<std::uint32_t>(uqs[0]) | (static_cast<std::uint32_t>(uqs[1]) << 16U);
          const std::uint32_t c = c_base + local_c;
          const int4 q0 = qs[static_cast<std::uint64_t>(c) * 2U];
          const int4 q1 = qs[(static_cast<std::uint64_t>(c) * 2U) + 1U];
          const uint2 meta = d8_sum_in[c];
          const float d8 = __uint_as_float(meta.x);
          const int sum_q = static_cast<int>(meta.y);
          g = fmaf(dg * d8, static_cast<float>(Q1Dot32(gq, q0, q1, sum_q)), g);
          u = fmaf(du * d8, static_cast<float>(Q1Dot32(uq, q0, q1, sum_q)), u);
        }
      }
      c_base += tile_chunks;
      if (c_base + 32U <= chunks) __syncthreads();
    }
  }
  for (std::uint32_t c = c_base + tid; c < chunks; c += 128U) {
    const std::uint64_t blk_off = static_cast<std::uint64_t>(c >> 2U) * kQ1_0BlockBytes;
    const std::uint32_t sub_off = 2U + ((c & 3U) * 4U);
    const std::uint8_t* gb = gp + blk_off;
    const float dg =
        __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(gb))));
    const auto* gqs = reinterpret_cast<const unsigned short*>(gb + sub_off);
    const std::uint32_t gq = static_cast<std::uint32_t>(__ldg(gqs)) |
                             (static_cast<std::uint32_t>(__ldg(gqs + 1)) << 16U);
    const std::uint8_t* ub = up + blk_off;
    const float du =
        __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(ub))));
    const auto* uqs = reinterpret_cast<const unsigned short*>(ub + sub_off);
    const std::uint32_t uq = static_cast<std::uint32_t>(__ldg(uqs)) |
                             (static_cast<std::uint32_t>(__ldg(uqs + 1)) << 16U);
    if (!pdl_waited) {
      Q8PdlWait();
      pdl_waited = true;
    }
    const int4 q0 = qs[static_cast<std::uint64_t>(c) * 2U];
    const int4 q1 = qs[(static_cast<std::uint64_t>(c) * 2U) + 1U];
    const uint2 meta = d8_sum_in[c];
    const float d8 = __uint_as_float(meta.x);
    const int sum_q = static_cast<int>(meta.y);
    g = fmaf(dg * d8, static_cast<float>(Q1Dot32(gq, q0, q1, sum_q)), g);
    u = fmaf(du * d8, static_cast<float>(Q1Dot32(uq, q0, q1, sum_q)), u);
  }
  g = WarpSum(g);
  u = WarpSum(u);
  if (lane == 0U) {
    red_g[wid] = g;
    red_u[wid] = u;
  }
  __syncthreads();
  if (wid == 0U) {
    float gs = lane < 4U ? red_g[lane] : 0.0f;
    float us = lane < 4U ? red_u[lane] : 0.0f;
    gs += __shfl_xor_sync(~0U, gs, 2);
    gs += __shfl_xor_sync(~0U, gs, 1);
    us += __shfl_xor_sync(~0U, us, 2);
    us += __shfl_xor_sync(~0U, us, 1);
    if (lane == 0U) {
      a.y[n] = Glu(a.glu, gs * RowScale(a.w, grow), us * RowScale(a.w2, urow), a.limit);
    }
  }
}

template <int Cols, int Outs>
Status LaunchQ1_0VectorQ8Form(const Args& a, const Q8ScratchViews& v, cudaStream_t s) {
  const std::uint32_t warps = (Outs == 1 && a.outputs <= 128U)    ? 1U
                              : (Cols <= 4 && Outs == 1)          ? 4U
                              : (Outs >= 8 && a.outputs <= 2048U) ? 2U
                              : (Outs <= 4 && a.outputs >= 4096U) ? 8U
                                                                  : 4U;
  return LaunchQ8Pdl<Q1_0VectorQ8Kernel<Cols, Outs>>(
      dim3(Blocks(a.outputs, warps * Outs)), dim3(warps * 32U), s, "llmp.decode.vector_q8", a,
      reinterpret_cast<int4*>(v.qs), static_cast<uint2*>(v.meta));
}

Status LaunchQ1_0VectorQ8Body(const Args& a, const Q8ScratchViews& v, cudaStream_t s) {
  if (a.rows <= 1) {
    return LaunchQ8Pdl<Q1_0VectorQ8RowKernel>(
        dim3(a.outputs), dim3(128U), s, "llmp.decode.vector_q8", a, reinterpret_cast<int4*>(v.qs),
        static_cast<uint2*>(v.meta));
  }
  if (a.outputs <= 128U) {
    if (a.rows <= 2) return LaunchQ1_0VectorQ8Form<2, 1>(a, v, s);
    if (a.rows <= 4) return LaunchQ1_0VectorQ8Form<4, 1>(a, v, s);
  }
  if (a.rows <= 2) {
    if (a.w.k >= 8192U) return LaunchQ1_0VectorQ8Form<2, 1>(a, v, s);
    return LaunchQ1_0VectorQ8Form<2, 8>(a, v, s);
  }
  if (a.rows <= 4) return LaunchQ1_0VectorQ8Form<4, 8>(a, v, s);
  if (a.rows <= 8) return LaunchQ1_0VectorQ8Form<8, 2>(a, v, s);
  return LaunchQ1_0VectorQ8Form<16, 2>(a, v, s);
}

Status LaunchQ1_0VectorQ8(const Args& a, Stream stream) {
  auto* s = static_cast<cudaStream_t>(stream);
  const auto v = ViewsOfQ8Scratch(a);
  if (auto ok = LaunchQuantizeQ8_1<true>(a, v, s); !ok) return ok;
  return LaunchQ1_0VectorQ8Body(a, v, s);
}

Status LaunchQ1_0PreparedVectorQ8(const Args& a, Stream stream) {
  auto* s = static_cast<cudaStream_t>(stream);
  const auto v = ViewsOfQ8Scratch(a);
  return LaunchQ1_0VectorQ8Body(a, v, s);
}

template <int Cols, int Outs>
Status LaunchQ1_0VectorGluQ8Form(const Args& a, const Q8ScratchViews& v, cudaStream_t s) {
  const std::uint32_t warps = (Cols <= 4 && Outs == 1)            ? 4U
                              : (Outs >= 4 && a.outputs <= 1024U) ? 2U
                              : (a.outputs >= 4096U)              ? 8U
                                                                  : 4U;
  return LaunchQ8Pdl<Q1_0VectorGluQ8Kernel<Cols, Outs>>(
      dim3(Blocks(a.outputs, warps * Outs)), dim3(warps * 32U), s, "llmp.decode.vector_glu_q8", a,
      reinterpret_cast<int4*>(v.qs), static_cast<uint2*>(v.meta));
}

Status LaunchQ1_0VectorGluQ8(const Args& a, Stream stream) {
  if (a.x2 != nullptr && a.x2 != a.x) return LaunchVectorGlu<Q1_0Blocks, Q1_0Blocks>(a, stream);
  auto* s = static_cast<cudaStream_t>(stream);
  const auto v = ViewsOfQ8Scratch(a);
  if (auto ok = LaunchQuantizeQ8_1<true>(a, v, s); !ok) return ok;
  if (a.rows <= 1) {
    return LaunchQ8Pdl<Q1_0VectorGluQ8RowKernel>(
        dim3(a.outputs), dim3(128U), s, "llmp.decode.vector_glu_q8", a,
        reinterpret_cast<int4*>(v.qs), static_cast<uint2*>(v.meta));
  }
  if (a.rows <= 2) return LaunchQ1_0VectorGluQ8Form<2, 1>(a, v, s);
  if (a.rows <= 4) return LaunchQ1_0VectorGluQ8Form<4, 1>(a, v, s);
  if (a.rows <= 8) return LaunchQ1_0VectorGluQ8Form<8, 2>(a, v, s);
  return LaunchQ1_0VectorGluQ8Form<16, 1>(a, v, s);
}

// Single-row (rows == 1) 4-warp-per-row split-K PQ2_0 vector product:
// loads up to 224 chunks (56 blocks = 1904 bytes = 119 uint4s <= 128) per
// iteration in one coalesced uint4 burst with zero scalar tail for all
// K % 1024 == 0 and 4x higher SM warp occupancy on narrow outputs (N <= 128).
__global__ void __launch_bounds__(128)
    Pq2_0VectorQ8RowKernel(const Args a, int4* qs, uint2* d8_sum_in) {
  const std::uint32_t n = blockIdx.x;
  if (n >= a.outputs) return;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wid = tid >> 5U;
  const std::uint32_t row = a.first + n;
  const std::uint8_t* row_ptr = a.w.data + (static_cast<std::uint64_t>(row) * a.w.row_bytes);
  const std::uint32_t chunks = a.w.k >> 5U;
  constexpr std::uint32_t kWarpBytes = 8U * kPq2_0BlockBytes;  // 32 chunks = 272 bytes = 17 uint4s
  constexpr std::uint32_t kTileWarps = 7U;                     // 7 * 17 = 119 uint4s <= 128
  constexpr std::uint32_t kTileChunks = kTileWarps * 32U;
  constexpr std::uint32_t kTileBytes = kTileWarps * kWarpBytes;
  __shared__ alignas(16) std::uint8_t smem[kTileBytes];
  __shared__ float red[4];
  const bool aligned16 =
      ((reinterpret_cast<std::uintptr_t>(a.w.data) & 15U) == 0U) && ((a.w.row_bytes & 15U) == 0U);
  float acc = 0.0f;
  std::uint32_t c_base = 0U;
  bool pdl_waited = false;
  if (aligned16) {
    auto* s128 = reinterpret_cast<uint4*>(smem);
    while (c_base + 32U <= chunks) {
      const std::uint32_t rem_full = (chunks - c_base) & ~31U;
      const std::uint32_t tile_chunks = rem_full < kTileChunks ? rem_full : kTileChunks;
      const std::uint32_t n_u4 = (tile_chunks >> 5U) * 17U;
      const auto* p128 = reinterpret_cast<const uint4*>(
          row_ptr + (static_cast<std::uint64_t>(c_base >> 5U) * kWarpBytes));
      if (tid < n_u4) s128[tid] = __ldg(p128 + tid);
      if (!pdl_waited) {
        Q8PdlWait();
        pdl_waited = true;
      }
      __syncthreads();
#pragma unroll
      for (std::uint32_t step = 0U; step < kTileChunks; step += 128U) {
        const std::uint32_t local_c = step + tid;
        if (local_c < tile_chunks) {
          const std::uint32_t b_off = (local_c >> 2U) * kPq2_0BlockBytes;
          const std::uint32_t q_off = b_off + 2U + ((local_c & 3U) * 8U);
          const float d2 = __half2float(
              __ushort_as_half(*reinterpret_cast<const unsigned short*>(smem + b_off)));
          std::uint32_t wlo = 0U;
          std::uint32_t whi = 0U;
          LoadPq2CodesSmem(smem, q_off, wlo, whi);
          const std::uint32_t c = c_base + local_c;
          const int4 q0 = qs[static_cast<std::uint64_t>(c) * 2U];
          const int4 q1 = qs[(static_cast<std::uint64_t>(c) * 2U) + 1U];
          const uint2 meta = d8_sum_in[c];
          acc = fmaf(d2 * __uint_as_float(meta.x),
                     static_cast<float>(Pq2Dot32(wlo, whi, q0, q1, static_cast<int>(meta.y))), acc);
        }
      }
      c_base += tile_chunks;
      if (c_base + 32U <= chunks) __syncthreads();
    }
  }
  for (std::uint32_t c = c_base + tid; c < chunks; c += 128U) {
    const std::uint8_t* b = row_ptr + (static_cast<std::uint64_t>(c >> 2U) * kPq2_0BlockBytes);
    const float d2 =
        __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(b))));
    const auto* qs16 = reinterpret_cast<const std::uint16_t*>(b + 2U + ((c & 3U) * 8U));
    const std::uint32_t wlo = static_cast<std::uint32_t>(__ldg(qs16 + 0)) |
                              (static_cast<std::uint32_t>(__ldg(qs16 + 1)) << 16U);
    const std::uint32_t whi = static_cast<std::uint32_t>(__ldg(qs16 + 2)) |
                              (static_cast<std::uint32_t>(__ldg(qs16 + 3)) << 16U);
    if (!pdl_waited) {
      Q8PdlWait();
      pdl_waited = true;
    }
    const int4 q0 = qs[static_cast<std::uint64_t>(c) * 2U];
    const int4 q1 = qs[(static_cast<std::uint64_t>(c) * 2U) + 1U];
    const uint2 meta = d8_sum_in[c];
    acc = fmaf(d2 * __uint_as_float(meta.x),
               static_cast<float>(Pq2Dot32(wlo, whi, q0, q1, static_cast<int>(meta.y))), acc);
  }
  acc = WarpSum(acc);
  if (lane == 0U) red[wid] = acc;
  __syncthreads();
  if (wid == 0U) {
    float total = lane < 4U ? red[lane] : 0.0f;
    total += __shfl_xor_sync(~0U, total, 2);
    total += __shfl_xor_sync(~0U, total, 1);
    if (lane == 0U) {
      a.y[n] = total * RowScale(a.w, row);
    }
  }
}

// Single-row (rows == 1) 4-warp-per-row split-K PQ2_0 fused GLU product.
__global__ void __launch_bounds__(128)
    Pq2_0VectorGluQ8RowKernel(const Args a, int4* qs, uint2* d8_sum_in) {
  const std::uint32_t n = blockIdx.x;
  if (n >= a.outputs) return;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wid = tid >> 5U;
  const std::uint32_t grow = a.first + n;
  const std::uint32_t urow = a.first2 + n;
  const std::uint8_t* gp = a.w.data + (static_cast<std::uint64_t>(grow) * a.w.row_bytes);
  const std::uint8_t* up = a.w2.data + (static_cast<std::uint64_t>(urow) * a.w2.row_bytes);
  const std::uint32_t chunks = a.w.k >> 5U;
  constexpr std::uint32_t kWarpBytes = 8U * kPq2_0BlockBytes;
  constexpr std::uint32_t kTileWarps = 7U;
  constexpr std::uint32_t kTileChunks = kTileWarps * 32U;
  constexpr std::uint32_t kTileBytes = kTileWarps * kWarpBytes;
  __shared__ alignas(16) std::uint8_t smem[2][kTileBytes];
  __shared__ float red_g[4];
  __shared__ float red_u[4];
  const bool aligned16 =
      ((reinterpret_cast<std::uintptr_t>(a.w.data) & 15U) == 0U) && ((a.w.row_bytes & 15U) == 0U) &&
      ((reinterpret_cast<std::uintptr_t>(a.w2.data) & 15U) == 0U) && ((a.w2.row_bytes & 15U) == 0U);
  float g = 0.0f;
  float u = 0.0f;
  std::uint32_t c_base = 0U;
  bool pdl_waited = false;
  if (aligned16) {
    auto* gs128 = reinterpret_cast<uint4*>(smem[0]);
    auto* us128 = reinterpret_cast<uint4*>(smem[1]);
    while (c_base + 32U <= chunks) {
      const std::uint32_t rem_full = (chunks - c_base) & ~31U;
      const std::uint32_t tile_chunks = rem_full < kTileChunks ? rem_full : kTileChunks;
      const std::uint32_t n_u4 = (tile_chunks >> 5U) * 17U;
      const std::uint64_t off = static_cast<std::uint64_t>(c_base >> 5U) * kWarpBytes;
      const auto* gp128 = reinterpret_cast<const uint4*>(gp + off);
      const auto* up128 = reinterpret_cast<const uint4*>(up + off);
      if (tid < n_u4) {
        gs128[tid] = __ldg(gp128 + tid);
        us128[tid] = __ldg(up128 + tid);
      }
      if (!pdl_waited) {
        Q8PdlWait();
        pdl_waited = true;
      }
      __syncthreads();
#pragma unroll
      for (std::uint32_t step = 0U; step < kTileChunks; step += 128U) {
        const std::uint32_t local_c = step + tid;
        if (local_c < tile_chunks) {
          const std::uint32_t b_off = (local_c >> 2U) * kPq2_0BlockBytes;
          const std::uint32_t q_off = b_off + 2U + ((local_c & 3U) * 8U);
          const float dg = __half2float(
              __ushort_as_half(*reinterpret_cast<const unsigned short*>(smem[0] + b_off)));
          std::uint32_t gwlo = 0U;
          std::uint32_t gwhi = 0U;
          LoadPq2CodesSmem(smem[0], q_off, gwlo, gwhi);
          const float du = __half2float(
              __ushort_as_half(*reinterpret_cast<const unsigned short*>(smem[1] + b_off)));
          std::uint32_t uwlo = 0U;
          std::uint32_t uwhi = 0U;
          LoadPq2CodesSmem(smem[1], q_off, uwlo, uwhi);
          const std::uint32_t c = c_base + local_c;
          const int4 q0 = qs[static_cast<std::uint64_t>(c) * 2U];
          const int4 q1 = qs[(static_cast<std::uint64_t>(c) * 2U) + 1U];
          const uint2 meta = d8_sum_in[c];
          const float d8 = __uint_as_float(meta.x);
          const int sum_q = static_cast<int>(meta.y);
          g = fmaf(dg * d8, static_cast<float>(Pq2Dot32(gwlo, gwhi, q0, q1, sum_q)), g);
          u = fmaf(du * d8, static_cast<float>(Pq2Dot32(uwlo, uwhi, q0, q1, sum_q)), u);
        }
      }
      c_base += tile_chunks;
      if (c_base + 32U <= chunks) __syncthreads();
    }
  }
  for (std::uint32_t c = c_base + tid; c < chunks; c += 128U) {
    const std::uint64_t blk_off = static_cast<std::uint64_t>(c >> 2U) * kPq2_0BlockBytes;
    const std::uint32_t sub_off = 2U + ((c & 3U) * 8U);
    const std::uint8_t* gb = gp + blk_off;
    const float dg =
        __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(gb))));
    const auto* gqs = reinterpret_cast<const std::uint16_t*>(gb + sub_off);
    const std::uint32_t gwlo = static_cast<std::uint32_t>(__ldg(gqs + 0)) |
                               (static_cast<std::uint32_t>(__ldg(gqs + 1)) << 16U);
    const std::uint32_t gwhi = static_cast<std::uint32_t>(__ldg(gqs + 2)) |
                               (static_cast<std::uint32_t>(__ldg(gqs + 3)) << 16U);
    const std::uint8_t* ub = up + blk_off;
    const float du =
        __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(ub))));
    const auto* uqs = reinterpret_cast<const std::uint16_t*>(ub + sub_off);
    const std::uint32_t uwlo = static_cast<std::uint32_t>(__ldg(uqs + 0)) |
                               (static_cast<std::uint32_t>(__ldg(uqs + 1)) << 16U);
    const std::uint32_t uwhi = static_cast<std::uint32_t>(__ldg(uqs + 2)) |
                               (static_cast<std::uint32_t>(__ldg(uqs + 3)) << 16U);
    if (!pdl_waited) {
      Q8PdlWait();
      pdl_waited = true;
    }
    const int4 q0 = qs[static_cast<std::uint64_t>(c) * 2U];
    const int4 q1 = qs[(static_cast<std::uint64_t>(c) * 2U) + 1U];
    const uint2 meta = d8_sum_in[c];
    const float d8 = __uint_as_float(meta.x);
    const int sum_q = static_cast<int>(meta.y);
    g = fmaf(dg * d8, static_cast<float>(Pq2Dot32(gwlo, gwhi, q0, q1, sum_q)), g);
    u = fmaf(du * d8, static_cast<float>(Pq2Dot32(uwlo, uwhi, q0, q1, sum_q)), u);
  }
  g = WarpSum(g);
  u = WarpSum(u);
  if (lane == 0U) {
    red_g[wid] = g;
    red_u[wid] = u;
  }
  __syncthreads();
  if (wid == 0U) {
    float gs = lane < 4U ? red_g[lane] : 0.0f;
    float us = lane < 4U ? red_u[lane] : 0.0f;
    gs += __shfl_xor_sync(~0U, gs, 2);
    gs += __shfl_xor_sync(~0U, gs, 1);
    us += __shfl_xor_sync(~0U, us, 2);
    us += __shfl_xor_sync(~0U, us, 1);
    if (lane == 0U) {
      a.y[n] = Glu(a.glu, gs * RowScale(a.w, grow), us * RowScale(a.w2, urow), a.limit);
    }
  }
}

template <int Cols, int Outs>
Status LaunchPq2_0VectorQ8Form(const Args& a, const Q8ScratchViews& v, cudaStream_t s) {
  const std::uint32_t warps = (Outs == 1 && a.outputs <= 128U)    ? 1U
                              : (Outs == 1)                       ? 8U
                              : (Cols <= 4)                       ? 4U
                              : (Outs >= 4 && a.outputs <= 1024U) ? 2U
                                                                  : 4U;
  return LaunchQ8Pdl<Pq2_0VectorQ8Kernel<Cols, Outs>>(
      dim3(Blocks(a.outputs, warps * Outs)), dim3(warps * 32U), s, "llmp.decode.vector_q8", a,
      reinterpret_cast<int4*>(v.qs), static_cast<uint2*>(v.meta));
}

Status LaunchPq2_0VectorQ8Body(const Args& a, const Q8ScratchViews& v, cudaStream_t s) {
  if (a.rows <= 1) {
    return LaunchQ8Pdl<Pq2_0VectorQ8RowKernel>(
        dim3(a.outputs), dim3(128U), s, "llmp.decode.vector_q8", a, reinterpret_cast<int4*>(v.qs),
        static_cast<uint2*>(v.meta));
  }
  if (a.rows <= 2) return LaunchPq2_0VectorQ8Form<2, 1>(a, v, s);
  if (a.rows <= 4) {
    if (a.outputs <= 128U || a.outputs >= 8192U || a.w.k >= 8192U) {
      return LaunchPq2_0VectorQ8Form<4, 1>(a, v, s);
    }
    return LaunchPq2_0VectorQ8Form<4, 4>(a, v, s);
  }
  if (a.rows <= 8) return LaunchPq2_0VectorQ8Form<8, 2>(a, v, s);
  return LaunchPq2_0VectorQ8Form<16, 2>(a, v, s);
}

Status LaunchPq2_0VectorQ8(const Args& a, Stream stream) {
  auto* s = static_cast<cudaStream_t>(stream);
  const auto v = ViewsOfQ8Scratch(a);
  if (auto ok = LaunchQuantizeQ8_1<false>(a, v, s); !ok) return ok;
  return LaunchPq2_0VectorQ8Body(a, v, s);
}

Status LaunchPq2_0PreparedVectorQ8(const Args& a, Stream stream) {
  auto* s = static_cast<cudaStream_t>(stream);
  const auto v = ViewsOfQ8Scratch(a);
  return LaunchPq2_0VectorQ8Body(a, v, s);
}

template <int Cols, int Outs>
Status LaunchPq2_0VectorGluQ8Form(const Args& a, const Q8ScratchViews& v, cudaStream_t s) {
  const std::uint32_t warps = (Cols <= 4) ? 4U : (Outs >= 4 && a.outputs <= 1024U) ? 2U : 4U;
  return LaunchQ8Pdl<Pq2_0VectorGluQ8Kernel<Cols, Outs>>(
      dim3(Blocks(a.outputs, warps * Outs)), dim3(warps * 32U), s, "llmp.decode.vector_glu_q8", a,
      reinterpret_cast<int4*>(v.qs), static_cast<uint2*>(v.meta));
}

Status LaunchPq2_0VectorGluQ8(const Args& a, Stream stream) {
  if (a.x2 != nullptr && a.x2 != a.x) return LaunchVectorGlu<Pq2_0Blocks, Pq2_0Blocks>(a, stream);
  auto* s = static_cast<cudaStream_t>(stream);
  const auto v = ViewsOfQ8Scratch(a);
  if (auto ok = LaunchQuantizeQ8_1<false>(a, v, s); !ok) return ok;
  if (a.rows <= 1) {
    return LaunchQ8Pdl<Pq2_0VectorGluQ8RowKernel>(
        dim3(a.outputs), dim3(128U), s, "llmp.decode.vector_glu_q8", a,
        reinterpret_cast<int4*>(v.qs), static_cast<uint2*>(v.meta));
  }
  if (a.rows <= 2) return LaunchPq2_0VectorGluQ8Form<2, 1>(a, v, s);
  if (a.rows <= 4) return LaunchPq2_0VectorGluQ8Form<4, 1>(a, v, s);
  if (a.rows <= 8) return LaunchPq2_0VectorGluQ8Form<8, 2>(a, v, s);
  return LaunchPq2_0VectorGluQ8Form<16, 1>(a, v, s);
}

template <typename T>
__device__ __forceinline__ std::uint16_t Raw16(T v) {
  return *reinterpret_cast<const std::uint16_t*>(&v);
}

// Coalesced 8-element (16-byte uint4) per-thread dequantization for Q1_0 -> BF16/F16.
template <typename T>
__global__ void __launch_bounds__(256) DequantRowsQ1_0Kernel(const DequantRowsArgs a) {
  const std::uint32_t groups = a.w.k / 8U;
  const std::uint64_t total = static_cast<std::uint64_t>(a.rows) * groups;
  auto* out = static_cast<uint4*>(a.out);
  for (std::uint64_t i = (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
       i < total; i += static_cast<std::uint64_t>(gridDim.x) * blockDim.x) {
    const auto r = static_cast<std::uint32_t>(i / groups);
    const auto g = static_cast<std::uint32_t>(i % groups);
    const std::uint8_t* b = a.w.data + (static_cast<std::uint64_t>(a.first + r) * a.w.row_bytes) +
                            (static_cast<std::uint64_t>(g >> 4U) * kQ1_0BlockBytes);
    const std::uint16_t d_raw = __ldg(reinterpret_cast<const std::uint16_t*>(b));
    const std::uint16_t pos = std::is_same_v<T, __half>
                                  ? d_raw
                                  : Raw16(FromFloat<T>(__half2float(__ushort_as_half(d_raw))));
    const std::uint16_t neg = static_cast<std::uint16_t>(pos ^ 0x8000U);
    const std::uint32_t bits = Byte(b + 2U + (g & 15U));
    union {
      std::uint16_t h[8];
      uint4 q;
    } packed;
#pragma unroll
    for (std::uint32_t j = 0; j < 8U; ++j) {
      packed.h[j] = (bits & (1U << j)) != 0U ? pos : neg;
    }
    out[(static_cast<std::uint64_t>(r) * groups) + g] = packed.q;
  }
}

// Coalesced 8-element (16-byte uint4) per-thread dequantization for PQ2_0 -> BF16/F16.
template <typename T>
__global__ void __launch_bounds__(256) DequantRowsPq2_0Kernel(const DequantRowsArgs a) {
  const std::uint32_t groups = a.w.k / 8U;
  const std::uint64_t total = static_cast<std::uint64_t>(a.rows) * groups;
  auto* out = static_cast<uint4*>(a.out);
  for (std::uint64_t i = (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
       i < total; i += static_cast<std::uint64_t>(gridDim.x) * blockDim.x) {
    const auto r = static_cast<std::uint32_t>(i / groups);
    const auto g = static_cast<std::uint32_t>(i % groups);
    const std::uint8_t* b = a.w.data + (static_cast<std::uint64_t>(a.first + r) * a.w.row_bytes) +
                            (static_cast<std::uint64_t>(g >> 4U) * kPq2_0BlockBytes);
    const std::uint16_t d_raw = __ldg(reinterpret_cast<const std::uint16_t*>(b));
    const float d = __half2float(__ushort_as_half(d_raw));
    const std::uint16_t pos = std::is_same_v<T, __half> ? d_raw : Raw16(FromFloat<T>(d));
    const std::uint16_t neg = static_cast<std::uint16_t>(pos ^ 0x8000U);
    const std::uint16_t zero = Raw16(FromFloat<T>(0.0f * d));
    const std::uint16_t two = Raw16(FromFloat<T>(2.0f * d));
    const std::uint32_t codes =
        __ldg(reinterpret_cast<const std::uint16_t*>(b + 2U + ((g & 15U) * 2U)));
    union {
      std::uint16_t h[8];
      uint4 q;
    } packed;
#pragma unroll
    for (std::uint32_t j = 0; j < 8U; ++j) {
      const std::uint32_t c = (codes >> (2U * j)) & 3U;
      packed.h[j] = (c == 0U) ? neg : ((c == 1U) ? zero : ((c == 2U) ? pos : two));
    }
    out[(static_cast<std::uint64_t>(r) * groups) + g] = packed.q;
  }
}

constexpr DecoderKernels MakeQ1Kernels() {
  DecoderKernels k = KernelsOf<Q1_0Blocks>();
  k.by_template[static_cast<int>(Template::kVector)] = &LaunchQ1_0Vector;
  k.by_template[static_cast<int>(Template::kVectorGlu)] = &LaunchQ1_0VectorGlu;
  k.by_template[static_cast<int>(Template::kVectorQ8)] = &LaunchQ1_0VectorQ8;
  k.by_template[static_cast<int>(Template::kVectorGluQ8)] = &LaunchQ1_0VectorGluQ8;
  k.by_template[static_cast<int>(Template::kPreparedQ8Product)] = &LaunchQ1_0PreparedVectorQ8;
  return k;
}

constexpr DecoderKernels MakePq2Kernels() {
  DecoderKernels k = KernelsOf<Pq2_0Blocks>();
  k.by_template[static_cast<int>(Template::kVector)] = &LaunchPq2_0Vector;
  k.by_template[static_cast<int>(Template::kVectorGlu)] = &LaunchPq2_0VectorGlu;
  k.by_template[static_cast<int>(Template::kVectorQ8)] = &LaunchPq2_0VectorQ8;
  k.by_template[static_cast<int>(Template::kVectorGluQ8)] = &LaunchPq2_0VectorGluQ8;
  k.by_template[static_cast<int>(Template::kPreparedQ8Product)] = &LaunchPq2_0PreparedVectorQ8;
  return k;
}

constexpr DecoderKernels kQ1 = MakeQ1Kernels();
constexpr DecoderKernels kIq1 = KernelsOf<Iq1MBlocks>();
constexpr DecoderKernels kTq1 = KernelsOf<Tq1_0Blocks>();
constexpr DecoderKernels kTq2 = KernelsOf<Tq2_0Blocks>();
constexpr DecoderKernels kPq2 = MakePq2Kernels();

}  // namespace

Status LaunchQ1_0QuantizeQ8(const float* x, std::uint32_t rows, std::uint64_t x_stride,
                            std::uint32_t k, void* out, Stream stream) {
  Args a{};
  a.x = x;
  a.rows = rows;
  a.x_stride = x_stride;
  a.w.k = k;
  a.prepared = out;
  return LaunchQuantizeQ8_1<true>(a, ViewsOfQ8Scratch(a), static_cast<cudaStream_t>(stream));
}

Status LaunchPq2_0QuantizeQ8(const float* x, std::uint32_t rows, std::uint64_t x_stride,
                             std::uint32_t k, void* out, Stream stream) {
  Args a{};
  a.x = x;
  a.rows = rows;
  a.x_stride = x_stride;
  a.w.k = k;
  a.prepared = out;
  return LaunchQuantizeQ8_1<false>(a, ViewsOfQ8Scratch(a), static_cast<cudaStream_t>(stream));
}

Status LaunchDequantRowsIq1(const DequantRowsArgs& a, Stream stream) {
  if (a.rows == 0 || a.w.k == 0) return {};
  const std::uint64_t total = static_cast<std::uint64_t>(a.rows) * (a.w.k / 8U);
  const auto blocks = static_cast<unsigned>(std::min<std::uint64_t>((total + 255U) / 256U, 65535U));
  auto* s = static_cast<cudaStream_t>(stream);
  if (a.decoder == DecoderId::kQ1_0Blocks) {
    if (a.f16)
      DequantRowsQ1_0Kernel<__half><<<blocks, 256, 0, s>>>(a);
    else
      DequantRowsQ1_0Kernel<__nv_bfloat16><<<blocks, 256, 0, s>>>(a);
  } else if (a.decoder == DecoderId::kPq2_0Blocks) {
    if (a.f16)
      DequantRowsPq2_0Kernel<__half><<<blocks, 256, 0, s>>>(a);
    else
      DequantRowsPq2_0Kernel<__nv_bfloat16><<<blocks, 256, 0, s>>>(a);
  } else {
    return std::unexpected("dequant rows: unsupported iq1 decoder");
  }
  return Launched("llmp.decode.dequant_rows");
}

const DecoderKernels* Iq1Kernels(DecoderId id) {
  if (id == DecoderId::kQ1_0Blocks) return &kQ1;
  if (id == DecoderId::kIq1MBlocks) return &kIq1;
  if (id == DecoderId::kTq1_0Blocks) return &kTq1;
  if (id == DecoderId::kTq2_0Blocks) return &kTq2;
  if (id == DecoderId::kPq2_0Blocks) return &kPq2;
  return nullptr;
}

}  // namespace llmp::kernels::decode
