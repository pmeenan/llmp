// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// NVFP4 products over integer activations (nvfp4_w4a8.h, XM8c).
//
// Quantization: a thread a 16-value block of an input row (its four float4s),
// writing the block's 16 int8 values (one uint4) and its F32 scale, and a
// factor a row applied to the row's sums at the end (kInt8: 1/2, undoing
// the weight codes' 2 · value; kFp4: the row scale / 4, nvfp4_w4a8_fp4.h).
//
// Products: a warp takes four output rows and walks K in columns of 64 values
// (four blocks: a scale atom's column), lane l columns l, l + 32, .... For a
// column it loads each output row's 32 code bytes (two uint4) and its four
// UE4M3 scales (scale atoms: one uint4 holds the four rows' sixteen when the
// rows are 32 apart, r, r + 32, r + 64, r + 96 of one atom; split: a word a
// row), expands each code to 2 · value as int8 (__byte_perm over an eight-
// entry table and its negation), then for each input row loads its 64 int8
// values and four scales once for the four output rows: per block
// isum = four __dp4a, acc += (float)isum · (w_scale · x_scale) on the fast
// FMA path when scales are in safe normal range, and a warp-wide FP64
// fallback otherwise (carrying xs and xf separately and reducing across warp
// lanes in double) so neither subnormal activation scales nor extreme-value
// cross-lane cancellation flush to zero or overflow prematurely. A warp sum
// and the row factor times the weight's tensor scale (one F32 product, as
// the declared GEMM's alpha) finish each output.
// The column order, the block order and the dp4a order are fixed, so each
// row's sums are the same bits at any row count.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <format>
#include <string>

#include "kernels/decode/decoders.cuh"
#include "kernels/decode/nvfp4_w4a8.h"
#include "kernels/decode/nvfp4_w4a8_fp4.h"
#include "kernels/decode/templates.cuh"
#include "kernels/device/cuda_smem_cache.cuh"

namespace llmp::kernels::decode {
namespace {

constexpr int kWarps = 8;
constexpr int kOuts = 4;                        // output rows a warp
constexpr std::uint32_t kColumn = 64;           // K values a lane step: four blocks
constexpr std::uint32_t kMaxCols = 8;           // input rows a launch (16: two launches)
constexpr std::uint32_t kMaxQuantChunks = 16U;  // up to 16 * 256 * 16 = 65536 K per pass
constexpr std::uint64_t kAlign = 256;

constexpr std::uint64_t Align(std::uint64_t v) { return (v + kAlign - 1U) / kAlign * kAlign; }

struct Scratch {
  std::int8_t* xq;
  float* xs;
  float* xf;
  uint4* row_unsafe;
};

static_assert(sizeof(uint4) == kMaxQuantChunks && (kMaxVectorRows * sizeof(float)) <= kAlign &&
              (kMaxVectorRows * sizeof(uint4)) <= kAlign);

Scratch ScratchOf(void* base, std::uint64_t k, std::uint64_t rows) {
  auto* b = static_cast<std::uint8_t*>(base);
  const std::uint64_t q = Align(rows * k);
  const std::uint64_t s = Align(rows * (k / kNvfp4Block) * 4U);
  const std::uint64_t f = Align(rows * 4U);
  return {.xq = reinterpret_cast<std::int8_t*>(b),
          .xs = reinterpret_cast<float*>(b + q),
          .xf = reinterpret_cast<float*>(b + q + s),
          .row_unsafe = reinterpret_cast<uint4*>(b + q + s + f)};
}

constexpr int kF32ExpBias = 127;
constexpr std::uint32_t kW4A8SafeXsMinExp = static_cast<std::uint32_t>(kF32ExpBias) - 60U;  // 2^-60
constexpr std::uint32_t kW4A8SafeXsMaxExp =
    static_cast<std::uint32_t>(kF32ExpBias) + 35U;  // < 2^36
constexpr std::uint32_t kW4A8SafeXsExpSpan = kW4A8SafeXsMaxExp - kW4A8SafeXsMinExp;
constexpr std::uint32_t kW4A8SafeFactorExpMargin = 26U;  // [2^-26, 2^27)

__device__ __forceinline__ bool W4A8IsUnsafeXs(float v) {
  const std::uint32_t ax = __float_as_uint(v) & 0x7FFFFFFFU;
  const std::uint32_t e = ax >> 23U;
  // Safe iff exact 0.0f (ax == 0) or biased exponent in [67, 162] <=> |v| in
  // [2^-60, 2^36). Combined with safe xf/ts in [2^-26, 2^27), UE4M3 block
  // scales in [2^-9, 448], and |sum| <= 24384 (< 2^15), Ue4m3 * xs stays in
  // {0} U [2^-69, 2^45), every inner-loop term stays in {0} U [2^-69, 2^60),
  // and the epilogue product with xf * ts stays strictly normal and finite in
  // [2^-121, 2^127) up to K = 131072 with zero overflow, underflow, or 0*Inf.
  return (ax != 0U) & ((e - kW4A8SafeXsMinExp) > kW4A8SafeXsExpSpan);
}

__device__ __forceinline__ bool W4A8IsSafeFactor(float v) {
  const std::uint32_t ax = __float_as_uint(v) & 0x7FFFFFFFU;
  if (ax == 0U) return true;
  const std::uint32_t e = ax >> 23U;
  // Exact 0.0f or biased exponent in [101, 153] <=> |v| in [2^-26, 2^27).
  return (e - (static_cast<std::uint32_t>(kF32ExpBias) - kW4A8SafeFactorExpMargin)) <=
         (2U * kW4A8SafeFactorExpMargin);
}

// ---- Quantization --------------------------------------------------------

__global__ void QuantizeInt8(const float* x, std::uint64_t x_stride, std::uint32_t k,
                             std::uint32_t rows, Scratch s) {
  DecodePdlSync();
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t bx = blockIdx.x;
  const std::uint32_t blocks = k / kNvfp4Block;
  if (t >= rows) {
    DecodePdlLc();
    return;
  }
  bool local_unsafe = false;
  const std::uint32_t stride = gridDim.x * blockDim.x;
  for (std::uint32_t b = (bx * blockDim.x) + threadIdx.x; b < blocks; b += stride) {
    const float* row = x + (static_cast<std::uint64_t>(t) * x_stride) + (b * kNvfp4Block);
    float v[16];
#pragma unroll
    for (int i = 0; i < 16; i += 4) {
      const float4 f = *reinterpret_cast<const float4*>(row + i);
      v[i] = f.x;
      v[i + 1] = f.y;
      v[i + 2] = f.z;
      v[i + 3] = f.w;
    }
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
    const float d = amax / 127.0f;
    local_unsafe |= W4A8IsUnsafeXs(d);
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    std::uint32_t w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      std::uint32_t word = 0;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int q = max(-127, min(127, __float2int_rn(v[(4 * j) + i] * inv)));
        word |= (static_cast<std::uint32_t>(q) & 0xFFU) << (8 * i);
      }
      w[j] = word;
    }
    *reinterpret_cast<uint4*>(s.xq + (static_cast<std::uint64_t>(t) * k) + (b * kNvfp4Block)) =
        make_uint4(w[0], w[1], w[2], w[3]);
    s.xs[(static_cast<std::uint64_t>(t) * blocks) + b] = d;
  }
  const int any_unsafe = __syncthreads_or(local_unsafe ? 1 : 0);
  if (threadIdx.x == 0) {
    if (gridDim.x == 1U) {
      s.row_unsafe[t] = make_uint4(any_unsafe ? 1U : 0U, 0U, 0U, 0U);
      s.xf[t] = 0.5f;  // the weight's integers are 2 · value
    } else {
      auto* chunk_unsafe = reinterpret_cast<std::uint8_t*>(s.row_unsafe);
      chunk_unsafe[(t * kMaxQuantChunks) + bx] = any_unsafe ? std::uint8_t{1} : std::uint8_t{0};
      if (bx == 0) {
        s.xf[t] = 0.5f;  // the weight's integers are 2 · value
      }
    }
  } else if (bx == 0U && gridDim.x > 1U && threadIdx.x >= gridDim.x &&
             threadIdx.x < kMaxQuantChunks) {
    auto* chunk_unsafe = reinterpret_cast<std::uint8_t*>(s.row_unsafe);
    chunk_unsafe[(t * kMaxQuantChunks) + threadIdx.x] = 0U;
  }
  if (bx == 0 && t == 0 && threadIdx.x >= rows && threadIdx.x < kMaxVectorRows) {
    s.row_unsafe[threadIdx.x] = make_uint4(0U, 0U, 0U, 0U);
  }
  DecodePdlLc();
}

// ---- Products ------------------------------------------------------------

// Four E2M1 codes (the low 16 bits of q, code i in nibble i) as four int8
// lanes of 2 · value, code i in byte i: magnitudes {0, 1, 2, 3, 4, 6, 8, 12}
// and their negations by table, the sign bit choosing between them.
__device__ __forceinline__ int Fp4x4(std::uint32_t q) {
  const std::uint32_t idx = q & 0x7777U;
  const std::uint32_t pos = __byte_perm(0x03020100U, 0x0C080604U, idx);
  const std::uint32_t neg = __byte_perm(0xFDFEFF00U, 0xF4F8FAFCU, idx);
  return static_cast<int>(__byte_perm(pos, neg, 0x3210U | ((q & 0x8888U) >> 1U)));
}

struct KernelArgs {
  Operand w;
  Operand w2;  // a GLU's up
  std::uint32_t first = 0, first2 = 0, outputs = 0, rows = 0;
  const std::int8_t* xq = nullptr;
  const float* xs = nullptr;
  const float* xf = nullptr;
  const uint4* row_unsafe = nullptr;
  float* y = nullptr;
  std::uint64_t y_stride = 0;
  const float* c = nullptr;
  std::uint64_t c_stride = 0;
  bool relu2 = false;
  std::uint8_t glu = 0;
  float limit = 0.0f;
};

// Output rows of warp `warp` of block `block`: atoms take rows r + 32 · o of
// one 128-row atom (r < 32: blocks 4 an atom, warps 8 a block), split takes
// four adjacent rows.
template <bool Atoms>
__device__ __forceinline__ std::uint32_t OutputOf(std::uint32_t block, std::uint32_t warp, int o) {
  if constexpr (Atoms) {
    return ((block / 4U) * kAtomRows) + ((block % 4U) * kWarps) + warp +
           (32U * static_cast<std::uint32_t>(o));
  } else {
    return (((block * kWarps) + warp) * kOuts) + static_cast<std::uint32_t>(o);
  }
}

__device__ __forceinline__ double WarpSumF64(double v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFU, v, offset);
  }
  return v;
}

template <bool Atoms>
__device__ __forceinline__ void Pointers(const Operand& p, std::uint32_t first,
                                         const std::uint32_t n[kOuts],
                                         const std::uint8_t* code[kOuts],
                                         const std::uint8_t* scale[kOuts]) {
#pragma unroll
  for (int o = 0; o < kOuts; ++o) {
    const std::uint64_t row = first + n[o];
    code[o] = p.data + (row * p.row_bytes);
    if constexpr (Atoms) {
      // The atom column 0 line of row r (r % 128 < 32): rows r + 32 · o follow
      // in its words.
      scale[o] = p.scales + ((row / kAtomRows) * (p.k / (kNvfp4Block * kAtomBlocks)) * kAtomBytes) +
                 ((row % 32U) * 16U);
    } else {
      scale[o] = p.scales + (row * (p.k / kNvfp4Block));
    }
  }
}

template <bool Atoms, bool Staged>
__device__ __forceinline__ double W4A8WarpDotF64Impl(
    const std::uint8_t* data, const std::uint8_t* scales, const float* tensor_scale,
    std::uint32_t rows_per_scale, std::uint64_t row_bytes, const uint4* staged_region,
    std::uint32_t k, std::uint64_t row, std::uint64_t row0, int o, bool cold,
    const std::int8_t* xq_row, const float* xs_row, double xf_d) {
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t columns = k / kColumn;
  const std::uint32_t k_blocks = k / kNvfp4Block;
  const float ts = (tensor_scale != nullptr)
                       ? tensor_scale[static_cast<std::uint32_t>(row) / rows_per_scale]
                       : 1.0f;
  const double xf_ts_d = xf_d * static_cast<double>(ts);
  double d_acc = 0.0;

  const std::uint8_t* const row_data = data + (row * row_bytes);
  const std::uint8_t* const sp_base =
      Atoms ? (scales + ((row0 / kAtomRows) * (k / (kNvfp4Block * kAtomBlocks)) * kAtomBytes) +
               ((row0 % 32U) * 16U))
            : (scales + (row * k_blocks));

#pragma unroll 1
  for (std::uint32_t c = lane; c < columns; c += 32U) {
    const auto* xr =
        reinterpret_cast<const uint4*>(xq_row + (static_cast<std::uint64_t>(c) * kColumn));
    const float4 xs = *reinterpret_cast<const float4*>(xs_row + (c * 4U));
    const auto* q =
        reinterpret_cast<const uint4*>(row_data + (static_cast<std::uint64_t>(c) * 32U));
    const uint4 r0 = cold ? LoadStream128(q) : __ldg(q);
    const uint4 r1 = cold ? LoadStream128(q + 1) : __ldg(q + 1);
    std::uint32_t sword = 0U;
    if constexpr (Atoms) {
      uint4 line;
      if constexpr (Staged) {
        line = staged_region[(c * kWarps) + warp];
      } else {
        const std::uint8_t* sp = sp_base + (static_cast<std::uint64_t>(c) * kAtomBytes);
        line = cold ? LoadStream128(sp) : __ldg(reinterpret_cast<const uint4*>(sp));
      }
      sword = (o == 0) ? line.x : ((o == 1) ? line.y : ((o == 2) ? line.z : line.w));
    } else {
      sword = __ldg(reinterpret_cast<const std::uint32_t*>(sp_base) + c);
    }
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const uint4 xv = xr[b];
      const std::uint32_t u0 = (b == 0) ? r0.x : ((b == 1) ? r0.z : ((b == 2) ? r1.x : r1.z));
      const std::uint32_t u1 = (b == 0) ? r0.y : ((b == 1) ? r0.w : ((b == 2) ? r1.y : r1.w));
      const float xs_b = (b == 0) ? xs.x : ((b == 1) ? xs.y : ((b == 2) ? xs.z : xs.w));
      int sum = __dp4a(Fp4x4(u0), static_cast<int>(xv.x), 0);
      sum = __dp4a(Fp4x4(u0 >> 16U), static_cast<int>(xv.y), sum);
      sum = __dp4a(Fp4x4(u1), static_cast<int>(xv.z), sum);
      sum = __dp4a(Fp4x4(u1 >> 16U), static_cast<int>(xv.w), sum);
      if (sum != 0) {
        const double sb_d = static_cast<double>(Ue4m3((sword >> (8 * b)) & 0xFFU));
        const double term =
            (static_cast<double>(sum) * static_cast<double>(xs_b)) * (sb_d * xf_ts_d);
        d_acc += term;
      }
    }
  }
  return WarpSumF64(d_acc);
}

// Warp-wide FP64 fallback for the subset of input rows in `row_mask` whose
// activation scale, row factor, or tensor scale leaves the safe FMA range.
// Invoked only at the cold tail of W4A8KernelBody with flat scalar/pointer
// arguments so inlining avoids ABI-call register spills on the hot path while
// keeping zero spills on all Cols=1,2,3,4,6,7,8 and reading staged SMEM scales
// when Staged is enabled.
template <bool Atoms, bool Staged>
__device__ __forceinline__ void W4A8WarpFallbackF64R1(
    const std::uint8_t* w_data, const std::uint8_t* w_scales, const float* w_ts,
    std::uint32_t w_rps, std::uint64_t w_row_bytes, std::uint32_t first, std::uint32_t k,
    std::uint32_t outputs, std::uint32_t rows, const std::int8_t* xq, const float* xs,
    const float* xf, float* y, std::uint64_t y_stride, const float* c, std::uint64_t c_stride,
    bool relu2, const uint4* staged_base, std::uint32_t row_mask) {
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t k_blocks = k / kNvfp4Block;
  const bool cold = (static_cast<std::uint64_t>(outputs) * w_row_bytes) > kColdWeightBytes;
  const std::uint32_t v0 = OutputOf<Atoms>(blockIdx.x, warp, 0);
  const std::uint32_t n0 = min(v0, outputs - 1U);

#pragma unroll 1
  for (std::uint32_t t = 0; t < rows; ++t) {
    if ((row_mask & (1U << t)) == 0U) continue;
    const double xf_d = static_cast<double>(xf[t]);
    const std::int8_t* xq_row = xq + (static_cast<std::uint64_t>(t) * k);
    const float* xs_row = xs + (static_cast<std::uint64_t>(t) * k_blocks);
#pragma unroll 1
    for (int o = 0; o < kOuts; ++o) {
      const std::uint32_t v = OutputOf<Atoms>(blockIdx.x, warp, o);
      const bool live_o = v < outputs;
      const std::uint32_t n_o = min(v, outputs - 1U);
      float out = static_cast<float>(W4A8WarpDotF64Impl<Atoms, Staged>(
          w_data, w_scales, w_ts, w_rps, w_row_bytes, staged_base, k,
          static_cast<std::uint64_t>(first) + n_o, static_cast<std::uint64_t>(first) + n0, o, cold,
          xq_row, xs_row, xf_d));
      if (lane == 0 && live_o) {
        if (c != nullptr) {
          out = __fadd_rn(out, c[(static_cast<std::uint64_t>(t) * c_stride) + n_o]);
        }
        if (relu2) {
          out = out > 0.0f ? __fmul_rn(out, out) : 0.0f;
        }
        y[(static_cast<std::uint64_t>(t) * y_stride) + n_o] = out;
      }
    }
  }
}

template <bool Atoms, bool Staged>
__device__ __forceinline__ void W4A8WarpFallbackF64R2(
    const std::uint8_t* w0_data, const std::uint8_t* w0_scales, const float* w0_ts,
    std::uint32_t w0_rps, std::uint64_t w0_row_bytes, std::uint32_t first0,
    const std::uint8_t* w1_data, const std::uint8_t* w1_scales, const float* w1_ts,
    std::uint32_t w1_rps, std::uint64_t w1_row_bytes, std::uint32_t first1, std::uint32_t k,
    std::uint32_t outputs, std::uint32_t rows, const std::int8_t* xq, const float* xs,
    const float* xf, float* y, std::uint64_t y_stride, std::uint8_t glu, float limit,
    const uint4* staged_base, std::uint32_t row_mask) {
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t columns = k / kColumn;
  const std::uint32_t k_blocks = k / kNvfp4Block;
  const bool cold = (static_cast<std::uint64_t>(outputs) * w0_row_bytes) > kColdWeightBytes;
  const std::uint32_t lines_per_region = columns * kWarps;
  const uint4* staged1 = Staged ? (staged_base + lines_per_region) : nullptr;
  const std::uint32_t v0 = OutputOf<Atoms>(blockIdx.x, warp, 0);
  const std::uint32_t n0 = min(v0, outputs - 1U);

#pragma unroll 1
  for (std::uint32_t t = 0; t < rows; ++t) {
    if ((row_mask & (1U << t)) == 0U) continue;
    const double xf_d = static_cast<double>(xf[t]);
    const std::int8_t* xq_row = xq + (static_cast<std::uint64_t>(t) * k);
    const float* xs_row = xs + (static_cast<std::uint64_t>(t) * k_blocks);
#pragma unroll 1
    for (int o = 0; o < kOuts; ++o) {
      const std::uint32_t v = OutputOf<Atoms>(blockIdx.x, warp, o);
      const bool live_o = v < outputs;
      const std::uint32_t n_o = min(v, outputs - 1U);
      const float g = static_cast<float>(W4A8WarpDotF64Impl<Atoms, Staged>(
          w0_data, w0_scales, w0_ts, w0_rps, w0_row_bytes, staged_base, k,
          static_cast<std::uint64_t>(first0) + n_o, static_cast<std::uint64_t>(first0) + n0, o,
          cold, xq_row, xs_row, xf_d));
      const float u = static_cast<float>(W4A8WarpDotF64Impl<Atoms, Staged>(
          w1_data, w1_scales, w1_ts, w1_rps, w1_row_bytes, staged1, k,
          static_cast<std::uint64_t>(first1) + n_o, static_cast<std::uint64_t>(first1) + n0, o,
          cold, xq_row, xs_row, xf_d));
      const float out = Glu(glu, g, u, limit);
      if (lane == 0 && live_o) {
        y[(static_cast<std::uint64_t>(t) * y_stride) + n_o] = out;
      }
    }
  }
}

// One region's (weight's) column c sums over the input rows into acc.
template <int Cols, bool Atoms, int Regions, bool Staged>
__device__ __forceinline__ void Column(const Operand& p, const std::uint8_t* const code[kOuts],
                                       const std::uint8_t* const scale[kOuts], const uint4* staged,
                                       std::uint32_t c, bool cold, std::uint32_t last_o,
                                       const KernelArgs& a, float acc[kOuts][Cols]) {
  (void)p;
  (void)last_o;
  const std::uint32_t k = a.w.k;
  const std::uint32_t k_blocks = k / kNvfp4Block;
  if constexpr (Cols <= 2) {
    // Load the 1-2 input rows once, then stream each output row's codes/scales
    // through 16 int registers instead of 64 (eliminates register spills on
    // Cols=2 Staged while keeping the exact same dp4a/fmaf order per (o, t)).
    uint4 xv[Cols][4];
    float sx[Cols][4];
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      const auto* xr = reinterpret_cast<const uint4*>(a.xq + (static_cast<std::uint64_t>(t) * k) +
                                                      (static_cast<std::uint64_t>(c) * kColumn));
#pragma unroll
      for (int i = 0; i < 4; ++i) xv[t][i] = xr[i];
      const float4 xs = *reinterpret_cast<const float4*>(
          a.xs + (static_cast<std::uint64_t>(t) * k_blocks) + (c * 4U));
      sx[t][0] = xs.x;
      sx[t][1] = xs.y;
      sx[t][2] = xs.z;
      sx[t][3] = xs.w;
    }
    std::uint32_t atom_words[4] = {};
    if constexpr (Atoms) {
      uint4 line;
      if constexpr (Staged) {
        line = staged[(c * kWarps) + (threadIdx.x >> 5U)];
      } else {
        const auto* sp = scale[0] + (static_cast<std::uint64_t>(c) * kAtomBytes);
        line = cold ? LoadStream128(sp) : __ldg(reinterpret_cast<const uint4*>(sp));
      }
      atom_words[0] = line.x;
      atom_words[1] = line.y;
      atom_words[2] = line.z;
      atom_words[3] = line.w;
    }
#pragma unroll
    for (int o = 0; o < kOuts; ++o) {
      const auto* q =
          reinterpret_cast<const uint4*>(code[o] + (static_cast<std::uint64_t>(c) * 32U));
      const uint4 r0 = cold ? LoadStream128(q) : __ldg(q);
      const uint4 r1 = cold ? LoadStream128(q + 1) : __ldg(q + 1);
      const std::uint32_t sword =
          Atoms ? atom_words[o] : __ldg(reinterpret_cast<const std::uint32_t*>(scale[o]) + c);
      float sw[4];
#pragma unroll
      for (int b = 0; b < 4; ++b) sw[b] = Ue4m3((sword >> (8 * b)) & 0xFFU);
      const std::uint32_t words[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
      int w[16];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        w[2 * i] = Fp4x4(words[i]);
        w[(2 * i) + 1] = Fp4x4(words[i] >> 16U);
      }
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          int sum = __dp4a(w[4 * b], static_cast<int>(xv[t][b].x), 0);
          sum = __dp4a(w[(4 * b) + 1], static_cast<int>(xv[t][b].y), sum);
          sum = __dp4a(w[(4 * b) + 2], static_cast<int>(xv[t][b].z), sum);
          sum = __dp4a(w[(4 * b) + 3], static_cast<int>(xv[t][b].w), sum);
          acc[o][t] = fmaf(static_cast<float>(sum), sw[b] * sx[t][b], acc[o][t]);
        }
      }
    }
  } else {
    // Stream each output row's codes/scales through 16 int registers instead of
    // 64 so Cols=4 stays <= 128 registers (2 blocks/SM) with STACK:0 while
    // keeping the exact same dp4a/fmaf order per (o, t). For Cols=3 (exact M=3),
    // dropping the per-row guard lets nvcc hoist the 3 rows' activations out of
    // the output loop with 0 spills. Quantized activations are small and L1-hot
    // across the four output rows.
    std::uint32_t swords[4] = {};
    if constexpr (Atoms) {
      // Byte 4 · o + b of the 16 at the warp's row slot: row r + 32 · o, block b.
      uint4 line;
      if constexpr (Staged) {
        line = staged[(c * kWarps) + (threadIdx.x >> 5U)];
      } else {
        const auto* sp = scale[0] + (static_cast<std::uint64_t>(c) * kAtomBytes);
        line = cold ? LoadStream128(sp) : __ldg(reinterpret_cast<const uint4*>(sp));
      }
      swords[0] = line.x;
      swords[1] = line.y;
      swords[2] = line.z;
      swords[3] = line.w;
    } else if constexpr (Cols == 8 && !Atoms && Regions == 2) {
      // Pre-issue all 4 split scale loads from scale[0] to hide latency without
      // holding 8 scale pointers across the K-loop.
#pragma unroll
      for (int o = 0; o < kOuts; ++o) {
        const std::uint32_t off = min(static_cast<std::uint32_t>(o), last_o);
        const std::uint8_t* scale_o = scale[0] + (static_cast<std::uint64_t>(off) * k_blocks);
        swords[o] = __ldg(reinterpret_cast<const std::uint32_t*>(scale_o) + c);
      }
    } else if constexpr (!(Cols == 7 && !Atoms && Regions == 2)) {
      // Pre-issue all 4 split scale loads together to hide L2/DRAM latency.
#pragma unroll
      for (int o = 0; o < kOuts; ++o) {
        swords[o] = __ldg(reinterpret_cast<const std::uint32_t*>(scale[o]) + c);
      }
    }
#pragma unroll
    for (int o = 0; o < kOuts; ++o) {
      const std::uint8_t* code_o = code[o];
      std::uint32_t sword = swords[o];
      if constexpr (!Atoms && Cols >= 7 && Regions == 2) {
        // Derive adjacent split rows from code[0] so Cols=7,8 Regions=2 avoids
        // holding 16 pointer registers and fits in 128 regs (2 blocks/SM).
        const std::uint32_t off = min(static_cast<std::uint32_t>(o), last_o);
        code_o = code[0] + (static_cast<std::uint64_t>(off) * (k >> 1U));
        if constexpr (Cols == 7) {
          const std::uint8_t* scale_o = scale[0] + (static_cast<std::uint64_t>(off) * k_blocks);
          sword = __ldg(reinterpret_cast<const std::uint32_t*>(scale_o) + c);
        }
      }
      const auto* q =
          reinterpret_cast<const uint4*>(code_o + (static_cast<std::uint64_t>(c) * 32U));
      const uint4 r0 = cold ? LoadStream128(q) : __ldg(q);
      const uint4 r1 = cold ? LoadStream128(q + 1) : __ldg(q + 1);
      float sw[4];
#pragma unroll
      for (int b = 0; b < 4; ++b) sw[b] = Ue4m3((sword >> (8 * b)) & 0xFFU);
      const std::uint32_t words[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
      int w[16];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        w[2 * i] = Fp4x4(words[i]);
        w[(2 * i) + 1] = Fp4x4(words[i] >> 16U);
      }
      // For Cols=3 (exact M=3) and Cols>=6 Regions=1 (t < 5 always live),
      // dropping the per-row guard lets nvcc hoist 5 live rows' activations out
      // of the output loop with 0 spills. Cols=4 keeps its guard so
      // W4A8KernelDense stays <= 80 registers (3 blocks/SM) with 0 spills, and
      // Cols>=6 Regions=2 keeps its guard to avoid spilling 56-64 accumulators.
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (Cols <= 3 || (Cols >= 6 && Regions == 1 && t < 5) ||
            static_cast<std::uint32_t>(t) < a.rows) {
          // Coherent loads (no __ldg) so PDL never hoists producer-written
          // quantized activations ahead of DecodePdlSync() (RE-069).
          const auto* xr =
              reinterpret_cast<const uint4*>(a.xq + (static_cast<std::uint64_t>(t) * k) +
                                             (static_cast<std::uint64_t>(c) * kColumn));
          uint4 xv[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) xv[i] = xr[i];
          const float4 xs = *reinterpret_cast<const float4*>(
              a.xs + (static_cast<std::uint64_t>(t) * k_blocks) + (c * 4U));
          const float sxs[4] = {xs.x, xs.y, xs.z, xs.w};
#pragma unroll
          for (int b = 0; b < 4; ++b) {
            int sum = __dp4a(w[4 * b], static_cast<int>(xv[b].x), 0);
            sum = __dp4a(w[(4 * b) + 1], static_cast<int>(xv[b].y), sum);
            sum = __dp4a(w[(4 * b) + 2], static_cast<int>(xv[b].z), sum);
            sum = __dp4a(w[(4 * b) + 3], static_cast<int>(xv[b].w), sum);
            acc[o][t] = fmaf(static_cast<float>(sum), sw[b] * sxs[b], acc[o][t]);
          }
        }
      }
    }
  }
}

// Staged (atoms only): the block's scale lines (its 8 rows' 16 bytes of
// every atom column, a 128-byte line an atom, Regions of them) are first
// copied to shared memory, coalesced, as F7f's staged atoms read them
// (cold scales are read in whole lines).
template <int Cols, bool Atoms, int Regions, bool Staged>
__device__ __forceinline__ void W4A8KernelBody(const KernelArgs& a) {
  static_assert(Atoms || !Staged);
  DecodePdlSync();
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint8_t* code[Regions][kOuts];
  const std::uint8_t* scale[Regions][kOuts];
  bool ts_safe = true;
  std::uint32_t n[kOuts];
  {
#pragma unroll
    for (int o = 0; o < kOuts; ++o) {
      const std::uint32_t v = OutputOf<Atoms>(blockIdx.x, warp, o);
      if (o == 0 && !Staged && v >= a.outputs) {
        DecodePdlLc();
        return;  // staged: whole atoms, every warp live
      }
      n[o] = min(v, a.outputs - 1U);
    }
    if (a.w.tensor_scale != nullptr) {
      if (a.w.rows_per_scale >= a.first + a.outputs) {
        ts_safe = W4A8IsSafeFactor(__ldg(a.w.tensor_scale));
      } else {
#pragma unroll
        for (int o = 0; o < kOuts; ++o) {
          if (!W4A8IsSafeFactor(RowScale(a.w, a.first + n[o]))) ts_safe = false;
        }
      }
    }
    if constexpr (Regions == 2) {
      if (a.w2.tensor_scale != nullptr) {
        if (a.w2.rows_per_scale >= a.first2 + a.outputs) {
          if (!W4A8IsSafeFactor(__ldg(a.w2.tensor_scale))) ts_safe = false;
        } else {
#pragma unroll
          for (int o = 0; o < kOuts; ++o) {
            if (!W4A8IsSafeFactor(RowScale(a.w2, a.first2 + n[o]))) ts_safe = false;
          }
        }
      }
    }
  }
  const bool cold = (static_cast<std::uint64_t>(a.outputs) * a.w.row_bytes) > kColdWeightBytes;
  const std::uint32_t columns = a.w.k / kColumn;
  const std::uint32_t all_rows_mask = (Cols == 1) ? 1U : ((1U << a.rows) - 1U);
  // Coherent 128-bit load(s) (no __ldg) so PDL never hoists producer-written
  // row_unsafe ahead of DecodePdlSync() (RE-069). Each row owns one uint4
  // (16 bytes: up to 16 quantization chunks for kInt8, or {0/1, 0, 0, 0} for
  // kFp4) and LaunchAll advances row_unsafe by t0 alongside xf.
  std::uint32_t act_unsafe = 0U;
  if constexpr (Cols == 1) {
    const uint4 u = a.row_unsafe[0];
    act_unsafe = ((u.x | u.y | u.z | u.w) != 0U) ? 1U : 0U;
  } else {
#pragma unroll 1
    for (int t = 0; t < Cols; ++t) {
      const uint4 u = a.row_unsafe[t];
      if ((u.x | u.y | u.z | u.w) != 0U) act_unsafe |= (1U << t);
    }
  }
  const std::uint32_t warp_unsafe_mask =
      (Cols == 7 && !Atoms && Regions == 2)
          ? __shfl_sync(0xFFFFFFFFU, ts_safe ? (act_unsafe & all_rows_mask) : all_rows_mask, 0)
          : (ts_safe ? (act_unsafe & all_rows_mask) : all_rows_mask);
  const bool all_unsafe = (warp_unsafe_mask == all_rows_mask);
  Pointers<Atoms>(a.w, a.first, n, code[0], scale[0]);
  if constexpr (Regions == 2) Pointers<Atoms>(a.w2, a.first2, n, code[1], scale[1]);
  const uint4* staged[Regions] = {};
  if constexpr (Staged) {
    extern __shared__ uint4 lines[];
    const std::uint32_t lines_per_region = columns * kWarps;
    // Warp 0's slot-0 pointer is the block's first line (rows rr0 + 32 · j).
    // Always stage scale lines into SMEM so both the FP32 loop and the FP64
    // fallback read coalesced SMEM scales instead of strided global loads.
#pragma unroll
    for (int r = 0; r < Regions; ++r) {
      const Operand& p = r == 0 ? a.w : a.w2;
      const std::uint64_t row0 = (r == 0 ? a.first : a.first2) + OutputOf<true>(blockIdx.x, 0, 0);
      const std::uint8_t* base =
          p.scales + ((row0 / kAtomRows) * (p.k / (kNvfp4Block * kAtomBlocks)) * kAtomBytes) +
          ((row0 % 32U) * 16U);
      uint4* to = lines + (r * lines_per_region);
      for (std::uint32_t i = threadIdx.x; i < lines_per_region; i += blockDim.x) {
        const auto* ptr =
            base + (static_cast<std::uint64_t>(i / kWarps) * kAtomBytes) + ((i % kWarps) * 16U);
        to[i] = cold ? LoadStream128(ptr) : __ldg(reinterpret_cast<const uint4*>(ptr));
      }
      staged[r] = to;
    }
    __syncthreads();
  }
  float acc[Regions][kOuts][Cols];
#pragma unroll
  for (int r = 0; r < Regions; ++r)
#pragma unroll
    for (int o = 0; o < kOuts; ++o)
#pragma unroll
      for (int t = 0; t < Cols; ++t) acc[r][o][t] = 0.0f;
  const std::uint32_t last_o = (!Atoms && Cols >= 7 && Regions == 2)
                                   ? min(static_cast<std::uint32_t>(kOuts - 1),
                                         a.outputs - 1U - OutputOf<false>(blockIdx.x, warp, 0))
                                   : 0U;
  // When all_unsafe, start c at columns so the FP32 K-loop executes 0
  // iterations without wrapping the loop/WarpSum epilogue in a branch.
  for (std::uint32_t c = all_unsafe ? columns : lane; c < columns; c += 32U) {
    Column<Cols, Atoms, Regions, Staged>(a.w, code[0], scale[0], staged[0], c, cold, last_o, a,
                                         acc[0]);
    if constexpr (Regions == 2) {
      Column<Cols, Atoms, Regions, Staged>(a.w2, code[1], scale[1], staged[Regions - 1], c, cold,
                                           last_o, a, acc[1]);
    }
  }
  if (__builtin_expect(warp_unsafe_mask == 0U, 1)) {
    DecodePdlLc();
  }
  // Reduce across warp lanes first (no a.c / relu2 / mask branches) so nvcc
  // never duplicates the WarpSum epilogue; keeps total kernel code well under
  // the 64 KB L1I$ cliff on Blackwell.
#pragma unroll
  for (int t = 0; t < Cols; ++t) {
    if (Cols <= 3 || Cols >= 7 || static_cast<std::uint32_t>(t) < a.rows) {
#pragma unroll
      for (int r = 0; r < Regions; ++r) {
#pragma unroll
        for (int o = 0; o < kOuts; ++o) {
          acc[r][o][t] = WarpSum(acc[r][o][t]);
        }
      }
    }
  }
  if (lane == 0) {
    std::uint32_t n_ep[kOuts];
    bool live_ep[kOuts];
    float ts[Regions][kOuts];
#pragma unroll
    for (int o = 0; o < kOuts; ++o) {
      const std::uint32_t v = OutputOf<Atoms>(blockIdx.x, warp, o);
      live_ep[o] = v < a.outputs;
      n_ep[o] = min(v, a.outputs - 1U);
      ts[0][o] = RowScale(a.w, a.first + n_ep[o]);
      if constexpr (Regions == 2) ts[1][o] = RowScale(a.w2, a.first2 + n_ep[o]);
    }
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if ((Cols <= 3 || Cols >= 7 || static_cast<std::uint32_t>(t) < a.rows) &&
          (warp_unsafe_mask & (1U << t)) == 0U) {
        const float f = a.xf[t];
#pragma unroll
        for (int o = 0; o < kOuts; ++o) {
          if (live_ep[o]) {
            const float g = __fmul_rn(acc[0][o][t], (f * ts[0][o]));
            float out = g;
            if constexpr (Regions == 2) {
              const float u = acc[1][o][t] * (f * ts[1][o]);
              out = Glu(a.glu, g, u, a.limit);
            } else {
              if (a.c != nullptr) {
                out = __fadd_rn(out, a.c[(static_cast<std::uint64_t>(t) * a.c_stride) + n_ep[o]]);
              }
              const float r = out > 0.0f ? __fmul_rn(out, out) : 0.0f;
              out = a.relu2 ? r : out;
            }
            a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n_ep[o]] = out;
          }
        }
      }
    }
  }
  if (__builtin_expect(warp_unsafe_mask == 0U, 1)) {
    return;
  }
  if constexpr (Regions == 1) {
    W4A8WarpFallbackF64R1<Atoms, Staged>(a.w.data, a.w.scales, a.w.tensor_scale, a.w.rows_per_scale,
                                         a.w.row_bytes, a.first, a.w.k, a.outputs, a.rows, a.xq,
                                         a.xs, a.xf, a.y, a.y_stride, a.c, a.c_stride, a.relu2,
                                         staged[0], warp_unsafe_mask);
  } else {
    W4A8WarpFallbackF64R2<Atoms, Staged>(a.w.data, a.w.scales, a.w.tensor_scale, a.w.rows_per_scale,
                                         a.w.row_bytes, a.first, a.w2.data, a.w2.scales,
                                         a.w2.tensor_scale, a.w2.rows_per_scale, a.w2.row_bytes,
                                         a.first2, a.w.k, a.outputs, a.rows, a.xq, a.xs, a.xf, a.y,
                                         a.y_stride, a.glu, a.limit, staged[0], warp_unsafe_mask);
  }
  DecodePdlLc();
}

template <int Cols, bool Atoms, int Regions, bool Staged>
__global__ void __launch_bounds__(kWarps * 32) W4A8Kernel(const KernelArgs a) {
  W4A8KernelBody<Cols, Atoms, Regions, Staged>(a);
}

// Cols=4 Atoms Staged Regions=1 fits in 80 registers (3 blocks/SM on 64K-reg
// SMs) with 0 spills, matching origin/main's 3-block/SM occupancy instead of
// drifting to 124 registers (2 blocks/SM) from the cold FP64 tail.
template <int Cols, bool Atoms, int Regions, bool Staged>
__global__ void __launch_bounds__(kWarps * 32, 3) W4A8KernelDense(const KernelArgs a) {
  W4A8KernelBody<Cols, Atoms, Regions, Staged>(a);
}

// Cols=7,8 Split Regions=2 fits in 128 registers (2 blocks/SM) with 0 spills
// when split scale pointers are computed per output row inside Column.
template <int Cols, bool Atoms, int Regions, bool Staged>
__global__ void __launch_bounds__(kWarps * 32, 2) W4A8KernelOcc2(const KernelArgs a) {
  W4A8KernelBody<Cols, Atoms, Regions, Staged>(a);
}

// Cols=8 Atoms Unstaged Regions=2 holds 64 float accumulators plus two weight
// operands; minBlocks=1 avoids spilling to fit 2 blocks/SM.
template <int Cols, bool Atoms, int Regions, bool Staged>
__global__ void __launch_bounds__(kWarps * 32, 1) W4A8KernelWide(const KernelArgs a) {
  W4A8KernelBody<Cols, Atoms, Regions, Staged>(a);
}

// The shared bytes a staged block takes: Regions · K / 64 lines of 16 bytes
// a warp.
constexpr std::uint64_t StagedBytes(std::uint64_t k, int regions) {
  return static_cast<std::uint64_t>(regions) * (k / kColumn) * kWarps * 16U;
}
// The most a block may opt into (the device's per-block maximum).
std::uint64_t OptInBytes() {
  static const std::uint64_t bytes = [] {
    int device = 0, v = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess)
      return std::uint64_t{48U << 10U};
    return static_cast<std::uint64_t>(v);
  }();
  return bytes;
}

template <int Cols, bool Atoms, int Regions, bool Staged>
Status LaunchOne(const KernelArgs& a, cudaStream_t s) {
  const std::uint32_t per_block = kWarps * kOuts;
  const unsigned blocks = (a.outputs + per_block - 1U) / per_block;
  auto* const kernel = [&]() {
    if constexpr (Cols == 8 && Atoms && Regions == 2 && !Staged) {
      return &W4A8KernelWide<Cols, Atoms, Regions, Staged>;
    } else if constexpr (Cols >= 7 && !Atoms && Regions == 2) {
      return &W4A8KernelOcc2<Cols, Atoms, Regions, Staged>;
    } else if constexpr ((Cols == 4 && Atoms && Regions == 1 && Staged) ||
                         (Cols == 1 && Atoms && Regions == 1 && !Staged)) {
      return &W4A8KernelDense<Cols, Atoms, Regions, Staged>;
    } else {
      return &W4A8Kernel<Cols, Atoms, Regions, Staged>;
    }
  }();
  std::size_t shared = 0;
  if constexpr (Staged) {
    shared = StagedBytes(a.w.k, Regions);
    if (shared > (48U << 10U)) {
      static device::PerDeviceMaxSmem smem_cache;
      const cudaError_t e = smem_cache.EnsureCurrentDevice(kernel, static_cast<int>(shared));
      if (e != cudaSuccess)
        return std::unexpected(std::format("nvfp4 w4a8: shared bytes: {}", cudaGetErrorString(e)));
    }
  }
  return LaunchWithPdl(kernel, dim3(blocks), dim3(kWarps * 32), shared, s, "nvfp4 w4a8 product", a);
}

template <bool Atoms, int Regions, bool Staged>
Status LaunchCols(const KernelArgs& a, cudaStream_t s) {
  switch (a.rows) {
    case 1:
      return LaunchOne<1, Atoms, Regions, Staged>(a, s);
    case 2:
      return LaunchOne<2, Atoms, Regions, Staged>(a, s);
    case 3:
      if constexpr (Regions == 2 && !Atoms) {
        return LaunchOne<4, Atoms, Regions, Staged>(a, s);
      } else {
        return LaunchOne<3, Atoms, Regions, Staged>(a, s);
      }
    case 4:
      return LaunchOne<4, Atoms, Regions, Staged>(a, s);
    case 5:
    case 6:
      return LaunchOne<6, Atoms, Regions, Staged>(a, s);
    case 7:
      return LaunchOne<7, Atoms, Regions, Staged>(a, s);
    default:
      return LaunchOne<8, Atoms, Regions, Staged>(a, s);
  }
}

template <int Regions>
Status LaunchAll(KernelArgs a, bool atoms, std::uint64_t k, cudaStream_t s) {
  // Up to eight input rows a launch; the rows past eight read their own
  // quantized rows, scales and factors and write their own outputs.
  const std::uint32_t rows = a.rows;
  for (std::uint32_t t0 = 0; t0 < rows; t0 += kMaxCols) {
    KernelArgs part = a;
    part.rows = std::min(kMaxCols, rows - t0);
    part.xq = a.xq + (static_cast<std::uint64_t>(t0) * k);
    part.xs = a.xs + (static_cast<std::uint64_t>(t0) * (k / kNvfp4Block));
    part.xf = a.xf + t0;
    part.row_unsafe = a.row_unsafe + t0;
    part.y = a.y + (static_cast<std::uint64_t>(t0) * a.y_stride);
    if (a.c != nullptr) part.c = a.c + (static_cast<std::uint64_t>(t0) * a.c_stride);
    const bool staged = atoms && StagedBytes(k, Regions) <= OptInBytes();
    const Status ok = !atoms   ? LaunchCols<false, Regions, false>(part, s)
                      : staged ? LaunchCols<true, Regions, true>(part, s)
                               : LaunchCols<true, Regions, false>(part, s);
    if (!ok) return ok;
  }
  return {};
}

std::unexpected<std::string> Refused(std::string message) {
  return std::unexpected(std::move(message));
}

bool LayoutFits(format::Layout layout, std::uint64_t k, std::uint64_t first,
                std::uint64_t outputs) {
  if (k == 0 || k % kColumn != 0) return false;
  if (layout == format::Layout::kSplit) return true;
  return layout == format::Layout::kScaleAtoms && first % kAtomRows == 0 &&
         outputs % kAtomRows == 0;
}

Status Quantize(const float* x, std::uint64_t x_stride, std::uint64_t k, std::uint64_t rows,
                W4A8Input input, const Scratch& s, cudaStream_t stream) {
  if (input == W4A8Input::kFp4) {
    return QuantizeNvfp4W4A8Fp4(x, x_stride, k, rows, s.xq, s.xs, s.xf,
                                reinterpret_cast<std::uint32_t*>(s.row_unsafe), stream);
  }
  const auto blocks = static_cast<std::uint32_t>(k / kNvfp4Block);
  constexpr unsigned kThreads = 256U;
  const unsigned num_chunks = std::min((blocks + kThreads - 1U) / kThreads, kMaxQuantChunks);
  const dim3 grid(num_chunks, static_cast<unsigned>(rows));
  return LaunchWithPdl(QuantizeInt8, grid, dim3(kThreads), 0, stream, "nvfp4 w4a8 quantization", x,
                       x_stride, static_cast<std::uint32_t>(k), static_cast<std::uint32_t>(rows),
                       s);
}

Status CheckInput(const float* x, std::uint64_t rows, std::uint64_t x_stride, std::uint64_t k,
                  const float* y, std::uint64_t y_stride, std::uint64_t outputs,
                  const void* scratch, std::uint64_t scratch_bytes) {
  if (x == nullptr || y == nullptr) return Refused("nvfp4 w4a8: a product needs x and y");
  if (reinterpret_cast<std::uintptr_t>(x) % 16U != 0 || x_stride % 4U != 0)
    return Refused("nvfp4 w4a8: x must be 16-byte aligned with whole float4 strides");
  if (rows == 0 || rows > kMaxVectorRows) return Refused("nvfp4 w4a8: rows 1 to 16");
  if (rows > 1 && (x_stride < k || y_stride < outputs))
    return Refused("nvfp4 w4a8: row strides shorter than a row");
  if (scratch == nullptr || reinterpret_cast<std::uintptr_t>(scratch) % kAlign != 0 ||
      scratch_bytes < Nvfp4W4A8Scratch(k, rows))
    return Refused(std::format("nvfp4 w4a8: scratch of {} bytes (256-byte aligned) needed",
                               Nvfp4W4A8Scratch(k, rows)));
  return {};
}

}  // namespace

std::uint64_t Nvfp4W4A8Scratch(std::uint64_t k, std::uint64_t rows) {
  return Align(rows * k) + Align(rows * (k / kNvfp4Block) * 4U) + Align(rows * 4U) +
         Align(rows * sizeof(uint4));
}

bool Nvfp4W4A8Fits(const format::TensorFormat& f, std::uint64_t first, std::uint64_t outputs) {
  if (f.encoding != format::Encoding::kNvfp4) return false;
  if (f.shape.rank < 2) return false;
  return LayoutFits(f.layout, f.shape.ne[0], first, outputs);
}

Status RunNvfp4W4A8(const Product& p, W4A8Input input, Stream stream, bool quantized) {
  const auto op = OperandOf(p.weight);
  if (!op) return std::unexpected(op.error());
  const format::Layout layout = p.weight.format.layout;
  if (p.weight.format.encoding != format::Encoding::kNvfp4 ||
      !LayoutFits(layout, op->k, p.first, p.outputs))
    return Refused("nvfp4 w4a8: an NVFP4 split or whole-atom weight with K a multiple of 64");
  if (p.outputs == 0 || p.first > op->rows || p.outputs > op->rows - p.first)
    return Refused("nvfp4 w4a8: outputs outside the weight");
  if (auto ok = CheckInput(p.x, p.rows, p.x_stride, op->k, p.y, p.y_stride, p.outputs, p.scratch,
                           p.scratch_bytes);
      !ok)
    return ok;
  if (p.c != nullptr && p.rows > 1 && p.c_stride < p.outputs) {
    return Refused("nvfp4 w4a8: residual row stride shorter than outputs");
  }
  auto* s = static_cast<cudaStream_t>(stream);
  const Scratch scratch = ScratchOf(p.scratch, op->k, p.rows);
  if (!quantized) {
    if (auto ok = Quantize(p.x, p.x_stride, op->k, p.rows, input, scratch, s); !ok) return ok;
  }
  KernelArgs a;
  a.w = *op;
  a.first = static_cast<std::uint32_t>(p.first);
  a.outputs = static_cast<std::uint32_t>(p.outputs);
  a.rows = static_cast<std::uint32_t>(p.rows);
  a.xq = scratch.xq;
  a.xs = scratch.xs;
  a.xf = scratch.xf;
  a.row_unsafe = scratch.row_unsafe;
  a.y = p.y;
  a.y_stride = p.y_stride;
  a.c = p.c;
  a.c_stride = p.c_stride;
  a.relu2 = p.relu2;
  return LaunchAll<1>(a, layout == format::Layout::kScaleAtoms, op->k, s);
}

Status RunNvfp4W4A8Glu(const GluProduct& p, W4A8Input input, void* scratch_base,
                       std::uint64_t scratch_bytes, Stream stream) {
  const auto gate = OperandOf(p.gate);
  if (!gate) return std::unexpected("gate: " + gate.error());
  const auto up = OperandOf(p.up);
  if (!up) return std::unexpected("up: " + up.error());
  const format::Layout layout = p.gate.format.layout;
  if (p.gate.format.encoding != format::Encoding::kNvfp4 ||
      p.up.format.encoding != format::Encoding::kNvfp4 || p.up.format.layout != layout ||
      gate->k != up->k || !LayoutFits(layout, gate->k, p.gate_first, p.outputs) ||
      !LayoutFits(layout, up->k, p.up_first, p.outputs))
    return Refused("nvfp4 w4a8 glu: NVFP4 gate and up of one layout and K");
  if (p.outputs == 0 || p.gate_first > gate->rows || p.outputs > gate->rows - p.gate_first ||
      p.up_first > up->rows || p.outputs > up->rows - p.up_first)
    return Refused("nvfp4 w4a8 glu: outputs outside the weights");
  if (static_cast<std::uint8_t>(p.glu.kind) >
          static_cast<std::uint8_t>(ir::GluKind::kSwiGluClamp) ||
      p.glu.swapped)
    return Refused("nvfp4 w4a8 glu: an unknown or swapped GLU");
  if (auto ok = CheckInput(p.x, p.rows, p.x_stride, gate->k, p.y, p.y_stride, p.outputs,
                           scratch_base, scratch_bytes);
      !ok)
    return ok;
  auto* s = static_cast<cudaStream_t>(stream);
  const Scratch scratch = ScratchOf(scratch_base, gate->k, p.rows);
  if (auto ok = Quantize(p.x, p.x_stride, gate->k, p.rows, input, scratch, s); !ok) return ok;
  KernelArgs a;
  a.w = *gate;
  a.w2 = *up;
  a.first = static_cast<std::uint32_t>(p.gate_first);
  a.first2 = static_cast<std::uint32_t>(p.up_first);
  a.outputs = static_cast<std::uint32_t>(p.outputs);
  a.rows = static_cast<std::uint32_t>(p.rows);
  a.xq = scratch.xq;
  a.xs = scratch.xs;
  a.xf = scratch.xf;
  a.row_unsafe = scratch.row_unsafe;
  a.y = p.y;
  a.y_stride = p.y_stride;
  a.glu = static_cast<std::uint8_t>(p.glu.kind);
  a.limit = p.glu.limit;
  return LaunchAll<2>(a, layout == format::Layout::kScaleAtoms, gate->k, s);
}

}  // namespace llmp::kernels::decode
